"""Oracle shims for Caliby upstream sampling and noise injection.

Provides context managers to intercept non-deterministic PRNG calls in upstream
``ProteinDesignLab/caliby`` (pinned to commit ``41d31560c3c73d7980d94f40f3c852b90bfab5c0``)
without editing upstream source files:

- Potts sampling (``potts.py:554,571,742,765,856``): deterministic inverse-CDF
  uniform injection for ``torch.distributions.Categorical.sample``,
  ``torch.multinomial``, and ``torch.bernoulli`` with CDF tie avoidance
  (``CDF_TIE_EPS = 1e-6``) so discrete draws stay identical between float64 and
  float32 across PyTorch and JAX.
- Packer prior (``scn_diffusion_mlp.py:111``, ``edm_interpolant.py:119``):
  deterministic ``sample_prior`` / ``prior_z`` injection for the 50-step Euler
  EDM ODE sampler.
- Gaussian conformer ensemble (``atom_mpnn_denoiser.py:571``, ``#3242``):
  deterministic ``torch.randn_like`` noise injection for
  ``_generate_gaussian_conformers``.

Enforces single-threaded execution (``torch.set_num_threads(1)``) when active to
eliminate multi-threaded reduction non-determinism.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Verified against /home/marielle/repos/caliby at commit 41d31560c3c73d7980d94f40f3c852b90bfab5c0.
UPSTREAM_COMMIT: str = "41d31560c3c73d7980d94f40f3c852b90bfab5c0"

SHIM_SITES: tuple[str, ...] = (
  "caliby/model/seq_denoiser/denoisers/seq_design/potts.py:554",
  "caliby/model/seq_denoiser/denoisers/seq_design/potts.py:571",
  "caliby/model/seq_denoiser/denoisers/seq_design/potts.py:742",
  "caliby/model/seq_denoiser/denoisers/seq_design/potts.py:765",
  "caliby/model/seq_denoiser/denoisers/seq_design/potts.py:856",
  "caliby/model/seq_denoiser/denoisers/atom_mpnn_denoiser.py:139",
  "caliby/model/seq_denoiser/denoisers/atom_mpnn_denoiser.py:571",
  "caliby/model/seq_denoiser/denoisers/scn_diffusion_module/scn_diffusion_mlp.py:111",
  "caliby/model/seq_denoiser/denoisers/scn_diffusion_module/edm_interpolant.py:119",
)

CDF_TIE_EPS: float = 1e-6

_ORIGINAL_RANDN = torch.randn
_ORIGINAL_RANDN_LIKE = torch.randn_like
_ORIGINAL_RAND = torch.rand
_ORIGINAL_MULTINOMIAL = torch.multinomial
_ORIGINAL_BERNOULLI = torch.bernoulli
_ORIGINAL_CATEGORICAL_SAMPLE = torch.distributions.Categorical.sample
_ORIGINAL_NP_RANDOM_RAND = np.random.rand
_ORIGINAL_NP_RANDOM_RANDOM = np.random.random


def shim_sha256() -> str:
  """SHA-256 of this module file, recorded in oracle manifests."""
  return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def enforce_single_threaded() -> None:
  """Set PyTorch to single-threaded CPU execution to prevent float reduction non-determinism."""
  torch.set_num_threads(1)


def _normalized_cdf_f64(probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Return float64 normalized probabilities and cumulative distribution over the last axis."""
  p = probs.detach().to(dtype=torch.float64)
  p = torch.clamp(p, min=0.0)
  total = p.sum(dim=-1, keepdim=True)
  p_norm = p / torch.clamp(total, min=1e-30)
  cdf = torch.cumsum(p_norm, dim=-1)
  cdf = cdf / torch.clamp(cdf[..., -1:], min=1e-30)
  return p_norm, cdf


def has_cdf_tie(
  probs: torch.Tensor,
  uniforms: torch.Tensor,
  *,
  eps: float = CDF_TIE_EPS,
) -> bool:
  """Return ``True`` if any uniform draw lies within ``eps`` of an interior CDF jump."""
  p_norm, cdf = _normalized_cdf_f64(probs)
  u = uniforms.detach().to(dtype=torch.float64, device=cdf.device)
  if u.shape != cdf.shape[:-1]:
    u = u.reshape(cdf.shape[:-1])
  if cdf.shape[-1] <= 1:
    return False
  interior = cdf[..., :-1]
  active = (p_norm[..., :-1] > 0.0) & (interior > 0.0) & (interior < 1.0)
  dist = torch.abs(u.unsqueeze(-1) - interior)
  return bool(torch.any(active & (dist < eps)).item())


def avoid_cdf_ties(
  probs: torch.Tensor,
  uniforms: torch.Tensor,
  *,
  eps: float = CDF_TIE_EPS,
) -> torch.Tensor:
  """Nudge uniforms away from any CDF jump boundary within ``eps`` in float64.

  When ``u`` lies inside a bin ``[lo, hi]`` with width ``>= 2 * eps``, it is
  clamped to ``[lo + eps, hi - eps]`` (preserving the exact drawn category).
  If ``u`` lands inside a vanishingly thin bin (width ``< 2 * eps``) whose
  boundary could flip between float32 and float64, ``u`` is moved to the
  midpoint of the modal (largest-probability) category bin, which always has
  width ``>= 1 / C >> 2 * eps``.
  """
  p_norm, cdf = _normalized_cdf_f64(probs)
  u = uniforms.detach().to(dtype=torch.float64, device=cdf.device).clone()
  lead_shape = cdf.shape[:-1]
  if u.shape != lead_shape:
    u = u.reshape(lead_shape)

  margin = eps * 1.5
  u = torch.clamp(u, min=margin, max=1.0 - margin)
  vocab = cdf.shape[-1]
  if vocab <= 1:
    return u

  p_flat = p_norm.reshape(-1, vocab).cpu().numpy()
  cdf_flat = cdf.reshape(-1, vocab).cpu().numpy()
  u_flat = u.reshape(-1).cpu().numpy()

  for row_i in range(u_flat.shape[0]):
    p_row = p_flat[row_i]
    c_row = cdf_flat[row_i]
    u_val = float(u_flat[row_i])
    interior = c_row[:-1]
    active = (p_row[:-1] > 0.0) & (interior > 0.0) & (interior < 1.0)
    if not np.any(active & (np.abs(u_val - interior) < eps)):
      continue
    k = int(np.sum(c_row <= u_val))
    k = min(k, vocab - 1)
    lo = 0.0 if k == 0 else float(c_row[k - 1])
    hi = float(c_row[k])
    if hi - lo >= 2.0 * margin:
      u_flat[row_i] = float(np.clip(u_val, lo + margin, hi - margin))
    else:
      best_k = int(np.argmax(p_row))
      best_lo = 0.0 if best_k == 0 else float(c_row[best_k - 1])
      best_hi = float(c_row[best_k])
      u_flat[row_i] = 0.5 * (best_lo + best_hi)

  return torch.as_tensor(u_flat.reshape(lead_shape), dtype=torch.float64, device=cdf.device)


def avoid_bernoulli_ties(
  probs: torch.Tensor,
  uniforms: torch.Tensor,
  *,
  eps: float = CDF_TIE_EPS,
) -> torch.Tensor:
  """Nudge uniforms away from Bernoulli threshold ``probs`` by at least ``eps``."""
  p = probs.detach().to(dtype=torch.float64)
  u = uniforms.detach().to(dtype=torch.float64, device=p.device).clone()
  if u.shape != p.shape:
    u = u.reshape(p.shape)
  margin = eps * 1.5
  u = torch.clamp(u, min=margin, max=1.0 - margin)

  p_flat = p.reshape(-1).cpu().numpy()
  u_flat = u.reshape(-1).cpu().numpy()
  for idx in range(u_flat.shape[0]):
    p_val = float(p_flat[idx])
    u_val = float(u_flat[idx])
    if p_val <= 0.0 or p_val >= 1.0:
      continue
    if abs(u_val - p_val) >= eps:
      continue
    if u_val < p_val:
      if p_val >= 2.0 * margin:
        u_flat[idx] = max(margin, p_val - margin)
      else:
        u_flat[idx] = min(1.0 - margin, p_val + margin)
    elif 1.0 - p_val >= 2.0 * margin:
      u_flat[idx] = min(1.0 - margin, p_val + margin)
    else:
      u_flat[idx] = max(margin, p_val - margin)

  return torch.as_tensor(u_flat.reshape(p.shape), dtype=torch.float64, device=p.device)


def inverse_cdf_sample(
  probs: torch.Tensor,
  uniforms: torch.Tensor,
  *,
  nudge_ties: bool = False,
  tie_eps: float = CDF_TIE_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Deterministic inverse-CDF categorical draw matching JAX ``_categorical_from_logits``.

  Uses ``idx = sum(cdf <= u)`` in float64 with ``u`` clamped to ``[0, 1)`` and
  clamped to the last positive-probability category so zero-mass tokens can
  never be selected. Returns ``(indices_int64, u_used_float64)``.
  """
  p_norm, cdf = _normalized_cdf_f64(probs)
  u_used = uniforms.detach().to(dtype=torch.float64, device=cdf.device)
  if u_used.shape != cdf.shape[:-1]:
    u_used = u_used.reshape(cdf.shape[:-1])
  if nudge_ties:
    u_used = avoid_cdf_ties(p_norm, u_used, eps=tie_eps)
  else:
    hi = float(np.nextafter(1.0, 0.0))
    u_used = torch.clamp(u_used, min=0.0, max=hi)

  idx = torch.sum(cdf <= u_used.unsqueeze(-1), dim=-1).to(dtype=torch.long)
  vocab = cdf.shape[-1]
  positions = torch.arange(vocab, device=cdf.device, dtype=torch.long)
  positive = p_norm > 0.0
  has_pos = torch.any(positive, dim=-1)
  last_pos = torch.where(positive, positions, torch.zeros_like(positions)).amax(dim=-1)
  last_pos = torch.where(has_pos, last_pos, torch.full_like(last_pos, vocab - 1))
  idx = torch.clamp(torch.minimum(idx, last_pos), min=0, max=vocab - 1)
  return idx, u_used


class CalibyGaussianCursor:
  """Cursor for stepping through injected Gaussian noise arrays for Caliby EDM/conformer paths."""

  def __init__(self, noise: torch.Tensor | Sequence[torch.Tensor]) -> None:
    if isinstance(noise, torch.Tensor):
      self.noise_list = [noise]
    else:
      self.noise_list = list(noise)
    self.index = 0
    self.recorded: list[np.ndarray] = []

  def next_noise(
    self,
    shape: tuple[int, ...] | torch.Size,
    dtype: torch.dtype,
    device: torch.device,
  ) -> torch.Tensor:
    if self.index >= len(self.noise_list):
      msg = (
        f"Injected caliby gaussian stream exhausted at call {self.index} "
        f"(total {len(self.noise_list)})"
      )
      raise RuntimeError(msg)
    arr = self.noise_list[self.index]
    self.index += 1
    if tuple(arr.shape) != tuple(shape):
      arr = arr.reshape(shape)
    out = arr.to(dtype=dtype, device=device)
    self.recorded.append(out.detach().cpu().numpy())
    return out


class CalibyUniformCursor:
  """Cursor for stepping through injected uniform arrays for ``torch.rand`` / NumPy RNGs."""

  def __init__(self, uniforms: torch.Tensor) -> None:
    self.uniforms = uniforms
    self.index = 0

  def next_scalar(self) -> float:
    if self.index >= self.uniforms.numel():
      msg = f"Injected caliby uniform stream exhausted at call {self.index}"
      raise RuntimeError(msg)
    val = float(self.uniforms.reshape(-1)[self.index].item())
    self.index += 1
    return val

  def next_array(self, shape: tuple[int, ...] | torch.Size) -> torch.Tensor:
    total = int(np.prod(shape)) if len(shape) > 0 else 1
    if self.index + total > self.uniforms.numel():
      msg = (
        f"Injected caliby uniform stream exhausted: need {total}, "
        f"remaining {self.uniforms.numel() - self.index}"
      )
      raise RuntimeError(msg)
    flat = self.uniforms.reshape(-1)[self.index : self.index + total]
    self.index += total
    return flat.reshape(shape)


class CalibyDrawCursor:
  """Step cursor for ``Categorical.sample``, ``torch.multinomial``, and ``torch.bernoulli``.

  Accepts either a list/sequence of per-call uniform arrays, a stacked tensor
  whose leading axis indexes calls, or a ``np.random.Generator`` (for generating
  and recording fresh tie-free uniform streams during oracle dumps).
  """

  def __init__(
    self,
    draws: torch.Tensor | Sequence[torch.Tensor | np.ndarray] | None = None,
    *,
    rng: np.random.Generator | None = None,
    nudge_cdf_ties: bool = True,
    cdf_tie_eps: float = CDF_TIE_EPS,
  ) -> None:
    if draws is None and rng is None:
      msg = "Provide either explicit draws or a numpy Generator rng"
      raise ValueError(msg)
    self.rng = rng
    self.nudge_cdf_ties = nudge_cdf_ties
    self.cdf_tie_eps = cdf_tie_eps
    self.step = 0
    self.recorded_uniforms: list[np.ndarray] = []
    if draws is None:
      self._draws: list[torch.Tensor] | None = None
    elif isinstance(draws, torch.Tensor):
      t = draws.detach().to(dtype=torch.float64)
      self._draws = [t[i] for i in range(t.shape[0])]
    else:
      self._draws = [
        torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float64) for x in draws
      ]

  def next_uniforms(self, shape: tuple[int, ...] | torch.Size) -> torch.Tensor:
    target = tuple(shape)
    if self._draws is not None:
      if self.step >= len(self._draws):
        msg = f"Injected draw stream exhausted at call {self.step} (total {len(self._draws)})"
        raise RuntimeError(msg)
      u = self._draws[self.step]
      self.step += 1
      if tuple(u.shape) != target:
        if u.numel() != int(np.prod(target)):
          msg = f"Injected draw shape {tuple(u.shape)} does not match required shape {target}"
          raise RuntimeError(msg)
        u = u.reshape(target)
      return u
    assert self.rng is not None  # noqa: S101
    self.step += 1
    eps = self.cdf_tie_eps
    raw = self.rng.uniform(eps, 1.0 - eps, size=target)
    return torch.as_tensor(raw, dtype=torch.float64)

  def record(self, u_used: torch.Tensor) -> None:
    self.recorded_uniforms.append(u_used.detach().cpu().numpy().astype(np.float64))


_ACTIVE_GAUSSIAN: CalibyGaussianCursor | None = None
_ACTIVE_UNIFORMS: CalibyUniformCursor | None = None
_ACTIVE_CATEGORICAL: CalibyDrawCursor | None = None
_ACTIVE_BERNOULLI: CalibyDrawCursor | None = None


def _shim_randn(*size: Any, **kwargs: Any) -> torch.Tensor:
  cursor = _ACTIVE_GAUSSIAN
  if cursor is not None:
    target_shape = torch.Size(
      size[0] if len(size) == 1 and isinstance(size[0], (list, tuple, torch.Size)) else size
    )
    dtype = kwargs.get("dtype") or torch.get_default_dtype()
    device = kwargs.get("device", torch.device("cpu"))
    return cursor.next_noise(target_shape, dtype=dtype, device=device)
  return _ORIGINAL_RANDN(*size, **kwargs)


def _shim_randn_like(input_tensor: torch.Tensor, **kwargs: Any) -> torch.Tensor:
  cursor = _ACTIVE_GAUSSIAN
  if cursor is not None:
    dtype = kwargs.get("dtype") or input_tensor.dtype
    device = kwargs.get("device") or input_tensor.device
    return cursor.next_noise(input_tensor.shape, dtype=dtype, device=device)
  return _ORIGINAL_RANDN_LIKE(input_tensor, **kwargs)


def _shim_rand(*size: Any, **kwargs: Any) -> torch.Tensor:
  cursor = _ACTIVE_UNIFORMS
  if cursor is not None:
    target_shape = torch.Size(
      size[0] if len(size) == 1 and isinstance(size[0], (list, tuple, torch.Size)) else size
    )
    dtype = kwargs.get("dtype") or torch.get_default_dtype()
    device = kwargs.get("device", torch.device("cpu"))
    return cursor.next_array(target_shape).to(dtype=dtype, device=device)
  return _ORIGINAL_RAND(*size, **kwargs)


def _shim_np_rand(*shape: int) -> np.ndarray | float:
  cursor = _ACTIVE_UNIFORMS
  if cursor is not None:
    if not shape:
      return cursor.next_scalar()
    tensor = cursor.next_array(tuple(shape))
    return tensor.cpu().numpy()
  return _ORIGINAL_NP_RANDOM_RAND(*shape)


def _shim_np_random(size: Any = None) -> np.ndarray | float:
  cursor = _ACTIVE_UNIFORMS
  if cursor is not None:
    if size is None:
      return cursor.next_scalar()
    shape = tuple(size) if isinstance(size, (tuple, list)) else (int(size),)
    tensor = cursor.next_array(shape)
    return tensor.cpu().numpy()
  return _ORIGINAL_NP_RANDOM_RANDOM(size)


def _categorical_probs_f64(dist: torch.distributions.Categorical) -> torch.Tensor:
  """Compute float64 probabilities directly from ``dist.logits`` when available."""
  logits = getattr(dist, "_param", None)
  if logits is not None and "logits" in dist.__dict__:
    return torch.softmax(dist.logits.detach().to(dtype=torch.float64), dim=-1)
  return dist.probs.detach().to(dtype=torch.float64)


def _shim_categorical_sample(
  self: torch.distributions.Categorical,
  sample_shape: torch.Size = torch.Size(),  # noqa: B008
) -> torch.Tensor:
  cursor = _ACTIVE_CATEGORICAL
  if cursor is None:
    return _ORIGINAL_CATEGORICAL_SAMPLE(self, sample_shape)
  s_shape = torch.Size(sample_shape)
  probs = _categorical_probs_f64(self)
  target_shape = s_shape + self._batch_shape  # noqa: SLF001
  if len(s_shape) > 0:
    probs = probs.expand(*s_shape, *probs.shape)
  u = cursor.next_uniforms(target_shape).to(device=probs.device)
  idx, u_used = inverse_cdf_sample(
    probs,
    u,
    nudge_ties=cursor.nudge_cdf_ties,
    tie_eps=cursor.cdf_tie_eps,
  )
  cursor.record(u_used)
  return idx.to(device=self.probs.device)


def _shim_multinomial(
  input_probs: torch.Tensor,
  num_samples: int,
  replacement: bool = False,  # noqa: FBT001, FBT002
  *args: Any,
  **kwargs: Any,
) -> torch.Tensor:
  cursor = _ACTIVE_CATEGORICAL
  if cursor is None:
    return _ORIGINAL_MULTINOMIAL(input_probs, num_samples, replacement, *args, **kwargs)
  if num_samples != 1:
    msg = f"Caliby inverse-CDF multinomial shim supports num_samples=1 only, got {num_samples}"
    raise RuntimeError(msg)
  del replacement, args, kwargs
  lead_shape = input_probs.shape[:-1]
  u = cursor.next_uniforms(lead_shape).to(device=input_probs.device)
  idx, u_used = inverse_cdf_sample(
    input_probs,
    u,
    nudge_ties=cursor.nudge_cdf_ties,
    tie_eps=cursor.cdf_tie_eps,
  )
  cursor.record(u_used)
  return idx.unsqueeze(-1).to(device=input_probs.device)


def _shim_bernoulli(
  input_probs: torch.Tensor,
  *,
  generator: torch.Generator | None = None,
  out: torch.Tensor | None = None,
) -> torch.Tensor:
  cursor = _ACTIVE_BERNOULLI
  if cursor is None:
    if out is not None:
      return _ORIGINAL_BERNOULLI(input_probs, generator=generator, out=out)
    return _ORIGINAL_BERNOULLI(input_probs, generator=generator)
  del generator
  u = cursor.next_uniforms(input_probs.shape).to(device=input_probs.device)
  if cursor.nudge_cdf_ties:
    u_used = avoid_bernoulli_ties(input_probs, u, eps=cursor.cdf_tie_eps)
  else:
    hi = float(np.nextafter(1.0, 0.0))
    u_used = torch.clamp(u.to(dtype=torch.float64), min=0.0, max=hi)
  cursor.record(u_used)
  res = (u_used < input_probs.detach().to(dtype=torch.float64)).to(
    dtype=input_probs.dtype,
    device=input_probs.device,
  )
  if out is not None:
    out.copy_(res)
    return out
  return res


@contextmanager
def injected_caliby_noise(
  *,
  gaussian_noise: np.ndarray | torch.Tensor | Sequence[torch.Tensor | np.ndarray] | None = None,
  uniforms: np.ndarray | torch.Tensor | None = None,
  categorical_uniforms: (
    np.ndarray | torch.Tensor | Sequence[torch.Tensor | np.ndarray] | None
  ) = None,
  bernoulli_uniforms: (
    np.ndarray | torch.Tensor | Sequence[torch.Tensor | np.ndarray] | None
  ) = None,
  categorical_rng: np.random.Generator | None = None,
  bernoulli_rng: np.random.Generator | None = None,
  nudge_cdf_ties: bool = True,
  cdf_tie_eps: float = CDF_TIE_EPS,
) -> Iterator[dict[str, Any]]:
  """Context manager intercepting Caliby PRNG calls with externally injected streams.

  Restores all original PyTorch and NumPy random functions upon exit.
  """
  global _ACTIVE_GAUSSIAN, _ACTIVE_UNIFORMS, _ACTIVE_CATEGORICAL, _ACTIVE_BERNOULLI  # noqa: PLW0603
  enforce_single_threaded()

  prev_randn = torch.randn
  prev_randn_like = torch.randn_like
  prev_rand = torch.rand
  prev_multinomial = torch.multinomial
  prev_bernoulli = torch.bernoulli
  prev_cat_sample = torch.distributions.Categorical.sample
  prev_np_rand = np.random.rand
  prev_np_random = np.random.random

  prev_active_g = _ACTIVE_GAUSSIAN
  prev_active_u = _ACTIVE_UNIFORMS
  prev_active_c = _ACTIVE_CATEGORICAL
  prev_active_b = _ACTIVE_BERNOULLI

  cursor_dict: dict[str, Any] = {}

  if gaussian_noise is not None:
    if isinstance(gaussian_noise, (list, tuple)):
      noise_tensors = [
        torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float64)
        for x in gaussian_noise
      ]
      _ACTIVE_GAUSSIAN = CalibyGaussianCursor(noise_tensors)
    else:
      noise_tensor = torch.as_tensor(
        np.asarray(gaussian_noise, dtype=np.float64), dtype=torch.float64
      )
      _ACTIVE_GAUSSIAN = CalibyGaussianCursor(noise_tensor)
    cursor_dict["gaussian"] = _ACTIVE_GAUSSIAN
    torch.randn = _shim_randn  # type: ignore[assignment]
    torch.randn_like = _shim_randn_like  # type: ignore[assignment]

  if uniforms is not None:
    u_tensor = torch.as_tensor(np.asarray(uniforms, dtype=np.float64), dtype=torch.float64)
    _ACTIVE_UNIFORMS = CalibyUniformCursor(u_tensor)
    cursor_dict["uniforms"] = _ACTIVE_UNIFORMS
    torch.rand = _shim_rand  # type: ignore[assignment]
    np.random.rand = _shim_np_rand  # type: ignore[assignment]
    np.random.random = _shim_np_random  # type: ignore[assignment]

  if categorical_uniforms is not None or categorical_rng is not None:
    _ACTIVE_CATEGORICAL = CalibyDrawCursor(
      categorical_uniforms,
      rng=categorical_rng,
      nudge_cdf_ties=nudge_cdf_ties,
      cdf_tie_eps=cdf_tie_eps,
    )
    cursor_dict["categorical"] = _ACTIVE_CATEGORICAL
    torch.distributions.Categorical.sample = _shim_categorical_sample  # type: ignore[method-assign]
    torch.multinomial = _shim_multinomial  # type: ignore[assignment]

  if bernoulli_uniforms is not None or bernoulli_rng is not None:
    _ACTIVE_BERNOULLI = CalibyDrawCursor(
      bernoulli_uniforms,
      rng=bernoulli_rng,
      nudge_cdf_ties=nudge_cdf_ties,
      cdf_tie_eps=cdf_tie_eps,
    )
    cursor_dict["bernoulli"] = _ACTIVE_BERNOULLI
    torch.bernoulli = _shim_bernoulli  # type: ignore[assignment]

  try:
    yield cursor_dict
  finally:
    torch.randn = prev_randn  # type: ignore[assignment]
    torch.randn_like = prev_randn_like  # type: ignore[assignment]
    torch.rand = prev_rand  # type: ignore[assignment]
    torch.multinomial = prev_multinomial  # type: ignore[assignment]
    torch.bernoulli = prev_bernoulli  # type: ignore[assignment]
    torch.distributions.Categorical.sample = prev_cat_sample  # type: ignore[method-assign]
    np.random.rand = prev_np_rand  # type: ignore[assignment]
    np.random.random = prev_np_random  # type: ignore[assignment]
    _ACTIVE_GAUSSIAN = prev_active_g
    _ACTIVE_UNIFORMS = prev_active_u
    _ACTIVE_CATEGORICAL = prev_active_c
    _ACTIVE_BERNOULLI = prev_active_b


@contextmanager
def injected_potts_sampling(
  *,
  u_init: np.ndarray | torch.Tensor | None = None,
  u_prop: np.ndarray | torch.Tensor | None = None,
  u_mh: np.ndarray | torch.Tensor | None = None,
  seed: int | None = None,
  nudge_cdf_ties: bool = True,
  cdf_tie_eps: float = CDF_TIE_EPS,
) -> Iterator[dict[str, CalibyDrawCursor]]:
  """Context manager for upstream ``sample_potts`` (``potts.py:742,765,856``).

  Call 0 of ``Categorical.sample`` (``init_sampling_masks`` at ``potts.py:856``)
  consumes ``u_init``; calls ``1..T`` (``potts.py:742``) consume ``u_prop[0..T-1]``;
  ``torch.bernoulli`` calls (``potts.py:765``) consume ``u_mh[0..T-1]``.
  When arrays are omitted, draws are generated from ``np.random.default_rng(seed)``
  and recorded in ``cursors["categorical"].recorded_uniforms`` and
  ``cursors["bernoulli"].recorded_uniforms`` after CDF tie avoidance.
  """
  cat_draws: list[torch.Tensor] | None = None
  cat_rng: np.random.Generator | None = None
  mh_draws: torch.Tensor | None = None
  mh_rng: np.random.Generator | None = None

  if u_init is not None or u_prop is not None:
    if u_init is None or u_prop is None:
      msg = "Provide both u_init and u_prop (or neither with seed=...)"
      raise ValueError(msg)
    u_init_t = torch.as_tensor(np.asarray(u_init, dtype=np.float64), dtype=torch.float64)
    u_prop_t = torch.as_tensor(np.asarray(u_prop, dtype=np.float64), dtype=torch.float64)
    cat_draws = [u_init_t, *[u_prop_t[i] for i in range(u_prop_t.shape[0])]]
  else:
    cat_rng = np.random.default_rng(0 if seed is None else seed)

  if u_mh is not None:
    mh_draws = torch.as_tensor(np.asarray(u_mh, dtype=np.float64), dtype=torch.float64)
  else:
    mh_rng = np.random.default_rng((0 if seed is None else seed) + 1)

  with injected_caliby_noise(
    categorical_uniforms=cat_draws,
    bernoulli_uniforms=mh_draws,
    categorical_rng=cat_rng,
    bernoulli_rng=mh_rng,
    nudge_cdf_ties=nudge_cdf_ties,
    cdf_tie_eps=cdf_tie_eps,
  ) as cursors:
    yield cursors


@contextmanager
def injected_packer_prior(
  interpolant: Any,  # noqa: ANN401
  prior_z: np.ndarray | torch.Tensor,
) -> Iterator[dict[str, Any]]:
  """Inject unit-normal ``prior_z`` into ``EDM.sample_prior`` (``edm_interpolant.py:114-119``).

  Matches upstream ``sample_prior(shape, device)`` scaling:
  ``x0 = prior_z * sigma(0)`` where ``prior_z`` has shape ``(L, 33, 3)`` or
  ``(B, L, 33, 3)``. Records ``prior_z`` and ``x0`` in the yielded dict.
  """
  enforce_single_threaded()
  z_arr = torch.as_tensor(np.asarray(prior_z, dtype=np.float64), dtype=torch.float64)
  record: dict[str, Any] = {"prior_z": z_arr.cpu().numpy(), "calls": 0, "x0": None}
  original_sample_prior = interpolant.sample_prior

  def _shimmed_sample_prior(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    record["calls"] += 1
    sigma0 = interpolant.sigma(torch.zeros(shape[0], device=device))
    z_use = z_arr
    if tuple(z_use.shape) != tuple(shape):
      z_use = z_use.reshape(shape)
    z_use = z_use.to(dtype=sigma0.dtype, device=device)
    x0 = z_use * sigma0.reshape(shape[0], 1, 1, 1)
    record["x0"] = x0.detach().cpu().numpy()
    return x0

  interpolant.sample_prior = _shimmed_sample_prior
  try:
    yield record
  finally:
    interpolant.sample_prior = original_sample_prior


@contextmanager
def injected_gaussian_conformer_noise(
  conformer_noise: np.ndarray | torch.Tensor,
) -> Iterator[CalibyGaussianCursor]:
  """Inject unit-normal noise into ``_generate_gaussian_conformers`` (``atom_mpnn_denoiser.py:571``).

  Intercepts ``torch.randn_like(batch['coords'])`` so both PyTorch and JAX
  (``generate_gaussian_ensemble(..., noise=...)``) receive the identical
  conformer perturbation tensor (``#3242``).
  """
  with injected_caliby_noise(gaussian_noise=conformer_noise) as cursors:
    yield cursors["gaussian"]
