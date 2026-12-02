"""Pure-JAX Caliby Potts sampler (DLMC, Chromatic Gibbs, LCP penalty, MH rejection).

Ports upstream ``ProteinDesignLab/caliby`` Potts sampling and Chroma local-composition
perplexity (LCP) regularization to pure JAX with native ``(B, L)`` batching and zero
``jax.vmap`` (L-DRV R1 compliant):

- ``caliby/model/seq_denoiser/denoisers/seq_design/potts.py`` (lines 495-943):
  ``_compute_potts_energy_reduced``, ``_color_graph``, ``sample_potts``,
  ``init_sampling_masks``, ``_potts_proposal_gibbs``, ``_potts_proposal_dlmc``
- ``caliby/model/seq_denoiser/denoisers/atom_mpnn_denoiser.py`` (lines 183-244):
  banned-AA mask setup, ``C_complexity = (asym_id - min + 1) * mask_i``, sampling config
- ``chroma/layers/complexity.py`` (lines 26-129, 167-202):
  ``compositions``, ``complexity_lcp`` (with closed-form discrete single-mutation
  gradient ``U_ij`` via pure forward ops), ``estimate_entropy``

Owner Decision A5: banned amino acid logits (``"X"``, non-standard tokens ``>= 20``,
``omit_aa``, ``omit_aa_per_position``, and fixed singletons) are masked with exact
``-inf`` on proposal logits so banned states have exact ``0.0`` probability at any
temperature ``T``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal, NamedTuple, overload

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int

from aminx.families.caliby.potts import AMINX21_ALPHABET
from aminx.utils.sampling_support import exclude_x_logits

_STANDARD_AA_COUNT = 20


class PottsSamplerNoise(NamedTuple):
  """Optional injected randomness for deterministic / bitwise-oracle Potts sampling.

  Attributes
  ----------
  u_init : Float[Array, "..."] | None
    Uniforms in ``[0, 1)`` for initial sequence sampling in :func:`init_sampling_masks`.
    Shape ``(B, L)`` (or ``(L,)`` for unbatched inputs).
  u_prop : Float[Array, "..."] | None
    Uniforms in ``[0, 1)`` for per-iteration proposal categorical draws.
    Shape ``(num_iterations, B, L)`` (or ``(num_iterations, L)`` for unbatched inputs).
  u_mh : Float[Array, "..."] | None
    Uniforms in ``[0, 1)`` for Metropolis-Hastings acceptance checks when
    ``rejection_step=True``. Shape ``(num_iterations, B)`` (or ``(num_iterations,)``).
  color_schedule : Int[Array, "..."] | None
    Precomputed graph-coloring schedule with color IDs in ``0..num_colors-1`` for
    ``proposal="chromatic"``. Shape ``(B, L)`` (or ``(L,)`` for unbatched inputs).
  """

  u_init: Float[Array, "..."] | None = None
  u_prop: Float[Array, "..."] | None = None
  u_mh: Float[Array, "..."] | None = None
  color_schedule: Int[Array, "..."] | None = None


def _is_typed_prng_key(key: jax.Array) -> bool:
  """Return ``True`` if ``key`` uses JAX's typed PRNG key dtype."""
  return bool(jnp.issubdtype(key.dtype, jax.dtypes.prng_key))


def _normalize_batch_keys(key: jax.Array | None, batch_size: int) -> jax.Array:
  """Return a ``(batch_size, ...)`` batch of independent per-sample PRNG keys."""
  if key is None:
    key = jax.random.PRNGKey(0)
  if _is_typed_prng_key(key):
    if key.ndim == 0:
      return jax.random.split(key, batch_size)
    if key.ndim == 1 and key.shape[0] == batch_size:
      return key
    msg = f"Expected scalar PRNG key or shape ({batch_size},), got {key.shape}"
    raise ValueError(msg)
  if key.ndim == 1:
    return jax.random.split(key, batch_size)
  if key.ndim == 2 and key.shape[0] == batch_size:
    return key
  msg = f"Expected PRNGKey shape (2,) or ({batch_size}, 2), got {key.shape}"
  raise ValueError(msg)


def _clamp_uniform(u: Float[Array, "..."]) -> Float[Array, "..."]:
  """Clamp uniforms into ``[0, 1)`` so inverse-CDF never selects trailing zero-mass tokens."""
  one = jnp.asarray(1.0, dtype=u.dtype)
  hi = jnp.nextafter(one, jnp.asarray(0.0, dtype=u.dtype))
  return jnp.clip(u, jnp.asarray(0.0, dtype=u.dtype), hi)


def _categorical_from_logits(
  logits: Float[Array, "... C"],
  u: Float[Array, "..."],
) -> Int[Array, "..."]:
  """Inverse-CDF categorical residue draw with exact ``-inf`` exclusion of ``X``.

  For vocabularies with ``C >= 21`` (where index ``20`` is ``X`` in both Aminx and
  Caliby/AF3 alphabets), calls :func:`exclude_x_logits` before softmax so ``X`` has
  exact ``0.0`` probability. Uses ``sum(cdf <= u)`` with ``cdf[-1] == 1`` and ``u < 1``
  so zero-probability tokens can never be drawn even at ``u = 0`` or near ``u = 1``.
  """
  if logits.shape[-1] >= _STANDARD_AA_COUNT + 1:
    logits = exclude_x_logits(logits)
  all_neg_inf = jnp.all(jnp.isneginf(logits), axis=-1, keepdims=True)
  safe_logits = jnp.where(all_neg_inf, jnp.zeros_like(logits), logits)
  probs = jax.nn.softmax(safe_logits, axis=-1)
  cdf = jnp.cumsum(probs, axis=-1)
  cdf = cdf / jnp.maximum(cdf[..., -1:], jnp.asarray(1e-30, dtype=probs.dtype))
  u_safe = _clamp_uniform(u.astype(probs.dtype))
  idx = jnp.sum(cdf <= u_safe[..., None], axis=-1)
  return jnp.minimum(idx, logits.shape[-1] - 1).astype(jnp.int32)


def _sample_color_from_logits(
  logits: Float[Array, "... K"],
  u: Float[Array, "..."],
) -> Int[Array, "..."]:
  """Inverse-CDF categorical draw over graph-coloring classes (not amino-acid residues)."""
  all_neg_inf = jnp.all(jnp.isneginf(logits), axis=-1, keepdims=True)
  safe_logits = jnp.where(all_neg_inf, jnp.zeros_like(logits), logits)
  probs = jax.nn.softmax(safe_logits, axis=-1)
  cdf = jnp.cumsum(probs, axis=-1)
  cdf = cdf / jnp.maximum(cdf[..., -1:], jnp.asarray(1e-30, dtype=probs.dtype))
  u_safe = _clamp_uniform(u.astype(probs.dtype))
  idx = jnp.sum(cdf <= u_safe[..., None], axis=-1)
  return jnp.minimum(idx, logits.shape[-1] - 1).astype(jnp.int32)


def _collect_neighbors(
  node_h: Array,
  edge_idx: Int[Array, "B L K"],
) -> Array:
  """Gather neighbor node tensors ``node_h[b, edge_idx[b, i, k], ...]``."""
  batch_idx = jnp.arange(edge_idx.shape[0], dtype=jnp.int32)[:, None, None]
  return node_h[batch_idx, edge_idx]


def dense_to_sparse_potts_couplings(
  j_dense: Float[Array, "... L L C C"],
  edge_idx: Int[Array, "... L K"],
) -> Float[Array, "... L K C C"]:
  """Gather sparse kNN couplings ``(..., L, K, C, C)`` from dense ``(..., L, L, C, C)``."""
  if j_dense.ndim == 4:
    row_idx = jnp.arange(j_dense.shape[0], dtype=jnp.int32)[:, None]
    return j_dense[row_idx, edge_idx]
  if j_dense.ndim == 5:
    batch_idx = jnp.arange(j_dense.shape[0], dtype=jnp.int32)[:, None, None]
    row_idx = jnp.arange(j_dense.shape[1], dtype=jnp.int32)[None, :, None]
    return j_dense[batch_idx, row_idx, edge_idx]
  msg = f"Expected 4D or 5D dense J, got shape {j_dense.shape}"
  raise ValueError(msg)


def build_omit_mask_from_letters(
  seq_len: int,
  *,
  omit_aa: Sequence[str] | str | None = None,
  omit_aa_per_position: Mapping[int, str | Sequence[str]] | None = None,
  alphabet: str = AMINX21_ALPHABET,
) -> Bool[Array, "L C"]:
  """Build an ``(L, C)`` boolean omit mask (``True`` = banned) from AA letters."""
  num_states = len(alphabet)
  mask = np.zeros((seq_len, num_states), dtype=bool)
  if omit_aa is not None:
    tokens = [omit_aa] if isinstance(omit_aa, str) else list(omit_aa)
    for token in tokens:
      for ch in token:
        if ch not in alphabet:
          msg = f"Unknown amino acid letter {ch!r} for alphabet {alphabet!r}"
          raise ValueError(msg)
        mask[:, alphabet.index(ch)] = True

  if omit_aa_per_position is not None:
    for raw_pos, raw_letters in omit_aa_per_position.items():
      pos = int(raw_pos)
      if pos < 0 or pos >= seq_len:
        msg = f"omit_aa_per_position key {pos} is outside 0..{seq_len - 1}"
        raise ValueError(msg)
      letter_tokens = (
        [raw_letters] if isinstance(raw_letters, str) else [str(x) for x in raw_letters]
      )
      for token in letter_tokens:
        for ch in token:
          if ch not in alphabet:
            msg = f"Unknown amino acid letter {ch!r} for alphabet {alphabet!r}"
            raise ValueError(msg)
          mask[pos, alphabet.index(ch)] = True

  return jnp.asarray(mask, dtype=jnp.bool_)


@overload
def compute_potts_energy(
  S: Int[Array, "... L"],  # noqa: N803
  h: Float[Array, "... L C"],
  J: Float[Array, "... L K C C"],  # noqa: N803
  edge_idx: Int[Array, "... L K"],
  mask_i: Float[Array, "... L"] | None = None,
  mask_ij: Float[Array, "... L K"] | None = None,
  *,
  return_energy_components: Literal[False] = False,
) -> tuple[Float[Array, "..."], Float[Array, "... L C"]]: ...


@overload
def compute_potts_energy(
  S: Int[Array, "... L"],  # noqa: N803
  h: Float[Array, "... L C"],
  J: Float[Array, "... L K C C"],  # noqa: N803
  edge_idx: Int[Array, "... L K"],
  mask_i: Float[Array, "... L"] | None = None,
  mask_ij: Float[Array, "... L K"] | None = None,
  *,
  return_energy_components: Literal[True],
) -> tuple[
  Float[Array, "..."],
  Float[Array, "... L C"],
  Float[Array, "..."],
  Float[Array, "..."],
]: ...


def compute_potts_energy(
  S: Int[Array, "... L"],  # noqa: N803
  h: Float[Array, "... L C"],
  J: Float[Array, "... L K C C"],  # noqa: N803
  edge_idx: Int[Array, "... L K"],
  mask_i: Float[Array, "... L"] | None = None,
  mask_ij: Float[Array, "... L K"] | None = None,
  *,
  return_energy_components: bool = False,
) -> (
  tuple[Float[Array, "..."], Float[Array, "... L C"]]
  | tuple[Float[Array, "..."], Float[Array, "... L C"], Float[Array, "..."], Float[Array, "..."]]
):
  """Compute total Potts energy ``U`` and per-site conditional energies ``U_i``.

  Matches upstream ``_compute_potts_energy_reduced`` (``potts.py:495-544``):
  ``U_i[b, i, a] = h[b, i, a] + sum_k J[b, i, k, a, S[b, edge_idx[b, i, k]]]``,
  and ``U[b] = sum_i (U_i[b, i, S_i] - 0.5 * J_i[b, i, S_i])``.
  """
  unbatched = h.ndim == 2
  if unbatched:
    s_b = S[None, :]
    h_b = h[None, :, :]
    j_b = J[None, :, :, :, :]
    e_b = edge_idx[None, :, :]
    mi_b = None if mask_i is None else mask_i[None, :]
    mij_b = None if mask_ij is None else mask_ij[None, :, :]
  else:
    s_b = S
    h_b = h
    j_b = J
    e_b = edge_idx
    mi_b = mask_i
    mij_b = mask_ij

  dtype = h_b.dtype
  if mi_b is not None:
    h_b = h_b * mi_b.astype(dtype)[..., None]
  if mij_b is not None:
    j_b = j_b * mij_b.astype(dtype)[..., None, None]

  s_j = _collect_neighbors(s_b, e_b)  # (B, L, K)
  j_ij = jnp.take_along_axis(j_b, s_j[..., None, None], axis=-1)[..., 0]  # (B, L, K, C)
  j_i = jnp.sum(j_ij, axis=2)  # (B, L, C)
  u_i = h_b + j_i  # (B, L, C)

  s_gather = s_b[..., None]
  u_i_s = jnp.take_along_axis(u_i, s_gather, axis=-1)[..., 0]  # (B, L)
  j_i_s = jnp.take_along_axis(j_i, s_gather, axis=-1)[..., 0]  # (B, L)
  u_tot = jnp.sum(u_i_s - 0.5 * j_i_s, axis=1)  # (B,)

  if return_energy_components:
    u_field = jnp.sum(jnp.take_along_axis(h_b, s_gather, axis=-1)[..., 0], axis=1)
    u_coupling = 0.5 * jnp.sum(j_i_s, axis=1)
    if unbatched:
      return u_tot[0], u_i[0], u_field[0], u_coupling[0]
    return u_tot, u_i, u_field, u_coupling

  if unbatched:
    return u_tot[0], u_i[0]
  return u_tot, u_i


def estimate_entropy(
  counts: Float[Array, "... Q"],
  *,
  method: str = "naive",
  eps: float = 1e-11,
) -> Float[Array, "..."]:
  """Estimate Shannon entropy from histogram counts (``chroma/layers/complexity.py:167-202``)."""
  dtype = counts.dtype
  n_f = counts.astype(dtype)
  n_total = jnp.sum(n_f, axis=-1, keepdims=True)
  p = n_f / (n_total + eps)

  if method == "chao-shen":
    singletons = jnp.sum((n_f.astype(jnp.int32) == 1).astype(dtype), axis=-1, keepdims=True)
    coverage = 1.0 - singletons / (n_total + eps)
    p_adj = coverage * p
    p_incl = jnp.maximum(1.0 - jnp.power(1.0 - p_adj, n_total), eps)
    return -jnp.sum(p_adj * jnp.log(jnp.maximum(p_adj, eps)) / p_incl, axis=-1)
  if method in ("miller-maddow", "miller-madow"):
    bins = jnp.sum((n_f > 0).astype(dtype), axis=-1)
    bias = (bins - 1.0) / (2.0 * n_total[..., 0] + eps)
    return -jnp.sum(p * jnp.log(p + eps), axis=-1) + bias
  if method == "laplace":
    n_lap = n_f + 1.0 / n_f.shape[-1]
    n_lap_total = jnp.sum(n_lap, axis=-1, keepdims=True)
    p_lap = n_lap / (n_lap_total + eps)
    return -jnp.sum(p_lap * jnp.log(p_lap), axis=-1)
  return -jnp.sum(p * jnp.log(p + eps), axis=-1)


def compute_lcp_chain_ids(
  asym_id: Int[Array, "... L"],
  mask_i: Float[Array, "... L"],
) -> Int[Array, "... L"]:
  """Build Chroma LCP chain map ``C_complexity = (asym_id - min + 1) * mask_i``.

  Matches upstream ``atom_mpnn_denoiser.py:218-221`` per batch row so chain IDs
  start at ``1`` and masked/padded residues receive ``0``.
  """
  asym_shifted = asym_id - jnp.min(asym_id, axis=-1, keepdims=True) + 1
  return (asym_shifted * (mask_i > 0).astype(asym_id.dtype)).astype(jnp.int32)


@overload
def complexity_lcp(
  S: Int[Array, "... L"] | Float[Array, "... L Q"],  # noqa: N803
  C: Int[Array, "... L"],  # noqa: N803
  *,
  w: int = 30,
  entropy_min: float = 2.32,
  method: str = "naive",
  min_coverage: float = 0.9,
  eps: float = 1e-11,
  num_states: int = 21,
  dtype: jnp.dtype | None = None,
  return_grad: Literal[False] = False,
) -> Float[Array, "..."]: ...


@overload
def complexity_lcp(
  S: Int[Array, "... L"] | Float[Array, "... L Q"],  # noqa: N803
  C: Int[Array, "... L"],  # noqa: N803
  *,
  w: int = 30,
  entropy_min: float = 2.32,
  method: str = "naive",
  min_coverage: float = 0.9,
  eps: float = 1e-11,
  num_states: int = 21,
  dtype: jnp.dtype | None = None,
  return_grad: Literal[True],
) -> tuple[Float[Array, "..."], Float[Array, "... L Q"]]: ...


def complexity_lcp(
  S: Int[Array, "... L"] | Float[Array, "... L Q"],  # noqa: N803
  C: Int[Array, "... L"],  # noqa: N803
  *,
  w: int = 30,
  entropy_min: float = 2.32,
  method: str = "naive",
  min_coverage: float = 0.9,
  eps: float = 1e-11,
  num_states: int = 21,
  dtype: jnp.dtype | None = None,
  return_grad: bool = False,
) -> Float[Array, "..."] | tuple[Float[Array, "..."], Float[Array, "... L Q"]]:
  """Compute Chroma Local Composition Perplexity (LCP) penalty and optional closed-form gradient.

  Ports ``chroma/layers/complexity.py:26-129`` in pure JAX forward operations (no
  ``jax.grad`` needed). When ``return_grad=True``, returns ``(U, grad_lcp)`` where
  ``grad_lcp[b, i, a]`` is the exact closed-form single-mutation discrete gradient
  ``mask_i[b, i] * sum_k (mask_ij[b, i, k] * mask_cov[b, j(i,k)] * U_ij[b, i, k, a])``
  matching upstream ``torch.autograd.grad(complexity_lcp(O, C).sum(), [O])[0]``.
  """
  unbatched = C.ndim == 1
  if unbatched:
    c_b = C[None, :]
    s_b = S[None, ...]
  else:
    c_b = C
    s_b = S

  if s_b.ndim == 2:
    out_dtype = jnp.float32 if dtype is None else dtype
    s_oh = jax.nn.one_hot(s_b, num_states, dtype=out_dtype)
  else:
    out_dtype = s_b.dtype if dtype is None else dtype
    s_oh = s_b.astype(out_dtype)

  batch_size, seq_len, q_states = s_oh.shape
  out_dtype = s_oh.dtype
  w_eff = min(w, seq_len)

  mask_i_init = (c_b > 0).astype(out_dtype)
  s_onehot = mask_i_init[..., None] * s_oh

  kx = jnp.arange(w_eff, dtype=jnp.int32) - (w_eff // 2)
  edge_idx = jnp.arange(seq_len, dtype=jnp.int32)[None, :, None] + kx[None, None, :]
  edge_idx = jnp.broadcast_to(edge_idx, (batch_size, seq_len, w_eff))
  mask_ij_bounds = (edge_idx > 0) & (edge_idx < seq_len)
  edge_idx_clamped = jnp.clip(edge_idx, 0, seq_len - 1)

  c_i = c_b[..., None]
  c_j = _collect_neighbors(c_b, edge_idx_clamped)
  mask_ij = (mask_ij_bounds & (c_j == c_i) & (c_i > 0) & (c_j > 0)).astype(out_dtype)

  s_j = mask_ij[..., None] * _collect_neighbors(s_onehot, edge_idx_clamped)
  counts = jnp.sum(s_j, axis=2)  # (B, L, Q)

  num_n = jnp.sum(counts, axis=-1)  # (B, L)
  mask_i = ((num_n > 0) & (c_b > 0)).astype(out_dtype)
  mask_ij = mask_i[..., None] * mask_ij

  min_n = int(min_coverage * w_eff)
  mask_coverage = (num_n > min_n).astype(out_dtype)

  perplexity_min = math.exp(entropy_min)
  h_val = estimate_entropy(counts, method=method, eps=eps)
  u_node = mask_coverage * jnp.square(jnp.minimum(jnp.exp(h_val) - perplexity_min, 0.0))
  u_tot = jnp.sum(mask_i * u_node, axis=1)  # (B,)

  if not return_grad:
    return u_tot[0] if unbatched else u_tot

  n_neighbors = _collect_neighbors(counts, edge_idx_clamped)  # (B, L, W, Q)
  mask_cov_j = _collect_neighbors(mask_coverage, edge_idx_clamped)[..., None]  # (B, L, W, 1)
  eye_q = jnp.eye(q_states, dtype=out_dtype)[None, None, None, :, :]
  n_ij = jnp.maximum((n_neighbors - s_oh[:, :, None, :])[..., None, :] + eye_q, 0.0)
  h_ij = estimate_entropy(n_ij, method=method, eps=eps)  # (B, L, W, Q)
  u_ij = jnp.square(jnp.minimum(jnp.exp(h_ij) - perplexity_min, 0.0))
  u_ij = mask_ij[..., None] * mask_cov_j * u_ij
  grad_lcp = mask_i[..., None] * jnp.sum(u_ij, axis=2)  # (B, L, Q)

  if unbatched:
    return u_tot[0], grad_lcp[0]
  return u_tot, grad_lcp


def build_temperature_schedule(
  num_iterations: int,
  *,
  temperature: float = 0.01,
  temperature_init: float = 1.0,
  annealing_fraction: float = 0.8,
  dtype: jnp.dtype = jnp.float32,
) -> Float[Array, " T"]:
  """Construct linear temperature annealing schedule (``potts.py:693-696``)."""
  if num_iterations < 0:
    msg = f"num_iterations must be non-negative, got {num_iterations}"
    raise ValueError(msg)
  if temperature <= 0.0 or temperature_init <= 0.0:
    msg = f"temperatures must be positive, got init={temperature_init}, final={temperature}"
    raise ValueError(msg)
  if not (0.0 <= annealing_fraction <= 1.0):
    msg = f"annealing_fraction must be in [0, 1], got {annealing_fraction}"
    raise ValueError(msg)
  if num_iterations == 0:
    return jnp.zeros((0,), dtype=dtype)

  num_anneal = int(annealing_fraction * num_iterations)
  num_const = num_iterations - num_anneal
  parts: list[jax.Array] = []
  if num_anneal > 0:
    parts.append(jnp.linspace(temperature_init, temperature, num_anneal, dtype=dtype))
  if num_const > 0:
    parts.append(jnp.full((num_const,), temperature, dtype=dtype))
  return jnp.concatenate(parts, axis=0)


def color_graph(
  edge_idx: Int[Array, "... L K"],
  mask_ij: Float[Array, "... L K"],
  *,
  key: jax.Array | None = None,
  max_iter: int = 100,
  num_colors: int | None = None,
) -> Int[Array, "... L"]:
  """Stochastic graph coloring with ``num_colors`` (default ``K + 2``) colors (``potts.py:548-575``).

  Uses ``jax.lax.while_loop`` (allowlisted in ``tests/lint/l_drv_allowlist.toml`` with
  ``reason = "sequential_dependency"``) and per-sample keys via ``jax.lax.map`` so
  batched ``(B, L, K)`` coloring matches individual ``(1, L, K)`` runs bit-for-bit.
  """
  unbatched = edge_idx.ndim == 2
  if unbatched:
    e_b = edge_idx[None, :, :]
    m_b = mask_ij[None, :, :]
  else:
    e_b = edge_idx
    m_b = mask_ij

  batch_size, seq_len, num_k = e_b.shape
  eff_colors = num_k + 2 if num_colors is None else int(num_colors)
  if eff_colors < 1:
    msg = f"num_colors must be >= 1, got {eff_colors}"
    raise ValueError(msg)
  batch_keys = _normalize_batch_keys(key, batch_size)

  def _draw_color_streams(k: jax.Array) -> tuple[Int[Array, " L"], Float[Array, "I L"]]:
    k_init, k_loop = jax.random.split(k, 2)
    s0 = jax.random.randint(k_init, (seq_len,), 0, eff_colors, dtype=jnp.int32)
    u_seq = jax.random.uniform(k_loop, (max_iter, seq_len), dtype=jnp.float32)
    return s0, u_seq

  s_init, u_all = jax.lax.map(_draw_color_streams, batch_keys)  # (B, L), (B, max_iter, L)
  u_steps = jnp.swapaxes(u_all, 0, 1)  # (max_iter, B, L)

  ix = jnp.arange(seq_len, dtype=jnp.int32)[None, :, None]
  non_self_mask = (m_b.astype(jnp.float32) * (e_b != ix).astype(jnp.float32))[..., None]

  def _clashes_and_logits(
    s_cur: Int[Array, "B L"],
  ) -> tuple[Float[Array, "B L"], Float[Array, "B L C"]]:
    o_i = jax.nn.one_hot(s_cur, eff_colors, dtype=jnp.float32)
    n_i = jnp.sum(non_self_mask * _collect_neighbors(o_i, e_b), axis=2)  # (B, L, eff_colors)
    clashes = jnp.sum(o_i * n_i, axis=-1)  # (B, L)
    logits = jnp.where(n_i > 0, jnp.asarray(-jnp.inf, dtype=jnp.float32), n_i)
    return clashes, logits

  init_clashes, _ = _clashes_and_logits(s_init)
  init_has_clashes = jnp.any(init_clashes > 0)

  def _cond_fn(state: tuple[Int[Array, "B L"], Int[Array, ""], Bool[Array, ""]]) -> Bool[Array, ""]:
    _, step_i, has_clashes = state
    return has_clashes & (step_i < max_iter)

  def _body_fn(
    state: tuple[Int[Array, "B L"], Int[Array, ""], Bool[Array, ""]],
  ) -> tuple[Int[Array, "B L"], Int[Array, ""], Bool[Array, ""]]:
    s_cur, step_i, _ = state
    clashes, logits = _clashes_and_logits(s_cur)
    s_new = _sample_color_from_logits(logits, u_steps[step_i])
    s_next = jnp.where(clashes > 0, s_new, s_cur)
    next_clashes, _ = _clashes_and_logits(s_next)
    return s_next, step_i + 1, jnp.any(next_clashes > 0)

  s_final, _, _ = jax.lax.while_loop(
    _cond_fn,
    _body_fn,
    (s_init, jnp.asarray(0, dtype=jnp.int32), init_has_clashes),
  )
  return s_final[0] if unbatched else s_final


def init_sampling_masks(
  logits_init: Float[Array, "B L C"],
  *,
  mask_sample: Float[Array, "B L"]
  | Float[Array, "B L C"]
  | Bool[Array, "B L"]
  | Bool[Array, "B L C"]
  | None = None,
  S: Int[Array, "B L"] | None = None,  # noqa: N803
  ban_tokens: Sequence[int] | None = None,
  omit_mask: Bool[Array, "B L C"] | Bool[Array, "L C"] | None = None,
  pos_restrict_aatype: tuple[Bool[Array, "B L"], Bool[Array, "B L C"]] | None = None,
  ban_unknown: bool = True,
  key: jax.Array | None = None,
  u_init: Float[Array, "B L"] | None = None,
) -> tuple[Bool[Array, "B L C"], Bool[Array, "B L"], Int[Array, "B L"]]:
  """Build sampling masks and initialize sequence with exact ``-inf`` masking.

  Ports ``potts.py:791-861`` with Owner Decision A5: banned states receive exact
  ``-inf`` logits rather than a finite ``+1000 * mask_S`` offset.

  Returns
  -------
  tuple[Bool[Array, "B L C"], Bool[Array, "B L"], Int[Array, "B L"]]
    ``(mask_S, mask_mutatable, S_init)`` where ``mask_S`` marks allowed tokens,
    ``mask_mutatable`` marks sites with ``> 1`` allowed tokens, and singleton sites
    (``sum(mask_S) == 1``) are clamped to their sole allowed token.
  """
  batch_size, seq_len, num_states = logits_init.shape
  if S is None and mask_sample is not None:
    msg = "To use masked sampling (mask_sample != None), please provide an initial S"
    raise ValueError(msg)

  s_base = jnp.zeros((batch_size, seq_len), dtype=jnp.int32) if S is None else S.astype(jnp.int32)

  if mask_sample is None:
    mask_s = jnp.ones((batch_size, seq_len, num_states), dtype=jnp.bool_)
  elif mask_sample.ndim == 2:
    ms_bool = jnp.broadcast_to(
      mask_sample.astype(jnp.bool_)[..., None],
      (batch_size, seq_len, num_states),
    )
    o_init = jax.nn.one_hot(s_base, num_states, dtype=jnp.bool_)
    mask_s = ms_bool | o_init
  elif mask_sample.ndim == 3:
    ms_bool = jnp.broadcast_to(mask_sample.astype(jnp.bool_), (batch_size, seq_len, num_states))
    o_init = jax.nn.one_hot(s_base, num_states, dtype=jnp.bool_)
    mask_zero = ~jnp.any(ms_bool, axis=-1, keepdims=True)
    mask_s = ms_bool | (mask_zero & o_init)
  else:
    msg = f"Expected 2D or 3D mask_sample, got ndim={mask_sample.ndim}"
    raise ValueError(msg)

  if pos_restrict_aatype is not None:
    restrict_pos, allowed_aa = pos_restrict_aatype
    rp = jnp.broadcast_to(
      restrict_pos.astype(jnp.bool_)[..., None],
      (batch_size, seq_len, num_states),
    )
    aa = jnp.broadcast_to(allowed_aa.astype(jnp.bool_), (batch_size, seq_len, num_states))
    mask_s = jnp.where(rp, aa, mask_s)

  if ban_unknown and num_states >= _STANDARD_AA_COUNT + 1:
    mask_s = mask_s.at[:, :, _STANDARD_AA_COUNT:].set(False)

  if ban_tokens is not None:
    ban_idx = jnp.asarray(list(ban_tokens), dtype=jnp.int32)
    if ban_idx.size > 0:
      mask_s = mask_s.at[:, :, ban_idx].set(False)

  if omit_mask is not None:
    om = omit_mask.astype(jnp.bool_)
    if om.ndim == 2:
      om = jnp.broadcast_to(om[None, :, :], (batch_size, seq_len, num_states))
    mask_s = mask_s & (~om)

  allowed_count = jnp.sum(mask_s.astype(jnp.int32), axis=-1)  # (B, L)
  mask_mutatable = allowed_count > 1

  if u_init is None:
    batch_keys = _normalize_batch_keys(key, batch_size)
    u_init = jax.lax.map(
      lambda k: jax.random.uniform(k, (seq_len,), dtype=logits_init.dtype),
      batch_keys,
    )

  has_allowed = allowed_count[..., None] > 0
  safe_mask = jnp.where(has_allowed, mask_s, jax.nn.one_hot(s_base, num_states, dtype=jnp.bool_))
  logits_masked = jnp.where(safe_mask, logits_init, jnp.asarray(-jnp.inf, dtype=logits_init.dtype))
  s_drawn = _categorical_from_logits(logits_masked, u_init)

  s_out = jnp.where(mask_mutatable, s_drawn, s_base)
  singleton_tok = jnp.argmax(mask_s.astype(jnp.int32), axis=-1).astype(jnp.int32)
  s_out = jnp.where(allowed_count == 1, singleton_tok, s_out)
  return mask_s, mask_mutatable, s_out


def potts_proposal_gibbs(
  S: Int[Array, "B L"],  # noqa: N803
  h: Float[Array, "B L C"],
  J: Float[Array, "B L K C C"],  # noqa: N803
  edge_idx: Int[Array, "B L K"],
  mask_i: Float[Array, "B L"],
  mask_ij: Float[Array, "B L K"],
  safe_mask: Bool[Array, "B L C"],
  *,
  temperature: Float[Array, ""] | float = 1.0,
  c_complexity: Int[Array, "B L"] | None = None,
  lcp_w: int = 30,
  lcp_entropy_min: float = 2.32,
  lcp_min_coverage: float = 0.9,
  lcp_method: str = "naive",
  differentiable_penalty: bool = True,
) -> tuple[Float[Array, " B"], Float[Array, "B L C"]]:
  """Chromatic Gibbs local conditional proposal with exact ``-inf`` masking (``potts.py:864-881``)."""
  u_tot, u_i = compute_potts_energy(S, h, J, edge_idx, mask_i=mask_i, mask_ij=mask_ij)
  num_states = h.shape[-1]

  if c_complexity is not None:
    if differentiable_penalty:
      u_pen, grad_lcp = complexity_lcp(
        S,
        c_complexity,
        w=lcp_w,
        entropy_min=lcp_entropy_min,
        method=lcp_method,
        min_coverage=lcp_min_coverage,
        num_states=num_states,
        dtype=u_i.dtype,
        return_grad=True,
      )
      u_i = u_i + 0.5 * grad_lcp
    else:
      u_pen = complexity_lcp(
        S,
        c_complexity,
        w=lcp_w,
        entropy_min=lcp_entropy_min,
        method=lcp_method,
        min_coverage=lcp_min_coverage,
        num_states=num_states,
        dtype=u_i.dtype,
        return_grad=False,
      )
    u_tot = u_tot + u_pen

  logits = -u_i / jnp.asarray(temperature, dtype=u_i.dtype)
  logits_masked = jnp.where(safe_mask, logits, jnp.asarray(-jnp.inf, dtype=u_i.dtype))
  logp_i = jax.nn.log_softmax(logits_masked, axis=-1)
  return u_tot, logp_i


def potts_proposal_dlmc(
  S: Int[Array, "B L"],  # noqa: N803
  h: Float[Array, "B L C"],
  J: Float[Array, "B L K C C"],  # noqa: N803
  edge_idx: Int[Array, "B L K"],
  mask_i: Float[Array, "B L"],
  mask_ij: Float[Array, "B L K"],
  safe_mask: Bool[Array, "B L C"],
  *,
  temperature: Float[Array, ""] | float = 1.0,
  dt: float = 0.1,
  balancing_func: Literal["sigmoid", "sqrt"] = "sigmoid",
  c_complexity: Int[Array, "B L"] | None = None,
  lcp_w: int = 30,
  lcp_entropy_min: float = 2.32,
  lcp_min_coverage: float = 0.9,
  lcp_method: str = "naive",
  differentiable_penalty: bool = True,
) -> tuple[Float[Array, " B"], Float[Array, "B L C"]]:
  """Discrete Langevin Monte Carlo (DLMC) proposal with exact ``-inf`` masking (``potts.py:884-943``).

  For ``balancing_func="sigmoid"``, uses the exact identity
  ``log(sigmoid(logP_j - logP_i)) - logP_j == -logaddexp(logP_i, logP_j)``
  so banned states (``logP_j = -inf``) never trigger ``-inf - (-inf) = NaN`` and
  maintain exact ``logP_ij = -inf`` (zero transition probability) at any temperature.
  """
  u_tot, u_i = compute_potts_energy(S, h, J, edge_idx, mask_i=mask_i, mask_ij=mask_ij)
  num_states = h.shape[-1]
  dtype = u_i.dtype

  if c_complexity is not None:
    if differentiable_penalty:
      u_pen, grad_lcp = complexity_lcp(
        S,
        c_complexity,
        w=lcp_w,
        entropy_min=lcp_entropy_min,
        method=lcp_method,
        min_coverage=lcp_min_coverage,
        num_states=num_states,
        dtype=dtype,
        return_grad=True,
      )
      grad_cur = jnp.take_along_axis(grad_lcp, S[..., None], axis=-1)
      u_i = u_i + (grad_lcp - grad_cur)
    else:
      u_pen = complexity_lcp(
        S,
        c_complexity,
        w=lcp_w,
        entropy_min=lcp_entropy_min,
        method=lcp_method,
        min_coverage=lcp_min_coverage,
        num_states=num_states,
        dtype=dtype,
        return_grad=False,
      )
    u_tot = u_tot + u_pen

  logits = -u_i / jnp.asarray(temperature, dtype=dtype)
  logits_masked = jnp.where(safe_mask, logits, jnp.asarray(-jnp.inf, dtype=dtype))
  logp_j = jax.nn.log_softmax(logits_masked, axis=-1)
  logp_i = jnp.take_along_axis(logp_j, S[..., None], axis=-1)  # (B, L, 1)

  if balancing_func == "sigmoid":
    log_rate = -jnp.logaddexp(logp_i, logp_j)
    rate = jnp.exp(log_rate)
  elif balancing_func == "sqrt":
    safe_logp_j = jnp.where(safe_mask, logp_j, jnp.asarray(0.0, dtype=dtype))
    rate = jnp.exp(-0.5 * (safe_logp_j + logp_i))
  else:
    msg = f"Unsupported balancing_func {balancing_func!r}; expected 'sigmoid' or 'sqrt'"
    raise ValueError(msg)

  dt_val = jnp.asarray(dt, dtype=dtype)
  jump_factor = jnp.maximum(-jnp.expm1(-dt_val * rate), jnp.asarray(1e-30, dtype=dtype))
  neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
  zero = jnp.asarray(0.0, dtype=dtype)
  off_diag_logp = jnp.where(safe_mask, logp_j + jnp.log(jump_factor), neg_inf)

  is_cur = jax.nn.one_hot(S, num_states, dtype=jnp.bool_)
  off_diag_prob = jnp.where(is_cur | (~safe_mask), zero, jnp.exp(off_diag_logp))
  p_flip = jnp.sum(off_diag_prob, axis=-1, keepdims=True)

  logp_ii = jnp.log(jnp.clip(1.0 - p_flip, min=1e-5))
  logp_ij = jnp.where(is_cur, logp_ii, off_diag_logp)
  return u_tot, logp_ij


def _resolve_sparse_graph(
  j_raw: Float[Array, "B L K C C"],
  e_raw: Int[Array, "B L K"] | None,
  mi_raw: Float[Array, "B L"] | None,
  mij_raw: Float[Array, "B L K"] | None,
  in_batch: int,
  seq_len: int,
  dtype: jnp.dtype,
) -> tuple[
  Float[Array, "B L K C C"],
  Int[Array, "B L K"],
  Float[Array, "B L"],
  Float[Array, "B L K"],
]:
  """Resolve dense/sparse couplings and default node/edge masks."""
  if e_raw is None:
    if j_raw.shape[2] != seq_len:
      msg = f"edge_idx is required for sparse J with shape {j_raw.shape} and L={seq_len}"
      raise ValueError(msg)
    ar = jnp.arange(seq_len, dtype=jnp.int32)[None, None, :]
    e_b = jnp.broadcast_to(ar, (in_batch, seq_len, seq_len))
    j_b = j_raw
  elif j_raw.shape[2] == seq_len and e_raw.shape[2] != seq_len:
    e_b = e_raw.astype(jnp.int32)
    j_b = dense_to_sparse_potts_couplings(j_raw, e_b)
  else:
    e_b = e_raw.astype(jnp.int32)
    j_b = j_raw

  mi_b = jnp.ones((in_batch, seq_len), dtype=dtype) if mi_raw is None else mi_raw.astype(dtype)
  if mij_raw is None:
    row_idx = jnp.arange(seq_len, dtype=jnp.int32)[None, :, None]
    non_self = (e_b != row_idx).astype(dtype)
    mij_b = non_self * mi_b[:, :, None] * _collect_neighbors(mi_b, e_b)
  else:
    mij_b = mij_raw.astype(dtype)
  return j_b, e_b, mi_b, mij_b


class _NormalizedPottsInputs(NamedTuple):
  """Batched, broadcast Potts inputs ready for sampling."""

  h: Float[Array, "B L C"]
  j: Float[Array, "B L K C C"]
  edge_idx: Int[Array, "B L K"]
  mask_i: Float[Array, "B L"]
  mask_ij: Float[Array, "B L K"]
  s_init: Int[Array, "B L"] | None
  mask_sample: jax.Array | None
  omit_mask: Bool[Array, "B L C"] | None
  pos_restrict: tuple[Bool[Array, "B L"], Bool[Array, "B L C"]] | None
  c_complexity: Int[Array, "B L"] | None
  edge_idx_coloring: Int[Array, "B L Kc"]
  mask_ij_coloring: Float[Array, "B L Kc"]
  squeeze_output: bool


def _normalize_potts_inputs(
  h: Float[Array, "... L C"],
  j: Float[Array, "... L K C C"],
  edge_idx: Int[Array, "... L K"] | None,
  mask_i: Float[Array, "... L"] | None,
  mask_ij: Float[Array, "... L K"] | None,
  *,
  s_in: Int[Array, "... L"] | None,
  mask_sample: Float[Array, "..."] | Bool[Array, "..."] | None,
  num_samples: int | None,
  regularization: Literal["LCP"] | None,
  asym_id: Int[Array, "... L"] | None,
  omit_aa: Sequence[str] | str | None,
  omit_aa_per_position: Mapping[int, str | Sequence[str]] | None,
  omit_mask: Bool[Array, "... L C"] | None,
  pos_restrict_aatype: tuple[Bool[Array, "... L"], Bool[Array, "... L C"]] | None,
  alphabet: str,
  edge_idx_coloring: Int[Array, "... L Kc"] | None,
  mask_ij_coloring: Float[Array, "... L Kc"] | None,
) -> _NormalizedPottsInputs:
  """Normalize unbatched/batched and dense/sparse Potts inputs to ``(B, L, ...)``."""
  unbatched = h.ndim == 2
  squeeze_output = unbatched and num_samples is None

  def _add_batch(x: jax.Array | None) -> jax.Array | None:
    return None if x is None else (x[None, ...] if unbatched else x)

  h_b = h[None, :, :] if unbatched else h
  j_raw = j[None, ...] if unbatched else j
  in_batch, seq_len, num_states = h_b.shape
  dtype = h_b.dtype
  batch_size = _resolve_batch_size(in_batch, num_samples)

  j_b, e_b, mi_b, mij_b = _resolve_sparse_graph(
    j_raw,
    _add_batch(edge_idx),
    _add_batch(mask_i),
    _add_batch(mask_ij),
    in_batch,
    seq_len,
    dtype,
  )
  num_k = e_b.shape[2]

  h_b = jnp.broadcast_to(h_b, (batch_size, seq_len, num_states))
  j_b = jnp.broadcast_to(j_b, (batch_size, seq_len, num_k, num_states, num_states))
  e_b = jnp.broadcast_to(e_b, (batch_size, seq_len, num_k))
  mi_b = jnp.broadcast_to(mi_b, (batch_size, seq_len))
  mij_b = jnp.broadcast_to(mij_b, (batch_size, seq_len, num_k))

  s_raw = _add_batch(s_in)
  ms_raw = _add_batch(mask_sample)
  s_b = None if s_raw is None else jnp.broadcast_to(s_raw.astype(jnp.int32), (batch_size, seq_len))
  ms_b = (
    None
    if ms_raw is None
    else jnp.broadcast_to(
      ms_raw,
      (batch_size, seq_len) if ms_raw.ndim == 2 else (batch_size, seq_len, num_states),
    )
  )
  combined_omit = _merge_omit_masks(
    batch_size,
    seq_len,
    num_states,
    omit_aa=omit_aa,
    omit_aa_per_position=omit_aa_per_position,
    omit_mask=_add_batch(omit_mask),
    alphabet=alphabet,
  )
  pr_b = (
    None
    if pos_restrict_aatype is None
    else (
      jnp.broadcast_to(
        (pos_restrict_aatype[0][None, :] if unbatched else pos_restrict_aatype[0]).astype(
          jnp.bool_,
        ),
        (batch_size, seq_len),
      ),
      jnp.broadcast_to(
        (pos_restrict_aatype[1][None, :, :] if unbatched else pos_restrict_aatype[1]).astype(
          jnp.bool_,
        ),
        (batch_size, seq_len, num_states),
      ),
    )
  )

  asym_raw = _add_batch(asym_id)
  c_complexity: Int[Array, "B L"] | None = None
  if regularization == "LCP":
    asym_b = (
      jnp.zeros((batch_size, seq_len), dtype=jnp.int32)
      if asym_raw is None
      else jnp.broadcast_to(asym_raw.astype(jnp.int32), (batch_size, seq_len))
    )
    c_complexity = compute_lcp_chain_ids(asym_b, mi_b)

  ec_raw = _add_batch(edge_idx_coloring)
  mc_raw = _add_batch(mask_ij_coloring)
  e_col = (
    e_b
    if ec_raw is None
    else jnp.broadcast_to(ec_raw.astype(jnp.int32), (batch_size, seq_len, ec_raw.shape[2]))
  )
  m_col = (
    mij_b
    if mc_raw is None
    else jnp.broadcast_to(mc_raw.astype(dtype), (batch_size, seq_len, mc_raw.shape[2]))
  )
  return _NormalizedPottsInputs(
    h=h_b,
    j=j_b,
    edge_idx=e_b,
    mask_i=mi_b,
    mask_ij=mij_b,
    s_init=s_b,
    mask_sample=ms_b,
    omit_mask=combined_omit,
    pos_restrict=pr_b,
    c_complexity=c_complexity,
    edge_idx_coloring=e_col,
    mask_ij_coloring=m_col,
    squeeze_output=squeeze_output,
  )


def _resolve_batch_size(in_batch: int, num_samples: int | None) -> int:
  if num_samples is None:
    return in_batch
  if num_samples < 1:
    msg = f"num_samples must be >= 1, got {num_samples}"
    raise ValueError(msg)
  if in_batch in {1, num_samples}:
    return num_samples
  msg = f"Input batch size {in_batch} conflicts with num_samples={num_samples}"
  raise ValueError(msg)


def _merge_omit_masks(
  batch_size: int,
  seq_len: int,
  num_states: int,
  *,
  omit_aa: Sequence[str] | str | None,
  omit_aa_per_position: Mapping[int, str | Sequence[str]] | None,
  omit_mask: Bool[Array, "B L C"] | None,
  alphabet: str,
) -> Bool[Array, "B L C"] | None:
  combined: jax.Array | None = None
  if omit_aa is not None or omit_aa_per_position is not None:
    letter_omit = build_omit_mask_from_letters(
      seq_len,
      omit_aa=omit_aa,
      omit_aa_per_position=omit_aa_per_position,
      alphabet=alphabet,
    )
    if letter_omit.shape[-1] != num_states:
      msg = f"Alphabet length {letter_omit.shape[-1]} does not match h state dim {num_states}"
      raise ValueError(msg)
    combined = jnp.broadcast_to(letter_omit[None, :, :], (batch_size, seq_len, num_states))
  if omit_mask is not None:
    om_b = jnp.broadcast_to(omit_mask.astype(jnp.bool_), (batch_size, seq_len, num_states))
    combined = om_b if combined is None else (combined | om_b)
  return combined


def _prepare_sampler_noise(
  batch_size: int,
  seq_len: int,
  num_iterations: int,
  dtype: jnp.dtype,
  *,
  proposal: Literal["dlmc", "chromatic"],
  edge_idx_coloring: Int[Array, "B L Kc"],
  mask_ij_coloring: Float[Array, "B L Kc"],
  coloring_max_iter: int,
  num_colors: int | None,
  key: jax.Array | None,
  noise: PottsSamplerNoise | None,
) -> tuple[Float[Array, "B L"], Float[Array, "T B L"], Float[Array, "T B"], Int[Array, "B L"]]:
  """Draw per-sample noise streams (or unpack injected :class:`PottsSamplerNoise`)."""
  batch_keys = _normalize_batch_keys(key, batch_size)

  def _draw_per_sample(
    k: jax.Array,
  ) -> tuple[jax.Array, Float[Array, " L"], Float[Array, "T L"], Float[Array, " T"]]:
    k_col, k_init, k_prop, k_mh = jax.random.split(k, 4)
    u_i = jax.random.uniform(k_init, (seq_len,), dtype=dtype)
    u_p = jax.random.uniform(k_prop, (num_iterations, seq_len), dtype=dtype)
    u_m = jax.random.uniform(k_mh, (num_iterations,), dtype=dtype)
    return k_col, u_i, u_p, u_m

  k_color_batch, u_init_use, u_prop_gen, u_mh_gen = jax.lax.map(_draw_per_sample, batch_keys)
  u_prop_steps = jnp.swapaxes(u_prop_gen, 0, 1)  # (T, B, L)
  u_mh_steps = jnp.swapaxes(u_mh_gen, 0, 1)  # (T, B)

  if noise is not None and noise.u_init is not None:
    u_init_in = noise.u_init[None, :] if noise.u_init.ndim == 1 else noise.u_init
    u_init_use = jnp.broadcast_to(u_init_in.astype(dtype), (batch_size, seq_len))
  if noise is not None and noise.u_prop is not None:
    u_prop_in = noise.u_prop[:, None, :] if noise.u_prop.ndim == 2 else noise.u_prop
    u_prop_steps = jnp.broadcast_to(u_prop_in.astype(dtype), (num_iterations, batch_size, seq_len))
  if noise is not None and noise.u_mh is not None:
    u_mh_in = noise.u_mh[:, None] if noise.u_mh.ndim == 1 else noise.u_mh
    u_mh_steps = jnp.broadcast_to(u_mh_in.astype(dtype), (num_iterations, batch_size))

  if proposal == "chromatic":
    if noise is not None and noise.color_schedule is not None:
      cs = noise.color_schedule.astype(jnp.int32)
      color_schedule = jnp.broadcast_to(cs[None, :] if cs.ndim == 1 else cs, (batch_size, seq_len))
    else:
      color_schedule = color_graph(
        edge_idx_coloring,
        mask_ij_coloring,
        key=k_color_batch,
        max_iter=coloring_max_iter,
        num_colors=num_colors,
      )
  else:
    color_schedule = jnp.zeros((batch_size, seq_len), dtype=jnp.int32)

  return u_init_use, u_prop_steps, u_mh_steps, color_schedule


def _validate_sample_potts_args(
  proposal: str,
  regularization: str | None,
  num_sweeps: int,
  thin_sweeps: int,
) -> None:
  if proposal not in ("dlmc", "chromatic"):
    msg = f"Unsupported proposal {proposal!r}; expected 'dlmc' or 'chromatic'"
    raise ValueError(msg)
  if regularization not in (None, "LCP"):
    msg = f"Unsupported regularization {regularization!r}; expected None or 'LCP'"
    raise ValueError(msg)
  if num_sweeps < 0:
    msg = f"num_sweeps must be non-negative, got {num_sweeps}"
    raise ValueError(msg)
  if thin_sweeps < 1:
    msg = f"thin_sweeps must be >= 1, got {thin_sweeps}"
    raise ValueError(msg)


def _format_sample_potts_outputs(
  s_final: Int[Array, "B L"],
  u_final: Float[Array, " B"],
  traj: tuple[Int[Array, "T B L"], Float[Array, "T B"]] | None,
  *,
  return_trajectory: bool,
  thin_sweeps: int,
  squeeze_output: bool,
) -> (
  tuple[Int[Array, "... L"], Float[Array, "..."]]
  | tuple[
    Int[Array, "... L"],
    Float[Array, "..."],
    Int[Array, "T ... L"],
    Float[Array, "T ..."],
  ]
):
  if return_trajectory:
    assert traj is not None  # noqa: S101
    s_traj = traj[0][::thin_sweeps]
    u_traj = traj[1][::thin_sweeps]
    if squeeze_output:
      return s_final[0], u_final[0], s_traj[:, 0, :], u_traj[:, 0]
    return s_final, u_final, s_traj, u_traj
  if squeeze_output:
    return s_final[0], u_final[0]
  return s_final, u_final


def sample_potts(
  h: Float[Array, "... L C"],
  J: Float[Array, "... L K C C"],  # noqa: N803
  edge_idx: Int[Array, "... L K"] | None = None,
  mask_i: Float[Array, "... L"] | None = None,
  mask_ij: Float[Array, "... L K"] | None = None,
  *,
  S: Int[Array, "... L"] | None = None,  # noqa: N803
  mask_sample: Float[Array, "..."] | Bool[Array, "..."] | None = None,
  num_samples: int | None = None,
  num_sweeps: int = 500,
  temperature: float = 0.01,
  temperature_init: float = 1.0,
  annealing_fraction: float = 0.8,
  proposal: Literal["dlmc", "chromatic"] = "dlmc",
  dt: float = 0.1,
  balancing_func: Literal["sigmoid", "sqrt"] = "sigmoid",
  rejection_step: bool = False,
  regularization: Literal["LCP"] | None = None,
  asym_id: Int[Array, "... L"] | None = None,
  lcp_w: int = 30,
  lcp_entropy_min: float = 2.32,
  lcp_min_coverage: float = 0.9,
  lcp_method: str = "naive",
  differentiable_penalty: bool = True,
  omit_aa: Sequence[str] | str | None = None,
  omit_aa_per_position: Mapping[int, str | Sequence[str]] | None = None,
  omit_mask: Bool[Array, "... L C"] | None = None,
  ban_tokens: Sequence[int] | None = None,
  pos_restrict_aatype: tuple[Bool[Array, "... L"], Bool[Array, "... L C"]] | None = None,
  alphabet: str = AMINX21_ALPHABET,
  ban_unknown: bool = True,
  edge_idx_coloring: Int[Array, "... L Kc"] | None = None,
  mask_ij_coloring: Float[Array, "... L Kc"] | None = None,
  coloring_max_iter: int = 100,
  num_colors: int | None = None,
  return_trajectory: bool = False,
  thin_sweeps: int = 1,
  key: jax.Array | None = None,
  noise: PottsSamplerNoise | None = None,
) -> (
  tuple[Int[Array, "... L"], Float[Array, "..."]]
  | tuple[
    Int[Array, "... L"],
    Float[Array, "..."],
    Int[Array, "T ... L"],
    Float[Array, "T ..."],
  ]
):
  """Sample sequences from a Caliby Potts model via DLMC or Chromatic Gibbs.

  Vectorizes ``num_samples`` natively over the explicit ``(B, L)`` batch axis inside
  ``jax.lax.scan`` (allowlisted in ``tests/lint/l_drv_allowlist.toml`` with
  ``reason = "sequential_dependency"``) with zero ``jax.vmap``.
  """
  _validate_sample_potts_args(proposal, regularization, num_sweeps, thin_sweeps)

  inp = _normalize_potts_inputs(
    h,
    J,
    edge_idx,
    mask_i,
    mask_ij,
    s_in=S,
    mask_sample=mask_sample,
    num_samples=num_samples,
    regularization=regularization,
    asym_id=asym_id,
    omit_aa=omit_aa,
    omit_aa_per_position=omit_aa_per_position,
    omit_mask=omit_mask,
    pos_restrict_aatype=pos_restrict_aatype,
    alphabet=alphabet,
    edge_idx_coloring=edge_idx_coloring,
    mask_ij_coloring=mask_ij_coloring,
  )
  batch_size, seq_len, num_states = inp.h.shape
  dtype = inp.h.dtype

  effective_num_colors = (
    (int(num_colors) if num_colors is not None else int(inp.edge_idx_coloring.shape[2]) + 2)
    if proposal == "chromatic"
    else 1
  )
  num_iterations = effective_num_colors * num_sweeps

  u_init_use, u_prop_steps, u_mh_steps, color_schedule = _prepare_sampler_noise(
    batch_size,
    seq_len,
    num_iterations,
    dtype,
    proposal=proposal,
    edge_idx_coloring=inp.edge_idx_coloring,
    mask_ij_coloring=inp.mask_ij_coloring,
    coloring_max_iter=coloring_max_iter,
    num_colors=effective_num_colors if proposal == "chromatic" else None,
    key=key,
    noise=noise,
  )

  mask_s, mask_mutatable, s_init = init_sampling_masks(
    -inp.h,
    mask_sample=inp.mask_sample,
    S=inp.s_init,
    ban_tokens=ban_tokens,
    omit_mask=inp.omit_mask,
    pos_restrict_aatype=inp.pos_restrict,
    ban_unknown=ban_unknown,
    u_init=u_init_use,
  )
  safe_mask = jnp.where(
    jnp.any(mask_s, axis=-1, keepdims=True),
    mask_s,
    jax.nn.one_hot(s_init, num_states, dtype=jnp.bool_),
  )

  temperatures = build_temperature_schedule(
    num_iterations,
    temperature=temperature,
    temperature_init=temperature_init,
    annealing_fraction=annealing_fraction,
    dtype=dtype,
  )
  step_indices = jnp.arange(num_iterations, dtype=jnp.int32)
  zero = jnp.zeros((), dtype=dtype)

  def _eval_proposal(
    s_cur: Int[Array, "B L"],
    temp_i: Float[Array, ""],
  ) -> tuple[Float[Array, " B"], Float[Array, "B L C"]]:
    if proposal == "chromatic":
      return potts_proposal_gibbs(
        s_cur,
        inp.h,
        inp.j,
        inp.edge_idx,
        inp.mask_i,
        inp.mask_ij,
        safe_mask,
        temperature=temp_i,
        c_complexity=inp.c_complexity,
        lcp_w=lcp_w,
        lcp_entropy_min=lcp_entropy_min,
        lcp_min_coverage=lcp_min_coverage,
        lcp_method=lcp_method,
        differentiable_penalty=differentiable_penalty,
      )
    return potts_proposal_dlmc(
      s_cur,
      inp.h,
      inp.j,
      inp.edge_idx,
      inp.mask_i,
      inp.mask_ij,
      safe_mask,
      temperature=temp_i,
      dt=dt,
      balancing_func=balancing_func,
      c_complexity=inp.c_complexity,
      lcp_w=lcp_w,
      lcp_entropy_min=lcp_entropy_min,
      lcp_min_coverage=lcp_min_coverage,
      lcp_method=lcp_method,
      differentiable_penalty=differentiable_penalty,
    )

  def _scan_step(
    s_cur: Int[Array, "B L"],
    step_in: tuple[Int[Array, ""], Float[Array, ""], Float[Array, "B L"], Float[Array, " B"]],
  ) -> tuple[Int[Array, "B L"], tuple[Int[Array, "B L"], Float[Array, " B"]] | None]:
    step_i, temp_i, u_prop_i, u_mh_i = step_in
    mask_update = (
      (color_schedule == (step_i % effective_num_colors)) & mask_mutatable
      if proposal == "chromatic"
      else mask_mutatable
    )
    u_cur, logp_cur = _eval_proposal(s_cur, temp_i)
    s_cand = jnp.where(mask_update, _categorical_from_logits(logp_cur, u_prop_i), s_cur)

    if rejection_step:
      u_new, logp_new = _eval_proposal(s_cand, temp_i)
      logp_bwd = jnp.take_along_axis(logp_new, s_cur[..., None], axis=-1)[..., 0]
      logp_fwd = jnp.take_along_axis(logp_cur, s_cand[..., None], axis=-1)[..., 0]
      flux_bwd = -u_new / temp_i + jnp.sum(jnp.where(mask_update, logp_bwd, zero), axis=1)
      flux_fwd = -u_cur / temp_i + jnp.sum(jnp.where(mask_update, logp_fwd, zero), axis=1)
      acc_prob = jnp.exp(jnp.minimum(flux_bwd - flux_fwd, zero))
      s_next = jnp.where((u_mh_i < acc_prob)[:, None], s_cand, s_cur)
    else:
      s_next = s_cand

    return (s_next, (s_next, u_cur)) if return_trajectory else (s_next, None)

  s_final, traj = jax.lax.scan(
    _scan_step,
    s_init,
    (step_indices, temperatures, u_prop_steps, u_mh_steps),
  )
  u_final, _ = compute_potts_energy(
    s_final,
    inp.h,
    inp.j,
    inp.edge_idx,
    mask_i=inp.mask_i,
    mask_ij=inp.mask_ij,
  )
  return _format_sample_potts_outputs(
    s_final,
    u_final,
    traj,
    return_trajectory=return_trajectory,
    thin_sweeps=thin_sweeps,
    squeeze_output=inp.squeeze_output,
  )
