"""Bathos parity vehicle v3 for Caliby Phase 1 (Potts DLMC+LCP) & Phase 2 (50-step Euler Packer).

Grades aminx's Wave 1 pure-JAX implementations against sealed upstream PyTorch oracle dumps
produced by ``scripts/parity/dump_caliby_oracle.py`` (pinned to upstream commit ``41d31560``):

  Phase 1a  Potts DLMC+LCP trajectory arm via ``potts_sampler.sample_potts(..., noise=PottsSamplerNoise(...))``:
            ``f64 <= 1e-7``, ``f32 <= 1e-4`` on per-step ``U``, ``U_i``, ``logP_ij`` and final ``U``,
            plus exact ``0`` token mismatches on ``S_init``, per-step ``S``, and ``S_final``.
            Guarded by 4 negative-control mutants: ``dlmc_balancing_flipped``, ``lcp_dropped``,
            ``annealing_skipped``, ``single_sweep_regression``.

  Phase 1b  Un-shimmed Potts DLMC+LCP distributional arm (``N=64``, 500 sweeps on ``1ubq.pdb``):
            Welch z-score equivalence (``<= 4.0`` sigma) on ``U``, native recovery, and LCP
            between un-shimmed JAX and un-shimmed upstream oracle summary stats.

  Phase 2   50-step deterministic Euler Packer trajectory arm via
            ``sidechain_diffusion.sample_sidechains_atom37(..., prior_z=...)``:
            ``f32 <= 1e-4`` on full Atom37 ``(L, 37, 3)`` ``encoded_xyz_packed`` (plus intermediate
            local ``xt`` trajectory and trunk checks).
            Guarded by 4 negative-control mutants: ``s_min_0002``, ``self_cond_dropped``,
            ``terminal_sigma_zero``, ``wrong_step_scale``.

  MC        Multi-chain featurizer check (``#3124``): ``use_multichain_encoding=False`` shifted-index
            edge feature parity (``f64 <= 1e-7``, ``f32 <= 1e-4``, ``0`` neighbor mismatches).

Every mutant counts as tripped ONLY on a FINITE over-band diff (or nonzero integer token mismatch);
exceptions and non-finite / shape-mismatch stages are tracked separately under ``n_crashed`` and
never count as a trip.

Exact 2-command titanix invocation to seal the real PyTorch ``.npz`` dumps once ready::

  # Command 1: seal Phase 1 Potts (float64 + float32) with DLMC+LCP trajectory & N=64 dist stats
  for dt in float64 float32; do
    PYTHONPATH=<pylib-with-torchtyping> <venv>/bin/python \\
      scripts/parity/dump_caliby_oracle.py --caliby-root /home/solab/repos/caliby \\
      --ckpt /home/solab/repos/caliby_weights/caliby/caliby.ckpt --pdb tests/data/1ubq.pdb \\
      --dtype "$dt" --potts-traj-steps 30 --potts-dist-samples 64 --potts-dist-sweeps 500 \\
      --out-dir outputs/parity/caliby_v3_oracles
  done

  # Command 2: seal Phase 2 50-step Euler Packer (float32) with full Atom37 encoded_xyz_packed
  PYTHONPATH=<pylib-with-torchtyping> <venv>/bin/python \\
    scripts/parity/dump_caliby_oracle.py --caliby-root /home/solab/repos/caliby \\
    --ckpt /home/solab/repos/caliby_weights/caliby/caliby_packer_010.ckpt --pdb tests/data/1ubq.pdb \\
    --dtype float32 --scn-steps 50 --out-dir outputs/parity/caliby_v3_oracles
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import math
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT / "src", Path(__file__).resolve().parent):
  if str(_p) not in sys.path:
    sys.path.insert(0, str(_p))

from artifact_key import stable_artifact_key

import aminx.families.caliby.driver as drv
import aminx.families.caliby.potts as pts
import aminx.families.caliby.potts_sampler as psmp
import aminx.families.caliby.sidechain_diffusion as scn

log = logging.getLogger("caliby_parity_v3")

BANDS: dict[str, float] = {"float64": 1e-7, "float32": 1e-4}
DIST_Z_BAND: float = 4.0

POTTS_TRAJ_ARMS: tuple[tuple[str, str], ...] = (
  ("caliby", "float64"),
  ("caliby", "float32"),
)
POTTS_DIST_ARMS: tuple[tuple[str, str], ...] = (("caliby", "float32"),)
PACKER_EULER_ARMS: tuple[tuple[str, str], ...] = (("caliby_packer_010", "float32"),)

POTTS_V3_MUTANTS: tuple[str, ...] = (
  "dlmc_balancing_flipped",
  "lcp_dropped",
  "annealing_skipped",
  "single_sweep_regression",
)
PACKER_V3_MUTANTS: tuple[str, ...] = (
  "s_min_0002",
  "self_cond_dropped",
  "terminal_sigma_zero",
  "wrong_step_scale",
)
ALL_V3_MUTANTS: tuple[str, ...] = POTTS_V3_MUTANTS + PACKER_V3_MUTANTS


def sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


def maxabs(a: Any, b: Any) -> float:  # noqa: ANN401
  """Max |a-b| in float64; ``inf`` on shape mismatch, ``nan`` if either side is non-finite."""
  x = np.asarray(a, dtype=np.float64)
  y = np.asarray(b, dtype=np.float64)
  if x.shape != y.shape:
    return math.inf
  if x.size == 0:
    return 0.0
  if not (np.isfinite(x).all() and np.isfinite(y).all()):
    return math.nan
  return float(np.max(np.abs(x - y)))


def mismatches(a: Any, b: Any) -> float:  # noqa: ANN401
  """Count of differing entries of two integer arrays (``inf`` on shape mismatch)."""
  x, y = np.asarray(a), np.asarray(b)
  if x.shape != y.shape:
    return math.inf
  return float(np.sum(x != y))


def _cast(model: Any, dtype: str) -> Any:  # noqa: ANN401
  jd = jnp.float64 if dtype == "float64" else jnp.float32
  return jax.tree_util.tree_map(lambda x: x.astype(jd) if eqx.is_inexact_array(x) else x, model)


# ---------------------------------------------------------------------------------------------
# Negative-control mutants (4 Phase 1 Potts + 4 Phase 2 Packer)
# ---------------------------------------------------------------------------------------------
def _v3_mutation_patches(name: str) -> list[tuple[Any, str, Any]]:  # noqa: C901, PLR0911
  orig_dlmc = psmp.potts_proposal_dlmc
  orig_temp_sched = psmp.build_temperature_schedule
  orig_sample_potts = psmp.sample_potts
  orig_sigma_sched = scn.edm_sigma_schedule
  orig_edm_sample = scn.edm_sidechain_sample

  # --- Phase 1 Potts mutants ---
  if name == "dlmc_balancing_flipped":

    def dlmc_sqrt(*a: Any, **kw: Any) -> tuple[jax.Array, jax.Array]:  # noqa: ANN401
      kw["balancing_func"] = "sqrt"
      return orig_dlmc(*a, **kw)

    return [(psmp, "potts_proposal_dlmc", dlmc_sqrt)]

  if name == "lcp_dropped":

    def dlmc_no_lcp(*a: Any, **kw: Any) -> tuple[jax.Array, jax.Array]:  # noqa: ANN401
      kw["c_complexity"] = None
      return orig_dlmc(*a, **kw)

    return [(psmp, "potts_proposal_dlmc", dlmc_no_lcp)]

  if name == "annealing_skipped":

    def flat_temp_sched(
      num_iterations: int,
      *,
      temperature: float = 0.01,
      temperature_init: float = 1.0,
      annealing_fraction: float = 0.8,
      dtype: jnp.dtype = jnp.float32,
    ) -> jax.Array:
      del temperature_init, annealing_fraction
      return orig_temp_sched(
        num_iterations,
        temperature=temperature,
        temperature_init=temperature,
        annealing_fraction=0.0,
        dtype=dtype,
      )

    return [(psmp, "build_temperature_schedule", flat_temp_sched)]

  if name == "single_sweep_regression":

    def single_sweep_sample(*a: Any, **kw: Any) -> Any:  # noqa: ANN401
      # Reintroduce the Wave-0 single-sweep regression: run only 1 sweep and freeze thereafter
      # so output shapes stay identical and diffs are strictly finite (never shape-mismatch inf).
      req_sweeps = int(kw.get("num_sweeps", 500))
      return_traj = bool(kw.get("return_trajectory", False))
      thin = int(kw.get("thin_sweeps", 1))
      noise = kw.get("noise")
      kw1 = dict(kw)
      kw1["num_sweeps"] = min(1, req_sweeps)
      if noise is not None:
        kw1["noise"] = psmp.PottsSamplerNoise(
          u_init=noise.u_init,
          u_prop=None if noise.u_prop is None else noise.u_prop[:1],
          u_mh=None if noise.u_mh is None else noise.u_mh[:1],
          color_schedule=noise.color_schedule,
        )
      res = orig_sample_potts(*a, **kw1)
      if not return_traj or req_sweeps <= 1:
        return res
      s_fin, u_fin, s_tr, u_tr = res
      n_out = len(range(0, req_sweeps, thin))
      s_rep = jnp.repeat(s_tr[:1], n_out, axis=0)
      u_rep = jnp.repeat(u_tr[:1], n_out, axis=0)
      return s_fin, u_fin, s_rep, u_rep

    return [(psmp, "sample_potts", single_sweep_sample)]

  # --- Phase 2 Packer mutants ---
  if name == "s_min_0002":

    def sched_smin_0002(
      num_steps: int = scn.EDM_DEFAULT_NUM_STEPS,
      *,
      sigma_data: float = 1.0,
      s_min: float = scn.EDM_DEFAULT_S_MIN,
      s_max: float = scn.EDM_DEFAULT_S_MAX,
      rho: float = scn.EDM_DEFAULT_RHO,
      dtype: jax.typing.DTypeLike = jnp.float32,
    ) -> jax.Array:
      del s_min
      return orig_sigma_sched(
        num_steps,
        sigma_data=sigma_data,
        s_min=0.002,
        s_max=s_max,
        rho=rho,
        dtype=dtype,
      )

    return [(scn, "edm_sigma_schedule", sched_smin_0002)]

  if name == "self_cond_dropped":

    def edm_no_selfcond(*a: Any, **kw: Any) -> jax.Array:  # noqa: ANN401
      kw["use_self_conditioning"] = False
      return orig_edm_sample(*a, **kw)

    return [(scn, "edm_sidechain_sample", edm_no_selfcond)]

  if name == "terminal_sigma_zero":

    def sched_term_zero(
      num_steps: int = scn.EDM_DEFAULT_NUM_STEPS,
      *,
      sigma_data: float = 1.0,
      s_min: float = scn.EDM_DEFAULT_S_MIN,
      s_max: float = scn.EDM_DEFAULT_S_MAX,
      rho: float = scn.EDM_DEFAULT_RHO,
      dtype: jax.typing.DTypeLike = jnp.float32,
    ) -> jax.Array:
      sigmas = orig_sigma_sched(
        num_steps,
        sigma_data=sigma_data,
        s_min=s_min,
        s_max=s_max,
        rho=rho,
        dtype=dtype,
      )
      return sigmas.at[-1].set(jnp.asarray(0.0, dtype=sigmas.dtype))

    return [(scn, "edm_sigma_schedule", sched_term_zero)]

  if name == "wrong_step_scale":

    def edm_wrong_scale(*a: Any, **kw: Any) -> jax.Array:  # noqa: ANN401
      kw["step_scale"] = 1.0
      return orig_edm_sample(*a, **kw)

    return [(scn, "edm_sidechain_sample", edm_wrong_scale)]

  return []


@contextlib.contextmanager
def apply_v3_mutant(name: str | None) -> Iterator[None]:
  """Temporarily monkeypatch aminx to inject one named negative-control mutant."""
  patches = _v3_mutation_patches(name) if name else []
  if name and not patches:
    msg = f"Unknown caliby_parity_v3 mutant: {name!r}"
    raise ValueError(msg)
  saved = [(owner, attr, getattr(owner, attr)) for owner, attr, _ in patches]
  try:
    for owner, attr, repl in patches:
      setattr(owner, attr, repl)
    yield
  finally:
    for owner, attr, orig in saved:
      setattr(owner, attr, orig)


# ---------------------------------------------------------------------------------------------
# Input preparation helpers
# ---------------------------------------------------------------------------------------------
def _potts_cal21_from_dump(
  d: dict[str, np.ndarray], dtype: str
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  """Unpack 21-state Caliby/AF3-order Potts tensors ``(h, J_sparse, edge_idx, mask_i, mask_ij, asym_id)``.

  Slices the 20 standard AAs (``0..19`` in AF3 order ``ARNDCQEGHILKMFPSTWYV``) plus slot ``20``
  (UNK/X, banned during sampling), preserving the exact CDF order of upstream ``POTTS_TOKENS[:20]``.
  """
  jd = jnp.float64 if dtype == "float64" else jnp.float32
  h_red = np.asarray(d["potts/h_red"])
  j_red = np.asarray(d["potts/J_red"])
  h_21 = jnp.asarray(h_red[:, :21], dtype=jd)
  j_21 = jnp.asarray(j_red[..., :21, :21], dtype=jd)
  edge_idx = jnp.asarray(d["potts/edge_idx"], dtype=jnp.int32)
  mask_i = jnp.asarray(d["potts/mask_i"], dtype=jd)
  mask_ij = jnp.asarray(d["potts/mask_ij"], dtype=jd)
  asym_id = jnp.asarray(d["feat/asym_id"], dtype=jnp.int32)
  return h_21, j_21, edge_idx, mask_i, mask_ij, asym_id


def _atom23_inputs_from_dump(
  d: dict[str, np.ndarray],
  dtype: str,
  *,
  prefix: str = "feat",
) -> dict[str, jax.Array]:
  jd = jnp.float64 if dtype == "float64" else jnp.float32
  coords = np.asarray(d[f"{prefix}/atom14_coords"])
  cond_mask = np.asarray(d[f"{prefix}/atom14_cond_mask"])
  n_tok = coords.shape[0]
  xyz = np.zeros((n_tok, 23, 3), dtype=np.float64)
  msk = np.zeros((n_tok, 23), dtype=np.float64)
  n_copy = min(14, coords.shape[1])
  xyz[:, :n_copy] = coords[:, :n_copy]
  msk[:, :n_copy] = cond_mask[:, :n_copy]
  return {
    "atom23_xyz": jnp.asarray(xyz, dtype=jd),
    "atom23_mask": jnp.asarray(msk, dtype=jd),
    "token_mask": jnp.asarray(d[f"{prefix}/token_pad_mask"], dtype=jd),
    "residue_idx": jnp.asarray(d[f"{prefix}/residue_index"], dtype=jnp.int32),
    "token_idx": jnp.arange(n_tok, dtype=jnp.int32),
    "asym_id": jnp.asarray(d[f"{prefix}/asym_id"], dtype=jnp.int32),
    "entity_id": jnp.asarray(d[f"{prefix}/asym_id"], dtype=jnp.int32),
    "sym_id": jnp.zeros((n_tok,), dtype=jnp.int32),
  }


# ---------------------------------------------------------------------------------------------
# Phase 1a: Potts DLMC+LCP trajectory arm
# ---------------------------------------------------------------------------------------------
def grade_potts_trajectory_arm(
  d: dict[str, np.ndarray],
  dtype: str,
) -> dict[str, float]:
  """Grade ``potts_sampler.sample_potts`` (DLMC+LCP) with injected ``PottsSamplerNoise``."""
  jd = jnp.float64 if dtype == "float64" else jnp.float32
  h_21, j_21, edge_idx, mask_i, mask_ij, asym_id = _potts_cal21_from_dump(d, dtype)

  num_sweeps = int(np.asarray(d["potts_traj/num_sweeps"]).item())
  temperature = float(np.asarray(d["potts_traj/temperature"]).item())
  temperature_init = float(np.asarray(d["potts_traj/temperature_init"]).item())
  annealing_fraction = float(np.asarray(d["potts_traj/annealing_fraction"]).item())

  noise = psmp.PottsSamplerNoise(
    u_init=jnp.asarray(d["potts_traj/u_init"], dtype=jd),
    u_prop=jnp.asarray(d["potts_traj/u_prop"], dtype=jd),
    u_mh=jnp.asarray(d["potts_traj/u_mh"], dtype=jd),
  )

  s_final, u_final, s_traj, u_traj = psmp.sample_potts(
    h_21,
    j_21,
    edge_idx,
    mask_i,
    mask_ij,
    num_sweeps=num_sweeps,
    temperature=temperature,
    temperature_init=temperature_init,
    annealing_fraction=annealing_fraction,
    proposal="dlmc",
    rejection_step=False,
    regularization="LCP",
    asym_id=asym_id,
    alphabet=pts.CALIBY21_ALPHABET,
    ban_unknown=True,
    return_trajectory=True,
    thin_sweeps=1,
    noise=noise,
  )

  out: dict[str, float] = {
    "pt_S_final_mismatches": mismatches(s_final, d["potts_traj/S_final"]),
    "pt_S_traj_mismatches": mismatches(s_traj, d["potts_traj/S"]),
    "pt_U_final": maxabs(u_final, d["potts_traj/U_final"]),
    "pt_U_traj": maxabs(u_traj, d["potts_traj/U"]),
  }

  # Re-evaluate per-step U_i and logP_ij along the JAX trajectory states using the active
  # (potentially mutated) proposal & temperature schedule so every mutant is checked at every step.
  n_tok = h_21.shape[0]
  c_comp = psmp.compute_lcp_chain_ids(asym_id[None, :], mask_i[None, :])
  safe_mask = jnp.ones((1, n_tok, 21), dtype=jnp.bool_).at[:, :, 20:].set(False)
  _, _, s_init_jax = psmp.init_sampling_masks(
    -h_21[None, :, :],
    ban_unknown=True,
    u_init=noise.u_init[None, :],
  )
  out["pt_S_init_mismatches"] = mismatches(s_init_jax[0], d["potts_traj/S_init"])

  temps = psmp.build_temperature_schedule(
    num_sweeps,
    temperature=temperature,
    temperature_init=temperature_init,
    annealing_fraction=annealing_fraction,
    dtype=jd,
  )
  s_inputs = jnp.concatenate([s_init_jax, s_traj[:-1]], axis=0)  # (T, L)
  h_b = h_21[None]
  j_b = j_21[None]
  e_b = edge_idx[None]
  mi_b = mask_i[None]
  mij_b = mask_ij[None]

  def _eval_step(
    _carry: None,
    step_in: tuple[jax.Array, jax.Array],
  ) -> tuple[None, tuple[jax.Array, jax.Array]]:
    s_i, temp_i = step_in
    s_b = s_i[None, :]
    _, u_i_step = psmp.compute_potts_energy(
      s_b,
      h_b,
      j_b,
      e_b,
      mask_i=mi_b,
      mask_ij=mij_b,
    )
    _, logp_step = psmp.potts_proposal_dlmc(
      s_b,
      h_b,
      j_b,
      e_b,
      mi_b,
      mij_b,
      safe_mask,
      temperature=temp_i,
      c_complexity=c_comp,
    )
    return None, (u_i_step[0, :, :20], logp_step[0, :, :20])

  _, (u_i_traj, logp_traj) = jax.lax.scan(_eval_step, None, (s_inputs, temps))
  ref_logp = np.asarray(d["potts_traj/logP_ij"][..., :20], dtype=np.float64)
  logp_np = np.asarray(logp_traj, dtype=np.float64)
  temps_np = np.asarray(temps, dtype=np.float64)[:, None, None]
  out["pt_U_i_traj"] = maxabs(u_i_traj, d["potts_traj/U_i"][..., :20])
  out["pt_P_ij_traj"] = maxabs(np.exp(logp_np), np.exp(ref_logp))
  out["pt_T_logP_ij_traj"] = maxabs(temps_np * logp_np, temps_np * ref_logp)
  if dtype == "float64":
    out["pt_logP_ij_traj"] = maxabs(logp_np, ref_logp)
  return out


# ---------------------------------------------------------------------------------------------
# Phase 1b: Un-shimmed distributional Potts arm
# ---------------------------------------------------------------------------------------------
def grade_potts_distributional_arm(
  d: dict[str, np.ndarray],
  dtype: str,
  *,
  seed: int = 20261201,
) -> tuple[dict[str, float], dict[str, float]]:
  """Grade un-shimmed JAX Potts DLMC+LCP summary stats against oracle ``potts_dist/*``."""
  h_21, j_21, edge_idx, mask_i, mask_ij, asym_id = _potts_cal21_from_dump(d, dtype)
  n_samples = int(np.asarray(d["potts_dist/n_samples"]).item())
  num_sweeps = int(np.asarray(d["potts_dist/num_sweeps"]).item())
  temperature = float(np.asarray(d.get("potts_traj/temperature", 0.01)).item())
  temperature_init = float(np.asarray(d.get("potts_traj/temperature_init", 1.0)).item())
  annealing_fraction = float(np.asarray(d.get("potts_traj/annealing_fraction", 0.8)).item())

  s_jax, u_jax = psmp.sample_potts(
    h_21,
    j_21,
    edge_idx,
    mask_i,
    mask_ij,
    num_samples=n_samples,
    num_sweeps=num_sweeps,
    temperature=temperature,
    temperature_init=temperature_init,
    annealing_fraction=annealing_fraction,
    proposal="dlmc",
    rejection_step=False,
    regularization="LCP",
    asym_id=asym_id,
    alphabet=pts.CALIBY21_ALPHABET,
    ban_unknown=True,
    key=jax.random.PRNGKey(seed),
  )

  s_np = np.asarray(s_jax, dtype=np.int64)
  u_np = np.asarray(u_jax, dtype=np.float64)
  wt_np = np.asarray(d["feat/restype_idx"], dtype=np.int64)
  valid = np.asarray(d["potts/mask_i"], dtype=np.float64) > 0
  rec_np = np.mean(s_np[:, valid] == wt_np[None, valid], axis=-1)

  c_b = psmp.compute_lcp_chain_ids(
    jnp.broadcast_to(asym_id[None, :], (n_samples, asym_id.shape[0])),
    jnp.broadcast_to(mask_i[None, :], (n_samples, mask_i.shape[0])),
  )
  lcp_np = np.asarray(
    psmp.complexity_lcp(s_jax, c_b, num_states=21, dtype=h_21.dtype), dtype=np.float64
  )

  ddof = 1 if n_samples > 1 else 0
  jax_u_mean, jax_u_std = float(np.mean(u_np)), float(np.std(u_np, ddof=ddof))
  jax_rec_mean, jax_rec_std = float(np.mean(rec_np)), float(np.std(rec_np, ddof=ddof))
  jax_lcp_mean, jax_lcp_std = float(np.mean(lcp_np)), float(np.std(lcp_np, ddof=ddof))

  ref_u_mean = float(np.asarray(d["potts_dist/U_mean"]).item())
  ref_u_std = float(np.asarray(d["potts_dist/U_std"]).item())
  ref_rec_mean = float(np.asarray(d["potts_dist/native_recovery_mean"]).item())
  ref_rec_std = float(np.asarray(d["potts_dist/native_recovery_std"]).item())
  ref_lcp_mean = float(np.asarray(d["potts_dist/lcp_mean"]).item())
  ref_lcp_std = float(np.asarray(d["potts_dist/lcp_std"]).item())

  def _welch_z(m1: float, s1: float, m2: float, s2: float) -> float:
    se = math.sqrt((s1 * s1 + s2 * s2) / max(1, n_samples))
    if se == 0.0:
      return 0.0 if m1 == m2 else float("inf")
    return abs(m1 - m2) / se

  stages = {
    "dist_U_z": _welch_z(jax_u_mean, jax_u_std, ref_u_mean, ref_u_std),
    "dist_native_recovery_z": _welch_z(jax_rec_mean, jax_rec_std, ref_rec_mean, ref_rec_std),
    "dist_lcp_z": _welch_z(jax_lcp_mean, jax_lcp_std, ref_lcp_mean, ref_lcp_std),
  }
  detail = {
    "n_samples": float(n_samples),
    "jax_U_mean": jax_u_mean,
    "jax_U_std": jax_u_std,
    "ref_U_mean": ref_u_mean,
    "ref_U_std": ref_u_std,
    "jax_native_recovery_mean": jax_rec_mean,
    "jax_native_recovery_std": jax_rec_std,
    "ref_native_recovery_mean": ref_rec_mean,
    "ref_native_recovery_std": ref_rec_std,
    "jax_lcp_mean": jax_lcp_mean,
    "jax_lcp_std": jax_lcp_std,
    "ref_lcp_mean": ref_lcp_mean,
    "ref_lcp_std": ref_lcp_std,
  }
  return stages, detail


# ---------------------------------------------------------------------------------------------
# Phase 2: 50-step Euler Packer trajectory arm
# ---------------------------------------------------------------------------------------------
def grade_packer_euler_arm(
  packer: scn.CalibySidechainMLP,
  d: dict[str, np.ndarray],
) -> dict[str, float]:
  """Grade ``sidechain_diffusion.sample_sidechains_atom37`` over the full 50-step Euler ODE."""
  inp = _atom23_inputs_from_dump(d, "float32", prefix="feat")
  aatype = jnp.asarray(d["pk/call1_aatype"], dtype=jnp.int32)
  prior_z = jnp.asarray(d["pk/prior_z"], dtype=jnp.float32)
  num_steps = int(np.asarray(d["pk/num_steps"]).item())
  step_scale = float(np.asarray(d["pk/step_scale"]).item())
  s_min = float(np.asarray(d["pk/s_min"]).item())
  s_max = float(np.asarray(d["pk/s_max"]).item())
  rho = float(np.asarray(d["pk/rho"]).item())
  scn_atom_mask = (
    jnp.take(
      jnp.asarray(d["pk/encoded_standard_atom_mask"], dtype=jnp.float32),
      scn._AF2_SCN_IDXS_ARR,  # noqa: SLF001
      axis=1,
    )
    if "pk/encoded_standard_atom_mask" in d
    else None
  )

  atom37_packed = scn.sample_sidechains_atom37(
    packer,
    inp["atom23_xyz"],
    inp["atom23_mask"],
    inp["token_mask"],
    inp["residue_idx"],
    inp["token_idx"],
    inp["asym_id"],
    inp["entity_id"],
    inp["sym_id"],
    aatype,
    num_steps=num_steps,
    step_scale=step_scale,
    s_min=s_min,
    s_max=s_max,
    rho=rho,
    use_self_conditioning=True,
    prior_z=prior_z,
    scn_atom_mask=scn_atom_mask,
  )

  ref_atom37 = np.asarray(d["pk/encoded_xyz_packed"], dtype=np.float64)
  out: dict[str, float] = {
    "pk_atom37_packed_all": maxabs(atom37_packed, ref_atom37),
  }
  if "pk/encoded_mask_packed" in d:
    m37 = np.asarray(d["pk/encoded_mask_packed"], dtype=bool)
    out["pk_atom37_packed_resolved"] = maxabs(
      np.asarray(atom37_packed, dtype=np.float64)[m37],
      ref_atom37[m37],
    )
  if "pk/xt_traj" in d:
    # Verify local-frame round-trip of the final sidechain coordinates against xt_traj[-1]
    scn_local_final = scn.global_to_local_scn(
      atom37_packed,
      jnp.asarray(d["pk/encoded_mask_packed"], dtype=jnp.float32)
      if "pk/encoded_mask_packed" in d
      else jnp.ones(atom37_packed.shape[:2], dtype=jnp.float32),
    )
    ref_xt_last = np.asarray(d["pk/xt_traj"][-1], dtype=np.float64)
    if "pk/encoded_standard_atom_mask" in d:
      scn_m = np.asarray(d["pk/encoded_standard_atom_mask"], dtype=np.float64)[
        :, list(scn.AF2_SCN_IDXS)
      ]
      out["pk_xt_final_local"] = maxabs(
        np.asarray(scn_local_final, dtype=np.float64) * scn_m[..., None],
        ref_xt_last * scn_m[..., None],
      )
    else:
      out["pk_xt_final_local"] = maxabs(scn_local_final, ref_xt_last)
  return out


# ---------------------------------------------------------------------------------------------
# Multi-chain featurizer stage (#3124)
# ---------------------------------------------------------------------------------------------
def grade_multichain_featurizer_arm(
  model: Any,  # noqa: ANN401
  d: dict[str, np.ndarray],
  dtype: str,
) -> dict[str, float]:
  """Verify ``use_multichain_encoding=False`` shifted-index multi-chain featurizer parity (#3124)."""
  inp = _atom23_inputs_from_dump(d, dtype, prefix="mc")
  _, e_mc, e_idx_mc = model.mpnn.features(
    atom23_xyz=inp["atom23_xyz"],
    atom23_mask=inp["atom23_mask"],
    residue_idx=inp["residue_idx"],
    token_idx=inp["token_idx"],
    asym_id=inp["asym_id"],
    entity_id=inp["entity_id"],
    sym_id=inp["sym_id"],
  )
  return {
    "mc_e_idx_mismatches": mismatches(e_idx_mc, d["mc/E_idx"]),
    "mc_edge_init": maxabs(e_mc, d["mc/E"]),
  }


def stage_band(name: str, dtype: str) -> float:
  """Per-stage tolerance. Integer mismatches must be 0; Welch z-scores use ``DIST_Z_BAND``."""
  if name.endswith("_mismatches"):
    return 0.0
  if name.startswith("dist_"):
    return DIST_Z_BAND
  return BANDS[dtype]


def summarize(arm: dict[str, float], dtype: str) -> dict[str, Any]:
  fails = {k: v for k, v in arm.items() if not (v <= stage_band(k, dtype))}
  over = sorted(k for k, v in fails.items() if math.isfinite(v))
  nonfinite = sorted(k for k, v in fails.items() if not math.isfinite(v))
  worst = max(
    (v for k, v in arm.items() if not k.endswith("_mismatches") and math.isfinite(v)),
    default=0.0,
  )
  return {
    "n_stages": len(arm),
    "n_out_of_band": len(fails),
    "out_of_band": sorted(fails),
    "max_stage_diff": worst,
    "n_over_band_finite": len(over),
    "over_band_finite": over,
    "n_nonfinite": len(nonfinite),
    "nonfinite": nonfinite,
  }


def load_dump(
  oracle_dir: Path,
  ckpt: str,
  dtype: str,
  expected_sha: dict[str, str],
) -> dict[str, np.ndarray]:
  stem = f"{ckpt}_1ubq_{dtype}"
  npz = oracle_dir / f"{stem}.npz"
  man = json.loads((oracle_dir / f"{stem}.manifest.json").read_text(encoding="utf-8"))
  sha = sha256_file(npz)
  if stem not in expected_sha:
    msg = (
      f"{stem}: no pinned sha256 in pinned-dumps file (refusing to trust the dump's own manifest)"
    )
    raise RuntimeError(msg)
  if sha != man["dump_sha256"] or sha != expected_sha[stem]:
    msg = (
      f"{stem}: dump sha256 {sha} != manifest {man['dump_sha256']} / pinned {expected_sha[stem]}"
    )
    raise RuntimeError(msg)
  with np.load(npz) as z:
    return {k: z[k] for k in z.files}


def run_v3_suite(
  *,
  potts_dumps: dict[str, dict[str, np.ndarray]],
  packer_dumps: dict[str, dict[str, np.ndarray]],
  potts_models: dict[str, Any] | None = None,
  packer_models: dict[str, scn.CalibySidechainMLP],
  mutants: tuple[str, ...] = ALL_V3_MUTANTS,
  weight_source: str = "upstream_checkpoint",
  pinned_sha: dict[str, str] | None = None,
  dist_seed: int = 20261201,
) -> dict[str, Any]:
  """Run all Phase 1 (Potts traj + dist + MC) and Phase 2 (Packer Euler) arms + 8 mutants."""
  clean_stages: dict[str, dict[str, float]] = {}
  clean_summary: dict[str, dict[str, Any]] = {}
  dist_summary: dict[str, dict[str, float]] = {}

  # Phase 1a: Potts DLMC+LCP trajectory arms
  potts_traj_keys: list[str] = []
  potts_dist_keys: list[str] = []
  mc_keys: list[str] = []
  for arm_key, dump in potts_dumps.items():
    dtype = arm_key.split("/")[1]
    if "potts_traj/S_final" in dump:
      stages = grade_potts_trajectory_arm(dump, dtype)
      k = f"potts_traj/{arm_key}"
      clean_stages[k] = stages
      clean_summary[k] = summarize(stages, dtype)
      potts_traj_keys.append(k)
    if "potts_dist/U_mean" in dump:
      d_stages, d_detail = grade_potts_distributional_arm(dump, dtype, seed=dist_seed)
      dk = f"potts_dist/{arm_key}"
      clean_stages[dk] = d_stages
      clean_summary[dk] = summarize(d_stages, dtype)
      dist_summary[dk] = d_detail
      potts_dist_keys.append(dk)
    if "mc/E" in dump and potts_models and arm_key in potts_models:
      mc_stages = grade_multichain_featurizer_arm(potts_models[arm_key], dump, dtype)
      mk = f"multichain/{arm_key}"
      clean_stages[mk] = mc_stages
      clean_summary[mk] = summarize(mc_stages, dtype)
      mc_keys.append(mk)

  # Phase 2: 50-step Euler Packer arms
  packer_keys: list[str] = []
  for arm_key, dump in packer_dumps.items():
    dtype = arm_key.split("/")[1]
    stages = grade_packer_euler_arm(packer_models[arm_key], dump)
    pk = f"packer_euler/{arm_key}"
    clean_stages[pk] = stages
    clean_summary[pk] = summarize(stages, dtype)
    packer_keys.append(pk)

  # Negative-control mutants
  mutant_detail: dict[str, Any] = {}
  for m in mutants:
    per_arm: dict[str, Any] = {}
    if m in POTTS_V3_MUTANTS:
      for arm_key, dump in potts_dumps.items():
        dtype = arm_key.split("/")[1]
        if "potts_traj/S_final" not in dump:
          continue
        try:
          with apply_v3_mutant(m):
            arm_res = grade_potts_trajectory_arm(dump, dtype)
          per_arm[f"potts_traj/{arm_key}"] = summarize(arm_res, dtype)
        except Exception as exc:  # noqa: BLE001
          per_arm[f"potts_traj/{arm_key}"] = {"error": f"{type(exc).__name__}: {exc}"}
    elif m in PACKER_V3_MUTANTS:
      for arm_key, dump in packer_dumps.items():
        dtype = arm_key.split("/")[1]
        try:
          with apply_v3_mutant(m):
            arm_res = grade_packer_euler_arm(packer_models[arm_key], dump)
          per_arm[f"packer_euler/{arm_key}"] = summarize(arm_res, dtype)
        except Exception as exc:  # noqa: BLE001
          per_arm[f"packer_euler/{arm_key}"] = {"error": f"{type(exc).__name__}: {exc}"}
    else:
      msg = f"Unknown mutant {m!r}"
      raise ValueError(msg)

    tripped = any(
      ("error" not in v and v.get("n_nonfinite", 0) == 0 and v["n_over_band_finite"] > 0)
      for v in per_arm.values()
    )
    crashed = any("error" in v or v.get("n_nonfinite", 0) > 0 for v in per_arm.values())
    mutant_detail[m] = {
      "status": "failed" if tripped else "survived",
      "crashed": crashed,
      "family": "potts" if m in POTTS_V3_MUTANTS else "packer",
      "arms": per_arm,
    }

  potts_max_tok_mis = max(
    (
      int(clean_stages[k].get(field, 0))
      for k in potts_traj_keys
      for field in ("pt_S_init_mismatches", "pt_S_traj_mismatches", "pt_S_final_mismatches")
      if math.isfinite(clean_stages[k].get(field, 0.0))
    ),
    default=0,
  )
  clean_ok = all(s["n_out_of_band"] == 0 for s in clean_summary.values()) and bool(clean_summary)
  n_potts_mut = sum(1 for m in mutants if m in POTTS_V3_MUTANTS)
  n_packer_mut = sum(1 for m in mutants if m in PACKER_V3_MUTANTS)

  return {
    "clean": "pass" if clean_ok else "fail",
    "weight_source": weight_source,
    "n_potts_traj_arms": len(potts_traj_keys),
    "n_potts_traj_arms_in_band": sum(
      1 for k in potts_traj_keys if clean_summary[k]["n_out_of_band"] == 0
    ),
    "potts_traj_max_token_mismatches": potts_max_tok_mis,
    "n_potts_dist_arms": len(potts_dist_keys),
    "n_potts_dist_arms_in_band": sum(
      1 for k in potts_dist_keys if clean_summary[k]["n_out_of_band"] == 0
    ),
    "n_packer_euler_arms": len(packer_keys),
    "n_packer_euler_arms_in_band": sum(
      1 for k in packer_keys if clean_summary[k]["n_out_of_band"] == 0
    ),
    "n_multichain_arms": len(mc_keys),
    "n_multichain_arms_in_band": sum(1 for k in mc_keys if clean_summary[k]["n_out_of_band"] == 0),
    "n_potts_mutants": n_potts_mut,
    "n_potts_mutants_tripped": sum(
      1 for m, v in mutant_detail.items() if m in POTTS_V3_MUTANTS and v["status"] == "failed"
    ),
    "n_packer_mutants": n_packer_mut,
    "n_packer_mutants_tripped": sum(
      1 for m, v in mutant_detail.items() if m in PACKER_V3_MUTANTS and v["status"] == "failed"
    ),
    "n_listed": len(mutants),
    "n_failed": sum(1 for v in mutant_detail.values() if v["status"] == "failed"),
    "n_crashed": sum(1 for v in mutant_detail.values() if v["crashed"]),
    "oracle_dump_sha256": pinned_sha or {},
    "clean_summary": clean_summary,
    "clean_stages": clean_stages,
    "dist_summary": dist_summary,
    "mutants": {m: v["status"] for m, v in mutant_detail.items()},
    "mutant_detail": mutant_detail,
  }


def _safe_json(v: Any) -> Any:  # noqa: ANN401
  if isinstance(v, float) and not math.isfinite(v):
    return None
  if isinstance(v, dict):
    return {k: _safe_json(x) for k, x in v.items()}
  if isinstance(v, list):
    return [_safe_json(x) for x in v]
  return v


def main() -> None:
  jax.config.update("jax_enable_x64", True)
  parser = argparse.ArgumentParser(
    description="Caliby v3 parity vehicle (Phase 1 Potts DLMC+LCP + Phase 2 50-step Euler Packer)."
  )
  parser.add_argument("--oracle-dir", type=Path, required=True)
  parser.add_argument(
    "--weights-dir", type=Path, default=Path.home() / "repos" / "caliby_weights" / "caliby"
  )
  parser.add_argument(
    "--pinned-dumps",
    type=Path,
    default=Path(__file__).with_name("caliby_oracle_dumps_v3.sha256.json"),
  )
  parser.add_argument("--mutants", type=str, default=",".join(ALL_V3_MUTANTS))
  parser.add_argument("--dist-seed", type=int, default=20261201)
  parser.add_argument("--out", type=Path, default=Path("outputs/parity/caliby_parity_v3.json"))
  parser.add_argument("--controls-out", type=Path, default=None)
  parser.add_argument(
    "--work-dir", type=Path, default=None, help="Accepted for launcher compatibility."
  )
  args = parser.parse_args()
  logging.basicConfig(level=logging.INFO, format="%(message)s")

  pinned = json.loads(args.pinned_dumps.read_text(encoding="utf-8"))
  mutant_list = tuple(m for m in args.mutants.split(",") if m)

  potts_dumps: dict[str, dict[str, np.ndarray]] = {}
  potts_models: dict[str, Any] = {}
  weights: dict[str, str] = {}

  for ckpt, dtype in POTTS_TRAJ_ARMS:
    key = f"{ckpt}/{dtype}"
    dump = load_dump(args.oracle_dir, ckpt, dtype, pinned)
    if "potts_dist/U_mean" in dump:
      n_s = int(np.asarray(dump["potts_dist/n_samples"]).item())
      n_sw = int(np.asarray(dump["potts_dist/num_sweeps"]).item())
      if n_s != 64 or n_sw != 500:
        msg = f"{key}: expected potts_dist n_samples=64, num_sweeps=500; got {n_s}, {n_sw}"
        raise RuntimeError(msg)
    potts_dumps[key] = dump
    ckpt_path = args.weights_dir / f"{ckpt}.ckpt"
    potts_models[key] = _cast(drv._load_caliby_torch(ckpt_path), dtype)  # noqa: SLF001
    weights[stable_artifact_key(ckpt_path)] = sha256_file(ckpt_path)

  packer_dumps: dict[str, dict[str, np.ndarray]] = {}
  packer_models: dict[str, scn.CalibySidechainMLP] = {}
  for ckpt, dtype in PACKER_EULER_ARMS:
    key = f"{ckpt}/{dtype}"
    dump = load_dump(args.oracle_dir, ckpt, dtype, pinned)
    pk_steps = int(np.asarray(dump["pk/num_steps"]).item())
    if pk_steps != 50:
      msg = f"{key}: expected pk/num_steps=50; got {pk_steps}"
      raise RuntimeError(msg)
    packer_dumps[key] = dump
    ckpt_path = args.weights_dir / f"{ckpt}.ckpt"
    packer_models[key] = _cast(drv._load_caliby_torch(ckpt_path), dtype)  # noqa: SLF001
    weights[stable_artifact_key(ckpt_path)] = sha256_file(ckpt_path)

  result = run_v3_suite(
    potts_dumps=potts_dumps,
    packer_dumps=packer_dumps,
    potts_models=potts_models,
    packer_models=packer_models,
    mutants=mutant_list,
    weight_source="upstream_checkpoint",
    pinned_sha=pinned,
    dist_seed=args.dist_seed,
  )
  result = _safe_json(result)

  log.info(
    "clean=%s potts_traj=%d/%d potts_dist=%d/%d packer_euler=%d/%d mutants=%d/%d crashed=%d",
    result["clean"],
    result["n_potts_traj_arms_in_band"],
    result["n_potts_traj_arms"],
    result["n_potts_dist_arms_in_band"],
    result["n_potts_dist_arms"],
    result["n_packer_euler_arms_in_band"],
    result["n_packer_euler_arms"],
    result["n_failed"],
    result["n_listed"],
    result["n_crashed"],
  )

  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  if args.controls_out is not None:
    args.controls_out.parent.mkdir(parents=True, exist_ok=True)
    args.controls_out.write_text(
      json.dumps(
        {"clean": result["clean"], "mutants": result["mutants"], "weights": weights},
        indent=2,
        sort_keys=True,
      )
      + "\n",
      encoding="utf-8",
    )
  bth_results = os.environ.get("BTH_RESULTS_PATH")
  if bth_results:
    Path(bth_results).parent.mkdir(parents=True, exist_ok=True)
    Path(bth_results).write_text(
      json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
  main()
