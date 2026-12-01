"""Local CPU self-tests for Caliby v3 oracle shims and parity harness (Phase 1 + Phase 2).

Covers:
1. ``scripts/parity/oracle_shims/caliby.py``:
   - Verified upstream ``41d3156`` line-number sites.
   - Deterministic inverse-CDF ``Categorical.sample``, ``torch.multinomial``, and ``torch.bernoulli``
     hooks with CDF tie avoidance (``1e-6``) matching JAX ``potts_sampler._categorical_from_logits``.
   - ``injected_packer_prior`` (``sample_prior`` / ``prior_z``) and
     ``injected_gaussian_conformer_noise`` (``#3242``).
2. ``scripts/parity/caliby_parity_v3.py`` + ``caliby_parity_v3.bth.toml``:
   - Synthetic sealed ``.npz`` oracle bundle (JAX f64 reference) exercising:
     * Phase 1 Potts DLMC+LCP trajectory arm in both ``float64`` (``<= 1e-7``) and ``float32``
       (``<= 1e-4``) with ``0`` token mismatches;
     * Phase 1 un-shimmed distributional Potts arm (Welch z-score ``<= 4.0``);
     * Multi-chain featurizer shifted-index arm (``use_multichain_encoding=False``, ``#3124``);
     * Phase 2 50-step Euler Packer arm (``f32 <= 1e-4`` on full Atom37 ``(L, 37, 3)``).
   - Instrument sensitivity positive controls: every single one of the 8 negative-control mutants
     (4 Potts + 4 Packer) MUST trip a finite over-band diff with zero crashes.
   - Pinned SHA-256 verification (hard error on missing stem or tampered dump).
   - Sidecar ``[result_schema]`` key completeness check.
"""

from __future__ import annotations

import json
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PARITY_DIR = _REPO_ROOT / "scripts" / "parity"
if str(_PARITY_DIR) not in sys.path:
  sys.path.insert(0, str(_PARITY_DIR))

import caliby_parity_v3 as v3
from oracle_shims import caliby as caliby_shim

from aminx.families.caliby import features as caliby_feat
from aminx.families.caliby import potts as caliby_potts
from aminx.families.caliby import potts_sampler as psmp
from aminx.families.caliby import sidechain_diffusion as scn


@pytest.fixture(autouse=True)
def _scoped_jax_x64() -> Iterator[None]:
  """Enable x64 strictly within each test without leaking global JAX config."""
  with jax.enable_x64(True):
    yield


# ---------------------------------------------------------------------------------------------
# 1. Oracle shim unit tests
# ---------------------------------------------------------------------------------------------
def test_shim_sites_match_upstream_41d3156() -> None:
  """``SHIM_SITES`` pins the exact upstream 41d3156 paths and lines (no stale paths)."""
  assert caliby_shim.UPSTREAM_COMMIT.startswith("41d3156")
  expected = {
    "caliby/model/seq_denoiser/denoisers/seq_design/potts.py:554",
    "caliby/model/seq_denoiser/denoisers/seq_design/potts.py:571",
    "caliby/model/seq_denoiser/denoisers/seq_design/potts.py:742",
    "caliby/model/seq_denoiser/denoisers/seq_design/potts.py:765",
    "caliby/model/seq_denoiser/denoisers/seq_design/potts.py:856",
    "caliby/model/seq_denoiser/denoisers/atom_mpnn_denoiser.py:139",
    "caliby/model/seq_denoiser/denoisers/atom_mpnn_denoiser.py:571",
    "caliby/model/seq_denoiser/denoisers/scn_diffusion_module/scn_diffusion_mlp.py:111",
    "caliby/model/seq_denoiser/denoisers/scn_diffusion_module/edm_interpolant.py:119",
  }
  assert set(caliby_shim.SHIM_SITES) == expected
  assert len(caliby_shim.shim_sha256()) == 64

  upstream_root = Path("/home/marielle/repos/caliby")
  if upstream_root.is_dir():
    for site in caliby_shim.SHIM_SITES:
      rel_path, line_s = site.split(":")
      lines = (upstream_root / rel_path).read_text(encoding="utf-8").splitlines()
      src_line = lines[int(line_s) - 1]
      assert any(
        tok in src_line for tok in ("randn", "randint", "Categorical", "bernoulli", "sample_prior")
      ), f"Unexpected upstream line at {site}: {src_line!r}"


def test_categorical_and_multinomial_shims_avoid_cdf_ties_and_match_jax() -> None:
  """Inverse-CDF shims nudge ties within 1e-6 and match JAX in both f64 and f32."""
  rng = np.random.default_rng(12345)
  logits_np = rng.normal(size=(1, 16, 21)).astype(np.float64)
  logits_np[:, :, 20] = -np.inf  # ban X/UNK

  logits_t = torch.as_tensor(logits_np, dtype=torch.float64)
  probs_t = torch.softmax(logits_t, dim=-1)
  cdf_t = torch.cumsum(probs_t, dim=-1)

  # Deliberately place uniforms right on CDF jump boundaries (within 1e-9 < 1e-6).
  u_tie = cdf_t[:, :, 3].clone() + 1e-9
  assert caliby_shim.has_cdf_tie(probs_t, u_tie, eps=1e-6)

  with caliby_shim.injected_caliby_noise(
    categorical_uniforms=[u_tie, u_tie],
    nudge_cdf_ties=True,
    cdf_tie_eps=1e-6,
  ) as cursors:
    s_cat = torch.distributions.Categorical(logits=logits_t).sample()
    # Categorical.sample must NOT double-consume the cursor via torch.multinomial.
    assert cursors["categorical"].step == 1
    s_mult = torch.multinomial(probs_t.reshape(-1, 21), num_samples=1, replacement=True)
    assert cursors["categorical"].step == 2

  u_used_cat = torch.as_tensor(cursors["categorical"].recorded_uniforms[0], dtype=torch.float64)
  assert not caliby_shim.has_cdf_tie(probs_t, u_used_cat, eps=1e-6)
  assert np.array_equal(s_cat.numpy(), s_mult.reshape(1, 16).numpy())

  # Replay exact tie-free uniforms in JAX f64 and f32 -> 0 token mismatches.
  s_jax_f64 = psmp._categorical_from_logits(  # noqa: SLF001
    jnp.asarray(logits_np, dtype=jnp.float64),
    jnp.asarray(u_used_cat.numpy(), dtype=jnp.float64),
  )
  s_jax_f32 = psmp._categorical_from_logits(  # noqa: SLF001
    jnp.asarray(logits_np, dtype=jnp.float32),
    jnp.asarray(u_used_cat.numpy(), dtype=jnp.float32),
  )
  assert np.array_equal(s_cat.numpy(), np.asarray(s_jax_f64))
  assert np.array_equal(s_cat.numpy(), np.asarray(s_jax_f32))

  # Originals restored cleanly outside the context.
  assert torch.multinomial is caliby_shim._ORIGINAL_MULTINOMIAL  # noqa: SLF001
  assert torch.distributions.Categorical.sample is caliby_shim._ORIGINAL_CATEGORICAL_SAMPLE  # noqa: SLF001


def test_bernoulli_shim_deterministic_and_avoids_ties() -> None:
  """``torch.bernoulli`` shim avoids boundary ties within 1e-6 and restores original."""
  p = torch.tensor([0.25, 0.5, 0.75, 1.0, 0.0], dtype=torch.float64)
  u_near = torch.tensor([0.25 + 1e-9, 0.5 - 1e-9, 0.1, 0.5, 0.5], dtype=torch.float64)

  with caliby_shim.injected_caliby_noise(
    bernoulli_uniforms=[u_near],
    nudge_cdf_ties=True,
    cdf_tie_eps=1e-6,
  ) as cursors:
    out = torch.bernoulli(p)

  u_used = cursors["bernoulli"].recorded_uniforms[0]
  assert abs(u_used[0] - 0.25) >= 1e-6
  assert abs(u_used[1] - 0.5) >= 1e-6
  expected = (u_used < p.numpy()).astype(np.float64)
  assert np.array_equal(out.numpy(), expected)
  assert torch.bernoulli is caliby_shim._ORIGINAL_BERNOULLI  # noqa: SLF001


def test_packer_prior_and_conformer_noise_shims() -> None:
  """``injected_packer_prior`` and ``injected_gaussian_conformer_noise`` inject exact tensors."""

  class _DummyInterpolant:
    def sigma(self, t: torch.Tensor) -> torch.Tensor:
      return torch.full_like(t, 80.0)

    def sample_prior(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
      return torch.randn(*shape, device=device) * 80.0

  interp = _DummyInterpolant()
  prior_z = np.random.default_rng(7).standard_normal((1, 8, 33, 3))
  with caliby_shim.injected_packer_prior(interp, prior_z) as rec:
    x0 = interp.sample_prior((1, 8, 33, 3), torch.device("cpu"))
  assert rec["calls"] == 1
  np.testing.assert_allclose(x0.numpy(), prior_z * 80.0, atol=1e-5)

  conf_noise = np.random.default_rng(8).standard_normal((3, 12, 3))
  base = torch.zeros((3, 12, 3), dtype=torch.float64)
  with caliby_shim.injected_gaussian_conformer_noise(conf_noise) as cursor:
    got = torch.randn_like(base)
  assert cursor.index == 1
  np.testing.assert_allclose(got.numpy(), conf_noise, atol=0.0)
  assert torch.randn_like is caliby_shim._ORIGINAL_RANDN_LIKE  # noqa: SLF001


# ---------------------------------------------------------------------------------------------
# 2. Synthetic oracle .npz fixture builder (JAX f64 reference)
# ---------------------------------------------------------------------------------------------
def _build_tie_free_potts_oracle_fixture(
  *,
  seq_len: int = 36,
  num_k: int = 8,
  num_sweeps: int = 20,
  dist_samples: int = 16,
  dist_sweeps: int = 25,
  seed: int = 20261201,
) -> tuple[dict[str, np.ndarray], Any]:
  """Build a synthetic Phase 1 Potts + multi-chain oracle dict using JAX f64 reference outputs."""
  rng = np.random.default_rng(seed)
  # Biased fields toward residues 0..3 so LCP windows (w=30, min_n=27) have perplexity < exp(2.32),
  # giving strong positive power for the ``lcp_dropped`` mutant while keeping couplings active.
  h_22 = rng.normal(0.0, 0.35, size=(seq_len, 22)).astype(np.float64)
  h_22[:, :4] -= 1.6
  h_22[:, 20:] = 0.0

  # Symmetric ring/local kNN graph
  e_idx = np.zeros((seq_len, num_k), dtype=np.int32)
  for i in range(seq_len):
    nbrs = [(i + off) % seq_len for off in range(1, num_k + 1)]
    e_idx[i] = nbrs
  j_raw = rng.normal(0.0, 0.25, size=(seq_len, seq_len, 22, 22)).astype(np.float64)
  j_sym = 0.5 * (j_raw + np.transpose(j_raw, (1, 0, 3, 2)))
  j_sym[:, :, 20:, :] = 0.0
  j_sym[:, :, :, 20:] = 0.0
  row_idx = np.arange(seq_len)[:, None]
  j_sparse_22 = j_sym[row_idx, e_idx]  # (L, K, 22, 22)

  mask_i = np.ones((seq_len,), dtype=np.float64)
  mask_ij = np.ones((seq_len, num_k), dtype=np.float64)
  asym_id = np.zeros((seq_len,), dtype=np.int32)
  s_wt = rng.integers(0, 20, size=(seq_len,), dtype=np.int64)

  h_21 = jnp.asarray(h_22[:, :21], dtype=jnp.float64)
  j_21 = jnp.asarray(j_sparse_22[..., :21, :21], dtype=jnp.float64)
  e_j = jnp.asarray(e_idx, dtype=jnp.int32)
  mi_j = jnp.asarray(mask_i, dtype=jnp.float64)
  mij_j = jnp.asarray(mask_ij, dtype=jnp.float64)
  asym_j = jnp.asarray(asym_id, dtype=jnp.int32)
  c_comp = psmp.compute_lcp_chain_ids(asym_j[None, :], mi_j[None, :])
  safe_mask = jnp.ones((1, seq_len, 21), dtype=jnp.bool_).at[:, :, 20:].set(False)

  # Step through DLMC+LCP in f64 while nudging uniforms away from CDF ties within 1e-6
  # so both f64 and f32 replay achieve exact 0 token mismatches.
  temperature = 0.01
  temperature_init = 1.0
  annealing_fraction = 0.8
  temps = psmp.build_temperature_schedule(
    num_sweeps,
    temperature=temperature,
    temperature_init=temperature_init,
    annealing_fraction=annealing_fraction,
    dtype=jnp.float64,
  )

  # Initial draw from -h with banned >= 20
  logits_init = jnp.where(safe_mask, -h_21[None], -jnp.inf)
  probs_init_t = torch.softmax(
    torch.as_tensor(np.array(logits_init, dtype=np.float64, copy=True), dtype=torch.float64),
    dim=-1,
  )
  u_init_raw = torch.as_tensor(
    rng.uniform(1e-4, 1.0 - 1e-4, size=(1, seq_len)), dtype=torch.float64
  )
  s_init_t, u_init_safe = caliby_shim.inverse_cdf_sample(
    probs_init_t, u_init_raw, nudge_ties=True, tie_eps=1e-6
  )
  u_init_np = u_init_safe[0].numpy().astype(np.float64)
  s_cur = jnp.asarray(s_init_t.numpy(), dtype=jnp.int32)
  s_init_np = np.asarray(s_cur[0], dtype=np.int64)

  u_prop_list: list[np.ndarray] = []
  s_traj_list: list[np.ndarray] = []
  u_traj_list: list[float] = []
  u_i_list: list[np.ndarray] = []
  logp_list: list[np.ndarray] = []

  @jax.jit
  def _jit_step(s_b: jax.Array, temp_i: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    _, u_i_raw = psmp.compute_potts_energy(
      s_b, h_21[None], j_21[None], e_j[None], mask_i=mi_j[None], mask_ij=mij_j[None]
    )
    u_step, logp_step = psmp.potts_proposal_dlmc(
      s_b,
      h_21[None],
      j_21[None],
      e_j[None],
      mi_j[None],
      mij_j[None],
      safe_mask,
      temperature=temp_i,
      c_complexity=c_comp,
    )
    return u_i_raw, u_step, logp_step

  for step_i in range(num_sweeps):
    u_i_raw, u_step, logp_step = _jit_step(s_cur, temps[step_i])
    probs_t = torch.softmax(
      torch.as_tensor(np.array(logp_step, dtype=np.float64, copy=True), dtype=torch.float64),
      dim=-1,
    )
    u_raw = torch.as_tensor(rng.uniform(1e-4, 1.0 - 1e-4, size=(1, seq_len)), dtype=torch.float64)
    s_next_t, u_safe = caliby_shim.inverse_cdf_sample(probs_t, u_raw, nudge_ties=True, tie_eps=1e-6)
    s_cur = jnp.asarray(s_next_t.numpy(), dtype=jnp.int32)

    u_prop_list.append(u_safe[0].numpy().astype(np.float64))
    s_traj_list.append(np.asarray(s_cur[0], dtype=np.int64))
    u_traj_list.append(float(np.asarray(u_step[0])))
    u_i_pad = np.zeros((seq_len, 22), dtype=np.float64)
    u_i_pad[:, :21] = np.asarray(u_i_raw[0], dtype=np.float64)
    u_i_list.append(u_i_pad)
    logp_pad = np.full((seq_len, 22), -1e3, dtype=np.float64)
    logp_pad[:, :21] = np.asarray(logp_step[0], dtype=np.float64)
    logp_list.append(logp_pad)

  u_final_ref, _ = psmp.compute_potts_energy(
    s_cur, h_21[None], j_21[None], e_j[None], mask_i=mi_j[None], mask_ij=mij_j[None]
  )
  u_mh_np = rng.uniform(1e-4, 1.0 - 1e-4, size=(num_sweeps,)).astype(np.float64)

  # Un-shimmed distributional reference (separate PRNG key from the grading run)
  s_dist, u_dist = psmp.sample_potts(
    h_21,
    j_21,
    e_j,
    mi_j,
    mij_j,
    num_samples=dist_samples,
    num_sweeps=dist_sweeps,
    temperature=temperature,
    temperature_init=temperature_init,
    annealing_fraction=annealing_fraction,
    proposal="dlmc",
    rejection_step=False,
    regularization="LCP",
    asym_id=asym_j,
    alphabet=caliby_potts.CALIBY21_ALPHABET,
    ban_unknown=True,
    key=jax.random.PRNGKey(seed + 777),
  )
  s_dist_np = np.asarray(s_dist, dtype=np.int64)
  u_dist_np = np.asarray(u_dist, dtype=np.float64)
  rec_dist_np = np.mean(s_dist_np == s_wt[None, :], axis=-1)
  c_dist = psmp.compute_lcp_chain_ids(
    jnp.broadcast_to(asym_j[None, :], (dist_samples, seq_len)),
    jnp.broadcast_to(mi_j[None, :], (dist_samples, seq_len)),
  )
  lcp_dist_np = np.asarray(psmp.complexity_lcp(s_dist, c_dist, num_states=21, dtype=jnp.float64))

  # Multi-chain TokenFeatures fixture (#3124)
  mc_features_f64 = v3._cast(  # noqa: SLF001
    caliby_feat.CalibyTokenFeatures(
      edge_features=32,
      node_features=32,
      num_positional_embeddings=16,
      num_rbf=16,
      top_k=8,
      model_version=1,
      use_multichain_encoding=False,
      key=jax.random.PRNGKey(3124),
    ),
    "float64",
  )
  mc_model = SimpleNamespace(mpnn=SimpleNamespace(features=mc_features_f64))
  mc_n = 16
  mc_coords14 = rng.normal(0.0, 5.0, size=(mc_n, 14, 3)).astype(np.float64)
  mc_cond14 = np.ones((mc_n, 14), dtype=np.float64)
  mc_res_idx = np.concatenate([np.arange(8), np.arange(8)]).astype(np.int32)
  mc_asym_id = np.array([0] * 8 + [1] * 8, dtype=np.int32)
  mc_pad = np.ones((mc_n,), dtype=np.float64)
  mc_xyz23 = np.zeros((mc_n, 23, 3), dtype=np.float64)
  mc_msk23 = np.zeros((mc_n, 23), dtype=np.float64)
  mc_xyz23[:, :14] = mc_coords14
  mc_msk23[:, :14] = mc_cond14
  _, mc_e, mc_e_idx = mc_features_f64(
    jnp.asarray(mc_xyz23, dtype=jnp.float64),
    jnp.asarray(mc_msk23, dtype=jnp.float64),
    jnp.asarray(mc_res_idx, dtype=jnp.int32),
    jnp.arange(mc_n, dtype=jnp.int32),
    jnp.asarray(mc_asym_id, dtype=jnp.int32),
    jnp.asarray(mc_asym_id, dtype=jnp.int32),
    jnp.zeros((mc_n,), dtype=jnp.int32),
  )

  dump: dict[str, np.ndarray] = {
    "feat/restype_idx": s_wt,
    "feat/asym_id": asym_id,
    "potts/h_red": h_22,
    "potts/J_red": j_sparse_22,
    "potts/edge_idx": e_idx,
    "potts/mask_i": mask_i,
    "potts/mask_ij": mask_ij,
    "potts_traj/num_sweeps": np.asarray(num_sweeps, dtype=np.int64),
    "potts_traj/temperature": np.asarray(temperature, dtype=np.float64),
    "potts_traj/temperature_init": np.asarray(temperature_init, dtype=np.float64),
    "potts_traj/annealing_fraction": np.asarray(annealing_fraction, dtype=np.float64),
    "potts_traj/u_init": u_init_np,
    "potts_traj/u_prop": np.stack(u_prop_list, axis=0),
    "potts_traj/u_mh": u_mh_np,
    "potts_traj/S_init": s_init_np,
    "potts_traj/S": np.stack(s_traj_list, axis=0),
    "potts_traj/S_final": s_traj_list[-1],
    "potts_traj/U": np.asarray(u_traj_list, dtype=np.float64),
    "potts_traj/U_final": np.asarray(float(u_final_ref[0]), dtype=np.float64),
    "potts_traj/U_i": np.stack(u_i_list, axis=0),
    "potts_traj/logP_ij": np.stack(logp_list, axis=0),
    "potts_dist/n_samples": np.asarray(dist_samples, dtype=np.int64),
    "potts_dist/num_sweeps": np.asarray(dist_sweeps, dtype=np.int64),
    "potts_dist/U_mean": np.asarray(float(np.mean(u_dist_np)), dtype=np.float64),
    "potts_dist/U_std": np.asarray(float(np.std(u_dist_np, ddof=1)), dtype=np.float64),
    "potts_dist/native_recovery_mean": np.asarray(float(np.mean(rec_dist_np)), dtype=np.float64),
    "potts_dist/native_recovery_std": np.asarray(
      float(np.std(rec_dist_np, ddof=1)), dtype=np.float64
    ),
    "potts_dist/lcp_mean": np.asarray(float(np.mean(lcp_dist_np)), dtype=np.float64),
    "potts_dist/lcp_std": np.asarray(float(np.std(lcp_dist_np, ddof=1)), dtype=np.float64),
    "mc/atom14_coords": mc_coords14,
    "mc/atom14_cond_mask": mc_cond14,
    "mc/residue_index": mc_res_idx,
    "mc/asym_id": mc_asym_id,
    "mc/token_pad_mask": mc_pad,
    "mc/E": np.asarray(mc_e, dtype=np.float64),
    "mc/E_idx": np.asarray(mc_e_idx, dtype=np.int32),
  }
  return dump, mc_model


def _build_packer_oracle_fixture(
  *,
  seq_len: int = 12,
  num_steps: int = 50,
  seed: int = 20261202,
) -> tuple[dict[str, np.ndarray], scn.CalibySidechainMLP]:
  """Build a tiny 50-step Euler Packer oracle dict + matching ``CalibySidechainMLP``."""
  rng = np.random.default_rng(seed)
  packer = scn.CalibySidechainMLP(
    in_channels=230,
    hidden_size=32,
    out_channels=99,
    depth=2,
    mpnn_hidden=32,
    num_encoder_layers=1,
    num_decoder_layers=1,
    model_version=1,
    sigma_data=1.0,
    s_min=0.01,
    s_max=80.0,
    rho=7.0,
    key=jax.random.PRNGKey(seed),
  )
  # Ensure AdaLN modulation / final linear weights are non-zero so self-conditioning & timestep
  # conditioning have strong non-trivial output sensitivity on the tiny synthetic packer.
  packer = eqx.tree_at(
    lambda m: m.final_layer.linear.weight,
    packer,
    packer.final_layer.linear.weight * 2.0 + 0.05,
  )

  # Well-separated synthetic backbone frames (N, CA, C, O)
  atom14_coords = np.zeros((seq_len, 14, 3), dtype=np.float32)
  atom14_cond_mask = np.zeros((seq_len, 14), dtype=np.float32)
  for i in range(seq_len):
    ca = np.array([3.8 * i, np.sin(i) * 1.5, np.cos(i) * 1.5], dtype=np.float32)
    atom14_coords[i, 0] = ca + np.array([-1.45, 0.2, 0.0], dtype=np.float32)  # N
    atom14_coords[i, 1] = ca  # CA
    atom14_coords[i, 2] = ca + np.array([1.52, 0.3, 0.1], dtype=np.float32)  # C
    atom14_coords[i, 3] = ca + np.array([2.10, -0.7, 0.2], dtype=np.float32)  # O
    atom14_cond_mask[i, :4] = 1.0

  residue_idx = np.arange(seq_len, dtype=np.int32)
  asym_id = np.zeros((seq_len,), dtype=np.int32)
  token_mask = np.ones((seq_len,), dtype=np.float32)
  aatype = np.arange(seq_len, dtype=np.int32) % 20
  prior_z = rng.standard_normal((seq_len, 33, 3)).astype(np.float32)
  std_atom37_mask = np.asarray(scn.AF2_STANDARD_ATOM37_MASK[aatype], dtype=np.float32)

  xyz23 = np.zeros((seq_len, 23, 3), dtype=np.float32)
  msk23 = np.zeros((seq_len, 23), dtype=np.float32)
  xyz23[:, :14] = atom14_coords
  msk23[:, :14] = atom14_cond_mask

  ref_atom37 = scn.sample_sidechains_atom37(
    packer,
    jnp.asarray(xyz23),
    jnp.asarray(msk23),
    jnp.asarray(token_mask),
    jnp.asarray(residue_idx),
    jnp.arange(seq_len, dtype=jnp.int32),
    jnp.asarray(asym_id),
    jnp.asarray(asym_id),
    jnp.zeros((seq_len,), dtype=jnp.int32),
    jnp.asarray(aatype),
    num_steps=num_steps,
    step_scale=1.5,
    s_min=0.01,
    s_max=80.0,
    rho=7.0,
    use_self_conditioning=True,
    prior_z=jnp.asarray(prior_z),
    scn_atom_mask=jnp.take(jnp.asarray(std_atom37_mask), scn._AF2_SCN_IDXS_ARR, axis=1),  # noqa: SLF001
  )
  ref_xt_last = scn.global_to_local_scn(ref_atom37, jnp.asarray(std_atom37_mask))

  dump: dict[str, np.ndarray] = {
    "feat/atom14_coords": atom14_coords,
    "feat/atom14_cond_mask": atom14_cond_mask,
    "feat/residue_index": residue_idx,
    "feat/asym_id": asym_id,
    "feat/token_pad_mask": token_mask,
    "pk/call1_aatype": aatype,
    "pk/prior_z": prior_z,
    "pk/num_steps": np.asarray(num_steps, dtype=np.int64),
    "pk/step_scale": np.asarray(1.5, dtype=np.float32),
    "pk/s_min": np.asarray(0.01, dtype=np.float32),
    "pk/s_max": np.asarray(80.0, dtype=np.float32),
    "pk/rho": np.asarray(7.0, dtype=np.float32),
    "pk/sigma_data": np.asarray(1.0, dtype=np.float32),
    "pk/encoded_xyz_packed": np.asarray(ref_atom37, dtype=np.float32),
    "pk/encoded_mask_packed": std_atom37_mask.astype(bool),
    "pk/encoded_standard_atom_mask": std_atom37_mask,
    "pk/xt_traj": np.stack([prior_z * 80.0, np.asarray(ref_xt_last, dtype=np.float32)], axis=0),
  }
  return dump, packer


def _seal_synthetic_npz(
  out_dir: Path,
  stem: str,
  arrays: dict[str, np.ndarray],
) -> tuple[Path, str]:
  npz_path = out_dir / f"{stem}.npz"
  np.savez(npz_path, **arrays)
  sha = v3.sha256_file(npz_path)
  manifest = {"dump": npz_path.name, "dump_sha256": sha}
  (out_dir / f"{stem}.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
  return npz_path, sha


# ---------------------------------------------------------------------------------------------
# 3. End-to-end synthetic parity & 8-mutant sensitivity tests
# ---------------------------------------------------------------------------------------------
def test_v3_harness_clean_pass_and_all_8_mutants_caught(tmp_path: Path) -> None:
  """Clean Phase 1+2 arms pass in band; all 8 mutants trip finite over-band diffs with 0 crashes."""
  potts_dump_f64, mc_model_f64 = _build_tie_free_potts_oracle_fixture()
  potts_dump_f32 = {
    k: (v.astype(np.float32) if v.dtype == np.float64 and not k.startswith("potts_traj/u_") else v)
    for k, v in potts_dump_f64.items()
  }
  mc_model_f32 = SimpleNamespace(
    mpnn=SimpleNamespace(features=v3._cast(mc_model_f64.mpnn.features, "float32"))
  )  # noqa: SLF001
  packer_dump_f32, packer_model = _build_packer_oracle_fixture()

  # Round-trip through real sealed .npz + manifest + pinned sha256 verification.
  pinned: dict[str, str] = {}
  _, pinned["caliby_1ubq_float64"] = _seal_synthetic_npz(
    tmp_path, "caliby_1ubq_float64", potts_dump_f64
  )
  _, pinned["caliby_1ubq_float32"] = _seal_synthetic_npz(
    tmp_path, "caliby_1ubq_float32", potts_dump_f32
  )
  _, pinned["caliby_packer_010_1ubq_float32"] = _seal_synthetic_npz(
    tmp_path, "caliby_packer_010_1ubq_float32", packer_dump_f32
  )

  loaded_potts = {
    "caliby/float64": v3.load_dump(tmp_path, "caliby", "float64", pinned),
    "caliby/float32": v3.load_dump(tmp_path, "caliby", "float32", pinned),
  }
  loaded_packer = {
    "caliby_packer_010/float32": v3.load_dump(tmp_path, "caliby_packer_010", "float32", pinned),
  }

  result = v3.run_v3_suite(
    potts_dumps=loaded_potts,
    packer_dumps=loaded_packer,
    potts_models={"caliby/float64": mc_model_f64, "caliby/float32": mc_model_f32},
    packer_models={"caliby_packer_010/float32": packer_model},
    mutants=v3.ALL_V3_MUTANTS,
    weight_source="synthetic_fixture",
    pinned_sha=pinned,
  )

  # Clean arms: Phase 1 trajectory (f64 + f32), Phase 1 dist, multi-chain, Phase 2 50-step Euler Packer
  assert result["clean"] == "pass", f"Clean summary failed: {result['clean_summary']}"
  assert result["n_potts_traj_arms"] == 2
  assert result["n_potts_traj_arms_in_band"] == 2
  assert result["potts_traj_max_token_mismatches"] == 0
  assert result["n_potts_dist_arms"] == 2
  assert result["n_potts_dist_arms_in_band"] == 2
  assert result["n_packer_euler_arms"] == 1
  assert result["n_packer_euler_arms_in_band"] == 1
  assert result["n_multichain_arms"] == 2
  assert result["n_multichain_arms_in_band"] == 2

  # Instrument sensitivity positive controls: every single one of the 8 mutants caught!
  assert result["n_potts_mutants"] == 4
  assert result["n_potts_mutants_tripped"] == 4
  assert result["n_packer_mutants"] == 4
  assert result["n_packer_mutants_tripped"] == 4
  assert result["n_listed"] == 8
  assert result["n_failed"] == 8
  assert result["n_crashed"] == 0

  for mutant_name in v3.ALL_V3_MUTANTS:
    detail = result["mutant_detail"][mutant_name]
    assert detail["status"] == "failed", f"Mutant {mutant_name} survived: {detail}"
    assert detail["crashed"] is False, f"Mutant {mutant_name} crashed: {detail}"
    for arm_name, arm_summary in detail["arms"].items():
      assert arm_summary["n_nonfinite"] == 0, (
        f"Mutant {mutant_name} nonfinite on {arm_name}: {arm_summary}"
      )
      assert arm_summary["n_over_band_finite"] > 0, (
        f"Mutant {mutant_name} did not trip finite over-band on {arm_name}: {arm_summary}"
      )

  # Verify every [result_schema] key in caliby_parity_v3.bth.toml is emitted by run_v3_suite.
  sidecar = tomllib.loads((_PARITY_DIR / "caliby_parity_v3.bth.toml").read_text(encoding="utf-8"))
  schema_keys = set(sidecar["result_schema"])
  assert schema_keys <= set(result), f"Missing result_schema keys: {schema_keys - set(result)}"


def test_load_dump_rejects_unpinned_or_tampered_npz(tmp_path: Path) -> None:
  """``load_dump`` refuses missing pinned-sha entries and detects corrupted dumps."""
  npz_path, sha = _seal_synthetic_npz(tmp_path, "caliby_1ubq_float64", {"x": np.array([1.0])})

  with pytest.raises(RuntimeError, match="no pinned sha256"):
    v3.load_dump(tmp_path, "caliby", "float64", {})

  with pytest.raises(RuntimeError, match="dump sha256"):
    v3.load_dump(tmp_path, "caliby", "float64", {"caliby_1ubq_float64": "0" * 64})

  # Tamper the .npz file on disk -> must fail even with original pinned sha
  npz_path.write_bytes(npz_path.read_bytes() + b"corrupt")
  with pytest.raises(RuntimeError, match="dump sha256"):
    v3.load_dump(tmp_path, "caliby", "float64", {"caliby_1ubq_float64": sha})


def test_potts_proposals_preserve_float64_lcp_precision() -> None:
  """``potts_proposal_dlmc`` and ``potts_proposal_gibbs`` pass ``dtype=u_i.dtype`` to ``complexity_lcp``.

  Regression guard against the ~2.8e-6 f32 downcast drift in float64 mode.
  """
  rng = np.random.default_rng(20261203)
  seq_len, num_k, num_states = 36, 6, 21
  h = jnp.asarray(rng.normal(0.0, 0.4, size=(1, seq_len, num_states)), dtype=jnp.float64)
  j_raw = rng.normal(0.0, 0.2, size=(1, seq_len, num_k, num_states, num_states))
  j_arr = jnp.asarray(j_raw, dtype=jnp.float64)
  e_idx = jnp.asarray(
    [[[(i + off) % seq_len for off in range(1, num_k + 1)] for i in range(seq_len)]],
    dtype=jnp.int32,
  )
  mask_i = jnp.ones((1, seq_len), dtype=jnp.float64)
  mask_ij = jnp.ones((1, seq_len, num_k), dtype=jnp.float64)
  safe_mask = jnp.ones((1, seq_len, num_states), dtype=jnp.bool_).at[:, :, 20:].set(False)
  # Low-complexity sequence (only tokens 0..2) so LCP penalty and gradient are strictly active
  s_cur = jnp.asarray(rng.integers(0, 3, size=(1, seq_len)), dtype=jnp.int32)
  c_comp = psmp.compute_lcp_chain_ids(jnp.zeros((1, seq_len), dtype=jnp.int32), mask_i)

  u_base, u_i_base = psmp.compute_potts_energy(s_cur, h, j_arr, e_idx, mask_i=mask_i, mask_ij=mask_ij)
  u_lcp_f64, grad_f64 = psmp.complexity_lcp(
    s_cur, c_comp, num_states=num_states, dtype=jnp.float64, return_grad=True
  )
  assert float(u_lcp_f64[0]) > 1.0, "LCP penalty must be non-trivial to exercise f64 precision"

  for diff_pen in (True, False):
    u_g, logp_g = psmp.potts_proposal_gibbs(
      s_cur,
      h,
      j_arr,
      e_idx,
      mask_i,
      mask_ij,
      safe_mask,
      temperature=0.25,
      c_complexity=c_comp,
      differentiable_penalty=diff_pen,
    )
    u_d, logp_d = psmp.potts_proposal_dlmc(
      s_cur,
      h,
      j_arr,
      e_idx,
      mask_i,
      mask_ij,
      safe_mask,
      temperature=0.25,
      c_complexity=c_comp,
      differentiable_penalty=diff_pen,
    )
    assert u_g.dtype == jnp.float64
    assert logp_g.dtype == jnp.float64
    assert u_d.dtype == jnp.float64
    assert logp_d.dtype == jnp.float64

    ref_u = u_base + u_lcp_f64
    assert float(jnp.max(jnp.abs(u_g - ref_u))) <= 1e-12
    assert float(jnp.max(jnp.abs(u_d - ref_u))) <= 1e-12

    ref_ui_g = u_i_base + (0.5 * grad_f64 if diff_pen else 0.0)
    ref_logits_g = jnp.where(safe_mask, -ref_ui_g / 0.25, jnp.asarray(-jnp.inf, dtype=jnp.float64))
    ref_logp_g = jax.nn.log_softmax(ref_logits_g, axis=-1)
    assert float(jnp.max(jnp.abs(logp_g[:, :, :20] - ref_logp_g[:, :, :20]))) <= 1e-12
