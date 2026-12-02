# ruff: noqa: S101
"""Unit tests for Caliby packer upstream 50-step Euler ODE + self-conditioning + Atom37 (#3240)."""

from __future__ import annotations

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.families.caliby.sidechain_diffusion import (
  AF2_BB_IDXS,
  AF2_SCN_IDXS,
  AF2_STANDARD_ATOM37_MASK,
  EDM_DEFAULT_NUM_STEPS,
  EDM_DEFAULT_RHO,
  EDM_DEFAULT_S_MAX,
  EDM_DEFAULT_S_MIN,
  EDM_DEFAULT_STEP_SCALE,
  CalibySidechainMLP,
  _extract_scn33_mask,
  edm_sidechain_sample,
  edm_sigma,
  edm_sigma_schedule,
  edm_timesteps,
  global_to_local_scn,
  local_to_global_scn_atom37,
  rigid_from_3_points,
  sample_sidechains_atom37,
)


def _toy_backbone_inputs(
  aatype_list: tuple[int, ...] = (17, 18, 1, 13, 11, 7),  # W, Y, R, F, K, G
) -> dict[str, jax.Array]:
  """Construct a synthetic non-collinear backbone fixture with heavy-atom residue types."""
  num_l = len(aatype_list)
  xyz = np.zeros((num_l, 23, 3), dtype=np.float32)
  for i in range(num_l):
    # Offset CA away from origin so CA != (0, 0, 0) and N-CA-C is non-collinear.
    cx, cy, cz = 3.8 * i + 2.5, 1.5 * ((-1) ** i) + 3.0, 0.7 * i - 1.25
    xyz[i, 0] = [cx - 1.46, cy + 0.1, cz - 0.2]  # N
    xyz[i, 1] = [cx, cy, cz]  # CA
    xyz[i, 2] = [cx + 0.54, cy + 1.42, cz + 0.15]  # C
    xyz[i, 3] = [cx + 1.75, cy + 1.65, cz + 0.35]  # O

  atom23_mask = np.zeros((num_l, 23), dtype=np.float32)
  atom23_mask[:, :4] = 1.0
  return {
    "atom23_xyz": jnp.asarray(xyz, dtype=jnp.float32),
    "atom23_mask": jnp.asarray(atom23_mask, dtype=jnp.float32),
    "token_mask": jnp.ones((num_l,), dtype=jnp.float32),
    "residue_idx": jnp.arange(1, num_l + 1, dtype=jnp.int32),
    "token_idx": jnp.arange(num_l, dtype=jnp.int32),
    "asym_id": jnp.zeros((num_l,), dtype=jnp.int32),
    "entity_id": jnp.zeros((num_l,), dtype=jnp.int32),
    "sym_id": jnp.zeros((num_l,), dtype=jnp.int32),
    "aatype": jnp.asarray(aatype_list, dtype=jnp.int32),
  }


def _toy_packer(seed: int = 17) -> CalibySidechainMLP:
  """Construct a lightweight CalibySidechainMLP with deterministic non-zero weights."""
  return CalibySidechainMLP(
    depth=2,
    num_encoder_layers=1,
    num_decoder_layers=1,
    key=jax.random.PRNGKey(seed),
  )


def test_edm_schedule_exact_upstream_defaults_and_no_zero_drop() -> None:
  """Verify t=linspace(0,1,51), upstream EDM constants, and no terminal sigma=0 drop."""
  assert EDM_DEFAULT_NUM_STEPS == 50
  assert EDM_DEFAULT_S_MIN == 0.01
  assert EDM_DEFAULT_S_MAX == 80.0
  assert EDM_DEFAULT_RHO == 7.0
  assert EDM_DEFAULT_STEP_SCALE == 1.5

  default_packer = _toy_packer(seed=1)
  assert default_packer.s_min == 0.01
  assert default_packer.s_max == 80.0
  assert default_packer.rho == 7.0
  assert default_packer.sigma_data == 1.0

  sched_params = inspect.signature(edm_sigma_schedule).parameters
  assert sched_params["num_steps"].default == 50
  assert sched_params["s_min"].default == 0.01
  assert sched_params["s_max"].default == 80.0
  assert sched_params["rho"].default == 7.0

  for fn in (sample_sidechains_atom37, edm_sidechain_sample):
    params = inspect.signature(fn).parameters
    assert params["num_steps"].default == 50
    assert params["s_min"].default is None  # inherits packer.s_min (0.01)
    assert params["s_max"].default is None  # inherits packer.s_max (80.0)
    assert params["rho"].default is None  # inherits packer.rho (7.0)
    assert params["step_scale"].default == 1.5
    assert params["use_self_conditioning"].default is True
    assert params["prior_z"].default is None

  ts = edm_timesteps()
  assert ts.shape == (51,)
  expected_ts = jnp.linspace(0.0, 1.0, 51, dtype=jnp.float32)
  assert jnp.array_equal(ts, expected_ts)

  sigmas = edm_sigma_schedule()
  assert sigmas.shape == (51,)
  # Exact upstream EDM.sigma(t) formula (edm_interpolant.py:61-70)
  inv_rho = 1.0 / 7.0
  expected_sigmas = (80.0**inv_rho + expected_ts * (0.01**inv_rho - 80.0**inv_rho)) ** 7.0
  np.testing.assert_allclose(np.asarray(sigmas), np.asarray(expected_sigmas), rtol=1e-6, atol=1e-6)

  # Endpoints: pure noise at t=0 (s_max=80.0) and s_min=0.01 at t=1 (NO terminal sigma=0.0 drop!)
  assert float(sigmas[0]) == pytest.approx(80.0, rel=1e-5)
  assert float(sigmas[-1]) == pytest.approx(0.01, rel=1e-5)
  assert float(jnp.min(sigmas)) > 0.0
  assert bool(jnp.all(sigmas[:-1] > sigmas[1:]))

  # Scaling with non-unit sigma_data
  sigmas_sd = edm_sigma(ts, sigma_data=2.5)
  np.testing.assert_allclose(np.asarray(sigmas_sd), np.asarray(sigmas) * 2.5, rtol=1e-6, atol=1e-6)


def test_euler_ode_matches_upstream_step_by_step_reference() -> None:
  """Verify jax.lax.scan Euler ODE matches an explicit step-by-step upstream reference loop."""
  packer = _toy_packer(seed=23)
  inp = _toy_backbone_inputs()
  num_l = int(inp["atom23_xyz"].shape[0])
  prior_z = jax.random.normal(jax.random.PRNGKey(31), (num_l, 33, 3), dtype=jnp.float32)
  num_steps = 6

  actual = sample_sidechains_atom37(
    packer,
    inp["atom23_xyz"],
    inp["atom23_mask"],
    inp["token_mask"],
    inp["residue_idx"],
    inp["token_idx"],
    inp["asym_id"],
    inp["entity_id"],
    inp["sym_id"],
    inp["aatype"],
    num_steps=num_steps,
    prior_z=prior_z,
  )

  # Reference implementation directly mirroring upstream scn_diffusion_mlp.py:110-155
  bb_only_mask = jnp.concatenate([inp["atom23_mask"][:, :5], jnp.zeros((num_l, 18))], axis=1)
  h_v, _, _, _ = packer.mpnn(
    atom23_xyz=inp["atom23_xyz"] * bb_only_mask[..., None],
    atom23_mask=bb_only_mask,
    token_mask=inp["token_mask"],
    residue_idx=inp["residue_idx"],
    token_idx=inp["token_idx"],
    asym_id=inp["asym_id"],
    entity_id=inp["entity_id"],
    sym_id=inp["sym_id"],
    aatype=inp["aatype"],
  )
  ts = jnp.linspace(0.0, 1.0, num_steps + 1, dtype=jnp.float32)
  sigmas = edm_sigma(ts, sigma_data=packer.sigma_data, s_min=0.01, s_max=80.0, rho=7.0)
  scn_mask = jnp.broadcast_to(inp["token_mask"][:, None], (num_l, 33))
  xt = prior_z * sigmas[0]
  x_cond: jax.Array | None = None
  for i in range(num_steps):
    sig_cur = sigmas[i]
    sig_next = sigmas[i + 1]
    x1_pred = packer.denoise_from_trunk(
      xt,
      jnp.full((num_l,), sig_cur, dtype=jnp.float32),
      h_v,
      scn_mask,
      x_cond=x_cond,
      aatype=inp["aatype"],
    )
    score = (xt - x1_pred) / sig_cur * 1.5
    xt = xt + (sig_next - sig_cur) * score
    x_cond = x1_pred
  expected = local_to_global_scn_atom37(
    xt,
    inp["atom23_xyz"],
    inp["atom23_mask"],
    aatype=inp["aatype"],
  )
  np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-5, atol=1e-5)


def test_self_conditioning_starts_at_step_1_and_changes_output() -> None:
  """Self-conditioning is zero at step 0, feeds x1_pred at step >= 1, and shifts output > 1e-3."""
  packer = _toy_packer(seed=41)
  inp = _toy_backbone_inputs()
  num_l = int(inp["atom23_xyz"].shape[0])
  prior_z = jax.random.normal(jax.random.PRNGKey(42), (num_l, 33, 3), dtype=jnp.float32)

  # Step 0 only (num_steps=1): self-conditioning is zeros in both modes -> identical output.
  out_1_sc = sample_sidechains_atom37(
    packer,
    inp["atom23_xyz"],
    inp["atom23_mask"],
    inp["token_mask"],
    inp["residue_idx"],
    inp["token_idx"],
    inp["asym_id"],
    inp["entity_id"],
    inp["sym_id"],
    inp["aatype"],
    num_steps=1,
    use_self_conditioning=True,
    prior_z=prior_z,
  )
  out_1_nosc = sample_sidechains_atom37(
    packer,
    inp["atom23_xyz"],
    inp["atom23_mask"],
    inp["token_mask"],
    inp["residue_idx"],
    inp["token_idx"],
    inp["asym_id"],
    inp["entity_id"],
    inp["sym_id"],
    inp["aatype"],
    num_steps=1,
    use_self_conditioning=False,
    prior_z=prior_z,
  )
  assert jnp.array_equal(out_1_sc, out_1_nosc)

  # Multi-step (num_steps=8): step >= 1 feeds x1_pred -> measurably different output (> 1e-3).
  out_sc = sample_sidechains_atom37(
    packer,
    inp["atom23_xyz"],
    inp["atom23_mask"],
    inp["token_mask"],
    inp["residue_idx"],
    inp["token_idx"],
    inp["asym_id"],
    inp["entity_id"],
    inp["sym_id"],
    inp["aatype"],
    num_steps=8,
    use_self_conditioning=True,
    prior_z=prior_z,
  )
  out_nosc = sample_sidechains_atom37(
    packer,
    inp["atom23_xyz"],
    inp["atom23_mask"],
    inp["token_mask"],
    inp["residue_idx"],
    inp["token_idx"],
    inp["asym_id"],
    inp["entity_id"],
    inp["sym_id"],
    inp["aatype"],
    num_steps=8,
    use_self_conditioning=False,
    prior_z=prior_z,
  )
  max_diff = float(jnp.max(jnp.abs(out_sc - out_nosc)))
  assert max_diff > 1e-3, f"self-conditioning had no measurable effect (max_diff={max_diff})"


def test_atom37_33_slot_non_truncation_and_negative_control() -> None:
  """All 33 AF2_SCN_IDXS slots (incl. Atom37 23..35 for W/Y/R/F/K) are denoised and populated."""
  # Residues: 0=TRP(17), 1=TYR(18), 2=ARG(1), 3=PHE(13), 4=LYS(11), 5=GLY(7)
  inp = _toy_backbone_inputs((17, 18, 1, 13, 11, 7))
  packer = _toy_packer(seed=53)
  num_l = int(inp["atom23_xyz"].shape[0])
  prior_z = jax.random.normal(jax.random.PRNGKey(54), (num_l, 33, 3), dtype=jnp.float32)

  # Negative control: old Atom23 _extract_scn33_mask zeroed all 14 slots 19..32 (Atom37 23..36).
  old_gen_mask = inp["atom23_mask"].at[:, 4:].set(inp["atom23_mask"][:, 1:2])
  old_scn33_mask = _extract_scn33_mask(old_gen_mask)
  assert jnp.all(old_scn33_mask[:, 19:33] == 0.0), (
    "negative control: Atom23 mask zeroes slots 19..32"
  )

  atom37 = sample_sidechains_atom37(
    packer,
    inp["atom23_xyz"],
    inp["atom23_mask"],
    inp["token_mask"],
    inp["residue_idx"],
    inp["token_idx"],
    inp["asym_id"],
    inp["entity_id"],
    inp["sym_id"],
    inp["aatype"],
    num_steps=5,
    prior_z=prior_z,
  )
  assert atom37.shape == (num_l, 37, 3)
  assert jnp.all(jnp.isfinite(atom37))

  # Backbone N(0), CA(1), C(2), O(4) preserved exactly from Atom23 slots (0, 1, 2, 3)
  assert jnp.allclose(atom37[:, 0, :], inp["atom23_xyz"][:, 0, :], atol=1e-6)
  assert jnp.allclose(atom37[:, 1, :], inp["atom23_xyz"][:, 1, :], atol=1e-6)
  assert jnp.allclose(atom37[:, 2, :], inp["atom23_xyz"][:, 2, :], atol=1e-6)
  assert jnp.allclose(atom37[:, 4, :], inp["atom23_xyz"][:, 3, :], atol=1e-6)
  assert AF2_BB_IDXS == (0, 1, 2, 4)
  assert len(AF2_SCN_IDXS) == 33

  # Heavy sidechain atoms beyond Atom23 index 22 (AF2_SCN_IDXS slots 19..32 -> Atom37 23..35)
  # must have non-zero denoised local offsets (not zeroed, not collapsed onto CA).
  ca_xyz = inp["atom23_xyz"][:, 1, :]
  heavy_atoms_beyond_22 = {
    0: (24, 28, 33, 34),  # TRP: NE1, CH2, CZ2, CZ3
    1: (31, 32),  # TYR: OH, CZ
    2: (23, 29, 30, 32),  # ARG: NE, NH1, NH2, CZ
    3: (32,),  # PHE: CZ
    4: (35,),  # LYS: NZ
  }
  for res_i, atom37_indices in heavy_atoms_beyond_22.items():
    for a_idx in atom37_indices:
      coord = atom37[res_i, a_idx]
      assert float(jnp.linalg.norm(coord)) > 1e-4, f"res {res_i} atom37[{a_idx}] is zero"
      assert float(jnp.linalg.norm(coord - ca_xyz[res_i])) > 1e-4, (
        f"res {res_i} atom37[{a_idx}] collapsed onto CA"
      )

  # GLY (res 5) has no sidechain atoms -> all 33 sidechain slots land on CA (ghost atom fill)
  gly_scn = atom37[5, jnp.array(AF2_SCN_IDXS, dtype=jnp.int32), :]
  assert jnp.allclose(gly_scn, ca_xyz[5][None, :], atol=1e-5)

  # OXT (slot 36) is excluded in AF2_STANDARD_ATOM37_MASK -> lands on CA for every residue
  assert jnp.all(AF2_STANDARD_ATOM37_MASK[:, 36] == 0.0)
  assert jnp.allclose(atom37[:, 36, :], ca_xyz, atol=1e-5)

  # Round-trip check: global_to_local_scn <-> local_to_global_scn_atom37 preserves all 33 slots
  full_mask37 = AF2_STANDARD_ATOM37_MASK[inp["aatype"]]
  roundtrip_local = global_to_local_scn(atom37, full_mask37)
  roundtrip_atom37 = local_to_global_scn_atom37(
    roundtrip_local,
    atom37,
    full_mask37,
    aatype=inp["aatype"],
  )
  np.testing.assert_allclose(np.asarray(roundtrip_atom37), np.asarray(atom37), atol=1e-5)


def test_prior_z_injection_determinism_and_sensitivity() -> None:
  """Identical prior_z is bit-identical across keys; different prior_z shifts output."""
  packer = _toy_packer(seed=61)
  inp = _toy_backbone_inputs()
  num_l = int(inp["atom23_xyz"].shape[0])
  z_a = jax.random.normal(jax.random.PRNGKey(100), (num_l, 33, 3), dtype=jnp.float32)
  z_b = jax.random.normal(jax.random.PRNGKey(200), (num_l, 33, 3), dtype=jnp.float32)

  out_a_k0 = sample_sidechains_atom37(
    packer,
    inp["atom23_xyz"],
    inp["atom23_mask"],
    inp["token_mask"],
    inp["residue_idx"],
    inp["token_idx"],
    inp["asym_id"],
    inp["entity_id"],
    inp["sym_id"],
    inp["aatype"],
    num_steps=5,
    prior_z=z_a,
    key=jax.random.PRNGKey(0),
  )
  out_a_k999 = sample_sidechains_atom37(
    packer,
    inp["atom23_xyz"],
    inp["atom23_mask"],
    inp["token_mask"],
    inp["residue_idx"],
    inp["token_idx"],
    inp["asym_id"],
    inp["entity_id"],
    inp["sym_id"],
    inp["aatype"],
    num_steps=5,
    prior_z=z_a,
    key=jax.random.PRNGKey(999),
  )
  out_a_none = sample_sidechains_atom37(
    packer,
    inp["atom23_xyz"],
    inp["atom23_mask"],
    inp["token_mask"],
    inp["residue_idx"],
    inp["token_idx"],
    inp["asym_id"],
    inp["entity_id"],
    inp["sym_id"],
    inp["aatype"],
    num_steps=5,
    prior_z=z_a,
    key=None,
  )
  assert jnp.array_equal(out_a_k0, out_a_k999)
  assert jnp.array_equal(out_a_k0, out_a_none)

  # Transitional deprecated kwargs (s_churn, use_heun) have zero effect (deterministic Euler ODE)
  out_a_deprecated = edm_sidechain_sample(
    packer,
    inp["atom23_xyz"],
    inp["atom23_mask"],
    inp["token_mask"],
    inp["residue_idx"],
    inp["token_idx"],
    inp["asym_id"],
    inp["entity_id"],
    inp["sym_id"],
    inp["aatype"],
    num_steps=5,
    prior_z=z_a,
    s_churn=5.0,
    use_heun=True,
    output_format="atom37",
  )
  assert jnp.array_equal(out_a_k0, out_a_deprecated)

  # Different prior_z moves output significantly
  out_b = sample_sidechains_atom37(
    packer,
    inp["atom23_xyz"],
    inp["atom23_mask"],
    inp["token_mask"],
    inp["residue_idx"],
    inp["token_idx"],
    inp["asym_id"],
    inp["entity_id"],
    inp["sym_id"],
    inp["aatype"],
    num_steps=5,
    prior_z=z_b,
  )
  assert float(jnp.max(jnp.abs(out_a_k0 - out_b))) > 1e-3


def test_rigid_from_3_points_matches_atomworks_x1_c_x2_ca_x3_n() -> None:
  """``rigid_from_3_points(C, CA, N)`` puts e1 along N-CA matching atomworks ``(x1=C, x2=CA, x3=N)``."""
  ca = jnp.array([[0.0, 0.0, 0.0], [1.0, 2.0, -1.0]], dtype=jnp.float32)
  n = jnp.array([[1.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=jnp.float32)
  c = jnp.array([[0.0, 0.0, 1.0], [3.0, 2.0, -1.0]], dtype=jnp.float32)
  rot, trans = rigid_from_3_points(c, ca, n)

  # Residue 0 matches atomworks docstring example: x1=C=(0,0,1), x2=CA=(0,0,0), x3=N=(1,0,0)
  expected_r0 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
  np.testing.assert_allclose(np.asarray(rot[0]), expected_r0, atol=1e-6)
  np.testing.assert_allclose(np.asarray(trans), np.asarray(ca), atol=1e-6)
  # e1 (column 0) always points along normalize(N - CA)
  expected_e1_r1 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
  np.testing.assert_allclose(np.asarray(rot[1, :, 0]), expected_e1_r1, atol=1e-6)
