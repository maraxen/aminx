# ruff: noqa: S101
"""Unit tests for FAMPNN ``sidechain_pack`` (#3252, upstream ``SeqDenoiser.sidechain_pack`` / ``pack.yaml``)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.families.fampnn.constants import FAMPNN_TO_AMINX_PERM, NON_BB_IDXS_ARR
from aminx.families.fampnn.driver import FAMPNNDriver, FAMPNNPrepared
from aminx.families.fampnn.model import FAMPNNModel
from aminx.families.fampnn.sampler import (
  X_TOKEN,
  PackNoise,
  SamplerNoise,
  draw_pack_noise,
  mar_sample_upstream,
  override_masks,
  sidechain_pack_upstream,
  timestep_schedule,
)
from aminx.host.family_driver import FamilyBatch
from aminx.run.options import FAMPNNOptions

NUM_L = 6
SCN_STEPS = 3


class _Fixture(NamedTuple):
  x: jax.Array
  aatype_f: jax.Array
  valid: jax.Array
  missing: jax.Array
  ridx: jax.Array
  cidx: jax.Array
  prep: FAMPNNPrepared


def _make_fixture() -> _Fixture:
  rng = np.random.default_rng(19)
  ca = np.stack(
    [np.arange(NUM_L, dtype=np.float32) * 3.8, np.sin(np.arange(NUM_L)), np.cos(np.arange(NUM_L))],
    axis=-1,
  ).astype(np.float32)
  xyz = np.zeros((NUM_L, 37, 3), dtype=np.float32)
  xyz[:, 1] = ca
  xyz[:, 0] = ca + np.array([-1.2, 0.6, 0.0], dtype=np.float32)
  xyz[:, 2] = ca + np.array([1.3, 0.5, 0.1], dtype=np.float32)
  xyz[:, 4] = xyz[:, 2] + np.array([0.0, 1.2, 0.3], dtype=np.float32)
  xyz[:, 3] = ca + np.array([0.2, -1.0, 1.1], dtype=np.float32)  # CB
  xyz[:, 5] = ca + np.array([0.4, -2.1, 1.8], dtype=np.float32)  # CG
  xyz += rng.normal(scale=0.05, size=xyz.shape).astype(np.float32) * (
    np.abs(xyz).sum(-1, keepdims=True) > 0
  )
  mask37 = np.zeros((NUM_L, 37), dtype=np.float32)
  mask37[:, [0, 1, 2, 3, 4, 5]] = 1.0
  aatype_f = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
  ridx = np.arange(1, NUM_L + 1, dtype=np.int32)
  cidx = np.zeros((NUM_L,), dtype=np.int32)
  prep = FAMPNNPrepared(
    atom37_xyz=xyz,
    atom37_mask=mask37,
    mask=np.ones((NUM_L,), dtype=np.float32),
    residue_idx=ridx,
    chain_idx=cidx,
    aatype_aminx=np.asarray(FAMPNN_TO_AMINX_PERM)[aatype_f].astype(np.int32),
    aatype_fampnn=aatype_f,
    missing_atom_mask=np.zeros((NUM_L, 37), dtype=np.float32),
    chain_id_mapping={"A": 0},
  )
  return _Fixture(
    x=jnp.asarray(xyz),
    aatype_f=jnp.asarray(aatype_f),
    valid=jnp.ones((NUM_L,), dtype=jnp.float32),
    missing=jnp.zeros((NUM_L, 37), dtype=jnp.float32),
    ridx=jnp.asarray(ridx),
    cidx=jnp.asarray(cidx),
    prep=prep,
  )


def _make_model() -> FAMPNNModel:
  return FAMPNNModel(
    num_encoder_layers=1,
    num_decoder_layers=1,
    use_sidechain_features=True,
    num_gvp_layers=1,
    gvp_w_out_mode="gvp",
    gvp_rotate_out=False,
    has_w_out=True,
    scn_depth=1,
    has_f_embedder=True,
    has_confidence=True,
    conf_has_upstream_heads=True,
    conf_num_bins=16,
    scn_sigma_data=0.64,
    key=jax.random.PRNGKey(31),
  )


def test_sidechain_pack_upstream_full_and_partial_overrides() -> None:
  """``sidechain_pack_upstream`` packs full or partial sequences and keeps fixed sidechains."""
  fx = _make_fixture()
  model = _make_model()
  ts_scn = timestep_schedule("linear", SCN_STEPS, 0.0, 1.0)
  noise = draw_pack_noise(jax.random.PRNGKey(0), NUM_L, SCN_STEPS, s_churn=0.0)

  full = sidechain_pack_upstream(
    model,
    fx.x,
    fx.aatype_f,
    fx.valid,
    fx.missing,
    fx.ridx,
    fx.cidx,
    noise,
    timesteps_scn=ts_scn,
    step_scale=1.5,
    s_churn=0.0,
  )
  assert full.x_final.shape == (NUM_L, 37, 3)
  assert bool(jnp.all(jnp.isfinite(full.x_final)))
  assert bool(jnp.all(jnp.isfinite(full.psce)))
  np.testing.assert_array_equal(np.asarray(full.aatype_final), np.asarray(fx.aatype_f))
  scn_out = np.asarray(full.x_final)[:, np.asarray(NON_BB_IDXS_ARR)]
  scn_in = np.asarray(fx.x)[:, np.asarray(NON_BB_IDXS_ARR)]
  assert not np.allclose(scn_out, scn_in, atol=1e-3)
  assert bool(jnp.any(full.psce > 0.0))

  # Partial sequence + fixed sidechain at A1-2 (indices 0, 1)
  aov, sov = override_masks("A1-4", "A1-2", {"A": 0}, fx.ridx, fx.cidx, mode="packing")
  partial = sidechain_pack_upstream(
    model,
    fx.x,
    fx.aatype_f,
    fx.valid,
    fx.missing,
    fx.ridx,
    fx.cidx,
    noise,
    aatype_override_mask=aov.astype(jnp.float32),
    scn_override_mask=sov.astype(jnp.float32),
    timesteps_scn=ts_scn,
    step_scale=1.5,
    s_churn=0.0,
  )
  # Fixed sidechains (0, 1) match input and have psce == 0.0; unfixed seq (4, 5) stay X and zeroed
  np.testing.assert_allclose(
    np.asarray(partial.x_final)[:2, np.asarray(NON_BB_IDXS_ARR)],
    scn_in[:2],
    atol=1e-5,
  )
  np.testing.assert_allclose(np.asarray(partial.psce)[:2], 0.0, atol=1e-7)
  assert int(partial.aatype_final[4]) == X_TOKEN
  assert int(partial.aatype_final[5]) == X_TOKEN
  np.testing.assert_allclose(
    np.asarray(partial.x_final)[4:, np.asarray(NON_BB_IDXS_ARR)],
    0.0,
    atol=1e-7,
  )
  np.testing.assert_allclose(np.asarray(partial.psce)[4:], 0.0, atol=1e-7)
  # Packed positions (2, 3) differ from input and have non-zero psce
  assert not np.allclose(
    np.asarray(partial.x_final)[2:4, np.asarray(NON_BB_IDXS_ARR)],
    scn_in[2:4],
    atol=1e-3,
  )
  assert bool(jnp.any(partial.psce[2:4] > 0.0))


def test_sidechain_pack_matches_mar_repack_last_path() -> None:
  """``sidechain_pack_upstream`` and ``mar_sample_upstream(..., repack_last=True)`` match."""
  fx = _make_fixture()
  model = _make_model()
  ts_seq = timestep_schedule("linear", 1, 0.0, 1.0)
  ts_scn = timestep_schedule("linear", SCN_STEPS, 0.0, 1.0)
  rng = np.random.default_rng(12)
  prior_z = jnp.asarray(rng.standard_normal((2, NUM_L, 33, 3)), dtype=jnp.float32)
  churn_z = jnp.asarray(rng.standard_normal((2, SCN_STEPS, NUM_L, 33, 3)), dtype=jnp.float32)
  mar_noise = SamplerNoise(
    decoding_u=jnp.asarray(rng.random(NUM_L), dtype=jnp.float32),
    categorical_u=jnp.asarray(rng.random((1, NUM_L)), dtype=jnp.float32),
    prior_z=prior_z,
    churn_z=churn_z,
  )
  aov = jnp.ones((NUM_L,), dtype=jnp.float32)
  sov = jnp.zeros((NUM_L,), dtype=jnp.float32)
  mar_res = mar_sample_upstream(
    model,
    fx.x,
    fx.aatype_f,
    fx.valid,
    fx.missing,
    fx.ridx,
    fx.cidx,
    ts_seq,
    mar_noise,
    temperature=0.0,
    seq_only=False,
    repack_last=True,
    psce_threshold=None,
    aatype_override_mask=aov,
    scn_override_mask=sov,
    timesteps_scn=ts_scn,
    step_scale=1.5,
    s_churn=10.0,
  )
  pack_res = sidechain_pack_upstream(
    model,
    fx.x,
    fx.aatype_f,
    fx.valid,
    fx.missing,
    fx.ridx,
    fx.cidx,
    PackNoise(prior_z=prior_z[1], churn_z=churn_z[1]),
    aatype_override_mask=aov,
    scn_override_mask=sov,
    timesteps_scn=ts_scn,
    step_scale=1.5,
    s_churn=10.0,
  )
  np.testing.assert_allclose(np.asarray(pack_res.x_final), np.asarray(mar_res.x_final), atol=1e-6)
  np.testing.assert_allclose(np.asarray(pack_res.psce), np.asarray(mar_res.psce), atol=1e-6)


def test_driver_sidechain_pack_stages_num_samples_and_methods() -> None:
  """``FAMPNNDriver`` ``sidechain_pack`` supports ``num_samples_per_pdb`` and fixed positions."""
  fx = _make_fixture()
  model = _make_model()
  drv = FAMPNNDriver()
  batch = FamilyBatch(
    input_indices=(0,),
    arrays={"prepared": (fx.prep,)},
    skipped=(),
    lengths=(NUM_L,),
  )
  opt = FAMPNNOptions(num_scn_steps=SCN_STEPS, fixed_pos_seq="", fixed_pos_scn="A1")

  assert drv.handles(None, "sidechain_pack")
  schema = drv.result_schema(None, "sidechain_pack")
  assert schema["sequences"].dims == ("N_samples", "L")
  assert schema["packed_atom37_xyz"].dims == ("N_samples", "L", "Atom37", "xyz")
  assert schema["psce"].dims == ("N_samples", "L", "Atom37")

  spec = SimpleNamespace(random_seed=3, num_samples_per_pdb=3, fampnn=opt)
  stage_out = drv.stages(spec, "sidechain_pack", model)(
    batch,
    chunk_start=0,
    chunk_count=1,
    scalar_dropout=False,
    dropout_key=jax.random.PRNGKey(0),
  )
  assert stage_out["sequences"].shape == (1, 3, NUM_L)
  assert stage_out["packed_atom37_xyz"].shape == (1, 3, NUM_L, 37, 3)
  assert stage_out["psce"].shape == (1, 3, NUM_L, 37)
  xyz = np.asarray(stage_out["packed_atom37_xyz"])[0]
  assert not np.allclose(xyz[0], xyz[1], atol=1e-4)
  assert not np.allclose(xyz[1], xyz[2], atol=1e-4)
  # Fixed sidechain A1 (index 0) matches input across all 3 samples
  for s in range(3):
    np.testing.assert_allclose(
      xyz[s, 0, np.asarray(NON_BB_IDXS_ARR)],
      np.asarray(fx.x)[0, np.asarray(NON_BB_IDXS_ARR)],
      atol=1e-5,
    )

  direct_out = drv.sidechain_pack(
    model,
    fx.prep,
    options=opt,
    num_samples=3,
    key=jax.random.fold_in(jax.random.PRNGKey(0), 3),
  )
  np.testing.assert_allclose(
    np.asarray(stage_out["packed_atom37_xyz"][0]),
    np.asarray(direct_out["packed_atom37_xyz"]),
    atol=1e-6,
  )

  bad_opt = FAMPNNOptions(num_scn_steps=SCN_STEPS, fixed_pos_seq="A1", fixed_pos_scn="A2")
  with pytest.raises(ValueError, match="fixed_pos_scn must lie inside fixed_pos_seq"):
    drv.sidechain_pack(model, fx.prep, options=bad_opt)


def test_sidechain_pack_preserves_overridden_aatype_on_invalid_positions() -> None:
  """Upstream ``sd_model.py:108-109`` masks ``valid`` BEFORE ``where(aov == 1, aatype, ...)``."""
  fx = _make_fixture()
  model = _make_model()
  ts_scn = timestep_schedule("linear", SCN_STEPS, 0.0, 1.0)
  key = jax.random.PRNGKey(11)
  noise = draw_pack_noise(key, NUM_L, SCN_STEPS, s_churn=0.0)
  # Position 0 is invalid (valid[0] == 0) but overridden (aov[0] == 1) with non-zero aatype.
  valid_masked = fx.valid.at[0].set(0.0)
  aov = jnp.ones((NUM_L,), dtype=jnp.float32)
  non_ala_aa = int(fx.aatype_f[1]) if int(fx.aatype_f[1]) != 0 else 5
  aa_in = fx.aatype_f.at[0].set(non_ala_aa)
  res = sidechain_pack_upstream(
    model,
    fx.x,
    aa_in,
    valid_masked,
    fx.missing,
    fx.ridx,
    fx.cidx,
    noise,
    aatype_override_mask=aov,
    scn_override_mask=None,
    timesteps_scn=ts_scn,
    step_scale=1.5,
    s_churn=0.0,
  )
  assert int(res.aatype_final[0]) == non_ala_aa

  # Unoverridden invalid position (aov[2] == 0, valid[2] == 0) still zeroes to 0.
  aov_partial = aov.at[2].set(0.0)
  valid_partial = fx.valid.at[2].set(0.0)
  res_partial = sidechain_pack_upstream(
    model,
    fx.x,
    aa_in,
    valid_partial,
    fx.missing,
    fx.ridx,
    fx.cidx,
    noise,
    aatype_override_mask=aov_partial,
    scn_override_mask=None,
    timesteps_scn=ts_scn,
    step_scale=1.5,
    s_churn=0.0,
  )
  assert int(res_partial.aatype_final[2]) == 0
