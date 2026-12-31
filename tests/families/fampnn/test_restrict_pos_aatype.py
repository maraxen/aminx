# ruff: noqa: S101
"""Unit tests for FAMPNN ``restrict_pos_aatype`` (#3254, upstream ``fampnn_denoiser.py:113-119``)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.families.fampnn.constants import (
  AMINX_ALPHABET,
  FAMPNN_ALPHABET,
  FAMPNN_TO_AMINX_PERM,
)
from aminx.families.fampnn.driver import FAMPNNDriver, FAMPNNPrepared
from aminx.families.fampnn.model import FAMPNNModel
from aminx.families.fampnn.sampler import (
  _X_LOGIT,
  X_TOKEN,
  SamplerNoise,
  apply_restrict_pos_aatype,
  denoiser_call,
  mar_sample_upstream,
  mask_logits_and_scale,
  restrict_pos_aatype_from_allowed,
  restrict_pos_aatype_from_omit,
  timestep_schedule,
)
from aminx.host.family_driver import FamilyBatch
from aminx.run.options import FAMPNNOptions
from aminx.run.specs import SamplingSpecification

NUM_L = 6
S_STEPS = 3
SCN_STEPS = 2


class _Fixture(NamedTuple):
  x: jax.Array
  aatype: jax.Array
  valid: jax.Array
  missing: jax.Array
  ridx: jax.Array
  cidx: jax.Array
  prep: FAMPNNPrepared


def _make_fixture() -> _Fixture:
  ca = jnp.stack(
    [jnp.arange(NUM_L, dtype=jnp.float32) * 3.8, jnp.zeros(NUM_L), jnp.zeros(NUM_L)],
    axis=-1,
  )
  xyz = np.zeros((NUM_L, 37, 3), dtype=np.float32)
  xyz[:, 1] = np.asarray(ca)
  xyz[:, 0] = xyz[:, 1] + np.array([-1.2, 0.6, 0.0], dtype=np.float32)
  xyz[:, 2] = xyz[:, 1] + np.array([1.3, 0.5, 0.1], dtype=np.float32)
  xyz[:, 4] = xyz[:, 2] + np.array([0.0, 1.2, 0.3], dtype=np.float32)
  xyz[:, 3] = xyz[:, 1] + np.array([0.2, -1.0, 1.1], dtype=np.float32)
  mask37 = np.zeros((NUM_L, 37), dtype=np.float32)
  mask37[:, [0, 1, 2, 3, 4]] = 1.0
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
    aatype=jnp.asarray(aatype_f),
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
    has_confidence=False,
    scn_sigma_data=0.64,
    key=jax.random.PRNGKey(13),
  )


def _noise(seed: int = 0) -> SamplerNoise:
  rng = np.random.default_rng(seed)
  return SamplerNoise(
    decoding_u=jnp.asarray(rng.random(NUM_L), dtype=jnp.float32),
    categorical_u=jnp.asarray(rng.random((S_STEPS, NUM_L)), dtype=jnp.float32),
    prior_z=jnp.asarray(rng.standard_normal((S_STEPS + 1, NUM_L, 33, 3)), dtype=jnp.float32),
    churn_z=None,
  )


def test_apply_restrict_pos_aatype_masks_only_restricted_disallowed_positions() -> None:
  """Only ``(restrict_pos_mask == 1.0) & (allowed_aatype_mask == 0.0)`` become ``-1e9``."""
  logits = jnp.arange(3 * 21, dtype=jnp.float32).reshape(3, 21) / 10.0
  pos_mask = jnp.array([1.0, 0.0, 1.0], dtype=jnp.float32)
  # Row 1 has all zeros in allowed_mask, but pos_mask[1] == 0 so it must remain untouched.
  allowed = jnp.zeros((3, 21), dtype=jnp.float32)
  allowed = allowed.at[0, 17].set(1.0)  # pos 0: W only
  allowed = allowed.at[2, 4].set(1.0).at[2, 7].set(1.0)  # pos 2: C and G

  masked = apply_restrict_pos_aatype(logits, (pos_mask, allowed))
  np.testing.assert_allclose(np.asarray(masked[1]), np.asarray(logits[1]))
  assert float(masked[0, 17]) == float(logits[0, 17])
  assert bool(jnp.all(masked[0, jnp.arange(21) != 17] == _X_LOGIT))
  assert float(masked[2, 4]) == float(logits[2, 4])
  assert float(masked[2, 7]) == float(logits[2, 7])

  scaled_logits, scaled_probs = mask_logits_and_scale(logits, 0.5, (pos_mask, allowed))
  assert float(scaled_logits[0, X_TOKEN]) == _X_LOGIT
  assert float(scaled_probs[0, 17]) == pytest.approx(1.0, abs=1e-6)
  assert float(scaled_probs[1, X_TOKEN]) == pytest.approx(0.0, abs=1e-6)
  assert float(jnp.sum(scaled_probs[2, jnp.array([4, 7])])) == pytest.approx(1.0, abs=1e-6)
  # Verify temperature scaling matches masking BEFORE dividing by T
  want_row2 = jax.nn.softmax(
    jnp.where(
      jnp.isin(jnp.arange(21), jnp.array([4, 7])),
      logits[2],
      jnp.asarray(_X_LOGIT, dtype=jnp.float32),
    )
    / 0.5,
  )
  np.testing.assert_allclose(np.asarray(scaled_probs[2]), np.asarray(want_row2), atol=1e-6)


def test_denoiser_call_and_mar_sample_respect_restrict_pos_aatype() -> None:
  """``denoiser_call`` and ``mar_sample_upstream`` sample only allowed amino acids."""
  fx = _make_fixture()
  model = _make_model()
  w_idx = FAMPNN_ALPHABET.index("W")
  c_idx = FAMPNN_ALPHABET.index("C")
  y_idx = FAMPNN_ALPHABET.index("Y")
  restrict = restrict_pos_aatype_from_allowed(NUM_L, {0: "W", 3: "CY"})

  ts_scn = timestep_schedule("linear", SCN_STEPS, 0.0, 1.0)
  noise = _noise(seed=4)
  for temp in (0.0, 1.0):
    call = denoiser_call(
      model,
      fx.x,
      jnp.full((NUM_L,), X_TOKEN, dtype=jnp.int32),
      jnp.zeros((NUM_L,), dtype=jnp.float32),
      valid=fx.valid,
      missing=fx.missing,
      residue_idx=fx.ridx,
      chain_idx=fx.cidx,
      aatype_override=jnp.zeros((NUM_L,), dtype=jnp.int32),
      aatype_override_mask=jnp.zeros((NUM_L,), dtype=jnp.float32),
      temperature=temp,
      categorical_u=None if temp == 0.0 else noise.categorical_u[0],
      prior_z=noise.prior_z[0],
      churn_z=None,
      timesteps_scn=ts_scn,
      step_scale=1.5,
      s_churn=0.0,
      s_noise=1.0,
      s_t_min=0.01,
      s_t_max=50.0,
      conf_min_bin=0.0,
      conf_max_bin=4.0,
      restrict_pos_aatype=restrict,
    )
    assert int(call.aatype_pred[0]) == w_idx
    assert int(call.aatype_pred[3]) in (c_idx, y_idx)
    assert float(call.seq_probs[0, w_idx]) == pytest.approx(1.0, abs=1e-6)
    assert float(call.seq_probs[3, c_idx] + call.seq_probs[3, y_idx]) == pytest.approx(
      1.0,
      abs=1e-6,
    )

  ts_seq = timestep_schedule("linear", S_STEPS, 0.0, 1.0)
  for seed in range(3):
    res = mar_sample_upstream(
      model,
      fx.x,
      fx.aatype,
      fx.valid,
      fx.missing,
      fx.ridx,
      fx.cidx,
      ts_seq,
      _noise(seed),
      temperature=1.0,
      seq_only=False,
      repack_last=True,
      psce_threshold=None,
      restrict_pos_aatype=restrict,
      timesteps_scn=ts_scn,
      step_scale=1.5,
      s_churn=0.0,
    )
    assert int(res.aatype_final[0]) == w_idx
    assert int(res.aatype_final[3]) in (c_idx, y_idx)
    assert bool(jnp.all(res.aatype_final != X_TOKEN))


def test_restrict_helpers_and_validation() -> None:
  """Helper builders validate positions, letters, and non-empty allowed sets."""
  pos_mask, allowed = restrict_pos_aatype_from_allowed(4, {1: "AC", 3: "W"})
  np.testing.assert_array_equal(np.asarray(pos_mask), [0.0, 1.0, 0.0, 1.0])
  assert float(allowed[1, FAMPNN_ALPHABET.index("A")]) == 1.0
  assert float(allowed[1, FAMPNN_ALPHABET.index("C")]) == 1.0
  assert float(jnp.sum(allowed[1])) == 2.0

  omit_res = restrict_pos_aatype_from_omit(4, omit_aa=("C",), omit_aa_per_position={2: "AW"})
  assert omit_res is not None
  o_pos, o_allowed = omit_res
  np.testing.assert_array_equal(np.asarray(o_pos), [1.0, 1.0, 1.0, 1.0])
  assert float(o_allowed[0, FAMPNN_ALPHABET.index("C")]) == 0.0
  assert float(o_allowed[2, FAMPNN_ALPHABET.index("A")]) == 0.0
  assert float(o_allowed[2, FAMPNN_ALPHABET.index("W")]) == 0.0
  assert float(o_allowed[2, FAMPNN_ALPHABET.index("C")]) == 0.0
  assert float(o_allowed[2, FAMPNN_ALPHABET.index("G")]) == 1.0
  assert restrict_pos_aatype_from_omit(4) is None

  with pytest.raises(ValueError, match=r"outside 0\.\.3"):
    restrict_pos_aatype_from_allowed(4, {4: "A"})
  with pytest.raises(ValueError, match="at least one standard amino acid"):
    restrict_pos_aatype_from_allowed(4, {1: ""})
  with pytest.raises(ValueError, match="not a standard amino acid"):
    restrict_pos_aatype_from_allowed(4, {1: "X"})
  with pytest.raises(ValueError, match="omits all 20 standard amino acids"):
    restrict_pos_aatype_from_omit(4, omit_aa=("ACDEFGHIKLMNPQRSTVWY",))


def test_driver_sample_applies_restrict_pos_aatype_in_aminx_order() -> None:
  """``FAMPNNDriver`` applies ``spec.restrict_pos_aatype`` and returns Aminx-indexed sequences."""
  fx = _make_fixture()
  model = _make_model()
  drv = FAMPNNDriver()
  batch = FamilyBatch(
    input_indices=(0,),
    arrays={"prepared": (fx.prep,)},
    skipped=(),
    lengths=(NUM_L,),
  )

  base_spec = SamplingSpecification(
    inputs=(),
    model_family="fampnn",
    fampnn=FAMPNNOptions(
      num_seq_steps=S_STEPS,
      num_scn_steps=SCN_STEPS,
      repack_last=False,
      psce_threshold=None,
    ),
    num_samples=2,
    temperature=1.0,
  )
  spec_map = SimpleNamespace(
    random_seed=base_spec.random_seed,
    num_samples=base_spec.num_samples,
    temperature=base_spec.temperature,
    fampnn=base_spec.fampnn,
    restrict_pos_aatype={1: "W", 4: "DE"},
  )
  out = drv.stages(spec_map, "sample", model)(
    batch,
    chunk_start=0,
    chunk_count=spec_map.num_samples,
    scalar_dropout=False,
    dropout_key=jax.random.PRNGKey(0),
  )
  seqs = np.asarray(out["sequences"])[0, :, 0]  # (2, NUM_L) in Aminx order
  assert np.all(seqs[:, 1] == AMINX_ALPHABET.index("W"))
  assert np.all(np.isin(seqs[:, 4], [AMINX_ALPHABET.index("D"), AMINX_ALPHABET.index("E")]))

  bad_spec = SimpleNamespace(
    random_seed=0,
    num_samples=1,
    temperature=0.5,
    fampnn=base_spec.fampnn,
    restrict_pos_aatype=(np.ones((NUM_L,), np.float32), np.zeros((NUM_L, 21), np.float32)),
  )
  with pytest.raises(ValueError, match="disallows all 20 standard amino acids"):
    drv.stages(bad_spec, "sample", model)(
      batch,
      chunk_start=0,
      chunk_count=1,
      scalar_dropout=False,
      dropout_key=jax.random.PRNGKey(0),
    )
