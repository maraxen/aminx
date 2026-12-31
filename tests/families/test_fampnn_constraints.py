# ruff: noqa: S101, PLR2004
"""Unit, parity, and knob-semantics tests for generic FAMPNN constraint fields (#3120).

Covers ``fixed_positions``, ``fixed_mask``, ``fixed_tokens``, ``omit_aa``, ``omit_aa_per_position``,
``bias`` (Aminx/MPNN -> FAMPNN alphabet mapping), dual composition with ``FAMPNNOptions``
(``fixed_pos_seq``, ``fixed_pos_scn``, ``restrict_pos_aatype``), and scoring ``seq_mask``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.families.fampnn.constants import (
  AMINX_ALPHABET,
  FAMPNN_ALPHABET,
  FAMPNN_TO_AMINX_ARR,
  FAMPNN_TO_AMINX_PERM,
  NON_BB_IDXS_ARR,
)
from aminx.families.fampnn.driver import FAMPNNDriver, FAMPNNPrepared, _parse_bias_aminx_to_fampnn
from aminx.families.fampnn.model import FAMPNNModel
from aminx.families.fampnn.sampler import (
  _X_LOGIT,
  X_TOKEN,
  SamplerNoise,
  denoiser_call,
  timestep_schedule,
)
from aminx.host.family_driver import FamilyBatch
from aminx.run.options import FAMPNNOptions
from aminx.run.specs import SamplingSpecification

NUM_L = 8
S_STEPS = 3
SCN_STEPS = 2


class _Fixture(NamedTuple):
  x: jax.Array
  atom_mask: jax.Array
  aatype_f: jax.Array
  aatype_a: jax.Array
  valid: jax.Array
  missing: jax.Array
  ridx: jax.Array
  cidx: jax.Array
  prep: FAMPNNPrepared
  batch: FamilyBatch


def _make_fixture() -> _Fixture:
  rng = np.random.default_rng(17)
  ca = np.stack(
    [
      np.arange(NUM_L, dtype=np.float32) * 3.8,
      1.5 * np.sin(np.arange(NUM_L, dtype=np.float32)),
      0.8 * np.cos(np.arange(NUM_L, dtype=np.float32)),
    ],
    axis=-1,
  ).astype(np.float32)
  xyz = np.zeros((NUM_L, 37, 3), dtype=np.float32)
  xyz[:, 1] = ca
  xyz[:, 0] = ca + np.array([-1.2, 0.6, 0.0], dtype=np.float32)
  xyz[:, 2] = ca + np.array([1.3, 0.5, 0.1], dtype=np.float32)
  xyz[:, 4] = xyz[:, 2] + np.array([0.0, 1.2, 0.3], dtype=np.float32)
  xyz[:, 3] = ca + np.array([0.2, -1.0, 1.1], dtype=np.float32)  # CB
  xyz[:, 5] = ca + np.array([0.3, -2.0, 1.9], dtype=np.float32)  # CG
  xyz += rng.normal(scale=0.05, size=xyz.shape).astype(np.float32) * (
    np.abs(xyz).sum(-1, keepdims=True) > 0
  )
  mask37 = np.zeros((NUM_L, 37), dtype=np.float32)
  mask37[:, [0, 1, 2, 3, 4, 5]] = 1.0
  # Deliberately start with R (FAMPNN 1 / Aminx 14) so Alanine (0) corruption is immediately visible.
  native_letters = "RNDCQEGH"
  aatype_f = np.array([FAMPNN_ALPHABET.index(ch) for ch in native_letters], dtype=np.int32)
  aatype_a = np.asarray(FAMPNN_TO_AMINX_PERM, dtype=np.int32)[aatype_f]
  ridx = np.arange(1, NUM_L + 1, dtype=np.int32)
  cidx = np.zeros((NUM_L,), dtype=np.int32)
  prep = FAMPNNPrepared(
    atom37_xyz=xyz,
    atom37_mask=mask37,
    mask=np.ones((NUM_L,), dtype=np.float32),
    residue_idx=ridx,
    chain_idx=cidx,
    aatype_aminx=aatype_a,
    aatype_fampnn=aatype_f,
    missing_atom_mask=np.zeros((NUM_L, 37), dtype=np.float32),
    chain_id_mapping={"A": 0},
  )
  batch = FamilyBatch(
    input_indices=(0,),
    arrays={"prepared": (prep,)},
    skipped=(),
    lengths=(NUM_L,),
  )
  return _Fixture(
    x=jnp.asarray(xyz),
    atom_mask=jnp.asarray(mask37),
    aatype_f=jnp.asarray(aatype_f),
    aatype_a=jnp.asarray(aatype_a),
    valid=jnp.ones((NUM_L,), dtype=jnp.float32),
    missing=jnp.zeros((NUM_L, 37), dtype=jnp.float32),
    ridx=jnp.asarray(ridx),
    cidx=jnp.asarray(cidx),
    prep=prep,
    batch=batch,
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
    key=jax.random.PRNGKey(23),
  )


FX = _make_fixture()
MODEL = _make_model()


def _sample_spec(**kw: Any) -> SamplingSpecification:  # noqa: ANN401
  opt_fields = {k: v for k, v in kw.items() if k in FAMPNNOptions.__dataclass_fields__}
  spec_fields = {k: v for k, v in kw.items() if k not in FAMPNNOptions.__dataclass_fields__}
  opt_defaults: dict[str, Any] = {
    "num_seq_steps": S_STEPS,
    "num_scn_steps": SCN_STEPS,
    "repack_last": False,
    "psce_threshold": None,
  }
  opt_defaults.update(opt_fields)
  spec_defaults: dict[str, Any] = {
    "num_samples": 2,
    "temperature": 1.0,
    "random_seed": 7,
  }
  spec_defaults.update(spec_fields)
  return SamplingSpecification(
    inputs=(),
    model_family="fampnn",
    fampnn=FAMPNNOptions(**opt_defaults),
    **spec_defaults,
  )


def _run(spec: Any, purpose: str = "sample", model: Any = MODEL) -> dict[str, jax.Array]:  # noqa: ANN401
  stage = FAMPNNDriver().stages(spec, purpose, model)
  return dict(
    stage(
      FX.batch,
      chunk_start=0,
      chunk_count=getattr(spec, "num_samples", 1),
      scalar_dropout=False,
      dropout_key=jax.random.PRNGKey(0),
    ),
  )


# ---------------------------------------------------------------------------------------------
# 1. fixed_positions, fixed_mask, fixed_tokens, and dual composition with fixed_pos_seq
# ---------------------------------------------------------------------------------------------
def test_fixed_positions_and_fixed_mask_match_fixed_pos_seq_in_sampling() -> None:
  """0-based ``fixed_positions`` and ``fixed_mask`` match ``fixed_pos_seq`` bit-for-bit."""
  out_opt = _run(_sample_spec(fixed_pos_seq="A1,A4"))
  out_pos = _run(_sample_spec(fixed_positions=[0, 3]))
  out_mask_bool = _run(_sample_spec(fixed_mask=[True, False, False, True, False, False, False, False]))
  out_mask_float = _run(_sample_spec(fixed_mask=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], np.float32)))

  seqs_opt = np.asarray(out_opt["sequences"])[0, :, 0]
  for out in (out_pos, out_mask_bool, out_mask_float):
    seqs = np.asarray(out["sequences"])[0, :, 0]
    np.testing.assert_array_equal(seqs, seqs_opt)
    np.testing.assert_array_equal(seqs[:, 0], FX.aatype_a[0])
    np.testing.assert_array_equal(seqs[:, 3], FX.aatype_a[3])
    assert np.all(seqs != X_TOKEN)


def test_fixed_positions_and_fixed_mask_union() -> None:
  """Combining ``fixed_positions`` and ``fixed_mask`` unions both fixed sets."""
  mask = np.zeros((NUM_L,), dtype=np.float32)
  mask[[2, 5]] = 1.0
  out = _run(_sample_spec(fixed_positions=[0, 3], fixed_mask=mask))
  seqs = np.asarray(out["sequences"])[0, :, 0]
  for pos in (0, 2, 3, 5):
    np.testing.assert_array_equal(seqs[:, pos], int(FX.aatype_a[pos]))


def test_fixed_tokens_maps_aminx_alphabet_to_fampnn_alphabet() -> None:
  """``fixed_tokens`` uses Aminx/MPNN indices and accurately maps permuted residues (C, R, W, H)."""
  # Choose residues whose Aminx and FAMPNN indices differ:
  # C: Aminx 1 -> FAMPNN 4, R: Aminx 14 -> FAMPNN 1, W: Aminx 18 -> FAMPNN 17, H: Aminx 6 -> FAMPNN 8.
  target = {0: "C", 2: "W", 4: "R", 6: "H"}
  # Fill unfixed slots with -1 sentinel to confirm validation checks only fixed slots.
  tokens = np.full((NUM_L,), -1, dtype=np.int32)
  for pos, ch in target.items():
    tokens[pos] = AMINX_ALPHABET.index(ch)

  out_fp = _run(_sample_spec(fixed_positions=list(target.keys()), fixed_tokens=tokens))
  mask = np.zeros((NUM_L,), dtype=bool)
  mask[list(target.keys())] = True
  out_fm = _run(_sample_spec(fixed_mask=mask, fixed_tokens=tokens))

  seqs_fp = np.asarray(out_fp["sequences"])[0, :, 0]
  seqs_fm = np.asarray(out_fm["sequences"])[0, :, 0]
  np.testing.assert_array_equal(seqs_fp, seqs_fm)
  for pos, ch in target.items():
    np.testing.assert_array_equal(seqs_fp[:, pos], AMINX_ALPHABET.index(ch))


def test_dual_fixed_pos_seq_and_generic_fixed_constraints() -> None:
  """``fixed_pos_seq`` composes cleanly with generic fixed constraints and rejects conflicts."""
  # 1. Disjoint union with no fixed_tokens -> both held at native WT
  out_union = _run(_sample_spec(fixed_pos_seq="A1", fixed_positions=[4]))
  seqs = np.asarray(out_union["sequences"])[0, :, 0]
  np.testing.assert_array_equal(seqs[:, 0], int(FX.aatype_a[0]))
  np.testing.assert_array_equal(seqs[:, 4], int(FX.aatype_a[4]))

  # 2. Disjoint fixed_pos_seq="A1" (native R) + fixed_positions=[4] + fixed_tokens (zeros except pos 4 = W):
  #    pos 0 must stay native R (NOT overwritten by fixed_tokens[0] == 0 Alanine!).
  tokens = np.zeros((NUM_L,), dtype=np.int32)
  tokens[4] = AMINX_ALPHABET.index("W")
  out_mixed = _run(_sample_spec(fixed_pos_seq="A1", fixed_positions=[4], fixed_tokens=tokens))
  seqs_mixed = np.asarray(out_mixed["sequences"])[0, :, 0]
  np.testing.assert_array_equal(seqs_mixed[:, 0], AMINX_ALPHABET.index("R"))
  np.testing.assert_array_equal(seqs_mixed[:, 4], AMINX_ALPHABET.index("W"))

  # 3. Overlapping fixed_pos_seq="A1" + fixed_positions=[0] + fixed_tokens matching native R -> OK
  tokens_agree = np.zeros((NUM_L,), dtype=np.int32)
  tokens_agree[0] = AMINX_ALPHABET.index("R")
  out_agree = _run(_sample_spec(fixed_pos_seq="A1", fixed_positions=[0], fixed_tokens=tokens_agree))
  np.testing.assert_array_equal(np.asarray(out_agree["sequences"])[0, :, 0, 0], AMINX_ALPHABET.index("R"))

  # 4. Overlapping fixed_pos_seq="A1" + fixed_positions=[0] + fixed_tokens mutating pos 0 to W -> conflict
  tokens_conflict = np.zeros((NUM_L,), dtype=np.int32)
  tokens_conflict[0] = AMINX_ALPHABET.index("W")
  with pytest.raises(ValueError, match="conflicting fixed sequence constraints"):
    _run(_sample_spec(fixed_pos_seq="A1", fixed_positions=[0], fixed_tokens=tokens_conflict))

  # 5. fixed_pos_scn="A1" satisfied by generic fixed_positions=[0] when native, refused if mutated
  out_scn = _run(_sample_spec(fixed_pos_scn="A1", fixed_positions=[0]))
  scn_out = np.asarray(out_scn["packed_atom37_xyz"])[0, 0, 0, 0, np.asarray(NON_BB_IDXS_ARR)]
  scn_in = np.asarray(FX.x)[0, np.asarray(NON_BB_IDXS_ARR)]
  np.testing.assert_allclose(scn_out, scn_in, atol=1e-5)

  with pytest.raises(ValueError, match="Sidechain cannot be fixed"):
    _run(_sample_spec(fixed_pos_scn="A1", fixed_positions=[0], fixed_tokens=tokens_conflict))


@pytest.mark.parametrize(
  ("kwargs", "exc_type", "match"),
  [
    ({"fixed_positions": "A1-2"}, TypeError, "use fampnn.fixed_pos_seq"),
    ({"fixed_positions": [True, False]}, ValueError, "0-based integer"),
    ({"fixed_positions": [0.0, 1.0]}, ValueError, "0-based integer"),
    ({"fixed_positions": [[0, 1]]}, ValueError, "must be 1D"),
    ({"fixed_positions": [-1]}, ValueError, "non-negative"),
    ({"fixed_positions": [NUM_L]}, ValueError, r"outside 0\.\.7"),
    ({"fixed_mask": [0, 1]}, ValueError, r"expects shape \(8,\)"),
    ({"fixed_mask": [[0] * NUM_L]}, ValueError, "must be 1D"),
    ({"fixed_mask": [0.5] * NUM_L}, ValueError, "binary"),
    ({"fixed_mask": [float("nan")] + [0.0] * (NUM_L - 1)}, ValueError, "finite"),
    ({"fixed_tokens": [0] * NUM_L}, ValueError, "requires fixed_positions or fixed_mask"),
    ({"fixed_positions": [], "fixed_tokens": [0] * NUM_L}, ValueError, "select at least one fixed position"),
    ({"fixed_mask": [0] * NUM_L, "fixed_tokens": [0] * NUM_L}, ValueError, "select at least one fixed position"),
    ({"fixed_positions": [0], "fixed_tokens": [0, 1]}, ValueError, r"expects shape \(8,\)"),
    ({"fixed_positions": [0], "fixed_tokens": [0.0] * NUM_L}, ValueError, "integer amino-acid tokens"),
    ({"fixed_positions": [0], "fixed_tokens": [21] + [0] * (NUM_L - 1)}, ValueError, r"must be in \[0, 20\]"),
    ({"fixed_positions": [0], "fixed_tokens": [-1] + [0] * (NUM_L - 1)}, ValueError, r"must be in \[0, 20\]"),
  ],
)
def test_fixed_constraint_validation_errors(
  kwargs: dict[str, Any], exc_type: type[Exception], match: str,
) -> None:
  """Invalid fixed constraint inputs raise descriptive errors."""
  with pytest.raises(exc_type, match=match):
    _run(_sample_spec(**kwargs))


# ---------------------------------------------------------------------------------------------
# 2. omit_aa, omit_aa_per_position, and composition with restrict_pos_aatype
# ---------------------------------------------------------------------------------------------
def test_omit_aa_and_omit_aa_per_position_in_sampling() -> None:
  """``omit_aa`` and ``omit_aa_per_position`` map to FAMPNN alphabet and constrain design."""
  # Omit 19 standard AAs globally -> every position must sample 'C' (Aminx 1, FAMPNN 4)
  omit_except_c = "".join(ch for ch in AMINX_ALPHABET[:20] if ch != "C")
  out_c = _run(_sample_spec(num_samples=3, temperature=2.0, omit_aa=(omit_except_c,)))
  seqs_c = np.asarray(out_c["sequences"])[0, :, 0]
  assert np.all(seqs_c == AMINX_ALPHABET.index("C"))

  # Per-position omission: force pos 1 -> 'R' (Aminx 14, FAMPNN 1), pos 5 -> 'W' (Aminx 18, FAMPNN 17)
  omit_except_r = "".join(ch for ch in AMINX_ALPHABET[:20] if ch != "R")
  omit_except_w = "".join(ch for ch in AMINX_ALPHABET[:20] if ch != "W")
  out_pp = _run(
    _sample_spec(
      num_samples=3,
      temperature=2.0,
      omit_aa=("C",),
      omit_aa_per_position={1: omit_except_r, 5: omit_except_w},
    ),
  )
  seqs_pp = np.asarray(out_pp["sequences"])[0, :, 0]
  assert np.all(seqs_pp[:, 1] == AMINX_ALPHABET.index("R"))
  assert np.all(seqs_pp[:, 5] == AMINX_ALPHABET.index("W"))
  assert np.all(seqs_pp != AMINX_ALPHABET.index("C"))


def test_omit_aa_composes_with_restrict_pos_aatype() -> None:
  """``omit_aa`` / ``omit_aa_per_position`` intersect cleanly with ``FAMPNNOptions.restrict_pos_aatype``."""
  # restrict_pos_aatype allows CW at pos 1, DE at pos 4; omit_aa bans C and omit_aa_per_position bans D at pos 4
  out = _run(
    _sample_spec(
      num_samples=3,
      temperature=2.0,
      restrict_pos_aatype={1: "CW", 4: "DE"},
      omit_aa=("C",),
      omit_aa_per_position={4: "D"},
    ),
  )
  seqs = np.asarray(out["sequences"])[0, :, 0]
  assert np.all(seqs[:, 1] == AMINX_ALPHABET.index("W"))
  assert np.all(seqs[:, 4] == AMINX_ALPHABET.index("E"))
  assert np.all(seqs != AMINX_ALPHABET.index("C"))

  # Empty intersection raises ValueError
  with pytest.raises(ValueError, match="disallows all 20 standard amino acids"):
    _run(_sample_spec(restrict_pos_aatype={1: "C"}, omit_aa=("C",)))
  with pytest.raises(ValueError, match="disallows all 20 standard amino acids"):
    _run(_sample_spec(restrict_pos_aatype={1: "CW"}, omit_aa_per_position={1: "CW"}))


def test_omit_aa_empty_invariance_and_validation() -> None:
  """Empty omit constraints match baseline bit-for-bit; invalid inputs raise ``ValueError``."""
  base = _run(_sample_spec())
  for kw in (
    {"omit_aa": ()},
    {"omit_aa": ("",)},
    {"omit_aa_per_position": {}},
    {"omit_aa_per_position": {0: ""}},
  ):
    got = _run(_sample_spec(**kw))
    np.testing.assert_array_equal(np.asarray(got["sequences"]), np.asarray(base["sequences"]))

  with pytest.raises(ValueError, match="not in FAMPNN_ALPHABET"):
    _run(_sample_spec(omit_aa=("Z",)))
  with pytest.raises(ValueError, match="non-negative"):
    _run(_sample_spec(omit_aa_per_position={-1: "C"}))
  with pytest.raises(ValueError, match=r"outside 0\.\.7"):
    _run(_sample_spec(omit_aa_per_position={NUM_L: "C"}))
  with pytest.raises(ValueError, match="omits all 20 standard amino acids"):
    _run(_sample_spec(omit_aa=(AMINX_ALPHABET[:20],)))


# ---------------------------------------------------------------------------------------------
# 3. bias: Aminx/MPNN -> FAMPNN alphabet mapping, finiteness/shape validation, X & omit precedence
# ---------------------------------------------------------------------------------------------
def test_bias_alphabet_mapping_1d_and_2d() -> None:
  """``bias`` in Aminx/MPNN order maps accurately to FAMPNN logits for swapped letters (C, R, W, ...)."""
  # Direct mapping check for every letter in the 21-token alphabet
  probe_1d = np.arange(21, dtype=np.float32)
  mapped = np.asarray(_parse_bias_aminx_to_fampnn(probe_1d, num_l=NUM_L))
  assert mapped.shape == (NUM_L, 21)
  for j, ch in enumerate(FAMPNN_ALPHABET):
    assert float(mapped[0, j]) == float(AMINX_ALPHABET.index(ch))

  # 1D (21,) global bias: +100 on C (Aminx 1 -> FAMPNN 4) must sample C everywhere, NOT R
  bias_c = np.zeros((21,), dtype=np.float32)
  bias_c[AMINX_ALPHABET.index("C")] = 100.0
  out_c = _run(_sample_spec(num_samples=2, temperature=1.0, bias=bias_c))
  assert np.all(np.asarray(out_c["sequences"])[0, :, 0] == AMINX_ALPHABET.index("C"))

  # 1D (21,) global bias: +100 on R (Aminx 14 -> FAMPNN 1) must sample R everywhere, NOT C
  bias_r = np.zeros((21,), dtype=np.float32)
  bias_r[AMINX_ALPHABET.index("R")] = 100.0
  out_r = _run(_sample_spec(num_samples=2, temperature=1.0, bias=bias_r))
  assert np.all(np.asarray(out_r["sequences"])[0, :, 0] == AMINX_ALPHABET.index("R"))

  # 2D (L, 21) per-position bias targeting distinct non-identity-permuted letters
  target_seq = "CRNDWYHK"
  bias_2d = np.zeros((NUM_L, 21), dtype=np.float32)
  for pos, ch in enumerate(target_seq):
    bias_2d[pos, AMINX_ALPHABET.index(ch)] = 100.0

  for temp in (0.0, 1.0):
    out_2d = _run(_sample_spec(num_samples=2, temperature=temp, bias=bias_2d))
    seqs = np.asarray(out_2d["sequences"])[0, :, 0]
    expected = np.array([AMINX_ALPHABET.index(ch) for ch in target_seq], dtype=np.int32)
    for s in range(seqs.shape[0]):
      np.testing.assert_array_equal(seqs[s], expected)


def test_bias_exact_logit_shift_and_x_and_omit_precedence() -> None:
  """``denoiser_call`` shifts standard logits by ``bias`` while preserving X and omit masking."""
  ts_scn = timestep_schedule("linear", SCN_STEPS, 0.0, 1.0)
  rng = np.random.default_rng(5)
  noise = SamplerNoise(
    decoding_u=jnp.asarray(rng.random(NUM_L), dtype=jnp.float32),
    categorical_u=jnp.asarray(rng.random((S_STEPS, NUM_L)), dtype=jnp.float32),
    prior_z=jnp.asarray(rng.standard_normal((S_STEPS + 1, NUM_L, 33, 3)), dtype=jnp.float32),
    churn_z=None,
  )
  bias_fampnn = jnp.asarray(rng.normal(size=(NUM_L, 21)), dtype=jnp.float32)
  # Put a massive positive bias on X (index 20) to prove X stays hard-masked at -1e9.
  bias_fampnn = bias_fampnn.at[:, X_TOKEN].set(1.0e6)

  common = {
    "valid": FX.valid,
    "missing": FX.missing,
    "residue_idx": FX.ridx,
    "chain_idx": FX.cidx,
    "aatype_override": jnp.zeros((NUM_L,), dtype=jnp.int32),
    "aatype_override_mask": jnp.zeros((NUM_L,), dtype=jnp.float32),
    "temperature": 0.0,
    "categorical_u": None,
    "prior_z": noise.prior_z[0],
    "churn_z": None,
    "timesteps_scn": ts_scn,
    "step_scale": 1.5,
    "s_churn": 0.0,
    "s_noise": 1.0,
    "s_t_min": 0.01,
    "s_t_max": 50.0,
    "conf_min_bin": 0.0,
    "conf_max_bin": 4.0,
  }
  base_call = denoiser_call(
    MODEL, FX.x, jnp.full((NUM_L,), X_TOKEN, dtype=jnp.int32), jnp.zeros((NUM_L,), dtype=jnp.float32),
    **common,
  )
  biased_call = denoiser_call(
    MODEL, FX.x, jnp.full((NUM_L,), X_TOKEN, dtype=jnp.int32), jnp.zeros((NUM_L,), dtype=jnp.float32),
    bias=bias_fampnn,
    **common,
  )
  np.testing.assert_allclose(
    np.asarray(biased_call.seq_logits[:, :20]),
    np.asarray(base_call.seq_logits[:, :20] + bias_fampnn[:, :20]),
    atol=1e-5,
  )
  assert bool(jnp.all(biased_call.seq_logits[:, X_TOKEN] == _X_LOGIT))
  assert bool(jnp.all(biased_call.aatype_pred != X_TOKEN))

  # End-to-end: huge positive bias on X or on an omitted AA ('C') never samples X or C
  bias_x_and_c = np.zeros((21,), dtype=np.float32)
  bias_x_and_c[AMINX_ALPHABET.index("X")] = 1.0e6
  bias_x_and_c[AMINX_ALPHABET.index("C")] = 1.0e6
  out = _run(_sample_spec(num_samples=3, temperature=1.0, bias=bias_x_and_c, omit_aa=("C",)))
  seqs = np.asarray(out["sequences"])[0, :, 0]
  assert np.all(seqs != AMINX_ALPHABET.index("X"))
  assert np.all(seqs != AMINX_ALPHABET.index("C"))


@pytest.mark.parametrize(
  ("bad_bias", "match"),
  [
    (np.zeros((20,), dtype=np.float32), "last dimension must be 21"),
    (np.zeros((NUM_L, 20), dtype=np.float32), "last dimension must be 21"),
    (np.zeros((NUM_L,), dtype=np.float32), "last dimension must be 21"),
    (np.zeros((NUM_L + 1, 21), dtype=np.float32), r"expects shape \(21,\) or \(8, 21\)"),
    (np.zeros((1, NUM_L, 21), dtype=np.float32), r"1D \(21,\) or 2D \(L, 21\)"),
    (np.full((21,), np.nan, dtype=np.float32), "finite"),
    (np.full((21,), np.inf, dtype=np.float32), "finite"),
    (np.full((NUM_L, 21), -np.inf, dtype=np.float32), "finite"),
    (np.zeros((21,), dtype=bool), "numeric array"),
  ],
)
def test_bias_validation_errors(bad_bias: Any, match: str) -> None:  # noqa: ANN401
  """Invalid ``bias`` shapes, dtypes, and non-finite values raise ``ValueError``."""
  with pytest.raises(ValueError, match=match):
    _run(_sample_spec(bias=bad_bias))


# ---------------------------------------------------------------------------------------------
# 4. Scoring seq_mask (score:nll and score:logits)
# ---------------------------------------------------------------------------------------------
class _FakeOut(NamedTuple):
  logits_fampnn: jax.Array
  logits_aminx: jax.Array
  h_v: jax.Array
  h_e: jax.Array
  e_idx: jax.Array


class _SpyFAMPNN:
  """Records exact ``seq_mask``, ``aatype``, and ``atom_mask`` passed to ``model(...)``."""

  def __init__(self) -> None:
    self.calls: list[dict[str, np.ndarray]] = []

  def __call__(
    self,
    xyz: jax.Array,
    atom_mask: jax.Array,
    aatype: jax.Array,
    seq_mask: jax.Array,
    mask: jax.Array,
    residue_idx: jax.Array,
    chain_idx: jax.Array,
  ) -> _FakeOut:
    del xyz, mask, residue_idx, chain_idx
    self.calls.append({
      "seq_mask": np.asarray(seq_mask),
      "aatype": np.asarray(aatype),
      "atom_mask": np.asarray(atom_mask),
    })
    held = jnp.where(seq_mask > 0, jnp.clip(aatype, 0, 20), 20)
    f_logits = 10.0 * jax.nn.one_hot(held, 21, dtype=jnp.float32)
    a_logits = 10.0 * jax.nn.one_hot(jnp.asarray(FAMPNN_TO_AMINX_ARR)[held], 21, dtype=jnp.float32)
    zeros = jnp.zeros((held.shape[0], 1), dtype=jnp.float32)
    return _FakeOut(f_logits, a_logits, zeros, zeros, zeros)


def _score_spec(**kw: Any) -> SimpleNamespace:  # noqa: ANN401
  opt_fields = {k: v for k, v in kw.items() if k in FAMPNNOptions.__dataclass_fields__}
  rest = {k: v for k, v in kw.items() if k not in FAMPNNOptions.__dataclass_fields__}
  base: dict[str, Any] = {
    "fampnn": FAMPNNOptions(**opt_fields),
    "sequences_to_score": (),
    "fixed_positions": None,
    "fixed_mask": None,
    "fixed_tokens": None,
  }
  base.update(rest)
  return SimpleNamespace(**base)


def test_score_seq_mask_default_is_all_zero_and_fixed_positions_unmask() -> None:
  """Scoring keeps all-zero ``seq_mask`` by default and sets ``seq_mask=1`` at fixed positions."""
  spy = _SpyFAMPNN()

  # Default: all-zero seq_mask
  _run(_score_spec(), purpose="score:logits", model=spy)
  np.testing.assert_array_equal(spy.calls[-1]["seq_mask"], np.zeros((NUM_L,), dtype=np.float32))

  # With fixed_mask
  fm = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
  _run(_score_spec(fixed_mask=fm), purpose="score:nll", model=spy)
  np.testing.assert_array_equal(spy.calls[-1]["seq_mask"], fm)
  np.testing.assert_array_equal(spy.calls[-1]["aatype"], np.asarray(FX.aatype_f))

  # With fixed_positions + fixed_tokens (mutating pos 0 from native R to W)
  tokens = np.zeros((NUM_L,), dtype=np.int32)
  tokens[0] = AMINX_ALPHABET.index("W")
  tokens[3] = int(FX.aatype_a[3])  # matches native
  mut_spec = _score_spec(fixed_positions=[0, 3], fixed_tokens=tokens)
  out_nll = _run(mut_spec, purpose="score:nll", model=spy)
  last = spy.calls[-1]
  np.testing.assert_array_equal(last["seq_mask"], fm)
  assert int(last["aatype"][0]) == FAMPNN_ALPHABET.index("W")
  assert int(last["aatype"][3]) == int(FX.aatype_f[3])
  # Stale native sidechain atoms at mutated pos 0 must be zeroed in atom_mask; native pos 3 kept.
  assert np.all(last["atom_mask"][0, np.asarray(NON_BB_IDXS_ARR)] == 0.0)
  assert np.any(last["atom_mask"][3, np.asarray(NON_BB_IDXS_ARR)] > 0.0)
  # Because _SpyFAMPNN puts +10 logit on the revealed token, fixed pos 0 & 3 have low NLL (~0)
  nll = np.asarray(out_nll["nll"])[0]
  assert float(nll[0]) < 0.05 and float(nll[3]) < 0.05


def test_score_real_model_unmasks_fixed_positions_consistently() -> None:
  """On real ``FAMPNNModel``, unmasking fixed positions changes logits/NLL and all syntaxes match."""
  base_logits = np.asarray(_run(_score_spec(), "score:logits")["logits"])
  base_nll = np.asarray(_run(_score_spec(), "score:nll")["nll"])

  fm = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
  logits_fm = np.asarray(_run(_score_spec(fixed_mask=fm), "score:logits")["logits"])
  nll_fm = np.asarray(_run(_score_spec(fixed_mask=fm), "score:nll")["nll"])
  logits_fp = np.asarray(_run(_score_spec(fixed_positions=[0, 3]), "score:logits")["logits"])
  logits_opt = np.asarray(_run(_score_spec(fixed_pos_seq="A1,A4"), "score:logits")["logits"])

  # All three fixed-position specifications produce identical scoring outputs
  np.testing.assert_allclose(logits_fm, logits_fp, atol=1e-6)
  np.testing.assert_allclose(logits_fm, logits_opt, atol=1e-6)
  # Revealing positions 0 and 3 changes logits and NLL relative to default all-masked scoring
  assert not np.allclose(logits_fm, base_logits, atol=1e-4)
  assert not np.allclose(nll_fm, base_nll, atol=1e-4)


# ---------------------------------------------------------------------------------------------
# 5. sidechain_pack with generic fixed constraints
# ---------------------------------------------------------------------------------------------
def test_sidechain_pack_honors_fixed_positions_and_fixed_tokens() -> None:
  """``sidechain_pack`` supports 0-based ``fixed_positions`` and ``fixed_tokens`` consistently."""
  opt = FAMPNNOptions(num_scn_steps=SCN_STEPS)
  out_opt = _run(
    SimpleNamespace(random_seed=1, num_samples_per_pdb=1, fampnn=FAMPNNOptions(num_scn_steps=SCN_STEPS, fixed_pos_seq="A1-4")),
    purpose="sidechain_pack",
  )
  out_fp = _run(
    SimpleNamespace(random_seed=1, num_samples_per_pdb=1, fampnn=opt, fixed_positions=[0, 1, 2, 3]),
    purpose="sidechain_pack",
  )
  np.testing.assert_allclose(
    np.asarray(out_fp["packed_atom37_xyz"]),
    np.asarray(out_opt["packed_atom37_xyz"]),
    atol=1e-6,
  )
  np.testing.assert_array_equal(np.asarray(out_fp["sequences"]), np.asarray(out_opt["sequences"]))

  tokens = np.zeros((NUM_L,), dtype=np.int32)
  tokens[0] = AMINX_ALPHABET.index("W")
  out_mut = _run(
    SimpleNamespace(
      random_seed=1, num_samples_per_pdb=1, fampnn=opt, fixed_positions=[0, 1], fixed_tokens=tokens,
    ),
    purpose="sidechain_pack",
  )
  seq = np.asarray(out_mut["sequences"])[0, 0]
  assert int(seq[0]) == AMINX_ALPHABET.index("W")
  assert int(seq[1]) == AMINX_ALPHABET.index("A")
  assert int(seq[2]) == AMINX_ALPHABET.index("X")


def test_sidechain_pack_all_zero_fixed_mask_packs_all_native_residues() -> None:
  """Explicit all-zero ``fixed_mask`` matches ``fixed_positions=[]`` and ``fixed_mask=None`` in packing."""
  opt = FAMPNNOptions(num_scn_steps=SCN_STEPS)
  out_default = _run(
    SimpleNamespace(random_seed=1, num_samples_per_pdb=1, fampnn=opt),
    purpose="sidechain_pack",
  )
  out_empty_pos = _run(
    SimpleNamespace(random_seed=1, num_samples_per_pdb=1, fampnn=opt, fixed_positions=[]),
    purpose="sidechain_pack",
  )
  out_zero_mask = _run(
    SimpleNamespace(
      random_seed=1,
      num_samples_per_pdb=1,
      fampnn=opt,
      fixed_mask=np.zeros((NUM_L,), dtype=np.float32),
    ),
    purpose="sidechain_pack",
  )

  for out in (out_empty_pos, out_zero_mask):
    np.testing.assert_array_equal(np.asarray(out["sequences"]), np.asarray(out_default["sequences"]))
    np.testing.assert_allclose(
      np.asarray(out["packed_atom37_xyz"]),
      np.asarray(out_default["packed_atom37_xyz"]),
      atol=1e-6,
    )
  # All native residues are packed (none left as X and sidechains populated)
  seq = np.asarray(out_zero_mask["sequences"])[0, 0]
  np.testing.assert_array_equal(seq, np.asarray(FX.aatype_a))
  assert np.all(seq != AMINX_ALPHABET.index("X"))
  scn = np.asarray(out_zero_mask["packed_atom37_xyz"])[0, 0, :, np.asarray(NON_BB_IDXS_ARR)]
  assert np.any(scn != 0.0)
