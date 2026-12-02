# ruff: noqa: S101
"""Unit tests for FAMPNN mutation scoring (#3253, upstream ``score_all_muts`` / ``score_multi``)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.families.fampnn.constants import (
  AMINX_TO_FAMPNN_PERM,
  FAMPNN_ALPHABET,
  FAMPNN_TO_AMINX_PERM,
  NON_BB_IDXS_ARR,
)
from aminx.families.fampnn.driver import FAMPNNDriver, FAMPNNPrepared
from aminx.families.fampnn.model import FAMPNNModel
from aminx.families.fampnn.sampler import X_TOKEN, denoiser_call, timestep_schedule
from aminx.families.fampnn.scoring import (
  parse_mutation_spec,
  read_mutations_csv,
  score_all_muts,
  score_multi,
  score_seq_log_probs,
)
from aminx.host.family_driver import FamilyBatch
from aminx.run.options import FAMPNNOptions

NUM_L = 6
SCN_STEPS = 2


class _Fixture(NamedTuple):
  x: jax.Array
  aatype_f: jax.Array
  valid: jax.Array
  missing: jax.Array
  ridx: jax.Array
  cidx: jax.Array
  prep: FAMPNNPrepared


def _make_fixture() -> _Fixture:
  rng = np.random.default_rng(7)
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
  # A R N D C Q in FAMPNN order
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
    has_confidence=False,
    scn_sigma_data=0.64,
    key=jax.random.PRNGKey(29),
  )


def test_parse_mutation_spec_and_csv(tmp_path: Path) -> None:
  """``parse_mutation_spec`` and ``read_mutations_csv`` follow upstream 0-indexed syntax."""
  aa = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)  # A R N D C Q
  assert parse_mutation_spec("wt", aa) == ()
  assert parse_mutation_spec("A0G:Q5W", aa) == (
    (0, FAMPNN_ALPHABET.index("A"), FAMPNN_ALPHABET.index("G")),
    (5, FAMPNN_ALPHABET.index("Q"), FAMPNN_ALPHABET.index("W")),
  )

  with pytest.raises(ValueError, match="cannot be empty"):
    parse_mutation_spec("  ", aa)
  with pytest.raises(ValueError, match="Invalid mutation format"):
    parse_mutation_spec("A0", aa)
  with pytest.raises(ValueError, match=r"outside 0\.\.5"):
    parse_mutation_spec("A6G", aa)
  with pytest.raises(ValueError, match="does not match wild-type"):
    parse_mutation_spec("G0A", aa)
  with pytest.raises(ValueError, match="Duplicate mutation position"):
    parse_mutation_spec("A0G:A0C", aa)
  with pytest.raises(ValueError, match="masked/invalid"):
    parse_mutation_spec("A0G", aa, valid=np.array([0, 1, 1, 1, 1, 1], dtype=np.float32))

  csv_path = tmp_path / "mutations.csv"
  csv_path.write_text("mutations,\nwt,\nA0G:R1K,\nQ5W,\n", encoding="utf-8")
  assert read_mutations_csv(csv_path) == ["wt", "A0G:R1K", "Q5W"]

  bad_csv = tmp_path / "bad.csv"
  bad_csv.write_text("mut,\nA0G,\n", encoding="utf-8")
  with pytest.raises(ValueError, match="must contain a 'mutations' column"):
    read_mutations_csv(bad_csv)


def test_score_all_muts_matches_manual_masking_and_alphabet_permutation() -> None:
  """``score_all_muts`` matches manual per-position masking and wild-type normalization."""
  fx = _make_fixture()
  model = _make_model()

  scores_f = score_all_muts(
    model,
    fx.x,
    fx.aatype_f,
    fx.valid,
    fx.missing,
    fx.ridx,
    fx.cidx,
    alphabet="fampnn",
  )
  scores_a = score_all_muts(
    model,
    fx.x,
    fx.aatype_f,
    fx.valid,
    fx.missing,
    fx.ridx,
    fx.cidx,
    alphabet="aminx",
  )
  assert scores_f.shape == (NUM_L, 21)
  assert bool(jnp.all(jnp.isfinite(scores_f)))
  np.testing.assert_allclose(
    np.asarray(scores_a),
    np.asarray(scores_f)[:, np.asarray(AMINX_TO_FAMPNN_PERM)],
    atol=1e-6,
  )
  # Wild-type self-mutations are exact 0.0
  wt_diag = scores_f[jnp.arange(NUM_L), fx.aatype_f]
  np.testing.assert_allclose(np.asarray(wt_diag), np.zeros(NUM_L), atol=1e-6)

  # Chunked jax.lax.map matches unchunked
  scores_chunked = score_all_muts(
    model,
    fx.x,
    fx.aatype_f,
    fx.valid,
    fx.missing,
    fx.ridx,
    fx.cidx,
    alphabet="fampnn",
    batch_size=2,
  )
  np.testing.assert_allclose(np.asarray(scores_chunked), np.asarray(scores_f), atol=1e-6)

  # Manual reference for position 2
  pos = 2
  lp = score_seq_log_probs(
    model,
    fx.x.at[pos, NON_BB_IDXS_ARR, :].set(0.0),
    fx.aatype_f.at[pos].set(X_TOKEN),
    fx.valid,
    fx.missing.at[pos, NON_BB_IDXS_ARR].set(1.0),
    fx.valid.at[pos].set(0.0),
    fx.ridx,
    fx.cidx,
  )
  want_row = lp[pos] - lp[pos, fx.aatype_f[pos]]
  np.testing.assert_allclose(np.asarray(scores_f[pos]), np.asarray(want_row), atol=1e-6)

  # seq_only=True masks all sidechains and differs when neighbor sidechains are present
  scores_seq_only = score_all_muts(
    model,
    fx.x,
    fx.aatype_f,
    fx.valid,
    fx.missing,
    fx.ridx,
    fx.cidx,
    seq_only=True,
    alphabet="fampnn",
  )
  assert float(jnp.max(jnp.abs(scores_f - scores_seq_only))) > 1e-4

  # Masked/padded residue row returns exact 0.0
  valid_masked = fx.valid.at[4].set(0.0)
  scores_pad = score_all_muts(
    model,
    fx.x,
    fx.aatype_f,
    valid_masked,
    fx.missing,
    fx.ridx,
    fx.cidx,
    alphabet="fampnn",
  )
  np.testing.assert_allclose(np.asarray(scores_pad[4]), np.zeros(21), atol=1e-7)


def test_score_multi_single_matches_all_muts_and_multi_packs_sidechains() -> None:
  """``score_multi`` matches ``score_all_muts`` on single mutants and packs multi-mutants."""
  fx = _make_fixture()
  model = _make_model()

  all_f = score_all_muts(
    model,
    fx.x,
    fx.aatype_f,
    fx.valid,
    fx.missing,
    fx.ridx,
    fx.cidx,
    alphabet="fampnn",
  )
  single_muts = ["wt", "A0G", "R1K", "D3W", "Q5A"]
  single_scores = score_multi(
    model,
    fx.x,
    fx.aatype_f,
    fx.valid,
    fx.missing,
    fx.ridx,
    fx.cidx,
    single_muts,
    num_scn_steps=SCN_STEPS,
  )
  assert single_scores.shape == (len(single_muts),)
  assert float(single_scores[0]) == 0.0
  assert float(single_scores[1]) == pytest.approx(
    float(all_f[0, FAMPNN_ALPHABET.index("G")]),
    abs=1e-6,
  )
  assert float(single_scores[2]) == pytest.approx(
    float(all_f[1, FAMPNN_ALPHABET.index("K")]),
    abs=1e-6,
  )
  assert float(single_scores[3]) == pytest.approx(
    float(all_f[3, FAMPNN_ALPHABET.index("W")]),
    abs=1e-6,
  )
  assert float(single_scores[4]) == pytest.approx(
    float(all_f[5, FAMPNN_ALPHABET.index("A")]),
    abs=1e-6,
  )

  # Multi-mutant scoring packs mutated sidechains and matches step-by-step reference
  multi_muts = ["wt", "A0G:R1K", "D3W"]
  key = jax.random.PRNGKey(11)
  multi_scores = score_multi(
    model,
    fx.x,
    fx.aatype_f,
    fx.valid,
    fx.missing,
    fx.ridx,
    fx.cidx,
    multi_muts,
    num_scn_steps=SCN_STEPS,
    key=key,
  )
  multi_scores_2 = score_multi(
    model,
    fx.x,
    fx.aatype_f,
    fx.valid,
    fx.missing,
    fx.ridx,
    fx.cidx,
    multi_muts,
    num_scn_steps=SCN_STEPS,
    key=jax.random.PRNGKey(99),
  )
  multi_packed_other = score_multi(
    model,
    fx.x,
    fx.aatype_f,
    fx.valid,
    fx.missing,
    fx.ridx,
    fx.cidx,
    multi_muts,
    num_scn_steps=SCN_STEPS,
    key=key,
    keep_packed_mut_sidechains=True,
  )
  multi_packed_other_2 = score_multi(
    model,
    fx.x,
    fx.aatype_f,
    fx.valid,
    fx.missing,
    fx.ridx,
    fx.cidx,
    multi_muts,
    num_scn_steps=SCN_STEPS,
    key=jax.random.PRNGKey(99),
    keep_packed_mut_sidechains=True,
  )
  multi_seq_only = score_multi(
    model,
    fx.x,
    fx.aatype_f,
    fx.valid,
    fx.missing,
    fx.ridx,
    fx.cidx,
    multi_muts,
    seq_only=True,
    num_scn_steps=SCN_STEPS,
    key=key,
  )
  assert float(multi_scores[0]) == 0.0
  # Single mutant D3W is still identical to all_f
  assert float(multi_scores[2]) == pytest.approx(
    float(all_f[3, FAMPNN_ALPHABET.index("W")]),
    abs=1e-6,
  )
  # Default matches upstream scoring_utils.apply_multi_muts: mutated sidechains stay missing,
  # so multi-mutant scores are invariant to the packing PRNG key and differ from seq_only.
  assert float(multi_scores[1]) == pytest.approx(float(multi_scores_2[1]), abs=1e-6)
  assert float(multi_scores[1]) != pytest.approx(float(multi_seq_only[1]), abs=1e-6)
  # Explicit keep_packed_mut_sidechains=True exposes the other site's packed sidechain draw.
  assert float(multi_packed_other[1]) != pytest.approx(float(multi_packed_other_2[1]), abs=1e-6)
  assert float(multi_packed_other[1]) != pytest.approx(float(multi_scores[1]), abs=1e-6)

  # Manual step-by-step reference for variant 1 ("A0G:R1K") under upstream masking (missing=miss_pack)
  g_idx = FAMPNN_ALPHABET.index("G")
  k_idx = FAMPNN_ALPHABET.index("K")
  aa_mut = fx.aatype_f.at[0].set(g_idx).at[1].set(k_idx)
  x_pack = fx.x.at[0, NON_BB_IDXS_ARR, :].set(0.0).at[1, NON_BB_IDXS_ARR, :].set(0.0)
  miss_pack = fx.missing.at[0, NON_BB_IDXS_ARR].set(1.0).at[1, NON_BB_IDXS_ARR].set(1.0)
  lp0 = score_seq_log_probs(
    model,
    x_pack,
    aa_mut.at[0].set(X_TOKEN),
    fx.valid,
    miss_pack,
    fx.valid.at[0].set(0.0),
    fx.ridx,
    fx.cidx,
  )
  lp1 = score_seq_log_probs(
    model,
    x_pack,
    aa_mut.at[1].set(X_TOKEN),
    fx.valid,
    miss_pack,
    fx.valid.at[1].set(0.0),
    fx.ridx,
    fx.cidx,
  )
  expected_double = (lp0[0, g_idx] - lp0[0, fx.aatype_f[0]]) + (
    lp1[1, k_idx] - lp1[1, fx.aatype_f[1]]
  )
  assert float(multi_scores[1]) == pytest.approx(float(expected_double), abs=1e-6)


def test_driver_mutation_scoring_stages_and_methods(tmp_path: Path) -> None:
  """``FAMPNNDriver`` handles ``score:all_muts`` and ``score:multi`` and matches direct methods."""
  fx = _make_fixture()
  model = _make_model()
  drv = FAMPNNDriver()
  batch = FamilyBatch(
    input_indices=(0,),
    arrays={"prepared": (fx.prep,)},
    skipped=(),
    lengths=(NUM_L,),
  )
  opt = FAMPNNOptions(num_scn_steps=SCN_STEPS)

  assert drv.handles(None, "score:all_muts")
  assert drv.handles(None, "score:multi")
  assert drv.result_schema(None, "score:all_muts")["scores"].dims == ("L", "A")
  assert drv.result_schema(None, "score:multi")["scores"].dims == ("N_mut",)

  spec_all = SimpleNamespace(fampnn=opt, sequences_to_score=())
  all_stage = drv.stages(spec_all, "score:all_muts", model)(
    batch,
    chunk_start=0,
    chunk_count=1,
    scalar_dropout=False,
    dropout_key=jax.random.PRNGKey(0),
  )
  all_direct = drv.score_all_muts(model, fx.prep, options=opt)
  assert all_stage["scores"].shape == (1, NUM_L, 21)
  np.testing.assert_allclose(np.asarray(all_stage["scores"][0]), np.asarray(all_direct), atol=1e-6)

  csv_path = tmp_path / "muts.csv"
  csv_path.write_text("mutations\nwt\nA0G:R1K\nQ5W\n", encoding="utf-8")
  spec_csv = SimpleNamespace(
    random_seed=5,
    fampnn=opt,
    mutations_path=csv_path,
    sequences_to_score=(),
  )
  csv_stage = drv.stages(spec_csv, "score:multi", model)(
    batch,
    chunk_start=0,
    chunk_count=1,
    scalar_dropout=False,
    dropout_key=jax.random.PRNGKey(0),
  )
  csv_direct = drv.score_multi(
    model,
    fx.prep,
    csv_path,
    options=opt,
    key=jax.random.fold_in(jax.random.PRNGKey(0), 5),
  )
  assert csv_stage["scores"].shape == (1, 3)
  np.testing.assert_allclose(np.asarray(csv_stage["scores"][0]), np.asarray(csv_direct), atol=1e-6)

  # Bare str mutation spec is scored as a single mutation, not treated as a CSV path.
  single_spec_out = drv.score_multi(model, fx.prep, "wt", options=opt)
  assert single_spec_out.shape == (1,)
  assert float(single_spec_out[0]) == 0.0

  with pytest.raises(ValueError, match="does not apply sequences_to_score"):
    drv.stages(SimpleNamespace(fampnn=opt, sequences_to_score=("ACDEFG",)), "score:all_muts", model)
