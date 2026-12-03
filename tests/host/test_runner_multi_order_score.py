"""End-to-end tests for wiring ``score_multi_order_average`` into ``aminx.host.runner.score`` (#3214)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aminx.host.runner as runner
from aminx.host.campaign import compute_unit_input_hash, plan_campaign_manifest
from aminx.host.runner import score
from aminx.model.mpnn import Aminx
from aminx.run.batch_mapping import MappedBy
from aminx.run.spec_json import run_specification_from_json_dict, run_specification_to_json_dict
from aminx.run.specs import SamplingSpecification, ScoringSpecification
from aminx.scoring.multi_order import score_multi_order_average
from aminx.utils.aa_convert import string_to_protein_sequence
from aminx.utils.autoregression import full_context_ar_mask

_PLACEHOLDER_PDB = "does/not/need/to/exist.pdb"
_CHECKPOINT = "proteinmpnn_v_48_020"
_SEQ_LEN = 10
_SEQ_A = "ACDEFGHIKL"
_SEQ_B = "ACDEFWHIKL"  # differs at position 5 (designable)
_SEQ_C = "AWDEFGHIKL"  # differs at position 1 (fixed)

# Golden hashes from tests/host/test_campaign_score_conditionals.py — must stay untouched.
_GOLDEN_SAMPLING = (
  "927736fd2bbbff7d8e0b7084b0b8260ccadc2ead571db99117c49e31af0b1adf",
  "113d19dcd1104fa5789d8c71470275b45febe752bbc6cbbdc1cd673986e877dd",
)


def _make_small_model(seed: int = 42) -> Aminx:
  return Aminx(
    node_features=64,
    edge_features=64,
    hidden_features=64,
    num_encoder_layers=2,
    num_decoder_layers=2,
    k_neighbors=8,
    key=jax.random.PRNGKey(seed),
  )


def _make_synthetic_batch(
  *,
  batch_size: int = 1,
  real_len: int = _SEQ_LEN,
  padded_len: int = _SEQ_LEN,
  seed: int = 7,
) -> SimpleNamespace:
  key = jax.random.PRNGKey(seed)
  coords = jnp.zeros((batch_size, padded_len, 4, 3), dtype=jnp.float32)
  coords = coords.at[:, :real_len].set(
    jax.random.normal(key, (batch_size, real_len, 4, 3), dtype=jnp.float32) * 2.5,
  )
  mask = jnp.zeros((batch_size, padded_len), dtype=jnp.float32).at[:, :real_len].set(1.0)
  residue_index = jnp.broadcast_to(jnp.arange(padded_len, dtype=jnp.int32)[None, :], (batch_size, padded_len))
  chain_index = jnp.zeros((batch_size, padded_len), dtype=jnp.int32)
  return SimpleNamespace(
    coordinates=coords,
    mask=mask,
    residue_index=residue_index,
    chain_index=chain_index,
  )


def _patch_prep(
  monkeypatch: pytest.MonkeyPatch,
  model: Aminx,
  batches: list[SimpleNamespace],
) -> None:
  monkeypatch.setattr(runner, "prep_protein_stream_and_model", lambda _spec: (iter(batches), model))


# --- Spec validation & JSON round-trip -----------------------------------------------------------


def test_scoring_spec_multi_order_num_orders_defaults_none_and_validates() -> None:
  base = ScoringSpecification(inputs=[_PLACEHOLDER_PDB], sequences_to_score=[_SEQ_A])
  assert base.multi_order_num_orders is None

  spec = ScoringSpecification(
    inputs=[_PLACEHOLDER_PDB],
    sequences_to_score=[_SEQ_A],
    multi_order_num_orders=8,
  )
  assert spec.multi_order_num_orders == 8

  # JSON round-trip preserves multi_order_num_orders.
  restored = run_specification_from_json_dict(
    json.loads(json.dumps(run_specification_to_json_dict(spec))),
  )
  assert isinstance(restored, ScoringSpecification)
  assert restored.multi_order_num_orders == 8

  # Invalid values and mutually exclusive fields are refused at spec construction.
  with pytest.raises(TypeError, match="multi_order_num_orders"):
    ScoringSpecification(
      inputs=[_PLACEHOLDER_PDB], sequences_to_score=[_SEQ_A], multi_order_num_orders=True,
    )
  with pytest.raises(TypeError, match="multi_order_num_orders"):
    ScoringSpecification(
      inputs=[_PLACEHOLDER_PDB],
      sequences_to_score=[_SEQ_A],
      multi_order_num_orders=2.5,  # type: ignore[arg-type]
    )
  with pytest.raises(ValueError, match="multi_order_num_orders"):
    ScoringSpecification(
      inputs=[_PLACEHOLDER_PDB], sequences_to_score=[_SEQ_A], multi_order_num_orders=0,
    )
  with pytest.raises(ValueError, match="multi_order_num_orders"):
    ScoringSpecification(
      inputs=[_PLACEHOLDER_PDB], sequences_to_score=[_SEQ_A], multi_order_num_orders=-3,
    )
  with pytest.raises(ValueError, match="cannot be combined with ar_mask"):
    ScoringSpecification(
      inputs=[_PLACEHOLDER_PDB],
      sequences_to_score=[_SEQ_A],
      multi_order_num_orders=4,
      ar_mask=np.asarray(full_context_ar_mask(_SEQ_LEN)),
    )
  with pytest.raises(ValueError, match="output_kind='nll'"):
    ScoringSpecification(
      inputs=[_PLACEHOLDER_PDB],
      sequences_to_score=[_SEQ_A],
      multi_order_num_orders=4,
      output_kind="conditional_probs",
    )


# --- Fail-closed runner guards -------------------------------------------------------------------


class _StubDriver:
  name = "stub_family"
  mpnn_fallback_purposes: frozenset[str] = frozenset()

  def handles(self, spec: object, purpose: str) -> bool:
    del spec, purpose
    return True


def test_runner_score_multi_order_fail_closed_guards(monkeypatch: pytest.MonkeyPatch) -> None:
  # Unsupported MPNN paths refuse loudly.
  for bad_kwargs in (
    {"average_node_features": True},
    {"state_position_map": np.zeros((1, _SEQ_LEN), dtype=np.int32)},
    {"return_loss_xy": True, "ligand_conditioning": True, "model_family": "ligandmpnn"},
    {"fixed_mask": MappedBy(by="path", mapping={"x": np.ones(_SEQ_LEN)})},
    {"tied_positions": "direct", "pass_mode": "inter"},
  ):
    spec = ScoringSpecification(
      inputs=[_PLACEHOLDER_PDB],
      sequences_to_score=[_SEQ_A],
      max_length=_SEQ_LEN,
      multi_order_num_orders=4,
      **bad_kwargs,
    )
    with pytest.raises(NotImplementedError):
      score(spec)

  # Family drivers refuse multi_order_num_orders instead of silently ignoring it.
  monkeypatch.setattr(runner, "_family_driver_for", lambda _s: _StubDriver())
  monkeypatch.setattr(runner, "run_family_driver", lambda *_a, **_k: pytest.fail("driver ran"))
  spec_driver = ScoringSpecification(
    inputs=[_PLACEHOLDER_PDB],
    sequences_to_score=[_SEQ_A],
    max_length=_SEQ_LEN,
    multi_order_num_orders=4,
  )
  with pytest.raises(NotImplementedError, match="multi_order_num_orders"):
    score(spec_driver)


# --- End-to-end runner.score multi-order wiring --------------------------------------------------


def test_runner_score_multi_order_matches_direct_helper_and_returns_expected_fields(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  model = _make_small_model()
  batch = _make_synthetic_batch(batch_size=1, real_len=_SEQ_LEN, padded_len=_SEQ_LEN)
  _patch_prep(monkeypatch, model, [batch])

  num_orders = 6
  seed = 123
  spec = ScoringSpecification(
    inputs=[_PLACEHOLDER_PDB],
    sequences_to_score=[_SEQ_A, _SEQ_B],
    max_length=_SEQ_LEN,
    length_bucketing=False,
    random_seed=seed,
    multi_order_num_orders=num_orders,
    return_logits=True,
    return_decoding_orders=True,
  )
  res = score(spec)

  assert res["scores"].shape == (1, 2)
  assert res["mean_probs"].shape == (1, 2, _SEQ_LEN, 21)
  assert res["std_probs"].shape == (1, 2, _SEQ_LEN, 21)
  assert res["sample_nlls"].shape == (1, 2, num_orders)
  assert res["mean_sample_nll"].shape == (1, 2)
  assert res["logits"].shape == (1, 2, _SEQ_LEN, 21)
  assert res["decoding_orders"].shape == (1, 2, num_orders, _SEQ_LEN)
  assert res["metadata"]["multi_order_num_orders"] == num_orders

  # Normalized probabilities & Jensen's inequality.
  np.testing.assert_allclose(np.asarray(res["mean_probs"]).sum(axis=-1), 1.0, atol=1e-5)
  assert bool(jnp.all(res["std_probs"] >= 0.0))
  assert bool(jnp.all(res["scores"] <= res["mean_sample_nll"] + 1e-6))

  # Exact agreement with direct score_multi_order_average for the derived per-candidate keys.
  prng = jax.random.PRNGKey(seed)
  prng, k0 = jax.random.split(prng)
  prng, k1 = jax.random.split(prng)
  for c_idx, (seq_str, cand_key) in enumerate(((_SEQ_A, k0), (_SEQ_B, k1))):
    direct = score_multi_order_average(
      model=model,
      prng_key=cand_key,
      sequence=string_to_protein_sequence(seq_str),
      structure_coordinates=batch.coordinates[0],
      mask=batch.mask[0],
      residue_index=batch.residue_index[0],
      chain_index=batch.chain_index[0],
      num_orders=num_orders,
    )
    np.testing.assert_allclose(
      float(res["scores"][0, c_idx]), float(direct.ensemble_nll), rtol=0, atol=1e-5,
    )
    np.testing.assert_allclose(
      np.asarray(res["mean_probs"][0, c_idx]), np.asarray(direct.mean_probs), rtol=0, atol=1e-5,
    )
    np.testing.assert_array_equal(
      np.asarray(res["decoding_orders"][0, c_idx]), np.asarray(direct.decoding_orders),
    )

  # Determinism for identical seed, sensitivity to different seed.
  _patch_prep(monkeypatch, model, [batch])
  res_repeat = score(spec)
  np.testing.assert_array_equal(np.asarray(res["scores"]), np.asarray(res_repeat["scores"]))
  np.testing.assert_array_equal(
    np.asarray(res["decoding_orders"]), np.asarray(res_repeat["decoding_orders"]),
  )

  _patch_prep(monkeypatch, model, [batch])
  res_other_seed = score(
    ScoringSpecification(
      inputs=[_PLACEHOLDER_PDB],
      sequences_to_score=[_SEQ_A, _SEQ_B],
      max_length=_SEQ_LEN,
      length_bucketing=False,
      random_seed=seed + 1,
      multi_order_num_orders=num_orders,
      return_decoding_orders=True,
    ),
  )
  assert not np.array_equal(
    np.asarray(res["decoding_orders"]), np.asarray(res_other_seed["decoding_orders"]),
  )


def test_runner_score_multi_order_honours_fixed_mask_and_causal_isolation(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  model = _make_small_model(seed=17)
  batch = _make_synthetic_batch(batch_size=1, real_len=_SEQ_LEN, padded_len=_SEQ_LEN, seed=18)
  fixed_mask = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)

  def _run(seqs: list[str], fm: np.ndarray | None) -> dict[str, Any]:
    _patch_prep(monkeypatch, model, [batch])
    return score(
      ScoringSpecification(
        inputs=[_PLACEHOLDER_PDB],
        sequences_to_score=seqs,
        max_length=_SEQ_LEN,
        length_bucketing=False,
        random_seed=5,
        multi_order_num_orders=10,
        fixed_mask=fm,
        return_decoding_orders=True,
      ),
    )

  # Same seed + single candidate per call ensures identical drawn orders across sequences.
  base = _run([_SEQ_A], fixed_mask)
  mut_design = _run([_SEQ_B], fixed_mask)  # edit at pos 5 (designable)
  mut_fixed = _run([_SEQ_C], fixed_mask)  # edit at pos 1 (fixed)

  orders = np.asarray(base["decoding_orders"])[0, 0]
  assert orders.shape == (10, _SEQ_LEN)
  for order in orders:
    assert set(int(v) for v in order[:3]) == {0, 1, 2}
    assert set(int(v) for v in order[3:]) == set(range(3, _SEQ_LEN))

  # Designable edit cannot leak into fixed positions; fixed edit moves designable positions.
  base_p = np.asarray(base["mean_probs"])[0, 0]
  mut_design_p = np.asarray(mut_design["mean_probs"])[0, 0]
  mut_fixed_p = np.asarray(mut_fixed["mean_probs"])[0, 0]
  fixed_delta = float(np.max(np.abs(mut_design_p[:3] - base_p[:3])))
  assert fixed_delta <= 1e-6

  design_delta = float(np.max(np.abs(mut_fixed_p[3:] - base_p[3:])))
  design_logp_delta = float(
    np.max(
      np.abs(
        np.log(np.maximum(mut_fixed_p[3:], 1e-12)) - np.log(np.maximum(base_p[3:], 1e-12)),
      ),
    ),
  )
  assert design_delta > 5e-5
  assert design_logp_delta > 1e-3


def test_runner_score_multi_order_honours_tied_positions_and_noise_axis(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  model = _make_small_model(seed=21)
  batch = _make_synthetic_batch(batch_size=1, real_len=_SEQ_LEN, padded_len=_SEQ_LEN, seed=22)
  _patch_prep(monkeypatch, model, [batch])

  res = score(
    ScoringSpecification(
      inputs=[_PLACEHOLDER_PDB],
      sequences_to_score=[_SEQ_A],
      max_length=_SEQ_LEN,
      length_bucketing=False,
      random_seed=9,
      multi_order_num_orders=8,
      tied_positions=[(0, 4), (2, 7)],
      fixed_mask=np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
      backbone_noise=(0.0, 0.2),
      return_decoding_orders=True,
      return_logits=True,
    ),
  )
  assert res["scores"].shape == (1, 1, 2)
  assert res["mean_probs"].shape == (1, 1, 2, _SEQ_LEN, 21)
  assert res["sample_nlls"].shape == (1, 1, 2, 8)
  assert res["logits"].shape == (1, 1, 2, _SEQ_LEN, 21)
  assert res["decoding_orders"].shape == (1, 1, 2, 8, _SEQ_LEN)

  # Group {0, 4} is fixed (because 0 is fixed), so it decodes first as [0, 4] in every draw.
  for order in np.asarray(res["decoding_orders"])[0, 0, 0]:
    assert list(int(v) for v in order[:2]) == [0, 4]
    step_of = {int(pos): t for t, pos in enumerate(order)}
    assert step_of[7] == step_of[2] + 1


def test_runner_score_multi_order_with_length_bucketing_repads_cleanly(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  model = _make_small_model(seed=31)
  padded_len = 128
  batch = _make_synthetic_batch(batch_size=1, real_len=_SEQ_LEN, padded_len=padded_len, seed=32)
  _patch_prep(monkeypatch, model, [batch])

  res = score(
    ScoringSpecification(
      inputs=[_PLACEHOLDER_PDB],
      sequences_to_score=[_SEQ_A],
      max_length=padded_len,
      length_bucketing=True,
      random_seed=12,
      multi_order_num_orders=4,
      return_logits=True,
      return_decoding_orders=True,
    ),
  )
  assert res["scores"].shape == (1, 1)
  assert res["mean_probs"].shape == (1, 1, padded_len, 21)
  assert res["logits"].shape == (1, 1, padded_len, 21)
  assert res["decoding_orders"].shape == (1, 1, 4, padded_len)
  for order in np.asarray(res["decoding_orders"])[0, 0]:
    assert sorted(int(v) for v in order.tolist()) == list(range(padded_len))


# --- Backward compatibility: default score() & existing campaign hashes unchanged ----------------


def test_default_score_path_and_existing_campaign_hashes_are_unchanged(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  # 1. Existing SamplingSpecification campaign row hash and unit input hash are bit-for-bit unchanged.
  base_sample = SamplingSpecification(
    inputs=["golden/ref.pdb"], checkpoint_id=_CHECKPOINT, random_seed=3, temperature=0.1,
  )
  row = plan_campaign_manifest(
    base_spec=base_sample,
    designs_per_library_type=2,
    samples_chunk_size=2,
    campaign_id="golden",
    output_root="/golden/out",
    git_sha="0" * 40,
    git_provenance_source="explicit",
  )[0]
  assert row["manifest_row_hash"] == _GOLDEN_SAMPLING[0]
  assert compute_unit_input_hash(row["sampling_spec"])[0] == _GOLDEN_SAMPLING[1]

  # 2. Default ScoringSpecification (multi_order_num_orders=None) runs the standard full-context path.
  model = _make_small_model(seed=42)
  batch = _make_synthetic_batch(batch_size=1, real_len=_SEQ_LEN, padded_len=_SEQ_LEN)
  _patch_prep(monkeypatch, model, [batch])
  default_res = score(
    ScoringSpecification(
      inputs=[_PLACEHOLDER_PDB],
      sequences_to_score=[_SEQ_A],
      max_length=_SEQ_LEN,
      length_bucketing=False,
      return_decoding_orders=True,
    ),
  )
  assert default_res["scores"].shape == (1, 1)
  assert default_res["decoding_orders"] is None
  assert "mean_probs" not in default_res
  assert "sample_nlls" not in default_res
  assert "multi_order_num_orders" not in default_res["metadata"]

  # 3. Default ScoringSpecification with fixed_mask still hits the FA2 NotImplementedError guard.
  with pytest.raises(NotImplementedError, match="fixed_mask"):
    score(
      ScoringSpecification(
        inputs=[_PLACEHOLDER_PDB],
        sequences_to_score=[_SEQ_A],
        max_length=_SEQ_LEN,
        fixed_mask=np.ones((_SEQ_LEN,), dtype=np.float32),
      ),
    )
