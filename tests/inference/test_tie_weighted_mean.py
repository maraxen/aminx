"""The ``weighted_mean`` tie combination: ``sum(w_i * l_i) / n``, then one position's bias.

Exact or last-digit checks on synthetic logits and a random-weight model.
"""

from __future__ import annotations

import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from typer.testing import CliRunner
from xtrax.tiling import CarryShape, JaxScanIterator, VmapIterator

from aminx.cli import app

from aminx.host._sampling_grid_lineage import _grid_job_seed_hash, _grid_manifest_row_hash
from aminx.host.campaign import campaign_residue_overrides, compute_unit_input_hash
from aminx.host.family_driver import DRIVER_MODEL_FAMILIES
from aminx.host.runner import sample, score
from aminx.inference.bundle_builder import build_inference_bundle, with_decoding_order
from aminx.inference.decode.autoregressive import AutoregressiveDecode, _fuse_and_sample
from aminx.inference.decode.conditional import ConditionalDecode
from aminx.inference.encode import make_encode_fn
from aminx.inference.logits import make_stage_set
from aminx.utils.ties import tie_weighted_mean
from aminx.model import Aminx
from aminx.run.spec import _compute_deterministic_run_id
from aminx.run.spec_json import run_specification_from_json_dict, run_specification_to_json_dict
from aminx.run.specs import SamplingSpecification, ScoringSpecification

GROUPS = np.array([0, 1, 0, 2, 1, 0])
WEIGHTS = np.array([1.0, -0.5, 2.0, 0.25, 0.5, -3.0], np.float32)


def _formula(logits: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
  """Written out per group: mean of weighted logits over states, plus the last member's bias."""
  state_mean = logits.mean(axis=0)
  out = np.zeros((GROUPS.size, 21), np.float32)
  for group in np.unique(GROUPS):
    members = np.flatnonzero(GROUPS == group)
    total = np.zeros(21, np.float32)
    for i in members:
      total += weights[i] * state_mean[i]
    out[members] = total / len(members) + bias[members.max()]
  return out


def _inputs(states: int) -> tuple[np.ndarray, np.ndarray]:
  rng = np.random.default_rng(states)
  logits = rng.normal(size=(states, GROUPS.size, 21)).astype(np.float32)
  bias = rng.normal(size=(GROUPS.size, 21)).astype(np.float32)
  bias[:, 4] = -1e8  # an omitted residue
  return logits, bias


def test_the_mean_divides_by_the_group_size() -> None:
  logits = jnp.asarray(_inputs(1)[0][0])
  members = jnp.asarray(GROUPS == 0)
  weights = jnp.asarray(np.where(GROUPS == 0, [1.0, 0, -1.0, 0, 0, 0.0], 9.0), jnp.float32)
  got = tie_weighted_mean(logits, members, weights)
  np.testing.assert_allclose(got, (logits[0] - logits[2]) / 3, rtol=0, atol=1e-6)


@pytest.mark.parametrize("states", [1, 3])
def test_sampling_equals_the_formula(states: int) -> None:
  logits, bias = _inputs(states)
  stage_set = make_stage_set("geometric_mean")  # the plain mean of logits over states
  groups = np.unique(GROUPS)
  mask_group = jnp.asarray(GROUPS[None, :] == groups[:, None])
  zeros = jnp.zeros(GROUPS.size)
  tokens, stored = _fuse_and_sample(
    jnp.asarray(logits),
    jnp.asarray(bias),
    mask_group,
    zeros,
    zeros.astype(jnp.int32),
    jnp.asarray(groups),
    None,
    stage_set,
    jnp.asarray(1.0),
    gumbel_noise=jnp.zeros((3, 21)),
    tie_weights=jnp.asarray(WEIGHTS),
  )
  first = [int(np.flatnonzero(GROUPS == g)[0]) for g in groups]
  plain = _formula(logits, WEIGHTS, np.zeros((GROUPS.size, 21), np.float32))
  np.testing.assert_allclose(stored, plain[first], rtol=0, atol=1e-5)
  biased = _formula(logits, WEIGHTS, bias)[first]
  biased[:, 20] = -np.inf  # X is never drawn
  np.testing.assert_array_equal(tokens, biased.argmax(axis=-1))
  assert 4 not in np.asarray(tokens)  # a negative weight does not turn the omission round


@pytest.mark.parametrize("states", [1, 3])
def test_scoring_equals_the_formula(states: int) -> None:
  logits, bias = _inputs(states)
  stage_set = make_stage_set("geometric_mean")  # the plain mean of logits over states
  state_logits = ConditionalDecode._apply_logit_transform(  # noqa: SLF001
    jnp.asarray(logits), stage_set, bias=jnp.zeros((GROUPS.size, 21)),
  )
  got = ConditionalDecode._apply_tie_group_fuse(  # noqa: SLF001
    state_logits,
    stage_set,
    jnp.asarray(GROUPS),
    tie_weights=jnp.asarray(WEIGHTS),
    bias=jnp.asarray(bias),
  )
  np.testing.assert_allclose(got, _formula(logits, WEIGHTS, bias), rtol=1e-6, atol=1e-5)


# --- the decode paths, random-weight model -------------------------------------------------------


def _decode(tie_weights, *, incremental):  # noqa: ANN001, ANN202
  model = Aminx(
    node_features=32,
    edge_features=32,
    hidden_features=32,
    num_encoder_layers=2,
    num_decoder_layers=2,
    k_neighbors=4,
    dropout_rate=0.0,
    key=jax.random.PRNGKey(0),
  )
  model = eqx.tree_inference(model, value=True)
  length = GROUPS.size
  coords = np.random.default_rng(3).normal(scale=4.0, size=(2, length, 4, 3)).astype(np.float32)
  bundle, config = build_inference_bundle(
    coords=jnp.asarray(coords),
    mask=jnp.ones((2, length)),
    residue_index=jnp.broadcast_to(jnp.arange(length), (2, length)),
    chain_index=jnp.zeros((2, length), jnp.int32),
    tie_group_map=jnp.asarray(GROUPS),
    tie_weights=tie_weights,
    state_weights=jnp.ones(2) / 2,
    mode="sample_autoregressive",
  )
  bundle = with_decoding_order(bundle, jax.random.PRNGKey(1), None, None)
  decode = AutoregressiveDecode(
    model=model,
    state_iterator=VmapIterator(),
    wave_iterator=JaxScanIterator(),
    wave_carry=CarryShape(name="sequence", shape=(length,), dtype=jnp.int32),
    incremental=incremental,
    max_positions_per_wave=3,  # the largest tie group, as the inference plan sets it
  )
  encoded = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(2), config)
  result = decode(
    key=jax.random.PRNGKey(5),
    enc=encoded,
    bundle=bundle,
    config=config,
    stage_set=make_stage_set("geometric_mean", state_weights=bundle.conditioning.state_weights),
  )
  return np.asarray(result.sequence), np.asarray(result.logits)


def test_full_and_incremental_decode_agree_and_differ_from_the_product() -> None:
  seq_full, logits_full = _decode(jnp.asarray(WEIGHTS), incremental="off")
  seq_slab, logits_slab = _decode(jnp.asarray(WEIGHTS), incremental="force")
  np.testing.assert_array_equal(seq_full, seq_slab)
  np.testing.assert_allclose(logits_full, logits_slab, rtol=0, atol=1e-5)
  for group in np.unique(GROUPS):
    assert len(set(seq_full[GROUPS == group])) == 1
  _, product = _decode(None, incremental="off")
  assert not np.allclose(logits_full, product, atol=1e-3)


# --- specification, documents and hashes ---------------------------------------------------------


def test_the_explicit_default_has_the_identity_of_an_unset_one() -> None:
  unset = SamplingSpecification(inputs="a.pdb")
  explicit = SamplingSpecification(inputs="a.pdb", tie_combination="product_of_experts")
  assert explicit.tie_combination is None
  assert _compute_deterministic_run_id(explicit) == _compute_deterministic_run_id(unset)
  document = run_specification_to_json_dict(explicit)
  assert document == run_specification_to_json_dict(unset)
  assert "tie_combination" not in document and "tie_weights" not in document
  as_null = {**document, "tie_combination": None, "tie_weights": None}
  assert compute_unit_input_hash(as_null)[0] == compute_unit_input_hash(document)[0]


def test_mode_and_weights_reach_the_document_and_every_identity() -> None:
  specs = [
    SamplingSpecification(inputs="a.pdb"),
    SamplingSpecification(inputs="a.pdb", tie_combination="weighted_mean"),
    SamplingSpecification(inputs="a.pdb", tie_combination="weighted_mean", tie_weights=[1.0, -1.0]),
    SamplingSpecification(inputs="a.pdb", tie_combination="weighted_mean", tie_weights=[1.0, -2.0]),
  ]
  documents = [run_specification_to_json_dict(spec) for spec in specs]
  assert documents[3]["tie_weights"] == [1.0, -2.0]
  assert len({compute_unit_input_hash(d)[0] for d in documents}) == 4
  assert len({_compute_deterministic_run_id(spec) for spec in specs}) == 4
  restored = run_specification_from_json_dict(documents[3])
  np.testing.assert_array_equal(restored.tie_weights, [1.0, -2.0])
  lineage = {"job_id": "j", "chunk_id": 0, "sample_start": 0, "sample_count": 1}
  assert len({_grid_manifest_row_hash(spec, lineage) for spec in specs}) == 4
  # The same draws in both modes: the seed does not depend on the combination.
  assert len({_grid_job_seed_hash(spec, lineage) for spec in specs}) == 1


@pytest.mark.parametrize(
  ("cls", "kwargs", "match"),
  [
    (SamplingSpecification, {"tie_weights": [1.0]}, "requires tie_combination"),
    (SamplingSpecification, {"tie_combination": "mean"}, "must be"),
    (
      SamplingSpecification,
      {"tie_combination": "weighted_mean", "tie_weights": [np.nan]},
      "finite",
    ),
    (
      SamplingSpecification,
      {"tie_combination": "weighted_mean", "average_node_features": True},
      "not supported",
    ),
    (ScoringSpecification, {"tie_combination": "weighted_mean"}, "multi_order_num_orders"),
  ],
)
def test_requests_that_would_be_ignored_are_refused(cls, kwargs, match) -> None:  # noqa: ANN001
  with pytest.raises(ValueError, match=match):
    cls(inputs="a.pdb", **kwargs)


def test_campaign_options_pad_the_weights_with_one(tmp_path) -> None:  # noqa: ANN001
  np.save(tmp_path / "w.npy", np.array([2.0, -1.0]))
  got = campaign_residue_overrides(
    None, None, 4, tie_combination="weighted_mean", tie_weights_path=tmp_path / "w.npy",
  )
  assert got["tie_combination"] == "weighted_mean"
  np.testing.assert_array_equal(got["tie_weights"], [2.0, -1.0, 1.0, 1.0])


# --- the public routes, real checkpoint ------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.requires_weights
def test_sample_and_multi_order_score_honour_the_mode() -> None:
  common = {
    "inputs": ["tests/data/1ubq.pdb"],
    "checkpoint_id": "proteinmpnn_v_48_020",
    "random_seed": 0,
    "max_length": 128,
    "tied_positions": [(0, 1), (2, 3)],
    "pass_mode": "intra",
  }
  weighted = {"tie_combination": "weighted_mean", "tie_weights": [1.0, -0.5, 1.0, 1.0]}
  drawn = {}
  for name, extra in (("product", {}), ("weighted", weighted)):
    result = sample(num_samples=1, temperature=0.5, return_logits=True, **common, **extra)
    drawn[name] = np.asarray(result["logits"]).reshape(-1, 21)[:4]
    np.testing.assert_array_equal(drawn[name][0], drawn[name][1])
  assert not np.allclose(drawn["product"], drawn["weighted"], atol=1e-3)
  scored = {
    name: np.asarray(
      score(sequences_to_score=["A" * 76], multi_order_num_orders=2, **common, **extra)["scores"],
    )
    for name, extra in (("product", {}), ("weighted", weighted))
  }
  assert not np.allclose(scored["product"], scored["weighted"], atol=1e-4)


def test_campaign_plan_carries_mode_and_weights_into_rows_and_row_hashes(tmp_path) -> None:  # noqa: ANN001
  np.save(tmp_path / "tie.npy", np.repeat(np.arange(8), 2))
  np.save(tmp_path / "a.npy", np.array([1.0, -1.0]))
  np.save(tmp_path / "b.npy", np.array([1.0, -2.0]))
  variants = {
    "product": [],
    "mean": ["--tie-combination", "weighted_mean"],
    "a": ["--tie-combination", "weighted_mean", "--tie-weights", str(tmp_path / "a.npy")],
    "b": ["--tie-combination", "weighted_mean", "--tie-weights", str(tmp_path / "b.npy")],
  }
  rows = {}
  for name, extra in variants.items():
    manifest = tmp_path / f"{name}.json"
    result = CliRunner().invoke(
      app,
      [
        "campaign", "plan", "--inputs", "tests/data/1ubq.pdb", "--campaign-id", "c",
        "--manifest-path", str(manifest), "--output-root", str(tmp_path / "out"),
        "--designs-per-library-type", "1", "--samples-chunk-size", "1", "--max-length", "16",
        "--checkpoint-id", "proteinmpnn_v_48_020",
        "--tie-group-map", str(tmp_path / "tie.npy"), *extra,
      ],
    )
    assert result.exit_code == 0, result.output
    rows[name] = json.loads(manifest.read_text(encoding="utf-8"))["rows"][0]
  assert len({row["manifest_row_hash"] for row in rows.values()}) == 4
  assert "tie_combination" not in rows["product"]["sampling_spec"]
  assert rows["b"]["sampling_spec"]["tie_combination"] == "weighted_mean"
  assert rows["b"]["sampling_spec"]["tie_weights"][:3] == [1.0, -2.0, 1.0]


def test_conditional_decode_adds_the_bias_of_the_last_member_once() -> None:
  model = eqx.tree_inference(
    Aminx(
      node_features=32,
      edge_features=32,
      hidden_features=32,
      num_encoder_layers=2,
      num_decoder_layers=2,
      k_neighbors=4,
      dropout_rate=0.0,
      key=jax.random.PRNGKey(0),
    ),
    value=True,
  )
  length = GROUPS.size
  coords = np.random.default_rng(3).normal(scale=4.0, size=(2, length, 4, 3)).astype(np.float32)
  bias = np.random.default_rng(8).normal(size=(length, 21)).astype(np.float32)

  def logits(case_bias: np.ndarray) -> np.ndarray:
    bundle, config = build_inference_bundle(
      coords=jnp.asarray(coords),
      mask=jnp.ones((2, length)),
      residue_index=jnp.broadcast_to(jnp.arange(length), (2, length)),
      chain_index=jnp.zeros((2, length), jnp.int32),
      tie_group_map=jnp.asarray(GROUPS),
      tie_weights=jnp.asarray(WEIGHTS),
      bias=jnp.asarray(case_bias),
      sequence=jnp.arange(length) % 20,
      mode="score_conditional",
    )
    encoded = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(2), config)
    decode = ConditionalDecode(model=model, state_iterator=VmapIterator())
    stage_set = make_stage_set("geometric_mean")
    return np.asarray(
      decode(jax.random.PRNGKey(5), encoded, bundle, config, stage_set=stage_set),
    )

  last = np.array([np.flatnonzero(GROUPS == group).max() for group in GROUPS])
  difference = logits(bias) - logits(np.zeros_like(bias))
  np.testing.assert_allclose(difference, bias[last], rtol=0, atol=1e-5)


@pytest.mark.parametrize("family", sorted(DRIVER_MODEL_FAMILIES))
def test_families_with_their_own_driver_refuse_the_mode(family: str) -> None:
  with pytest.raises(ValueError, match="weighted_mean' is not supported for model_family"):
    SamplingSpecification(inputs="a.pdb", model_family=family, tie_combination="weighted_mean")
