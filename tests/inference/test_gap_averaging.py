"""A state that lacks a reference position is left out of the average there.

``state_position_map[s, i] == -1`` says state ``s`` has no residue at reference position ``i``.
The default averages over the states that have it; ``gap_averaging="all_states"`` keeps the
previous behaviour, where the absent state counts as zero logits.
"""

from __future__ import annotations

import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from typer.testing import CliRunner
from xtrax.tiling import CarryShape, JaxScanIterator, VmapIterator

from aminx.cli import app
from aminx.host.campaign import compute_unit_input_hash
from aminx.inference.bundle_builder import build_inference_bundle
from aminx.inference.decode._base import _ConditionalDecodeBase
from aminx.inference.decode._kernel import _tied_group_einsum_average
from aminx.inference.decode.autoregressive import AutoregressiveDecode, _fuse_one_group
from aminx.inference.decode.conditional import ConditionalDecode
from aminx.inference.decode.ste import STEDecode
from aminx.inference.decode.unconditional import UnconditionalDecode
from aminx.inference.encode import make_encode_fn
from aminx.inference.logits import TieGroupLogsumexpMean, make_stage_set
from aminx.model import Aminx
from aminx.run.specs import SamplingSpecification
from aminx.scoring.score import score

LENGTH = 16
GAPS = [5, 9]
MEANS = ["arithmetic_mean", "geometric_mean"]


@pytest.fixture(scope="module")
def model() -> Aminx:
  net = Aminx(
    node_features=32,
    edge_features=32,
    hidden_features=32,
    num_encoder_layers=2,
    num_decoder_layers=2,
    k_neighbors=4,
    dropout_rate=0.0,
    key=jax.random.PRNGKey(0),
  )
  return eqx.tree_inference(net, value=True)


def _logits(seed: int, states: int = 2) -> jnp.ndarray:
  return jnp.asarray(np.random.default_rng(seed).normal(size=(states, 4, 21)), jnp.float32)


@pytest.mark.parametrize("strategy", MEANS)
def test_a_mean_over_states_takes_only_the_states_that_have_the_position(strategy: str) -> None:
  fuse = make_stage_set(strategy, state_weights=jnp.asarray([0.3, 0.7])).logit_transform
  logits = _logits(0)
  present = jnp.asarray([[True, True, False, False], [True, False, True, False]])
  got = fuse(logits, present=present)
  np.testing.assert_array_equal(got[0], fuse(logits)[0])
  np.testing.assert_allclose(got[1], logits[0, 1], atol=1e-6)
  np.testing.assert_allclose(got[2], logits[1, 2], atol=1e-6)
  np.testing.assert_array_equal(got[3], jnp.zeros(21))
  shifted = logits.at[1, 1].add(100.0).at[0, 2].add(100.0)
  np.testing.assert_array_equal(fuse(shifted, present=present)[:3], got[:3])
  # A state present with weight zero is no state at all, not a division by zero.
  lone = make_stage_set(strategy, state_weights=jnp.asarray([1.0, 0.0])).logit_transform
  np.testing.assert_array_equal(lone(logits, present=present)[2], jnp.zeros(21))
  grad = jax.grad(lambda x: fuse(x, present=present).sum())(logits)
  assert np.isfinite(np.asarray(grad)).all()


def _bundle(sequence: np.ndarray, mode: str, spm: np.ndarray, **kwargs):  # noqa: ANN003, ANN202
  rng = np.random.default_rng(1)
  coords = np.stack([rng.normal(scale=4.0, size=(LENGTH, 4, 3)) for _ in spm]).astype(np.float32)
  n_states = len(spm)
  return build_inference_bundle(
    coords=jnp.asarray(coords),
    mask=jnp.ones((n_states, LENGTH), jnp.float32),
    residue_index=jnp.tile(jnp.arange(LENGTH, dtype=jnp.int32), (n_states, 1)),
    chain_index=jnp.zeros((n_states, LENGTH), jnp.int32),
    state_weights=jnp.ones(n_states) / n_states,
    state_position_map=jnp.asarray(spm),
    sequence=jnp.asarray(sequence) if mode == "score_conditional" else None,
    mode=mode,
    **kwargs,
  )


def _fused(  # noqa: ANN202
  model: Aminx,
  spm: np.ndarray,
  mode: str,
  strategy: str,
  setting: str | None = None,
  **bundle_kwargs,  # noqa: ANN003
):
  """Fused logits, ``(LENGTH, 21)``, for one decode route."""
  sequence = np.random.default_rng(9).integers(0, 20, LENGTH)
  kind = {"conditional": "score_conditional", "unconditional": "score_unconditional"}.get(
    mode, "sample_autoregressive",
  )
  extra = (
    {"fixed_mask": jnp.ones(LENGTH), "fixed_tokens": jnp.asarray(sequence, jnp.int32)}
    if kind == "sample_autoregressive"
    else {}
  )
  bundle, config = _bundle(sequence, kind, spm, **extra, **bundle_kwargs)
  encoded = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(3), config)
  stage_set = make_stage_set(
    strategy,
    state_weights=bundle.conditioning.state_weights,
    **({} if setting is None else {"gap_averaging": setting}),
  )
  key = jax.random.PRNGKey(7)
  if mode == "conditional":
    decode = ConditionalDecode(model=model, state_iterator=VmapIterator())
    return np.asarray(decode(key, encoded, bundle, config, stage_set=stage_set))
  if mode == "unconditional":
    decode = UnconditionalDecode(model=model, state_iterator=VmapIterator())
    return np.asarray(decode(key, encoded, bundle, config, stage_set=stage_set))
  decode = AutoregressiveDecode(
    model=model,
    state_iterator=VmapIterator(),
    wave_iterator=JaxScanIterator(),
    wave_carry=CarryShape(name="sequence", shape=(LENGTH,), dtype=jnp.int32),
    incremental=mode,
  )
  out = decode(key=key, enc=encoded, bundle=bundle, config=config, stage_set=stage_set)
  return np.asarray(out.logits)


ROUTES = ["conditional", "unconditional", "off", "auto"]


def _maps() -> tuple[np.ndarray, np.ndarray]:
  identity = np.arange(LENGTH, dtype=np.int32)
  gapped = np.tile(identity, (2, 1))
  gapped[1, GAPS] = -1
  return identity[None], gapped


@pytest.mark.parametrize("strategy", MEANS)
@pytest.mark.parametrize("mode", ROUTES)
def test_a_position_one_state_lacks_is_decided_by_the_other(
  model: Aminx, mode: str, strategy: str,
) -> None:
  alone, gapped = _maps()
  # ``_bundle`` draws the first state's coordinates first, so a one-state run is that state.
  want = _fused(model, alone, mode, strategy)
  got = _fused(model, gapped, mode, strategy)
  np.testing.assert_allclose(got[GAPS], want[GAPS], rtol=0, atol=1e-5)
  other = [i for i in range(LENGTH) if i not in GAPS]
  assert not np.allclose(got[other], want[other], rtol=0, atol=1e-4)


@pytest.mark.parametrize("mode", ROUTES)
def test_all_states_counts_the_absent_state_as_zero_logits(model: Aminx, mode: str) -> None:
  alone, gapped = _maps()
  want = _fused(model, alone, mode, "geometric_mean")[GAPS] / 2
  got = _fused(model, gapped, mode, "geometric_mean", "all_states")[GAPS]
  if mode in ("off", "auto"):  # the sampler stores log-probabilities
    want = np.asarray(jax.nn.log_softmax(jnp.asarray(want), axis=-1))
  np.testing.assert_allclose(got, want, rtol=0, atol=1e-5)


@pytest.mark.parametrize("mode", ["conditional", "unconditional", "off"])
def test_the_product_is_the_same_under_both_settings(model: Aminx, mode: str) -> None:
  _, gapped = _maps()
  np.testing.assert_array_equal(
    _fused(model, gapped, mode, "product"),
    _fused(model, gapped, mode, "product", "all_states"),
  )


def test_unconditional_logits_follow_the_position_map(model: Aminx) -> None:
  rng = np.random.default_rng(1)
  coords = rng.normal(scale=4.0, size=(LENGTH, 4, 3)).astype(np.float32)
  order = np.random.default_rng(4).permutation(LENGTH).astype(np.int32)
  stage_set = make_stage_set("geometric_mean")
  results = []
  for second in (np.arange(LENGTH, dtype=np.int32), order):
    bundle, config = build_inference_bundle(
      coords=jnp.asarray(np.stack([coords, coords[second]])),
      mask=jnp.ones((2, LENGTH), jnp.float32),
      residue_index=jnp.stack([jnp.arange(LENGTH), jnp.asarray(second)]).astype(jnp.int32),
      chain_index=jnp.zeros((2, LENGTH), jnp.int32),
      state_position_map=jnp.asarray(
        np.stack([np.arange(LENGTH), np.argsort(second)]).astype(np.int32),
      ),
      mode="score_unconditional",
    )
    encoded = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(3), config)
    decode = UnconditionalDecode(model=model, state_iterator=VmapIterator())
    results.append(
      np.asarray(decode(jax.random.PRNGKey(7), encoded, bundle, config, stage_set=stage_set)),
    )
  np.testing.assert_allclose(results[1], results[0], rtol=0, atol=1e-5)


@pytest.mark.parametrize("weighted", [False, True])
def test_a_tie_mean_leaves_out_positions_no_state_has(weighted: bool) -> None:
  logits = _logits(2, states=1)[0]
  group = jnp.zeros(4, jnp.int32)
  held = jnp.asarray([True, True, False, True])
  stage_set = eqx.tree_at(
    lambda s: s.tie_group_fuse, make_stage_set("arithmetic_mean"), TieGroupLogsumexpMean(),
  )
  weights = jnp.asarray([1.0, -0.5, 3.0, 2.0]) if weighted else None
  zeroed = logits.at[2].set(0.0)
  fuse = _ConditionalDecodeBase._apply_tie_group_fuse  # noqa: SLF001
  got = fuse(zeroed, stage_set, group, tie_weights=weights, held=held)
  kept = np.asarray([0, 1, 3])
  want = fuse(
    zeroed[kept], stage_set, group[kept], tie_weights=None if weights is None else weights[kept],
  )
  np.testing.assert_allclose(got[kept], want, atol=1e-6)
  np.testing.assert_allclose(got[2], got[0], atol=1e-6)
  one = _fuse_one_group(zeroed, jnp.ones(4, bool), stage_set.tie_group_fuse, weights, held=held)
  np.testing.assert_allclose(one, want[0], atol=1e-6)


@pytest.mark.parametrize("mode", ["conditional", "off"])
def test_a_decode_route_leaves_a_position_no_state_has_out_of_a_weighted_tie(
  model: Aminx, mode: str,
) -> None:
  _, spm = _maps()
  spm[:, -1] = -1
  tie = np.arange(LENGTH, dtype=np.int32)
  tie[-1] = 0
  weights = jnp.ones(LENGTH)
  untied = _fused(model, spm, mode, "arithmetic_mean", tie_weights=weights)
  tied = _fused(
    model, spm, mode, "arithmetic_mean", tie_group_map=jnp.asarray(tie), tie_weights=weights,
  )
  # Position 0 is the only member of its group that any state has.
  np.testing.assert_allclose(tied[0], untied[0], rtol=0, atol=1e-5)


def test_the_optimiser_tie_average_leaves_out_positions_no_state_has() -> None:
  logits = _logits(3, states=1)
  held = jnp.asarray([True, True, False, True])
  got = _tied_group_einsum_average(logits, jnp.zeros(4, jnp.int32), 1, held=held)
  np.testing.assert_allclose(got[0, 2], logits[0, np.asarray([0, 1, 3])].mean(0), atol=1e-6)


def test_the_setting_is_named_and_the_default_is_not_recorded() -> None:
  from aminx.run.spec_json import run_specification_to_json_dict  # noqa: PLC0415

  plain = SamplingSpecification(inputs="a.pdb")
  explicit = SamplingSpecification(inputs="a.pdb", gap_averaging="present_states")
  assert explicit.gap_averaging is None
  assert run_specification_to_json_dict(explicit) == run_specification_to_json_dict(plain)
  assert "gap_averaging" not in str(run_specification_to_json_dict(plain))
  legacy = SamplingSpecification(inputs="a.pdb", gap_averaging="all_states")
  assert legacy.run_spec.sampling.gap_averaging == "all_states"
  assert "all_states" in str(run_specification_to_json_dict(legacy))
  with pytest.raises(ValueError, match="gap_averaging"):
    SamplingSpecification(inputs="a.pdb", gap_averaging="zeros")


def _plan_row(tmp_path, name: str, extra: list[str]) -> dict:  # noqa: ANN001
  manifest = tmp_path / f"{name}.json"
  result = CliRunner().invoke(
    app,
    [
      "campaign", "plan", "--inputs", "tests/data/1ubq.pdb", "--campaign-id", "c",
      "--manifest-path", str(manifest), "--output-root", str(tmp_path / "out"),
      "--designs-per-library-type", "1", "--samples-chunk-size", "1", "--max-length", "16",
      "--checkpoint-id", "proteinmpnn_v_48_020", *extra,
    ],
  )
  assert result.exit_code == 0, result.output
  return json.loads(manifest.read_text(encoding="utf-8"))["rows"][0]


def test_only_the_non_default_setting_changes_row_and_reuse_hashes(tmp_path) -> None:  # noqa: ANN001
  rows = {
    name: _plan_row(tmp_path, name, extra)
    for name, extra in (
      ("unset", []),
      ("present", ["--gap-averaging", "present_states"]),
      ("all", ["--gap-averaging", "all_states"]),
    )
  }
  assert rows["all"]["sampling_spec"]["gap_averaging"] == "all_states"
  assert "gap_averaging" not in rows["unset"]["sampling_spec"]
  assert rows["unset"]["manifest_row_hash"] == rows["present"]["manifest_row_hash"]
  assert rows["unset"]["manifest_row_hash"] != rows["all"]["manifest_row_hash"]
  hashes = {name: compute_unit_input_hash(row["sampling_spec"])[0] for name, row in rows.items()}
  assert hashes["unset"] == hashes["present"] != hashes["all"]


def test_the_score_helper_passes_the_setting_on() -> None:
  model = eqx.tree_inference(
    Aminx(
      node_features=32, edge_features=32, hidden_features=32, num_encoder_layers=1,
      num_decoder_layers=1, k_neighbors=4, dropout_rate=0.0, key=jax.random.PRNGKey(0),
    ),
    value=True,
  )
  rng = np.random.default_rng(3)
  coords = jnp.asarray(rng.normal(scale=4.0, size=(2, 8, 4, 3)).astype(np.float32))
  mask = jnp.ones((2, 8), jnp.float32)
  numbers_ = jnp.broadcast_to(jnp.arange(8), (2, 8))
  chain = jnp.zeros((2, 8), jnp.int32)
  spm = jnp.asarray([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, -1, 4, 5, 6, 7]], jnp.int32)
  nll = {
    value: score(
      jax.random.PRNGKey(0), model, coords, mask, numbers_, chain,
      sequence=jnp.zeros(8, jnp.int32), state_position_map=spm, gap_averaging=value,
    )[0]
    for value in ("present_states", "all_states")
  }
  assert not np.allclose(nll["present_states"], nll["all_states"])


def test_the_straight_through_tie_average_leaves_out_a_position_no_state_has(model: Aminx) -> None:
  """Product fusion is the same under both settings, so only the optimiser's average can differ."""
  spm = np.tile(np.arange(LENGTH, dtype=np.int32), (2, 1))
  spm[:, LENGTH - 1] = -1
  ties = np.arange(LENGTH, dtype=np.int32)
  ties[LENGTH - 1] = ties[LENGTH - 2]
  bundle, config = _bundle(
    np.zeros(LENGTH, np.int64), "score_conditional", spm, tie_group_map=jnp.asarray(ties),
  )
  ste = STEDecode(
    inner=ConditionalDecode(model=model, state_iterator=VmapIterator()),
    iterations=3,
    optimizer=optax.adam(1.0),
  )
  logits = {}
  for setting in ("present_states", "all_states"):
    stage_set = make_stage_set(
      "product", state_weights=bundle.conditioning.state_weights, gap_averaging=setting,
    )
    logits[setting] = np.asarray(ste(jax.random.PRNGKey(0), bundle, config, 1.0, stage_set)[2])
  # The tied pair takes the held position's own value, not the average with the unheld one.
  assert not np.allclose(logits["present_states"][LENGTH - 2], logits["all_states"][LENGTH - 2])
