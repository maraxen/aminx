"""Wave schedules for several structures and tied positions.

Positions decoded in one wave are drawn from one forward pass, so two tie groups may share a
wave only if no member of one is a model neighbour of a member of the other, in any structure.
"""

from __future__ import annotations

from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export as jax_export
from xtrax.tiling import CarryShape, JaxScanIterator, VmapIterator

from aminx.inference.bundle_builder import build_inference_bundle, with_neighbor_coloring
from aminx.inference.decode.autoregressive import (
  INVALID_TOKEN,
  AutoregressiveDecode,
  _wave_holds_neighbors,
)
from aminx.inference.decode.mode import AutoregressiveConfig
from aminx.inference.encode import make_encode_fn
from aminx.inference.logits import make_stage_set
from aminx.inference.schedule_selector import (
  assert_model_adj_subset,
  build_position_adjacency,
  build_wave_schedule,
)
from aminx.model import Aminx
from aminx.types.bundles import WaveScheduleBundle

LENGTH = 16
MODEL_K = 4


@pytest.fixture(scope="module")
def model() -> Aminx:
  net = Aminx(
    node_features=32,
    edge_features=32,
    hidden_features=32,
    num_encoder_layers=2,
    num_decoder_layers=2,
    k_neighbors=MODEL_K,
    dropout_rate=0.0,
    key=jax.random.PRNGKey(0),
  )
  return eqx.tree_inference(net, value=True)


def _structure(order: np.ndarray, seed: int) -> np.ndarray:
  """Backbone whose residue ``order[i]`` sits at site ``i`` of a jittered line."""
  rng = np.random.default_rng(seed)
  sites = np.zeros((LENGTH, 3))
  sites[:, 0] = np.arange(LENGTH) * 3.8
  ca = np.zeros((LENGTH, 3))
  ca[order] = sites + rng.normal(scale=0.3, size=(LENGTH, 3))
  offsets = np.array([[-1.2, 0.6, 0.0], [0.0, 0.0, 0.0], [1.2, 0.6, 0.2], [1.6, 1.6, 0.4]])
  return (ca[:, None, :] + offsets[None]).astype(np.float32)


def _two_structures() -> np.ndarray:
  return np.stack(
    [_structure(np.arange(LENGTH), 1), _structure(np.random.default_rng(5).permutation(LENGTH), 2)],
  )


def _bundle(coords: np.ndarray, **kwargs):  # noqa: ANN003, ANN202
  states = coords.shape[0]
  mask = kwargs.pop("mask", np.ones((states, LENGTH), np.float32))
  return build_inference_bundle(
    coords=jnp.asarray(coords),
    mask=jnp.asarray(mask),
    residue_index=jnp.broadcast_to(jnp.arange(LENGTH), (states, LENGTH)),
    chain_index=jnp.zeros((states, LENGTH), jnp.int32),
    state_weights=jnp.ones(states) / states,
    mode="sample_autoregressive",
    **kwargs,
  )


def _decode(model, bundle, config, *, incremental="off"):  # noqa: ANN001, ANN202
  decode = AutoregressiveDecode(
    model=model,
    state_iterator=VmapIterator(),
    wave_iterator=JaxScanIterator(),
    wave_carry=CarryShape(name="sequence", shape=(LENGTH,), dtype=jnp.int32),
    incremental=incremental,
  )
  encoded = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(3), config)
  stage_set = make_stage_set("arithmetic_mean", state_weights=bundle.conditioning.state_weights)
  result = decode(
    key=jax.random.PRNGKey(7), enc=encoded, bundle=bundle, config=config, stage_set=stage_set,
  )
  return np.asarray(result.sequence), np.asarray(result.logits), np.asarray(encoded.neighbor_indices)


def _waves(wave: WaveScheduleBundle, tie: np.ndarray) -> list[list[int]]:
  """Tie group ids of each wave, in decode order."""
  ids = tie[np.asarray(wave.group_positions)[:, :, 0]]
  valid = np.asarray(wave.group_valid)
  return [[int(g) for g, ok in zip(row, keep, strict=True) if ok] for row, keep in zip(ids, valid, strict=True)]


def _conflicts(wave: WaveScheduleBundle, neighbors: np.ndarray, tie: np.ndarray) -> list:
  """``(state, i, j)`` with j a model neighbour of i, in another group of the same wave."""
  wave_of = {g: w for w, groups in enumerate(_waves(wave, tie)) for g in groups}
  return [
    (s, i, int(j))
    for s, table in enumerate(neighbors)
    for i, row in enumerate(table)
    for j in row
    if tie[i] != tie[j] and wave_of[int(tie[i])] == wave_of[int(tie[j])]
  ]


def test_the_fixture_structures_have_different_neighbors(model: Aminx) -> None:
  bundle, config = _bundle(_two_structures())
  *_, neighbors = _decode(model, bundle, config)
  assert any(set(a) != set(b) for a, b in zip(neighbors[0], neighbors[1], strict=True))


def test_chromatic_waves_hold_no_neighbors_of_any_structure(model: Aminx) -> None:
  bundle, config = _bundle(
    _two_structures(), schedule="chromatic", schedule_k_neighbors=MODEL_K,
  )
  plain, plain_config = _bundle(_two_structures())
  *_, neighbors = _decode(model, plain, plain_config)
  tie = np.arange(LENGTH)
  assert max(len(w) for w in _waves(bundle.wave, tie)) > 1
  assert _conflicts(bundle.wave, neighbors, tie) == []


def test_chromatic_waves_count_every_member_of_a_tie_group(model: Aminx) -> None:
  tie = np.repeat(np.arange(LENGTH // 2), 2)
  coords = _structure(np.random.default_rng(11).permutation(LENGTH), 4)[None]
  bundle, config = _bundle(
    coords, schedule="chromatic", schedule_k_neighbors=MODEL_K, tie_group_map=jnp.asarray(tie),
  )
  plain, plain_config = _bundle(coords)
  *_, neighbors = _decode(model, plain, plain_config)
  assert _conflicts(bundle.wave, neighbors, tie) == []


def test_a_schedule_built_with_too_few_neighbors_is_refused(model: Aminx) -> None:
  bundle, config = _bundle(_two_structures(), schedule="chromatic", schedule_k_neighbors=1)
  with pytest.raises(Exception, match="model neighbours"):
    _decode(model, bundle, config)


@pytest.mark.parametrize("states", [1, 2])
@pytest.mark.parametrize("incremental", ["off", "force"])
def test_waves_equal_one_group_at_a_time(model: Aminx, states: int, incremental: str) -> None:
  coords = _two_structures()[:states]
  waved, config = _bundle(coords, schedule="chromatic", schedule_k_neighbors=MODEL_K)
  tie = np.arange(LENGTH)
  groups = _waves(waved.wave, tie)
  assert max(len(w) for w in groups) > 1
  order = np.array([g for wave in groups for g in wave], np.int32)
  single, single_config = _bundle(
    coords, wave=WaveScheduleBundle.from_decoding_order(jnp.asarray(order), jnp.asarray(tie)),
  )
  seq_a, logits_a, _ = _decode(model, waved, config, incremental=incremental)
  seq_b, logits_b, _ = _decode(model, single, single_config, incremental=incremental)
  np.testing.assert_array_equal(seq_a, seq_b)
  if incremental == "off":
    np.testing.assert_array_equal(logits_a, logits_b)
  else:
    np.testing.assert_allclose(logits_a, logits_b, rtol=0, atol=1e-5)


def test_a_supplied_wave_holding_neighbors_is_refused(model: Aminx) -> None:
  everything = WaveScheduleBundle.from_colors(jnp.zeros(LENGTH, jnp.int32), jnp.arange(LENGTH))
  bundle, config = _bundle(_two_structures(), wave=everything)
  with pytest.raises(Exception, match="model neighbours"):
    _decode(model, bundle, config)


def test_the_improper_coloring_arm_still_decodes(model: Aminx) -> None:
  bundle, config = _bundle(
    _two_structures(),
    schedule="improper_coloring",
    schedule_key=jax.random.PRNGKey(2),
    schedule_k_neighbors=MODEL_K,
  )
  assert bundle.wave.dependent_groups
  sequence, *_ = _decode(model, bundle, config)
  assert sequence.shape == (LENGTH,)


def test_coloring_refuses_states_in_different_numberings() -> None:
  shifted = np.stack([np.arange(LENGTH), np.roll(np.arange(LENGTH), 1)])
  with pytest.raises(ValueError, match="renumbers or drops"):
    _bundle(
      _two_structures(), schedule="chromatic", state_position_map=jnp.asarray(shifted),
    )


def test_one_state_and_copies_give_the_single_structure_schedule() -> None:
  one = _two_structures()[:1]
  kwargs = {"schedule": "chromatic", "schedule_k_neighbors": MODEL_K}
  single = build_wave_schedule(
    "chromatic",
    tie_group_map=jnp.arange(LENGTH),
    coords=jnp.asarray(one[0]),
    mask=jnp.ones(LENGTH),
    k_neighbors=MODEL_K,
  )
  for states in (1, 3):
    bundle, _ = _bundle(np.repeat(one, states, axis=0), **kwargs)
    np.testing.assert_array_equal(bundle.wave.group_positions, single.group_positions)
    np.testing.assert_array_equal(bundle.wave.group_valid, single.group_valid)


def test_masked_residues_a_short_structure_reads_are_in_the_graph(model: Aminx) -> None:
  coords = _two_structures()[:1]
  mask = np.zeros((1, LENGTH), np.float32)
  mask[:, : MODEL_K - 1] = 1.0
  bundle, config = _bundle(coords, mask=mask, schedule="chromatic", schedule_k_neighbors=MODEL_K)
  _decode(model, bundle, config)
  neighbors = make_encode_fn(model, use_rolling_state=False)(
    bundle, jax.random.PRNGKey(3), config,
  ).neighbor_indices
  assert (np.asarray(neighbors)[0, : MODEL_K - 1] >= MODEL_K - 1).any()
  assert_model_adj_subset(
    neighbors[0],
    build_position_adjacency(jnp.asarray(coords[0]), jnp.asarray(mask[0]), k_neighbors=MODEL_K),
    mask=jnp.asarray(mask[0]),
  )


def test_a_schedule_can_be_coloured_from_the_neighbors_the_model_chose_under_noise(
  model: Aminx,
) -> None:
  """Noise is added inside the encoder, so a graph from the given coordinates misses edges."""
  tie = np.arange(LENGTH)
  tie[1], tie[9] = 0, 8
  tie = np.unique(tie, return_inverse=True)[1]
  bundle, config = _bundle(
    _two_structures(), backbone_noise=6.0, schedule="chromatic", schedule_k_neighbors=MODEL_K,
    tie_group_map=jnp.asarray(tie),
  )
  encoded = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(3), config)
  noisy = np.asarray(encoded.neighbor_indices)
  assert _conflicts(bundle.wave, noisy, tie), "the fixture's noise must move a neighbour"
  with pytest.raises(Exception, match="model neighbours"):
    _decode(model, bundle, config)

  recoloured = with_neighbor_coloring(bundle, encoded.neighbor_indices)
  assert _conflicts(recoloured.wave, noisy, tie) == []
  groups = _waves(recoloured.wave, tie)
  assert max(len(w) for w in groups) > 1
  # One group per wave, in the same group order; the order lists every position.
  order = np.concatenate([np.flatnonzero(tie == g) for wave in groups for g in wave])
  single_wave = WaveScheduleBundle.from_decoding_order(jnp.asarray(order), jnp.asarray(tie))
  single, _ = _bundle(_two_structures(), wave=single_wave, tie_group_map=jnp.asarray(tie))

  # Both bundles decode the SAME encoding with the same key.
  results = []
  for candidate in (recoloured, single):
    decode = AutoregressiveDecode(
      model=model,
      state_iterator=VmapIterator(),
      wave_iterator=JaxScanIterator(),
      wave_carry=CarryShape(name="sequence", shape=(LENGTH,), dtype=jnp.int32),
      incremental="off",
      max_positions_per_wave=2,
    )
    result = decode(
      key=jax.random.PRNGKey(7), enc=encoded, bundle=candidate, config=config,
      stage_set=make_stage_set("geometric_mean", state_weights=candidate.conditioning.state_weights),
    )
    results.append((np.asarray(result.sequence), np.asarray(result.logits)))
  np.testing.assert_array_equal(results[0][0], results[1][0])
  np.testing.assert_array_equal(results[0][1], results[1][1])


# --- the decoder's own check, on hand-written neighbor tables -----------------------------------

# Four positions, untied, waves {0, 1} and {2, 3}; each row lists one neighbor.
CLEAN = [[2], [3], [0], [1]]
CONFLICT_IN_ROW_0 = [[1], [3], [0], [1]]


def _guard(tables: list, mask: list, spm: list | None = None) -> bool:
  neighbors = jnp.asarray(tables, jnp.int32)
  states, length = neighbors.shape[:2]
  identity = np.broadcast_to(np.arange(length), (states, length))
  return bool(
    _wave_holds_neighbors(
      enc=SimpleNamespace(neighbor_indices=neighbors, mask=jnp.asarray(mask, jnp.float32)),
      cond=SimpleNamespace(
        tie_group_map=jnp.broadcast_to(jnp.arange(length), (states, length)),
        state_position_map=jnp.asarray(identity if spm is None else spm, jnp.int32),
      ),
      group_first_rank=jnp.asarray([0, 1, 2, 3]),
      max_groups_per_wave=2,
      unscheduled_rank=4,
    ),
  )


def test_the_check_reads_every_state() -> None:
  ones = [[1] * 4] * 2
  assert not _guard([CLEAN, CLEAN], ones)
  assert _guard([CLEAN, CONFLICT_IN_ROW_0], ones)


def test_the_check_refuses_a_non_identity_position_map() -> None:
  assert _guard([CLEAN, CLEAN], [[1] * 4] * 2, spm=[[0, 1, 2, 3], [1, 0, 2, 3]])


def test_the_check_accepts_a_map_that_only_marks_padding() -> None:
  padded = [[0, 1, 2, 3], [0, 1, 2, -1]]
  assert not _guard([CLEAN, CLEAN], [[1, 1, 1, 1], [1, 1, 1, 0]], spm=padded)
  # The same map on a present residue drops it, so that state's numbering is in doubt.
  assert _guard([CLEAN, CLEAN], [[1] * 4] * 2, spm=padded)


def test_the_check_masks_by_the_row_that_reads() -> None:
  # A masked row reads nothing, even if its neighbor is present.
  assert not _guard([CONFLICT_IN_ROW_0, CLEAN], [[0, 1, 1, 1], [1] * 4])
  # A present row reads a masked neighbor, which the model's kNN can select.
  assert _guard([CONFLICT_IN_ROW_0, CLEAN], [[1, 0, 1, 1], [1] * 4])


def _export_case(model: Aminx, *, schedule_neighbors: int, failed_check: str | None = None):  # noqa: ANN202
  """A decode of (encoding, bundle) with every array an input, as ``jax.export`` sees it."""
  coords = _structure(np.arange(LENGTH), 1)[None]
  bundle, config = _bundle(coords, schedule="chromatic", schedule_k_neighbors=schedule_neighbors)
  assert bundle.wave.group_ids.shape[1] > 1, "the case needs several groups in a wave"
  encoded = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(3), config)
  decode = AutoregressiveDecode(
    model=model,
    state_iterator=VmapIterator(),
    wave_iterator=JaxScanIterator(),
    wave_carry=CarryShape(name="sequence", shape=(LENGTH,), dtype=jnp.int32),
    **({} if failed_check is None else {"failed_check": failed_check}),
  )
  stage_set = make_stage_set("arithmetic_mean", state_weights=bundle.conditioning.state_weights)
  arrays, static = eqx.partition((encoded, bundle), eqx.is_array)
  leaves, tree = jax.tree.flatten(arrays)

  def run(*values):  # noqa: ANN002, ANN202
    enc, traced_bundle = eqx.combine(jax.tree.unflatten(tree, values), static)
    out = decode(
      key=jax.random.PRNGKey(7), enc=enc, bundle=traced_bundle, config=config, stage_set=stage_set,
    )
    return out.sequence, out.logits

  return run, leaves


def _reloaded(run, leaves):  # noqa: ANN001, ANN202
  pytest.importorskip("flatbuffers", reason="jax.export serialisation needs flatbuffers")
  blob = jax_export.export(jax.jit(run))(*leaves).serialize()
  return [np.asarray(x) for x in jax_export.deserialize(blob).call(*leaves)]


def test_a_marking_decoder_has_no_host_callback(model: Aminx) -> None:
  run, leaves = _export_case(
    model, schedule_neighbors=MODEL_K, failed_check="mark_output_caller_must_check",
  )
  # Writing out the program is where a host callback is refused.
  assert jax_export.export(jax.jit(run))(*leaves).mlir_module()


def test_a_multi_group_wave_survives_export(model: Aminx) -> None:
  run, leaves = _export_case(
    model, schedule_neighbors=MODEL_K, failed_check="mark_output_caller_must_check",
  )
  want_run, _ = _export_case(model, schedule_neighbors=MODEL_K, failed_check="raise")
  want_sequence, want_logits = (np.asarray(x) for x in want_run(*leaves))
  sequence, logits = _reloaded(run, leaves)
  np.testing.assert_array_equal(sequence, want_sequence)
  np.testing.assert_allclose(logits, want_logits, rtol=0, atol=1e-5)
  assert (sequence >= 0).all()


def test_a_bad_wave_is_marked_after_reload(model: Aminx) -> None:
  run, leaves = _export_case(
    model, schedule_neighbors=1, failed_check="mark_output_caller_must_check",
  )
  sequence, logits = _reloaded(run, leaves)
  assert (sequence == INVALID_TOKEN).all()
  assert np.isnan(logits).all()


def test_the_default_still_raises_and_cannot_be_serialised(model: Aminx) -> None:
  bad, leaves = _export_case(model, schedule_neighbors=1)
  with pytest.raises(Exception, match="model neighbours"):
    jax.block_until_ready(jax.jit(bad)(*leaves))
  good, leaves = _export_case(model, schedule_neighbors=MODEL_K)
  with pytest.raises(NotImplementedError, match="host_callbacks"):
    jax_export.export(jax.jit(good))(*leaves).mlir_module()
  assert AutoregressiveConfig().failed_check == "raise"


def test_an_unknown_failed_check_value_is_refused(model: Aminx) -> None:
  with pytest.raises(ValueError, match="failed_check"):
    _export_case(model, schedule_neighbors=MODEL_K, failed_check="off")

