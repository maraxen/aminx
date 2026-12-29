"""States stored in another residue order give the same result through their position map.

``state_position_map[s, i]`` is the index, in state ``s``'s own order, of reference position
``i``. The sequence and visibility mask are in reference indices and each state's neighbour
indices are its own, so both must be carried into the state's order before decoding.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export as jax_export
from xtrax.tiling import CarryShape, JaxScanIterator, VmapIterator

from aminx.inference.bundle_builder import build_inference_bundle
from aminx.inference.decode._kernel import _ar_mask_to_states
from aminx.inference.decode.autoregressive import AutoregressiveDecode
from aminx.inference.decode.conditional import ConditionalDecode
from aminx.inference.decode.unfused import decode_states_unfused
from aminx.inference.encode import make_encode_fn
from aminx.inference.logits import make_stage_set
from aminx.model import Aminx
from aminx.sampling import mbr_consensus

LENGTH = 16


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


def _backbone(seed: int) -> np.ndarray:
  return np.random.default_rng(seed).normal(scale=4.0, size=(LENGTH, 4, 3)).astype(np.float32)


def _state(seed: int, reference: list[int], order: np.ndarray):  # noqa: ANN202
  """Lay one structure out as a state.

  ``reference[i]`` is the residue of the structure at reference position ``i`` (-1 for none);
  residues ``0 .. n-1`` are present, and ``order[j]`` is the residue stored at index ``j``
  (indices of ``n`` or more are padding).
  """
  coords = _backbone(seed)[order]
  n_residues = max(max(reference) + 1, 0)
  mask = (order < n_residues).astype(np.float32)
  where = {int(residue): j for j, residue in enumerate(order)}
  spm = np.array([where[r] if r >= 0 else -1 for r in reference], np.int32)
  return coords, mask, order.astype(np.int32), spm


def _run(model: Aminx, states: list, mode: str) -> np.ndarray:
  coords, mask, residue_index, spm = (np.stack(x) for x in zip(*states, strict=True))
  n_states = coords.shape[0]
  sequence = np.random.default_rng(9).integers(0, 20, LENGTH)
  bundle, config = build_inference_bundle(
    coords=jnp.asarray(coords),
    mask=jnp.asarray(mask),
    residue_index=jnp.asarray(residue_index),
    chain_index=jnp.zeros((n_states, LENGTH), jnp.int32),
    state_weights=jnp.ones(n_states) / n_states,
    state_position_map=jnp.asarray(spm),
    sequence=jnp.asarray(sequence) if mode == "conditional" else None,
    mode="score_conditional" if mode == "conditional" else "sample_autoregressive",
  )
  encoded = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(3), config)
  stage_set = make_stage_set("geometric_mean", state_weights=bundle.conditioning.state_weights)
  if mode == "conditional":
    decode = ConditionalDecode(model=model, state_iterator=VmapIterator())
    out = decode(jax.random.PRNGKey(7), encoded, bundle, config, stage_set=stage_set)
    return np.asarray(out)
  decode = AutoregressiveDecode(
    model=model,
    state_iterator=VmapIterator(),
    wave_iterator=JaxScanIterator(),
    wave_carry=CarryShape(name="sequence", shape=(LENGTH,), dtype=jnp.int32),
    incremental="auto",
  )
  out = decode(
    key=jax.random.PRNGKey(7), enc=encoded, bundle=bundle, config=config, stage_set=stage_set,
  )
  return np.concatenate([np.asarray(out.sequence)[:, None], np.asarray(out.logits)], axis=1)


FULL = list(range(LENGTH))
# Reference position 15 has no residue in state A, so a state may carry one extra residue.
SHORT_REFERENCE = [*range(LENGTH - 1), -1]
CASES = {
  "same length": (FULL, FULL),
  # The second state holds 13 residues; its storage ends in three padding slots.
  "shorter state": (FULL, [0, 1, 2, -1, 3, 4, 5, 6, -1, 7, 8, 9, 10, 11, -1, 12]),
  # The second state holds one residue (number 7) that no reference position refers to.
  "extra residue": (SHORT_REFERENCE, [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, -1]),
}


@pytest.mark.parametrize("mode", ["autoregressive", "conditional"])
@pytest.mark.parametrize("case", CASES)
def test_storage_order_of_a_state_does_not_change_the_result(
  model: Aminx, case: str, mode: str,
) -> None:
  reference_a, reference_b = CASES[case]
  state_a = _state(1, reference_a, np.arange(LENGTH))
  natural = _state(2, reference_b, np.arange(LENGTH))
  shuffled = _state(2, reference_b, np.random.default_rng(4).permutation(LENGTH))
  want = _run(model, [state_a, natural], mode)
  got = _run(model, [state_a, shuffled], mode)
  np.testing.assert_allclose(got, want, rtol=0, atol=1e-5)


@pytest.mark.parametrize("case", CASES)
def test_reranking_scores_each_state_in_its_own_residue_order(
  model: Aminx, case: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
  reference_a, reference_b = CASES[case]
  state_a = _state(1, reference_a, np.arange(LENGTH))
  candidates = jnp.asarray(np.random.default_rng(6).integers(0, 20, (4, LENGTH)), jnp.int32)
  seen: list = []
  original = mbr_consensus.select_mbr_candidates

  def capture(scores, sequences, *, top_k=1):  # noqa: ANN001, ANN202
    seen.append(np.asarray(scores))
    return original(scores, sequences, top_k=top_k)

  monkeypatch.setattr(mbr_consensus, "select_mbr_candidates", capture)
  for order in (np.arange(LENGTH), np.random.default_rng(4).permutation(LENGTH)):
    coords, mask, residue_index, spm = (
      np.stack(x) for x in zip(state_a, _state(2, reference_b, order), strict=True)
    )
    bundle, config = build_inference_bundle(
      coords=jnp.asarray(coords),
      mask=jnp.asarray(mask),
      residue_index=jnp.asarray(residue_index),
      chain_index=jnp.zeros((2, LENGTH), jnp.int32),
      state_weights=jnp.ones(2) / 2,
      state_position_map=jnp.asarray(spm),
      mode="score_conditional",
    )
    mbr_consensus.mbr_rerank(model, bundle, candidates, jax.random.PRNGKey(0), config=config)
  np.testing.assert_allclose(seen[1], seen[0], rtol=0, atol=1e-5)


def _forced(model: Aminx, order: np.ndarray, failed_check: str):  # noqa: ANN202
  """``incremental="force"`` on two states, the second stored in ``order``."""
  states = [_state(1, FULL, np.arange(LENGTH)), _state(2, FULL, order)]
  return _decoder(model, states, "force", failed_check)


def _decoder(  # noqa: ANN202
  model: Aminx,
  states: list,
  incremental: str,
  failed_check: str = "raise",
  strategy: str = "geometric_mean",
):
  """A sampling decode of ``states`` as a function of the position map, and that map."""
  coords, mask, residue_index, spm = (np.stack(x) for x in zip(*states, strict=True))
  bundle, config = build_inference_bundle(
    coords=jnp.asarray(coords),
    mask=jnp.asarray(mask),
    residue_index=jnp.asarray(residue_index),
    chain_index=jnp.zeros((2, LENGTH), jnp.int32),
    state_weights=jnp.ones(2) / 2,
    state_position_map=jnp.asarray(spm),
    mode="sample_autoregressive",
  )
  encoded = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(3), config)
  stage_set = make_stage_set(strategy, state_weights=bundle.conditioning.state_weights)
  decode = AutoregressiveDecode(
    model=model,
    state_iterator=VmapIterator(),
    wave_iterator=JaxScanIterator(),
    wave_carry=CarryShape(name="sequence", shape=(LENGTH,), dtype=jnp.int32),
    incremental=incremental,
    failed_check=failed_check,
  )

  def run(position_map: jax.Array):  # noqa: ANN202
    traced = eqx.tree_at(lambda b: b.conditioning.state_position_map, bundle, position_map)
    return decode(
      key=jax.random.PRNGKey(7), enc=encoded, bundle=traced, config=config, stage_set=stage_set,
    )

  return run, bundle.conditioning.state_position_map


@pytest.mark.parametrize("failed_check", ["raise", "mark_output_caller_must_check"])
def test_force_refuses_a_concrete_reordered_state(model: Aminx, failed_check: str) -> None:
  run, position_map = _forced(model, np.arange(LENGTH)[::-1].copy(), failed_check)
  with pytest.raises(ValueError, match="neither renumbers nor drops"):
    run(position_map)


def test_force_refuses_a_traced_reordered_state(model: Aminx) -> None:
  run, position_map = _forced(model, np.arange(LENGTH)[::-1].copy(), "raise")
  with pytest.raises(Exception, match="neither renumbers nor drops"):
    jax.block_until_ready(jax.jit(run)(position_map))
  marking, position_map = _forced(
    model, np.arange(LENGTH)[::-1].copy(), "mark_output_caller_must_check",
  )
  out = jax.jit(marking)(position_map)
  assert (np.asarray(out.sequence) == -128).all()
  assert np.isnan(np.asarray(out.logits)).all()


def test_force_still_runs_states_in_one_order(model: Aminx) -> None:
  run, position_map = _forced(model, np.arange(LENGTH), "raise")
  for out in (run(position_map), jax.jit(run)(position_map)):
    assert (np.asarray(out.sequence) >= 0).all()
    assert np.isfinite(np.asarray(out.logits)).all()


def _short_second_state() -> list:
  """Two different structures in one order; the second ends four residues early (padding)."""
  identity = np.arange(LENGTH, dtype=np.int32)
  short = (identity < LENGTH - 4).astype(np.float32)
  padded_map = np.where(short > 0, identity, -1).astype(np.int32)
  return [
    (_backbone(1), np.ones(LENGTH, np.float32), identity, identity),
    (_backbone(2) * short[:, None, None], short, identity, padded_map),
  ]


@pytest.mark.parametrize("strategy", ["geometric_mean", "product"])
@pytest.mark.parametrize("traced", [False, True])
def test_force_accepts_a_map_that_only_marks_padding(
  model: Aminx, traced: bool, strategy: str,
) -> None:
  forced, position_map = _decoder(model, _short_second_state(), "force", strategy=strategy)
  full, _ = _decoder(model, _short_second_state(), "off", strategy=strategy)
  want = full(position_map)
  got = jax.jit(forced)(position_map) if traced else forced(position_map)
  np.testing.assert_array_equal(np.asarray(got.sequence), np.asarray(want.sequence))
  np.testing.assert_allclose(np.asarray(got.logits), np.asarray(want.logits), rtol=0, atol=1e-5)


def test_force_refuses_a_map_that_drops_a_present_residue(model: Aminx) -> None:
  states = _short_second_state()
  states[1][3][2] = -1  # residue 2 of the second state exists, so this is not padding
  run, position_map = _decoder(model, states, "force")
  with pytest.raises(ValueError, match="neither renumbers nor drops"):
    run(position_map)
  with pytest.raises(Exception, match="neither renumbers nor drops"):
    jax.block_until_ready(jax.jit(run)(position_map))


def test_a_closed_over_identity_map_serialises_under_force(model: Aminx) -> None:
  pytest.importorskip("flatbuffers", reason="jax.export serialisation needs flatbuffers")
  run, position_map = _forced(model, np.arange(LENGTH), "raise")
  blob = jax_export.export(jax.jit(lambda shift: run(position_map).logits + shift))(
    jnp.float32(0.0),
  ).serialize()
  got = jax_export.deserialize(blob).call(jnp.float32(0.0))
  np.testing.assert_allclose(np.asarray(got), np.asarray(run(position_map).logits), atol=1e-5)


UNALIGNED = [5, 9]


def _gapped_bundle(second_coords: np.ndarray, sequence: np.ndarray):  # noqa: ANN202
  """Two states in one order; the second is aligned everywhere but ``UNALIGNED``."""
  spm = np.tile(np.arange(LENGTH, dtype=np.int32), (2, 1))
  spm[1, UNALIGNED] = -1
  return build_inference_bundle(
    coords=jnp.asarray(np.stack([_backbone(1), second_coords])),
    mask=jnp.ones((2, LENGTH), jnp.float32),
    residue_index=jnp.tile(jnp.arange(LENGTH, dtype=jnp.int32), (2, 1)),
    chain_index=jnp.zeros((2, LENGTH), jnp.int32),
    state_weights=jnp.ones(2) / 2,
    state_position_map=jnp.asarray(spm),
    sequence=jnp.asarray(sequence),
    mode="score_conditional",
  )


def _per_state_logits(model: Aminx, second_coords: np.ndarray, sequence: np.ndarray) -> np.ndarray:
  bundle, config = _gapped_bundle(second_coords, sequence)
  encoded = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(3), config)
  return np.asarray(
    decode_states_unfused(
      model=model,
      encodings=encoded,
      sequence_oh=bundle.conditioning.sequence_oh,
      ar_mask=bundle.conditioning.ar_mask,
      key=jax.random.PRNGKey(7),
      config=config,
      state_iterator=VmapIterator(),
      state_position_map=bundle.conditioning.state_position_map,
    ),
  )


def test_an_unaligned_residue_gives_its_backbone_and_no_sequence(model: Aminx) -> None:
  sequence = np.random.default_rng(9).integers(0, 20, LENGTH)
  other = sequence.copy()
  other[UNALIGNED] = (other[UNALIGNED] + 7) % 20
  logits = _per_state_logits(model, _backbone(2), sequence)
  retyped = _per_state_logits(model, _backbone(2), other)
  # The state that has no alignment there never reads those tokens; the other state does.
  np.testing.assert_array_equal(retyped[1], logits[1])
  assert not np.allclose(retyped[0], logits[0], rtol=0, atol=1e-4)

  moved = _backbone(2)
  moved[UNALIGNED] += 1.5
  aligned = [i for i in range(LENGTH) if i not in UNALIGNED]
  assert not np.allclose(
    _per_state_logits(model, moved, sequence)[1, aligned], logits[1, aligned], rtol=0, atol=1e-4,
  )


def test_sampling_does_not_read_a_token_no_state_is_aligned_to(model: Aminx) -> None:
  spm = np.arange(LENGTH, dtype=np.int32)[None]
  spm[0, UNALIGNED] = -1
  outputs = []
  for shift in (0, 7):
    tokens = np.random.default_rng(9).integers(0, 20, LENGTH)
    tokens[UNALIGNED] = (tokens[UNALIGNED] + shift) % 20
    fixed = np.zeros(LENGTH, np.float32)
    fixed[[2, *UNALIGNED]] = 1.0
    bundle, config = build_inference_bundle(
      coords=jnp.asarray(_backbone(2)[None]),
      mask=jnp.ones((1, LENGTH), jnp.float32),
      residue_index=jnp.arange(LENGTH, dtype=jnp.int32)[None],
      chain_index=jnp.zeros((1, LENGTH), jnp.int32),
      state_position_map=jnp.asarray(spm),
      fixed_mask=jnp.asarray(fixed),
      fixed_tokens=jnp.asarray(tokens, jnp.int32),
      mode="sample_autoregressive",
    )
    encoded = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(3), config)
    decode = AutoregressiveDecode(
      model=model,
      state_iterator=VmapIterator(),
      wave_iterator=JaxScanIterator(),
      wave_carry=CarryShape(name="sequence", shape=(LENGTH,), dtype=jnp.int32),
    )
    outputs.append(
      decode(
        key=jax.random.PRNGKey(7), enc=encoded, bundle=bundle, config=config,
        stage_set=make_stage_set("geometric_mean", state_weights=bundle.conditioning.state_weights),
      ),
    )
  aligned = [i for i in range(LENGTH) if i not in UNALIGNED]
  np.testing.assert_array_equal(
    np.asarray(outputs[1].sequence)[aligned], np.asarray(outputs[0].sequence)[aligned],
  )
  np.testing.assert_array_equal(np.asarray(outputs[1].logits), np.asarray(outputs[0].logits))


@pytest.mark.parametrize("mode", ["autoregressive", "conditional"])
def test_a_map_that_only_drops_padding_changes_nothing(model: Aminx, mode: str) -> None:
  n_residues = 12
  identity = np.arange(LENGTH, dtype=np.int32)
  dropped = np.where(identity < n_residues, identity, -1).astype(np.int32)
  mask = (identity < n_residues).astype(np.float32)
  results = []
  for second_map in (identity, dropped):
    states = [
      (_backbone(1) * mask[:, None, None], mask, identity, identity),
      (_backbone(2) * mask[:, None, None], mask, identity, second_map),
    ]
    results.append(_run(model, states, mode))
  np.testing.assert_allclose(results[1][:n_residues], results[0][:n_residues], rtol=0, atol=1e-5)


def test_nothing_sees_or_is_seen_by_a_residue_without_a_reference_position() -> None:
  spm = np.arange(LENGTH, dtype=np.int32)[None]
  spm[0, UNALIGNED] = -1
  everything = jnp.ones((1, LENGTH, LENGTH), jnp.int8)
  native = np.asarray(_ar_mask_to_states(everything, jnp.asarray(spm)))[0]
  expected = np.ones((LENGTH, LENGTH), np.int8)
  expected[UNALIGNED, :] = 0
  expected[:, UNALIGNED] = 0
  np.testing.assert_array_equal(native, expected)

