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
from xtrax.tiling import CarryShape, JaxScanIterator, VmapIterator

from aminx.inference.bundle_builder import build_inference_bundle
from aminx.inference.decode.autoregressive import AutoregressiveDecode
from aminx.inference.decode.conditional import ConditionalDecode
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

