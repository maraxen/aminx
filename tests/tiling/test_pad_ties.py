"""A padded bundle gives the same result as the unpadded one, tied positions included."""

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
from aminx.tiling.pad import pad_bundle

LENGTH = 9
PADDED = 14
TIES = {
  "untied": np.arange(LENGTH),
  # Position 0 is in the first group, which padding used to join.
  "tied": np.array([0, 1, 0, 2, 3, 1, 4, 5, 0]),
}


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


def _bundle(tie: np.ndarray, weights, mode: str):  # noqa: ANN001, ANN202
  coords = np.random.default_rng(2).normal(scale=4.0, size=(2, LENGTH, 4, 3)).astype(np.float32)
  sequence = np.random.default_rng(9).integers(0, 20, LENGTH)
  return build_inference_bundle(
    coords=jnp.asarray(coords),
    mask=jnp.ones((2, LENGTH)),
    residue_index=jnp.broadcast_to(jnp.arange(LENGTH), (2, LENGTH)),
    chain_index=jnp.zeros((2, LENGTH), jnp.int32),
    state_weights=jnp.ones(2) / 2,
    tie_group_map=jnp.asarray(tie),
    tie_weights=weights,
    sequence=jnp.asarray(sequence) if mode == "conditional" else None,
    temperature=1e-4,
    mode="score_conditional" if mode == "conditional" else "sample_autoregressive",
  )


def _run(model: Aminx, bundle, config, mode: str, incremental: str = "off") -> np.ndarray:  # noqa: ANN001
  encoded = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(3), config)
  stage_set = make_stage_set("geometric_mean", state_weights=bundle.conditioning.state_weights)
  if mode == "conditional":
    decode = ConditionalDecode(model=model, state_iterator=VmapIterator())
    return np.asarray(
      decode(jax.random.PRNGKey(7), encoded, bundle, config, stage_set=stage_set),
    )[:LENGTH]
  decode = AutoregressiveDecode(
    model=model,
    state_iterator=VmapIterator(),
    wave_iterator=JaxScanIterator(),
    wave_carry=CarryShape(
      name="sequence", shape=(bundle.geometry.mask.shape[1],), dtype=jnp.int32,
    ),
    incremental=incremental,
  )
  out = decode(
    key=jax.random.PRNGKey(7), enc=encoded, bundle=bundle, config=config, stage_set=stage_set,
  )
  return np.concatenate(
    [np.asarray(out.sequence)[:, None], np.asarray(out.logits)], axis=1,
  )[:LENGTH]


@pytest.mark.parametrize("mode", ["autoregressive", "conditional"])
@pytest.mark.parametrize("combination", ["product", "weighted_mean"])
@pytest.mark.parametrize("ties", TIES)
def test_padded_equals_unpadded(model: Aminx, ties: str, combination: str, mode: str) -> None:
  weights = None
  if combination == "weighted_mean":
    weights = jnp.asarray(np.linspace(-1.0, 2.0, LENGTH), jnp.float32)
  bundle, config = _bundle(TIES[ties], weights, mode)
  padded = pad_bundle(bundle, PADDED)
  want = _run(model, bundle, config, mode)
  got = _run(model, padded, config, mode)
  np.testing.assert_allclose(got, want, rtol=0, atol=1e-5)
  if mode == "autoregressive":
    # The default decoder path, which may use the incremental cache.
    auto = _run(model, padded, config, mode, incremental="auto")
    np.testing.assert_allclose(auto, want, rtol=0, atol=1e-5)


def test_each_padding_position_is_its_own_group_of_weight_one() -> None:
  weights = jnp.full((LENGTH,), 0.5)
  padded = pad_bundle(_bundle(TIES["tied"], weights, "autoregressive")[0], PADDED)
  cond = padded.conditioning
  for row in np.asarray(cond.tie_group_map).reshape(-1, PADDED):
    ids = row[LENGTH:]
    assert len(set(ids.tolist())) == PADDED - LENGTH
    assert not set(ids.tolist()) & set(row[:LENGTH].tolist())
    assert ids.max() < PADDED
  np.testing.assert_array_equal(np.asarray(cond.tie_weights)[LENGTH:], 1.0)
