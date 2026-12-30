"""A supplied wave reaches the fused multi-state sampler; campaigns refuse what they cannot carry."""

from __future__ import annotations

from unittest.mock import patch

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.host.campaign import plan_campaign_manifest
from aminx.host.prep import prep_protein_stream_and_model
from aminx.inference.schedule_selector import build_wave_schedule
from aminx.model import Aminx
from aminx.run.spec_json import SpecJSONEncodeError
from aminx.run.specs import SamplingSpecification
from aminx.sampling.multistate_poe import sample_multistate_poe_bead
from aminx.types.bundles import WaveScheduleBundle

DATA = __file__.rsplit("/tests/", 1)[0] + "/tests/data"
INPUTS = [f"{DATA}/1ubq.pdb", f"{DATA}/1mbn.pdb"]
MAX_LENGTH = 160


def _model() -> Aminx:
  model = Aminx(
    node_features=32,
    edge_features=32,
    hidden_features=32,
    num_encoder_layers=1,
    num_decoder_layers=2,
    k_neighbors=8,
    dropout_rate=0.0,
    key=jax.random.PRNGKey(11),
  )
  return eqx.tree_inference(model, value=True)


def _spec(**kwargs) -> SamplingSpecification:  # noqa: ANN003
  return SamplingSpecification(
    inputs=INPUTS, batch_size=2, max_length=MAX_LENGTH, temperature=0.1, **kwargs,
  )


def test_the_fused_sampler_decodes_in_the_supplied_waves() -> None:
  model = _model()
  with patch("aminx.host.prep.load_model", return_value=model):
    batch = next(iter(prep_protein_stream_and_model(_spec())[0]))
    length = batch.coordinates.shape[1]
    tie = jnp.arange(length)
    waved = build_wave_schedule(
      "chromatic",
      tie_group_map=tie,
      coords=batch.coordinates[..., :4, :],
      mask=batch.mask,
      k_neighbors=8,
    )
    assert waved.group_ids.shape[1] > 1, "the schedule must pack several positions in a wave"
    positions = np.asarray(waved.group_positions)[:, :, 0]
    order = positions[np.asarray(waved.group_valid)]
    single = WaveScheduleBundle.from_decoding_order(jnp.asarray(order), tie)

    key = jax.random.PRNGKey(5)
    seq_waved, logits_waved = sample_multistate_poe_bead(_spec(wave=waved), key, 2)
    seq_single, logits_single = sample_multistate_poe_bead(_spec(wave=single), key, 2)
    reverse = WaveScheduleBundle.from_decoding_order(jnp.asarray(order[::-1].copy()), tie)
    _, logits_reverse = sample_multistate_poe_bead(_spec(wave=reverse), key, 2)

  np.testing.assert_array_equal(seq_waved, seq_single)
  np.testing.assert_allclose(logits_waved, logits_single, rtol=0, atol=1e-5)
  # The setting is read: another order conditions each position on other residues.
  assert not np.allclose(logits_waved, logits_reverse, rtol=0, atol=1e-4)


def test_a_campaign_cannot_drop_a_wave(tmp_path) -> None:  # noqa: ANN001
  with pytest.raises(SpecJSONEncodeError, match="wave"):
    plan_campaign_manifest(
      base_spec=_spec(wave=WaveScheduleBundle.empty(MAX_LENGTH)),
      campaign_id="c",
      output_root=tmp_path / "out",
      designs_per_library_type=1,
      samples_chunk_size=1,
    )


def _last_first(key, num_residues, tie_group_map=None, num_groups=None):  # noqa: ANN001, ANN202, ARG001
  return jnp.arange(num_residues - 1, -1, -1), key


@pytest.mark.parametrize("tied", [False, True])
def test_the_fused_sampler_uses_the_callers_order(tied: bool) -> None:
  model = _model()
  seen = []

  def order_fn(key, num_residues, tie_group_map=None, num_groups=None):  # noqa: ANN001, ANN202
    seen.append((tie_group_map is not None, num_groups))
    return _last_first(key, num_residues)

  with patch("aminx.host.prep.load_model", return_value=model):
    batch = next(iter(prep_protein_stream_and_model(_spec())[0]))
    length = batch.coordinates.shape[1]
    tie = np.arange(length)
    if tied:
      tie[1] = 0
      tie = np.unique(tie, return_inverse=True)[1]
    kwargs = {"tie_group_map": jnp.asarray(tie, jnp.int32)} if tied else {}
    key = jax.random.PRNGKey(5)
    _, logits_default = sample_multistate_poe_bead(_spec(**kwargs), key, 2)
    seq, logits = sample_multistate_poe_bead(
      _spec(decoding_order_fn=order_fn, **kwargs), key, 2,
    )
    reverse = WaveScheduleBundle.from_decoding_order(
      jnp.arange(length - 1, -1, -1), jnp.asarray(tie, jnp.int32),
    )
    seq_wave, logits_wave = sample_multistate_poe_bead(_spec(wave=reverse, **kwargs), key, 2)
    with pytest.raises(ValueError, match="both set the decoding order"):
      sample_multistate_poe_bead(_spec(wave=reverse, decoding_order_fn=order_fn), key, 2)

  assert seen
  assert set(seen) == {(tied, int(tie.max()) + 1 if tied else None)}
  assert not np.allclose(logits, logits_default, rtol=0, atol=1e-4)
  np.testing.assert_array_equal(seq, seq_wave)
  np.testing.assert_allclose(logits, logits_wave, rtol=0, atol=1e-5)

