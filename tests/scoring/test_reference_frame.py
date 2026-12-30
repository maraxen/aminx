"""Scores and integer ties follow the reference numbering, whichever state is first.

``state_position_map[s, i]`` is where state ``s`` keeps reference position ``i``. The first
state need not be the reference, so its own mask does not say which reference positions hold
a residue.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.model import Aminx
from aminx.run.specs import SamplingSpecification
from aminx.scoring.score import make_score_fn
from aminx.utils.autoregression import resolve_tie_groups

LENGTH = 16
N_RESIDUES = 12
DATA = __file__.rsplit("/tests/", 1)[0] + "/tests/data"


def _model(k_neighbors: int = 4) -> Aminx:
  net = Aminx(
    node_features=32,
    edge_features=32,
    hidden_features=32,
    num_encoder_layers=1,
    num_decoder_layers=2,
    k_neighbors=k_neighbors,
    dropout_rate=0.0,
    key=jax.random.PRNGKey(0),
  )
  return eqx.tree_inference(net, value=True)


def _states(first_order: np.ndarray):  # noqa: ANN202
  """Two structures of 12 residues; the first stored in ``first_order``, the second in place."""
  rng = np.random.default_rng(1)
  coords, masks, numbers_, maps = [], [], [], []
  for order in (first_order, np.arange(LENGTH)):
    backbone = rng.normal(scale=4.0, size=(LENGTH, 4, 3)).astype(np.float32)
    mask = (order < N_RESIDUES).astype(np.float32)
    where = {int(residue): j for j, residue in enumerate(order)}
    coords.append(backbone[order] * mask[:, None, None])
    masks.append(mask)
    numbers_.append(order.astype(np.int32))
    maps.append(np.array([where[i] if i < N_RESIDUES else -1 for i in range(LENGTH)], np.int32))
  return tuple(jnp.asarray(np.stack(x)) for x in (coords, masks, numbers_, maps))


def test_the_score_does_not_depend_on_how_the_first_state_is_stored() -> None:
  score = make_score_fn(_model())
  sequence = jax.nn.one_hot(np.random.default_rng(9).integers(0, 20, LENGTH), 21)
  results = []
  # Four leading padding slots: the first state's own mask is then wrong at both ends.
  for order in (np.arange(LENGTH), np.roll(np.arange(LENGTH), 4)):
    coords, mask, residue_index, spm = _states(order)
    nll, _, _ = score(
      jax.random.PRNGKey(7),
      sequence,
      coords,
      mask,
      residue_index,
      jnp.zeros((2, LENGTH), jnp.int32),
      state_position_map=spm,
      state_weights=jnp.ones(2) / 2,
      multi_state_strategy="geometric_mean",
    )
    results.append(float(nll))
  assert results[1] == pytest.approx(results[0], abs=1e-5)


def _protein(order: np.ndarray) -> tuple[SimpleNamespace, jax.Array]:
  _, mask, residue_index, spm = _states(order)
  chain = jnp.zeros((2, LENGTH), jnp.int32)
  protein = SimpleNamespace(
    chain_index=chain, residue_index=residue_index, mask=mask, pdb_residue_index=None
  )
  return protein, spm


def test_integer_ties_are_reference_positions_when_the_first_state_is_shifted() -> None:
  protein, spm = _protein(np.roll(np.arange(LENGTH), 4))
  spec = SimpleNamespace(tied_positions=[(0, 1), (8, 9)])
  ties = np.asarray(resolve_tie_groups(spec, protein, state_position_map=spm))
  assert ties[0] == ties[1]
  assert ties[8] == ties[9]


def test_an_integer_tie_on_a_position_no_state_has_is_refused() -> None:
  protein, spm = _protein(np.roll(np.arange(LENGTH), 4))
  spec = SimpleNamespace(tied_positions=[(0, 14)])
  with pytest.raises(ValueError, match="14.*no state has"):
    resolve_tie_groups(spec, protein, state_position_map=spm)


def test_labelled_ties_are_refused_when_the_first_state_is_not_the_reference() -> None:
  protein, spm = _protein(np.roll(np.arange(LENGTH), 4))
  spec = SimpleNamespace(tied_positions=[[(0, 1), (0, 2)]])
  with pytest.raises(ValueError, match="reference positions as integers"):
    resolve_tie_groups(spec, protein, state_position_map=spm)


def test_labelled_ties_use_the_first_state_when_it_is_the_reference() -> None:
  protein, spm = _protein(np.arange(LENGTH))
  spec = SimpleNamespace(tied_positions=[[(0, 1), (0, 2)]])
  ties = np.asarray(resolve_tie_groups(spec, protein, state_position_map=spm))
  assert ties[1] == ties[2]
  with pytest.raises(ValueError, match="matches no residue"):
    resolve_tie_groups(
      SimpleNamespace(tied_positions=[[(0, 1), (0, 99)]]), protein, state_position_map=spm,
    )


def test_the_fused_sampler_ties_reference_positions() -> None:
  import aminx.sampling.multistate_poe as poe  # noqa: PLC0415

  inputs = [f"{DATA}/1ubq.pdb", f"{DATA}/1mbn.pdb"]
  length = 160
  second = np.arange(length, dtype=np.int32)
  # The first structure sits four places later in its own storage than in the reference.
  first = np.where(second < 72, second + 4, -1).astype(np.int32)
  spec = SamplingSpecification(
    inputs=inputs,
    batch_size=2,
    max_length=length,
    temperature=0.1,
    state_position_map=np.stack([first, second]),
    tied_positions=[(0, 120)],
  )
  seen = []

  def capture(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
    seen.append(np.asarray(kwargs["tie_group_map"]))
    raise StopIteration

  with (
    patch("aminx.host.prep.load_model", return_value=_model(8)),
    patch.object(poe, "build_inference_bundle", capture),
    pytest.raises(StopIteration),
  ):
    poe.sample_multistate_poe_bead(spec, jax.random.PRNGKey(5), 1)
  assert seen[0].reshape(-1)[0] == seen[0].reshape(-1)[120]
