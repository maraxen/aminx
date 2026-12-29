"""A shorter state's padded positions are absent; an unresolved residue inside it is not.

Padding cannot be read from the mask, which is zero for both, so each state's length is
carried. Only the means over states and ties use it.
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.run.specs import SamplingSpecification, ScoringSpecification
from aminx.utils.reference_frame import unpadded_lengths
from tests.inference.test_gap_averaging import LENGTH, MEANS, ROUTES, _fused, model

__all__ = ["model"]  # the fixture

SHORT = 12
IDENTITY = np.tile(np.arange(LENGTH, dtype=np.int32), (2, 1))
LENGTHS = jnp.asarray([LENGTH, SHORT])
PDB = Path(__file__).resolve().parents[1] / "data" / "1ubq.pdb"


@pytest.mark.parametrize("strategy", MEANS)
@pytest.mark.parametrize("mode", ROUTES)
def test_a_padded_position_is_decided_by_the_longer_state(model, mode, strategy) -> None:  # noqa: ANN001
  alone = _fused(model, IDENTITY[:1], mode, strategy)
  got = _fused(model, IDENTITY, mode, strategy, state_lengths=LENGTHS)
  np.testing.assert_allclose(got[SHORT:], alone[SHORT:], rtol=0, atol=1e-5)
  assert not np.allclose(got[:SHORT], alone[:SHORT], rtol=0, atol=1e-4)
  assert not np.allclose(_fused(model, IDENTITY, mode, strategy)[SHORT:], alone[SHORT:], atol=1e-4)


@pytest.mark.parametrize("mode", ROUTES)
def test_product_all_states_and_equal_lengths_are_unchanged(model, mode) -> None:  # noqa: ANN001
  equal = jnp.asarray([SHORT, SHORT])
  for strategy, setting, lengths in (
    ("product", None, LENGTHS),
    ("geometric_mean", "all_states", LENGTHS),
    ("geometric_mean", None, equal),
    ("arithmetic_mean", None, equal),
  ):
    np.testing.assert_array_equal(
      _fused(model, IDENTITY, mode, strategy, setting, state_lengths=lengths),
      _fused(model, IDENTITY, mode, strategy, setting),
    )


def test_lengths_come_from_the_atoms_not_the_mask() -> None:
  atom_mask = np.zeros((2, 6, 37))
  atom_mask[0, :6, 0] = 1
  atom_mask[1, :4, 0] = 1
  atom_mask[1, 2] = 0
  atom_mask[1, 2, 3] = 1  # unresolved: no CA, but the residue has an atom
  np.testing.assert_array_equal(unpadded_lengths(atom_mask), [6, 4])
  assert unpadded_lengths(None) is None


def _short_pdb(tmp_path: Path) -> str:
  lines = [
    line for line in PDB.read_text().splitlines() if line.startswith("ATOM") and int(line[22:26]) <= 60
  ]
  path = tmp_path / "short.pdb"
  path.write_text("\n".join([*lines, "END", ""]))
  return str(path)


def test_score_treats_a_shorter_structures_padding_as_absent(tmp_path: Path) -> None:
  from aminx.host.runner import score  # noqa: PLC0415

  identity = np.tile(np.arange(100), (2, 1))
  explicit = identity.copy()
  explicit[1, 60:] = -1
  common = {
    "inputs": [str(PDB), _short_pdb(tmp_path)],
    "sequences_to_score": ["A" * 76],
    "checkpoint_id": "proteinmpnn_v_48_020",
    "max_length": 100,
    "batch_size": 2,
    "random_seed": 0,
    "multi_state_strategy": "arithmetic_mean",
    "return_logits": True,
  }
  got = {
    name: np.asarray(score(ScoringSpecification(state_position_map=spm, **common))["logits"])
    for name, spm in (("identity", identity), ("explicit", explicit))
  }
  # Past residue 76 both structures are padding, which is left as it is under the identity map.
  np.testing.assert_allclose(
    got["identity"][..., :76, :], got["explicit"][..., :76, :], rtol=0, atol=1e-4,
  )


class _Captured(Exception):
  pass


def test_fused_sampling_carries_the_state_lengths(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
  from aminx.sampling import multistate_poe  # noqa: PLC0415

  def _capture(**kwargs):  # noqa: ANN003, ANN202
    raise _Captured(kwargs["state_lengths"])

  monkeypatch.setattr(multistate_poe, "build_inference_bundle", _capture)
  spec = SamplingSpecification(
    inputs=[str(PDB), _short_pdb(tmp_path)],
    checkpoint_id="proteinmpnn_v_48_020",
    max_length=100,
    batch_size=2,
    multi_state_strategy="geometric_mean",
  )
  with pytest.raises(_Captured) as caught:
    multistate_poe.sample_multistate_poe_bead(spec, jax.random.PRNGKey(0), 1)
  np.testing.assert_array_equal(caught.value.args[0], [76, 60])
