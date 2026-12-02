# ruff: noqa: S101
"""Spec §9 error table: overlapping tied groups must raise, not double-decode.

Upstream ``potts_mpnn_utils.py:1606-1614`` builds its tied groups by iterating
the listing and decoding each group once. A position appearing in two groups is
therefore decoded twice, and the second pass silently overwrites the first --
there is no error, just a wrong sequence. The spec's §9 row makes that a
``ValueError`` in aminx.

``build_tie_groups_np`` (``sample_host.py:223-226``) raises it, and the driver's
``_featurize_one`` converts ``spec.tied_positions`` into ``tied_positions_dict``
for ``tied_featurize_port``, so overlapping groups supplied via
``SamplingSpecification.tied_positions`` surface ``ValueError`` through ``sample()``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import equinox as eqx
import jax
import numpy as np
import pytest

from aminx.families.potts_mpnn.driver import PottsMPNNDriver
from aminx.families.potts_mpnn.model import PottsMPNN
from aminx.families.potts_mpnn.sample_host import build_tie_groups_np
from aminx.host.family_driver import FAMILY_DRIVERS
from aminx.host.runner import sample
from aminx.run.options import PottsMPNNOptions
from aminx.run.specs import SamplingSpecification


def _write_pdb(path: Path, chains: dict[str, int]) -> None:
  lines: list[str] = []
  serial = 1
  for letter, length in chains.items():
    for resseq in range(1, length + 1):
      for offset, atom in enumerate(("N", "CA", "C", "O")):
        x = float(resseq * 3 + offset)
        y = float(ord(letter))
        z = float(offset)
        lines.append(
          f"{'ATOM':<6.6}{serial:5d} {atom:>4.4}{' ':1.1}{'ALA':>3.3} {letter:1.1}"
          f"{resseq:4d}{' ':1.1}   {x:8.3f}{y:8.3f}{z:8.3f}",
        )
        serial += 1
  lines.append("END")
  path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def registered_potts() -> Iterator[PottsMPNNDriver]:
  previous = FAMILY_DRIVERS.get("pottsmpnn")
  driver = PottsMPNNDriver()
  FAMILY_DRIVERS.register("pottsmpnn")(driver)
  yield driver
  if previous is None:
    FAMILY_DRIVERS.discard("pottsmpnn")
  else:
    FAMILY_DRIVERS.register("pottsmpnn")(previous)


def test_tied_overlap_raises() -> None:
  """A position in two groups raises rather than being decoded twice.

  Both halves of the guard are checked, because they are different mistakes:
  a position shared BETWEEN groups (upstream's silent double-decode) and a
  position repeated WITHIN one group (a group that decodes itself twice).
  """
  with pytest.raises(ValueError, match="overlapping tied groups"):
    build_tie_groups_np(((0, 1), (1, 2)), 3, 3)

  with pytest.raises(ValueError, match="overlapping tied groups"):
    build_tie_groups_np(((0, 0),), 3, 3)

  # The control: the same shape without the overlap must build fine, so the
  # assertions above are about the overlap and not about the call failing for
  # some unrelated reason (a bad l_total, an empty group, a dtype).
  table = build_tie_groups_np(((0, 1), (2,)), 3, 3)
  assert table.shape[0] == 3
  assert set(table[0, :2].tolist()) == {0, 1}


def test_tied_overlap_raises_from_spec(
  registered_potts: PottsMPNNDriver,
  tmp_path: Path,
) -> None:
  """Overlapping ``spec.tied_positions`` raises ``ValueError`` through ``sample()``.

  Checks both between-group overlap (including across chains) and within-group
  duplicate indices, plus a disjoint control that succeeds and ties tokens.
  """
  del registered_potts
  pdb = tmp_path / "two_chain.pdb"
  _write_pdb(pdb, {"A": 2, "B": 2})
  model_path = tmp_path / "tiny.eqx"
  eqx.tree_serialise_leaves(model_path, PottsMPNN(key=jax.random.PRNGKey(0)))

  def _run(tied_positions: list[tuple[int, int]]) -> np.ndarray:
    spec = SamplingSpecification(
      inputs=str(pdb),
      model_family="pottsmpnn",
      checkpoint_id="pottsmpnn_vanilla_20",
      model_local_path=model_path,
      num_samples=1,
      samples_chunk_size=1,
      return_logits=False,
      random_seed=0,
      tied_positions=tied_positions,
      potts_mpnn=PottsMPNNOptions(optimization_mode="none"),
    )
    return np.asarray(sample(spec)["structures"]["0"]["arrays"]["sequence"])

  # Between-group overlap (across chains A:2 / global 1 and B:1 / global 2).
  with pytest.raises(ValueError, match="overlapping tied groups"):
    _run([(0, 1), (1, 2)])

  # Within-group duplicate.
  with pytest.raises(ValueError, match="overlapping tied groups"):
    _run([(0, 0)])

  # Control: disjoint cross-chain tie succeeds and ties the two positions.
  seq = _run([(0, 2)])
  assert seq.shape == (1, 4)
  assert int(seq[0, 0]) == int(seq[0, 2])
