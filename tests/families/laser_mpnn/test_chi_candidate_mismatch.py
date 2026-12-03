# ruff: noqa: S101, SLF001
"""Spec §5.4a(ii) (#2460): a candidate residue is not scored with native's side chain.

``_chi_for_candidate`` (``driver.py:303``) enforces the whole-row NaN rule when
a candidate AA mismatches the native AA, stopping ``score:nll`` from handing a
mutated position the rotamer that belonged to the residue it replaced.

Per the amended spec rule (#2460), any letter mismatch (including same-mask
substitutions such as ``K->R``) yields an all-NaN chi row because a mutated
candidate must not be scored with native's rotamer; unchanged positions keep
the featurizer's chi, including its NaN slots.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("prody", reason="needs the laser extra")

from aminx.families.laser_mpnn.driver import _chi_for_candidate
from aminx.families.laser_mpnn.featurize import LASER_ALPHABET, featurize

_A = LASER_ALPHABET.index("A")
_R = LASER_ALPHABET.index("R")
_G = LASER_ALPHABET.index("G")
_K = LASER_ALPHABET.index("K")

# Four real chi angles, distinct so a wrongly-kept row is identifiable by value
# rather than merely by being non-NaN.
_CHI = (41.0, 52.0, 63.0, 74.0)


def _atom(serial: int, name: str, resname: str, resseq: int, x: float) -> str:
  return (
    f"ATOM  {serial:5d} {name:>4} {resname:>3} A"
    f"{resseq:4d}    {x:8.3f}{0.0:8.3f}{0.0:8.3f}{1.00:6.2f}{0.0:6.2f}           C"
  )


@pytest.fixture
def features(tmp_path: Path):  # noqa: ANN201
  """Four backbone-only residues, with chi filled in by hand.

  Backbone-only means the featurizer finds no side chain and every chi is NaN,
  so the chi array below is set explicitly rather than depending on how prody
  reconstructs rotamers -- the test is about the candidate rule, not about
  featurization.
  """
  lines: list[str] = []
  serial = 1
  for index, resname in enumerate(("ALA", "LYS", "LYS", "LYS")):
    for offset, name in enumerate(("N", "CA", "C", "O")):
      lines.append(_atom(serial, name, resname, index + 1, float(index * 4 + offset)))
      serial += 1
  lines.append("END")
  path = tmp_path / "toy.pdb"
  path.write_text("\n".join(lines) + "\n", encoding="utf-8")

  base = featurize(path)
  chi = np.full((4, 4), np.nan, dtype=np.float64)
  # Row 0 is ALA: no side chain, so no angles -- that is the point of the first
  # case. Rows 1-3 are LYS with four real angles each.
  for row in (1, 2, 3):
    chi[row] = _CHI
  return dataclasses.replace(
    base,
    sequence_indices=np.asarray([_A, _K, _K, _K], dtype=base.sequence_indices.dtype),
    chi_angles=chi.astype(base.chi_angles.dtype),
  )


def test_laser_score_chi_candidate_mismatch(features) -> None:  # noqa: ANN001
  """Spec §5.4a(ii) cases (A->K, K->G, K->R) plus the unchanged control."""
  # Position 0 A->K, position 1 K->G, position 2 K->K (unchanged), position 3 K->R.
  candidate = np.asarray([_K, _G, _K, _R], dtype=np.int64)
  chi = _chi_for_candidate(features, candidate)

  # A->K: the native ALA has no side chain, so a lysine candidate cannot
  # inherit four angles from it. NaN in, NaN out.
  assert np.isnan(chi[0]).all(), chi[0]

  # K->G: the native LYS HAS four real angles and glycine must not keep them.
  # This is the case that fails if the rule is "pass the native chi through".
  assert np.isnan(chi[1]).all(), chi[1]

  # CONTROL: an UNCHANGED residue keeps its angles, exactly. Without this the
  # whole file is satisfied by `return np.full_like(chi, np.nan)`, which would
  # silently discard every native rotamer and make teacher-forced chi scoring
  # meaningless rather than merely wrong at mutated positions.
  np.testing.assert_array_equal(np.asarray(chi[2]), np.asarray(_CHI))

  # K->R: both LYS and ARG carry four chi slots, yet the candidate mutated,
  # so the whole row is NaN (must not score a mutated candidate with native's rotamer).
  assert np.isnan(chi[3]).all(), chi[3]


def test_chi_candidate_mismatch_does_not_depend_on_other_rows(features) -> None:  # noqa: ANN001
  """Each row is decided by its own letter.

  Pinned because a rule written with a scalar `if` rather than a per-row mask
  reads the same on a single-mutation fixture and collapses the whole array as
  soon as two rows disagree.
  """
  # Three mutations and one match, interleaved so a row-order mistake shows.
  candidate = np.asarray([_K, _G, _K, _G], dtype=np.int64)
  chi = _chi_for_candidate(features, candidate)
  assert np.isnan(chi[0]).all()
  assert np.isnan(chi[1]).all()
  np.testing.assert_array_equal(np.asarray(chi[2]), np.asarray(_CHI))
  assert np.isnan(chi[3]).all()

  # And the all-match case leaves every row untouched.
  native = np.asarray([_A, _K, _K, _K], dtype=np.int64)
  kept = _chi_for_candidate(features, native)
  assert np.isnan(kept[0]).all()
  for row in (1, 2, 3):
    np.testing.assert_array_equal(np.asarray(kept[row]), np.asarray(_CHI))


def test_chi_candidate_same_mask_mismatch_returns_nan(features) -> None:  # noqa: ANN001
  """Amended Spec §5.4a(ii) (#2460): K->R returns all-NaN despite matching 4-slot chi mask.

  Both LYS and ARG carry four chi slots in ``aa_to_chi_angle_mask``, and the
  native LYS row holds four real angles. Because a mutated candidate must not be
  scored with native's rotamer, ``_chi_for_candidate`` returns all-NaN for K->R
  while leaving unchanged K->K positions intact.
  """
  candidate = np.asarray([_A, _R, _K, _K], dtype=np.int64)
  chi = _chi_for_candidate(features, candidate)

  assert np.isnan(chi[1]).all(), chi[1]
  np.testing.assert_array_equal(np.asarray(chi[2]), np.asarray(_CHI))
  np.testing.assert_array_equal(np.asarray(chi[3]), np.asarray(_CHI))
