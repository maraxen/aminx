# ruff: noqa: S101
"""CPU checks for backbone NH and titratable-H cleanup. No oracle."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("prody", reason="needs the laser extra")

from port.reference.laser_h_out.algo import near_miss

from aminx.families.laser_mpnn.driver import LASER_OF_CANONICAL
from aminx.families.laser_mpnn.featurize import (
  LASER_ALPHABET,
  MAX_ATOMS,
  MAX_PROTONATED_ATOMS,
  LaserFeatures,
  featurize,
  residue_atom_names,
)
from aminx.families.laser_mpnn.hydrogens_out import cleanup_titratable, impute_backbone_nh
from aminx.families.laser_mpnn.pdb_sink import build_full_protein
from aminx.host.family_driver import ALPHABET

_K_ATOL = 5e-5
_SG = residue_atom_names("C", protonated=False).index("SG")
_HG = residue_atom_names("C", protonated=False).index("HG")
_HD1 = residue_atom_names("H", protonated=False).index("HD1")
_HE2 = residue_atom_names("H", protonated=False).index("HE2")


def _atom(
  serial: int,
  name: str,
  resname: str,
  chain: str,
  resseq: int,
  x: float,
  y: float = 0.0,
  z: float = 0.0,
) -> str:
  return (
    f"ATOM  {serial:5d} {name:>4} {resname:>3} {chain}{resseq:4d}    "
    f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{0.00:6.2f}          {name[0]:>2}"
  )


def _features(tmp_path: Path, length: int, phi: np.ndarray) -> LaserFeatures:
  lines: list[str] = []
  serial = 1
  for index in range(length):
    origin = float(index) * 4.0
    for name, delta in (("N", 0.0), ("CA", 1.5), ("C", 2.5), ("O", 2.2)):
      lines.append(_atom(serial, name, "ALA", "A", index + 1, origin + delta))
      serial += 1
  path = tmp_path / "chain.pdb"
  path.write_text("\n".join(lines) + "\n")
  features = featurize(path)
  return replace(features, phi_psi_angles=np.asarray(phi, dtype=np.float64))


def _volume_features(tmp_path: Path, length: int, phi: np.ndarray) -> LaserFeatures:
  """Same chain as ``_features``, with CA coordinates that span a volume.

  Featurize builds a CA alpha-hull once the chain is longer than four
  residues. Collinear atoms make that hull's initial simplex flat.
  """
  lines: list[str] = []
  serial = 1
  local = {
    "N": (0.0, 0.0, 0.0),
    "CA": (1.46, 0.0, 0.0),
    "C": (2.01, 1.42, 0.0),
    "O": (1.37, 2.18, 0.85),
  }
  for index in range(length):
    angle = 2.0 * np.pi * float(index) / float(length)
    origin = (8.0 * np.cos(angle), 8.0 * np.sin(angle), 3.0 * float(index))
    for name, (x, y, z) in local.items():
      lines.append(
        _atom(
          serial,
          name,
          "ALA",
          "A",
          index + 1,
          origin[0] + x,
          origin[1] + y,
          origin[2] + z,
        ),
      )
      serial += 1
  path = tmp_path / "volume.pdb"
  path.write_text("\n".join(lines) + "\n")
  features = featurize(path)
  return replace(features, phi_psi_angles=np.asarray(phi, dtype=np.float64))


def _coords(letters: str, width: int) -> np.ndarray:
  protonated = width != MAX_ATOMS
  coords = np.full((len(letters), width, 3), np.nan, dtype=np.float64)
  for row, letter in enumerate(letters):
    count = len(residue_atom_names(letter, protonated=protonated))
    for slot in range(count):
      coords[row, slot] = (float(slot), float(row), 0.5)
  return coords


def _names_by_residue(protein: object) -> dict[int, list[str]]:
  names = [str(name) for name in protein.atom_names]  # type: ignore[attr-defined]
  resnums = np.asarray(protein.atom_res_index)  # type: ignore[attr-defined]
  hetero = np.asarray(protein.hetero, dtype=bool)  # type: ignore[attr-defined]
  grouped: dict[int, list[str]] = {}
  for name, resnum, is_hetero in zip(names, resnums, hetero, strict=True):
    if is_hetero:
      continue
    grouped.setdefault(int(resnum), []).append(name)
  return grouped


def _frame() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  coords = np.zeros((1, MAX_ATOMS, 3), dtype=np.float32)
  coords[0, 0] = (0.0, 0.0, 0.0)
  coords[0, 1] = (1.5, 0.0, 0.0)
  coords[0, 2] = (2.0, 1.4, 0.0)
  phi = np.array([[-60.0]], dtype=np.float32)
  sequence = np.array([LASER_ALPHABET.index("A")], dtype=np.int64)
  return coords, sequence, phi


def test_near_miss_controls_exceed_the_f32_band() -> None:
  """Bond 1.001 A and a missing +180 both miss Tier K f32 by more than 5e-5."""
  coords, sequence, phi = _frame()
  reference = impute_backbone_nh(coords, sequence, phi, dtype=np.float32)
  bond = near_miss(coords, phi, bond=1.001, plus_180=True)
  dihedral = near_miss(coords, phi, bond=1.0, plus_180=False)
  assert float(np.max(np.abs(bond - reference))) > _K_ATOL
  assert float(np.max(np.abs(dihedral - reference))) > _K_ATOL


def test_proline_and_nan_phi_place_no_hydrogen() -> None:
  """Proline is NaN even with a finite phi. A NaN phi stays NaN for every other letter."""
  coords, _sequence, phi = _frame()
  proline = np.array([LASER_ALPHABET.index("P")], dtype=np.int64)
  assert not np.isfinite(impute_backbone_nh(coords, proline, phi)).any()
  missing = np.array([[np.nan]], dtype=np.float32)
  alanine = np.array([LASER_ALPHABET.index("A")], dtype=np.int64)
  assert not np.isfinite(impute_backbone_nh(coords, alanine, missing)).any()


def _peptide(index: int, serial: int) -> tuple[list[str], int]:
  """One alanine with a non-colinear backbone, translated by 3.8 A per residue."""
  origin = 3.8 * float(index)
  local = {
    "N": (0.0, 0.0, 0.0),
    "CA": (1.46, 0.0, 0.0),
    "C": (2.01, 1.42, 0.0),
    "O": (1.37, 2.18, 0.85),
  }
  lines: list[str] = []
  for name, (x, y, z) in local.items():
    lines.append(_atom(serial, name, "ALA", "A", index + 1, origin + x, y, z))
    serial += 1
  return lines, serial


def test_chain_break_inside_one_chain_records_nan_phi(tmp_path: Path) -> None:
  """Pin prody ``calcPhi`` at a gap inside one chain. This documents it; it does not guard it.

  Residue 2 is deleted, so residue 3 follows a CA-CA separation above 4 A.
  ``calcPhi`` raises, featurize stores NaN, and the amide H is not placed.
  Residue 4 is still bonded to residue 3, so its phi stays finite and H is placed.
  Spec A18/OD5. A change here is an upstream quirk to record, not a contract to keep.
  """
  lines: list[str] = []
  serial = 1
  for index in (0, 2, 3):
    chunk, serial = _peptide(index, serial)
    lines.extend(chunk)
  path = tmp_path / "gap.pdb"
  path.write_text("\n".join(lines) + "\n")
  features = featurize(path)
  resnums = np.asarray(features.pdb_resnums)
  phi = np.asarray(features.phi_psi_angles)
  assert list(resnums) == [1, 3, 4]
  after_gap = int(np.flatnonzero(resnums == 3)[0])
  still_bonded = int(np.flatnonzero(resnums == 4)[0])
  assert not np.isfinite(phi[after_gap, 0])
  assert np.isfinite(phi[still_bonded, 0])
  nh = impute_backbone_nh(
    np.asarray(features.heavy_atom_coords),
    np.asarray(features.sequence_indices, dtype=np.int64),
    phi[:, :1],
    dtype=np.float32,
  )
  assert not np.isfinite(nh[after_gap]).any()
  assert np.isfinite(nh[still_bonded]).all()


def test_cleanup_copies_and_applies_the_cys_and_his_rules() -> None:
  """Strict SG cutoff, self exclusion, batch index, every His HD1, and the X remap."""
  width = MAX_PROTONATED_ATOMS + 1

  def pair(distance: float, batches: tuple[int, int] = (0, 0)) -> np.ndarray:
    coords = np.full((2, width, 3), np.nan, dtype=np.float32)
    coords[:, _HG] = (0.0, 1.0, 0.0)
    coords[0, _SG] = (0.0, 0.0, 0.0)
    coords[1, _SG] = (distance, 0.0, 0.0)
    sequence = np.array([LASER_ALPHABET.index("C"), LASER_ALPHABET.index("C")])
    original = np.array(coords, copy=True)
    cleaned = cleanup_titratable(coords, sequence, np.array(batches, dtype=np.int64))
    assert np.array_equal(coords, original, equal_nan=True)
    return cleaned

  close = pair(2.0)
  assert np.isnan(close[:, _HG]).all()
  exact = pair(2.5)
  assert np.isfinite(exact[:, _HG]).all()
  far = pair(3.0)
  assert np.isfinite(far[:, _HG]).all()
  other_batch = pair(2.0, (0, 1))
  assert np.isfinite(other_batch[:, _HG]).all()

  alone = np.full((1, width, 3), np.nan, dtype=np.float32)
  alone[0, _SG] = (0.0, 0.0, 0.0)
  alone[0, _HG] = (0.0, 1.0, 0.0)
  kept = cleanup_titratable(
    alone, np.array([LASER_ALPHABET.index("C")]), np.zeros(1, dtype=np.int64)
  )
  assert np.isfinite(kept[0, _HG]).all()

  many = np.full((26, width, 3), np.nan, dtype=np.float32)
  many[:, _HG] = (0.0, 1.0, 0.0)
  for index in range(26):
    position = 0.0 if index == 0 else 2.0 if index == 1 else 10.0 * float(index)
    many[index, _SG] = (position, 0.0, 0.0)
  cleaned = cleanup_titratable(
    many,
    np.full(26, LASER_ALPHABET.index("C"), dtype=np.int64),
    np.zeros(26, dtype=np.int64),
  )
  assert np.isnan(cleaned[:2, _HG]).all()
  assert np.isfinite(cleaned[2:, _HG]).all()

  his = np.full((2, width, 3), np.nan, dtype=np.float32)
  his[:, _HD1] = (1.0, 2.0, 3.0)
  his[:, _HE2] = (4.0, 5.0, 6.0)
  cleared = cleanup_titratable(
    his,
    np.full(2, LASER_ALPHABET.index("H"), dtype=np.int64),
    np.zeros(2, dtype=np.int64),
  )
  assert np.isnan(cleared[:, _HD1]).all()
  assert np.allclose(cleared[:, _HE2], his[:, _HE2])

  unknown = np.full((1, width, 3), 1.0, dtype=np.float32)
  untouched = cleanup_titratable(
    unknown,
    np.array([LASER_ALPHABET.index("X")]),
    np.zeros(1, dtype=np.int64),
  )
  assert np.array_equal(untouched, unknown)


def test_sink_gates_cleanup_and_backbone_h(tmp_path: Path) -> None:
  """Width 14 is cleaned and has no backbone H. Width 24 adds H except at chain starts and Pro."""
  letters = "CCCCHPA"
  phi = np.full((len(letters), 2), -57.0, dtype=np.float64)
  phi[0, 0] = np.nan
  features = _volume_features(tmp_path, len(letters), phi)
  probability = np.linspace(0.2, 0.8, len(letters), dtype=np.float32)
  sequence = np.array([LASER_ALPHABET.index(letter) for letter in letters], dtype=np.int64)
  sulfur = (0.0, 2.0, 4.5, 7.5)
  for width in (MAX_ATOMS, MAX_PROTONATED_ATOMS + 1):
    coords = _coords(letters, width)
    for index, position in enumerate(sulfur):
      coords[index, _SG] = (position, 0.0, 0.0)
    built = build_full_protein(features, sequence, coords, probability)
    grouped = _names_by_residue(built)
    for resnum in range(1, len(letters) + 1):
      names = grouped[resnum]
      letter = letters[resnum - 1]
      if letter == "C":
        expect_hg = resnum not in {1, 2}
        assert ("HG" in names) is expect_hg
      if letter == "H":
        assert "HD1" not in names
        assert "HE2" in names
      assert ("H" in names) is (width != MAX_ATOMS and resnum not in {1, 6})
    his = [str(name) for name in built.res_names if str(name) == "HIS"]
    assert his
    assert "HIE" not in [str(name) for name in built.res_names]
    if width != MAX_ATOMS:
      hetero = np.asarray(built.hetero, dtype=bool)
      names = [str(name) for name in built.atom_names]
      factors = np.asarray(built.b_factors)
      resnums = np.asarray(built.atom_res_index)
      for name, factor, resnum, is_hetero in zip(names, factors, resnums, hetero, strict=True):
        if name != "H":
          continue
        assert not bool(is_hetero)
        assert factor == pytest.approx(float(probability[int(resnum) - 1]))


def test_f64_phi_is_rounded_to_f32_before_placement(tmp_path: Path) -> None:
  """The sink's H matches the f32-rounded phi and moves off the f64 computation.

  ``1000000.4`` is not a float32 value (the ulp at 1e6 is 0.125). Parents are
  not colinear, so that rounding changes the dihedral enough to move H.
  """
  phi_value = np.float64(1_000_000.4)
  assert phi_value != np.float64(np.float32(phi_value))
  phi = np.array([[phi_value, 0.0]], dtype=np.float64)
  features = _features(tmp_path, 1, phi)
  coords = _coords("A", MAX_PROTONATED_ATOMS + 1)
  coords[0, 0] = (0.0, 0.0, 0.0)
  coords[0, 1] = (1.5, 0.0, 0.0)
  coords[0, 2] = (2.0, 1.4, 0.0)
  sequence = np.array([LASER_ALPHABET.index("A")], dtype=np.int64)
  built = build_full_protein(features, sequence, coords, np.array([0.4], dtype=np.float32))
  written = np.asarray(built.full_coordinates)[[str(name) for name in built.atom_names].index("H")]
  f32_path = impute_backbone_nh(
    coords[:, :-1],
    sequence,
    np.array([[np.float32(phi_value)]]),
    dtype=np.float32,
  )[0]
  f64_path = impute_backbone_nh(coords[:, :-1], sequence, phi[:, :1], dtype=np.float64)[0]
  written64 = written.astype(np.float64)
  err_f32 = float(np.max(np.abs(written64 - f32_path.astype(np.float64))))
  err_f64 = float(np.max(np.abs(written64 - f64_path.astype(np.float64))))
  assert err_f32 < 1e-6
  assert err_f64 > 1e-4
  assert err_f32 < err_f64


def test_nonidentity_laser_of_keeps_the_histidine_name(tmp_path: Path) -> None:
  """The sink reads LASEr indices. Canonical H is not that index, and the resname stays HIS."""
  laser_of = np.asarray(LASER_OF_CANONICAL)
  assert not np.array_equal(laser_of, np.arange(21))
  canonical = np.array([ALPHABET.index("H")], dtype=np.int64)
  laser = laser_of[canonical].astype(np.int64)
  assert int(laser[0]) != int(canonical[0])
  phi = np.array([[-60.0, 0.0]], dtype=np.float64)
  features = _features(tmp_path, 1, phi)
  coords = _coords("H", MAX_ATOMS)
  probability = np.array([0.7], dtype=np.float32)
  built = build_full_protein(features, laser, coords, probability)
  assert [str(name) for name in built.res_names] == ["HIS"] * len(built.res_names)
  assert "HD1" not in [str(name) for name in built.atom_names]
  # ``canonical`` is a LASEr index for a different letter. Histidine coordinates
  # would leave finite atoms in slots that letter does not name.
  misread_letter = LASER_ALPHABET[int(canonical[0])]
  misread_coords = _coords(misread_letter, MAX_ATOMS)
  misread = build_full_protein(features, canonical, misread_coords, probability)
  assert "GLN" in [str(name) for name in misread.res_names]


def test_phi_shape_is_checked(tmp_path: Path) -> None:
  """``phi_psi_angles`` has to be (L, 2)."""
  features = _features(tmp_path, 1, np.array([[-60.0, 0.0]], dtype=np.float64))
  short = replace(features, phi_psi_angles=np.zeros((1, 1), dtype=np.float64))
  coords = _coords("A", MAX_ATOMS)
  sequence = np.array([LASER_ALPHABET.index("A")], dtype=np.int64)
  with pytest.raises(ValueError, match=r"phi_psi_angles shape"):
    build_full_protein(short, sequence, coords, np.array([0.5], dtype=np.float32))
