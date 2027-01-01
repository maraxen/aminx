# ruff: noqa: S101
"""How the ThermoMPNN driver reads a structure file.

The driver indexes ``THERMO_ALPHABET`` (``ACDEF...``), while ``parse_structure`` returns ``aatype``
in AlphaFold order (``ARNDC...``). Every test that reads a file turns warnings into errors, so that
the driver's fallback line reader cannot stand in for the parser and let a test pass.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import numpy as np
import pytest

from aminx.families.thermo_mpnn.driver import THERMO_ALPHABET, ThermoMPNNDriver
from aminx.families.thermo_mpnn.model import ThermoMPNN
from aminx.host.campaign import SAMPLING_NUMERICS_EPOCH, _thermompnn_score_spec
from aminx.run.specs import SamplingSpecification, ScoringSpecification

_UBQ_PDB = Path(__file__).resolve().parent.parent / "data" / "1ubq.pdb"
_UBQ_SEQUENCE = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"

_THREE = (
  "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR UNK"
).split()
# Backbone atoms of one residue, relative to the start of that residue (Angstrom).
_BACKBONE = {
  "N": (0.0, 0.0, 0.0),
  "CA": (1.458, 0.0, 0.0),
  "C": (2.009, 1.420, 0.0),
  "O": (1.251, 2.390, 0.0),
}


def _atom_line(serial: int, atom: str, res: str, number: int, xyz: tuple[float, ...]) -> str:
  x, y, z = xyz
  return (
    f"ATOM  {serial:5d}  {atom:<3s} {res:3s} A{number:4d}    "
    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {atom[0]:>1s}\n"
  )


def _write_pdb(path: Path, residues: list[str]) -> Path:
  lines = []
  for index, res in enumerate(residues):
    for atom, (x, y, z) in _BACKBONE.items():
      # Shifted off the origin, which is where the reader puts an absent atom.
      xyz = (x + 3.8 * index + 5.0, y, z + 5.0)
      lines.append(_atom_line(len(lines) + 1, atom, res, index + 1, xyz))
  path.write_text("".join(lines))
  return path


def _read(path: Path, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
  with warnings.catch_warnings():
    warnings.simplefilter("error", UserWarning)
    return ThermoMPNNDriver().prepare_structure(path, **kwargs)


def _letters(prepared: dict[str, Any]) -> str:
  return "".join(THERMO_ALPHABET[int(i)] for i in prepared["sequence"])


def test_ubiquitin_sequence_read_from_the_file() -> None:
  """The letters read from 1ubq.pdb are ubiquitin's."""
  assert _letters(_read(_UBQ_PDB)) == _UBQ_SEQUENCE


def test_every_residue_type_and_an_unknown_one(tmp_path: Path) -> None:
  """All 20 residue types and an unknown one come out as their own letters."""
  prepared = _read(_write_pdb(tmp_path / "all.pdb", _THREE))
  assert _letters(prepared) == "ACDEFGHIKLMNPQRSTVWYX"


def test_a_residue_without_a_backbone_atom_is_named_in_a_warning(tmp_path: Path) -> None:
  """A missing N, C or O is filled with the origin, so the reader says which residue it is."""
  path = _write_pdb(tmp_path / "gap.pdb", ["ALA", "GLY", "SER"])
  lines = path.read_text().splitlines(keepends=True)
  del lines[7]  # O of the second residue
  path.write_text("".join(lines))
  with pytest.warns(UserWarning, match=r"N, C or O.*A:2"):
    ThermoMPNNDriver().prepare_structure(path, residue_numbering="pdb_number")


def _write_two_positions(path: Path) -> Path:
  """Two residues; the first CA has position A (occupancy 0.3) before position B (0.7)."""
  lines = _write_pdb(path, ["ALA", "GLY"]).read_text().splitlines(keepends=True)
  ca = lines[1]
  first = f"{ca[:16]}A{ca[17:54]}  0.30{ca[60:]}"
  second = f"{ca[:16]}B{ca[17:38]}{0.5:8.3f}{ca[46:54]}  0.70{ca[60:]}"
  path.write_text("".join([lines[0], first, second, *lines[2:]]))
  return path


def _ca_y(prepared: dict[str, Any]) -> float:
  return float(prepared["coords"][0, 1, 1])


def test_the_first_listed_position_is_read_unless_asked_otherwise(tmp_path: Path) -> None:
  """As the original ThermoMPNN; ``altloc`` names the other rule."""
  path = _write_two_positions(tmp_path / "alt.pdb")
  assert _ca_y(_read(path)) == 0.0
  assert _ca_y(_read(path, altloc="occupancy")) == 0.5
  driver = ThermoMPNNDriver()
  for altloc, y in (("first", 0.0), ("occupancy", 0.5)):
    spec = ScoringSpecification(
      inputs=str(path), model_family="thermompnn", output_kind="ddg", altloc=altloc,
    )
    (batch,) = list(driver.batches(spec))
    assert _ca_y(batch.arrays) == y


def test_altloc_is_refused_where_it_cannot_be_applied(tmp_path: Path) -> None:
  """Arrays have no positions to choose from, and a campaign row carries the choice."""
  driver = ThermoMPNNDriver()
  parsed = SimpleNamespace(inputs=_ubq_arrays(), altloc="all")
  assert "altloc" in driver.refused_design_options(parsed, "score:ddg")
  spec = SamplingSpecification(
    inputs=str(_write_two_positions(tmp_path / "alt.pdb")),
    model_family="thermompnn",
    altloc="occupancy",
  )
  assert _thermompnn_score_spec(spec).altloc == "occupancy"


def test_rows_stamped_before_the_letter_fix_are_computed_again() -> None:
  """Campaign rows of epoch 9 hold ThermoMPNN values of another sequence."""
  assert SAMPLING_NUMERICS_EPOCH >= 10


def _ubq_arrays() -> dict[str, Any]:
  """Ubiquitin as arrays, read without aminx, with the letters from the known sequence."""
  residues: dict[int, dict[str, list[float]]] = {}
  for line in _UBQ_PDB.read_text().splitlines():
    atom = line[12:16].strip()
    if line.startswith("ATOM  ") and atom in _BACKBONE:
      xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
      residues.setdefault(int(line[22:26]), {})[atom] = xyz
  coords = np.asarray([[r[a] for a in _BACKBONE] for r in residues.values()], np.float32)
  return {
    "coords": coords,
    "sequence": np.asarray([THERMO_ALPHABET.index(c) for c in _UBQ_SEQUENCE], np.int32),
  }


def test_file_and_arrays_give_the_same_ddg() -> None:
  """A structure gives the same ddG as a file and as arrays."""
  driver = ThermoMPNNDriver()
  model = ThermoMPNN(key=jax.random.PRNGKey(0))
  results = []
  for prepared in (_read(_UBQ_PDB), driver.prepare_structure(_ubq_arrays())):
    out = driver.score(
      model,
      prepared["coords"],
      prepared["mask"],
      prepared["residue_index"],
      prepared["chain_index"],
      prepared["sequence"],
    )
    results.append(np.asarray(out["ddg"]))
  np.testing.assert_allclose(results[0], results[1], atol=1e-5)


def test_cysteine_is_found_when_the_parser_gives_no_atom_mask(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """The cysteine test used without ``atom_mask`` picks CYS and no other residue."""
  # AlphaFold order: 4 is CYS and 1 is ARG.
  parsed = SimpleNamespace(
    coordinates=np.ones((2, 37, 3), np.float32),
    mask=np.ones(2),
    residue_index=np.arange(2),
    chain_index=np.zeros(2, int),
    aatype=np.asarray([4, 1]),
  )
  monkeypatch.setattr("aminx.io.parsing.parse_structure", lambda *_a, **_k: parsed)
  prepared = _read(_write_pdb(tmp_path / "cys.pdb", ["CYS", "ARG"]))
  assert _letters(prepared) == "CR"
  assert np.isfinite(prepared["sg_coords"]).all(axis=-1).tolist() == [True, False]
