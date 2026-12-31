"""``residue_reading``: which records of a PDB file become residues.

The expected values under ``"proteinmpnn"`` are what ``parse_PDB_biounits`` and
``tied_featurize`` of the original ProteinMPNN give for the same text.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aminx.io.parsing import parse_structure
from aminx.io.residue_reading import finish_dataset, rewrite_pdb_text
from aminx.run.specs import SamplingSpecification
from aminx.training import trainer
from aminx.training.specs import TrainingSpecification
from aminx.utils.aa_convert import MPNN_ALPHABET, af_to_mpnn

BACKBONE = ("N", "CA", "C", "O")


def _residue(record: str, resname: str, number: int, atoms: tuple[str, ...] = BACKBONE) -> list:
  return [(record, atom, resname, number, float(10 * number + i)) for i, atom in enumerate(atoms)]


def _text(rows: list) -> str:
  return "".join(
    f"{record:<6}{serial:5d}  {atom:<3} {res:>3} A{num:4d}    "
    f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}{1.0:6.2f}{10.0:6.2f}           {atom[0]:>2}\n"
    for serial, (record, atom, res, num, x) in enumerate(rows, start=1)
  )


ROWS = [
  *_residue("ATOM", "ALA", 1),
  *_residue("HETATM", "MSE", 2),
  # A second HETATM MSE position with no altloc letter: the original keeps the first.
  ("HETATM", "CA", "MSE", 2, 99.0),
  *_residue("HETATM", "SEP", 3),
  *_residue("ATOM", "MSE", 4),
  *_residue("ATOM", "HSD", 5),
  *_residue("ATOM", "CYX", 6),
  *_residue("ATOM", "GLY", 7, ("N", "CA", "C")),
  *_residue("ATOM", "GLY", 8, ("CA", "C", "O")),
  *_residue("ATOM", "SER", 9),
]


def _file(tmp_path: Path, rows: list = ROWS) -> str:
  path = tmp_path / "r.pdb"
  path.write_text(_text(rows), encoding="utf-8")
  return str(path)


def _seen(batch: object) -> list[tuple[int, str, bool]]:
  """``(residue number, letter, counted)`` for each row that has any atom."""
  atoms = np.asarray(batch.atom_mask).reshape(-1, 37)
  rows = np.flatnonzero(atoms.sum(-1) > 0)
  letters = np.asarray(af_to_mpnn(np.asarray(batch.aatype).reshape(-1).astype(np.int32)))
  numbers = np.asarray(batch.residue_index).reshape(-1)
  mask = np.asarray(batch.mask).reshape(-1)
  return [(int(numbers[i]), MPNN_ALPHABET[int(letters[i])], bool(mask[i] > 0)) for i in rows]


def _run(monkeypatch: pytest.MonkeyPatch, path: str, **kwargs: object) -> object:
  from aminx.host import prep

  monkeypatch.setattr(prep, "load_model", lambda *_a, **_k: {})
  spec = SamplingSpecification(inputs=path, batch_size=1, **kwargs)  # type: ignore[arg-type]
  stream, _ = prep.prep_protein_stream_and_model(spec)
  (batch,) = list(stream)
  return batch


ORIGINAL = [
  (1, "A", True),
  (2, "M", True),
  (4, "X", True),
  (5, "X", True),
  (6, "X", True),
  (7, "G", False),
  (8, "G", False),
  (9, "S", True),
]


def test_run_path_reads_as_the_original(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  path = _file(tmp_path)
  batch = _run(monkeypatch, path, residue_reading="proteinmpnn")
  assert _seen(batch) == ORIGINAL
  assert str(batch.source) == path
  coords = np.asarray(batch.coordinates).reshape(-1, 37, 3)
  assert coords[1, 1, 0] == pytest.approx(21.0)


def test_default_reading_is_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """HETATM residues are kept, a modified one as X, and a missing O does not mask."""
  seen = _seen(_run(monkeypatch, _file(tmp_path)))
  assert (2, "X", True) in seen
  assert (3, "X", True) in seen
  assert (7, "G", True) in seen


def test_parse_structure_reads_as_the_original(tmp_path: Path) -> None:
  path = _file(tmp_path)
  protein = parse_structure(path, altloc="first", residue_reading="proteinmpnn")
  assert _seen(protein) == ORIGINAL
  assert str(protein.source) == path


def test_training_loaders_read_as_the_original(tmp_path: Path) -> None:
  path = _file(tmp_path)
  spec = TrainingSpecification(
    inputs=[path],
    validation_data=[path],
    batch_size=1,
    residue_reading="proteinmpnn",
  )
  for loader in trainer._create_dataloaders(spec):  # noqa: SLF001
    (batch,) = list(loader)
    assert _seen(batch) == ORIGINAL


def test_second_model_adds_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """The original skips MODEL records and keeps the first position of each atom."""
  one = _text(_residue("ATOM", "ALA", 1))
  path = tmp_path / "m.pdb"
  path.write_text(f"MODEL        1\n{one}ENDMDL\nMODEL        2\n{one}ENDMDL\n", encoding="utf-8")
  batch = _run(monkeypatch, str(path), residue_reading="proteinmpnn")
  assert _seen(batch) == [(1, "A", True)]


def test_skipped_records_and_renamed_residues() -> None:
  out = rewrite_pdb_text(
    "HEADER x\n" + _text([*_residue("HETATM", "SEP", 1), *_residue("HETATM", "MSE", 2)]),
  )
  lines = out.splitlines()
  assert len(lines) == 4
  assert {line[:6] for line in lines} == {"ATOM  "}
  assert {line[17:20] for line in lines} == {"MET"}


@pytest.mark.parametrize(
  ("kwargs", "match"),
  [
    ({"residue_reading": "both"}, "must be one of"),
    ({"residue_reading": "proteinmpnn", "model_family": "ligandmpnn"}, "cannot be used"),
    ({"residue_reading": "proteinmpnn", "use_preprocessed": True}, "preprocessed"),
    ({"residue_reading": "proteinmpnn", "checkpoint_id": "ca_v_48_020"}, "CA-only"),
    ({"residue_reading": "proteinmpnn", "model_weights": "ca"}, "CA-only"),
  ],
)
def test_refused_settings(kwargs: dict, match: str) -> None:
  with pytest.raises(ValueError, match=match):
    SamplingSpecification(inputs="x.pdb", **kwargs)


@pytest.mark.parametrize(
  ("name", "content"),
  [("r.cif", "data_r\nloop_\n_atom_site.group_PDB\nATOM\n"), ("r.pdb", "_atom_site.id\n")],
)
def test_mmcif_is_refused(tmp_path: Path, name: str, content: str) -> None:
  path = tmp_path / name
  path.write_text(content, encoding="utf-8")
  with pytest.raises(ValueError, match="residue_reading"):
    parse_structure(str(path), residue_reading="proteinmpnn")


def test_charmm_input_keeps_its_path_and_is_not_renamed_under_the_original_reading(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  path = _file(tmp_path, _residue("ATOM", "HSD", 1))
  default = _run(monkeypatch, path)
  assert str(default.source) == path
  assert _seen(default) == [(1, "H", True)]
  original = _run(monkeypatch, path, residue_reading="proteinmpnn")
  assert _seen(original) == [(1, "X", True)]


def test_a_skipped_input_is_reported_under_its_given_path() -> None:
  """``skipped_inputs`` names the given file, through both temporary copies of it."""

  class Stream:
    skipped_frames = ({"source": "/tmp/second/a.pdb", "reason": "Empty structure"},)

    def map(self, _fn: object) -> "Stream":
      return Stream()

  sources = {"/tmp/second/a.pdb": "/tmp/first/a.pdb", "/tmp/first/a.pdb": "given/a.pdb"}
  finished = finish_dataset(Stream(), "unknown", sources, "pdb_number")
  assert [e["source"] for e in finished.skipped_frames] == ["given/a.pdb"]
