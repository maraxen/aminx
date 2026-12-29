"""Alternate locations: which of an atom's several positions aminx reads (``altloc``).

``first`` (the default) is the rule of the reference ProteinMPNN ``parse_PDB_biounits``: the first
line in the file wins, per atom, and the residue name is the one on the residue's first line.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from aminx.io.altloc import resolve_cif_altlocs, resolve_pdb_altlocs
from aminx.io.parsing import parse_structure
from aminx.run.specs import SamplingSpecification
from aminx.training.specs import TrainingSpecification
from aminx.training import trainer

SER, CYS = 15, 4
N, CA, C, CB, O, OG, SG = 0, 1, 2, 3, 4, 8, 10

# (atom, residue name, residue number, x, altloc, occupancy)
Atom = tuple[str, str, int, float, str, float]

# CA of residue 1 has three positions: first x=1.5, highest occupancy x=2.5, last x=3.5.
THREE_POSITIONS: list[Atom] = [
  ("N", "SER", 1, 0.0, " ", 1.0),
  ("CA", "SER", 1, 1.5, "A", 0.3),
  ("CA", "SER", 1, 2.5, "B", 0.5),
  ("CA", "SER", 1, 3.5, "C", 0.2),
  ("C", "SER", 1, 4.0, " ", 1.0),
  ("O", "SER", 1, 5.0, " ", 1.0),
  ("CB", "SER", 1, 6.0, " ", 1.0),
  ("OG", "SER", 1, 7.0, " ", 1.0),
]

# Residue 1 is SER (alternate A, listed first, occupancy 0.3) or CYS (alternate B, 0.7).
TWO_RESIDUES: list[Atom] = [
  ("N", "SER", 1, 0.0, "A", 0.3),
  ("CA", "SER", 1, 1.0, "A", 0.3),
  ("C", "SER", 1, 2.0, "A", 0.3),
  ("CB", "SER", 1, 3.0, "A", 0.3),
  ("OG", "SER", 1, 4.0, "A", 0.3),
  ("N", "CYS", 1, 10.0, "B", 0.7),
  ("CA", "CYS", 1, 11.0, "B", 0.7),
  ("C", "CYS", 1, 12.0, "B", 0.7),
  ("O", "CYS", 1, 13.0, "B", 0.7),
  ("CB", "CYS", 1, 14.0, "B", 0.7),
  ("SG", "CYS", 1, 15.0, "B", 0.7),
]

PLAIN: list[Atom] = [
  ("N", "SER", 1, 0.0, " ", 1.0),
  ("CA", "SER", 1, 1.0, " ", 1.0),
  ("C", "SER", 1, 2.0, " ", 1.0),
  ("O", "SER", 1, 3.0, " ", 1.0),
  ("CB", "SER", 1, 4.0, " ", 1.0),
  ("OG", "SER", 1, 5.0, " ", 1.0),
]


def _pdb(atoms: list[Atom]) -> str:
  lines = []
  for serial, (name, res, num, x, alt, occ) in enumerate(atoms, start=1):
    lines.append(
      f"ATOM  {serial:5d}  {name:<3}{alt}{res:>3} A{num:4d}    "
      f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}{occ:6.2f}{10.0:6.2f}           {name[0]:>2}\n",
    )
  return "".join(lines)


def _cif(atoms: list[Atom]) -> str:
  tags = (
    "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id "
    "label_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv "
    "auth_seq_id auth_asym_id pdbx_PDB_model_num"
  ).split()
  lines = ["data_T\n", "loop_\n", *[f"_atom_site.{t}\n" for t in tags]]
  for serial, (name, res, num, x, alt, occ) in enumerate(atoms, start=1):
    alt_id = "." if alt == " " else alt
    lines.append(
      f"ATOM {serial} {name[0]} {name} {alt_id} {res} A {num} ? {x:.3f} 0.000 0.000 "
      f"{occ:.2f} 10.00 {num} A 1\n",
    )
  return "".join(lines)


def _write(tmp_path: Path, atoms: list[Atom], suffix: str) -> Path:
  path = tmp_path / f"t{suffix}"
  path.write_text(_pdb(atoms) if suffix == ".pdb" else _cif(atoms), encoding="utf-8")
  return path


def _run_path(monkeypatch: pytest.MonkeyPatch, inputs: object, **spec_kwargs: object) -> list:
  """Parsed frames from the loader the runner uses (``sample`` / ``score``), without weights."""
  from aminx.host import prep

  monkeypatch.setattr(prep, "load_model", lambda *_a, **_k: {})
  spec = SamplingSpecification(inputs=inputs, batch_size=1, **spec_kwargs)  # type: ignore[arg-type]
  stream, _ = prep.prep_protein_stream_and_model(spec)
  return list(stream)


def _one(monkeypatch: pytest.MonkeyPatch, inputs: object, **spec_kwargs: object) -> tuple:
  (batch,) = _run_path(monkeypatch, inputs, **spec_kwargs)
  coords = np.asarray(batch.coordinates).reshape(-1, 37, 3)
  return coords[0, :, 0], np.asarray(batch.aatype).reshape(-1)[0]


SUFFIXES = [".pdb", ".cif"]


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize(
  ("kwargs", "ca_x"),
  [({}, 1.5), ({"altloc": "first"}, 1.5), ({"altloc": "occupancy"}, 2.5), ({"altloc": "all"}, 3.5)],
)
def test_run_path_picks_the_requested_position(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  suffix: str,
  kwargs: dict[str, str],
  ca_x: float,
) -> None:
  x, _ = _one(monkeypatch, [str(_write(tmp_path, THREE_POSITIONS, suffix))], **kwargs)
  assert x[CA] == pytest.approx(ca_x)
  assert x[[N, C, O, CB, OG]].tolist() == [0.0, 4.0, 5.0, 6.0, 7.0]


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize(
  ("altloc", "ca_x"),
  [(None, 2.5), ("first", 1.5), ("occupancy", 2.5), ("all", 3.5)],
)
def test_parse_structure_takes_altloc(
  tmp_path: Path,
  suffix: str,
  altloc: str | None,
  ca_x: float,
) -> None:
  """``parse_structure`` keeps its own default (highest occupancy) and accepts the three modes."""
  path = _write(tmp_path, THREE_POSITIONS, suffix)
  kwargs = {} if altloc is None else {"altloc": altloc}
  protein = parse_structure(path, **kwargs)
  assert np.asarray(protein.coordinates)[0, CA, 0] == pytest.approx(ca_x)
  if protein.source is not None:
    assert str(protein.source) == str(path)


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_two_residue_names_first_matches_the_reference_parser(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  suffix: str,
) -> None:
  """The reference takes the first line's residue name and the first of each backbone atom.

  Its O therefore comes from the CYS lines. Side-chain atoms of the other residue are dropped.
  """
  x, aatype = _one(monkeypatch, [str(_write(tmp_path, TWO_RESIDUES, suffix))])
  assert aatype == SER
  assert x[[N, CA, C, O]].tolist() == [0.0, 1.0, 2.0, 13.0]
  assert x[[CB, OG, SG]].tolist() == [3.0, 4.0, 0.0]


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_two_residue_names_occupancy_keeps_one_whole_residue(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  suffix: str,
) -> None:
  path = _write(tmp_path, TWO_RESIDUES, suffix)
  x, aatype = _one(monkeypatch, [str(path)], altloc="occupancy")
  assert aatype == CYS
  assert x[[N, CA, C, O, CB, SG, OG]].tolist() == [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 0.0]


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_without_alternates_every_mode_gives_identical_arrays(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  suffix: str,
) -> None:
  from proxide.ops.dataset import create_protein_dataset

  from aminx.host.prep import _proxide_parse_kwargs

  path = str(_write(tmp_path, PLAIN, suffix))
  spec = SamplingSpecification(inputs=[path], batch_size=1)
  # What the loader yields with no resolution of alternates at all.
  (untouched,) = list(
    create_protein_dataset([path], batch_size=1, parse_kwargs=_proxide_parse_kwargs(spec)),
  )
  for altloc in ("first", "occupancy", "all"):
    (batch,) = _run_path(monkeypatch, [path], altloc=altloc)
    for name in ("coordinates", "aatype", "atom_mask", "residue_index", "chain_index"):
      np.testing.assert_array_equal(
        np.asarray(getattr(batch, name)),
        np.asarray(getattr(untouched, name)),
        err_msg=f"{altloc}: {name}",
      )


def test_stream_input(monkeypatch: pytest.MonkeyPatch) -> None:
  x, _ = _one(monkeypatch, [io.StringIO(_pdb(THREE_POSITIONS))])
  assert x[CA] == pytest.approx(1.5)


@pytest.mark.parametrize("chains", ["list", "dict"])
def test_directory_input_keeps_per_input_chain_ids(tmp_path: Path, chains: str) -> None:
  """A rewritten directory becomes its files, and a per-input ``chain_id`` follows them."""
  from aminx.io.altloc import altloc_resolved_inputs

  folder = tmp_path / "structures"
  folder.mkdir()
  _write(folder, THREE_POSITIONS, ".pdb")
  (folder / "plain.pdb").write_text(_pdb(PLAIN), encoding="utf-8")
  other = _write(tmp_path, PLAIN, ".pdb")
  inputs = [str(folder), str(other)]
  chain_id = ["A", "B"] if chains == "list" else {str(folder): "A", str(other): "B"}
  with altloc_resolved_inputs(inputs, chain_id, "first") as (resolved, resolved_chains):
    assert len(resolved) == 3
    assert resolved[2] == str(other)
    if chains == "list":
      assert resolved_chains == ["A", "A", "B"]
    else:
      assert [resolved_chains[item] for item in resolved] == ["A", "A", "B"]


def test_directory_input_on_the_run_path(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  folder = tmp_path / "structures"
  folder.mkdir()
  _write(folder, THREE_POSITIONS, ".pdb")
  x, _ = _one(monkeypatch, [str(folder)])
  assert x[CA] == pytest.approx(1.5)


def test_failed_pdb_id_download_is_left_to_the_loader(monkeypatch: pytest.MonkeyPatch) -> None:
  from proxide.io import fetching

  from aminx.io.altloc import altloc_resolved_inputs

  def fail(*_a: object, **_k: object) -> str:
    msg = "offline"
    raise RuntimeError(msg)

  monkeypatch.setattr(fetching, "fetch_rcsb", fail)
  inputs = ["9zzz"]
  with altloc_resolved_inputs(inputs, None, "first") as (resolved, _):
    assert resolved is inputs


def _hetatm(text: str, resname: str) -> str:
  return "".join(
    "HETATM" + line[6:] if line[17:20] == resname else line for line in text.splitlines(keepends=True)
  )


@pytest.mark.parametrize("hetatm_first", [True, False])
@pytest.mark.parametrize("case", ["two_atom_residues", "hetatm_alternate", "three_positions"])
def test_first_agrees_with_the_reference_parser(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  case: str,
  hetatm_first: bool,
) -> None:
  """The oracle is aminx's port of the reference ``parse_PDB``, run on the same text."""
  from aminx.io.upstream_pdb import parse_pdb_upstream

  ser, cys = TWO_RESIDUES[:5], TWO_RESIDUES[5:]
  atoms = ser + cys if hetatm_first else cys + ser
  text = _pdb(THREE_POSITIONS if case == "three_positions" else atoms)
  if case == "hetatm_alternate":
    text = _hetatm(text, "SER")
  path = tmp_path / "t.pdb"
  path.write_text(text, encoding="utf-8")
  (reference,) = parse_pdb_upstream(path)
  x, aatype = _one(monkeypatch, [str(path)])
  coords = reference["coords_chain_A"]
  assert x[[N, CA, C, O]].tolist() == [coords[f"{a}_chain_A"][0][0] for a in ("N", "CA", "C", "O")]
  assert "ARNDCQEGHILKMFPSTWYVX"[aatype] == reference["seq_chain_A"]


def test_repeated_hetatm_names_without_altloc_are_not_merged() -> None:
  """A ligand whose atoms share a name and carry no altloc is not a set of alternates."""
  from aminx.io.altloc import resolve_pdb_altlocs

  line = _pdb([("C1", "LIG", 5, 1.0, " ", 1.0)]).replace("ATOM  ", "HETATM")
  text = line + line.replace("   1.000", "   2.000")
  assert resolve_pdb_altlocs(text, "first") == text


@pytest.mark.parametrize("bad", ["middle", "A", "Occupancy", ""])
def test_unknown_value_is_refused(tmp_path: Path, bad: str) -> None:
  with pytest.raises(ValueError, match="altloc"):
    SamplingSpecification(inputs=["x.pdb"], altloc=bad)  # type: ignore[arg-type]
  with pytest.raises(ValueError, match="altloc"):
    parse_structure(_write(tmp_path, PLAIN, ".pdb"), altloc=bad)


@pytest.mark.parametrize("altloc", ["first", "occupancy", "all", "last"])
def test_spec_file_round_trip(altloc: str) -> None:
  from aminx.run.spec_json import run_specification_from_json, run_specification_to_json

  spec = SamplingSpecification(inputs=["x.pdb"], altloc=altloc)  # type: ignore[arg-type]
  text = run_specification_to_json(spec)
  assert run_specification_from_json(text).altloc == altloc
  with pytest.raises(Exception, match="altloc"):
    run_specification_from_json(text.replace(f'"{altloc}"', '"middle"'))


@pytest.mark.parametrize("group", ["spec", "run"])
def test_cli_help_names_the_values(group: str) -> None:
  from typer.testing import CliRunner

  from aminx.cli import app

  result = CliRunner().invoke(app, [group, "--help"], env={"COLUMNS": "200"})
  assert result.exit_code == 0, result.output
  assert "occupancy" in result.output
  assert "protein" in result.output


@pytest.mark.parametrize(("altloc", "code"), [("occupancy", 0), ("middle", 1)])
def test_cli_accepts_or_refuses(altloc: str, code: int) -> None:
  from typer.testing import CliRunner

  from aminx.cli import app

  result = CliRunner().invoke(app, ["spec", "--altloc", altloc, "emit-sample", "--inputs", "x.pdb"])
  assert min(result.exit_code, 1) == code, result.output
  if code == 0:
    assert '"occupancy"' in result.output


# --- "all", "last", the warning, and no altloc ------------------------------------------------


@pytest.fixture
def _fresh_warning(monkeypatch: pytest.MonkeyPatch) -> None:
  from aminx.io import altloc

  monkeypatch.setattr(altloc, "_warned_all", False)


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
  return [r.getMessage() for r in caplog.records if "altloc='all'" in r.getMessage()]


@pytest.mark.parametrize("suffix", [".pdb", ".cif"])
@pytest.mark.usefixtures("_fresh_warning")
def test_all_warns_once_and_last_is_the_same_without_it(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  caplog: pytest.LogCaptureFixture,
  suffix: str,
) -> None:
  path = _write(tmp_path, THREE_POSITIONS, suffix)
  other = tmp_path / f"other{suffix}"
  other.write_text(path.read_text())
  last = _run_path(monkeypatch, [str(path)], altloc="last")
  assert _warnings(caplog) == []
  every = _run_path(monkeypatch, [str(path), str(other)], altloc="all")
  parse_structure(path, altloc="all")
  assert len(_warnings(caplog)) == 1
  assert "last position" in _warnings(caplog)[0]
  assert np.asarray(every[0].coordinates).tolist() == np.asarray(last[0].coordinates).tolist()
  assert np.asarray(last[0].coordinates).reshape(-1, 3)[CA, 0] == pytest.approx(3.5)


@pytest.mark.usefixtures("_fresh_warning")
def test_all_is_silent_for_plain_files_and_ligand_only_alternates(
  tmp_path: Path,
  caplog: pytest.LogCaptureFixture,
) -> None:
  ligand = "".join(
    f"HETATM{serial:5d}  C1 {alt}LIG B   2    {x:8.3f}{0.0:8.3f}{0.0:8.3f}{0.5:6.2f}{10.0:6.2f}           C\n"
    for serial, alt, x in ((20, "A", 8.0), (21, "B", 9.0))
  )
  path = tmp_path / "ligand.pdb"
  path.write_text(_pdb(PLAIN) + ligand)
  parse_structure(path, altloc="all")
  parse_structure(path, altloc="last")
  assert _warnings(caplog) == []


def test_no_altloc_reads_the_file_as_the_loader_does(tmp_path: Path) -> None:
  """``parse_structure`` with no ``altloc`` must not rewrite: callers that never asked are unmoved."""
  path = _write(tmp_path, TWO_RESIDUES, ".pdb")
  plain = np.asarray(parse_structure(path).coordinates).reshape(-1, 3)
  ruled = np.asarray(parse_structure(path, altloc="occupancy").coordinates).reshape(-1, 3)
  assert plain[OG, 0] == pytest.approx(4.0), "the loader keeps the other amino acid's OG"
  assert ruled[OG, 0] == pytest.approx(0.0)


def test_first_reads_a_pqr_file_with_pdb_columns(tmp_path: Path) -> None:
  path = tmp_path / "t.pqr"
  path.write_text(_pdb(THREE_POSITIONS))
  got = np.asarray(parse_structure(path, altloc="first").coordinates).reshape(-1, 3)
  assert got[CA, 0] == pytest.approx(1.5)


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_each_model_of_a_file_keeps_its_own_records(tmp_path: Path, suffix: str) -> None:
  """Alternates are picked within a model. Records of another model are not duplicates."""
  atoms: list[Atom] = [
    ("N", "SER", 1, 0.0, " ", 1.0),
    ("CA", "SER", 1, 1.0, "A", 0.5),
    ("CA", "SER", 1, 2.0, "B", 0.5),
  ]
  if suffix == ".pdb":
    text = "".join(f"MODEL     {m:4d}\n{_pdb(atoms)}ENDMDL\n" for m in (1, 2))
    resolved = resolve_pdb_altlocs(text, "first")
    kept = [line for line in resolved.splitlines() if line.startswith("ATOM")]
  else:
    one = _cif(atoms)
    second = [line[:-2] + "2\n" for line in one.splitlines(keepends=True) if line.startswith("ATOM")]
    resolved = resolve_cif_altlocs(one + "".join(second), "first")
    kept = [line for line in resolved.splitlines() if line.startswith("ATOM")]
  # N and the first CA of each of the two models.
  assert len(kept) == 4


def _records(*rows: tuple[str, str, str, float, str, float, float]) -> str:
  """PDB lines from ``(record, atom, resname, x, altloc, occupancy, b_factor)``, residue A1."""
  return "".join(
    f"{record:<6}{serial:5d}  {name:<3}{alt}{res:>3} A   1    "
    f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}{occ:6.2f}{b:6.2f}           {name[0]:>2}\n"
    for serial, (record, name, res, x, alt, occ, b) in enumerate(rows, start=1)
  )


def _ca_x(text: str) -> list[float]:
  return [float(line[30:38]) for line in text.splitlines() if line[12:16].strip() == "CA"]


def test_first_prefers_an_atom_record_over_an_earlier_hetatm_record() -> None:
  """The reference does not read a ``HETATM`` record other than ``MSE``."""
  text = _records(
    ("HETATM", "CA", "SER", 1.0, "A", 0.5, 10.0),
    ("ATOM", "CA", "SER", 2.0, "B", 0.5, 10.0),
  )
  assert _ca_x(resolve_pdb_altlocs(text, "first")) == [2.0]


def test_first_counts_a_hetatm_mse_record_as_one_the_reference_reads() -> None:
  text = _records(
    ("HETATM", "CA", "MSE", 1.0, "A", 0.5, 10.0),
    ("ATOM", "CA", "MET", 2.0, "B", 0.5, 10.0),
  )
  assert _ca_x(resolve_pdb_altlocs(text, "first")) == [1.0]


def test_occupancy_tie_goes_to_the_lower_b_factor() -> None:
  text = _records(
    ("ATOM", "CA", "SER", 1.0, "A", 0.5, 30.0),
    ("ATOM", "CA", "SER", 2.0, "B", 0.5, 10.0),
  )
  assert _ca_x(resolve_pdb_altlocs(text, "occupancy")) == [2.0]


@pytest.mark.parametrize("altloc", ["first", "occupancy"])
def test_training_loaders_resolve_alternates(tmp_path: Path, altloc: str) -> None:
  path = str(_write(tmp_path, THREE_POSITIONS, ".pdb"))
  spec = TrainingSpecification(
    inputs=[path],
    validation_data=[path],
    batch_size=1,
    altloc=altloc,
  )
  expected = {"first": 1.5, "occupancy": 2.5}[altloc]
  for loader in trainer._create_dataloaders(spec):  # noqa: SLF001
    (batch,) = list(loader)
    assert np.asarray(batch.coordinates).reshape(-1, 37, 3)[0, CA, 0] == pytest.approx(expected)
    assert str(np.asarray(batch.source).reshape(-1)[0]) == path


def test_run_path_source_is_the_given_file(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """The loader reads a temporary copy; the batch still names the file the caller gave."""
  path = str(_write(tmp_path, THREE_POSITIONS, ".pdb"))
  (batch,) = _run_path(monkeypatch, [path])
  assert str(batch.source) == path
  assert Path(batch.source).is_file()
