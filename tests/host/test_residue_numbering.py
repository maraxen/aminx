"""``residue_numbering`` against the positions the original parsers give.

``tests/data/insertion_numbering/expected.json`` holds what ProteinMPNN's and LigandMPNN's own
parsers return for the antibody files there and for the small cases ``make_expected.py`` builds.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from aminx.io.parsing import parse_structure
from aminx.io.residue_numbering import (
  numbering_leaves_unchanged,
  pdb_numbers,
  renumber_protein,
  resolve_residue_numbering,
)

DATA = Path(__file__).parents[1] / "data" / "insertion_numbering"
EXPECTED = json.loads((DATA / "expected.json").read_text())["cases"]
_spec = importlib.util.spec_from_file_location("make_expected", DATA / "make_expected.py")
make_expected = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_expected)
RULES = ("proteinmpnn", "ligandmpnn")


def _path(name: str, tmp_path: Path) -> Path:
  if name not in make_expected.SYNTHETIC:
    return DATA / f"{name}.pdb"
  path = tmp_path / f"{name}.pdb"
  path.write_text(make_expected.synthetic_pdb(make_expected.SYNTHETIC[name]))
  return path


def _names(protein) -> list[str]:  # noqa: ANN001
  return [
    f"{protein.chain_ids[chain]}:{number}{code.strip()}"
    for chain, number, code in zip(
      np.asarray(protein.chain_index), pdb_numbers(protein), protein.insertion_codes, strict=True,
    )
  ]


def _relative(pairs) -> dict[str, int]:  # noqa: ANN001
  """Positions counted from the first residue of each chain: only differences are features."""
  first: dict[str, int] = {}
  return {name: p - first.setdefault(name.split(":")[0], p) for name, p in pairs}


#: The one case aminx cannot follow: its parser sorts the codes LigandMPNN reads in file order.
CASES = [
  (name, rule)
  for name in sorted(set(EXPECTED) - {"restart"})
  for rule in RULES
  if (name, rule) != ("descending", "ligandmpnn")
]


@pytest.mark.parametrize(("name", "rule"), CASES)
def test_positions_are_the_originals(name: str, rule: str, tmp_path: Path) -> None:
  protein = parse_structure(_path(name, tmp_path), residue_numbering=rule)
  ours = _relative(zip(_names(protein), np.asarray(protein.residue_index).tolist(), strict=True))
  assert ours == _relative(EXPECTED[name][rule])


@pytest.mark.parametrize("name", sorted(set(EXPECTED) - {"restart"}))
def test_printed_numbers_and_names_survive(name: str, tmp_path: Path) -> None:
  path = _path(name, tmp_path)
  printed = sorted(
    f"{line[21]}:{line[22:27].strip()}"
    for line in path.read_text().splitlines()
    if line.startswith("ATOM") and line[12:16].strip() == "CA"
  )
  assert sorted(_names(parse_structure(path))) == printed


@pytest.mark.parametrize("name", ["fab_1hil", "nanobody_5fwo", "fab_3hi1"])
def test_pdb_number_is_the_old_reading_and_nothing_else_changes(name: str) -> None:
  old = parse_structure(DATA / f"{name}.pdb", residue_numbering="pdb_number")
  new = parse_structure(DATA / f"{name}.pdb")
  assert getattr(old, "pdb_residue_index", None) is None
  assert len(set(zip(*np.asarray([old.chain_index, old.residue_index]).tolist(), strict=True))) < len(
    old.residue_index,
  )
  assert np.array_equal(old.residue_index, new.pdb_residue_index)
  assert np.array_equal(old.coordinates, new.coordinates)
  assert np.array_equal(old.aatype, new.aatype)


@pytest.mark.parametrize("rule", RULES)
def test_a_file_without_codes_is_returned_as_it_was(rule: str) -> None:
  old = parse_structure("tests/data/1ubq.pdb", residue_numbering="pdb_number")
  assert renumber_protein(old, rule) is old
  assert numbering_leaves_unchanged(["tests/data/1ubq.pdb"], rule)
  assert not numbering_leaves_unchanged([DATA / "fab_1hil.pdb"], rule)


def test_descending_codes_are_numbered_sorted_with_a_warning(tmp_path: Path) -> None:
  assert EXPECTED["descending"]["ligandmpnn"] != EXPECTED["descending"]["proteinmpnn"]
  path = _path("descending", tmp_path)
  with pytest.warns(UserWarning, match="not in sorted order"):
    protein = parse_structure(path, residue_numbering="ligandmpnn")
  ours = _relative(zip(_names(protein), np.asarray(protein.residue_index).tolist(), strict=True))
  assert ours == _relative(EXPECTED["descending"]["proteinmpnn"])


def test_restarted_numbering_is_refused_by_the_parser(tmp_path: Path) -> None:
  with pytest.raises(ValueError, match="reappeared non-contiguously"):
    parse_structure(_path("restart", tmp_path))


def test_family_defaults_and_unknown_values() -> None:
  assert resolve_residue_numbering(None, "proteinmpnn") == "proteinmpnn"
  assert resolve_residue_numbering(None, "thermompnn") == "proteinmpnn"
  assert resolve_residue_numbering(None, "ligandmpnn") == "ligandmpnn"
  assert resolve_residue_numbering(None, "membrane") == "ligandmpnn"
  with pytest.raises(ValueError, match="residue_numbering"):
    resolve_residue_numbering("kabat", "proteinmpnn")
  with pytest.raises(ValueError, match="residue_numbering"):
    parse_structure("tests/data/1ubq.pdb", residue_numbering="original")


FAB = str(DATA / "fab_1hil.pdb")


def _loaded(monkeypatch: pytest.MonkeyPatch, spec_class, **kwargs):  # noqa: ANN001, ANN202
  from aminx.host import prep

  monkeypatch.setattr(prep, "load_model", lambda *_a, **_k: {})
  stream, _ = prep.prep_protein_stream_and_model(spec_class(inputs=FAB, batch_size=1, **kwargs))
  (batch,) = list(stream)
  return batch


def _original(rule: str) -> list[int]:
  return list(_relative(EXPECTED["fab_1hil"][rule]).values())


@pytest.mark.parametrize("spec_name", ["SamplingSpecification", "ScoringSpecification",
                                       "JacobianSpecification"])
def test_the_run_stream_carries_the_positions(spec_name: str, monkeypatch) -> None:  # noqa: ANN001
  import aminx.run.specs as specs

  spec_class = getattr(specs, spec_name)
  extra = {"sequences_to_score": ["A"]} if spec_name == "ScoringSpecification" else {}
  new = _loaded(monkeypatch, spec_class, **extra)
  old = _loaded(monkeypatch, spec_class, residue_numbering="pdb_number", **extra)
  # The fixture's chains are A then B, each counted from its own start in the comparison.
  present = np.asarray(new.atom_mask).reshape(-1, 37).sum(-1) > 0
  chains = np.asarray(new.chain_index).reshape(-1)[present]
  values = np.asarray(new.residue_index).reshape(-1)[present]
  got = np.concatenate([values[chains == c] - values[chains == c][0] for c in np.unique(chains)])
  assert sorted(got.tolist()) == sorted(_original("proteinmpnn"))
  assert getattr(old, "pdb_residue_index", None) is None
  assert np.array_equal(new.pdb_residue_index, old.residue_index)


def test_a_residue_label_selects_the_same_rows_under_every_rule(monkeypatch) -> None:  # noqa: ANN001
  from aminx.run.specs import SamplingSpecification
  from aminx.utils.autoregression import resolve_tie_groups

  groups = []
  for numbering in ("proteinmpnn", "ligandmpnn", "pdb_number"):
    batch = _loaded(monkeypatch, SamplingSpecification, residue_numbering=numbering)
    # Residue 100 of the heavy chain is one of several with that number; 110 comes after them.
    spec = SamplingSpecification(inputs=FAB, tied_positions=[((0, 10), (1, 110))])
    groups.append(np.asarray(resolve_tie_groups(spec, batch)).tolist())
  assert groups[0] == groups[1] == groups[2]
  assert len(set(groups[0])) == len(groups[0]) - 1


def test_the_training_loaders_carry_the_positions() -> None:
  from aminx.training import trainer
  from aminx.training.specs import TrainingSpecification

  for numbering, expect_new in ((None, True), ("pdb_number", False)):
    spec = TrainingSpecification(
      inputs=[FAB], validation_data=[FAB], batch_size=1, residue_numbering=numbering,
    )
    for loader in trainer._create_dataloaders(spec):  # noqa: SLF001
      (batch,) = list(loader)
      assert (getattr(batch, "pdb_residue_index", None) is not None) is expect_new


@pytest.mark.parametrize(
  ("kwargs", "match"),
  [
    ({"residue_numbering": "kabat"}, "residue_numbering"),
    ({"residue_numbering": "pdb_number", "use_preprocessed": True}, "preprocessed"),
    ({"residue_numbering": "pdb_number", "model_family": "fampnn"}, "not a setting"),
  ],
)
def test_refused_settings(kwargs: dict, match: str) -> None:
  from aminx.run.specs import SamplingSpecification

  with pytest.raises(ValueError, match=match):
    SamplingSpecification(inputs=FAB, **kwargs)


def test_the_campaign_hash_follows_the_setting() -> None:
  from aminx.host.campaign import compute_unit_input_hash
  from aminx.run.spec_json import run_specification_to_json_dict
  from aminx.run.specs import SamplingSpecification

  plain = SamplingSpecification(inputs=[FAB])
  old = SamplingSpecification(inputs=[FAB], residue_numbering="pdb_number")
  assert "residue_numbering" not in json.dumps(run_specification_to_json_dict(plain))
  payload = {"inputs": [FAB], "model_family": "proteinmpnn", "checkpoint_id": "proteinmpnn_v_48_020"}
  assert compute_unit_input_hash(payload)[0] == compute_unit_input_hash(
    {**payload, "residue_numbering": None},
  )[0]
  assert compute_unit_input_hash(payload)[0] != compute_unit_input_hash(
    {**payload, "residue_numbering": "pdb_number"},
  )[0]
  assert old.residue_numbering == "pdb_number"


def test_a_preprocessed_output_without_the_setting_has_the_printed_numbers(tmp_path: Path) -> None:
  from aminx.training.dataloading import preprocess

  metadata = tmp_path / "out.jsonl"
  metadata.write_text(json.dumps({"id": "s", "status": "success"}) + "\n")
  check = preprocess._check_resumed_setting  # noqa: SLF001
  check(metadata, "residue_numbering", "pdb_number")
  with pytest.raises(ValueError, match="pdb_number"):
    check(metadata, "residue_numbering", "proteinmpnn")


@pytest.mark.parametrize(("numbering", "expect_new"), [(None, True), ("pdb_number", False)])
def test_preprocessing_parses_with_the_setting(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, numbering: str | None, expect_new: bool,  # noqa: FBT001
) -> None:
  from aminx.training.dataloading import preprocess

  seen = []

  def parse(path: Path, **kwargs: object) -> None:
    kept = {k: kwargs[k] for k in ("altloc", "residue_reading", "residue_numbering")}
    seen.append(parse_structure(path, **kept))
    raise RuntimeError

  monkeypatch.setattr(preprocess, "parse_structure", parse)
  source = tmp_path / "f.pqr"
  source.write_text(Path(FAB).read_text())
  spec = preprocess.PreprocessingSpecification(
    input_dir=tmp_path, output_file=tmp_path / "o.array_record", residue_numbering=numbering,
  )
  preprocess._worker_process_protein((source, spec, tmp_path))  # noqa: SLF001
  assert [getattr(p, "pdb_residue_index", None) is not None for p in seen] == [expect_new]


@pytest.mark.parametrize("numbering", [None, "pdb_number"])
def test_the_campaign_plan_command_passes_the_setting(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, numbering: str | None,
) -> None:
  from aminx.host import campaign

  seen = []
  monkeypatch.setattr(
    campaign, "write_campaign_manifest", lambda **kwargs: seen.append(kwargs["base_spec"]),
  )
  given = [] if numbering is None else ["--residue-numbering", numbering]
  campaign.main(
    ["plan", "--inputs", FAB, "--campaign-id", "c", "--output-root", str(tmp_path),
     "--manifest-path", str(tmp_path / "m.json"),
     "--designs-per-library-type", "1", "--samples-chunk-size", "1", *given],
  )
  assert [spec.residue_numbering for spec in seen] == [numbering]



@pytest.mark.parametrize("command", ["sample", "score", "jacobian", "inspect"])
def test_the_command_line_writes_the_setting_into_the_spec(command: str) -> None:
  from typer.testing import CliRunner

  from aminx.cli import app

  extra = ["--sequences-to-score", "A"] if command == "score" else []
  runner = CliRunner()
  tail = [f"emit-{command}", "--inputs", FAB, *extra]
  plain = runner.invoke(app, ["spec", *tail])
  old = runner.invoke(app, ["spec", "--residue-numbering", "pdb_number", *tail])
  assert old.exit_code == 0, old.output
  assert "residue_numbering" not in plain.output
  assert '"residue_numbering": "pdb_number"' in old.output


@pytest.mark.parametrize("numbering_family", [{}, {"model_family": "ligandmpnn",
                                                   "checkpoint_id": "ligandmpnn_v_32_010_25"}])
@pytest.mark.parametrize("pass_mode", ["intra", "inter"])
def test_a_mixed_batch_has_each_files_own_positions(
  monkeypatch: pytest.MonkeyPatch, numbering_family: dict, pass_mode: str,
) -> None:
  from aminx.host import prep
  from aminx.run.specs import SamplingSpecification

  monkeypatch.setattr(prep, "load_model", lambda *_a, **_k: {})
  files = [FAB, str(DATA.parent / "1ubq.pdb")]

  def positions(inputs: list[str], **kwargs: object) -> list[np.ndarray]:
    spec = SamplingSpecification(
      inputs=inputs, batch_size=len(inputs), **numbering_family, **kwargs,
    )
    stream, _ = prep.prep_protein_stream_and_model(spec)
    (batch,) = list(stream)
    values = np.asarray(batch.residue_index)
    values = values.reshape(-1, values.shape[-1])
    present = np.asarray(batch.atom_mask).reshape(*values.shape, -1).sum(-1) > 0
    return [values[i][present[i]] for i in range(len(values))]

  alone = [positions([f])[0] for f in files]
  together = positions(files, pass_mode=pass_mode)
  expected = [np.concatenate(alone)] if pass_mode == "inter" else alone
  assert len(together) == len(expected)
  assert all(np.array_equal(a, b) for a, b in zip(together, expected, strict=True))


@pytest.mark.parametrize(
  ("spec_name", "family", "extra", "accepted"),
  [
    ("JacobianSpecification", "pottsmpnn", {}, True),
    ("InspectionSpecification", "protonpottsmpnn", {}, True),
    ("ScoringSpecification", "pottsmpnn", {"output_kind": "nll"}, True),
    ("ScoringSpecification", "pottsmpnn", {"output_kind": "logits"}, True),
    ("SamplingSpecification", "pottsmpnn", {}, False),
    ("ScoringSpecification", "lasermpnn", {"output_kind": "nll"}, False),
  ],
)
def test_which_potts_routes_take_the_setting(
  spec_name: str, family: str, extra: dict, accepted: bool,  # noqa: FBT001
) -> None:
  import aminx.run.specs as specs

  checkpoint = {
    "pottsmpnn": "pottsmpnn_vanilla_20",
  }.get(family)
  kwargs = {"inputs": FAB, "model_family": family, "residue_numbering": "pdb_number", **extra}
  if checkpoint:
    kwargs["checkpoint_id"] = checkpoint
  if spec_name == "ScoringSpecification":
    kwargs["sequences_to_score"] = ["A"]
  if accepted:
    assert getattr(specs, spec_name)(**kwargs).residue_numbering == "pdb_number"
  else:
    with pytest.raises(ValueError, match="residue_numbering"):
      getattr(specs, spec_name)(**kwargs)


def test_selected_chains_refuse_the_setting() -> None:
  from aminx.families.frustra_mpnn.driver import FrustraMPNNDriver

  with pytest.raises(ValueError, match="chains"):
    FrustraMPNNDriver().prepare_structure(FAB, chains="A", residue_numbering="pdb_number")
