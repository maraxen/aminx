# ruff: noqa: S101
"""LigandMPNN does not leave out a ligand in the structure file without being told to."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from aminx.cli import app
from aminx.families.laser_mpnn.driver import LASErMPNN, LaserDriver
from aminx.host import runner
from aminx.host.ligand_context_check import context_residue_names
from aminx.run.options import LaserOptions
from aminx.run.specs import SamplingSpecification, ScoringSpecification
from tests.host._strict_compare import assert_differs
from tests.host.test_score_ligand_channel import _write_synthetic_ligand

PROTEIN = Path(__file__).parents[1] / "data" / "1ubq.pdb"


class _Loaded(Exception):  # noqa: N818
  """Raised in place of loading the model."""


@pytest.fixture
def no_load(monkeypatch: pytest.MonkeyPatch) -> None:
  def load(*_args: Any, **_kwargs: Any) -> Any:  # noqa: ANN401
    raise _Loaded

  monkeypatch.setattr(runner, "prep_protein_stream_and_model", load)


def _atom(name: str, resname: str, element: str, occupancy: float = 1.0, chain: str = "A") -> str:
  name = name if len(name) == 4 else f" {name}"
  return (
    f"HETATM{900:5d} {name:<4} {resname:>3} {chain}{900:4d}    "
    f"{1.0:8.3f}{2.0:8.3f}{3.0:8.3f}{occupancy:6.2f}{0.0:6.2f}          {element:>2}"
  )


def _pdb(tmp_path: Path, *extra: str) -> Path:
  lines = [line for line in PROTEIN.read_text().splitlines() if line.startswith("ATOM")]
  path = tmp_path / "input.pdb"
  path.write_text("\n".join([*lines, *extra, "END"]) + "\n")
  return path


CASES = {
  "ligand": ([_atom("C1", "LIG", "C")], True),
  "ion": ([_atom("ZN", "ZN", "ZN")], True),
  "protein_only": ([], False),
  "water": ([_atom("O", "HOH", "O")], False),
  "modified_residue": ([_atom("CA", "MSE", "C"), _atom("SE", "MSE", "SE")], False),
  "amino_acid_without_ca": ([_atom("CB", "ALA", "C")], True),
  "hydrogen_only": ([_atom("H1", "LIG", "H")], False),
  "zero_occupancy": ([_atom("C1", "LIG", "C", occupancy=0.0)], False),
}


def _spec(kind: str, path: Path, **kwargs: Any) -> Any:  # noqa: ANN401
  kwargs.setdefault("model_family", "ligandmpnn")
  kwargs.setdefault("checkpoint_id", "ligandmpnn_v_32_010_25")
  if kind == "sample":
    return SamplingSpecification(inputs=str(path), **kwargs)
  return ScoringSpecification(inputs=str(path), sequences_to_score=["A" * 76], **kwargs)


def _call(kind: str, spec: Any) -> None:  # noqa: ANN401
  (runner.sample if kind == "sample" else runner.score)(spec)


@pytest.mark.parametrize("kind", ["sample", "score"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_refused_only_when_the_file_holds_context_atoms(
  no_load: None,  # noqa: ARG001
  tmp_path: Path,
  kind: str,
  case: str,
) -> None:
  extra, refused = CASES[case]
  spec = _spec(kind, _pdb(tmp_path, *extra))
  if refused:
    with pytest.raises(ValueError, match="ligand_context_path") as raised:
      _call(kind, spec)
    assert "ligand_conditioning=False" in str(raised.value)
  else:
    with pytest.raises(_Loaded):
      _call(kind, spec)


@pytest.mark.parametrize("kind", ["sample", "score"])
@pytest.mark.parametrize(
  "said",
  [{"ligand_conditioning": False}, {"ligand_conditioning": True}, {"ligand_context_path": "x.npz"}],
)
def test_a_stated_choice_is_not_refused(
  no_load: None,  # noqa: ARG001
  tmp_path: Path,
  kind: str,
  said: dict[str, Any],
) -> None:
  spec = _spec(kind, _pdb(tmp_path, *CASES["ligand"][0]), **said)
  with pytest.raises(_Loaded):
    _call(kind, spec)


def test_proteinmpnn_is_not_refused(no_load: None, tmp_path: Path) -> None:  # noqa: ARG001
  spec = _spec(
    "sample",
    _pdb(tmp_path, *CASES["ligand"][0]),
    model_family="proteinmpnn",
    checkpoint_id="proteinmpnn_v_48_020",
  )
  with pytest.raises(_Loaded):
    runner.sample(spec)


def test_an_unselected_chain_does_not_count(tmp_path: Path) -> None:
  path = _pdb(tmp_path, _atom("C1", "LIG", "C", chain="B"))
  assert context_residue_names(path) == ["LIG"]
  assert context_residue_names(path, "A") == []


def test_mmcif(tmp_path: Path) -> None:
  path = tmp_path / "input.cif"
  tags = (
    "group_PDB",
    "type_symbol",
    "label_atom_id",
    "label_comp_id",
    "auth_asym_id",
    "auth_seq_id",
    "occupancy",
  )
  path.write_text(
    "data_x\nloop_\n"
    + "".join(f"_atom_site.{tag}\n" for tag in tags)
    + "ATOM C CA ALA A 1 1.0\nHETATM O O HOH A 2 1.0\nHETATM C C1 LIG A 3 1.0\n#\n",
  )
  assert context_residue_names(path) == ["LIG"]


@pytest.mark.parametrize("case", sorted(CASES))
def test_agrees_with_the_reference_selection(tmp_path: Path, case: str) -> None:
  """The reference's rule, run through ProDy itself."""
  prody = pytest.importorskip("prody")
  prody.confProDy(verbosity="none")
  path = _pdb(tmp_path, *CASES[case][0])
  atoms = prody.parsePDB(str(path)).select("occupancy > 0")
  other = atoms.select("not protein and not water")
  elements = [] if other is None else [e.upper() for e in other.getElements()]
  reference = any(element not in ("", "H", "D", "X") for element in elements)
  assert bool(context_residue_names(path)) == reference


@pytest.mark.parametrize(
  ("flags", "outcome"),
  [([], ValueError), (["--no-ligand-conditioning"], _Loaded)],
)
def test_score_cli_has_both_ways_out(
  no_load: None,  # noqa: ARG001
  tmp_path: Path,
  flags: list[str],
  outcome: type[Exception],
) -> None:
  args = ["run", "--model-family", "ligandmpnn", "--checkpoint-id", "ligandmpnn_v_32_010_25"]
  args += ["score", "--inputs", str(_pdb(tmp_path, *CASES["ligand"][0]))]
  args += ["--sequences-to-score", "A" * 76, *flags]
  result = CliRunner().invoke(app, args)
  assert isinstance(result.exception, outcome), (result.output, result.exception)


@pytest.mark.parametrize("extra", [{}, {"return_loss_xy": True}])
def test_score_refuses_a_ligand_file_with_conditioning_off(
  no_load: None,  # noqa: ARG001
  tmp_path: Path,
  extra: dict[str, Any],
) -> None:
  spec = _spec(
    "score",
    _pdb(tmp_path),
    ligand_context_path="x.npz",
    ligand_conditioning=False,
    **extra,
  )
  with pytest.raises(ValueError, match="ligand_conditioning=False"):
    runner.score(spec)


def test_score_cli_refuses_a_ligand_file_with_conditioning_off(
  no_load: None,  # noqa: ARG001
  tmp_path: Path,
) -> None:
  args = ["run", "--model-family", "ligandmpnn", "--checkpoint-id", "ligandmpnn_v_32_010_25"]
  args += ["score", "--inputs", str(_pdb(tmp_path)), "--sequences-to-score", "A" * 76]
  args += ["--ligand-context-path", "x.npz", "--no-ligand-conditioning"]
  result = CliRunner().invoke(app, args)
  assert isinstance(result.exception, ValueError), (result.output, result.exception)


def _laser(kind: str, **extra: Any) -> Any:  # noqa: ANN401
  cls = SamplingSpecification if kind == "sample" else ScoringSpecification
  if kind == "score":
    extra["sequences_to_score"] = ["A" * 76]
  return cls(inputs=str(PROTEIN), model_family="lasermpnn", **extra)


@pytest.fixture
def no_laser_load(monkeypatch: pytest.MonkeyPatch) -> None:
  def load(_self: Any, _spec: Any) -> Any:  # noqa: ANN401
    raise _Loaded

  monkeypatch.setattr(LaserDriver, "load", load)


@pytest.mark.parametrize("kind", ["sample", "score"])
def test_laser_refuses_conditioning_false(no_laser_load: None, kind: str) -> None:  # noqa: ARG001
  with pytest.raises(ValueError, match="ignore_ligand"):
    _call(kind, _laser(kind, ligand_conditioning=False))


@pytest.mark.parametrize("kind", ["sample", "score"])
@pytest.mark.parametrize(
  "extra",
  [
    {},
    {"ligand_conditioning": True},
    {"ligand_conditioning": False, "laser": LaserOptions(ignore_ligand=True)},
    {"laser": LaserOptions(ignore_ligand=True)},
  ],
)
def test_laser_accepts_what_it_does(no_laser_load: None, kind: str, extra: dict[str, Any]) -> None:  # noqa: ARG001
  with pytest.raises(_Loaded):
    _call(kind, _laser(kind, **extra))


@pytest.mark.slow
@pytest.mark.requires_weights
def test_the_ligand_path_changes_the_ligandmpnn_score(tmp_path: Path) -> None:
  """Why the pair above is refused: the path is read, so False would not have left it out."""
  from aminx.host._sampling_helper import _canonical_structure_ids_for_spec  # noqa: PLC0415

  free = _spec("score", PROTEIN, max_length=128)
  path = tmp_path / "ligand.npz"
  _write_synthetic_ligand(path, _canonical_structure_ids_for_spec(free)[0])
  given = _spec("score", PROTEIN, max_length=128, ligand_context_path=str(path))
  assert_differs(runner.score(given)["scores"], runner.score(free)["scores"], "scores")


def _laser_scores(path: Path, model: Path, **extra: Any) -> Any:  # noqa: ANN401
  spec = ScoringSpecification(
    inputs=str(path),
    model_family="lasermpnn",
    model_local_path=str(model),
    sequences_to_score=["A" * 76],
    **extra,
  )
  (structure,) = runner.score(spec)["structures"].values()
  return structure["arrays"]


def bound_structure(tmp_path: Path) -> Path:
  """The protein of ``PROTEIN`` with three ligand carbons next to it."""
  atoms = [line for line in PROTEIN.read_text().splitlines() if line.startswith("ATOM")]
  x, y, z = (float(atoms[1][i : i + 8]) for i in (30, 38, 46))
  ligand = [
    f"HETATM{900 + i:5d}  C{i}  LIG A 900    {x + 2 + i:8.3f}{y:8.3f}{z:8.3f}"
    f"{1.0:6.2f}{0.0:6.2f}           C"
    for i in range(1, 4)
  ]
  path = tmp_path / "bound.pdb"
  path.write_text("\n".join([*atoms, *ligand, "END"]) + "\n")
  return path


def test_the_ligand_changes_the_laser_score(tmp_path: Path) -> None:
  """Why False is refused unless ``laser.ignore_ligand`` is set: the ligand is read."""
  import equinox as eqx  # noqa: PLC0415
  import jax  # noqa: PLC0415

  model = tmp_path / "laser.eqx"
  eqx.tree_serialise_leaves(model, LASErMPNN(key=jax.random.PRNGKey(0)))
  path = bound_structure(tmp_path)
  read = _laser_scores(path, model)
  left_out = _laser_scores(path, model, laser=LaserOptions(ignore_ligand=True))
  changed = [name for name in read if not np.array_equal(read[name], left_out[name])]
  assert changed, sorted(read)
  assert_differs(read[changed[0]], left_out[changed[0]], changed[0])
