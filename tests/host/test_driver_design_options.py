# ruff: noqa: S101
"""A family driver never drops a design option without a message.

The drivers are the real registered ones; only ``load`` is replaced, so no weights are read. A
call that reaches ``load`` passed the option check.
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from aminx.cli import app
from aminx.host import design_options as design
from aminx.families.frustra_mpnn.driver import FrustraMPNNDriver
from aminx.families.frustra_mpnn.model import FrustraMPNN
from aminx.families.thermo_mpnn.driver import ThermoMPNNDriver
from aminx.families.thermo_mpnn.model import ThermoMPNN
from aminx.host import campaign, pack_shim
from aminx.host.campaign import plan_campaign_manifest, run_manifest_row
from aminx.host.family_driver import DRIVER_BACKED_FAMILY_MODULES
from aminx.host.runner import _family_driver_for, sample, score
from aminx.run import options as run_options
from aminx.run.options import CalibyOptions, PottsMPNNOptions
from aminx.run.spec_json import run_specification_to_json_dict
from aminx.run.specs import SamplingSpecification, ScoringSpecification, Specs
from tests.host._strict_compare import assert_differs, assert_same

PDB = str(Path(__file__).parents[1] / "data" / "1ubq.pdb")
SAMPLERS = ("pottsmpnn", "protonpottsmpnn", "lasermpnn", "caliby", "fampnn")
ALL_FAMILIES = (*SAMPLERS, "thermompnn", "frustrampnn")


class _Loaded(Exception):  # noqa: N818
  """Raised in place of loading weights."""


def _spec_kwargs(family: str) -> dict[str, Any]:
  kwargs: dict[str, Any] = {"inputs": PDB, "model_family": family}
  if family == "caliby":
    kwargs["checkpoint_id"] = "caliby"
  if family == "fampnn":
    kwargs["checkpoint_id"] = "fampnn_0_3"
  return kwargs


def _driver(family: str) -> Any:  # noqa: ANN401
  driver = _family_driver_for(SamplingSpecification(**_spec_kwargs(family)))
  assert driver is not None
  return driver


@pytest.fixture
def no_load(monkeypatch: pytest.MonkeyPatch) -> None:
  """Replace every driver's ``load`` with a sentinel."""

  def load(_self: Any, _spec: Any) -> Any:  # noqa: ANN401
    raise _Loaded

  for family in ALL_FAMILIES:
    monkeypatch.setattr(type(_driver(family)), "load", load)


def _sample_cases() -> list[Any]:
  bias = np.zeros((21,), np.float32)
  bias[0] = 1.0
  values: dict[str, Any] = {
    "bias": bias,
    "fixed_positions": [1, 2],
    "fixed_mask": np.ones((76,), np.int32),
    "tied_positions": [(1, 2)],
    "state_weights": [0.5, 0.5],
    "multi_state_strategy": "geometric_mean",
    "tie_group_map": [0, 0, 1],
    "chain_id": "A",
    "altloc": "occupancy",
    "pssm_multi": 0.5,
    "backbone_noise": 0.2,
    "temperature": 0.7,
    "num_samples": 3,
    "ligand_conditioning": True,
    "sample_start": 4,
  }
  honoured = {
    "pottsmpnn": {
      "bias",
      "fixed_positions",
      "tied_positions",
      "backbone_noise",
      "temperature",
      "num_samples",
    },
    "protonpottsmpnn": {"backbone_noise", "num_samples"},
    "lasermpnn": {
      "bias",
      "fixed_positions",
      "backbone_noise",
      "temperature",
      "num_samples",
      "ligand_conditioning",
    },
    "caliby": {"temperature", "num_samples"},
    "fampnn": {"bias", "fixed_positions", "fixed_mask", "temperature", "num_samples"},
  }
  for numbered in ("pottsmpnn", "lasermpnn", "caliby", "fampnn"):
    honoured[numbered].add("sample_start")
  cases = []
  for family in SAMPLERS:
    for name, value in values.items():
      cases.append(
        pytest.param(family, name, value, name in honoured[family], id=f"{family}-{name}"),
      )
  return cases


@pytest.mark.parametrize(("family", "name", "value", "allowed"), _sample_cases())
def test_sample_refuses_what_it_would_drop(
  no_load: None,  # noqa: ARG001
  family: str,
  name: str,
  value: Any,  # noqa: ANN401
  allowed: bool,  # noqa: FBT001
) -> None:
  spec = SamplingSpecification(**_spec_kwargs(family), **{name: value})
  if allowed:
    with pytest.raises(_Loaded):
      sample(spec)
    return
  with pytest.raises(ValueError, match=name) as raised:
    sample(spec)
  assert _driver(family).name in str(raised.value)


@pytest.mark.parametrize("family", SAMPLERS)
def test_sample_defaults_are_never_refused(no_load: None, family: str) -> None:  # noqa: ARG001
  with pytest.raises(_Loaded):
    sample(SamplingSpecification(**_spec_kwargs(family)))


@pytest.mark.parametrize("family", SAMPLERS)
def test_explicit_defaults_are_not_refused(no_load: None, family: str) -> None:  # noqa: ARG001
  """What the CLI and a spec file fill in."""
  spec = SamplingSpecification(
    **_spec_kwargs(family),
    model_weights="original",
    model_version="v_48_020",
    backbone_noise=(0.0,),
    pass_mode="intra",
    multi_state_temperature=1.0,
    altloc="first",
    omit_aa=(),
    bias=np.zeros((21,), np.float32),
    fixed_positions=[],
  )
  with pytest.raises(_Loaded):
    sample(spec)


@pytest.mark.parametrize(
  ("family", "kwargs", "name"),
  [
    ("pottsmpnn", {"output_kind": "energy", "tied_positions": [(1, 2)]}, "tied_positions"),
    ("pottsmpnn", {"output_kind": "energy", "temperature": 2.0}, "temperature"),
    ("pottsmpnn", {"output_kind": "ddg", "sequences_to_score": ["AAA"]}, "sequences_to_score"),
    ("pottsmpnn", {"output_kind": "energy", "chain_id": "A"}, "chain_id"),
    ("protonpottsmpnn", {"output_kind": "energy", "chain_id": "A"}, "chain_id"),
    ("lasermpnn", {"output_kind": "nll", "fixed_mask": np.ones((3,)), "sequences_to_score": ["AAA"]}, "fixed_mask"),
    ("caliby", {"output_kind": "energy", "backbone_noise": 0.1}, "backbone_noise"),
    ("fampnn", {"output_kind": "nll", "backbone_noise": 0.1, "sequences_to_score": ["AAA"]}, "backbone_noise"),
    ("thermompnn", {"output_kind": "ddg", "chain_id": "A"}, "chain_id"),
    ("frustrampnn", {"output_kind": "frustration", "chain_id": "A"}, "chain_id"),
  ],
)
def test_score_refuses_what_it_would_drop(
  no_load: None,  # noqa: ARG001
  family: str,
  kwargs: dict[str, Any],
  name: str,
) -> None:
  with pytest.raises(ValueError, match=name):
    score(ScoringSpecification(**_spec_kwargs(family), **kwargs))


def test_unread_family_field_is_refused(no_load: None) -> None:  # noqa: ARG001
  spec = SamplingSpecification(
    **_spec_kwargs("pottsmpnn"),
    potts_mpnn=PottsMPNNOptions(emit_dense_hJ=True),
  )
  with pytest.raises(ValueError, match="emit_dense_hJ"):
    sample(spec)


def test_an_own_default_block_is_accepted(no_load: None) -> None:  # noqa: ARG001
  with pytest.raises(_Loaded):
    sample(SamplingSpecification(**_spec_kwargs("caliby"), caliby=CalibyOptions()))


def test_packer_checkpoint_refuses_sample_count(no_load: None) -> None:  # noqa: ARG001
  spec = SamplingSpecification(
    inputs=PDB,
    model_family="caliby",
    checkpoint_id="caliby_packer_000",
    num_samples=4,
  )
  with pytest.raises(ValueError, match="num_samples"):
    sample(spec)


@pytest.mark.parametrize(
  ("family", "block", "options"),
  [
    ("pottsmpnn", "potts_mpnn", PottsMPNNOptions(skip_gaps=True)),
  ],
)
def test_shared_scoring_path_refuses_the_family_block(
  family: str,
  block: str,
  options: Any,  # noqa: ANN401
) -> None:
  spec = ScoringSpecification(
    **_spec_kwargs(family),
    output_kind="nll",
    sequences_to_score=["AAA"],
    **{block: options},
  )
  with pytest.raises(ValueError, match=block):
    score(spec)


@pytest.mark.parametrize("family", ["pottsmpnn", "lasermpnn"])
@pytest.mark.parametrize("positions", [[500], [-1]])
def test_drivers_refuse_positions_they_used_to_skip(family: str, positions: list[int]) -> None:
  if family == "lasermpnn":
    pytest.importorskip("prody")
  spec = SamplingSpecification(**_spec_kwargs(family), fixed_positions=positions)
  with pytest.raises(ValueError, match="fixed_positions"):
    list(_driver(family).batches(spec))


@pytest.mark.parametrize(("designs", "chunk_size"), [(1, 1), (2, 2), (4, 2)])
def test_planned_campaign_row(
  no_load: None,  # noqa: ARG001
  tmp_path: Path,
  designs: int,
  chunk_size: int,
) -> None:
  """Every planned row of a multi-design driver arm passes the option check."""
  rows = plan_campaign_manifest(
    base_spec=SamplingSpecification(inputs=[PDB]),
    campaign_id="c",
    designs_per_library_type=designs,
    samples_chunk_size=chunk_size,
    output_root=str(tmp_path),
    git_sha="0" * 40,
    git_provenance_source="explicit",
    backends=["pottsmpnn", "lasermpnn"],
  )
  assert len(rows) == 2 * (designs // chunk_size)
  for index in range(len(rows)):
    with pytest.raises(_Loaded):
      run_manifest_row(rows, row_index=index)


def test_positions_outside_the_structure_are_refused() -> None:
  assert design.check_positions([0, 4], 5, "fixed_positions", "x") == [0, 4]
  for bad in ([5], [-1], [1.5], np.array([True, False])):
    with pytest.raises(ValueError, match="fixed_positions"):
      design.check_positions(bad, 5, "fixed_positions", "x")


def test_a_driver_without_declarations_is_refused() -> None:
  """Fail closed: a new driver must declare before it may accept a set option."""

  class Undeclared:
    name = "undeclared"

  spec = SamplingSpecification(inputs=PDB, chain_id="A")
  with pytest.raises(ValueError, match="chain_id"):
    design.refuse_unhonoured_options(Undeclared(), spec, "sample")


def test_stand_in_driver_runs_at_defaults() -> None:
  class Undeclared:
    name = "undeclared"

  design.refuse_unhonoured_options(Undeclared(), SamplingSpecification(inputs=PDB), "sample")


# The three tests below fail when something new has no decision.


def test_every_specification_field_has_a_place() -> None:
  fields = {
    item.name for cls in (*Specs.__args__,) for item in dataclasses.fields(cls)
  }
  catalogued = design.catalogued_fields()
  assert fields - catalogued == set(), "add to OPTIONS or NOT_DESIGN_FIELDS"
  assert catalogued - fields == set(), "stale entry"
  option_fields = {name for option in design.OPTIONS.values() for name in option.fields}
  assert option_fields & set(design.NOT_DESIGN_FIELDS) == set()


def test_every_driver_decides_every_option() -> None:
  assert set(ALL_FAMILIES) == set(DRIVER_BACKED_FAMILY_MODULES)
  for family in ALL_FAMILIES:
    names = _driver(family).design_support.names()
    assert sorted(set(design.OPTIONS) - set(names)) == [], family
    assert sorted(set(names) - set(design.OPTIONS)) == [], family
    assert sorted({name for name in names if names.count(name) > 1}) == [], family


def test_every_family_option_field_is_read() -> None:
  """A field in a family options block that nothing reads must be refused by name."""
  root = Path(run_options.__file__).parents[1]
  classes = {
    node.name: [item.target.id for item in node.body if isinstance(item, ast.AnnAssign)]
    for node in ast.parse(Path(run_options.__file__).read_text(encoding="utf-8")).body
    if isinstance(node, ast.ClassDef)
  }
  blocks = {
    "PottsMPNNOptions": "potts_mpnn",
    "ProtonPottsOptions": "protonpotts",
    "LaserOptions": "laser",
    "CalibyOptions": "caliby",
    "FAMPNNOptions": "fampnn",
    "ThermoMPNNOptions": "thermo",
  }
  sources = [
    (str(path), path.read_text(encoding="utf-8"))
    for path in root.rglob("*.py")
    if path.name not in ("options.py", "design_options.py")
  ]
  unread = [
    name
    for cls, key in blocks.items()
    for name in classes[cls]
    if not any(f".{name}" in text or f'"{name}"' in text for path, text in sources if key in path)
  ]
  assert [name for name in unread if name not in design.OPTIONS] == []


@pytest.mark.parametrize("family", SAMPLERS)
def test_campaign_row_values_are_not_refused(no_load: None, family: str) -> None:  # noqa: ARG001
  """What the campaign planners write on a single-chunk row of a driver-backed arm."""
  spec = SamplingSpecification(
    **_spec_kwargs(family),
    campaign_mode=True,
    return_logits=False,
    ligand_conditioning=family == "lasermpnn",  # LASErMPNN rows say the ligand is read
    sidechain_conditioning=False,
    grid_mode=True,
    job_id="job",
    chunk_id=0,
    num_samples=1,
    sample_start=0,
    sample_count=1,
  )
  with pytest.raises(_Loaded):
    sample(spec)


def _later_chunk(family: str) -> SamplingSpecification:
  return SamplingSpecification(
    **_spec_kwargs(family),
    grid_mode=True,
    job_id="job",
    chunk_id=1,
    num_samples=4 if family != "protonpottsmpnn" else 1,
    sample_start=4,
    sample_count=4 if family != "protonpottsmpnn" else 1,
  )


@pytest.mark.parametrize("family", ["pottsmpnn", "lasermpnn", "caliby", "fampnn"])
def test_a_later_chunk_runs(no_load: None, family: str) -> None:  # noqa: ARG001
  with pytest.raises(_Loaded):
    sample(_later_chunk(family))


def test_a_later_chunk_is_refused_with_one_design_per_call(no_load: None) -> None:  # noqa: ARG001
  with pytest.raises(ValueError, match="sample_start"):
    sample(_later_chunk("protonpottsmpnn"))


@pytest.mark.parametrize("family", SAMPLERS)
@pytest.mark.parametrize("command", ["sample", "score"])
def test_cli_defaults_reach_the_driver(no_load: None, family: str, command: str) -> None:  # noqa: ARG001
  args = ["run", "--model-family", family, command, "--inputs", PDB]
  if command == "score":
    kind = "nll" if family in ("lasermpnn", "fampnn") else "energy"
    args += ["--output-kind", kind, "--sequences-to-score", "A" * 76]
  result = CliRunner().invoke(app, args)
  assert isinstance(result.exception, _Loaded), (result.exit_code, result.output, result.exception)


@pytest.mark.parametrize("family", SAMPLERS)
def test_cli_refuses_a_chain_choice(no_load: None, family: str) -> None:  # noqa: ARG001
  result = CliRunner().invoke(
    app,
    ["run", "--model-family", family, "--chain-id", "A", "sample", "--inputs", PDB],
  )
  assert isinstance(result.exception, ValueError), (result.output, result.exception)
  assert "chain_id" in str(result.exception)


_THERMO_DROPPED = {
  "chain_id": "A",
  "omit_aa": ("A",),
  "fixed_positions": [1, 2],
  "backbone_noise": 0.2,
  "temperature": 0.7,
  "tied_positions": [(1, 2)],
}


def _thermo_plan(tmp_path: Path, **extra: Any) -> list[dict]:  # noqa: ANN401
  return plan_campaign_manifest(
    base_spec=SamplingSpecification(inputs=PDB, **extra),
    campaign_id="t",
    designs_per_library_type=1,
    samples_chunk_size=1,
    output_root=tmp_path,
    backends=["thermompnn"],
  )


@pytest.mark.parametrize("name", sorted(_THERMO_DROPPED))
def test_a_thermompnn_arm_refuses_at_planning(name: str, tmp_path: Path) -> None:
  with pytest.raises(ValueError, match=name):
    _thermo_plan(tmp_path, **{name: _THERMO_DROPPED[name]})


@pytest.mark.parametrize("name", sorted(_THERMO_DROPPED))
def test_a_stored_thermompnn_row_is_refused_when_run(
  name: str,
  tmp_path: Path,
  no_load: None,  # noqa: ARG001
) -> None:
  (row,) = _thermo_plan(tmp_path)
  value = _THERMO_DROPPED[name]
  encoded = run_specification_to_json_dict(SamplingSpecification(inputs=PDB, **{name: value}))
  old = {**row, "sampling_spec": {**row["sampling_spec"], name: encoded[name]}}
  with pytest.raises(ValueError, match=name):
    run_manifest_row([old], row_index=0)


def test_a_default_thermompnn_row_still_runs(tmp_path: Path, no_load: None) -> None:  # noqa: ARG001
  rows = _thermo_plan(tmp_path)
  with pytest.raises(_Loaded):
    run_manifest_row(rows, row_index=0)


def _packed_thermo(tmp_path: Path, **extra: Any) -> None:  # noqa: ANN401
  """The pack runner's family dispatch on a stored ThermoMPNN row."""
  (row,) = _thermo_plan(tmp_path)
  encoded = run_specification_to_json_dict(SamplingSpecification(inputs=PDB, **extra))
  unsaved = {"output_path": None, "output_zarr_path": None, "output_h5_path": None}
  stored = {**row["sampling_spec"], **{name: encoded[name] for name in extra}, **unsaved}
  pack_shim._run_worker(  # noqa: SLF001
    SamplingSpecification(**stored),
    tmp_path / "partial",
    is_multistate=False,
  )


@pytest.mark.parametrize("name", sorted(_THERMO_DROPPED))
def test_the_pack_runner_refuses_what_a_thermompnn_row_would_drop(
  name: str,
  tmp_path: Path,
  no_load: None,  # noqa: ARG001
) -> None:
  with pytest.raises(ValueError, match=name):
    _packed_thermo(tmp_path, **{name: _THERMO_DROPPED[name]})


def test_the_pack_runner_runs_a_default_thermompnn_row(tmp_path: Path, no_load: None) -> None:  # noqa: ARG001
  with pytest.raises(_Loaded):
    _packed_thermo(tmp_path)


INSERTED = str(Path(__file__).parents[1] / "data" / "insertion_numbering" / "nanobody_5fwo.pdb")


@pytest.fixture
def random_models(monkeypatch: pytest.MonkeyPatch) -> None:
  """Small random ThermoMPNN and FrustraMPNN models in place of the published weights."""
  import jax  # noqa: PLC0415

  models = {
    ThermoMPNNDriver: ThermoMPNN(key=jax.random.PRNGKey(0)),
    FrustraMPNNDriver: FrustraMPNN(key=jax.random.PRNGKey(0)),
  }
  for driver, model in models.items():
    monkeypatch.setattr(driver, "load", lambda _self, _spec, _model=model: _model)


def _arrays(result: Any) -> dict[str, np.ndarray]:  # noqa: ANN401
  (structure,) = result["structures"].values()
  return {name: np.asarray(value) for name, value in structure["arrays"].items()}


def _score_inserted(family: str, numbering: str | None) -> np.ndarray:
  kind = "ddg" if family == "thermompnn" else "frustration"
  spec = ScoringSpecification(
    inputs=INSERTED,
    model_family=family,
    output_kind=kind,
    residue_numbering=numbering,
  )
  return _arrays(score(spec))["ddg" if family == "thermompnn" else "frustration_scores"]


@pytest.mark.parametrize("route", ["manifest", "pack"])
def test_a_thermompnn_row_that_scores_nothing_raises(
  route: str,
  tmp_path: Path,
  random_models: None,  # noqa: ARG001
) -> None:
  unreadable = tmp_path / "no_atoms.pdb"
  unreadable.write_text("REMARK no coordinates\nEND\n", encoding="utf-8")
  rows = plan_campaign_manifest(
    base_spec=SamplingSpecification(inputs=str(unreadable)),
    campaign_id="t",
    designs_per_library_type=1,
    samples_chunk_size=1,
    output_root=tmp_path / "out",
    backends=["thermompnn"],
  )
  unsaved = {"output_path": None, "output_zarr_path": None, "output_h5_path": None}
  with pytest.raises((ValueError, RuntimeError), match="No ThermoMPNN structure was scored. input 0"):
    if route == "manifest":
      run_manifest_row(rows, row_index=0)
    else:
      pack_shim._run_worker(  # noqa: SLF001
        SamplingSpecification(**{**rows[0]["sampling_spec"], **unsaved}),
        tmp_path / "partial",
        is_multistate=False,
      )


@pytest.mark.parametrize("family", ["thermompnn", "frustrampnn"])
def test_residue_numbering_is_honoured(family: str, random_models: None) -> None:  # noqa: ARG001
  usual = _score_inserted(family, None)
  assert_same(_score_inserted(family, "proteinmpnn"), usual, "proteinmpnn")
  assert_differs(_score_inserted(family, "pdb_number"), usual, "pdb_number")


def _thermo_rows(route: str, numbering: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> np.ndarray:
  """Scores of a planned ThermoMPNN arm on the input with insertion codes."""
  rows = plan_campaign_manifest(
    base_spec=SamplingSpecification(inputs=INSERTED, residue_numbering=numbering),
    campaign_id="t",
    designs_per_library_type=1,
    samples_chunk_size=1,
    output_root=tmp_path,
    backends=["thermompnn"],
  )
  module = campaign if route == "manifest" else pack_shim
  seen: list[Any] = []

  def recording(spec: Any) -> Any:  # noqa: ANN401
    seen.append(score(spec))
    return seen[-1]

  monkeypatch.setattr(module, "score", recording)
  if route == "manifest":
    run_manifest_row(rows, row_index=0)
  else:
    unsaved = {"output_path": None, "output_zarr_path": None, "output_h5_path": None}
    pack_shim._run_worker(  # noqa: SLF001
      SamplingSpecification(**{**rows[0]["sampling_spec"], **unsaved}),
      tmp_path / "partial",
      is_multistate=False,
    )
  (result,) = seen
  return _arrays(result)["ddg"]


@pytest.mark.parametrize("route", ["manifest", "pack"])
def test_a_thermompnn_row_carries_residue_numbering(
  route: str,
  random_models: None,  # noqa: ARG001
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  for numbering in ("proteinmpnn", "pdb_number"):
    got = _thermo_rows(route, numbering, tmp_path / numbering, monkeypatch)
    assert_same(got, _score_inserted("thermompnn", numbering), numbering)
  assert_differs(
    _score_inserted("thermompnn", "pdb_number"),
    _score_inserted("thermompnn", "proteinmpnn"),
    "ddg",
  )


@pytest.mark.parametrize("family", ["thermompnn", "frustrampnn"])
@pytest.mark.parametrize("numbering", ["proteinmpnn", "pdb_number"])
def test_residue_numbering_is_refused_for_an_input_parsed_already(
  family: str,
  numbering: str,
  random_models: None,  # noqa: ARG001
) -> None:
  """A mapping carries its own ``residue_index``, so the setting could not change it."""
  parsed = ThermoMPNNDriver().prepare_structure(INSERTED)
  kind = "ddg" if family == "thermompnn" else "frustration"
  common = {"inputs": [parsed], "model_family": family, "output_kind": kind}
  assert score(ScoringSpecification(**common))["structures"]
  with pytest.raises(ValueError, match="residue_index"):
    score(ScoringSpecification(residue_numbering=numbering, **common))


@pytest.mark.parametrize("route", ["manifest", "pack"])
@pytest.mark.parametrize("field", ["model_local_path", "checkpoint_registry_path"])
def test_a_thermompnn_row_carries_the_given_weights(
  field: str,
  route: str,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  mine = tmp_path / "mine.eqx"
  mine.write_bytes(b"weights")
  rows = plan_campaign_manifest(
    base_spec=SamplingSpecification(inputs=PDB, **{field: str(mine)}),
    campaign_id="t",
    designs_per_library_type=1,
    samples_chunk_size=1,
    output_root=tmp_path,
    backends=["thermompnn"],
  )
  seen: list[Any] = []

  def load(_self: Any, spec: Any) -> Any:  # noqa: ANN401
    seen.append(str(getattr(spec, field)))
    raise _Loaded

  monkeypatch.setattr(ThermoMPNNDriver, "load", load)
  if route == "manifest":
    with pytest.raises(_Loaded):
      run_manifest_row(rows, row_index=0)
  else:
    unsaved = {"output_path": None, "output_zarr_path": None, "output_h5_path": None}
    with pytest.raises(_Loaded):
      pack_shim._run_worker(  # noqa: SLF001
        SamplingSpecification(**{**rows[0]["sampling_spec"], **unsaved}),
        tmp_path / "partial",
        is_multistate=False,
      )
  assert seen == [str(mine)]
