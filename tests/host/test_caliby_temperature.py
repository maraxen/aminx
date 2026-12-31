"""An unset temperature means the family's own; a given one is used or refused, never dropped."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from aminx.families.caliby.driver import _resolve_sampling_temperatures
from aminx.families.protonpotts_mpnn.driver import ProtonPottsDriver
from aminx.host import campaign
from aminx.host.runner import sample
from aminx.run.options import CalibyOptions, ProtonPottsOptions
from aminx.run.spec_json import run_specification_from_json_dict, run_specification_to_json_dict
from aminx.run.specs import SamplingSpecification
from tests.host._strict_compare import assert_differs, assert_same

PDB = str(Path(__file__).resolve().parents[1] / "data" / "1ubq.pdb")


def _used(spec: SamplingSpecification) -> list[float]:
  return _resolve_sampling_temperatures(spec, spec.caliby or CalibyOptions())


def _spec(**extra: object) -> SamplingSpecification:
  return SamplingSpecification(inputs=PDB, model_family="caliby", **extra)


def test_unset_is_the_potts_temperature() -> None:
  assert _used(_spec()) == [0.01]
  assert _used(_spec(caliby=CalibyOptions(potts_temperature=0.05))) == [0.05]


def test_an_explicit_value_is_used() -> None:
  spec = _spec(temperature=0.1)
  assert _used(spec) == [0.1]
  assert _used(replace(spec, num_samples=2)) == [0.1]


def test_unset_stays_unset_through_replace() -> None:
  later = replace(_spec(), caliby=CalibyOptions(potts_temperature=0.05))
  assert _used(later) == [0.05]
  assert _used(replace(SamplingSpecification(inputs=PDB), model_family="caliby")) == [0.01]


def test_explicit_value_conflicting_with_the_options_is_refused() -> None:
  with pytest.raises(ValueError, match="Conflicting Caliby sampling temperatures"):
    _used(_spec(temperature=0.1, caliby=CalibyOptions(potts_temperature=0.5)))


def test_other_families_keep_their_defaults() -> None:
  assert SamplingSpecification(inputs=PDB).temperature == (0.1,)
  assert SamplingSpecification(inputs=PDB, model_family="lasermpnn").temperature == (None,)


@pytest.mark.parametrize(("given", "written"), [({}, 0.01), ({"temperature": 0.1}, 0.1)])
def test_the_value_survives_json(given: dict[str, float], written: float) -> None:
  payload = json.loads(json.dumps(run_specification_to_json_dict(_spec(**given))))
  assert payload["temperature"] == [written]
  assert _used(run_specification_from_json_dict(payload)) == [written]


@pytest.mark.parametrize(("given", "written"), [({}, 0.01), ({"temperature": 0.1}, 0.1)])
def test_a_campaign_arm_keeps_the_difference(
  given: dict[str, float],
  written: float,
  tmp_path: Path,
) -> None:
  (row,) = campaign.plan_campaign_manifest(
    base_spec=SamplingSpecification(inputs=PDB, **given),
    campaign_id="t",
    designs_per_library_type=1,
    samples_chunk_size=1,
    output_root=tmp_path,
    backends=["caliby"],
  )
  assert row["sampling_spec"]["temperature"] == [written]
  assert [float(value) for value in row["temperature"]] == [written]


_OWN = {"caliby": 0.01, "protonpottsmpnn": 0.05}


def _family_spec(family: str, **extra: object) -> SamplingSpecification:
  if family == "caliby":
    extra.setdefault("checkpoint_id", "caliby")
  return SamplingSpecification(inputs=PDB, model_family=family, **extra)


@pytest.mark.parametrize("source", ["proteinmpnn", "caliby", "protonpottsmpnn"])
@pytest.mark.parametrize(
  "target",
  ["proteinmpnn", "pottsmpnn", "lasermpnn", "caliby", "protonpottsmpnn"],
)
def test_an_unset_temperature_follows_the_family(source: str, target: str) -> None:
  later = replace(_family_spec(source), model_family=target, checkpoint_id=None)
  assert later.temperature == (_OWN.get(target, 0.1),)


@pytest.mark.parametrize("family", ["proteinmpnn", "pottsmpnn", "lasermpnn"])
def test_a_caliby_base_leaves_other_arms_at_their_temperature(family: str, tmp_path: Path) -> None:
  rows = campaign.plan_campaign_manifest(
    base_spec=_spec(),
    campaign_id="t",
    designs_per_library_type=1,
    samples_chunk_size=1,
    output_root=tmp_path,
    backends=[family],
  )
  assert rows
  for row in rows:
    assert row["sampling_spec"]["temperature"] == [0.1]


def _designs(spec: SamplingSpecification) -> object:
  return sample(spec)["sequences"]


def test_proteinmpnn_from_a_caliby_specification_samples_as_usual() -> None:
  common = {"inputs": PDB, "num_samples": 8, "random_seed": 3}
  plain = SamplingSpecification(**common)
  caliby = SamplingSpecification(model_family="caliby", checkpoint_id="caliby", **common)
  moved = replace(caliby, model_family="proteinmpnn", checkpoint_id=plain.checkpoint_id)
  usual = _designs(plain)
  assert_same(_designs(moved), usual, "sequences")
  assert_differs(_designs(replace(plain, temperature=0.01)), usual, "sequences")


class _Loaded(Exception):  # noqa: N818
  """Raised in place of loading weights."""


@pytest.fixture
def no_load(monkeypatch: pytest.MonkeyPatch) -> None:
  def load(_self: object, _spec: object) -> object:
    raise _Loaded

  monkeypatch.setattr(ProtonPottsDriver, "load", load)


@pytest.mark.parametrize("given", [0.1, 0.2])
def test_protonpotts_refuses_a_temperature_it_would_not_use(given: float, no_load: None) -> None:  # noqa: ARG001
  with pytest.raises(ValueError, match="does not apply temperature"):
    sample(_family_spec("protonpottsmpnn", temperature=given))


@pytest.mark.parametrize(
  "extra",
  [{}, {"temperature": 0.05}, {"protonpotts": ProtonPottsOptions(temperature=0.2)}],
)
def test_protonpotts_runs_its_own_temperature(extra: dict[str, object], no_load: None) -> None:  # noqa: ARG001
  spec = _family_spec("protonpottsmpnn", **extra)
  payload = json.loads(json.dumps(run_specification_to_json_dict(spec)))
  for each in (spec, run_specification_from_json_dict(payload)):
    with pytest.raises(_Loaded):
      sample(each)


def test_a_protonpotts_arm_writes_the_temperature_it_runs(
  tmp_path: Path,
  no_load: None,  # noqa: ARG001
) -> None:
  (row,) = campaign.plan_campaign_manifest(
    base_spec=SamplingSpecification(inputs=PDB),
    campaign_id="t",
    designs_per_library_type=1,
    samples_chunk_size=1,
    output_root=tmp_path,
    backends=["protonpottsmpnn"],
  )
  assert row["sampling_spec"]["temperature"] == [0.05]
  unsaved = {"output_path": None, "output_zarr_path": None, "output_h5_path": None}
  with pytest.raises(_Loaded):
    sample(SamplingSpecification(**{**row["sampling_spec"], **unsaved}))
