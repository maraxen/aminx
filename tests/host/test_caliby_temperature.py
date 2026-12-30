"""A temperature of 0.1 given to Caliby is used; only an unset one means ``potts_temperature``."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from aminx.families.caliby.driver import _resolve_sampling_temperatures
from aminx.host import campaign
from aminx.run.options import CalibyOptions
from aminx.run.spec_json import run_specification_from_json_dict, run_specification_to_json_dict
from aminx.run.specs import SamplingSpecification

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
