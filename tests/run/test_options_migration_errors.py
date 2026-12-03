# ruff: noqa: S101
"""Migration error tests for removed FAMPNNOptions and AntiBMPNNOptions keys (#3427)."""

from __future__ import annotations

import pytest

from aminx.run.options import AntiBMPNNOptions, FAMPNNOptions, ThermoMPNNOptions
from aminx.run.spec_json import (
  SpecJSONDecodeError,
  options_from_json_value,
  run_specification_from_json_dict,
  run_specification_to_json_dict,
)
from aminx.run.specs import SamplingSpecification, ScoringSpecification


@pytest.mark.parametrize(
  ("legacy_key", "legacy_value", "expected_hint"),
  [
    ("sigma_min", 0.002, "scn_timestep_mode"),
    ("sigma_max", 80.0, "scn_timestep_mode"),
    ("rho", 7.0, "scn_timestep_mode"),
    ("pack_each_step", True, "seq_only"),
  ],
)
def test_fampnn_removed_option_key_raises_migration_value_error(
  legacy_key: str,
  legacy_value: object,
  expected_hint: str,
) -> None:
  """Decoding a removed FAMPNNOptions key raises a descriptive ValueError/SpecJSONDecodeError."""
  with pytest.raises(ValueError) as exc_info:
    options_from_json_value(FAMPNNOptions, {legacy_key: legacy_value})
  assert isinstance(exc_info.value, SpecJSONDecodeError)
  msg = str(exc_info.value)
  assert "Removed FAMPNNOptions field(s)" in msg
  assert legacy_key in msg
  assert expected_hint in msg


def test_fampnn_removed_option_key_through_spec_json_dict() -> None:
  """A saved SamplingSpecification JSON with legacy FAMPNN keys raises migration guidance."""
  spec = SamplingSpecification(inputs="test.pdb", model_family="fampnn")
  payload = run_specification_to_json_dict(spec)
  payload["fampnn"] = {"num_seq_steps": 8, "sigma_min": 0.002, "pack_each_step": False}
  with pytest.raises(SpecJSONDecodeError) as exc_info:
    run_specification_from_json_dict(payload)
  msg = str(exc_info.value)
  assert "sigma_min" in msg
  assert "pack_each_step" in msg
  assert "seq_only" in msg


def test_fampnn_mixed_removed_and_unknown_keys_reports_both() -> None:
  """When both removed and typo keys are present, both are named in the error."""
  with pytest.raises(SpecJSONDecodeError) as exc_info:
    options_from_json_value(FAMPNNOptions, {"rho": 7.0, "bogus_key": 1})
  msg = str(exc_info.value)
  assert "rho" in msg
  assert "bogus_key" in msg


@pytest.mark.parametrize(
  ("legacy_key", "legacy_value", "expected_hint"),
  [
    ("checkpoint_id", "antibmpnn_v_48_000", "RunSpecification.checkpoint_id"),
    ("cdr_scheme", "chothia", "cdr_bias"),
    ("heavy_chain_id", "H", "ProteinMPNN"),
    ("light_chain_id", "L", "ProteinMPNN"),
    ("cdr_bias_weight", 1.0, "make_cdr_bias_logit_transform"),
    ("compute_descriptors", True, "design_descriptors"),
  ],
)
def test_antibmpnn_removed_option_key_raises_migration_value_error(
  legacy_key: str,
  legacy_value: object,
  expected_hint: str,
) -> None:
  """Decoding a removed AntiBMPNNOptions key raises a descriptive ValueError/SpecJSONDecodeError."""
  with pytest.raises(ValueError) as exc_info:
    options_from_json_value(AntiBMPNNOptions, {legacy_key: legacy_value})
  assert isinstance(exc_info.value, SpecJSONDecodeError)
  msg = str(exc_info.value)
  assert "Removed AntiBMPNNOptions field(s)" in msg
  assert legacy_key in msg
  assert expected_hint in msg


def test_fampnn_and_antibmpnn_current_defaults_and_valid_decode() -> None:
  """Current FAMPNNOptions step defaults (100/50) and valid AntiBMPNNOptions decode cleanly."""
  fampnn = options_from_json_value(FAMPNNOptions, {})
  assert fampnn == FAMPNNOptions()
  assert fampnn.num_seq_steps == 100
  assert fampnn.num_scn_steps == 50

  ab = options_from_json_value(AntiBMPNNOptions, {"descriptor_start": 102, "descriptor_end": 106})
  assert ab == AntiBMPNNOptions(descriptor_start=102, descriptor_end=106)


def test_thermompnn_new_knobs_spec_json_round_trip() -> None:
  """ThermoMPNNOptions chains, threshold, and ss_penalty round-trip cleanly via spec JSON."""
  opts = ThermoMPNNOptions(
    mode="double",
    distance_threshold=6.5,
    chains=("B", "A"),
    threshold=-0.5,
    ss_penalty=True,
  )
  spec = ScoringSpecification(
    inputs="test.pdb",
    model_family="thermompnn",
    output_kind="ddg",
    sequences_to_score=[],
    thermompnn=opts,
  )
  encoded = run_specification_to_json_dict(spec)
  assert encoded["thermompnn"]["chains"] == ["B", "A"]
  assert encoded["thermompnn"]["threshold"] == -0.5
  assert encoded["thermompnn"]["ss_penalty"] is True
  decoded = run_specification_from_json_dict(encoded)
  assert decoded == spec
  assert isinstance(decoded.thermompnn, ThermoMPNNOptions)
  assert decoded.thermompnn.chains == ("B", "A")
  assert decoded.thermompnn.threshold == -0.5
  assert decoded.thermompnn.ss_penalty is True
