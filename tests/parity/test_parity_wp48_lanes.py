# ruff: noqa: S101
"""Offline WP48 evidence-tier CI lane & #2391 padded_length=512 axis tests."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import yaml

try:
  from bathos.registry.cli import _load_axis_entries
except ModuleNotFoundError:
  _load_axis_entries = None

if TYPE_CHECKING:
  from types import ModuleType

_REPO = Path(__file__).resolve().parents[2]
_WORKFLOW = _REPO / ".github" / "workflows" / "parity.yml"
_AXES_TOML = _REPO / "scripts" / "parity" / "wp48_evidence_axes.toml"
_E2E_SCRIPT = _REPO / "scripts" / "parity" / "e2e_run_api_parity.py"


def _load_e2e() -> ModuleType:
  spec = importlib.util.spec_from_file_location("e2e_run_api_parity_wp48", _E2E_SCRIPT)
  assert spec is not None
  assert spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  sys.modules["e2e_run_api_parity_wp48"] = mod
  spec.loader.exec_module(mod)
  return mod


def test_parity_workflow_adopts_wp48_fast_and_heavy_lanes() -> None:
  """parity.yml parses cleanly and separates fast (smoke/toy on PR) vs heavy (production_shape)."""
  raw = _WORKFLOW.read_text(encoding="utf-8")
  doc = yaml.safe_load(raw)
  assert isinstance(doc, dict)

  triggers = doc.get("on") if "on" in doc else doc.get(True)
  assert isinstance(triggers, dict)
  for expected_trigger in ("pull_request", "push", "schedule", "workflow_dispatch"):
    assert expected_trigger in triggers, f"missing trigger {expected_trigger!r}"

  lane_input = triggers["workflow_dispatch"]["inputs"]["lane"]
  assert lane_input["options"] == ["all", "fast", "heavy"]

  jobs = doc["jobs"]
  assert "parity-fast" in jobs
  assert "parity-heavy" in jobs

  fast = jobs["parity-fast"]
  assert fast["env"]["BTH_PARITY_LANE"] == "fast"
  assert fast["env"]["BTH_PARITY_TIERS"] == "smoke,toy"
  assert "production_shape" not in fast["env"]["BTH_PARITY_TIERS"]
  fast_if = str(fast["if"])
  assert "pull_request" in fast_if
  assert "inputs.lane != 'heavy'" in fast_if
  fast_runs = "\n".join(str(s.get("run", "")) for s in fast["steps"])
  assert "--tier parity_fast" in fast_runs
  assert '-m "parity_fast"' in fast_runs
  assert '--k "not heavy"' not in fast_runs
  assert '-k "not heavy"' not in fast_runs
  assert "not test_heavy_parity_assets_verify_when_reference_available" in fast_runs
  assert "--junitxml=parity-fast-report.xml" in fast_runs
  assert "--junitxml=parity-fast-manifest-report.xml" in fast_runs
  fast_upload_step = next(s for s in fast["steps"] if "upload-artifact" in str(s.get("uses", "")))
  upload_paths = str(fast_upload_step["with"]["path"])
  assert "parity-fast-report.xml" in upload_paths
  assert "parity-fast-manifest-report.xml" in upload_paths

  heavy = jobs["parity-heavy"]
  assert heavy["env"]["BTH_PARITY_LANE"] == "heavy"
  assert heavy["env"]["BTH_PARITY_TIERS"] == "production_shape"
  assert str(heavy["env"]["AMINX_PARITY_PADDED_LENGTH"]) == "512"
  heavy_if = str(heavy["if"])
  assert "pull_request" not in heavy_if
  assert "schedule" in heavy_if
  assert "workflow_dispatch" in heavy_if
  assert "inputs.lane != 'fast'" in heavy_if
  heavy_runs = "\n".join(str(s.get("run", "")) for s in heavy["steps"])
  assert "scripts/check_parity_prereqs.py" in heavy_runs
  assert "scripts/check_parity_assets.py --tier parity_heavy" in heavy_runs
  assert "tests/model/test_ligandmpnn_equivalence.py" in heavy_runs
  assert '-m "parity_heavy"' in heavy_runs


def test_wp48_evidence_axes_toml_declares_2391_padded_length_512() -> None:
  """wp48_evidence_axes.toml declares fast/heavy lanes and valid bathos AxisBounds for #2391."""
  assert _AXES_TOML.is_file(), f"missing {_AXES_TOML}"
  data = tomllib.loads(_AXES_TOML.read_text(encoding="utf-8"))

  lanes = data["lanes"]
  assert lanes["fast"]["tiers"] == ["smoke", "toy"]
  assert "pull_request" in lanes["fast"]["triggers"]
  assert lanes["heavy"]["tiers"] == ["production_shape"]
  assert "schedule" in lanes["heavy"]["triggers"]
  assert "workflow_dispatch" in lanes["heavy"]["triggers"]
  assert "pull_request" not in lanes["heavy"]["triggers"]

  axes = {ax["name"]: ax for ax in data["axis"]}
  assert "padded_length" in axes
  pad_ax = axes["padded_length"]
  assert pad_ax["kind"] == "length_bin"
  assert pad_ax["tier"] == "production_shape"
  assert pad_ax["values"] == [96, 512]
  assert pad_ax["toy_value"] == 96
  assert pad_ax["production_shape_value"] == 512
  assert "2391" in pad_ax["issue_ref"]

  # Validate strict bathos AxisBounds schema keys (shapes, padding_bins, batch_sizes, dataset_sha256)
  bounds = pad_ax["bounds"]
  allowed_bounds_keys = {"shapes", "padding_bins", "batch_sizes", "dataset_sha256"}
  assert set(bounds) <= allowed_bounds_keys
  assert bounds["shapes"] == {"padded_length": [512, 512]}
  assert bounds["padding_bins"] == [512]

  # When bathos.registry is importable, verify AxisEntry.from_dict / _load_axis_entries directly.
  if _load_axis_entries is not None:
    loaded = _load_axis_entries(str(_AXES_TOML))
    assert len(loaded) == 1
    assert loaded[0].name == "padded_length"
    assert loaded[0].bounds is not None
    assert loaded[0].bounds.shapes == {"padded_length": (512, 512)}
    assert loaded[0].bounds.padding_bins == (512,)


def test_e2e_run_api_parity_models_padded_length_512_axis_and_lanes(tmp_path: Path) -> None:
  """e2e_run_api_parity models #2391 padded_length=512, matches TOML, and tags aggregate cells."""
  mod = _load_e2e()
  toml_data = tomllib.loads(_AXES_TOML.read_text(encoding="utf-8"))
  pad_ax = next(ax for ax in toml_data["axis"] if ax["name"] == "padded_length")

  assert mod.PADDED_LENGTH_AXIS["name"] == pad_ax["name"]
  assert mod.PADDED_LENGTH_AXIS["kind"] == pad_ax["kind"]
  assert list(mod.PADDED_LENGTH_AXIS["values"]) == pad_ax["values"]
  assert mod.PADDED_LENGTH_AXIS["toy_value"] == pad_ax["toy_value"]
  assert mod.PADDED_LENGTH_AXIS["production_shape_value"] == pad_ax["production_shape_value"]
  assert mod.PADDED_LENGTH_AXIS["issue_ref"] == pad_ax["issue_ref"]
  assert list(mod.EVIDENCE_LANES["fast"]) == toml_data["lanes"]["fast"]["tiers"]
  assert list(mod.EVIDENCE_LANES["heavy"]) == toml_data["lanes"]["heavy"]["tiers"]

  assert mod.cell_axis_value("pmpnn__pad512")["padded_length"] == 512
  assert mod.cell_evidence_tier("pmpnn__pad512") == "production_shape"
  assert mod.cell_axis_value("pmpnn__base")["padded_length"] == 96
  assert mod.cell_evidence_tier("pmpnn__base") == "toy"
  assert mod.cell_evidence_tier("pmpnn__base", smoke=True) == "smoke"

  heavy_cells = mod.cells_for_lane("heavy")
  fast_cells = mod.cells_for_lane("fast")
  assert heavy_cells == ("pmpnn__pad512",)
  assert "pmpnn__pad512" not in fast_cells
  assert "pmpnn__base" in fast_cells
  assert "pmpnn__base" not in heavy_cells

  with pytest.raises(ValueError, match="unknown WP48 evidence lane"):
    mod.cells_for_lane("invalid_lane")

  # Verify aggregate() emits data_tier and padded_length on per-cell summaries (incl. smoke=True).
  def _write_cell(cell: str, *, smoke: bool = False) -> None:
    rec = {
      "cell": cell,
      "status": "ok",
      "code_commit": "abc123",
      "smoke": smoke,
      "protocol_version": 2,
      "passed": True,
      "lanes": {"T": {"passed": True}},
    }
    p = tmp_path / f"{cell}.json"
    p.write_text(json.dumps(rec), encoding="utf-8")
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    (tmp_path / f"{cell}.done").write_text(
      json.dumps({"cell": cell, "inputs_hash": "h", "result_sha256": digest, "status": "ok"}),
      encoding="utf-8",
    )

  for cell in (*mod.KNOB_CELLS, *mod.SCORE_CELLS):
    _write_cell(cell, smoke=(cell == "lmpnn__base"))
  agg = mod.aggregate(tmp_path)
  assert agg["cells"]["pmpnn__pad512"]["data_tier"] == "production_shape"
  assert agg["cells"]["pmpnn__pad512"]["padded_length"] == 512
  assert agg["cells"]["pmpnn__base"]["data_tier"] == "toy"
  assert agg["cells"]["pmpnn__base"]["padded_length"] == 96
  assert agg["cells"]["lmpnn__base"]["data_tier"] == "smoke"
  assert agg["cells"]["lmpnn__base"]["padded_length"] == 96
