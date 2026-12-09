# ruff: noqa: S101
"""Offline WP48 evidence-tier CI lane & #2391 padded_length=512 axis tests."""

from __future__ import annotations

import importlib.util
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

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

  jobs = doc["jobs"]
  assert "parity-fast" in jobs
  assert "parity-heavy" in jobs

  fast = jobs["parity-fast"]
  assert fast["env"]["BTH_PARITY_LANE"] == "fast"
  assert fast["env"]["BTH_PARITY_TIERS"] == "smoke,toy"
  assert "production_shape" not in fast["env"]["BTH_PARITY_TIERS"]
  assert "pull_request" in str(fast["if"])
  fast_runs = "\n".join(str(s.get("run", "")) for s in fast["steps"])
  assert "--tier parity_fast" in fast_runs
  assert "parity_fast" in fast_runs

  heavy = jobs["parity-heavy"]
  assert heavy["env"]["BTH_PARITY_LANE"] == "heavy"
  assert heavy["env"]["BTH_PARITY_TIERS"] == "production_shape"
  assert str(heavy["env"]["AMINX_PARITY_PADDED_LENGTH"]) == "512"
  heavy_if = str(heavy["if"])
  assert "pull_request" not in heavy_if
  assert "schedule" in heavy_if
  assert "workflow_dispatch" in heavy_if
  heavy_runs = "\n".join(str(s.get("run", "")) for s in heavy["steps"])
  assert "scripts/check_parity_prereqs.py" in heavy_runs
  assert "scripts/check_parity_assets.py --tier parity_heavy" in heavy_runs
  assert "tests/model/test_ligandmpnn_equivalence.py" in heavy_runs
  assert '-m "parity_heavy"' in heavy_runs


def test_wp48_evidence_axes_toml_declares_2391_padded_length_512() -> None:
  """wp48_evidence_axes.toml declares fast/heavy lanes and #2391 padded_length=512."""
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
  assert pad_ax["values"] == [96, 512]
  assert pad_ax["toy_value"] == 96
  assert pad_ax["production_shape_value"] == 512
  assert "2391" in pad_ax["issue_ref"]
  assert pad_ax["bounds"]["padded_length"] == [512, 512]


def test_e2e_run_api_parity_models_padded_length_512_axis_and_lanes() -> None:
  """e2e_run_api_parity models #2391 padded_length=512 in production_shape heavy lane."""
  mod = _load_e2e()
  assert mod.PADDED_LENGTH_AXIS["name"] == "padded_length"
  assert mod.PADDED_LENGTH_AXIS["values"] == (96, 512)
  assert mod.PADDED_LENGTH_AXIS["production_shape_value"] == 512
  assert "2391" in mod.PADDED_LENGTH_AXIS["issue_ref"]

  assert mod.cell_axis_value("pmpnn__pad512")["padded_length"] == 512
  assert mod.cell_evidence_tier("pmpnn__pad512") == "production_shape"
  assert mod.cell_axis_value("pmpnn__base")["padded_length"] == 96
  assert mod.cell_evidence_tier("pmpnn__base") == "toy"
  assert mod.cell_evidence_tier("pmpnn__base", smoke=True) == "smoke"

  heavy_cells = mod.cells_for_lane("heavy")
  fast_cells = mod.cells_for_lane("fast")
  assert "pmpnn__pad512" in heavy_cells
  assert "pmpnn__pad512" not in fast_cells
  assert "pmpnn__base" in fast_cells
  assert "pmpnn__base" not in heavy_cells
