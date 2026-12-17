"""The license rule table covers every hub row, never overwrites, and the manifest is licensed."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "manifests" / "hub_assets.v1.json"
_SPEC = importlib.util.spec_from_file_location(
  "apply_hub_asset_licenses", REPO / "scripts" / "weights" / "apply_hub_asset_licenses.py"
)
assert _SPEC is not None
assert _SPEC.loader is not None
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)


def _row(path: str, asset_class: str, license_: str | None = None, dest: str = "hub") -> dict[str, Any]:
  return {"paths": [path], "asset_class": asset_class, "dest": dest, "license": license_}


def test_every_hub_row_in_the_committed_manifest_has_a_license() -> None:
  rows = [a for a in json.loads(MANIFEST.read_text())["assets"] if a["dest"] == "hub"]
  assert rows
  unlicensed = [a["paths"][0] for a in rows if not a["license"]]
  assert not unlicensed, f"hub rows without a license: {unlicensed}"


def test_committed_licenses_agree_with_the_rule_table() -> None:
  for a in json.loads(MANIFEST.read_text())["assets"]:
    if a["dest"] == "hub" and a["asset_class"] in {"eqx_weights", "onnx_browser"}:
      assert script.license_for(a) == a["license"], a["paths"][0]


def test_applying_to_the_committed_manifest_is_a_no_op() -> None:
  doc = json.loads(MANIFEST.read_text())
  assert script.apply(doc) == 0


@pytest.mark.parametrize(
  ("path", "asset_class", "expected"),
  [
    ("src/aminx/model_params/proteinmpnn_v_48_020.eqx.zst", "eqx_weights", "MIT"),
    ("src/aminx/model_params/ligandmpnn_sc_v_32_002_16.eqx.zst", "eqx_weights", "MIT"),
    ("src/aminx/model_params/per_residue_label_membrane_mpnn_v_48_020.eqx.zst", "eqx_weights", "MIT"),
    ("src/aminx/model_params/antibmpnn_v_48_000.eqx.zst", "eqx_weights", "CC-BY-4.0"),
    ("release/browser/p07_decoder_L128.onnx", "onnx_browser", "MIT"),
    ("release/browser/protonpottsmpnn_energy_L128.onnx", "onnx_browser", "MIT"),
  ],
)
def test_rule_table_maps_families_to_their_upstream_license(
  path: str, asset_class: str, expected: str
) -> None:
  doc = {"assets": [_row(path, asset_class)]}
  assert script.apply(doc) == 1
  assert doc["assets"][0]["license"] == expected


def test_an_existing_different_license_is_an_error_not_an_overwrite() -> None:
  doc = {"assets": [_row("src/aminx/model_params/antibmpnn_v_48_000.eqx.zst", "eqx_weights", "MIT")]}
  with pytest.raises(ValueError, match="rule table says 'CC-BY-4.0'"):
    script.apply(doc)


def test_a_hub_row_no_rule_covers_is_an_error_not_a_default() -> None:
  doc = {"assets": [_row("src/aminx/model_params/newfamily_v_1.eqx.zst", "eqx_weights")]}
  with pytest.raises(ValueError, match="no rule covers it"):
    script.apply(doc)


def test_non_hub_rows_are_left_alone() -> None:
  doc = {"assets": [_row("outputs/x.npz", "npz_fixture", dest="git")]}
  assert script.apply(doc) == 0
  assert doc["assets"][0]["license"] is None
