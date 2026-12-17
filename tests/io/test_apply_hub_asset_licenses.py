"""The license rule table covers every hub row, never overwrites, and the manifest is licensed."""

from __future__ import annotations

import importlib.util
import json
import re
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


# Written out by hand from the upstream licenses (see the script docstring), NOT derived from the
# script's rule table, so a wrong table cannot make these pass.
EXPECTED_WEIGHT_LICENSES = {
  "antibmpnn_v_48_000.eqx.zst": "CC-BY-4.0",
  "antibmpnn_v_48_010.eqx.zst": "CC-BY-4.0",
  "antibmpnn_v_48_020.eqx.zst": "CC-BY-4.0",
  "antibmpnn_v_48_030.eqx.zst": "CC-BY-4.0",
  "global_label_membrane_mpnn_v_48_020.eqx.zst": "MIT",
  "per_residue_label_membrane_mpnn_v_48_020.eqx.zst": "MIT",
  "ligandmpnn_sc_v_32_002_16.eqx.zst": "MIT",
  "ligandmpnn_v_32_005_25.eqx.zst": "MIT",
  "ligandmpnn_v_32_010_25.eqx.zst": "MIT",
  "ligandmpnn_v_32_020_25.eqx.zst": "MIT",
  "ligandmpnn_v_32_030_25.eqx.zst": "MIT",
  "proteinmpnn_v_48_002.eqx.zst": "MIT",
  "proteinmpnn_v_48_010.eqx.zst": "MIT",
  "proteinmpnn_v_48_020.eqx.zst": "MIT",
  "proteinmpnn_v_48_030.eqx.zst": "MIT",
  "solublempnn_v_48_002.eqx.zst": "MIT",
  "solublempnn_v_48_010.eqx.zst": "MIT",
  "solublempnn_v_48_020.eqx.zst": "MIT",
  "solublempnn_v_48_030.eqx.zst": "MIT",
}
# Family of each hub ONNX graph, by file-name prefix, with how many there are. All are MIT.
EXPECTED_ONNX_FAMILIES = {"p07": 10, "pottsmpnn": 8, "protonpotts": 20, "protonpottsmpnn": 4}


def _hub_rows(asset_class: str) -> list[dict[str, Any]]:
  doc = json.loads(MANIFEST.read_text())
  return [a for a in doc["assets"] if a["dest"] == "hub" and a["asset_class"] == asset_class]


def test_weight_licenses_match_an_independent_table() -> None:
  actual = {Path(a["paths"][0]).name: a["license"] for a in _hub_rows("eqx_weights")}
  assert actual == EXPECTED_WEIGHT_LICENSES


def test_onnx_licenses_and_family_counts_match_an_independent_table() -> None:
  rows = _hub_rows("onnx_browser")
  assert {a["license"] for a in rows} == {"MIT"}
  counts: dict[str, int] = {}
  for a in rows:
    match = re.match(r"(p07|pottsmpnn|protonpottsmpnn|protonpotts)_", Path(a["paths"][0]).name)
    assert match, a["paths"][0]
    counts[match.group(1)] = counts.get(match.group(1), 0) + 1
  assert counts == EXPECTED_ONNX_FAMILIES


def test_every_hub_weight_checkpoint_is_named_in_the_notice_file() -> None:
  """Each license recorded in the manifest is backed by a notice that names the checkpoint."""
  notice = (REPO / "NOTICE-weights.md").read_text(encoding="utf-8")
  missing = [
    checkpoint
    for checkpoint in (
      Path(a["paths"][0]).name.removesuffix(".eqx.zst") for a in _hub_rows("eqx_weights")
    )
    if f"`{checkpoint}`" not in notice
  ]
  assert not missing, f"checkpoints with a manifest license but no NOTICE-weights.md entry: {missing}"


def test_notice_states_the_same_antibmpnn_license_as_the_manifest() -> None:
  notice = (REPO / "NOTICE-weights.md").read_text(encoding="utf-8")
  antib = [a for a in _hub_rows("eqx_weights") if "antibmpnn_" in a["paths"][0]]
  assert {a["license"] for a in antib} == {"CC-BY-4.0"}
  assert "weights: CC BY 4.0" in notice
  assert "CC BY 4.0 / MIT" not in notice


def test_committed_manifest_is_byte_identical_to_the_scripts_serialisation() -> None:
  """The script rewrites the whole file, so its serialiser must reproduce the committed bytes."""
  text = MANIFEST.read_text(encoding="utf-8")
  assert json.dumps(json.loads(text), indent=2) + "\n" == text


def test_main_restores_the_committed_bytes_after_licenses_are_removed(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  doc = json.loads(MANIFEST.read_text())
  stripped = 0
  for a in doc["assets"]:
    if a["dest"] == "hub" and a["asset_class"] in {"eqx_weights", "onnx_browser"}:
      a["license"] = None
      stripped += 1
  assert stripped == 61
  target = tmp_path / "hub_assets.v1.json"
  target.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
  monkeypatch.setattr("sys.argv", ["apply_hub_asset_licenses.py", str(target)])

  assert script.main() == 0

  assert target.read_text(encoding="utf-8") == MANIFEST.read_text(encoding="utf-8")


def test_every_hub_row_in_the_committed_manifest_has_a_license() -> None:
  rows = [a for a in json.loads(MANIFEST.read_text())["assets"] if a["dest"] == "hub"]
  assert rows
  unlicensed = [a["paths"][0] for a in rows if not a["license"]]
  assert not unlicensed, f"hub rows without a license: {unlicensed}"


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
