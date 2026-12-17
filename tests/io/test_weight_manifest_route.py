"""Checkpoint-id resolution goes through the hub-assets manifest when it can, and only then.

The manifest pins each uploaded file at the commit it was uploaded in, which is not always the
global ``HF_REVISION``. These tests hold the rules for using it: a wheel (no manifest) and an
unlisted checkpoint keep the legacy route, an explicit revision keeps the legacy route, a manifest
that disagrees with the checkout or with the downloaded bytes is refused, and the bytes that are
deserialised are the bytes that were hashed. The Hub is faked; no network, no LFS content.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from aminx.io import weights as weights_mod
from aminx.io.weights import (
  HF_REVISION,
  HUB_ASSETS_MANIFEST_ENV,
  REVISION_ENV,
  WEIGHTS_DIR_ENV,
  _load_weight_bytes,
  _resolve_weight_path,
  weight_provenance,
)

# Captured at import, before the autouse fixture in conftest.py replaces it for each test.
_REAL_MANIFEST_OR_NONE = weights_mod._manifest_or_none

NAME = "proteinmpnn_v_48_002.eqx.zst"
REPO_PATH = f"src/aminx/model_params/{NAME}"
ROW_REVISION = "b" * 40
WEIGHTS = b"the real weights"


def _sha(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest()


def _pointer(oid: str) -> bytes:
  return f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize 16\n".encode()


def _row(**over: Any) -> dict[str, Any]:
  base: dict[str, Any] = {
    "paths": [REPO_PATH],
    "asset_class": "eqx_weights",
    "dest": "hub",
    "decision": "D1",
    "rationale": "test",
    "lfs_sha256": _sha(WEIGHTS),
    "hf_repo": "maraxen/aminx",
    "hf_repo_type": "model",
    "hf_path": NAME,
    "hf_revision": ROW_REVISION,
    "hf_sha256": _sha(WEIGHTS),
  }
  base.update(over)
  return base


@pytest.fixture
def manifest_route(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
  """Turn the manifest route back on, with a synthetic manifest and a faked Hub.

  ``state["rows"]`` is what the manifest lists, ``state["served"]`` is what the Hub returns, and
  ``state["calls"]`` records every ``hf_hub_download`` call.
  """
  state: dict[str, Any] = {"rows": [_row()], "served": WEIGHTS, "calls": []}
  monkeypatch.setattr(weights_mod, "_manifest_or_none", _REAL_MANIFEST_OR_NONE)
  monkeypatch.delenv(WEIGHTS_DIR_ENV, raising=False)
  monkeypatch.delenv(REVISION_ENV, raising=False)
  # An empty packaged-weights directory, so a real checkpoint in the source tree cannot answer
  # first and hide the route under test. Tests that need a pointer there write one.
  empty_pkg = tmp_path / "model_params"
  empty_pkg.mkdir()
  monkeypatch.setattr(weights_mod, "files", lambda _name: empty_pkg)

  def write_manifest() -> None:
    root = tmp_path / "checkout"
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    path = root / "manifests" / "hub_assets.v1.json"
    path.write_text(json.dumps({"schema_version": 1, "assets": state["rows"]}))
    monkeypatch.setenv(HUB_ASSETS_MANIFEST_ENV, str(path))

  def fake_download(**kwargs: Any) -> str:
    state["calls"].append(kwargs)
    snap = tmp_path / "hfcache" / "snapshots" / kwargs["revision"]
    snap.mkdir(parents=True, exist_ok=True)
    target = snap / kwargs["filename"]
    target.write_bytes(state["served"])
    return str(target)

  monkeypatch.setattr(weights_mod, "hf_hub_download", fake_download)
  state["write_manifest"] = write_manifest
  state["packaged_pointer"] = lambda oid: _packaged(tmp_path, monkeypatch, _pointer(oid))
  state["packaged_file"] = lambda content: _packaged(tmp_path, monkeypatch, content)
  write_manifest()
  return state


def _packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: bytes) -> None:
  pkg = tmp_path / "model_params"
  pkg.mkdir(exist_ok=True)
  (pkg / NAME).write_bytes(content)
  monkeypatch.setattr(weights_mod, "files", lambda _name: pkg)


def test_pointer_resolves_at_the_manifest_revision_not_the_global_pin(
  manifest_route: dict[str, Any],
) -> None:
  manifest_route["packaged_pointer"](_sha(WEIGHTS))

  data = _load_weight_bytes(NAME)

  assert data == WEIGHTS
  (call,) = manifest_route["calls"]
  assert call["revision"] == ROW_REVISION != HF_REVISION
  assert (call["repo_id"], call["filename"], call["repo_type"]) == ("maraxen/aminx", NAME, "model")


def test_resolved_source_and_path_name_the_manifest_snapshot(
  manifest_route: dict[str, Any],
) -> None:
  manifest_route["packaged_pointer"](_sha(WEIGHTS))

  source, path = _resolve_weight_path(NAME)

  assert source == "hub"
  assert f"snapshots/{ROW_REVISION}/" in path


def test_pointer_that_disagrees_with_the_manifest_is_refused_before_the_hub(
  manifest_route: dict[str, Any],
) -> None:
  manifest_route["packaged_pointer"]("0" * 64)

  with pytest.raises(ValueError, match="disagree about which file this is"):
    _resolve_weight_path(NAME)
  assert manifest_route["calls"] == []


def test_hub_bytes_that_do_not_match_the_manifest_are_refused(
  manifest_route: dict[str, Any],
) -> None:
  manifest_route["packaged_pointer"](_sha(WEIGHTS))
  manifest_route["served"] = b"a different file"

  # "Hub copy of" is resolve_asset's own check; the loader's final check says something else.
  with pytest.raises(ValueError, match="Hub copy of"):
    _load_weight_bytes(NAME)


def test_loader_hashes_the_bytes_it_returns(
  manifest_route: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A file swapped after resolution cannot be deserialised unverified."""
  swapped = tmp_path / "swapped.eqx.zst"
  swapped.write_bytes(b"swapped after it was hashed")
  monkeypatch.setattr(
    weights_mod, "_resolve_weight", lambda *_a, **_k: ("hub", str(swapped), _sha(WEIGHTS), None)
  )

  with pytest.raises(ValueError, match="changed after it was resolved"):
    _load_weight_bytes(NAME)


def test_explicit_revision_env_keeps_the_legacy_route(
  manifest_route: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
  """Choosing a snapshot by hand is not overridden by the manifest."""
  manifest_route["packaged_pointer"](_sha(WEIGHTS))
  monkeypatch.setenv(REVISION_ENV, "c" * 40)

  _resolve_weight_path(NAME)

  (call,) = manifest_route["calls"]
  assert call["revision"] == "c" * 40
  assert "repo_type" not in call


def test_checkpoint_missing_from_the_manifest_keeps_the_legacy_route(
  manifest_route: dict[str, Any],
) -> None:
  manifest_route["rows"] = [_row(paths=["src/aminx/model_params/other.eqx.zst"])]
  manifest_route["write_manifest"]()

  _resolve_weight_path(NAME)

  (call,) = manifest_route["calls"]
  assert call["revision"] == HF_REVISION
  assert "repo_type" not in call


def test_row_without_a_complete_hub_record_keeps_the_legacy_route(
  manifest_route: dict[str, Any],
) -> None:
  manifest_route["rows"] = [_row(hf_revision=None, hf_sha256=None)]
  manifest_route["write_manifest"]()

  _resolve_weight_path(NAME)

  (call,) = manifest_route["calls"]
  assert call["revision"] == HF_REVISION


def test_no_manifest_anywhere_is_the_wheel_case_and_keeps_the_legacy_route(
  manifest_route: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
  def absent(_path: Any = None) -> Any:
    msg = "no hub-assets manifest"
    raise FileNotFoundError(msg)

  monkeypatch.setattr(weights_mod, "load_hub_assets_manifest", absent)

  _resolve_weight_path(NAME)

  (call,) = manifest_route["calls"]
  assert call["revision"] == HF_REVISION


def test_unreadable_manifest_fails_loudly_instead_of_dropping_to_the_legacy_route(
  manifest_route: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  bad = tmp_path / "bad.json"
  bad.write_text("{not json")
  monkeypatch.setenv(HUB_ASSETS_MANIFEST_ENV, str(bad))

  with pytest.raises(ValueError, match="cannot read hub-assets manifest"):
    _resolve_weight_path(NAME)
  assert manifest_route["calls"] == []


def test_authoritative_weights_dir_still_outranks_the_manifest(
  manifest_route: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  authoritative = tmp_path / "weights"
  authoritative.mkdir()
  (authoritative / NAME).write_bytes(b"local override")
  monkeypatch.setenv(WEIGHTS_DIR_ENV, str(authoritative))

  assert _resolve_weight_path(NAME) == ("explicit_dir", str(authoritative / NAME))
  assert manifest_route["calls"] == []


def test_provenance_on_the_manifest_route_names_the_manifest_repo_and_revision(
  manifest_route: dict[str, Any],
) -> None:
  """``weight_provenance`` describes the file the manifest route actually served."""
  manifest_route["rows"] = [_row(hf_repo="org/other-weights")]
  manifest_route["write_manifest"]()
  manifest_route["packaged_pointer"](_sha(WEIGHTS))

  record = weight_provenance(NAME)

  assert record.source == "hub"
  assert record.hub_repo_id == "org/other-weights"  # from the row, not the global HF_REPO_ID
  assert record.hub_revision == ROW_REVISION
  assert record.sha256 == _sha(WEIGHTS)


def test_family_artifacts_never_consult_the_manifest(
  manifest_route: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
  def must_not_be_called() -> Any:
    msg = "family artifacts (normalise=False) must not touch the hub-assets manifest"
    raise AssertionError(msg)

  monkeypatch.setattr(weights_mod, "_manifest_or_none", must_not_be_called)

  source, _path = _resolve_weight_path("pottsmpnn_ft.eqx", normalise=False)

  assert source == "hub"
  (call,) = manifest_route["calls"]
  assert call["revision"] == HF_REVISION
  assert "repo_type" not in call


def test_dest_drop_row_is_refused_not_served_by_the_legacy_route(
  manifest_route: dict[str, Any],
) -> None:
  manifest_route["rows"] = [_row(dest="drop")]
  manifest_route["write_manifest"]()

  with pytest.raises(ValueError, match="dest=drop"):
    _resolve_weight_path(NAME)
  assert manifest_route["calls"] == []


def test_pointer_with_no_oid_is_refused_before_the_hub(manifest_route: dict[str, Any]) -> None:
  manifest_route["packaged_file"](b"version https://git-lfs.github.com/spec/v1\nsize 16\n")

  with pytest.raises(ValueError, match="no valid 'oid sha256:' line"):
    _resolve_weight_path(NAME)
  assert manifest_route["calls"] == []


def test_a_colliding_tree_file_next_to_an_out_of_layout_manifest_does_not_block_the_hub(
  manifest_route: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """resolve_asset's default root is the manifest's grandparent; the loader must not use it.

  With ``AMINX_HUB_ASSETS_MANIFEST`` at ``<root>/elsewhere/hub.json`` the grandparent is
  ``<root>``, which here holds a DIFFERENT file at the asset's repo path. Searching it would raise
  a digest mismatch instead of using the Hub copy.
  """
  root = tmp_path / "odd-root"
  (root / "elsewhere").mkdir(parents=True)
  decoy = root / REPO_PATH
  decoy.parent.mkdir(parents=True)
  decoy.write_bytes(b"an unrelated file at the same repo path")
  odd_manifest = root / "elsewhere" / "hub.json"
  odd_manifest.write_text(json.dumps({"schema_version": 1, "assets": manifest_route["rows"]}))
  monkeypatch.setenv(HUB_ASSETS_MANIFEST_ENV, str(odd_manifest))
  manifest_route["packaged_pointer"](_sha(WEIGHTS))

  assert _load_weight_bytes(NAME) == WEIGHTS
  (call,) = manifest_route["calls"]
  assert call["revision"] == ROW_REVISION


def test_real_manifest_rows_are_all_resolved_at_their_own_revision(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
  """Every real ``eqx_weights`` hub row asks the Hub for its own (repo, path, revision).

  ``verify_pinned_file`` is bypassed because the fake download cannot produce the real bytes;
  what is under test is which snapshot each checkpoint is requested from. At least one row is
  pinned off the global ``HF_REVISION``, which is the case the legacy route could not express.
  """
  repo = Path(__file__).resolve().parents[2]
  manifest = repo / "manifests" / "hub_assets.v1.json"
  rows = [
    a
    for a in json.loads(manifest.read_text())["assets"]
    if a["asset_class"] == "eqx_weights" and a["dest"] == "hub"
  ]
  assert rows, "the committed manifest lists no hub weights"
  assert {r["hf_revision"] for r in rows} - {HF_REVISION}, "no row is pinned off the global pin"

  # A copy of the real manifest in an otherwise empty checkout: resolve_asset's default root is
  # the manifest's grandparent, and the real repo holds the weight files, which would answer from
  # the tree and never reach the Hub.
  empty_checkout = tmp_path / "checkout"
  (empty_checkout / "manifests").mkdir(parents=True)
  manifest_copy = empty_checkout / "manifests" / "hub_assets.v1.json"
  manifest_copy.write_bytes(manifest.read_bytes())
  monkeypatch.setattr(weights_mod, "_manifest_or_none", _REAL_MANIFEST_OR_NONE)
  monkeypatch.setenv(HUB_ASSETS_MANIFEST_ENV, str(manifest_copy))
  monkeypatch.delenv(WEIGHTS_DIR_ENV, raising=False)
  monkeypatch.delenv(REVISION_ENV, raising=False)
  monkeypatch.setattr(weights_mod, "files", lambda _name: tmp_path / "no-such-package")
  monkeypatch.setattr(weights_mod, "verify_pinned_file", lambda path, *_a, **_k: Path(path))
  calls: list[dict[str, Any]] = []

  def fake(**kwargs: Any) -> str:
    calls.append(kwargs)
    target = tmp_path / "cache" / "snapshots" / kwargs["revision"] / kwargs["filename"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"x")
    return str(target)

  monkeypatch.setattr(weights_mod, "hf_hub_download", fake)

  for row in rows:
    _resolve_weight_path(Path(row["paths"][0]).name)

  assert [(c["repo_id"], c["filename"], c["revision"]) for c in calls] == [
    (r["hf_repo"], r["hf_path"], r["hf_revision"]) for r in rows
  ]
