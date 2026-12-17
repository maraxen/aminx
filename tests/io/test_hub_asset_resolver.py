"""``resolve_asset`` takes bytes from the tree or the Hub only when the manifest can vouch for them.

Every refusal here is a way the old resolution could silently change a file: an edited tree copy,
an LFS pointer standing in for content, a Hub copy at the wrong revision, a dropped artifact.
The Hub is faked, so these tests need no network and no LFS content.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from aminx.io import weights as weights_mod
from aminx.io.weights import (
  HUB_ASSETS_MANIFEST_ENV,
  is_lfs_pointer,
  load_hub_assets_manifest,
  resolve_asset,
)

REVISION = "a" * 40
POINTER = b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"0" * 64 + b"\nsize 5\n"


def _sha(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest()


def _entry(path: str, data: bytes, **over: Any) -> dict[str, Any]:
  base: dict[str, Any] = {
    "paths": [path],
    "dest": "hub",
    "decision": "D1",
    "rationale": "test",
    "lfs_sha256": _sha(data),
    "hf_repo": "org/repo",
    "hf_repo_type": "model",
    "hf_path": Path(path).name,
    "hf_revision": REVISION,
    "hf_sha256": _sha(data),
  }
  base.update(over)
  return base


def _setup(tmp_path: Path, *entries: dict[str, Any]) -> tuple[Path, Path]:
  root = tmp_path / "checkout"
  (root / "manifests").mkdir(parents=True)
  manifest = root / "manifests" / "hub_assets.v1.json"
  manifest.write_text(json.dumps({"schema_version": 1, "assets": list(entries)}))
  return root, manifest


@pytest.fixture
def hub_calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict[str, Any]]:
  """Fake ``hf_hub_download``: serve ``served[filename]`` from a snapshot-shaped cache path."""
  calls: list[dict[str, Any]] = []
  served: dict[str, bytes] = {}

  def fake(**kwargs: Any) -> str:
    calls.append(kwargs)
    snap = tmp_path / "hfcache" / "snapshots" / kwargs["revision"]
    snap.mkdir(parents=True, exist_ok=True)
    target = snap / kwargs["filename"]
    target.write_bytes(served[kwargs["filename"]])
    return str(target)

  monkeypatch.setattr(weights_mod, "hf_hub_download", fake)
  calls.append({"served": served})  # slot 0 carries the served-bytes map
  return calls


def _serve(calls: list[dict[str, Any]], name: str, data: bytes) -> None:
  calls[0]["served"][name] = data


def test_tree_file_with_matching_digest_is_used_without_the_hub(
  tmp_path: Path, hub_calls: list[dict[str, Any]]
) -> None:
  data = b"weights"
  root, manifest = _setup(tmp_path, _entry("pkg/w.bin", data))
  (root / "pkg").mkdir()
  (root / "pkg" / "w.bin").write_bytes(data)

  record = resolve_asset("pkg/w.bin", repo_root=root, manifest_path=manifest)

  assert (record.source, record.sha256) == ("tree", _sha(data))
  assert len(hub_calls) == 1  # only the served-map slot: hf_hub_download was never called


def test_tree_false_skips_the_source_tree_and_uses_the_hub(
  tmp_path: Path, hub_calls: list[dict[str, Any]]
) -> None:
  data = b"weights"
  root, manifest = _setup(tmp_path, _entry("pkg/w.bin", data))
  (root / "pkg").mkdir()
  (root / "pkg" / "w.bin").write_bytes(b"a different file that tree=True would refuse")
  _serve(hub_calls, "w.bin", data)

  record = resolve_asset("pkg/w.bin", repo_root=root, manifest_path=manifest, tree=False)

  assert (record.source, record.sha256) == ("hub", _sha(data))
  with pytest.raises(ValueError, match="Refusing to load it"):
    resolve_asset("pkg/w.bin", repo_root=root, manifest_path=manifest)


def test_edited_tree_file_is_refused_not_replaced_from_the_hub(
  tmp_path: Path, hub_calls: list[dict[str, Any]]
) -> None:
  root, manifest = _setup(tmp_path, _entry("pkg/w.bin", b"weights"))
  (root / "pkg").mkdir()
  (root / "pkg" / "w.bin").write_bytes(b"edited")

  with pytest.raises(ValueError, match="Refusing to load it"):
    resolve_asset("pkg/w.bin", repo_root=root, manifest_path=manifest)
  assert len(hub_calls) == 1


def test_lfs_pointer_falls_through_to_the_pinned_hub_revision(
  tmp_path: Path, hub_calls: list[dict[str, Any]]
) -> None:
  data = b"weights"
  root, manifest = _setup(tmp_path, _entry("pkg/w.bin", data))
  (root / "pkg").mkdir()
  (root / "pkg" / "w.bin").write_bytes(POINTER)
  _serve(hub_calls, "w.bin", data)
  assert is_lfs_pointer(root / "pkg" / "w.bin")

  record = resolve_asset("pkg/w.bin", repo_root=root, manifest_path=manifest)

  assert record.source == "hub"
  assert (record.hub_repo_id, record.hub_revision, record.sha256) == (
    "org/repo",
    REVISION,
    _sha(data),
  )
  assert hub_calls[1]["revision"] == REVISION  # pinned by the manifest, not a branch name


def test_hub_bytes_that_differ_from_the_recorded_digest_are_refused(
  tmp_path: Path, hub_calls: list[dict[str, Any]]
) -> None:
  root, manifest = _setup(tmp_path, _entry("pkg/w.bin", b"weights"))
  _serve(hub_calls, "w.bin", b"other bytes at the same name")

  with pytest.raises(ValueError, match="Hub copy of pkg/w.bin"):
    resolve_asset("pkg/w.bin", repo_root=root, manifest_path=manifest)


def test_pointer_without_a_verified_hub_copy_says_how_to_fix_it(
  tmp_path: Path, hub_calls: list[dict[str, Any]]
) -> None:
  entry = _entry("pkg/w.bin", b"weights", hf_revision=None, hf_sha256=None)
  root, manifest = _setup(tmp_path, entry)
  (root / "pkg").mkdir()
  (root / "pkg" / "w.bin").write_bytes(POINTER)

  with pytest.raises(FileNotFoundError, match=r"manifest lacks hf_revision, hf_sha256"):
    resolve_asset("pkg/w.bin", repo_root=root, manifest_path=manifest)
  assert len(hub_calls) == 1


@pytest.mark.parametrize(
  ("over", "match"),
  [
    ({"hf_revision": "main"}, "40-character commit"),
    ({"hf_revision": "A" * 40}, "40-character commit"),
    ({"hf_repo_type": None}, "hf_repo_type"),
    ({"hf_repo_type": "space"}, "hf_repo_type"),
  ],
)
def test_manifest_pins_that_could_move_are_refused_before_any_download(
  tmp_path: Path, hub_calls: list[dict[str, Any]], over: dict[str, Any], match: str
) -> None:
  root, manifest = _setup(tmp_path, _entry("pkg/w.bin", b"weights", **over))
  _serve(hub_calls, "w.bin", b"weights")

  with pytest.raises(ValueError, match=match):
    resolve_asset("pkg/w.bin", repo_root=root, manifest_path=manifest)
  assert len(hub_calls) == 1  # only the served-bytes slot: hf_hub_download never ran


def test_dropped_and_unknown_assets_are_refused(tmp_path: Path) -> None:
  root, manifest = _setup(
    tmp_path, _entry("old/w.bin", b"x", dest="drop", decision="D6", hf_revision=None)
  )
  with pytest.raises(ValueError, match="dest=drop"):
    resolve_asset("old/w.bin", repo_root=root, manifest_path=manifest)
  with pytest.raises(ValueError, match="not in the hub-assets manifest"):
    resolve_asset("nope.bin", repo_root=root, manifest_path=manifest)


def test_hub_errors_propagate_so_offline_misses_are_not_hidden(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  root, manifest = _setup(tmp_path, _entry("pkg/w.bin", b"weights"))

  def offline(**_: Any) -> str:
    msg = "offline and not cached"
    raise OSError(msg)

  monkeypatch.setattr(weights_mod, "hf_hub_download", offline)
  with pytest.raises(OSError, match="offline and not cached"):
    resolve_asset("pkg/w.bin", repo_root=root, manifest_path=manifest)


def test_manifest_location_layers_and_fails_loudly(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  _, good = _setup(tmp_path, _entry("pkg/w.bin", b"w"))
  bad = tmp_path / "bad.json"
  bad.write_text("{not json")

  monkeypatch.setenv(HUB_ASSETS_MANIFEST_ENV, str(bad))
  assert load_hub_assets_manifest(good)[1] == good  # argument beats env
  with pytest.raises(ValueError, match="cannot read hub-assets manifest"):
    load_hub_assets_manifest()  # env layer chose the malformed file
  monkeypatch.setenv(HUB_ASSETS_MANIFEST_ENV, "  ")
  with pytest.raises(ValueError, match="set but blank"):
    load_hub_assets_manifest()


def test_real_manifest_resolves_a_real_tree_weight() -> None:
  """The committed manifest and the committed weights agree (skips if LFS is not smudged)."""
  repo = Path(__file__).resolve().parents[2]
  path = "src/aminx/model_params/proteinmpnn_v_48_020.eqx.zst"
  target = repo / path
  if not target.is_file():
    # CI checks out the whole tree, so a missing weight there means the checkout is broken.
    if os.environ.get("CI"):
      pytest.fail(f"{path} is missing in CI")
    pytest.skip("weight file not present in this checkout")
  if is_lfs_pointer(target):
    # CI materializes LFS before testing, so a pointer there is the failure this PR guards against.
    if os.environ.get("CI"):
      pytest.fail(f"{path} is still an LFS pointer in CI")
    pytest.skip("LFS content not present in this checkout")
  manifest = repo / "manifests/hub_assets.v1.json"
  record = resolve_asset(path, repo_root=repo, manifest_path=manifest)
  assert record.source == "tree"
  entry = next(a for a in json.loads(manifest.read_text())["assets"] if path in a["paths"])
  assert record.sha256 == entry["lfs_sha256"]
