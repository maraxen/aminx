"""Consistency of ``manifests/hub_assets.v1.json`` with Git, the schema and the weights resolver.

These tests need no LFS content: a file's pointer blob is read straight from Git, and LFS
membership comes from ``git check-attr``. They guard Phase 1 of the LFS -> Hub plan, where the
manifest must describe exactly the LFS objects that exist and must never invent a Hub location.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "manifests" / "hub_assets.v1.json"
SCHEMA = REPO / "manifests" / "hub_assets.schema.v1.json"

pytestmark = pytest.mark.skipif(
  shutil.which("git") is None or not (REPO / ".git").exists(),
  reason="needs a git checkout of aminx",
)


def _git(*args: str, stdin: bytes | None = None) -> bytes:
  return subprocess.run(
    ["git", "-C", str(REPO), *args], input=stdin, capture_output=True, check=True
  ).stdout


@pytest.fixture(scope="module")
def manifest() -> dict:
  return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_manifest_validates_against_schema(manifest: dict) -> None:
  jsonschema = pytest.importorskip("jsonschema")
  jsonschema.validate(manifest, json.loads(SCHEMA.read_text(encoding="utf-8")))


def test_paths_and_oids_are_unique(manifest: dict) -> None:
  paths = [p for a in manifest["assets"] for p in a["paths"]]
  oids = [a["lfs_sha256"] for a in manifest["assets"]]
  assert len(paths) == len(set(paths))
  assert len(oids) == len(set(oids))


def test_decision_and_dest_agree(manifest: dict) -> None:
  for a in manifest["assets"]:
    if a["decision"] in {"D1", "D2", "D3"}:
      assert a["dest"] == "hub", a["paths"]
    elif a["decision"] == "D6":
      assert a["dest"] == "drop", a["paths"]
    else:
      assert a["decision"] == "D4"
      assert a["dest"] in {"git", "hub"}, a["paths"]


def test_manifest_lists_exactly_the_lfs_tracked_paths(manifest: dict) -> None:
  # Regular files only: a symlink whose name matches *.eqx.zst (top-level model_params/*) carries
  # the LFS filter attribute but holds no LFS object.
  entries = [e for e in _git("ls-files", "-s", "-z").decode().split("\0") if e]
  tracked = [e.split("\t", 1)[1] for e in entries if not e.startswith("120000")]
  attrs = _git("check-attr", "-z", "--stdin", "filter", stdin="\0".join(tracked).encode() + b"\0")
  fields = attrs.decode().split("\0")
  lfs = {fields[i] for i in range(0, len(fields) - 2, 3) if fields[i + 2] == "lfs"}
  # A path the manifest has already moved off LFS is recorded with current_storage != "lfs".
  listed = {p for a in manifest["assets"] if a["current_storage"] == "lfs" for p in a["paths"]}
  assert lfs == listed, (
    f"only in Git: {sorted(lfs - listed)}; only in manifest: {sorted(listed - lfs)}"
  )


def test_lfs_pointer_blobs_match_manifest(manifest: dict) -> None:
  pointer = re.compile(rb"oid sha256:([0-9a-f]{64})\nsize (\d+)\n")
  for a in manifest["assets"]:
    if a["current_storage"] != "lfs":
      continue
    for path in a["paths"]:
      blob = _git("cat-file", "blob", f"HEAD:{path}")
      match = pointer.search(blob)
      assert match is not None, f"{path} is not an LFS pointer in HEAD"
      assert match.group(1).decode() == a["lfs_sha256"], path
      assert int(match.group(2)) == a["size"], path


def test_family_pin_comparison_is_internally_consistent(manifest: dict) -> None:
  for a in manifest["assets"]:
    pin = a.get("family_pin")
    if pin is None:
      continue
    assert pin["matches_raw"] == (pin["sha256"] == a["raw_sha256"]), a["paths"]


def test_hub_repo_is_the_resolvers_repo_or_unset(manifest: dict) -> None:
  source = (REPO / "src/aminx/io/weights.py").read_text(encoding="utf-8")
  match = re.search(r'^HF_REPO_ID\s*=\s*"([^"]+)"', source, flags=re.MULTILINE)
  assert match is not None
  weights_repo = match.group(1)
  dataset_repo = f"{weights_repo.split('/')[0]}/aminx-assets"
  for a in manifest["assets"]:
    if a["hf_repo"] is not None:
      # Weights and ONNX live in the resolver's model repo; data and npz in the dataset repo.
      expected = dataset_repo if a["hf_repo_type"] == "dataset" else weights_repo
      assert a["hf_repo"] == expected, a["paths"]
    # A Hub digest and revision are recorded together or not at all, and only for hub-bound files.
    assert (a["hf_revision"] is None) == (a["hf_sha256"] is None), a["paths"]
    if a["hf_sha256"] is not None:
      assert a["dest"] == "hub", a["paths"]


def test_data_and_npz_assets_target_the_dataset_repo(manifest: dict) -> None:
  hub = [a for a in manifest["assets"] if a["dest"] == "hub"]
  for a in hub:
    to_dataset = a["asset_class"] in ("data", "npz_fixture")
    assert a["hf_repo_type"] == ("dataset" if to_dataset else "model"), a["paths"]
    assert a["hf_repo"] is not None, a["paths"]  # every hub-bound row names its repo
    assert a["hf_repo"].endswith("/aminx-assets") == to_dataset, a["paths"]
  assert sum(a["hf_repo_type"] == "dataset" for a in hub) == 4  # 2 pdb data files + 2 npz


def _load_builder():
  import importlib.util

  spec = importlib.util.spec_from_file_location(
    "build_hub_assets_manifest", REPO / "scripts/weights/build_hub_assets_manifest.py"
  )
  assert spec is not None
  assert spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def _attest_fixture(tmp_path: Path, builder) -> tuple[Path, dict, Path, str, bytes]:
  pin = "5" * 40
  repo = tmp_path / "repo"
  (repo / "src/aminx/io").mkdir(parents=True)
  (repo / "src/aminx/io/weights.py").write_text(f'HF_REVISION = "{pin}"\n', encoding="utf-8")
  data = b"weights"
  manifest = {
    "assets": [
      {
        "dest": "hub",
        "hf_path": "w.bin",
        "hf_repo_type": "model",
        "lfs_sha256": __import__("hashlib").sha256(data).hexdigest(),
        "hf_revision": None,
        "hf_sha256": None,
      }
    ]
  }
  return repo, manifest, tmp_path / "snaps", pin, data


def test_attest_default_uses_only_the_pinned_revision(tmp_path: Path) -> None:
  builder = _load_builder()
  repo, manifest, snaps, pin, data = _attest_fixture(tmp_path, builder)
  older = snaps / ("1" * 40)
  older.mkdir(parents=True)
  (older / "w.bin").write_bytes(data)
  assert builder.attest_from_hub_cache(repo, manifest, snaps) == 0
  assert manifest["assets"][0]["hf_revision"] is None
  (snaps / pin).mkdir()
  (snaps / pin / "w.bin").write_bytes(data)
  assert builder.attest_from_hub_cache(repo, manifest, snaps) == 1
  assert manifest["assets"][0]["hf_revision"] == pin


def test_attest_ignores_non_commit_snapshot_names(tmp_path: Path) -> None:
  builder = _load_builder()
  repo, manifest, snaps, _, data = _attest_fixture(tmp_path, builder)
  (snaps / "AAA-not-a-commit").mkdir(parents=True)
  (snaps / "AAA-not-a-commit" / "w.bin").write_bytes(data)
  assert builder.attest_from_hub_cache(repo, manifest, snaps, allow_older=True) == 0
  assert manifest["assets"][0]["hf_revision"] is None
  real = snaps / ("2" * 40)
  real.mkdir()
  (real / "w.bin").write_bytes(data)
  assert builder.attest_from_hub_cache(repo, manifest, snaps, allow_older=True) == 1
  assert manifest["assets"][0]["hf_revision"] == "2" * 40
