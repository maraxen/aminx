#!/usr/bin/env python3
"""Build ``manifests/hub_assets.v1.json``: one record per distinct Git LFS object at HEAD.

The manifest is the Phase 1 artifact of the LFS -> Hugging Face Hub plan. It records, for every
LFS object, the exact bytes (``lfs_sha256`` is the LFS oid, the sha256 of the stored bytes), where
the owner decided it should live (``dest``: ``hub``, ``git`` or ``drop``) and which decision
said so. It changes no file, no history and no ``.gitattributes``.

Field names for the Hub side follow bathos's parity declaration (``hf_repo``, ``hf_revision``,
``*_sha256``); ``hf_revision`` and ``hf_sha256`` stay ``null`` until a file's Hub bytes are
hashed, either at upload or offline from a local Hub snapshot (``--attest``).

A ``.eqx.zst`` file also gets ``raw_sha256``/``raw_size`` (the decompressed bytes) so it can be
compared with ``src/aminx/io/family_weights.json``, which pins raw ``.eqx`` files. A file that no
rule covers is an error, not a default: the manifest must never silently misclassify an asset.

Usage::

  python3 scripts/weights/build_hub_assets_manifest.py --out manifests/hub_assets.v1.json
  python3 scripts/weights/build_hub_assets_manifest.py --check manifests/hub_assets.v1.json

``--check`` rebuilds in memory and exits 1 if the file on disk differs (use it in CI once the
manifest is committed). Needs the ``zstd`` binary and LFS content present in the checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

log = logging.getLogger("build_hub_assets_manifest")

SCHEMA_VERSION = 1
SNAPSHOT_NAME = re.compile(r"[0-9a-f]{40}")
DATASET_REPO_NAME = "aminx-assets"  # Hub dataset repo; same owner as the weights repo (owner choice 261216)
DATASET_CLASSES = frozenset({"data", "npz_fixture"})  # hub-bound classes that live in the dataset repo
SMALL_FILE_BYTES = 1_000_000  # decimal MB, the line D4 draws between plain Git and the Hub
MODEL_PARAMS_DIR = "src/aminx/model_params/"
DROPPED_WEIGHT_DIRS = ("weights/pottsmpnn/", "outputs/weights/pottsmpnn/")
TARBALL_NAME = "pdb_2021aug02_sample.tar.gz"
ATTESTED_FIELDS = ("hf_revision", "hf_sha256", "license", "visibility")
DOWNLOAD_SCRIPT = "scripts/data_processing/download_and_process.py"


def _run(repo: Path, *args: str) -> str:
  return subprocess.run(
    ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
  ).stdout


def head_commit(repo: Path) -> str:
  return _run(repo, "rev-parse", "HEAD").strip()


def lfs_files(repo: Path) -> list[dict[str, Any]]:
  return json.loads(_run(repo, "lfs", "ls-files", "--json"))["files"]


def hub_repo_id(repo: Path) -> str:
  """Read ``HF_REPO_ID`` from the code that resolves weights, so the manifest cannot drift."""
  text = (repo / "src/aminx/io/weights.py").read_text(encoding="utf-8")
  match = re.search(r'^HF_REPO_ID\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
  if match is None:
    msg = "could not find HF_REPO_ID in src/aminx/io/weights.py"
    raise RuntimeError(msg)
  return match.group(1)


def upstream_tarball_url(repo: Path) -> str | None:
  text = (repo / DOWNLOAD_SCRIPT).read_text(encoding="utf-8")
  match = re.search(r'^PDB_SAMPLE_URL\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
  return match.group(1) if match else None


def zstd_raw_sha256(path: Path) -> tuple[str, int]:
  """sha256 and length of the decompressed bytes, streamed through ``zstd -dc``."""
  digest = hashlib.sha256()
  length = 0
  with subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE) as proc:
    assert proc.stdout is not None
    while chunk := proc.stdout.read(1 << 20):
      digest.update(chunk)
      length += len(chunk)
    if proc.wait() != 0:
      msg = f"zstd could not decompress {path}"
      raise RuntimeError(msg)
  return digest.hexdigest(), length


def hub_revision_pin(repo: Path) -> str:
  text = (repo / "src/aminx/io/weights.py").read_text(encoding="utf-8")
  match = re.search(r'^HF_REVISION\s*=\s*"([0-9a-f]{40})"', text, flags=re.MULTILINE)
  if match is None:
    msg = "could not find HF_REVISION in src/aminx/io/weights.py"
    raise RuntimeError(msg)
  return match.group(1)


def attest_from_hub_cache(
  repo: Path, manifest: dict[str, Any], snapshots: Path, *, allow_older: bool = False
) -> int:
  """Record Hub facts proven offline: bytes in a local Hub snapshot equal to the LFS bytes.

  For each hub-bound asset whose ``hf_path`` is a file in some snapshot directory with the same
  sha256 as ``lfs_sha256``, set ``hf_sha256`` and ``hf_revision`` (the snapshot commit). Only
  the pinned ``HF_REVISION`` is used by default, so the result does not depend on which
  snapshots one machine happens to have cached. ``allow_older`` also accepts the first (sorted)
  older snapshot with identical bytes. A file that differs from the LFS bytes at a snapshot is
  never attested from it. Returns the number attested.
  """
  pinned = hub_revision_pin(repo)
  attested = 0
  for a in manifest["assets"]:
    if a["dest"] != "hub" or not a["hf_path"] or a["hf_repo_type"] != "model":
      continue
    hits: list[str] = []
    for snap in sorted(snapshots.iterdir()):
      if not SNAPSHOT_NAME.fullmatch(snap.name):
        continue  # a Hub snapshot directory is always a 40-hex commit; ignore anything else
      candidate = snap / a["hf_path"]
      if (
        candidate.is_file()
        and hashlib.sha256(candidate.read_bytes()).hexdigest() == a["lfs_sha256"]
      ):
        hits.append(snap.name)
    if not hits:
      continue
    if pinned in hits:
      a["hf_revision"] = pinned
    elif allow_older:
      log.warning("%s: not at %s; attesting older snapshot %s", a["hf_path"], pinned[:8], hits[0][:8])
      a["hf_revision"] = hits[0]
    else:
      log.info("%s: identical bytes only at older snapshots; not attested", a["hf_path"])
      continue
    a["hf_sha256"] = a["lfs_sha256"]
    attested += 1
  return attested


def family_pins(repo: Path) -> dict[str, str]:
  table = json.loads((repo / "src/aminx/io/family_weights.json").read_text(encoding="utf-8"))
  return {c["filename"]: c["sha256"] for c in table["checkpoints"]}


def classify(path: str, size: int) -> tuple[str, str, str, str]:
  """Return ``(asset_class, dest, decision, rationale)`` for the first path of an object.

  Raises ``ValueError`` for a path no rule covers.
  """
  name = Path(path).name
  if path.endswith(".eqx.zst"):
    if path.startswith(MODEL_PARAMS_DIR):
      return (
        "eqx_weights",
        "hub",
        "D1",
        "In-tree MPNN weights; the resolver already falls back to the Hub by bare filename.",
      )
    if path.startswith(DROPPED_WEIGHT_DIRS):
      return (
        "eqx_weights",
        "drop",
        "D6",
        "Working-output copy, not the Hub artifact. Decompressed it is 4,109,784 bytes against "
        "6,867,615 for the Hub-pinned .eqx, and the PottsMPNN loader rejects it at "
        "mpnn.features.norm_edges.bias (the real Hub files load). CHANGELOG 0.2.1 says the same "
        "(debt #2697). No consumer found. Owner decided drop (D6); removed from the working "
        "tree only, Git history keeps the objects.",
      )
  if path.endswith(".onnx"):
    return (
      "onnx_browser",
      "hub",
      "D2",
      "Browser model; reverses the 260930 'LFS for provenance' decision. Provenance moves to "
      "this manifest's sha256 plus the Hub commit.",
    )
  if path.startswith("data/") and (name == TARBALL_NAME or name.endswith(".array_record")):
    return (
      "data",
      "hub",
      "D3",
      "Sample training data; the tarball is also re-downloadable upstream. Goes to the Hub "
      "dataset repo (owner choice 261216), not the weights repo.",
    )
  if path.endswith(".npz"):
    if path == "src/aminx/families/laser_mpnn/ideal_geometry.npz":
      return (
        "npz_fixture",
        "git",
        "D4",
        "Wheel package data; the 0.5.3 release shipped an LFS pointer for it. Must be plain Git.",
      )
    if size < SMALL_FILE_BYTES:
      return ("npz_fixture", "git", "D4", "Fixture under 1 MB; plain Git by role.")
    return (
      "npz_fixture",
      "hub",
      "D4",
      "Fixture over 1 MB; owner chose a Hub dataset repo (aminx-assets, 261216).",
    )
  msg = f"no manifest rule covers {path!r}; add a rule rather than defaulting"
  raise ValueError(msg)


def build(repo: Path) -> dict[str, Any]:
  default_repo = hub_repo_id(repo)
  dataset_repo = f"{default_repo.split('/')[0]}/{DATASET_REPO_NAME}"
  pins = family_pins(repo)
  by_oid: dict[str, list[dict[str, Any]]] = {}
  for f in lfs_files(repo):
    by_oid.setdefault(f["oid"], []).append(f)

  entries: list[dict[str, Any]] = []
  for oid, group in sorted(by_oid.items(), key=lambda kv: min(g["name"] for g in kv[1])):
    paths = sorted(g["name"] for g in group)
    size = group[0]["size"]
    asset_class, dest, decision, rationale = classify(paths[0], size)
    for p in paths[1:]:  # every path of a shared object must classify the same way
      if classify(p, size)[1:3] != (dest, decision):
        msg = f"paths sharing oid {oid} classify differently: {paths}"
        raise ValueError(msg)

    entry: dict[str, Any] = {
      "paths": paths,
      "asset_class": asset_class,
      "current_storage": "lfs",
      "dest": dest,
      "decision": decision,
      "rationale": rationale,
      "lfs_sha256": oid,
      "size": size,
    }
    if paths[0].endswith(".eqx.zst"):
      raw_sha, raw_size = zstd_raw_sha256(repo / paths[0])
      entry["raw_sha256"] = raw_sha
      entry["raw_size"] = raw_size
      stem = Path(paths[0][: -len(".zst")]).name
      pin = pins.get(stem)
      entry["family_pin"] = (
        None if pin is None else {"filename": stem, "sha256": pin, "matches_raw": pin == raw_sha}
      )
    hub = dest == "hub"
    if hub and paths[0].startswith(MODEL_PARAMS_DIR):
      hf_path: str | None = Path(paths[0]).name  # weights.py passes the bare filename to the Hub
    elif hub:
      hf_path = paths[0]  # proposed: mirror the repo path under the Hub repo
    else:
      hf_path = None
    to_dataset = hub and asset_class in DATASET_CLASSES
    entry.update(
      {
        "hf_repo": None if not hub else (dataset_repo if to_dataset else default_repo),
        "hf_repo_type": ("dataset" if to_dataset else "model") if hub else None,
        "hf_path": hf_path,
        "hf_revision": None,
        "hf_sha256": None,
        "license": None,
        "visibility": None,
      }
    )
    if paths[0].endswith(TARBALL_NAME):
      entry["upstream_url"] = upstream_tarball_url(repo)
    entries.append(entry)

  return {
    "schema_version": SCHEMA_VERSION,
    "generated_from_commit": head_commit(repo),
    "generator": "scripts/weights/build_hub_assets_manifest.py",
    "note": "generated; do not edit by hand. hf_revision, hf_sha256, license and visibility are "
    "filled when a file is uploaded. dest is the PLANNED destination: until the untrack phase, "
    "every path with current_storage=lfs, including dest=git and dest=drop, is still tracked by "
    "LFS in .gitattributes.",
    "assets": entries,
  }


def summarise(manifest: dict[str, Any]) -> None:
  assets = manifest["assets"]
  log.info("objects=%d paths=%d", len(assets), sum(len(a["paths"]) for a in assets))
  tally: dict[tuple[str, str], list[int]] = {}
  for a in assets:
    row = tally.setdefault((a["dest"], a["decision"]), [0, 0])
    row[0] += 1
    row[1] += a["size"]
  for (dest, decision), (count, size) in sorted(tally.items()):
    log.info("dest=%-9s %-10s objects=%3d  %8.1f MB", dest, decision, count, size / 1e6)


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--repo", type=Path, default=Path.cwd())
  group = parser.add_mutually_exclusive_group(required=True)
  group.add_argument("--out", type=Path)
  group.add_argument("--check", type=Path)
  group.add_argument("--attest", type=Path, help="existing manifest to update in place")
  parser.add_argument("--hub-snapshots", type=Path, help="HF cache snapshots dir, for --attest")
  parser.add_argument(
    "--allow-older-revisions",
    action="store_true",
    help="with --attest, also attest assets whose identical bytes are only at an older snapshot",
  )
  args = parser.parse_args()
  logging.basicConfig(level=logging.INFO, format="%(message)s")

  if args.attest:
    if args.hub_snapshots is None:
      parser.error("--attest needs --hub-snapshots")
    doc = json.loads(args.attest.read_text(encoding="utf-8"))
    count = attest_from_hub_cache(
      args.repo, doc, args.hub_snapshots, allow_older=args.allow_older_revisions
    )
    args.attest.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    log.info("attested %d asset(s) from %s", count, args.hub_snapshots)
    return 0

  manifest = build(args.repo)
  summarise(manifest)
  text = json.dumps(manifest, indent=2, sort_keys=False) + "\n"
  if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    log.info("wrote %s", args.out)
    return 0
  on_disk = json.loads(args.check.read_text(encoding="utf-8"))
  # Not derivable from Git: the commit changes with every commit, and the Hub-side fields are
  # attested separately (--attest) or filled at upload.
  for doc in (on_disk, manifest):
    doc.pop("generated_from_commit", None)
    for asset in doc["assets"]:
      for key in ATTESTED_FIELDS:
        asset.pop(key, None)
  if on_disk != manifest:
    log.error("%s is stale; regenerate it", args.check)
    return 1
  log.info("%s is current", args.check)
  return 0


if __name__ == "__main__":
  sys.exit(main())
