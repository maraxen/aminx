#!/usr/bin/env python3
"""Register the pinned FrustraMPNN archive in ``family_weights.json``.

Downloads ``megascale_default_la-true_esm-False_split1.eqx.zst`` and its manifest from
``maraxen/aminx`` at :data:`PINNED_HUB_REVISION` (the registry row's pinned Hub revision),
then checks:

- the archive sha256 is the LFS pin ``c615c554…``;
- the manifest ``artifact_sha256`` equals that archive sha256;
- the manifest ``source_sha256`` equals the ``.ckpt`` sha256 recorded in
  ``tests/knob_gate/checkpoint_registry.json``, read the same way
  ``scripts/parity/frustrampnn_parity_v2.py`` reads ``expected_ckpt_sha``;
- :func:`aminx.families.frustra_mpnn.weights.load_frustra_mpnn_eqx` deserialises the archive;
- a one-byte-flipped copy is refused by :func:`aminx.io.weights.verify_pinned_file` and by
  that loader.

``--write-table PATH`` rewrites the family table with the frustrampnn row when every check
passes. Results are written to ``$BTH_RESULTS_PATH``, which is required.

Run under bathos (this script does not download unless invoked)::

  bth run --project-slug aminx -- uv run --no-sync python scripts/weights/register_frustrampnn_weights.py \\
    --write-table src/aminx/io/family_weights.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import shutil
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger("register_frustrampnn_weights")

REPO = Path(__file__).resolve().parents[2]
CHECKPOINT_ID = "megascale_default_la-true_esm-False_split1"
FAMILY = "frustrampnn"
FILENAME = f"{CHECKPOINT_ID}.eqx.zst"
MANIFEST_FILENAME = f"{CHECKPOINT_ID}.manifest.json"
# Hub commit the frustrampnn registry row pins. Not aminx.io.weights.HF_REVISION: a global
# bump rehashes every Hub-resolved campaign unit.
PINNED_HUB_REVISION = "3070f2dd4ec9e495ec225f09930996b7fef2f714"
# LFS sha256 of the archive at Hub revision 3070f2dd.
PINNED_ARTIFACT_SHA256 = "c615c554a77fd0ea569ce342ca5d2679896f8b5cf603ad7997c6bedeed8582eb"
REGISTRY_PATH = REPO / "tests" / "knob_gate" / "checkpoint_registry.json"
FAMILY_TABLE_PATH = REPO / "src" / "aminx" / "io" / "family_weights.json"


def expected_ckpt_sha256() -> str:
  """``.ckpt`` sha256 from the Ring 0 checkpoint registry.

  Same lookup as ``verify_anti_self_trust`` in ``scripts/parity/frustrampnn_parity_v2.py``:
  the ``entries`` row whose ``artifact_path`` contains the canonical checkpoint id.
  """
  registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
  entries = registry.get("entries")
  if not entries:
    msg = f"Checkpoint registry {REGISTRY_PATH} contains no entries"
    raise RuntimeError(msg)
  for entry in entries:
    if CHECKPOINT_ID in entry.get("artifact_path", ""):
      sha = entry.get("sha256")
      if isinstance(sha, str) and sha:
        return sha
  msg = f"Canonical checkpoint {CHECKPOINT_ID} missing from checkpoint registry {REGISTRY_PATH}"
  raise RuntimeError(msg)


def _sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_assemble() -> Any:  # noqa: ANN401
  """Import ``assemble_table`` and ``render_table`` from the family-table builder."""
  path = REPO / "scripts" / "weights" / "build_family_weights.py"
  spec = importlib.util.spec_from_file_location("build_family_weights", path)
  if spec is None or spec.loader is None:
    msg = f"cannot load {path}"
    raise ImportError(msg)
  module = importlib.util.module_from_spec(spec)
  sys.modules["build_family_weights"] = module
  spec.loader.exec_module(module)
  return module


def _flipped_copy(archive: Path, manifest: Path, scratch: Path) -> Path:
  """Copy the archive and manifest, then flip one byte of the archive."""
  dest_archive = scratch / archive.name
  data = bytearray(archive.read_bytes())
  data[len(data) // 2] ^= 0xFF
  dest_archive.write_bytes(bytes(data))
  shutil.copyfile(manifest, scratch / manifest.name)
  return dest_archive


def _refused(call: Callable[[], object]) -> bool:
  try:
    call()
  except (ValueError, RuntimeError):
    return True
  return False


def _write_results(payload: dict[str, Any], results_path: str) -> None:
  path = Path(results_path)
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915
  """Download, check, and optionally write the frustrampnn family-table row."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--write-table",
    type=Path,
    default=None,
    help="write the frustrampnn row into this family_weights.json when every check passes",
  )
  args = parser.parse_args(argv)
  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

  results_path = os.environ.get("BTH_RESULTS_PATH")
  if not results_path:
    logger.error("BTH_RESULTS_PATH is unset; refusing to run without a results file")
    return 1

  from huggingface_hub import hf_hub_download  # noqa: PLC0415

  from aminx.families.frustra_mpnn.driver import FrustraMPNNDriver  # noqa: PLC0415
  from aminx.families.frustra_mpnn.model import FrustraMPNN  # noqa: PLC0415
  from aminx.families.frustra_mpnn.options import DEFAULT_CHECKPOINT_ID  # noqa: PLC0415
  from aminx.families.frustra_mpnn.weights import load_frustra_mpnn_eqx  # noqa: PLC0415
  from aminx.io import weights  # noqa: PLC0415
  from aminx.io.weights import verify_pinned_file  # noqa: PLC0415

  if DEFAULT_CHECKPOINT_ID != CHECKPOINT_ID or FrustraMPNNDriver.family != FAMILY:
    msg = (
      f"register script pins {CHECKPOINT_ID!r}/{FAMILY!r}, but the driver uses "
      f"{DEFAULT_CHECKPOINT_ID!r}/{FrustraMPNNDriver.family!r}"
    )
    raise RuntimeError(msg)

  archive = Path(
    hf_hub_download(weights.HF_REPO_ID, FILENAME, revision=PINNED_HUB_REVISION),
  )
  manifest_path = Path(
    hf_hub_download(weights.HF_REPO_ID, MANIFEST_FILENAME, revision=PINNED_HUB_REVISION),
  )
  archive_sha = _sha256(archive)
  manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
  manifest_artifact_sha = manifest.get("artifact_sha256")
  manifest_source_sha = manifest.get("source_sha256")
  expected_source = expected_ckpt_sha256()

  deserialised = False
  try:
    model = load_frustra_mpnn_eqx(
      archive,
      dtype="float32",
      expected_artifact_sha=PINNED_ARTIFACT_SHA256,
    )
    deserialised = isinstance(model, FrustraMPNN)
  except (ValueError, RuntimeError, OSError):
    logger.exception("pinned archive did not deserialise")

  with tempfile.TemporaryDirectory() as scratch_name:
    bad = _flipped_copy(archive, manifest_path, Path(scratch_name))
    control_verify = _refused(
      lambda: verify_pinned_file(bad, archive_sha, what="FrustraMPNN archive"),
    )
    control_loader = _refused(
      lambda: load_frustra_mpnn_eqx(bad, dtype="float32", expected_artifact_sha=archive_sha),
    )

  archive_sha_matches = archive_sha == PINNED_ARTIFACT_SHA256
  manifest_artifact_sha_matches = manifest_artifact_sha == archive_sha
  manifest_source_sha_matches = manifest_source_sha == expected_source
  passed = (
    archive_sha_matches
    and manifest_artifact_sha_matches
    and manifest_source_sha_matches
    and deserialised
    and control_verify
    and control_loader
  )

  wrote_table = False
  if args.write_table is not None and passed:
    builder = _load_assemble()
    pinned = json.loads(FAMILY_TABLE_PATH.read_text(encoding="utf-8"))["checkpoints"]
    row = {
      "checkpoint_id": DEFAULT_CHECKPOINT_ID,
      "family": FrustraMPNNDriver.family,
      "filename": FILENAME,
      "sha256": archive_sha,
      "manifest_filename": MANIFEST_FILENAME,
      "manifest_sha256": _sha256(manifest_path),
      "revision": PINNED_HUB_REVISION,
    }
    # This row is not in the generator's CATALOG, so build_family_weights carries it in pinned
    # order. Replace it in place (or append it once) so a regeneration reproduces the file.
    ids = [entry["checkpoint_id"] for entry in pinned]
    if row["checkpoint_id"] in ids:
      pinned[ids.index(row["checkpoint_id"])] = row
    else:
      pinned.append(row)
    catalog_ids = {entry.checkpoint_id for entry in builder.CATALOG}
    built = [entry for entry in pinned if entry["checkpoint_id"] in catalog_ids]
    args.write_table.write_text(
      builder.render_table(builder.assemble_table(built, pinned)),
      encoding="utf-8",
    )
    wrote_table = True
    logger.info("wrote %s", args.write_table)
  elif args.write_table is not None:
    logger.error("checks failed; not writing %s", args.write_table)

  result = {
    "archive_sha256": archive_sha,
    "archive_sha_matches": archive_sha_matches,
    "manifest_artifact_sha256": manifest_artifact_sha,
    "manifest_artifact_sha_matches": manifest_artifact_sha_matches,
    "manifest_source_sha256": manifest_source_sha,
    "expected_source_sha256": expected_source,
    "manifest_source_sha_matches": manifest_source_sha_matches,
    "deserialised": deserialised,
    "control_verify_pinned_refused": control_verify,
    "control_loader_refused": control_loader,
    "wrote_table": wrote_table,
    "source_sha_record": str(REGISTRY_PATH.relative_to(REPO)),
  }
  _write_results(result, results_path)
  logger.info("%s", json.dumps(result, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
