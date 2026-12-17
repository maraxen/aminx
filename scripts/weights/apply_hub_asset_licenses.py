#!/usr/bin/env python3
"""Fill ``license`` on the hub rows of ``manifests/hub_assets.v1.json`` from upstream licenses.

``license`` is an attested field: the generator (``build_hub_assets_manifest.py``) leaves it
``null`` and ``--check`` ignores it, so nothing derives it from Git. This script records the
upstream license of each converted third-party checkpoint (and of the ONNX graphs exported from
them) from an explicit rule table, so the values are reviewable and re-runnable.

Rules, in order, matched on the file name of the row's first path:

- ``eqx_weights``: ``proteinmpnn_*``, ``solublempnn_*``, ``ligandmpnn_*`` and the two membrane
  checkpoints are MIT (dauparas/ProteinMPNN and dauparas/LigandMPNN; the LigandMPNN README states
  "The code and model parameters are available under the MIT license"). ``antibmpnn_*`` is
  ``CC-BY-4.0``: its code repo is MIT, but the weights are distributed through Zenodo record
  13387792, whose license is ``cc-by-4.0``, which requires attribution.
- ``onnx_browser``: ``p07_*`` is exported from ``proteinmpnn_v_48_020`` (MIT). ``pottsmpnn*`` is
  MIT (KeatingLab/PottsMPNN). ``protonpotts*`` is MIT (Proton-PottsMPNN; its grant covers the
  ``checkpoints/`` directory, see ``NOTICE-weights.md``).

A row that already has a license is left alone, and a different value is an error rather than an
overwrite. A hub row that no rule covers is an error, not a default.

Usage::

  python3 scripts/weights/apply_hub_asset_licenses.py manifests/hub_assets.v1.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

log = logging.getLogger("apply_hub_asset_licenses")

MIT = "MIT"
CC_BY = "CC-BY-4.0"

# (asset_class, file-name prefix) -> SPDX id. The first matching rule wins, so a more specific
# prefix must come before a shorter one it starts with.
RULES: tuple[tuple[str, str, str], ...] = (
  ("eqx_weights", "proteinmpnn_", MIT),
  ("eqx_weights", "solublempnn_", MIT),
  ("eqx_weights", "ligandmpnn_", MIT),
  ("eqx_weights", "global_label_membrane_mpnn_", MIT),
  ("eqx_weights", "per_residue_label_membrane_mpnn_", MIT),
  ("eqx_weights", "antibmpnn_", CC_BY),
  ("onnx_browser", "p07_", MIT),
  ("onnx_browser", "pottsmpnn", MIT),
  ("onnx_browser", "protonpotts", MIT),
)


def license_for(asset: dict[str, Any]) -> str | None:
  """The SPDX id the rule table gives ``asset``, or ``None`` if no rule covers it."""
  name = Path(asset["paths"][0]).name
  for asset_class, prefix, spdx in RULES:
    if asset["asset_class"] == asset_class and name.startswith(prefix):
      return spdx
  return None


def apply(doc: dict[str, Any]) -> int:
  """Set ``license`` on hub rows in place; return how many rows changed."""
  changed = 0
  for asset in doc["assets"]:
    if asset["dest"] != "hub":
      continue
    expected = license_for(asset)
    path = asset["paths"][0]
    if asset.get("license"):
      if expected is not None and asset["license"] != expected:
        msg = f"{path}: manifest says {asset['license']!r} but the rule table says {expected!r}"
        raise ValueError(msg)
      continue
    if expected is None:
      msg = f"{path} ({asset['asset_class']}) has no license and no rule covers it"
      raise ValueError(msg)
    asset["license"] = expected
    changed += 1
  return changed


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("manifest", type=Path)
  args = parser.parse_args()
  logging.basicConfig(level=logging.INFO, format="%(message)s")
  doc = json.loads(args.manifest.read_text(encoding="utf-8"))
  changed = apply(doc)
  args.manifest.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
  log.info("set license on %d hub row(s) in %s", changed, args.manifest)
  return 0


if __name__ == "__main__":
  sys.exit(main())
