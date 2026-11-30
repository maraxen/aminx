# ruff: noqa: INP001
"""Sealed oracle for the laser_h_out wave.

Loads ``laser_h_out/h_out_{f64,f32}.npz`` from ``AMINX_LASER_ORACLE_DIR``.
A missing file raises ``OracleAbsentError``. When ``oracle_manifest.toml``
records the dump, the hash has to match; a present file with no sha entry fails.
"""

from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path

import numpy as np
from port.reference.laser_score.sealed import OracleAbsentError, oracle_root

from aminx.families.laser_mpnn.featurize import (
  _extend,  # same NeRF extension upstream extend_coordinates uses
)

__all__ = ["OracleAbsentError", "load", "near_miss"]

_RELATIVE = {
  "f64": "laser_h_out/h_out_f64.npz",
  "f32": "laser_h_out/h_out_f32.npz",
}


def _file_sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


def _manifest_sha(root: Path, relative: str) -> str | None:
  manifest = root / "oracle_manifest.toml"
  if not manifest.is_file():
    return None
  document = tomllib.loads(manifest.read_text(encoding="utf-8"))
  rows = document.get("dump", [])
  if not isinstance(rows, list):
    return None
  for row in rows:
    if not isinstance(row, dict):
      continue
    recorded = str(row.get("path", "")).replace("\\", "/")
    if recorded == relative:
      sha = row.get("sha256")
      return str(sha) if isinstance(sha, str) else None
  return None


def load(precision: str) -> np.lib.npyio.NpzFile:
  """Return the hydrogen-output dump for ``precision`` (``f64`` or ``f32``)."""
  relative = _RELATIVE[precision]
  root = oracle_root()
  path = root / relative
  if not root.is_dir() or not path.is_file():
    msg = f"oracle dump absent: {path}"
    raise OracleAbsentError(msg)
  expected = _manifest_sha(root, relative)
  if expected is None:
    msg = f"no sha256 entry for {relative}"
    raise RuntimeError(msg)
  actual = _file_sha256(path)
  if actual != expected:
    msg = f"sealed npz hash mismatch: {actual} != {expected}"
    raise RuntimeError(msg)
  return np.load(path)


def near_miss(fa: np.ndarray, phi: np.ndarray, *, bond: float, plus_180: bool) -> np.ndarray:
  """NH placed at ``bond`` angstroms, with or without the upstream +180 degree shift."""
  working = np.dtype(np.float32)
  coords = np.asarray(fa, dtype=working)
  angle_phi = np.asarray(phi, dtype=working).reshape(-1, 1)
  parents = np.stack((coords[:, 2], coords[:, 1], coords[:, 0]), axis=1)
  length = np.full((coords.shape[0], 1), working.type(bond), dtype=working)
  angle = np.full(
    (coords.shape[0], 1),
    np.deg2rad(np.asarray(working.type(120), dtype=working)),
    dtype=working,
  )
  dihedral = angle_phi + working.type(180) if plus_180 else angle_phi
  return np.asarray(_extend(parents, length, angle, np.deg2rad(dihedral), working), dtype=working)
