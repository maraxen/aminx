"""Resolve a published checkpoint for a test: skip only when it cannot be obtained."""

from __future__ import annotations

from pathlib import Path

import pytest

from aminx.io.weights import resolve_family_checkpoint


def resolve_published(checkpoint_id: str, family: str) -> Path:
  """Path of the published artifact, sha256-checked.

  Skips when the file is neither on this machine nor downloadable. Every other error (a wrong
  checksum, an HTTP 404) fails the test. Call the loader outside any ``try``: a published file
  that does not load must fail.
  """
  try:
    provenance = resolve_family_checkpoint(checkpoint_id, family=family)
  except FileNotFoundError as exc:
    pytest.skip(f"published checkpoint {checkpoint_id!r} is not available: {exc}")
  return Path(provenance.path)
