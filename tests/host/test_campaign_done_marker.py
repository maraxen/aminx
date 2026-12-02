"""Tests for host/campaign.py's done-marker write/validate round-trip against Zarr stores."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import zarr

from xtrax.run import zarr_content_digest

from aminx.host.campaign import (
  DONE_MARKER_SCHEMA_VERSION,
  StaleDoneMarkerSchemaError,
  _done_marker_path,
  _invalidate_stale_output,
  _read_done_marker,
  _validate_done_marker,
  _write_done_marker,
)


def _make_store(tmp_path: Path) -> Path:
  store_path = tmp_path / "output.zarr"
  root = zarr.open_group(str(store_path), mode="a")
  arr = root.create_array(name="data", shape=(2,), dtype="int32")
  arr[...] = np.array([1, 2], dtype=np.int32)
  return store_path


def test_write_then_validate_succeeds(tmp_path: Path) -> None:
  store_path = _make_store(tmp_path)
  marker_path = _done_marker_path(store_path)
  digest = zarr_content_digest(store_path)

  _write_done_marker(
    marker_path=marker_path,
    output_h5_path=store_path,
    manifest_row_hash="hash123",
    attempt_id="attempt1",
    content_digest_sha256=digest,
    lock_backend="local_fs",
  )
  marker = _read_done_marker(marker_path)
  assert marker is not None
  assert "artifact_sha256" not in marker  # dropped -- redundant with content digest

  _validate_done_marker(
    marker=marker,
    marker_path=marker_path,
    output_h5_path=store_path,
    manifest_row_hash="hash123",
  )  # should not raise


def test_validate_rejects_schema_mismatch(tmp_path: Path) -> None:
  store_path = _make_store(tmp_path)
  marker_path = _done_marker_path(store_path)
  bad_marker = {
    "schema_version": "some_old_h5_era_schema",
    "manifest_row_hash": "hash123",
    "content_digest_sha256": zarr_content_digest(store_path),
  }
  # Schema mismatch raises the stale-marker subclass specifically, distinct from the
  # other three checks below (which stay plain ValueError -- real corruption, not a
  # superseded-schema situation that's safe to invalidate and recompute).
  with pytest.raises(StaleDoneMarkerSchemaError, match="schema mismatch"):
    _validate_done_marker(
      marker=bad_marker,
      marker_path=marker_path,
      output_h5_path=store_path,
      manifest_row_hash="hash123",
    )


def test_validate_rejects_manifest_hash_mismatch(tmp_path: Path) -> None:
  store_path = _make_store(tmp_path)
  marker_path = _done_marker_path(store_path)
  marker = {
    "schema_version": DONE_MARKER_SCHEMA_VERSION,
    "manifest_row_hash": "different_hash",
    "content_digest_sha256": zarr_content_digest(store_path),
  }
  with pytest.raises(ValueError, match="manifest hash mismatch"):
    _validate_done_marker(
      marker=marker,
      marker_path=marker_path,
      output_h5_path=store_path,
      manifest_row_hash="hash123",
    )


def test_validate_rejects_missing_output(tmp_path: Path) -> None:
  store_path = tmp_path / "missing.zarr"
  marker_path = _done_marker_path(store_path)
  marker = {
    "schema_version": DONE_MARKER_SCHEMA_VERSION,
    "manifest_row_hash": "hash123",
    "content_digest_sha256": "irrelevant",
  }
  with pytest.raises(ValueError, match="output.*missing"):
    _validate_done_marker(
      marker=marker,
      marker_path=marker_path,
      output_h5_path=store_path,
      manifest_row_hash="hash123",
    )


def test_invalidate_stale_output_removes_zarr_store_and_marker(tmp_path: Path) -> None:
  store_path = _make_store(tmp_path)
  marker_path = _done_marker_path(store_path)
  marker_path.write_text('{"schema_version": "some_old_h5_era_schema"}')

  _invalidate_stale_output(marker_path=marker_path, output_h5_path=store_path)

  assert not store_path.exists()
  assert not marker_path.exists()


def test_invalidate_stale_output_removes_legacy_h5_file(tmp_path: Path) -> None:
  """Pre-Zarr-migration rows wrote a single HDF5 file at this path, not a directory."""
  legacy_path = tmp_path / "row_output.h5"
  legacy_path.write_bytes(b"not a real hdf5 file, just a stand-in")
  marker_path = _done_marker_path(legacy_path)
  marker_path.write_text('{"schema_version": "campaign_done_marker_v1"}')

  _invalidate_stale_output(marker_path=marker_path, output_h5_path=legacy_path)

  assert not legacy_path.exists()
  assert not marker_path.exists()


def test_invalidate_stale_output_tolerates_missing_artifact(tmp_path: Path) -> None:
  """The output may already be gone (e.g. a prior partial cleanup); only the marker remains."""
  missing_path = tmp_path / "already_gone.zarr"
  marker_path = _done_marker_path(missing_path)
  marker_path.write_text('{"schema_version": "campaign_done_marker_v1"}')

  _invalidate_stale_output(marker_path=marker_path, output_h5_path=missing_path)

  assert not marker_path.exists()


def test_validate_detects_corrupted_content(tmp_path: Path) -> None:
  """Simulates post-completion corruption: array mutated after the marker was written."""
  store_path = _make_store(tmp_path)
  marker_path = _done_marker_path(store_path)
  digest = zarr_content_digest(store_path)
  _write_done_marker(
    marker_path=marker_path,
    output_h5_path=store_path,
    manifest_row_hash="hash123",
    attempt_id="attempt1",
    content_digest_sha256=digest,
    lock_backend="local_fs",
  )
  marker = _read_done_marker(marker_path)
  assert marker is not None

  root = zarr.open_group(str(store_path), mode="a")
  root["data"][...] = np.array([999, 999], dtype=np.int32)

  with pytest.raises(ValueError, match="content digest mismatch"):
    _validate_done_marker(
      marker=marker,
      marker_path=marker_path,
      output_h5_path=store_path,
      manifest_row_hash="hash123",
    )


def test_v1_done_marker_recovers_cleanly_and_adopt_legacy_skips_v1(tmp_path: Path) -> None:
  """#2148 regression: v1 done markers invalidate and recompute without hard error."""
  import json
  from unittest.mock import patch

  from aminx.host.campaign import (
    MANIFEST_SCHEMA_VERSION,
    adopt_legacy_done_markers,
    execute_manifest,
    write_manifest,
  )

  pdb = tmp_path / "struct.pdb"
  pdb.write_text("ATOM      1  N   MET A   1       0.000   0.000   0.000\n")
  out_path = tmp_path / "legacy_v1_row.zarr"
  manifest_path = tmp_path / "manifest.json"
  row_hash = "v1_marker_regression_hash"
  write_manifest(
    manifest_path,
    [
      {
        "manifest_row_hash": row_hash,
        "job_id": "job0",
        "job_index": 0,
        "sampling_spec": {
          "inputs": [str(pdb)],
          "output_h5_path": str(out_path),
        },
      },
    ],
    metadata={"schema_version": MANIFEST_SCHEMA_VERSION},
  )

  # Pre-Zarr v1 artifact (legacy file) + v1 done marker, plus test adopt-legacy skip.
  out_path.write_bytes(b"legacy-v1-hdf5-bytes")
  marker_path = _done_marker_path(out_path)
  marker_path.write_text(
    json.dumps(
      {
        "schema_version": "campaign_done_marker_v1",
        "manifest_row_hash": row_hash,
        "artifact_sha256": "deadbeef",
      },
    ),
  )

  adopt_report = adopt_legacy_done_markers(manifest_path)
  assert adopt_report["adopted_rows"] == 0
  assert adopt_report["rows"][0]["skipped"] == "not_v2:campaign_done_marker_v1"

  def _fake_sample(spec: object) -> dict[str, str]:
    root = zarr.open_group(str(spec.output_h5_path), mode="a")  # type: ignore[attr-defined]
    arr = root.create_array(name="sequences", shape=(1,), dtype="int32")
    arr[...] = np.array([11], dtype=np.int32)
    return {"status": "completed"}

  with patch("aminx.host.campaign.sample", side_effect=_fake_sample) as mock_sample:
    summary = execute_manifest(manifest_path)

  mock_sample.assert_called_once()
  assert summary["failed_rows"] == 0
  assert summary["successful_rows"] == 1
  assert summary["recomputed_rows"] == 1
  row_res = summary["row_results"][0]
  assert row_res["status"] == "completed"
  assert row_res["reuse"]["decision"] == "recomputed"
  assert row_res["reuse"]["reason"] == "stale_marker_schema"
  assert out_path.is_dir()
  assert not any(".superseded." in p.name for p in tmp_path.iterdir())
  upgraded = _read_done_marker(marker_path)
  assert upgraded is not None
  assert upgraded["schema_version"] == DONE_MARKER_SCHEMA_VERSION
