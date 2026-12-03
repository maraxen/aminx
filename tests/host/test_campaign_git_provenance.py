"""Campaign rows record git provenance without hashing it."""

from __future__ import annotations

from pathlib import Path

import pytest

from aminx.host.campaign import plan_campaign_manifest
from aminx.run.specs import SamplingSpecification

_SHA = "a" * 40


def _fake_capture(*_args: object, **_kwargs: object) -> dict[str, object]:
  """Return a fixed provenance record."""
  return {
    "sha": _SHA,
    "dirty": False,
    "branch": "test",
    "provenance_source": "builtin",
  }


def _spec() -> SamplingSpecification:
  """Return the small sampling spec used by the campaign manifest tests."""
  return SamplingSpecification(
    inputs=["/tmp/test.pdb"],
    checkpoint_id="ckpt_001",
    model_family="ligandmpnn",
    temperature=[1.0],
    backbone_noise=[0.0],
  )


def _plan(tmp_path: Path, **kwargs: object) -> list[dict[str, object]]:
  """Plan one chunk of a campaign."""
  return plan_campaign_manifest(
    base_spec=_spec(),
    campaign_id="prov",
    designs_per_library_type=1,
    samples_chunk_size=1,
    output_root=tmp_path,
    fixed_arms=None,
    state_weight_profiles=("equal",),
    **kwargs,  # type: ignore[arg-type]
  )


def test_capture_fills_git_sha_and_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """A missing git_sha is taken from capture(), including its source."""
  monkeypatch.setattr("aminx.agent.provenance.capture", _fake_capture)
  rows = _plan(tmp_path)
  assert rows
  for row in rows:
    assert row["git_sha"] == _SHA
    assert row["git_provenance_source"] == "builtin"


def test_explicit_git_sha_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """A caller-supplied git_sha is kept and marked as an argument."""
  monkeypatch.setattr("aminx.agent.provenance.capture", _fake_capture)
  rows = _plan(tmp_path, git_sha="deadbeef")
  assert rows
  for row in rows:
    assert row["git_sha"] == "deadbeef"
    assert row["git_provenance_source"] == "argument"


def test_manifest_row_hash_ignores_git_sha(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Captured and explicit shas produce identical manifest_row_hash values."""
  monkeypatch.setattr("aminx.agent.provenance.capture", _fake_capture)
  captured = _plan(tmp_path)
  explicit = _plan(tmp_path / "explicit", git_sha="unknown")
  assert [row["manifest_row_hash"] for row in captured] == [row["manifest_row_hash"] for row in explicit]
  assert captured[0]["git_sha"] != explicit[0]["git_sha"]
  assert captured[0]["git_provenance_source"] != explicit[0]["git_provenance_source"]


def test_write_campaign_manifest_stamps_version_and_git_sha(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """#2149: write_campaign_manifest records aminx_version and git_sha in manifest metadata."""
  import aminx
  from aminx.host.campaign import load_manifest, write_campaign_manifest

  monkeypatch.setattr("aminx.agent.provenance.capture", _fake_capture)
  manifest_path = tmp_path / "manifest.json"
  write_campaign_manifest(
    base_spec=_spec(),
    campaign_id="prov_meta",
    manifest_path=manifest_path,
    designs_per_library_type=1,
    samples_chunk_size=1,
    output_root=tmp_path / "out",
    fixed_arms=None,
    state_weight_profiles=("equal",),
  )
  meta = load_manifest(manifest_path)["metadata"]
  assert meta["aminx_version"] == aminx.__version__
  assert meta["git_sha"] == _SHA
  assert meta["git_provenance_source"] == "builtin"


def test_run_manifest_row_stamps_version_and_git_sha_into_zarr_root_attrs(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """#2149: run_manifest_row stamps aminx_version and git_sha into Zarr root_attrs at write time."""
  from unittest.mock import patch

  import numpy as np
  import zarr

  import aminx
  from aminx.host.campaign import MANIFEST_SCHEMA_VERSION, run_manifest_row, write_manifest

  monkeypatch.setattr("aminx.agent.provenance.capture", _fake_capture)
  pdb = tmp_path / "struct.pdb"
  pdb.write_text("ATOM      1  N   MET A   1       0.000   0.000   0.000\n")
  out_store = tmp_path / "row.zarr"
  manifest_path = tmp_path / "manifest.json"
  row_hash = "prov_zarr_row_hash"
  write_manifest(
    manifest_path,
    [
      {
        "manifest_row_hash": row_hash,
        "job_id": "job0",
        "job_index": 0,
        "sampling_spec": {
          "inputs": [str(pdb)],
          "output_h5_path": str(out_store),
        },
      },
    ],
    metadata={"schema_version": MANIFEST_SCHEMA_VERSION},
  )

  def _fake_sample(spec: object) -> dict[str, str]:
    root = zarr.open_group(str(spec.output_h5_path), mode="a")  # type: ignore[attr-defined]
    arr = root.create_array(name="sequences", shape=(1,), dtype="int32")
    arr[...] = np.array([3], dtype=np.int32)
    return {"status": "completed"}

  with patch("aminx.host.campaign.sample", side_effect=_fake_sample):
    res1 = run_manifest_row(manifest_path, row_hash=row_hash, lock_backend="local_fs")

  assert res1["status"] == "completed"
  root = zarr.open_group(str(out_store), mode="r")
  assert root.attrs["aminx_version"] == aminx.__version__
  assert root.attrs["git_sha"] == _SHA
  assert root.attrs["git_provenance_source"] == "builtin"

  # Done marker digest must match the stamped store so resume reuses cleanly.
  with patch("aminx.host.campaign.sample", side_effect=_fake_sample) as mock_sample:
    res2 = run_manifest_row(manifest_path, row_hash=row_hash, lock_backend="local_fs")
  assert res2["status"] == "already_done"
  mock_sample.assert_not_called()


def test_run_manifest_row_and_execute_manifest_sink_preserve_row_git_sha(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """#2149: execute_manifest(..., sink_root=...) and Zarr root_attrs preserve row git_sha."""
  import json
  from unittest.mock import patch

  import numpy as np
  import zarr

  from aminx.host.campaign import MANIFEST_SCHEMA_VERSION, execute_manifest, write_manifest

  monkeypatch.setattr("aminx.agent.provenance.capture", _fake_capture)
  pdb = tmp_path / "struct.pdb"
  pdb.write_text("ATOM      1  N   MET A   1       0.000   0.000   0.000\n")
  out_store = tmp_path / "row_explicit_sha.zarr"
  sink_root = tmp_path / "sink"
  manifest_path = tmp_path / "manifest.json"
  row_hash = "prov_row_explicit_sha_hash"
  explicit_sha = "b" * 40
  write_manifest(
    manifest_path,
    [
      {
        "manifest_row_hash": row_hash,
        "job_id": "job0",
        "job_index": 0,
        "git_sha": explicit_sha,
        "git_provenance_source": "argument",
        "sampling_spec": {
          "inputs": [str(pdb)],
          "output_h5_path": str(out_store),
        },
      },
    ],
    metadata={"schema_version": MANIFEST_SCHEMA_VERSION, "campaign_id": "prov_sink"},
  )

  def _fake_sample(spec: object) -> dict[str, str]:
    root = zarr.open_group(str(spec.output_h5_path), mode="a")  # type: ignore[attr-defined]
    arr = root.create_array(name="sequences", shape=(1,), dtype="int32")
    arr[...] = np.array([5], dtype=np.int32)
    return {"status": "completed"}

  with patch("aminx.host.campaign.sample", side_effect=_fake_sample):
    summary = execute_manifest(manifest_path, sink_root=sink_root)

  assert summary["failed_rows"] == 0
  root = zarr.open_group(str(out_store), mode="r")
  assert root.attrs["git_sha"] == explicit_sha
  assert root.attrs["git_provenance_source"] == "argument"
  sink_meta = json.loads((sink_root / "campaign_sink_metadata.json").read_text(encoding="utf-8"))
  assert sink_meta["git_sha"] == explicit_sha


def test_campaign_aminx_version_falls_back_to_unknown_on_missing_metadata(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """#2149: _campaign_aminx_version returns 'unknown' on PackageNotFoundError."""
  from importlib.metadata import PackageNotFoundError

  from aminx.host import campaign

  def _raise_missing() -> str:
    raise PackageNotFoundError("aminx")

  monkeypatch.setattr(campaign, "resolve_aminx_version", _raise_missing)
  assert campaign._campaign_aminx_version() == "unknown"
