"""``altloc`` and reuse: no finished output or prepared input may stand for a different rule.

Outputs written before ``altloc`` was honoured read the last position of every atom with alternate
locations while their spec said ``"first"``. Each test builds such an old output and checks that it
is recomputed or refused.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import zarr
from typer.testing import CliRunner

from aminx.cli import app
from aminx.host import campaign
from aminx.host.campaign import (
  LEGACY_DONE_MARKER_SCHEMA_VERSION,
  _done_marker_path,
  adopt_legacy_done_markers,
  plan_campaign_manifest,
  run_manifest_row,
)
from aminx.host.campaign_score import (
  ScoreConditionalsUnit,
  plan_score_conditionals_manifest,
  scoring_spec_for_unit,
)
from aminx.run.specs import SamplingSpecification
from aminx.training.dataloading import preprocess

ROW_HASH = "row_hash_for_altloc_reuse"
CHECKPOINT = "proteinmpnn_v_48_020"


def _atom(serial: int, name: str, alt: str, x: float, record: str = "ATOM", res: str = "SER") -> str:
  return (
    f"{record:<6}{serial:5d}  {name:<3}{alt}{res:>3} A   1    "
    f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}{0.5:6.2f}{10.0:6.2f}           {name[0]:>2}\n"
  )


ALTERNATES = _atom(1, "CA", "A", 1.0) + _atom(2, "CA", "B", 2.0)
PLAIN = _atom(1, "CA", " ", 1.0)


def _manifest(tmp_path: Path, text: str, **spec: Any) -> tuple[Path, Path]:
  pdb = tmp_path / "structure.pdb"
  pdb.write_text(text)
  output = tmp_path / "row_output.zarr"
  payload = {"inputs": [str(pdb)], "output_h5_path": str(output), "random_seed": 1, **spec}
  path = tmp_path / "manifest.json"
  path.write_text(
    json.dumps(
      {
        "schema_version": campaign.MANIFEST_SCHEMA_VERSION,
        "rows": [
          {"manifest_row_hash": ROW_HASH, "job_id": "j", "job_index": 0, "sampling_spec": payload},
        ],
      },
    ),
  )
  return path, output


def _fake_sample(spec: Any) -> dict[str, Any]:
  root = zarr.open_group(str(spec.output_h5_path), mode="a")
  root.create_array(name="sequences", shape=(1,), dtype="int32")[...] = np.array([1], dtype=np.int32)
  return {"status": "completed"}


def _run(manifest: Path) -> dict[str, Any]:
  with patch("aminx.host.campaign.sample", side_effect=_fake_sample):
    return run_manifest_row(str(manifest), row_hash=ROW_HASH, lock_backend="local_fs")


def test_a_stamp_from_before_the_repair_is_recomputed_not_reused(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """The old payload also said ``altloc="first"``; only the numerics epoch tells the two apart."""
  manifest, _ = _manifest(tmp_path, ALTERNATES, altloc="first")
  with monkeypatch.context() as old:
    old.setattr(campaign, "SAMPLING_NUMERICS_EPOCH", 5)
    assert _run(manifest)["status"] == "completed"
  again = _run(manifest)
  assert again["status"] == "completed"
  assert again["reuse"]["reason"] == "input_hash_mismatch"
  assert _run(manifest)["status"] == "already_done", "control: the new stamp is reused"


@pytest.mark.parametrize(
  ("text", "mode", "adopted"),
  [
    (ALTERNATES, "first", False),
    (ALTERNATES, "occupancy", False),
    (ALTERNATES, "all", True),
    (ALTERNATES, "last", True),
    (PLAIN, "first", True),
  ],
)
def test_adopt_legacy_only_keeps_outputs_the_mode_would_reproduce(
  tmp_path: Path,
  text: str,
  mode: str,
  adopted: bool,  # noqa: FBT001
) -> None:
  manifest, output = _manifest(tmp_path, text, altloc=mode)
  _run(manifest)
  marker = json.loads(_done_marker_path(output).read_text())
  keys = (
    "manifest_row_hash",
    "attempt_id",
    "output_h5_path",
    "content_digest_sha256",
    "lock_backend",
    "completed_at_unix_s",
  )
  v2 = {k: marker[k] for k in keys} | {"schema_version": LEGACY_DONE_MARKER_SCHEMA_VERSION}
  _done_marker_path(output).write_text(json.dumps(v2))
  entry = adopt_legacy_done_markers(manifest)["rows"][0]
  assert entry["adopted"] is adopted
  if not adopted:
    assert entry["skipped"] == "altloc_last_position_output"


def _plan(mode: str) -> dict[str, Any]:
  spec = SamplingSpecification(inputs=["x.pdb"], checkpoint_id=CHECKPOINT, altloc=mode)
  return plan_campaign_manifest(
    base_spec=spec,
    campaign_id="c",
    designs_per_library_type=1,
    samples_chunk_size=1,
    output_root="/out",
  )[0]


def test_rows_that_differ_only_in_altloc_do_not_share_an_output() -> None:
  rows = {mode: _plan(mode) for mode in ("first", "occupancy", "all", "last")}
  assert len({r["manifest_row_hash"] for r in rows.values()}) == 4
  assert len({r["output_h5_path"] for r in rows.values()}) == 4
  assert [r["sampling_spec"]["altloc"] for r in rows.values()] == list(rows)


def test_campaign_plan_cli_carries_altloc_into_the_rows(tmp_path: Path) -> None:
  args = [
    "--inputs", "x.pdb", "--campaign-id", "c", "--output-root", str(tmp_path / "out"),
    "--designs-per-library-type", "1", "--samples-chunk-size", "1", "--altloc", "occupancy",
    "--residue-reading", "proteinmpnn",
  ]
  typer_manifest = tmp_path / "typer.json"
  result = CliRunner().invoke(
    app,
    ["campaign", "plan", *args, "--manifest-path", str(typer_manifest), "--checkpoint-id", CHECKPOINT],
  )
  assert result.exit_code == 0, result.output
  rows = json.loads(typer_manifest.read_text())["rows"]
  assert {r["sampling_spec"]["altloc"] for r in rows} == {"occupancy"}
  assert {r["sampling_spec"]["residue_reading"] for r in rows} == {"proteinmpnn"}


@pytest.mark.parametrize("command", ["plan", "ramp-plan"])
def test_campaign_module_handlers_put_both_settings_in_the_base_spec(
  tmp_path: Path,
  command: str,
) -> None:
  import argparse

  parser = argparse.ArgumentParser()
  subparsers = parser.add_subparsers()
  getattr(campaign, f"_add_{command.replace('-', '_')}_parser")(subparsers)
  required = {
    "plan": ["--manifest-path", str(tmp_path / "m.json"), "--designs-per-library-type", "1"],
    "ramp-plan": ["--manifest-dir", str(tmp_path), "--stage-designs-per-library-type", "1"],
  }[command]
  args = parser.parse_args(
    [command, "--inputs", "x.pdb", "--campaign-id", "c", "--output-root", "o",
     "--samples-chunk-size", "1", "--altloc", "occupancy", "--residue-reading", "proteinmpnn",
     *required],
  )
  seen: list[SamplingSpecification] = []

  def capture(*_args: Any, **kwargs: Any) -> None:
    seen.append(kwargs["base_spec"])
    raise KeyboardInterrupt

  writer = "write_campaign_manifest" if command == "plan" else "plan_scale_ramp"
  handler = getattr(campaign, f"_handle_{command.replace('-', '_')}_command")
  with patch.object(campaign, writer, capture), pytest.raises(KeyboardInterrupt):
    handler(args)
  assert (seen[0].altloc, seen[0].residue_reading) == ("occupancy", "proteinmpnn")


@pytest.mark.parametrize("command", ["sample", "score"])
def test_run_commands_put_the_residue_reading_in_the_spec(command: str) -> None:
  seen: list[Any] = []

  def capture(spec: Any, *_args: Any, **_kwargs: Any) -> None:
    seen.append(spec)
    raise KeyboardInterrupt

  with patch(f"aminx.host.runner.{command}", capture):
    CliRunner().invoke(
      app,
      ["run", "--residue-reading", "proteinmpnn", command, "--inputs", "x.pdb"]
      + (["--sequences-to-score", "AAAA"] if command == "score" else []),
    )
  assert [spec.residue_reading for spec in seen] == ["proteinmpnn"]


@pytest.mark.parametrize("command", ["plan", "ramp-plan"])
def test_campaign_module_parsers_take_altloc(command: str) -> None:
  import argparse

  parser = argparse.ArgumentParser()
  subparsers = parser.add_subparsers()
  getattr(campaign, f"_add_{command.replace('-', '_')}_parser")(subparsers)
  required = {
    "plan": ["--manifest-path", "m", "--designs-per-library-type", "1"],
    "ramp-plan": ["--manifest-dir", "m", "--stage-designs-per-library-type", "1"],
  }[command]
  base = [command, "--inputs", "x", "--campaign-id", "c", "--output-root", "o",
          "--samples-chunk-size", "1", *required]
  assert parser.parse_args(base).altloc == "first"
  assert parser.parse_args([*base, "--altloc", "last"]).altloc == "last"


def test_score_conditionals_rows_carry_altloc(tmp_path: Path) -> None:
  masks = np.tril(np.ones((4, 4), dtype=np.int8), -1)[None]
  masks_path = tmp_path / "masks.npy"
  np.save(masks_path, masks)
  pdb = tmp_path / "s.pdb"
  pdb.write_text(ALTERNATES)

  def row(mode: str, reading: str = "unknown") -> dict[str, Any]:
    unit = ScoreConditionalsUnit(
      label="u",
      structure=str(pdb),
      checkpoint_id=CHECKPOINT,
      sequences=["AAAA"],
      ar_masks_path=str(masks_path),
      designable_mask=[0, 1, 1, 1],
      logits_memory_budget_mb=64,
      max_length=16,
      altloc=mode,
      residue_reading=reading,
    )
    return plan_score_conditionals_manifest(
      [unit], campaign_id="s", output_root=tmp_path, git_sha="0" * 40,
      git_provenance_source="explicit",
    )[0]

  first, occupancy = row("first"), row("occupancy")
  assert first["manifest_row_hash"] != occupancy["manifest_row_hash"]
  payload = occupancy.get("sampling_spec") or occupancy["unit_spec"]
  assert scoring_spec_for_unit(payload, masks).altloc == "occupancy"
  original = row("first", "proteinmpnn")
  assert original["manifest_row_hash"] != first["manifest_row_hash"]
  payload = original.get("sampling_spec") or original["unit_spec"]
  assert scoring_spec_for_unit(payload, masks).residue_reading == "proteinmpnn"
  with pytest.raises(ValueError, match="altloc"):
    row("middle")


def _preprocessing(tmp_path: Path, mode: str) -> preprocess.PreprocessingSpecification:
  (tmp_path / "in").mkdir(exist_ok=True)
  (tmp_path / "in" / "s.pqr").write_text(PLAIN)
  return preprocess.PreprocessingSpecification(
    input_dir=tmp_path / "in",
    output_file=tmp_path / "out.array_record",
    num_workers=0,
    altloc=mode,
  )


@pytest.mark.parametrize("mode", ["first", "all", "last"])
def test_preprocessing_does_not_resume_over_an_entry_with_no_altloc(tmp_path: Path, mode: str) -> None:
  """Entries written before the repair carry no ``altloc``; they were read by highest occupancy."""
  spec = _preprocessing(tmp_path, mode)
  spec.metadata_file.write_text(json.dumps({"id": "s", "status": "success"}) + "\n")
  with pytest.raises(ValueError, match="altloc"):
    preprocess.run_preprocessing_pipeline(spec)


def test_preprocessing_resumes_its_own_mode(tmp_path: Path) -> None:
  old = _preprocessing(tmp_path, "occupancy")
  entry = {"id": "s", "status": "success", "residue_numbering": "proteinmpnn"}
  old.metadata_file.write_text(json.dumps(entry) + "\n")
  assert preprocess.run_preprocessing_pipeline(old)["success_count"] == 1
  old.metadata_file.write_text(json.dumps({**entry, "altloc": "all"}) + "\n")
  assert preprocess.run_preprocessing_pipeline(_preprocessing(tmp_path, "last"))["success_count"] == 1


@pytest.mark.parametrize(("mode", "passed"), [(None, None), ("first", "first")])
def test_preprocessing_default_leaves_the_file_to_the_loader(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  mode: str | None,
  passed: str | None,
) -> None:
  """Default is ``occupancy`` as before: no ``altloc`` reaches the parser, so no rewrite."""
  seen: list[Any] = []

  def parse(_path: Path, **kwargs: Any) -> None:
    seen.append(kwargs["altloc"])
    raise RuntimeError

  monkeypatch.setattr(preprocess, "parse_structure", parse)
  kwargs = {} if mode is None else {"altloc": mode}
  spec = preprocess.PreprocessingSpecification(
    input_dir=tmp_path, output_file=tmp_path / "o.array_record", **kwargs,
  )
  assert spec.altloc == (mode or "occupancy")
  preprocess._worker_process_protein((tmp_path / "s.pqr", spec, tmp_path))  # noqa: SLF001
  assert seen == [passed]


def test_residue_reading_moves_identities_only_when_it_is_set() -> None:
  def plan(**spec: Any) -> dict[str, Any]:
    base = SamplingSpecification(inputs=["x.pdb"], checkpoint_id=CHECKPOINT, **spec)
    return plan_campaign_manifest(
      base_spec=base,
      campaign_id="c",
      designs_per_library_type=1,
      samples_chunk_size=1,
      output_root="/out",
    )[0]

  default, explicit = plan(), plan(residue_reading="unknown")
  other = plan(residue_reading="proteinmpnn")
  assert default["manifest_row_hash"] == explicit["manifest_row_hash"]
  assert other["manifest_row_hash"] != default["manifest_row_hash"]
  assert other["sampling_spec"]["residue_reading"] == "proteinmpnn"
  payload = dict(default["sampling_spec"], inputs=[])
  without = {k: v for k, v in payload.items() if k != "residue_reading"}
  assert (
    campaign.compute_unit_input_hash(payload)[1]["spec_sha256"]
    == campaign.compute_unit_input_hash(without)[1]["spec_sha256"]
  )
  assert (
    campaign.compute_unit_input_hash(other["sampling_spec"] | {"inputs": []})[1]["spec_sha256"]
    != campaign.compute_unit_input_hash(payload)[1]["spec_sha256"]
  )


def test_adopt_legacy_refuses_another_residue_reading(tmp_path: Path) -> None:
  manifest, output = _manifest(tmp_path, PLAIN, altloc="first", residue_reading="proteinmpnn")
  _run(manifest)
  marker = json.loads(_done_marker_path(output).read_text())
  keys = (
    "manifest_row_hash",
    "attempt_id",
    "output_h5_path",
    "content_digest_sha256",
    "lock_backend",
    "completed_at_unix_s",
  )
  v2 = {k: marker[k] for k in keys} | {"schema_version": LEGACY_DONE_MARKER_SCHEMA_VERSION}
  _done_marker_path(output).write_text(json.dumps(v2))
  entry = adopt_legacy_done_markers(manifest)["rows"][0]
  assert entry["skipped"] == "residue_reading_output"


def test_preprocessing_does_not_resume_over_another_residue_reading(tmp_path: Path) -> None:
  metadata = tmp_path / "metadata.jsonl"
  metadata.write_text(json.dumps({"id": "a", "status": "success", "altloc": "first"}) + "\n")
  preprocess._check_resumed_setting(metadata, "residue_reading", "unknown")  # noqa: SLF001
  with pytest.raises(ValueError, match="residue_reading"):
    preprocess._check_resumed_setting(metadata, "residue_reading", "proteinmpnn")  # noqa: SLF001
