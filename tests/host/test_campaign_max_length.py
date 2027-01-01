"""Tests for non-512 ``--max-length`` support and length validation in campaign planning (#2135)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner
from xtrax.run import canonical_json_bytes

from aminx.cli import app
from aminx.host.campaign import (
  MANIFEST_ROW_SCHEMA_VERSION,
  SAMPLING_NUMERICS_EPOCH,
  _resolve_arm,
  campaign_residue_overrides,
  main as campaign_main,
  plan_campaign_manifest,
  run_manifest_row,
  validate_manifest_rows,
)
from aminx.run.specs import SamplingSpecification
from aminx.utils.aa_convert import MPNN_ALPHABET

_CKPT = "ligandmpnn_v_32_020_25"


def _save_overrides(tmp_path: Path, length: int, prefix: str = "") -> tuple[Path, Path]:
  bias = np.zeros((length, 21), dtype=np.float32)
  bias[5, 3] = 1.25
  tie = np.arange(length, dtype=np.int32) // 2
  bias_path = tmp_path / f"{prefix}bias_{length}.npy"
  tie_path = tmp_path / f"{prefix}tie_{length}.npy"
  np.save(bias_path, bias)
  np.save(tie_path, tie)
  return bias_path, tie_path


def _plan_cli_args(tmp_path: Path, *extra: str) -> list[str]:
  return [
    "campaign",
    "plan",
    "--inputs",
    "fake.pdb",
    "--campaign-id",
    "len256",
    "--manifest-path",
    str(tmp_path / "manifest.json"),
    "--output-root",
    str(tmp_path / "out"),
    "--designs-per-library-type",
    "1",
    "--samples-chunk-size",
    "1",
    "--checkpoint-id",
    _CKPT,
    *extra,
  ]


def _ramp_plan_cli_args(tmp_path: Path, *extra: str) -> list[str]:
  return [
    "campaign",
    "ramp-plan",
    "--inputs",
    "fake.pdb",
    "--campaign-id",
    "len256-ramp",
    "--manifest-dir",
    str(tmp_path / "manifests"),
    "--output-root",
    str(tmp_path / "out"),
    "--stage-designs-per-library-type",
    "1,2",
    "--samples-chunk-size",
    "1",
    "--checkpoint-id",
    _CKPT,
    *extra,
  ]


def _load_rows(manifest_path: Path) -> list[dict[str, Any]]:
  return json.loads(manifest_path.read_text(encoding="utf-8"))["rows"]


# ---------------------------------------------------------------------------
# Typer CLI: campaign plan & campaign ramp-plan with --max-length 256
# ---------------------------------------------------------------------------


def test_cli_plan_max_length_256_with_arm_bias_and_tie(tmp_path: Path) -> None:
  bias_path, tie_path = _save_overrides(tmp_path, 256)
  result = CliRunner().invoke(
    app,
    _plan_cli_args(
      tmp_path,
      "--max-length",
      "256",
      "--fixed-arm",
      "triad=H38|D73|C143",
      "--bias",
      str(bias_path),
      "--tie-group-map",
      str(tie_path),
    ),
  )
  assert result.exit_code == 0, result.output
  rows = _load_rows(tmp_path / "manifest.json")
  assert rows
  validate_manifest_rows(rows)

  for row in rows:
    spec = row["sampling_spec"]
    assert spec["max_length"] == 256
    fixed_mask = np.asarray(spec["fixed_mask"])
    fixed_tokens = np.asarray(spec["fixed_tokens"])
    bias = np.asarray(spec["bias"])
    tie = np.asarray(spec["tie_group_map"])

    assert fixed_mask.shape == (256,)
    assert fixed_tokens.shape == (256,)
    assert bias.shape == (256, 21)
    assert tie.shape == (256,)
    assert sorted(np.nonzero(fixed_mask)[0].tolist()) == [38, 73, 143]
    assert [MPNN_ALPHABET[int(fixed_tokens[p])] for p in (38, 73, 143)] == ["H", "D", "C"]
    assert float(bias[5, 3]) == pytest.approx(1.25)


def test_cli_ramp_plan_max_length_256_with_arm_bias_and_tie(tmp_path: Path) -> None:
  bias_path, tie_path = _save_overrides(tmp_path, 256)
  result = CliRunner().invoke(
    app,
    _ramp_plan_cli_args(
      tmp_path,
      "--max-length",
      "256",
      "--fixed-arm",
      "triad=H38|D73|C143",
      "--bias",
      str(bias_path),
      "--tie-group-map",
      str(tie_path),
    ),
  )
  assert result.exit_code == 0, result.output
  manifests = sorted((tmp_path / "manifests").glob("*.manifest.json"))
  assert len(manifests) == 2
  for manifest in manifests:
    rows = _load_rows(manifest)
    assert rows
    validate_manifest_rows(rows)
    for row in rows:
      spec = row["sampling_spec"]
      assert spec["max_length"] == 256
      assert len(spec["fixed_mask"]) == 256
      assert len(spec["fixed_tokens"]) == 256
      assert np.asarray(spec["bias"]).shape == (256, 21)
      assert len(spec["tie_group_map"]) == 256


@pytest.mark.parametrize("subcommand", ["plan", "ramp-plan"])
def test_cli_bias_help_does_not_hardcode_512(subcommand: str) -> None:
  result = CliRunner().invoke(app, ["campaign", subcommand, "--help"])
  assert result.exit_code == 0, result.output
  plain = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
  assert "max_length=512" not in plain
  assert "--max-length" in plain


# ---------------------------------------------------------------------------
# Argparse entrypoint parity (`campaign.py main()`) & residue overrides
# ---------------------------------------------------------------------------


def test_argparse_plan_max_length_256_parity(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  bias_path, tie_path = _save_overrides(tmp_path, 256)
  captured: dict[str, Any] = {}
  monkeypatch.setattr(
    "aminx.host.campaign.write_campaign_manifest", lambda **kw: captured.update(kw),
  )
  code = campaign_main(
    [
      "plan",
      "--inputs",
      "fake.pdb",
      "--campaign-id",
      "ap-256",
      "--manifest-path",
      str(tmp_path / "m.json"),
      "--output-root",
      str(tmp_path / "out"),
      "--designs-per-library-type",
      "1",
      "--samples-chunk-size",
      "1",
      "--max-length",
      "256",
      "--fixed-arm",
      "triad=H38|D73|C143",
      "--bias",
      str(bias_path),
      "--tie-group-map",
      str(tie_path),
    ],
  )
  assert code == 0
  base = captured["base_spec"]
  assert base.max_length == 256
  assert np.asarray(base.bias).shape == (256, 21)
  assert np.asarray(base.tie_group_map).shape == (256,)
  assert captured["fixed_arms"] == {"triad": "H38|D73|C143"}


def test_argparse_ramp_plan_max_length_256_parity(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  bias_path, tie_path = _save_overrides(tmp_path, 256)
  captured: dict[str, Any] = {}

  def _fake_plan_scale_ramp(**kw: Any) -> dict[str, Any]:
    captured.update(kw)
    return {"stages": []}

  monkeypatch.setattr("aminx.host.campaign.plan_scale_ramp", _fake_plan_scale_ramp)
  code = campaign_main(
    [
      "ramp-plan",
      "--inputs",
      "fake.pdb",
      "--campaign-id",
      "ap-ramp-256",
      "--manifest-dir",
      str(tmp_path / "manifests"),
      "--output-root",
      str(tmp_path / "out"),
      "--stage-designs-per-library-type",
      "1,2",
      "--samples-chunk-size",
      "1",
      "--max-length",
      "256",
      "--fixed-arm",
      "triad=H38|D73|C143",
      "--bias",
      str(bias_path),
      "--tie-group-map",
      str(tie_path),
    ],
  )
  assert code == 0
  base = captured["base_spec"]
  assert base.max_length == 256
  assert np.asarray(base.bias).shape == (256, 21)
  assert np.asarray(base.tie_group_map).shape == (256,)


def test_campaign_residue_overrides_respects_max_length_and_default(tmp_path: Path) -> None:
  bias_256, tie_256 = _save_overrides(tmp_path, 256)
  bias_512, tie_512 = _save_overrides(tmp_path, 512)

  ov_256 = campaign_residue_overrides(bias_256, tie_256, max_length=256)
  assert ov_256["bias"].shape == (256, 21)
  assert ov_256["tie_group_map"].shape == (256,)

  ov_default = campaign_residue_overrides(bias_512, tie_512)
  assert ov_default["bias"].shape == (512, 21)
  assert ov_default["tie_group_map"].shape == (512,)

  with pytest.raises(ValueError, match="expected \\(256, 21\\)"):
    campaign_residue_overrides(bias_512, None, max_length=256)

  with pytest.raises(ValueError, match="expected \\(256,\\)"):
    campaign_residue_overrides(None, tie_512, max_length=256)


# ---------------------------------------------------------------------------
# Negative controls: mismatched lengths & invalid max_length
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_max_length", ["0", "-1", "-256"])
def test_cli_plan_rejects_non_positive_max_length(tmp_path: Path, bad_max_length: str) -> None:
  result = CliRunner().invoke(
    app, _plan_cli_args(tmp_path, "--max-length", bad_max_length),
  )
  assert result.exit_code != 0
  assert isinstance(result.exception, ValueError)
  assert "--max-length" in str(result.exception)
  assert not (tmp_path / "manifest.json").exists()


@pytest.mark.parametrize("bad_max_length", ["0", "-5"])
def test_cli_ramp_plan_rejects_non_positive_max_length(tmp_path: Path, bad_max_length: str) -> None:
  result = CliRunner().invoke(
    app, _ramp_plan_cli_args(tmp_path, "--max-length", bad_max_length),
  )
  assert result.exit_code != 0
  assert isinstance(result.exception, ValueError)
  assert "--max-length" in str(result.exception)


@pytest.mark.parametrize("subcommand", ["plan", "ramp-plan"])
@pytest.mark.parametrize("bad_max_length", ["0", "-1"])
def test_argparse_rejects_non_positive_max_length(
  tmp_path: Path, subcommand: str, bad_max_length: str,
) -> None:
  if subcommand == "plan":
    argv = [
      "plan",
      "--inputs",
      "fake.pdb",
      "--campaign-id",
      "bad",
      "--manifest-path",
      str(tmp_path / "m.json"),
      "--output-root",
      str(tmp_path / "out"),
      "--designs-per-library-type",
      "1",
      "--samples-chunk-size",
      "1",
      "--max-length",
      bad_max_length,
    ]
  else:
    argv = [
      "ramp-plan",
      "--inputs",
      "fake.pdb",
      "--campaign-id",
      "bad",
      "--manifest-dir",
      str(tmp_path / "manifests"),
      "--output-root",
      str(tmp_path / "out"),
      "--stage-designs-per-library-type",
      "1,2",
      "--samples-chunk-size",
      "1",
      "--max-length",
      bad_max_length,
    ]
  with pytest.raises(ValueError, match="--max-length"):
    campaign_main(argv)


def test_resolve_arm_rejects_wrong_length_array_and_npy(tmp_path: Path) -> None:
  wrong_array = np.zeros(512, dtype=np.float32)
  wrong_array[10] = 1.0
  with pytest.raises(ValueError, match="length 512.*expected length 256"):
    _resolve_arm("triad", wrong_array, length=256)

  npy_path = tmp_path / "mask_512.npy"
  np.save(npy_path, wrong_array)
  with pytest.raises(ValueError, match="length 512.*expected length 256"):
    _resolve_arm("triad", npy_path, length=256)

  with pytest.raises(ValueError, match="length 512.*expected length 256"):
    _resolve_arm("triad", str(npy_path), length=256)


def test_patched_max_length_mismatch_raises_in_validate_and_run_manifest_row(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Patching max_length=256 onto a 512-planned row fails before model load/broadcast."""
  bias_512, tie_512 = _save_overrides(tmp_path, 512)
  base_spec = SamplingSpecification(
    inputs=["fake.pdb"],
    checkpoint_id=_CKPT,
    **campaign_residue_overrides(bias_512, tie_512),
  )
  rows = plan_campaign_manifest(
    base_spec=base_spec,
    campaign_id="mismatch-test",
    output_root=tmp_path / "out",
    designs_per_library_type=1,
    samples_chunk_size=1,
    fixed_arms={"triad": "H38|D73|C143"},
  )
  # Patch max_length from 512 -> 256 while arrays remain length 512.
  patched_row = json.loads(json.dumps(rows[0]))
  patched_row["sampling_spec"]["max_length"] = 256

  with pytest.raises(ValueError, match="fixed_mask.*length 512.*max_length=256"):
    validate_manifest_rows([patched_row])

  def _must_not_run(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("sample() must not be called when array lengths mismatch max_length")

  monkeypatch.setattr("aminx.host.campaign.sample", _must_not_run)
  monkeypatch.setattr("aminx.host.campaign.sample_multistate_poe_campaign_row", _must_not_run)

  with pytest.raises(ValueError, match="fixed_mask.*length 512.*max_length=256"):
    run_manifest_row([patched_row], row_index=0)


@pytest.mark.parametrize("field_name", ["fixed_tokens", "bias", "tie_group_map"])
def test_validate_and_run_catch_each_mismatched_field_individually(
  tmp_path: Path, field_name: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Each per-position array field is independently validated against max_length."""
  bias_512, tie_512 = _save_overrides(tmp_path, 512)
  base_spec = SamplingSpecification(
    inputs=["fake.pdb"],
    checkpoint_id=_CKPT,
    fixed_tokens=np.zeros(512, dtype=np.int32) if field_name == "fixed_tokens" else None,
    bias=np.load(bias_512) if field_name == "bias" else None,
    tie_group_map=np.load(tie_512) if field_name == "tie_group_map" else None,
  )
  rows = plan_campaign_manifest(
    base_spec=base_spec,
    campaign_id=f"mismatch-{field_name}",
    output_root=tmp_path / f"out_{field_name}",
    designs_per_library_type=1,
    samples_chunk_size=1,
  )
  patched_row = json.loads(json.dumps(rows[0]))
  patched_row["sampling_spec"]["max_length"] = 256

  with pytest.raises(ValueError, match=f"{field_name}.*length 512.*max_length=256"):
    validate_manifest_rows([patched_row])

  def _must_not_run(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("sample() must not be called on length mismatch")

  monkeypatch.setattr("aminx.host.campaign.sample", _must_not_run)
  monkeypatch.setattr("aminx.host.campaign.sample_multistate_poe_campaign_row", _must_not_run)

  with pytest.raises(ValueError, match=f"{field_name}.*length 512.*max_length=256"):
    run_manifest_row([patched_row], row_index=0)


# ---------------------------------------------------------------------------
# Golden-hash stability & SAMPLING_NUMERICS_EPOCH pin
# ---------------------------------------------------------------------------


def test_omitting_max_length_preserves_golden_manifest_row_hash_and_512_lengths(
  tmp_path: Path,
) -> None:
  """Omitting --max-length keeps 512 lengths, golden manifest_row_hash, and epoch=10."""
  assert SAMPLING_NUMERICS_EPOCH == 10

  manifest_default = tmp_path / "default.manifest.json"
  manifest_256 = tmp_path / "m256.manifest.json"

  res_default = CliRunner().invoke(
    app,
    [
      "campaign",
      "plan",
      "--inputs",
      "fake.pdb",
      "--campaign-id",
      "golden-hash",
      "--manifest-path",
      str(manifest_default),
      "--output-root",
      str(tmp_path / "out_default"),
      "--designs-per-library-type",
      "1",
      "--samples-chunk-size",
      "1",
      "--checkpoint-id",
      _CKPT,
      "--fixed-arm",
      "triad=H38|D73|C143",
    ],
  )
  assert res_default.exit_code == 0, res_default.output

  res_256 = CliRunner().invoke(
    app,
    [
      "campaign",
      "plan",
      "--inputs",
      "fake.pdb",
      "--campaign-id",
      "golden-hash",
      "--manifest-path",
      str(manifest_256),
      "--output-root",
      str(tmp_path / "out_256"),
      "--designs-per-library-type",
      "1",
      "--samples-chunk-size",
      "1",
      "--checkpoint-id",
      _CKPT,
      "--fixed-arm",
      "triad=H38|D73|C143",
      "--max-length",
      "256",
    ],
  )
  assert res_256.exit_code == 0, res_256.output

  rows_default = _load_rows(manifest_default)
  rows_256 = _load_rows(manifest_256)
  assert len(rows_default) == len(rows_256) > 0

  # Verify default rows carry 512-length arrays and exact pre-existing hash_payload formula
  # (with max_length excluded from build_manifest_row's hash_payload).
  for row_default, row_256 in zip(rows_default, rows_256, strict=True):
    spec_default = row_default["sampling_spec"]
    assert spec_default["max_length"] == 512
    assert len(spec_default["fixed_mask"]) == 512
    assert len(spec_default["fixed_tokens"]) == 512

    expected_payload = {
      "schema_version": MANIFEST_ROW_SCHEMA_VERSION,
      "campaign_id": "golden-hash",
      "job_id": row_default["job_id"],
      "chunk_id": int(row_default["chunk_id"]),
      "sample_start": int(row_default["sample_start"]),
      "sample_count": int(row_default["sample_count"]),
      "fixed_policy": row_default["fixed_policy"],
      "state_weight_profile": row_default["state_weight_profile"],
      "model_family": str(spec_default["model_family"] or ""),
      "ligand_conditioning": bool(row_default["ligand_conditioning"]),
      "sidechain_conditioning": bool(row_default["sidechain_conditioning"]),
      "multi_state_strategy": str(row_default["multi_state_strategy"] or ""),
      "temperature": [str(float(t)) for t in row_default["temperature"]],
      "backbone_noise": [str(float(n)) for n in row_default["backbone_noise"]],
    }
    expected_hash = hashlib.sha256(canonical_json_bytes(expected_payload)).hexdigest()
    assert row_default["manifest_row_hash"] == expected_hash
    # Because max_length is NOT in hash_payload, 256 and 512 share identical manifest_row_hash.
    assert row_256["manifest_row_hash"] == expected_hash
