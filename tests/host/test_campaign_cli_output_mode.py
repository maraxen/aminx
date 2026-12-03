"""``aminx campaign plan`` output-structure CLI surface (debt #2136).

Pins: ``--campaign-output-mode {sequences,sequences_and_logits}`` plus the explicit
``--return-logits`` / ``--allow-logits-in-campaign`` / ``--logits-memory-budget-mb`` flags reach each
row's ``sampling_spec``; ``sequences_and_logits`` without a positive budget is refused; and the
default leaves ``return_logits=False`` and every existing ``compute_unit_input_hash`` unchanged.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from aminx.cli import app
from aminx.host.campaign import (
  _CampaignOutputError,
  compute_unit_input_hash,
  main as campaign_main,
  plan_campaign_manifest,
  validate_manifest_rows,
)
from aminx.run.specs import SamplingSpecification

_CKPT = "ligandmpnn_v_32_020_25"
_WIDE = {"COLUMNS": "240", "TERMINAL_WIDTH": "240"}


def _plan_args(tmp_path: Path, *extra: str, subcommand: str = "plan") -> list[str]:
  common = ["--inputs", "fake.pdb", "--campaign-id", "out-mode", "--output-root", str(tmp_path / "out")]
  if subcommand == "ramp-plan":
    return [
      "campaign", "ramp-plan", *common, "--manifest-dir", str(tmp_path / "manifests"),
      "--stage-designs-per-library-type", "1,2", "--samples-chunk-size", "1",
      "--checkpoint-id", _CKPT, *extra,
    ]
  return [
    "campaign", "plan", *common, "--manifest-path", str(tmp_path / "manifest.json"),
    "--designs-per-library-type", "1", "--samples-chunk-size", "1",
    "--checkpoint-id", _CKPT, *extra,
  ]


def _rows(tmp_path: Path) -> list[dict[str, Any]]:
  return json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["rows"]


def _plain(text: str) -> str:
  """Strip ANSI and Rich box-drawing so wrapped help/error text can be substring-matched."""
  no_ansi = re.sub(r"\x1b\[[0-9;]*m", "", text)
  return " ".join(re.sub(r"[│╭╮╰╯─]", " ", no_ansi).split())


def _base() -> SamplingSpecification:
  return SamplingSpecification(inputs=["fake.pdb"], checkpoint_id=_CKPT)


def _plan(**kwargs: Any) -> list[dict[str, Any]]:
  return plan_campaign_manifest(
    base_spec=kwargs.pop("base_spec", _base()),
    campaign_id="out-mode",
    designs_per_library_type=1,
    samples_chunk_size=1,
    output_root="/tmp/out-mode",  # noqa: S108
    git_sha="0" * 40,
    git_provenance_source="explicit",
    **kwargs,
  )


# --- CLI: default keeps logits off -----------------------------------------------------------


def test_default_output_mode_keeps_return_logits_false(tmp_path: Path) -> None:
  result = CliRunner().invoke(app, _plan_args(tmp_path))
  assert result.exit_code == 0, result.output
  rows = _rows(tmp_path)
  assert rows
  for row in rows:
    spec = row["sampling_spec"]
    assert spec["return_logits"] is False
    assert spec["allow_logits_in_campaign"] is False
    assert spec["logits_memory_budget_mb"] is None


def test_explicit_sequences_mode_equals_default(tmp_path: Path) -> None:
  default_dir, explicit_dir = tmp_path / "d", tmp_path / "e"
  default_dir.mkdir()
  explicit_dir.mkdir()
  assert CliRunner().invoke(app, _plan_args(default_dir)).exit_code == 0
  result = CliRunner().invoke(app, _plan_args(explicit_dir, "--campaign-output-mode", "sequences"))
  assert result.exit_code == 0, result.output
  default_hashes = [r["manifest_row_hash"] for r in _rows(default_dir)]
  explicit_hashes = [r["manifest_row_hash"] for r in _rows(explicit_dir)]
  assert default_hashes == explicit_hashes
  assert [compute_unit_input_hash(r["sampling_spec"])[0] for r in _rows(default_dir)] == [
    compute_unit_input_hash(r["sampling_spec"])[0] for r in _rows(explicit_dir)
  ]


# --- CLI: sequences_and_logits ---------------------------------------------------------------


def test_sequences_and_logits_sets_flags_and_budget(tmp_path: Path) -> None:
  result = CliRunner().invoke(
    app,
    _plan_args(
      tmp_path, "--campaign-output-mode", "sequences_and_logits", "--logits-memory-budget-mb", "256",
    ),
  )
  assert result.exit_code == 0, result.output
  rows = _rows(tmp_path)
  assert rows
  validate_manifest_rows(rows)
  for row in rows:
    spec = row["sampling_spec"]
    assert spec["return_logits"] is True
    assert spec["allow_logits_in_campaign"] is True
    assert spec["logits_memory_budget_mb"] == 256
    # The worker reconstructs the spec from this payload alone: it must be constructible.
    rebuilt = SamplingSpecification(**spec)
    assert rebuilt.return_logits is True
    assert rebuilt.logits_memory_budget_mb == 256


def test_logits_change_the_unit_input_hash(tmp_path: Path) -> None:
  default_dir, logits_dir = tmp_path / "d", tmp_path / "l"
  default_dir.mkdir()
  logits_dir.mkdir()
  assert CliRunner().invoke(app, _plan_args(default_dir)).exit_code == 0
  assert (
    CliRunner()
    .invoke(
      app,
      _plan_args(
        logits_dir, "--campaign-output-mode", "sequences_and_logits",
        "--logits-memory-budget-mb", "64",
      ),
    )
    .exit_code
    == 0
  )
  before = compute_unit_input_hash(_rows(default_dir)[0]["sampling_spec"])[0]
  after = compute_unit_input_hash(_rows(logits_dir)[0]["sampling_spec"])[0]
  assert before != after


@pytest.mark.parametrize("budget", ["0", "-5"])
def test_sequences_and_logits_rejects_non_positive_budget(tmp_path: Path, budget: str) -> None:
  result = CliRunner().invoke(
    app,
    _plan_args(
      tmp_path, "--campaign-output-mode", "sequences_and_logits", "--logits-memory-budget-mb", budget,
    ),
  )
  assert result.exit_code != 0
  assert "--logits-memory-budget-mb" in _plain(result.output)
  assert not (tmp_path / "manifest.json").exists()


def test_sequences_and_logits_requires_a_budget(tmp_path: Path) -> None:
  result = CliRunner().invoke(app, _plan_args(tmp_path, "--campaign-output-mode", "sequences_and_logits"))
  assert result.exit_code != 0
  assert "--logits-memory-budget-mb" in _plain(result.output)
  assert not (tmp_path / "manifest.json").exists()


def test_unknown_output_mode_is_a_usage_error(tmp_path: Path) -> None:
  result = CliRunner().invoke(app, _plan_args(tmp_path, "--campaign-output-mode", "everything"))
  assert result.exit_code == 2
  assert "campaign-output-mode" in _plain(result.output)


# --- CLI: the explicit flags -----------------------------------------------------------------


def test_explicit_flags_without_mode_enable_logits(tmp_path: Path) -> None:
  """--return-logits + --allow-logits-in-campaign + budget works with no --campaign-output-mode."""
  result = CliRunner().invoke(
    app,
    _plan_args(
      tmp_path, "--return-logits", "--allow-logits-in-campaign", "--logits-memory-budget-mb", "32",
    ),
  )
  assert result.exit_code == 0, result.output
  rows = _rows(tmp_path)
  assert rows
  validate_manifest_rows(rows)
  for row in rows:
    spec = row["sampling_spec"]
    assert spec["return_logits"] is True
    assert spec["allow_logits_in_campaign"] is True
    assert spec["logits_memory_budget_mb"] == 32


def test_explicit_sequences_mode_with_return_logits_fails_closed(tmp_path: Path) -> None:
  result = CliRunner().invoke(
    app,
    _plan_args(
      tmp_path, "--campaign-output-mode", "sequences", "--return-logits",
      "--allow-logits-in-campaign", "--logits-memory-budget-mb", "32",
    ),
  )
  assert result.exit_code == 2
  assert "Conflicting" in _plain(result.output)
  assert not (tmp_path / "manifest.json").exists()


def test_return_logits_alone_is_refused(tmp_path: Path) -> None:
  result = CliRunner().invoke(app, _plan_args(tmp_path, "--return-logits"))
  assert result.exit_code != 0
  assert not (tmp_path / "manifest.json").exists()


def test_no_return_logits_with_logits_mode_is_a_conflict(tmp_path: Path) -> None:
  result = CliRunner().invoke(
    app,
    _plan_args(
      tmp_path, "--campaign-output-mode", "sequences_and_logits", "--no-return-logits",
      "--logits-memory-budget-mb", "8",
    ),
  )
  assert result.exit_code != 0
  assert "Conflicting" in _plain(result.output)


def test_ramp_plan_forwards_output_mode(tmp_path: Path) -> None:
  result = CliRunner().invoke(
    app,
    _plan_args(
      tmp_path, "--campaign-output-mode", "sequences_and_logits", "--logits-memory-budget-mb", "128",
      subcommand="ramp-plan",
    ),
  )
  assert result.exit_code == 0, result.output
  manifests = sorted((tmp_path / "manifests").glob("*.manifest.json"))
  assert len(manifests) == 2
  for manifest in manifests:
    for row in json.loads(manifest.read_text(encoding="utf-8"))["rows"]:
      assert row["sampling_spec"]["return_logits"] is True
      assert row["sampling_spec"]["logits_memory_budget_mb"] == 128


# --- --help surfaces the memory tradeoff -----------------------------------------------------


def test_help_documents_memory_tradeoff() -> None:
  result = CliRunner().invoke(app, ["campaign", "plan", "--help"], env=_WIDE)
  assert result.exit_code == 0, result.output
  plain = _plain(result.output)
  for flag in (
    "--campaign-output-mode", "--return-logits", "--allow-logits-in-campaign",
    "--logits-memory-budget-mb",
  ):
    assert flag in plain
  assert "sequences_and_logits" in plain
  assert "Memory tradeoff" in plain


# --- library surface -------------------------------------------------------------------------


def test_planner_default_matches_pre_existing_behaviour() -> None:
  rows = _plan()
  for row in rows:
    assert row["sampling_spec"]["return_logits"] is False
    assert row["sampling_spec"]["allow_logits_in_campaign"] is False
    assert row["sampling_spec"]["logits_memory_budget_mb"] is None


def test_planner_sequences_mode_is_hash_identical_to_unset() -> None:
  unset = _plan()
  sequences = _plan(campaign_output_mode="sequences")
  assert [r["manifest_row_hash"] for r in unset] == [r["manifest_row_hash"] for r in sequences]
  assert [compute_unit_input_hash(r["sampling_spec"])[0] for r in unset] == [
    compute_unit_input_hash(r["sampling_spec"])[0] for r in sequences
  ]


def test_planner_refuses_bad_mode_and_missing_budget() -> None:
  with pytest.raises(_CampaignOutputError, match="campaign_output_mode"):
    _plan(campaign_output_mode="bogus")
  with pytest.raises(_CampaignOutputError, match="logits-memory-budget-mb"):
    _plan(campaign_output_mode="sequences_and_logits")
  with pytest.raises(_CampaignOutputError, match="positive"):
    _plan(campaign_output_mode="sequences_and_logits", logits_memory_budget_mb=0)


def test_planner_budget_from_base_spec_is_honoured() -> None:
  base = SamplingSpecification(inputs=["fake.pdb"], checkpoint_id=_CKPT, logits_memory_budget_mb=96)
  rows = _plan(base_spec=base, campaign_output_mode="sequences_and_logits")
  assert rows[0]["sampling_spec"]["logits_memory_budget_mb"] == 96
  assert rows[0]["sampling_spec"]["return_logits"] is True


def test_validate_refuses_logits_row_without_budget() -> None:
  row = _plan(campaign_output_mode="sequences_and_logits", logits_memory_budget_mb=4)[0]
  row["sampling_spec"]["logits_memory_budget_mb"] = None
  with pytest.raises(ValueError, match="logits_memory_budget_mb"):
    validate_manifest_rows([row])


# --- argparse entrypoint parity --------------------------------------------------------------


def test_argparse_plan_forwards_output_mode(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  captured: dict[str, Any] = {}
  monkeypatch.setattr("aminx.host.campaign.write_campaign_manifest", lambda **kw: captured.update(kw))
  code = campaign_main(
    [
      "plan", "--inputs", "fake.pdb", "--campaign-id", "ap", "--manifest-path", str(tmp_path / "m.json"),
      "--output-root", str(tmp_path / "out"), "--designs-per-library-type", "1",
      "--samples-chunk-size", "1", "--campaign-output-mode", "sequences_and_logits",
      "--logits-memory-budget-mb", "512",
    ],
  )
  assert code == 0
  assert captured["campaign_output_mode"] == "sequences_and_logits"
  assert captured["logits_memory_budget_mb"] == 512
  assert captured["return_logits"] is None
  assert captured["allow_logits_in_campaign"] is None


def test_argparse_plan_mode_defaults_to_none_so_return_logits_is_reachable(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  captured: dict[str, Any] = {}
  monkeypatch.setattr("aminx.host.campaign.write_campaign_manifest", lambda **kw: captured.update(kw))
  code = campaign_main(
    [
      "plan", "--inputs", "fake.pdb", "--campaign-id", "ap", "--manifest-path", str(tmp_path / "m.json"),
      "--output-root", str(tmp_path / "out"), "--designs-per-library-type", "1",
      "--samples-chunk-size", "1", "--return-logits", "--allow-logits-in-campaign",
      "--logits-memory-budget-mb", "64",
    ],
  )
  assert code == 0
  assert captured["campaign_output_mode"] is None
  assert captured["return_logits"] is True
  assert captured["allow_logits_in_campaign"] is True
  assert captured["logits_memory_budget_mb"] == 64


@pytest.mark.parametrize(
  "extra",
  [
    ["--campaign-output-mode", "sequences_and_logits"],
    ["--campaign-output-mode", "sequences_and_logits", "--logits-memory-budget-mb", "0"],
    ["--campaign-output-mode", "sequences", "--return-logits"],
    ["--return-logits"],
  ],
)
def test_argparse_plan_rejects_bad_output_options_with_parser_error(
  tmp_path: Path, extra: list[str], capsys: pytest.CaptureFixture[str],
) -> None:
  with pytest.raises(SystemExit) as excinfo:
    campaign_main(
      [
        "plan", "--inputs", "fake.pdb", "--campaign-id", "ap", "--manifest-path",
        str(tmp_path / "m.json"), "--output-root", str(tmp_path / "out"),
        "--designs-per-library-type", "1", "--samples-chunk-size", "1", *extra,
      ],
    )
  assert excinfo.value.code == 2
  assert "error:" in capsys.readouterr().err
  assert not (tmp_path / "m.json").exists()
