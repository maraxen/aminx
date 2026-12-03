"""``--omit-aa`` / ``--omit-aa-per-position`` CLI ergonomics (debt #2141).

Covers ``aminx run sample`` / ``aminx spec emit-sample`` (spec JSON via ``--emit-json``) and
``aminx campaign plan`` / ``ramp-plan`` (manifest rows), plus the kernel-dispatch regression:
``omit_aa`` must work when no ``fixed_mask`` is set (``fixed_mask=None`` -> every position designed).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import pytest
from typer.testing import CliRunner

from aminx.cli import app
from aminx.host.omit_aa_bias import OMIT_AA_BIAS, compile_omit_aa_bias
from aminx.run.specs import SamplingSpecification
from aminx.utils.aa_convert import MPNN_ALPHABET

_CKPT = "ligandmpnn_v_32_020_25"
_WIDE = {"COLUMNS": "240", "TERMINAL_WIDTH": "240"}


def _plain(text: str) -> str:
  """Strip ANSI and Rich box-drawing so wrapped help/error text can be substring-matched."""
  no_ansi = re.sub(r"\x1b\[[0-9;]*m", "", text)
  return " ".join(re.sub(r"[│╭╮╰╯─]", " ", no_ansi).split())


def _plan_args(tmp_path: Path, *extra: str, subcommand: str = "plan") -> list[str]:
  common = ["--inputs", "fake.pdb", "--campaign-id", "omit", "--output-root", str(tmp_path / "out")]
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


def _sample_args(*extra: str) -> list[str]:
  return ["run", "sample", "--inputs", "tests/data/1ubq.pdb", "--emit-json", *extra]


def _emitted_spec(result_output: str) -> dict[str, Any]:
  return json.loads(result_output)


# --- aminx campaign plan ---------------------------------------------------------------------


def test_campaign_plan_default_has_no_omit(tmp_path: Path) -> None:
  result = CliRunner().invoke(app, _plan_args(tmp_path))
  assert result.exit_code == 0, result.output
  for row in _rows(tmp_path):
    assert list(row["sampling_spec"]["omit_aa"]) == []
    assert row["sampling_spec"]["omit_aa_per_position"] is None


def test_campaign_plan_omit_aa_letters_and_repeatable(tmp_path: Path) -> None:
  result = CliRunner().invoke(app, _plan_args(tmp_path, "--omit-aa", "ACG", "--omit-aa", "M"))
  assert result.exit_code == 0, result.output
  for row in _rows(tmp_path):
    spec = row["sampling_spec"]
    assert list(spec["omit_aa"]) == ["A", "C", "G", "M"]
    rebuilt = SamplingSpecification(**spec)
    assert rebuilt.omit_aa == ("A", "C", "G", "M")


def test_campaign_plan_omit_aa_per_position_json_string(tmp_path: Path) -> None:
  result = CliRunner().invoke(
    app, _plan_args(tmp_path, "--omit-aa-per-position", '{"0": "CP", "3": "W"}'),
  )
  assert result.exit_code == 0, result.output
  for row in _rows(tmp_path):
    spec = row["sampling_spec"]
    assert spec["omit_aa_per_position"] == {"0": "CP", "3": "W"}
    assert SamplingSpecification(**spec).omit_aa_per_position == {0: "CP", 3: "W"}


def test_campaign_plan_omit_aa_per_position_json_file(tmp_path: Path) -> None:
  mapping = tmp_path / "omit.json"
  mapping.write_text(json.dumps({"2": "KR"}), encoding="utf-8")
  result = CliRunner().invoke(app, _plan_args(tmp_path, "--omit-aa-per-position", str(mapping)))
  assert result.exit_code == 0, result.output
  assert _rows(tmp_path)[0]["sampling_spec"]["omit_aa_per_position"] == {"2": "KR"}


def test_campaign_plan_omit_changes_the_row_hash_inputs(tmp_path: Path) -> None:
  from aminx.host.campaign import compute_unit_input_hash  # noqa: PLC0415

  plain_dir, omit_dir = tmp_path / "p", tmp_path / "o"
  plain_dir.mkdir()
  omit_dir.mkdir()
  assert CliRunner().invoke(app, _plan_args(plain_dir)).exit_code == 0
  assert CliRunner().invoke(app, _plan_args(omit_dir, "--omit-aa", "C")).exit_code == 0
  assert (
    compute_unit_input_hash(_rows(plain_dir)[0]["sampling_spec"])[0]
    != compute_unit_input_hash(_rows(omit_dir)[0]["sampling_spec"])[0]
  )


def test_ramp_plan_forwards_omit(tmp_path: Path) -> None:
  result = CliRunner().invoke(
    app,
    _plan_args(
      tmp_path, "--omit-aa", "C", "--omit-aa-per-position", '{"1": "W"}', subcommand="ramp-plan",
    ),
  )
  assert result.exit_code == 0, result.output
  manifests = sorted((tmp_path / "manifests").glob("*.manifest.json"))
  assert len(manifests) == 2
  for manifest in manifests:
    for row in json.loads(manifest.read_text(encoding="utf-8"))["rows"]:
      assert list(row["sampling_spec"]["omit_aa"]) == ["C"]
      assert row["sampling_spec"]["omit_aa_per_position"] == {"1": "W"}


@pytest.mark.parametrize(
  ("flag", "value", "needle"),
  [
    ("--omit-aa", "Z", "invalid amino acid letter"),
    ("--omit-aa", "  ", "cannot be empty"),
    ("--omit-aa-per-position", "{not json", "not valid JSON"),
    ("--omit-aa-per-position", "[1, 2]", "JSON object"),
    ("--omit-aa-per-position", '{"-1": "C"}', ">= 0"),
    ("--omit-aa-per-position", '{"x": "C"}', "non-negative integer"),
    ("--omit-aa-per-position", '{"0": "Z"}', "invalid amino acid letter"),
    ("--omit-aa-per-position", '{"0": 5}', "string of amino acid letters"),
    ("--omit-aa-per-position", "no-such-file.json", "JSON object string"),
  ],
)
def test_campaign_plan_rejects_bad_omit(
  tmp_path: Path, flag: str, value: str, needle: str,
) -> None:
  result = CliRunner().invoke(app, _plan_args(tmp_path, flag, value))
  assert result.exit_code == 2, result.output
  assert needle in _plain(result.output)
  assert not (tmp_path / "manifest.json").exists()


def test_campaign_plan_per_position_index_outside_max_length(tmp_path: Path) -> None:
  result = CliRunner().invoke(
    app, _plan_args(tmp_path, "--max-length", "8", "--omit-aa-per-position", '{"8": "C"}'),
  )
  assert result.exit_code != 0
  assert "outside 0..7" in str(result.exception)
  assert not (tmp_path / "manifest.json").exists()


# --- aminx run sample / spec emit-sample -----------------------------------------------------


def test_run_sample_emit_json_carries_omit() -> None:
  result = CliRunner().invoke(
    app,
    _sample_args("--omit-aa", "CM", "--omit-aa", "W", "--omit-aa-per-position", '{"0": "CP"}'),
  )
  assert result.exit_code == 0, result.output
  spec = _emitted_spec(result.output)
  assert list(spec["omit_aa"]) == ["C", "M", "W"]
  assert spec["omit_aa_per_position"] == {"0": "CP"}


def test_run_sample_without_omit_emits_defaults() -> None:
  result = CliRunner().invoke(app, _sample_args())
  assert result.exit_code == 0, result.output
  spec = _emitted_spec(result.output)
  assert list(spec["omit_aa"]) == []
  assert spec["omit_aa_per_position"] is None


def test_run_sample_per_position_from_file(tmp_path: Path) -> None:
  mapping = tmp_path / "omit.json"
  mapping.write_text(json.dumps({"4": "Y"}), encoding="utf-8")
  result = CliRunner().invoke(app, _sample_args("--omit-aa-per-position", str(mapping)))
  assert result.exit_code == 0, result.output
  assert _emitted_spec(result.output)["omit_aa_per_position"] == {"4": "Y"}


def test_run_sample_rejects_bad_omit_letter() -> None:
  result = CliRunner().invoke(app, _sample_args("--omit-aa", "B"))
  assert result.exit_code == 2
  assert "invalid amino acid letter" in _plain(result.output)


def test_spec_emit_sample_carries_omit() -> None:
  result = CliRunner().invoke(
    app,
    [
      "spec", "emit-sample", "--inputs", "tests/data/1ubq.pdb", "--omit-aa", "C",
      "--omit-aa-per-position", '{"1": "W"}',
    ],
  )
  assert result.exit_code == 0, result.output
  spec = _emitted_spec(result.output)
  assert list(spec["omit_aa"]) == ["C"]
  assert spec["omit_aa_per_position"] == {"1": "W"}


def test_sample_help_documents_omit_flags() -> None:
  result = CliRunner().invoke(app, ["run", "sample", "--help"], env=_WIDE)
  assert result.exit_code == 0, result.output
  plain = _plain(result.output)
  assert "--omit-aa" in plain
  assert "--omit-aa-per-position" in plain


# --- omit_aa with fixed_mask=None (kernel_dispatch regression) -------------------------------


def test_compile_omit_aa_bias_with_no_fixed_mask_designs_every_position() -> None:
  compiled = compile_omit_aa_bias(
    None, fixed_mask_row=None, omit_aa=("C",), omit_aa_per_position={1: "W"}, seq_len=3,
  )
  c_idx, w_idx = MPNN_ALPHABET.index("C"), MPNN_ALPHABET.index("W")
  assert compiled.shape == (3, 21)
  assert bool(jnp.all(compiled[:, c_idx] == OMIT_AA_BIAS))
  assert float(compiled[1, w_idx]) == OMIT_AA_BIAS
  assert float(compiled[0, w_idx]) == 0.0


def test_generic_sample_with_omit_aa_and_no_fixed_mask_omits_the_letters() -> None:
  """``sample`` with ``omit_aa`` and ``fixed_mask=None`` runs, and the letters never appear."""
  import numpy as np  # noqa: PLC0415

  from aminx.host.runner import sample  # noqa: PLC0415

  spec = SamplingSpecification(
    inputs=["tests/data/1ubq.pdb"],
    checkpoint_id="proteinmpnn_v_48_020",
    num_samples=2,
    temperature=0.1,
    omit_aa=("C", "M"),
    omit_aa_per_position={0: "CP"},
    return_logits=False,
    max_length=96,
    random_seed=0,
  )
  assert spec.fixed_mask is None
  sequences = np.asarray(sample(spec)["sequences"]).reshape(2, 96)[:, :76]
  letters = ["".join(MPNN_ALPHABET[int(i)] for i in row) for row in sequences]
  for seq in letters:
    assert "C" not in seq
    assert "M" not in seq
    assert seq[0] not in "CP"
