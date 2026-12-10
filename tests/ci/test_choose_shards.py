# ruff: noqa: INP001
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "ci"))

import choose_shards


def _selector(mode: str, selected: int, total: int) -> dict:
  return {"mode": mode, "selected_tests": [f"t{i}" for i in range(selected)], "total_tests": total}


def test_push_always_runs_full_suite_in_every_shard() -> None:
  assert choose_shards.choose("push", None, 4, 0.5) == ("push-full", [0, 1, 2, 3])


def test_schedule_runs_full_suite_in_every_shard() -> None:
  assert choose_shards.choose("schedule", None, 8, 0.5) == ("push-full", list(range(8)))


def test_pull_request_small_selection_runs_one_job() -> None:
  assert choose_shards.choose("pull_request", _selector("selected", 20, 435), 4, 0.5) == (
    "pr-selected",
    [0],
  )


def test_pull_request_medium_selection_shards_by_duration_budget() -> None:
  sel = {
    "mode": "incremental",
    "selected_tests": [f"tests/test_{i}.py" for i in range(40)],
    "total_tests": 500,
  }
  durations = {f"tests/test_{i}.py": 10.0 for i in range(40)}  # 400s total
  mode, shards = choose_shards.choose(
    "pull_request",
    sel,
    8,
    0.5,
    durations=durations,
    target_shard_seconds=150.0,
  )
  assert mode == "pr-selected"
  assert shards == [0, 1, 2]  # ceil(400 / 150) == 3


def test_pull_request_medium_selection_shards_by_max_files_and_caps_at_full() -> None:
  sel = _selector("incremental", 160, 500)
  mode, shards = choose_shards.choose(
    "pull_request",
    sel,
    8,
    0.5,
    max_files_per_shard=55,
  )
  assert mode == "pr-selected"
  assert shards == [0, 1, 2]  # ceil(160 / 55) == 3

  mode2, shards2 = choose_shards.choose(
    "pull_request",
    sel,
    2,
    0.5,
    max_files_per_shard=20,
  )
  assert mode2 == "pr-selected"
  assert shards2 == [0, 1]  # capped at full_shard_count=2


def test_pull_request_selected_never_exceeds_selected_file_count() -> None:
  sel = {
    "mode": "incremental",
    "selected_tests": ["tests/test_a.py", "tests/test_b.py"],
    "total_tests": 500,
  }
  durations = {"tests/test_a.py": 350.0, "tests/test_b.py": 350.0}  # 700s -> ceil(700/300)=3
  mode, shards = choose_shards.choose(
    "pull_request",
    sel,
    8,
    0.5,
    durations=durations,
    target_shard_seconds=300.0,
  )
  assert mode == "pr-selected"
  assert shards == [0, 1]  # capped at len(selected_tests)==2 so no empty VM is spawned


def test_pull_request_broad_selection_shards_the_full_suite() -> None:
  # #255's selection was 361 of 435 files.
  assert choose_shards.choose("pull_request", _selector("selected", 361, 435), 4, 0.5) == (
    "pr-full",
    [0, 1, 2, 3],
  )


def test_threshold_is_inclusive() -> None:
  assert (
    choose_shards.choose("pull_request", _selector("selected", 50, 100), 4, 0.5)[0] == "pr-full"
  )
  assert (
    choose_shards.choose("pull_request", _selector("selected", 49, 100), 4, 0.5)[0] == "pr-selected"
  )


def test_selector_whole_suite_mode_shards() -> None:
  assert choose_shards.choose("pull_request", _selector("full", 0, 435), 4, 0.5) == (
    "pr-full",
    [0, 1, 2, 3],
  )


def test_no_known_files_falls_back_to_full_shards() -> None:
  assert choose_shards.choose("pull_request", _selector("selected", 0, 0), 4, 0.5)[0] == "pr-full"


def test_pull_request_without_selector_json_is_an_error() -> None:
  with pytest.raises(ValueError, match="selector JSON"):
    choose_shards.choose("pull_request", None, 4, 0.5)


def test_selector_json_missing_fields_is_an_error() -> None:
  with pytest.raises(ValueError, match="missing a required field"):
    choose_shards.choose("pull_request", {"mode": "selected"}, 4, 0.5)


@pytest.mark.parametrize("threshold", [0.0, -0.1, 1.5])
def test_threshold_out_of_range_is_an_error(threshold: float) -> None:
  with pytest.raises(ValueError, match="threshold must satisfy"):
    choose_shards.choose("push", None, 4, threshold)


def test_invalid_shard_budget_options_raise() -> None:
  with pytest.raises(ValueError, match="target_shard_seconds"):
    choose_shards.choose("push", None, 4, 0.5, target_shard_seconds=0.0)
  with pytest.raises(ValueError, match="max_files_per_shard"):
    choose_shards.choose("push", None, 4, 0.5, max_files_per_shard=0)


def test_shard_total_matches_matrix_length(tmp_path: Path) -> None:
  sel = tmp_path / "sel.json"
  sel.write_text(json.dumps(_selector("selected", 400, 435)))
  out = tmp_path / "out.txt"
  rc = choose_shards.main(
    [
      "--event",
      "pull_request",
      "--selector-json",
      str(sel),
      "--full-shard-count",
      "8",
      "--threshold",
      "0.5",
      "--github-output",
      str(out),
    ],
  )
  assert rc == 0
  fields = dict(line.split("=", 1) for line in out.read_text().splitlines())
  assert fields["mode"] == "pr-full"
  assert json.loads(fields["shards"]) == list(range(8))
  assert int(fields["shard_total"]) == len(json.loads(fields["shards"])) == 8


def test_cli_pr_selected_uses_durations_file(tmp_path: Path) -> None:
  sel = tmp_path / "sel.json"
  sel.write_text(
    json.dumps(
      {
        "mode": "incremental",
        "selected_tests": [f"tests/test_{i}.py" for i in range(30)],
        "total_tests": 500,
      },
    ),
  )
  dur = tmp_path / "dur.json"
  dur.write_text(json.dumps({f"tests/test_{i}.py": 15.0 for i in range(30)}))  # 450s
  out = tmp_path / "out.txt"
  rc = choose_shards.main(
    [
      "--event",
      "pull_request",
      "--selector-json",
      str(sel),
      "--full-shard-count",
      "8",
      "--threshold",
      "0.5",
      "--durations",
      str(dur),
      "--target-shard-seconds",
      "150",
      "--max-files-per-shard",
      "55",
      "--github-output",
      str(out),
    ],
  )
  assert rc == 0
  fields = dict(line.split("=", 1) for line in out.read_text().splitlines())
  assert fields["mode"] == "pr-selected"
  assert json.loads(fields["shards"]) == [0, 1, 2]
  assert int(fields["shard_total"]) == 3
