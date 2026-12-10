# ruff: noqa: INP001
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "scripts" / "ci"))

import select_affected_tests
import shard_tests


def _make_tree(root: Path, sizes: dict[str, int]) -> None:
  for name, size in sizes.items():
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x" * size)


def test_shards_partition_every_file_exactly_once(tmp_path: Path) -> None:
  _make_tree(tmp_path, {f"d{i % 3}/test_f{i}.py": 10 * (i + 1) for i in range(17)})
  files = shard_tests.discover(tmp_path)
  shards = shard_tests.shard(files, 4)
  flat = [p for s in shards for p in s]
  assert sorted(flat) == files
  assert len(flat) == len(set(flat))


def test_shards_are_balanced_and_deterministic(tmp_path: Path) -> None:
  _make_tree(tmp_path, {f"test_f{i}.py": 100 for i in range(12)})
  files = shard_tests.discover(tmp_path)
  first = shard_tests.shard(files, 4)
  assert first == shard_tests.shard(files, 4)
  assert {len(s) for s in first} == {3}


def test_duration_weighted_lpt_separates_slow_files_regardless_of_size(tmp_path: Path) -> None:
  # Two tiny files are very slow (100s each) while two huge files are fast (1s each).
  _make_tree(
    tmp_path,
    {
      "tests/test_slow_a.py": 10,
      "tests/test_slow_b.py": 10,
      "tests/test_fast_a.py": 50_000,
      "tests/test_fast_b.py": 50_000,
    },
  )
  files = shard_tests.discover(tmp_path / "tests")
  durations = {
    "tests/test_slow_a.py": 100.0,
    "tests/test_slow_b.py": 100.0,
    "tests/test_fast_a.py": 1.0,
    "tests/test_fast_b.py": 1.0,
  }
  shards = shard_tests.shard(files, 2, durations=durations, repo_root=tmp_path)
  names = [{p.name for p in s} for s in shards]
  assert len(names) == 2
  assert any("test_slow_a.py" in s and "test_slow_b.py" not in s for s in names)
  assert any("test_slow_b.py" in s and "test_slow_a.py" not in s for s in names)


def test_unknown_files_get_median_fallback_weight(tmp_path: Path) -> None:
  _make_tree(
    tmp_path,
    {
      "tests/test_known_a.py": 10,
      "tests/test_known_b.py": 10,
      "tests/test_new_a.py": 10,
      "tests/test_new_b.py": 10,
    },
  )
  files = shard_tests.discover(tmp_path / "tests")
  durations = {
    "tests/test_known_a.py": 10.0,
    "tests/test_known_b.py": 10.0,
  }
  shards = shard_tests.shard(files, 2, durations=durations, repo_root=tmp_path)
  assert [len(s) for s in shards] == [2, 2]


def test_discover_skips_non_tests(tmp_path: Path) -> None:
  _make_tree(tmp_path, {"test_a.py": 1, "b_test.py": 1, "helper.py": 1, "conftest.py": 1})
  assert [p.name for p in shard_tests.discover(tmp_path)] == ["b_test.py", "test_a.py"]


def test_cli_writes_targets(tmp_path: Path) -> None:
  _make_tree(tmp_path / "t", {"test_a.py": 5, "test_b.py": 5})
  out = tmp_path / "targets.txt"
  rc = shard_tests.main(
    [
      "--index",
      "0",
      "--total",
      "1",
      "--root",
      str(tmp_path / "t"),
      "--write-pytest-args",
      str(out),
    ],
  )
  assert rc == 0
  assert len(out.read_text().splitlines()) == 2


def test_cli_shards_explicit_targets_file(tmp_path: Path) -> None:
  _make_tree(tmp_path / "t", {"test_a.py": 5, "test_b.py": 5, "test_c.py": 5, "test_d.py": 5})
  targets = tmp_path / "selected.txt"
  targets.write_text(
    f"{tmp_path / 't' / 'test_a.py'}\n{tmp_path / 't' / 'test_c.py'}\n",
    encoding="utf-8",
  )
  out0 = tmp_path / "s0.txt"
  out1 = tmp_path / "s1.txt"
  assert (
    shard_tests.main(
      [
        "--index",
        "0",
        "--total",
        "2",
        "--targets-file",
        str(targets),
        "--no-durations",
        "--write-pytest-args",
        str(out0),
      ],
    )
    == 0
  )
  assert (
    shard_tests.main(
      [
        "--index",
        "1",
        "--total",
        "2",
        "--targets-file",
        str(targets),
        "--no-durations",
        "--write-pytest-args",
        str(out1),
      ],
    )
    == 0
  )
  combined = sorted(out0.read_text().splitlines() + out1.read_text().splitlines())
  assert [Path(p).name for p in combined] == ["test_a.py", "test_c.py"]


def test_parse_junit_durations_maps_classnames_to_files(tmp_path: Path) -> None:
  _make_tree(
    tmp_path,
    {
      "tests/host/test_alpha.py": 10,
      "tests/test_beta.py": 10,
    },
  )
  junit = tmp_path / "junit.xml"
  junit.write_text(
    """<?xml version="1.0" encoding="utf-8"?>
<testsuites>
  <testsuite name="pytest" tests="3">
    <testcase classname="tests.host.test_alpha.TestSuite" name="test_one" time="1.25" />
    <testcase classname="tests.host.test_alpha" name="test_two" time="2.75" />
    <testcase classname="test_beta" name="test_three" time="0.50" />
    <testcase classname="unknown.module" name="test_ignored" time="99.0" />
  </testsuite>
</testsuites>
""",
    encoding="utf-8",
  )
  parsed = shard_tests.parse_junit_durations([junit], repo_root=tmp_path)
  assert parsed == {
    "tests/host/test_alpha.py": 4.0,
    "tests/test_beta.py": 0.5,
  }


def test_load_durations_rejects_invalid_entries(tmp_path: Path) -> None:
  bad_neg = tmp_path / "neg.json"
  bad_neg.write_text(json.dumps({"tests/test_a.py": -1.0}), encoding="utf-8")
  with pytest.raises(ValueError, match="negative or non-finite"):
    shard_tests.load_durations(bad_neg)

  bad_inf = tmp_path / "inf.json"
  bad_inf.write_text('{"tests/test_a.py": Infinity}', encoding="utf-8")
  with pytest.raises(ValueError, match="negative or non-finite"):
    shard_tests.load_durations(bad_inf)

  bad_bool = tmp_path / "bool.json"
  bad_bool.write_text(json.dumps({"tests/test_a.py": True}), encoding="utf-8")
  with pytest.raises(TypeError, match="invalid duration"):
    shard_tests.load_durations(bad_bool)

  bad_root = tmp_path / "list.json"
  bad_root.write_text(json.dumps(["tests/test_a.py"]), encoding="utf-8")
  with pytest.raises(TypeError, match="JSON object"):
    shard_tests.load_durations(bad_root)


def test_empty_shard_exits_zero_with_empty_file(tmp_path: Path) -> None:
  _make_tree(tmp_path / "t", {"test_a.py": 5, "test_b.py": 5})
  out = tmp_path / "targets.txt"
  # Two files across four shards: shards 2 and 3 are necessarily empty.
  rc = shard_tests.main(
    [
      "--index",
      "3",
      "--total",
      "4",
      "--root",
      str(tmp_path / "t"),
      "--write-pytest-args",
      str(out),
    ],
  )
  assert rc == 0
  assert out.read_text() == ""


def test_zero_discovered_files_fails_loudly(tmp_path: Path) -> None:
  (tmp_path / "t").mkdir()
  out = tmp_path / "targets.txt"
  rc = shard_tests.main(
    [
      "--index",
      "0",
      "--total",
      "1",
      "--root",
      str(tmp_path / "t"),
      "--write-pytest-args",
      str(out),
    ],
  )
  assert rc == shard_tests._EXIT_NO_FILES
  assert not out.exists()


def test_relative_root_resolves_against_repo_root(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.chdir(tmp_path)
  out = tmp_path / "targets.txt"
  rc = shard_tests.main(
    ["--index", "0", "--total", "1", "--root", "tests/ci", "--write-pytest-args", str(out)],
  )
  assert rc == 0
  lines = out.read_text().splitlines()
  assert lines
  assert all(Path(line).is_relative_to(_REPO / "tests" / "ci") for line in lines)


def test_discovery_agrees_with_affected_test_selector() -> None:
  sharded = {p.relative_to(_REPO).as_posix() for p in shard_tests.discover(_REPO / "tests")}
  selected = set(select_affected_tests.discover_test_files(_REPO))
  assert sharded == selected
