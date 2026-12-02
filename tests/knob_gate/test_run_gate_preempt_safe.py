# ruff: noqa: S101
"""Pin preempt-safe per-unit completion stamps, sha256 reuse, and chunk timeouts in ``run_gate.py``."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest


def _load_run_gate() -> ModuleType:
  redsox_dir = Path(__file__).resolve().parents[2] / "scripts" / "redsox"
  if str(redsox_dir) not in sys.path:
    sys.path.insert(0, str(redsox_dir))
  path = redsox_dir / "run_gate.py"
  spec = importlib.util.spec_from_file_location("aminx_run_gate", path)
  if spec is None or spec.loader is None:
    msg = f"unable to load {path}"
    raise RuntimeError(msg)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def test_step1_persists_per_wave_stamps_and_reuses_on_matching_sha256(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  run_gate = _load_run_gate()
  repo = tmp_path / "repo"
  (repo / "tests").mkdir(parents=True)
  (repo / "tests" / "test_a.py").write_text("def test_a(): pass\n", encoding="utf-8")
  (repo / "tests" / "test_b.py").write_text("def test_b(): pass\n", encoding="utf-8")

  out = tmp_path / "out"
  out.mkdir(parents=True)
  waves = ["wave_a", "wave_b"]
  (out / "files_wave_a.txt").write_text("tests/test_a.py\n", encoding="utf-8")
  (out / "ids_wave_a.txt").write_text("tests/test_a.py::test_a\n", encoding="utf-8")
  (out / "files_wave_b.txt").write_text("tests/test_b.py\n", encoding="utf-8")
  (out / "ids_wave_b.txt").write_text("tests/test_b.py::test_b\n", encoding="utf-8")

  executed_waves: list[str] = []

  def fake_run(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log: Path,
    timeout_s: float | None = None,
  ) -> int:
    _ = argv, cwd, log, timeout_s
    wave = env["AMINX_PORT_WAVE"]
    executed_waves.append(wave)
    outcomes_file = Path(env["AMINX_REDSOX_OUTCOMES"])
    record = {
      "nodeid": f"tests/test_{wave[-1]}.py::test_{wave[-1]}",
      "wave": wave,
      "when": "call",
      "outcome": "passed",
      "wasxfail": False,
      "mutant": None,
      "exc_type": None,
    }
    outcomes_file.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return 0

  monkeypatch.setattr(run_gate, "_run", fake_run)
  monkeypatch.setattr(run_gate, "_head_sha", lambda _repo: "deadbeef1234")
  monkeypatch.setattr(run_gate, "_worktree_state", lambda _repo: (False, "clean"))

  log_path = out / "run_gate.log"
  rc1 = run_gate._step1(repo, out, waves, {}, log_path)
  assert rc1 == 0
  assert executed_waves == ["wave_a", "wave_b"]

  # Assembled outcomes.jsonl has both waves in deterministic order
  assembled = [
    json.loads(line)
    for line in (out / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
  ]
  assert [row["wave"] for row in assembled] == ["wave_a", "wave_b"]

  # Second invocation with identical inputs reuses both stamps without calling _run
  executed_waves.clear()
  rc2 = run_gate._step1(repo, out, waves, {}, log_path)
  assert rc2 == 0
  assert executed_waves == []

  # Modifying wave_b's test file invalidates only wave_b's sha256; wave_a is still reused
  (repo / "tests" / "test_b.py").write_text("def test_b(): assert 1 == 1\n", encoding="utf-8")
  rc3 = run_gate._step1(repo, out, waves, {}, log_path)
  assert rc3 == 0
  assert executed_waves == ["wave_b"]


def test_step1_reruns_corrupted_or_failed_wave_only(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  run_gate = _load_run_gate()
  repo = tmp_path / "repo"
  (repo / "tests").mkdir(parents=True)
  (repo / "tests" / "test_a.py").write_text("def test_a(): pass\n", encoding="utf-8")
  (repo / "tests" / "test_b.py").write_text("def test_b(): pass\n", encoding="utf-8")

  out = tmp_path / "out"
  out.mkdir(parents=True)
  waves = ["wave_a", "wave_b"]
  for w in waves:
    sfx = w[-1]
    (out / f"files_{w}.txt").write_text(f"tests/test_{sfx}.py\n", encoding="utf-8")
    (out / f"ids_{w}.txt").write_text(f"tests/test_{sfx}.py::test_{sfx}\n", encoding="utf-8")

  executed: list[str] = []

  def fake_run(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log: Path,
    timeout_s: float | None = None,
  ) -> int:
    _ = argv, cwd, log, timeout_s
    wave = env["AMINX_PORT_WAVE"]
    executed.append(wave)
    Path(env["AMINX_REDSOX_OUTCOMES"]).write_text(
      json.dumps({"nodeid": f"id_{wave}", "wave": wave, "outcome": "passed"}) + "\n",
      encoding="utf-8",
    )
    return 0

  monkeypatch.setattr(run_gate, "_run", fake_run)
  monkeypatch.setattr(run_gate, "_head_sha", lambda _repo: "deadbeef1234")
  monkeypatch.setattr(run_gate, "_worktree_state", lambda _repo: (False, "clean"))

  log_path = out / "run_gate.log"
  assert run_gate._step1(repo, out, waves, {}, log_path) == 0
  assert executed == ["wave_a", "wave_b"]

  # Corrupt wave_a's outcomes file as if truncated mid-write during preemption
  (out / "units" / "step1__wave_a.outcomes.jsonl").write_text('{"nodeid": "trun', encoding="utf-8")
  executed.clear()
  assert run_gate._step1(repo, out, waves, {}, log_path) == 0
  assert executed == ["wave_a"]


def test_run_enforces_chunk_timeout(tmp_path: Path) -> None:
  run_gate = _load_run_gate()
  log_path = tmp_path / "timeout.log"
  rc = run_gate._run(
    [sys.executable, "-c", "import time; time.sleep(10)"],
    cwd=tmp_path,
    env={},
    log=log_path,
    timeout_s=0.2,
  )
  assert rc == 124
  assert "exit 124" in log_path.read_text(encoding="utf-8")


def _git(repo: Path, *args: str) -> str:
  completed = subprocess.run(
    ["git", *args],
    cwd=repo,
    capture_output=True,
    text=True,
    check=True,
  )
  return completed.stdout.strip()


def _init_git_repo(tmp_path: Path) -> Path:
  repo = tmp_path / "repo"
  (repo / "src" / "aminx").mkdir(parents=True)
  (repo / "tests").mkdir(parents=True)
  (repo / ".gitignore").write_text("outputs/\n", encoding="utf-8")
  (repo / "src" / "aminx" / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
  (repo / "tests" / "test_a.py").write_text("def test_a(): pass\n", encoding="utf-8")
  (repo / "tests" / "test_b.py").write_text("def test_b(): pass\n", encoding="utf-8")
  _git(repo, "init")
  _git(repo, "config", "user.email", "test@example.com")
  _git(repo, "config", "user.name", "Test User")
  _git(repo, "config", "commit.gpgsign", "false")
  _git(repo, "config", "tag.gpgsign", "false")
  _git(repo, "config", "core.hooksPath", "/dev/null")
  _git(repo, "add", ".")
  _git(repo, "commit", "-m", "init")
  return repo


def test_step1_refuses_cached_stamps_on_uncommitted_src_edits_and_dirty_history(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Uncommitted ``src/`` edits invalidate resume reuse and dirty stamps never reuse (#3430)."""
  run_gate = _load_run_gate()
  repo = _init_git_repo(tmp_path)

  out = repo / "outputs" / "gate"
  out.mkdir(parents=True)
  waves = ["wave_a", "wave_b"]
  (out / "files_wave_a.txt").write_text("tests/test_a.py\n", encoding="utf-8")
  (out / "ids_wave_a.txt").write_text("tests/test_a.py::test_a\n", encoding="utf-8")
  (out / "files_wave_b.txt").write_text("tests/test_b.py\n", encoding="utf-8")
  (out / "ids_wave_b.txt").write_text("tests/test_b.py::test_b\n", encoding="utf-8")

  executed_waves: list[str] = []

  def fake_run(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log: Path,
    timeout_s: float | None = None,
  ) -> int:
    _ = argv, cwd, log, timeout_s
    wave = env["AMINX_PORT_WAVE"]
    executed_waves.append(wave)
    Path(env["AMINX_REDSOX_OUTCOMES"]).write_text(
      json.dumps({"nodeid": f"id_{wave}", "wave": wave, "outcome": "passed"}) + "\n",
      encoding="utf-8",
    )
    return 0

  monkeypatch.setattr(run_gate, "_run", fake_run)
  log_path = out / "run_gate.log"

  # 1. Clean initial run executes both waves; gitignored outputs/ does not dirty the tree.
  assert run_gate._step1(repo, out, waves, {}, log_path) == 0
  assert executed_waves == ["wave_a", "wave_b"]

  # 2. Clean resume reuses both waves.
  executed_waves.clear()
  assert run_gate._step1(repo, out, waves, {}, log_path) == 0
  assert executed_waves == []

  # 3. Uncommitted edit in src/ refuses reuse of clean stamps.
  (repo / "src" / "aminx" / "mod.py").write_text("VALUE = 2\n", encoding="utf-8")
  executed_waves.clear()
  assert run_gate._step1(repo, out, waves, {}, log_path) == 0
  assert executed_waves == ["wave_a", "wave_b"]

  # 4. Subsequent dirty run also refuses reuse (even with identical dirty diff).
  executed_waves.clear()
  assert run_gate._step1(repo, out, waves, {}, log_path) == 0
  assert executed_waves == ["wave_a", "wave_b"]

  # 5. Reverting src/ back to clean refuses to reuse stamps written while dirty.
  _git(repo, "checkout", "--", "src/aminx/mod.py")
  executed_waves.clear()
  assert run_gate._step1(repo, out, waves, {}, log_path) == 0
  assert executed_waves == ["wave_a", "wave_b"]

  # 6. Clean resume after clean run reuses again.
  executed_waves.clear()
  assert run_gate._step1(repo, out, waves, {}, log_path) == 0
  assert executed_waves == []


def test_step1_invalidates_on_untracked_staged_and_committed_src_changes(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Untracked, staged, and committed ``src/`` changes all invalidate cached units (#3430)."""
  run_gate = _load_run_gate()
  repo = _init_git_repo(tmp_path)

  out = tmp_path / "out"
  out.mkdir(parents=True)
  waves = ["wave_a"]
  (out / "files_wave_a.txt").write_text("tests/test_a.py\n", encoding="utf-8")
  (out / "ids_wave_a.txt").write_text("tests/test_a.py::test_a\n", encoding="utf-8")

  executed: list[str] = []

  def fake_run(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log: Path,
    timeout_s: float | None = None,
  ) -> int:
    _ = argv, cwd, log, timeout_s
    executed.append(env["AMINX_PORT_WAVE"])
    Path(env["AMINX_REDSOX_OUTCOMES"]).write_text(
      json.dumps({"nodeid": "tests/test_a.py::test_a", "outcome": "passed"}) + "\n",
      encoding="utf-8",
    )
    return 0

  monkeypatch.setattr(run_gate, "_run", fake_run)
  log_path = out / "run_gate.log"

  assert run_gate._step1(repo, out, waves, {}, log_path) == 0
  assert executed == ["wave_a"]

  # Untracked file in src/ invalidates reuse.
  (repo / "src" / "aminx" / "extra.py").write_text("EXTRA = 1\n", encoding="utf-8")
  executed.clear()
  assert run_gate._step1(repo, out, waves, {}, log_path) == 0
  assert executed == ["wave_a"]

  # Staged file in src/ still invalidates reuse.
  _git(repo, "add", "src/aminx/extra.py")
  executed.clear()
  assert run_gate._step1(repo, out, waves, {}, log_path) == 0
  assert executed == ["wave_a"]

  # Committing produces a clean tree at a new HEAD: refuses dirty-run stamps, then reuses.
  _git(repo, "commit", "-m", "add extra")
  executed.clear()
  assert run_gate._step1(repo, out, waves, {}, log_path) == 0
  assert executed == ["wave_a"]

  executed.clear()
  assert run_gate._step1(repo, out, waves, {}, log_path) == 0
  assert executed == []


def test_step1b_refuses_cached_mutants_on_uncommitted_src_edit(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Mutant runs in ``_step1b`` also refuse cached stamps when ``src/`` is dirty (#3430)."""
  run_gate = _load_run_gate()
  repo = _init_git_repo(tmp_path)
  (repo / "tests" / "knob_gate").mkdir(parents=True)
  (repo / "tests" / "knob_gate" / "branch_manifest.toml").write_text(
    '[[branch]]\nid = "mut_1"\n[branch.vehicle]\nkind = "pytest"\n'
    'nodeids = ["tests/test_a.py::test_a"]\n',
    encoding="utf-8",
  )
  _git(repo, "add", "tests/knob_gate/branch_manifest.toml")
  _git(repo, "commit", "-m", "add manifest")

  out = tmp_path / "out"
  out.mkdir(parents=True)
  waves = ["__nonport__"]
  (out / "files___nonport__.txt").write_text("tests/test_a.py\n", encoding="utf-8")
  (out / "ids___nonport__.txt").write_text("tests/test_a.py::test_a\n", encoding="utf-8")

  executed_mutants: list[str] = []

  def fake_run(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log: Path,
    timeout_s: float | None = None,
  ) -> int:
    _ = argv, cwd, log, timeout_s
    mutant = env["AMINX_PORT_MUTANT"]
    executed_mutants.append(mutant)
    Path(env["AMINX_REDSOX_OUTCOMES"]).write_text(
      json.dumps({"nodeid": "tests/test_a.py::test_a", "mutant": mutant, "outcome": "failed"})
      + "\n",
      encoding="utf-8",
    )
    return 1

  monkeypatch.setattr(run_gate, "_run", fake_run)
  log_path = out / "run_gate.log"

  assert run_gate._step1b(repo, out, waves, {}, log_path) == 1
  assert executed_mutants == ["mut_1"]

  executed_mutants.clear()
  assert run_gate._step1b(repo, out, waves, {}, log_path) == 1
  assert executed_mutants == []

  (repo / "src" / "aminx" / "mod.py").write_text("VALUE = 99\n", encoding="utf-8")
  executed_mutants.clear()
  assert run_gate._step1b(repo, out, waves, {}, log_path) == 1
  assert executed_mutants == ["mut_1"]


def test_legacy_stamp_and_non_git_repo_fail_closed(tmp_path: Path) -> None:
  """Stamps missing ``git_dirty`` and non-git repos fail closed (#3430)."""
  run_gate = _load_run_gate()
  non_git = tmp_path / "plain_dir"
  non_git.mkdir()
  dirty, state_token = run_gate._worktree_state(non_git)
  assert dirty is True
  assert state_token == "no-git"

  stamp = tmp_path / "unit.stamp.json"
  outcomes = tmp_path / "unit.outcomes.jsonl"
  outcomes.write_text('{"nodeid": "a"}\n', encoding="utf-8")
  stamp.write_text(json.dumps({"rc": 0, "sha256": "abc"}), encoding="utf-8")

  reusable, _ = run_gate._unit_is_reusable(
    stamp,
    outcomes,
    "abc",
    require_zero_rc=True,
    git_dirty=False,
  )
  assert reusable is False
