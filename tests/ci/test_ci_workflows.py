# ruff: noqa: INP001
"""Static regression guards for GitHub Actions workflows and CI duration seeds (#2606)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = ROOT / ".github" / "workflows"

sys.path.insert(0, str(ROOT / "scripts" / "ci"))
import shard_tests


def _load_workflow(name: str) -> dict:
  return yaml.safe_load((WORKFLOWS_DIR / name).read_text(encoding="utf-8"))


def test_all_workflows_have_explicit_job_timeouts() -> None:
  for wf_path in sorted(WORKFLOWS_DIR.glob("*.yml")):
    data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    for job_id, job in data.get("jobs", {}).items():
      assert "timeout-minutes" in job, f"{wf_path.name}:{job_id} missing timeout-minutes"


@pytest.mark.parametrize("wf_name", ["ci.yml", "parity.yml"])
def test_pr_workflows_have_safe_concurrency(wf_name: str) -> None:
  data = _load_workflow(wf_name)
  conc = data.get("concurrency")
  assert isinstance(conc, dict), f"{wf_name} missing concurrency block"
  assert "github.run_id" in str(conc.get("group", ""))
  assert conc.get("cancel-in-progress") == "${{ github.event_name == 'pull_request' }}"


def test_ci_pr_xla_cache_restore_is_shard_scoped() -> None:
  ci = _load_workflow("ci.yml")
  steps = ci["jobs"]["unit-tests-shards"]["steps"]
  pr_restore = next(
    s for s in steps if s.get("name") == "Restore XLA compilation cache (pull request)"
  )
  key = pr_restore["with"]["key"]
  restore_keys = pr_restore["with"]["restore-keys"]
  assert "shard${{ matrix.shard }}" in key
  assert "shard${{ matrix.shard }}" in restore_keys


def test_ci_record_tested_tree_requires_pr_full_and_non_fork() -> None:
  ci = _load_workflow("ci.yml")
  rec = ci["jobs"]["record-tested-tree"]
  cond = str(rec.get("if", ""))
  assert "needs.select.outputs.mode == 'pr-full'" in cond
  assert "github.event.pull_request.head.repo.full_name == github.repository" in cond
  assert rec.get("permissions", {}).get("statuses") == "write"


def test_ci_already_tested_loads_from_base_commit_and_runs_slow_tests() -> None:
  ci = _load_workflow("ci.yml")
  already = ci["jobs"]["already-tested"]
  perms = already.get("permissions", {})
  assert perms.get("contents") == "read"
  assert perms.get("pull-requests") == "read"
  assert perms.get("statuses") == "read"
  run_script = "\n".join(s.get("run", "") for s in already["steps"])
  assert 'git show "$BASE:scripts/ci/ci_already_tested.py"' in run_script
  slow = ci["jobs"]["slow-tests"]
  assert "needs.already-tested.outputs.skip == 'true'" in str(slow.get("if", ""))
  assert "slow and not parity_heavy" in "\n".join(s.get("run", "") for s in slow["steps"])


def test_committed_test_durations_is_valid_and_covers_repo() -> None:
  dur_path = ROOT / "scripts" / "ci" / "test_durations.json"
  assert dur_path.is_file()
  raw = json.loads(dur_path.read_text(encoding="utf-8"))
  assert isinstance(raw, dict)
  durations = shard_tests.load_durations(dur_path)
  discovered = {p.relative_to(ROOT).as_posix() for p in shard_tests.discover(ROOT / "tests")}
  # Allow a couple of newly added files during branch development, but require >= 95% coverage.
  overlap = discovered & set(durations)
  assert len(overlap) / max(len(discovered), 1) >= 0.95
