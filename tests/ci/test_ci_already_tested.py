# ruff: noqa: INP001, S106, S603, S607, ANN401, FBT001
"""Unit tests for ``scripts/ci/ci_already_tested.py`` (post-merge main tree-SHA dedup)."""

from __future__ import annotations

import ast
import io
import json
import subprocess
import sys
import urllib.error
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "ci" / "ci_already_tested.py"

sys.path.insert(0, str(ROOT / "scripts" / "ci"))

import ci_already_tested as cat


def _git(repo: Path, *args: str) -> str:
  proc = subprocess.run(
    ["git", *args],
    cwd=repo,
    capture_output=True,
    text=True,
    check=True,
  )
  return proc.stdout.strip()


def _init_repo(tmp_path: Path) -> tuple[Path, str, str]:
  """Create a temp git repo with two commits (base -> head touching src/app.py)."""
  repo = tmp_path / "repo"
  repo.mkdir()
  _git(repo, "init", "-b", "main")
  _git(repo, "config", "user.email", "test@example.com")
  _git(repo, "config", "user.name", "Test User")
  _git(repo, "config", "commit.gpgsign", "false")

  (repo / "src").mkdir()
  (repo / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
  _git(repo, "add", "src/app.py")
  _git(repo, "commit", "-m", "base")
  base_sha = _git(repo, "rev-parse", "HEAD")

  (repo / "src" / "app.py").write_text("x = 2\n", encoding="utf-8")
  _git(repo, "add", "src/app.py")
  _git(repo, "commit", "-m", "feature")
  head_sha = _git(repo, "rev-parse", "HEAD")
  return repo, base_sha, head_sha


def _write_event(tmp_path: Path, payload: dict[str, Any]) -> Path:
  path = tmp_path / "event.json"
  path.write_text(json.dumps(payload), encoding="utf-8")
  return path


def test_script_uses_only_stdlib_imports() -> None:
  tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"))
  imported: set[str] = set()
  for node in ast.walk(tree):
    if isinstance(node, ast.Import):
      imported.update(alias.name.split(".")[0] for alias in node.names)
    elif isinstance(node, ast.ImportFrom) and node.module:
      imported.add(node.module.split(".")[0])
  assert imported <= sys.stdlib_module_names


@pytest.mark.parametrize(
  ("path", "expected"),
  [
    (".github/workflows/ci.yml", True),
    ("./.github/actions/setup/action.yml", True),
    ("scripts/ci/ci_already_tested.py", True),
    ("scripts/ci/shard_tests.py", True),
    ("scripts/ci/choose_shards.py", True),
    ("scripts/ci/test_durations.json", True),
    ("scripts/check_epic_attribution.py", True),
    ("pyproject.toml", True),
    ("uv.lock", True),
    ("tests/conftest.py", True),
    ("tests/__init__.py", True),
    ("src/aminx/cli.py", False),
    ("tests/ci/test_ci_already_tested.py", False),
    ("docs/index.md", False),
  ],
)
def test_is_ci_machinery_path(path: str, expected: bool) -> None:
  assert cat.is_ci_machinery_path(path) is expected


def test_record_posts_tree_status_on_trusted_pr(tmp_path: Path) -> None:
  repo, _, head_sha = _init_repo(tmp_path)
  expected_tree = _git(repo, "rev-parse", "HEAD^{tree}")
  event_path = _write_event(
    tmp_path,
    {
      "pull_request": {
        "head": {"sha": "pr-head-sha", "repo": {"fork": False, "full_name": "org/repo"}},
        "base": {"repo": {"full_name": "org/repo"}},
      },
    },
  )
  calls: list[tuple[str, str | None, str, dict[str, Any] | None]] = []

  def fake_request(
    url: str,
    *,
    token: str | None = None,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
  ) -> dict[str, Any]:
    calls.append((url, token, method, payload))
    return {"state": "success"}

  res = cat.record_tested_tree(
    repo="org/repo",
    commit_sha="pr-head-sha",
    context="ci/tested-tree",
    repo_root=repo,
    token="tok-123",
    event_name="pull_request",
    event_path=event_path,
    target_url="https://github.com/org/repo/actions/runs/99",
    request_fn=fake_request,
  )

  assert res.recorded is True
  assert res.tree_sha == expected_tree
  assert head_sha != expected_tree
  assert calls == [
    (
      "https://api.github.com/repos/org/repo/statuses/pr-head-sha",
      "tok-123",
      "POST",
      {
        "state": "success",
        "context": "ci/tested-tree",
        "description": f"tree={expected_tree}",
        "target_url": "https://github.com/org/repo/actions/runs/99",
      },
    ),
  ]


@pytest.mark.parametrize(
  "pr_payload",
  [
    {
      "head": {"repo": {"fork": True, "full_name": "fork/repo"}},
      "base": {"repo": {"full_name": "org/repo"}},
    },
    {
      "head": {"repo": {"fork": False, "full_name": "fork/repo"}},
      "base": {"repo": {"full_name": "org/repo"}},
    },
    {"head": {"repo": None}, "base": {"repo": {"full_name": "org/repo"}}},
    {
      "head": {"repo": {"fork": None, "full_name": "org/repo"}},
      "base": {"repo": {"full_name": "org/repo"}},
    },
    {
      "head": {"repo": {"fork": False, "full_name": ""}},
      "base": {"repo": {"full_name": "org/repo"}},
    },
  ],
)
def test_record_fails_soft_on_fork_prs(tmp_path: Path, pr_payload: dict[str, Any]) -> None:
  repo, _, _ = _init_repo(tmp_path)
  event_path = _write_event(tmp_path, {"pull_request": pr_payload})

  def fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("API should not be called for fork PRs")

  res = cat.record_tested_tree(
    repo="org/repo",
    commit_sha="pr-head-sha",
    context="ci/tested-tree",
    repo_root=repo,
    token="tok-123",
    event_name="pull_request",
    event_path=event_path,
    request_fn=fail_if_called,
  )
  assert res.recorded is False
  assert "fork" in res.reason


def test_record_fails_soft_on_missing_token_and_http_403(tmp_path: Path) -> None:
  repo, _, _ = _init_repo(tmp_path)
  res_no_token = cat.record_tested_tree(
    repo="org/repo",
    commit_sha="pr-head-sha",
    context="ci/tested-tree",
    repo_root=repo,
    token=None,
    event_name="pull_request",
  )
  assert res_no_token.recorded is False
  assert "GITHUB_TOKEN" in res_no_token.reason

  def raise_403(*_args: Any, **_kwargs: Any) -> Any:
    raise urllib.error.HTTPError(
      url="https://api.github.com/x",
      code=403,
      msg="Forbidden",
      hdrs=None,  # type: ignore[arg-type]
      fp=io.BytesIO(b"{}"),
    )

  res_403 = cat.record_tested_tree(
    repo="org/repo",
    commit_sha="pr-head-sha",
    context="ci/tested-tree",
    repo_root=repo,
    token="tok-123",
    event_name="pull_request",
    request_fn=raise_403,
  )
  assert res_403.recorded is False
  assert "HTTP 403" in res_403.reason


def test_check_returns_skip_true_when_all_conditions_hold(tmp_path: Path) -> None:
  repo, base_sha, head_sha = _init_repo(tmp_path)
  main_tree = _git(repo, "rev-parse", f"{head_sha}^{{tree}}")

  def fake_request(url: str, *, token: str | None = None) -> Any:
    del token
    if url.endswith(f"/commits/{head_sha}/pulls?per_page=100"):
      return [
        {
          "number": 42,
          "merged_at": "2026-12-10T12:00:00Z",
          "base": {"ref": "main"},
          "head": {"sha": "pr-head-42", "repo": {"fork": False, "full_name": "org/repo"}},
        },
        {
          "number": 99,
          "merged_at": None,
          "base": {"ref": "main"},
          "head": {"sha": "pr-head-99", "repo": {"fork": False, "full_name": "org/repo"}},
        },
      ]
    if url.endswith("/commits/pr-head-42/statuses?per_page=100"):
      return [
        {
          "context": "ci/tested-tree",
          "state": "success",
          "description": f"tree={main_tree}",
          "creator": {"login": "some-user"},
        },
        {
          "context": "ci/tested-tree",
          "state": "success",
          "description": f"tree={main_tree}",
          "creator": {"login": "github-actions[bot]"},
        },
      ]
    raise AssertionError(f"unexpected URL: {url}")

  res = cat.check_already_tested(
    repo="org/repo",
    base=base_sha,
    head=head_sha,
    context="ci/tested-tree",
    repo_root=repo,
    token="tok-123",
    request_fn=fake_request,
  )
  assert res.skip is True
  assert "PR #42" in res.reason


@pytest.mark.parametrize(
  "machinery_path",
  [
    ".github/workflows/ci.yml",
    "scripts/ci/ci_already_tested.py",
    "scripts/ci/shard_tests.py",
    "scripts/ci/test_durations.json",
    "scripts/check_epic_attribution.py",
    "pyproject.toml",
    "uv.lock",
    "tests/conftest.py",
  ],
)
def test_check_fails_closed_when_ci_machinery_touched(tmp_path: Path, machinery_path: str) -> None:
  repo, base_sha, _ = _init_repo(tmp_path)
  target = repo / machinery_path
  target.parent.mkdir(parents=True, exist_ok=True)
  target.write_text("# modified\n", encoding="utf-8")
  _git(repo, "add", machinery_path)
  _git(repo, "commit", "-m", "touch machinery")
  head_sha = _git(repo, "rev-parse", "HEAD")

  def fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("API should not be called when CI machinery changed")

  res = cat.check_already_tested(
    repo="org/repo",
    base=base_sha,
    head=head_sha,
    context="ci/tested-tree",
    repo_root=repo,
    request_fn=fail_if_called,
  )
  assert res.skip is False
  assert machinery_path in res.reason


def test_check_fails_closed_on_rename_from_ci_machinery(tmp_path: Path) -> None:
  repo = tmp_path / "repo"
  repo.mkdir()
  _git(repo, "init", "-b", "main")
  _git(repo, "config", "user.email", "test@example.com")
  _git(repo, "config", "user.name", "Test User")
  _git(repo, "config", "commit.gpgsign", "false")
  (repo / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
  _git(repo, "add", "pyproject.toml")
  _git(repo, "commit", "-m", "base")
  base_sha = _git(repo, "rev-parse", "HEAD")

  _git(repo, "mv", "pyproject.toml", "pyproject.toml.bak")
  _git(repo, "commit", "-m", "rename pyproject")
  head_sha = _git(repo, "rev-parse", "HEAD")

  res = cat.check_already_tested(
    repo="org/repo",
    base=base_sha,
    head=head_sha,
    context="ci/tested-tree",
    repo_root=repo,
  )
  assert res.skip is False
  assert "pyproject.toml" in res.reason


@pytest.mark.parametrize(
  ("pulls_resp", "statuses_resp", "expected_substr"),
  [
    ([], [], "expected exactly 1 merged PR"),
    (
      [
        {"number": 1, "merged_at": "2026-12-10T00:00:00Z", "head": {"sha": "a"}},
        {"number": 2, "merged_at": "2026-12-10T01:00:00Z", "head": {"sha": "b"}},
      ],
      [],
      "expected exactly 1 merged PR",
    ),
    (
      [
        {
          "number": 42,
          "merged_at": "2026-12-10T00:00:00Z",
          "base": {"ref": "main"},
          "head": {"sha": "pr-head", "repo": {"fork": True, "full_name": "ext/repo"}},
        },
      ],
      [],
      "fork",
    ),
    (
      [
        {
          "number": 42,
          "merged_at": "2026-12-10T00:00:00Z",
          "base": {"ref": "main"},
          "head": {"sha": "pr-head", "repo": None},
        },
      ],
      [],
      "untrusted or fork",
    ),
    (
      [
        {
          "number": 42,
          "merged_at": "2026-12-10T00:00:00Z",
          "base": {"ref": "main"},
          "head": {"sha": "pr-head", "repo": {"fork": False, "full_name": "other/repo"}},
        },
      ],
      [],
      "untrusted or fork",
    ),
    (
      [
        {
          "number": 42,
          "merged_at": "2026-12-10T00:00:00Z",
          "base": {},
          "head": {"sha": "pr-head", "repo": {"fork": False, "full_name": "org/repo"}},
        },
      ],
      [],
      "not 'main'",
    ),
    (
      [
        {
          "number": 42,
          "merged_at": "2026-12-10T00:00:00Z",
          "base": {"ref": "main"},
          "head": {"sha": "pr-head", "repo": {"fork": False, "full_name": "org/repo"}},
        },
      ],
      [
        {
          "context": "ci/tested-tree",
          "state": "success",
          "description": "tree=MATCH",
          "creator": {"login": "not-a-bot"},
        },
      ],
      "no github-actions[bot] status",
    ),
    (
      [
        {
          "number": 42,
          "merged_at": "2026-12-10T00:00:00Z",
          "base": {"ref": "main"},
          "head": {"sha": "pr-head", "repo": {"fork": False, "full_name": "org/repo"}},
        },
      ],
      [
        {
          "context": "other/tested-tree",
          "state": "success",
          "description": "tree=MATCH",
          "creator": {"login": "github-actions[bot]"},
        },
      ],
      "no github-actions[bot] status",
    ),
    (
      [
        {
          "number": 42,
          "merged_at": "2026-12-10T00:00:00Z",
          "base": {"ref": "main"},
          "head": {"sha": "pr-head", "repo": {"fork": False, "full_name": "org/repo"}},
        },
      ],
      [
        {
          "context": "ci/tested-tree",
          "state": "failure",
          "description": "tree=MATCH",
          "creator": {"login": "github-actions[bot]"},
        },
      ],
      "status mismatch",
    ),
    (
      [
        {
          "number": 42,
          "merged_at": "2026-12-10T00:00:00Z",
          "base": {"ref": "main"},
          "head": {"sha": "pr-head", "repo": {"fork": False, "full_name": "org/repo"}},
        },
      ],
      [
        {
          "id": 100,
          "created_at": "2026-12-10T00:00:00Z",
          "context": "ci/tested-tree",
          "state": "success",
          "description": "tree=MATCH",
          "creator": {"login": "github-actions[bot]"},
        },
        {
          "id": 200,
          "created_at": "2026-12-10T01:00:00Z",
          "context": "ci/tested-tree",
          "state": "success",
          "description": "tree=0000000000000000000000000000000000000000",
          "creator": {"login": "github-actions[bot]"},
        },
      ],
      "status mismatch",
    ),
  ],
)
def test_check_fails_closed_on_pr_or_status_mismatch(
  tmp_path: Path,
  pulls_resp: list[dict[str, Any]],
  statuses_resp: list[dict[str, Any]],
  expected_substr: str,
) -> None:
  repo, base_sha, head_sha = _init_repo(tmp_path)
  main_tree = _git(repo, "rev-parse", f"{head_sha}^{{tree}}")

  def fake_request(url: str, *, token: str | None = None) -> Any:
    del token
    if "/pulls" in url:
      return pulls_resp
    return [
      {
        **item,
        "description": item["description"].replace("tree=MATCH", f"tree={main_tree}"),
      }
      for item in statuses_resp
    ]

  res = cat.check_already_tested(
    repo="org/repo",
    base=base_sha,
    head=head_sha,
    context="ci/tested-tree",
    repo_root=repo,
    request_fn=fake_request,
  )
  assert res.skip is False
  assert expected_substr in res.reason


def test_check_fails_closed_on_api_git_and_json_errors(tmp_path: Path) -> None:
  repo, base_sha, head_sha = _init_repo(tmp_path)

  def raise_network(*_args: Any, **_kwargs: Any) -> Any:
    raise urllib.error.URLError("dns failure")

  res_net = cat.check_already_tested(
    repo="org/repo",
    base=base_sha,
    head=head_sha,
    context="ci/tested-tree",
    repo_root=repo,
    request_fn=raise_network,
  )
  assert res_net.skip is False
  assert "fail-closed on error" in res_net.reason

  def raise_json(*_args: Any, **_kwargs: Any) -> Any:
    raise json.JSONDecodeError("bad", "{", 1)

  res_json = cat.check_already_tested(
    repo="org/repo",
    base=base_sha,
    head=head_sha,
    context="ci/tested-tree",
    repo_root=repo,
    request_fn=raise_json,
  )
  assert res_json.skip is False

  res_bad_git = cat.check_already_tested(
    repo="org/repo",
    base="deadbeef" * 5,
    head=head_sha,
    context="ci/tested-tree",
    repo_root=repo,
  )
  assert res_bad_git.skip is False

  res_non_main = cat.check_already_tested(
    repo="org/repo",
    base=base_sha,
    head=head_sha,
    context="ci/tested-tree",
    repo_root=repo,
    event_name="pull_request",
  )
  assert res_non_main.skip is False

  res_schedule = cat.check_already_tested(
    repo="org/repo",
    base=base_sha,
    head=head_sha,
    context="ci/tested-tree",
    repo_root=repo,
    event_name="schedule",
  )
  assert res_schedule.skip is False


def test_cli_check_writes_github_output_and_exits_zero(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  repo, base_sha, head_sha = _init_repo(tmp_path)
  output_file = tmp_path / "gh_out.txt"
  monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
  monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
  monkeypatch.delenv("GITHUB_TOKEN", raising=False)

  def fail_net(*_args: Any, **_kwargs: Any) -> Any:
    raise OSError("offline")

  monkeypatch.setattr(cat, "github_request_json", fail_net)

  rc = cat.main(
    [
      "check",
      "--repo",
      "org/repo",
      "--base",
      base_sha,
      "--head",
      head_sha,
      "--context",
      "ci/tested-tree",
      "--repo-root",
      str(repo),
      "--github-output",
      str(output_file),
    ],
  )
  assert rc == 0
  assert output_file.read_text(encoding="utf-8") == "skip=false\n"


def test_cli_record_soft_fails_without_token(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  capsys: pytest.CaptureFixture[str],
) -> None:
  repo, _, head_sha = _init_repo(tmp_path)
  monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
  monkeypatch.delenv("GITHUB_TOKEN", raising=False)
  monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)

  rc = cat.main(
    [
      "record",
      "--repo",
      "org/repo",
      "--commit-sha",
      head_sha,
      "--context",
      "ci/tested-tree",
      "--repo-root",
      str(repo),
    ],
  )
  assert rc == 0
  assert "GITHUB_TOKEN is missing" in capsys.readouterr().out
