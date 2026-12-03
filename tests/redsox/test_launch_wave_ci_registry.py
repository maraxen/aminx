"""Fast CLI wiring tests for redsox CI-registry preflight (debt #3432)."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import stat
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
  from types import ModuleType

_REPO = Path(__file__).resolve().parents[2]
_LAUNCH_WAVE = _REPO / "scripts" / "redsox" / "launch_wave.sh"
_VERIFY_WAVE = _REPO / "scripts" / "redsox" / "verify_wave.py"
_MANIFEST = _REPO / "tests" / "knob_gate" / "branch_manifest.toml"

_EXPECTED_SUITES: tuple[str, ...] = (
  "tests/sampling/test_x_draw_registry.py",
  "tests/parity/test_browser_validation_inventory.py",
  "tests/knob_semantics/",
  "tests/test_import_isolation.py",
)
_EXPECTED_MARKER = "not slow and not parity_heavy and not parity_audit and not redsox_gate"


def _write_executable(path: Path, body: str) -> None:
  path.write_text(body, encoding="utf-8")
  path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _git(repo: Path, *args: str) -> None:
  git_bin = shutil.which("git") or "git"
  subprocess.run(  # noqa: S603 -- fixed git binary in test fixture
    [git_bin, *args],
    cwd=repo,
    check=True,
    capture_output=True,
    text=True,
  )


def _init_clean_wave_repo(
  tmp_path: Path,
  *,
  include_manifest: bool = False,
) -> tuple[Path, Path, Path]:
  """Create a minimal clean git repo with stub suite paths and fake bin shims."""
  repo = tmp_path / "repo"
  repo.mkdir()
  (repo / "tests" / "sampling").mkdir(parents=True)
  (repo / "tests" / "sampling" / "test_x_draw_registry.py").write_text("# stub\n", encoding="utf-8")
  (repo / "tests" / "parity").mkdir(parents=True)
  (repo / "tests" / "parity" / "test_browser_validation_inventory.py").write_text(
    "# stub\n",
    encoding="utf-8",
  )
  (repo / "tests" / "knob_semantics").mkdir(parents=True)
  (repo / "tests" / "knob_semantics" / "test_stub.py").write_text("# stub\n", encoding="utf-8")
  (repo / "tests" / "test_import_isolation.py").write_text("# stub\n", encoding="utf-8")
  (repo / ".praxia").mkdir(parents=True)
  (repo / ".praxia" / "audits.jsonl").write_text('{"init": true}\n', encoding="utf-8")

  if include_manifest:
    (repo / "tests" / "knob_gate").mkdir(parents=True)
    shutil.copy2(_MANIFEST, repo / "tests" / "knob_gate" / "branch_manifest.toml")

  _git(repo, "init", "-q")
  _git(repo, "config", "user.email", "test@example.com")
  _git(repo, "config", "user.name", "Test")
  _git(repo, "config", "commit.gpgsign", "false")
  _git(repo, "add", ".")
  _git(repo, "commit", "-q", "-m", "init")

  shim_bin = tmp_path / "bin"
  shim_bin.mkdir()
  log_file = tmp_path / "invocations.jsonl"

  # Fail loudly if nvidia-smi is ever invoked by a CPU-only path.
  _write_executable(
    shim_bin / "nvidia-smi",
    "#!/bin/bash\necho 'unexpected nvidia-smi call' >&2\nexit 99\n",
  )

  # Record bth calls so tests can prove no vehicle was launched on preflight failure.
  _write_executable(
    shim_bin / "bth",
    f"""#!/bin/bash
python3 - "$@" <<'PY'
import json, pathlib, sys
with pathlib.Path({str(log_file)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "bth", "argv": sys.argv[1:]}}) + "\\n")
PY
exit 0
""",
  )

  # Fake `uv`: logs invocations, stubs stale_rows.py, optional dirtying & exit code.
  _write_executable(
    shim_bin / "uv",
    f"""#!/bin/bash
python3 - "$@" <<'PY'
import json, os, pathlib, sys
argv = sys.argv[1:]
with pathlib.Path({str(log_file)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{
        "tool": "uv",
        "argv": argv,
        "jax_platforms": os.environ.get("JAX_PLATFORMS"),
    }}) + "\\n")
if "scripts/redsox/stale_rows.py" in argv:
    out = os.environ.get("FAKE_STALE_OUTPUT", "")
    if out:
        print(out)
    sys.exit(0)
if os.environ.get("FAKE_UV_DIRTY_AUDITS") == "1":
    with pathlib.Path(".praxia/audits.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{{"domain": "port", "rule_id": "parity_tier_1"}}\\n')
sys.exit(int(os.environ.get("FAKE_UV_EXIT", "0")))
PY
""",
  )

  return repo, shim_bin, log_file


def _run_launch_wave(
  args: list[str],
  *,
  repo: Path,
  shim_bin: Path,
  extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
  env = dict(os.environ)
  env["PATH"] = f"{shim_bin}{os.pathsep}{env.get('PATH', '')}"
  env["AMINX_WAVE_REPO"] = str(repo)
  env["AMINX_WAVE_REF"] = "HEAD"
  env.pop("AMINX_WAVE_ONLY_STALE", None)
  env.pop("AMINX_WAVE_WITH_CI_REGISTRY", None)
  if extra_env:
    env.update(extra_env)
  bash_bin = shutil.which("bash") or "/bin/bash"
  return subprocess.run(  # noqa: S603 -- testing tracked launcher script directly
    [bash_bin, str(_LAUNCH_WAVE), *args],
    env=env,
    capture_output=True,
    text=True,
    check=False,
  )


def _read_invocations(log_file: Path) -> list[dict[str, object]]:
  if not log_file.is_file():
    return []
  return [
    json.loads(line)
    for line in log_file.read_text(encoding="utf-8").splitlines()
    if line.strip()
  ]


def _load_verify_wave() -> ModuleType:
  spec = importlib.util.spec_from_file_location("verify_wave_ci_registry_test", _VERIFY_WAVE)
  assert spec is not None
  assert spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def test_launch_wave_bash_syntax_is_valid() -> None:
  bash_bin = shutil.which("bash") or "/bin/bash"
  completed = subprocess.run(  # noqa: S603 -- syntax check of tracked shell script
    [bash_bin, "-n", str(_LAUNCH_WAVE)],
    capture_output=True,
    text=True,
    check=False,
  )
  assert completed.returncode == 0, completed.stderr


def test_ci_registry_suite_paths_exist_in_repo_and_match_verify_wave() -> None:
  for rel in _EXPECTED_SUITES:
    assert (_REPO / rel).exists(), f"missing CI registry suite path: {rel}"

  verify_wave = _load_verify_wave()
  assert verify_wave.CI_REGISTRY_SUITES == _EXPECTED_SUITES
  assert verify_wave.CI_REGISTRY_MARKER == _EXPECTED_MARKER


@pytest.mark.parametrize(
  "bad_args",
  [
    [],
    ["--not-a-flag", "ci-registry"],
    ["unknown-group"],
    ["1", "2"],
  ],
)
def test_launch_wave_invalid_cli_exits_2_with_usage(
  bad_args: list[str],
  tmp_path: Path,
) -> None:
  repo, shim_bin, _ = _init_clean_wave_repo(tmp_path)
  res = _run_launch_wave(bad_args, repo=repo, shim_bin=shim_bin)
  assert res.returncode == 2
  assert "--with-ci-registry" in res.stderr
  assert "ci-registry" in res.stderr


def test_launch_wave_ci_registry_runs_expected_suites_cpu_only(tmp_path: Path) -> None:
  repo, shim_bin, log_file = _init_clean_wave_repo(tmp_path)
  res = _run_launch_wave(["ci-registry"], repo=repo, shim_bin=shim_bin)
  assert res.returncode == 0, res.stderr
  assert "ok ci-registry" in res.stdout

  calls = _read_invocations(log_file)
  assert len(calls) == 1
  assert calls[0]["tool"] == "uv"
  assert calls[0]["jax_platforms"] == "cpu"
  assert calls[0]["argv"] == [
    "run",
    "--no-sync",
    "pytest",
    "-m",
    _EXPECTED_MARKER,
    *_EXPECTED_SUITES,
  ]


def test_launch_wave_ci_registry_propagates_pytest_failure(tmp_path: Path) -> None:
  repo, shim_bin, _ = _init_clean_wave_repo(tmp_path)
  res = _run_launch_wave(
    ["ci-registry"],
    repo=repo,
    shim_bin=shim_bin,
    extra_env={"FAKE_UV_EXIT": "1"},
  )
  assert res.returncode == 1


def test_launch_wave_ci_registry_refuses_if_audits_jsonl_dirtied(tmp_path: Path) -> None:
  repo, shim_bin, _ = _init_clean_wave_repo(tmp_path)
  res = _run_launch_wave(
    ["ci-registry"],
    repo=repo,
    shim_bin=shim_bin,
    extra_env={"FAKE_UV_DIRTY_AUDITS": "1"},
  )
  assert res.returncode == 1
  assert "REFUSING:" in res.stderr
  assert ".praxia/audits.jsonl" in res.stderr


def test_launch_wave_with_ci_registry_aborts_before_launching_group_7(tmp_path: Path) -> None:
  repo, shim_bin, log_file = _init_clean_wave_repo(tmp_path, include_manifest=True)
  res = _run_launch_wave(
    ["--with-ci-registry", "7"],
    repo=repo,
    shim_bin=shim_bin,
    extra_env={"FAKE_UV_EXIT": "1"},
  )
  assert res.returncode == 1
  calls = _read_invocations(log_file)
  assert [c["tool"] for c in calls] == ["uv"]
  assert calls[0]["argv"] == [
    "run",
    "--no-sync",
    "pytest",
    "-m",
    _EXPECTED_MARKER,
    *_EXPECTED_SUITES,
  ]


def test_launch_wave_with_ci_registry_env_var_and_flag_ordering(tmp_path: Path) -> None:
  repo, shim_bin, log_file = _init_clean_wave_repo(tmp_path, include_manifest=True)

  # When --stale-only finds 0 stale slugs in group 7, --with-ci-registry still runs preflight.
  res = _run_launch_wave(
    ["--with-ci-registry", "--stale-only", "7"],
    repo=repo,
    shim_bin=shim_bin,
    extra_env={"FAKE_STALE_OUTPUT": ""},
  )
  assert res.returncode == 0, res.stderr
  assert "ok ci-registry" in res.stdout
  assert "nothing stale in group 7" in res.stdout
  calls = _read_invocations(log_file)
  assert len(calls) == 2
  assert calls[0]["argv"] == [
    "run",
    "--no-sync",
    "python3",
    "scripts/redsox/stale_rows.py",
    "--slugs",
  ]
  assert calls[1]["argv"] == [
    "run",
    "--no-sync",
    "pytest",
    "-m",
    _EXPECTED_MARKER,
    *_EXPECTED_SUITES,
  ]

  # Reverse flag ordering and env var wiring on positive control abort before bth when pytest fails.
  log_file.unlink()
  res2 = _run_launch_wave(
    ["positive"],
    repo=repo,
    shim_bin=shim_bin,
    extra_env={
      "AMINX_WAVE_BACKEND": "cpu",
      "AMINX_WAVE_WITH_CI_REGISTRY": "1",
      "FAKE_UV_EXIT": "1",
    },
  )
  assert res2.returncode == 1
  calls2 = _read_invocations(log_file)
  assert [c["tool"] for c in calls2] == ["uv"]


def test_verify_wave_with_ci_registry_checks_exit_and_clean_tree(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  repo, shim_bin, log_file = _init_clean_wave_repo(tmp_path)
  monkeypatch.setenv("PATH", f"{shim_bin}{os.pathsep}{os.environ.get('PATH', '')}")
  monkeypatch.delenv("FAKE_UV_EXIT", raising=False)
  monkeypatch.delenv("FAKE_UV_DIRTY_AUDITS", raising=False)

  verify_wave = _load_verify_wave()
  assert verify_wave.verify_ci_registry(repo) is True
  calls = _read_invocations(log_file)
  assert len(calls) == 1
  assert calls[0]["jax_platforms"] == "cpu"
  assert calls[0]["argv"] == [
    "run",
    "--no-sync",
    "pytest",
    "-m",
    _EXPECTED_MARKER,
    *_EXPECTED_SUITES,
  ]

  monkeypatch.setenv("FAKE_UV_EXIT", "1")
  assert verify_wave.verify_ci_registry(repo) is False

  monkeypatch.setenv("FAKE_UV_EXIT", "0")
  monkeypatch.setenv("FAKE_UV_DIRTY_AUDITS", "1")
  assert verify_wave.verify_ci_registry(repo) is False
