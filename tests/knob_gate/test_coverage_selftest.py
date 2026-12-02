"""One fixture per branch-coverage verdict in spec §7.2 (i)–(vii-b).

Removing a rule flips the fixture named in the module docstring:

* AssertionError-only kill: ``vii_raise`` would return ``pass``.
* AssertionError precedence over other failures: ``vii_b`` would return
  ``instrument_invalid``.
* Ancestor check: ``v_not_ancestor`` would return ``pass``.
* Clean/mutant separation: ``iv_pass`` would return ``fail`` (the mutant
  AssertionError would be read as a clean failure).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import cast

import knob_gate._coverage as coverage_module
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from knob_gate._closure import Closure
from knob_gate._coverage import CoolRun, check_branch_coverage

FIXTURES = Path(__file__).resolve().parents[1] / "port" / "selftest_coverage"
CASES = sorted(path.name for path in FIXTURES.iterdir() if (path / "case.json").is_file())


def _slugs(manifest_path: Path) -> list[str]:
  manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
  slugs: list[str] = []
  for row in manifest.get("branch", []):
    vehicle = row.get("vehicle", {})
    if vehicle.get("kind") == "sidecar":
      slugs.append(str(vehicle["slug"]))
  return slugs


def _materialize_run(case_dir: Path, case: dict[str, object], tmp_path: Path) -> CoolRun:
  manifest = tomllib.loads((case_dir / "manifest.toml").read_text(encoding="utf-8"))
  del manifest
  slugs = _slugs(case_dir / "manifest.toml")
  raw_run = case["run"]
  if not isinstance(raw_run, dict):
    msg = f"{case_dir.name}: case run must be an object"
    raise TypeError(msg)
  git_hash = str(raw_run["git_hash"])
  dir8 = str(case["dir8"]) if case.get("dir8") else git_hash[:8]
  output_paths: list[str] = []
  if slugs:
    slug = slugs[0]
    dest = tmp_path / slug / dir8 / "branch_controls.json"
    if case.get("write_controls", True):
      dest.parent.mkdir(parents=True, exist_ok=True)
      shutil.copy(case_dir / "controls.json", dest)
    output_paths.append(str(dest))
  argv = raw_run["argv"]
  if not isinstance(argv, list):
    msg = f"{case_dir.name}: argv must be a list"
    raise TypeError(msg)
  return CoolRun(
    status=str(raw_run["status"]),
    outcome=str(raw_run["outcome"]),
    git_dirty=bool(raw_run["git_dirty"]),
    git_hash=git_hash,
    sidecar_sha256=str(raw_run["sidecar_sha256"]),
    argv=[str(part) for part in argv],
    output_paths=output_paths,
  )


def _write_cool_fragment(catalog: Path, run_id: str, run: CoolRun) -> None:
  dest = catalog / "runs" / "aminx"
  dest.mkdir(parents=True, exist_ok=True)
  table = pa.table(
    {
      "id": pa.array([run_id]),
      "status": pa.array([run["status"]]),
      "outcome": pa.array([run["outcome"]]),
      "git_dirty": pa.array([run["git_dirty"]]),
      "git_hash": pa.array([run["git_hash"]]),
      "sidecar_sha256": pa.array([run["sidecar_sha256"]]),
      "argv": pa.array([run["argv"]], type=pa.list_(pa.string())),
      "output_paths": pa.array([run["output_paths"]], type=pa.list_(pa.string())),
    },
  )
  pq.write_table(table, dest / f"run_{run_id}.parquet")


def _grade(case_dir: Path, case: dict[str, object], run: CoolRun, *, use_catalog: bool) -> str:
  registry = case.get("registry", {})
  if not isinstance(registry, dict):
    msg = f"{case_dir.name}: registry must be an object"
    raise TypeError(msg)
  digest = str(case.get("sidecar_digest", ""))
  changed = case.get("changed", [])
  if not isinstance(changed, list):
    msg = f"{case_dir.name}: changed must be a list"
    raise TypeError(msg)
  ancestor_ok = bool(case.get("ancestor", True))
  run_id = str(case["run_id"])

  def resolve_run(requested: str) -> CoolRun | None:
    if requested != run_id:
      return None
    return run

  kwargs: dict[str, object] = {
    "changed_paths": lambda _git_hash: [str(path) for path in changed],
    "is_ancestor": lambda _git_hash: ancestor_ok,
    "registry_sha256": lambda artifact: registry.get(str(artifact)),
    "sidecar_digest": lambda _slug: digest,
  }
  if "closure_files" in case:
    raw_files = case["closure_files"]
    if not isinstance(raw_files, list):
      msg = f"{case_dir.name}: closure_files must be a list"
      raise TypeError(msg)
    closure_files = frozenset(str(path) for path in raw_files)
    kwargs["closure_for"] = lambda slug: Closure(slug, closure_files)
  if not use_catalog:
    kwargs["resolve_run"] = resolve_run
  return check_branch_coverage(
    case_dir / "manifest.toml",
    case_dir / "outcomes.jsonl",
    case_dir / "ledger.toml",
    **kwargs,  # type: ignore[arg-type]
  )


@pytest.mark.redsox_gate
@pytest.mark.parametrize("case_name", CASES)
def test_coverage_verdict(
  case_name: str,
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  case_dir = FIXTURES / case_name
  case = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
  run = _materialize_run(case_dir, case, tmp_path)
  use_catalog = bool(case.get("use_default_resolve", False))
  if use_catalog:
    catalog = tmp_path / "catalog"
    monkeypatch.setattr(coverage_module, "default_catalog_dir", lambda: catalog)
    assert coverage_module.default_catalog_dir() == catalog
    run_id = str(case["run_id"])
    _write_cool_fragment(catalog, run_id, run)
    from knob_gate._coverage import default_resolve_run

    loaded = default_resolve_run(run_id)
    assert loaded is not None
    for field in (
      "status",
      "outcome",
      "git_dirty",
      "git_hash",
      "sidecar_sha256",
      "argv",
      "output_paths",
    ):
      assert loaded[field] == run[field]
    assert _grade(case_dir, case, run, use_catalog=True) == case["expected"]
    (catalog / "runs" / "aminx" / f"run_{run_id}.parquet").unlink()
    assert _grade(case_dir, case, run, use_catalog=True) == "instrument_invalid"
    return
  assert _grade(case_dir, case, run, use_catalog=False) == case["expected"]


@pytest.mark.redsox_gate
@pytest.mark.parametrize(
  "dirty_value",
  [None, "unknown", "false", 0, "", True],
)
def test_git_dirty_non_false_fails_closed(tmp_path: Path, dirty_value: object) -> None:
  """Only explicit ``git_dirty is False`` counts as clean (#3429)."""
  case_dir = FIXTURES / "iv_pass"
  case = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
  run = _materialize_run(case_dir, case, tmp_path)
  assert _grade(case_dir, case, run, use_catalog=False) == "pass"

  bad_run = dict(run)
  bad_run["git_dirty"] = dirty_value
  assert _grade(case_dir, case, cast("CoolRun", bad_run), use_catalog=False) == "instrument_invalid"


@pytest.mark.redsox_gate
def test_git_dirty_missing_key_fails_closed(tmp_path: Path) -> None:
  """Missing ``git_dirty`` key in run metadata fails closed (#3429)."""
  case_dir = FIXTURES / "iv_pass"
  case = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
  run = _materialize_run(case_dir, case, tmp_path)
  assert _grade(case_dir, case, run, use_catalog=False) == "pass"

  bad_run = dict(run)
  bad_run.pop("git_dirty")
  assert _grade(case_dir, case, cast("CoolRun", bad_run), use_catalog=False) == "instrument_invalid"


@pytest.mark.redsox_gate
@pytest.mark.parametrize(
  ("dirty_col", "include_col"),
  [
    (pa.array([None], type=pa.bool_()), True),
    (pa.array(["unknown"]), True),
    (pa.array([0], type=pa.int64()), True),
    (None, False),
  ],
)
def test_default_resolve_run_parquet_git_dirty_fails_closed(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  dirty_col: pa.Array | None,
  *,
  include_col: bool,
) -> None:
  """Cool-tier parquet with null/unknown/missing ``git_dirty`` fails closed (#3429)."""
  case_dir = FIXTURES / "vi_cool"
  case = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
  run = _materialize_run(case_dir, case, tmp_path)
  catalog = tmp_path / "catalog"
  monkeypatch.setattr(coverage_module, "default_catalog_dir", lambda: catalog)

  run_id = str(case["run_id"])
  dest = catalog / "runs" / "aminx"
  dest.mkdir(parents=True, exist_ok=True)
  columns: dict[str, pa.Array] = {
    "id": pa.array([run_id]),
    "status": pa.array([run["status"]]),
    "outcome": pa.array([run["outcome"]]),
    "git_hash": pa.array([run["git_hash"]]),
    "sidecar_sha256": pa.array([run["sidecar_sha256"]]),
    "argv": pa.array([run["argv"]], type=pa.list_(pa.string())),
    "output_paths": pa.array([run["output_paths"]], type=pa.list_(pa.string())),
  }
  if include_col and dirty_col is not None:
    columns["git_dirty"] = dirty_col
  pq.write_table(pa.table(columns), dest / f"run_{run_id}.parquet")

  loaded = coverage_module.default_resolve_run(run_id)
  if include_col:
    assert loaded is not None
    assert loaded["git_dirty"] is True
  else:
    assert loaded is None
  assert _grade(case_dir, case, run, use_catalog=True) == "instrument_invalid"


@pytest.mark.redsox_gate
@pytest.mark.parametrize("raw_dirty", [None, "unknown", 0, "false", True])
def test_default_resolve_run_bth_sql_git_dirty_fails_closed(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  raw_dirty: object,
) -> None:
  """Log-mode ``bth sql`` resolution with null/unknown ``git_dirty`` fails closed (#3429)."""
  run_id = "3f42635a-18a9-4bd3-aa6b-f2b037936258"
  catalog = tmp_path / "catalog"
  catalog.mkdir()
  monkeypatch.setattr(coverage_module, "default_catalog_dir", lambda: catalog)

  row = [
    "completed",
    "pass",
    raw_dirty,
    "0123456789abcdef0123456789abcdef01234567",
    "1111111111111111111111111111111111111111111111111111111111111111",
    json.dumps(["python", "--mutants", "sc_row"]),
    json.dumps([]),
  ]

  def fake_run(
    cmd: list[str],
    *,
    capture_output: bool,
    text: bool,
    timeout: int,
    check: bool,
  ) -> subprocess.CompletedProcess[str]:
    _ = capture_output, text, timeout, check
    return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"rows": [row]}), stderr="")

  monkeypatch.setattr(coverage_module.subprocess, "run", fake_run)
  loaded = coverage_module.default_resolve_run(run_id)
  assert loaded is not None
  assert loaded["git_dirty"] is True
