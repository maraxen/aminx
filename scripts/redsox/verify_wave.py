"""Explain, condition by condition, why a vehicle run will or will not grade.

``check_branch_coverage`` answers pass/invalid for the whole manifest. That is
the right contract for a gate and the wrong one for a human holding a run that
took three hours: it does not say WHICH of the nine step-1c conditions threw
the run out, and several of them fail for reasons unrelated to what the run
measured (a tracked file dirtied by pytest, a mutant string that does not
match the manifest, a weights key written as an absolute path).

So this reports every condition separately, with the observed value next to
the expected one.

Every VERDICT is the gate's own predicate, imported from ``tests/knob_gate``,
so a verdict here cannot drift from the gate it explains. Only the explanatory
detail is restated -- e.g. the gate's ``_touches_scoped`` answers yes/no, and
the list of offending paths printed beside it is computed here purely to make
the "no" actionable. An earlier revision restated the predicates themselves,
including ``_weights_required``, which is how it came to report a gradeable
run as ungradeable (see ``weights`` below).

Usage:
    uv run python3 scripts/redsox/verify_wave.py
    uv run python3 scripts/redsox/verify_wave.py --run laser_decode_e2e=9c8c5dce
    uv run python3 scripts/redsox/verify_wave.py --with-ci-registry

With no ``--run``, each slug's id comes from the sidecar ledger.

Ledger checks alone do not exercise the repo-wide CI registry suites
(``tests/sampling/test_x_draw_registry.py``,
``tests/parity/test_browser_validation_inventory.py``,
``tests/knob_semantics/``, ``tests/test_import_isolation.py``). Run
``bash scripts/redsox/launch_wave.sh ci-registry`` (or pass
``--with-ci-registry`` here or to ``launch_wave.sh``) at the gate commit before
calling a wave done (debt #3432).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger("verify_wave")

CI_REGISTRY_SUITES: tuple[str, ...] = (
  "tests/sampling/test_x_draw_registry.py",
  "tests/parity/test_browser_validation_inventory.py",
  "tests/knob_semantics/",
  "tests/test_import_isolation.py",
)
CI_REGISTRY_MARKER = "not slow and not parity_heavy and not parity_audit and not redsox_gate"


def _repo() -> Path:
  here = Path(__file__).resolve()
  for parent in here.parents:
    if (parent / "pyproject.toml").is_file():
      return parent
  msg = "no pyproject.toml above this file"
  raise RuntimeError(msg)


REPO = _repo()
sys.path.insert(0, str(REPO / "tests" / "knob_gate"))

from _closure import loaded_outside_closure, row_is_stale
from _coverage import (
  _argv_mutants,
  _weights_required,
  default_changed_paths,
  default_closure_for,
  default_is_ancestor,
  default_registry_sha256,
  default_resolve_run,
  default_sidecar_digest,
)
from _ledger import (
  LEDGERS_DIRNAME,
  MANIFEST_NAME,
  LedgerError,
  ledger_ids,
  load_manifest_rows,
  recorded_elsewhere,
  rows_for_family,
  sidecar_slugs,
)


def _scoped_hits(paths: list[str], slug: str, git_hash: str | None = None) -> list[str]:
  """The offending paths, for the message only.

  The VERDICT comes from the gate's ``row_is_stale``; this just names which
  paths made it say yes, by asking it about each path alone, because "a scoped
  path landed since that run" is unactionable without knowing which commit did it.
  """
  closure = default_closure_for(slug)
  return [str(p) for p in paths if row_is_stale([str(p)], closure, repo=REPO, git_hash=git_hash)]


def _resolve_hint(run_id: str) -> str:
  """Why ``run_<run_id>.parquet`` was not found, distinguishing the two causes.

  An abbreviated id and a genuinely absent run produce the same ``None`` from
  ``default_resolve_run``, but need opposite responses: re-run with the full
  uuid, versus compact the catalog. Globbing the prefix tells them apart.
  """
  from _coverage import default_catalog_dir  # noqa: PLC0415

  pattern = f"run_{run_id}*.parquet"
  try:
    hits = sorted((default_catalog_dir() / "runs" / "aminx").glob(pattern))
  except OSError:
    hits = []
  if len(hits) == 1:
    return f"abbreviated id; use the full one: {hits[0].stem.removeprefix('run_')}"
  if hits:
    names = ", ".join(h.stem.removeprefix("run_") for h in hits[:4])
    return f"{len(hits)} runs share this prefix: {names}"
  return "no cool-tier parquet for this id (and no prefix match; try: bth compact)"


def _report(label: str, ok: bool, detail: str = "") -> bool:
  mark = "PASS" if ok else "FAIL"
  logger.info("    [%s] %-34s %s", mark, label, detail)
  return ok


def verify(slug: str, run_id: str, row_ids: set[str]) -> bool:
  """Every step-1c condition for one slug, reported individually."""
  logger.info("=== %s  run %s", slug, run_id)
  run = default_resolve_run(run_id)
  if run is None:
    # default_resolve_run builds run_<id>.parquet and stats it, so the id must
    # be the FULL uuid. An abbreviated one (the form every log line and `bth`
    # listing shows) misses, and the honest-looking "try: bth compact" sends
    # you compacting a catalog that was never the problem. Name the full id.
    return _report("run resolves", False, _resolve_hint(run_id))

  ok = True
  ok &= _report("status == completed", run["status"] == "completed", repr(run["status"]))
  ok &= _report("outcome == pass", run["outcome"] == "pass", repr(run["outcome"]))
  ok &= _report("git_dirty is False", not run["git_dirty"], repr(run["git_dirty"]))

  git_hash = run["git_hash"]
  ok &= _report("git_hash present", bool(git_hash), str(git_hash)[:12])
  if git_hash:
    ok &= _report("ancestor of HEAD", default_is_ancestor(git_hash))
    changed = default_changed_paths(git_hash)
    hits = _scoped_hits(changed, slug, git_hash=str(git_hash))
    ok &= _report(
      "no path in the row's closure since",
      not row_is_stale(changed, default_closure_for(slug), repo=REPO, git_hash=str(git_hash)),
      f"{len(hits)} scoped: {sorted(set(hits))[:3]}" if hits else "",
    )

  try:
    expected = default_sidecar_digest(slug)
    ok &= _report("sidecar_sha256 matches", run["sidecar_sha256"] == expected, "")
  except OSError as exc:
    ok &= _report("sidecar readable", False, str(exc))

  listed = _argv_mutants(run["argv"])
  if listed is None:
    ok &= _report("--mutants in argv", False, "absent; the default list does not count")
  else:
    extra, missing = sorted(listed - row_ids), sorted(row_ids - listed)
    ok &= _report(
      "--mutants == manifest rows",
      listed == row_ids,
      "" if listed == row_ids else f"argv-only {extra} rows-only {missing}",
    )

  suffix = f"/{slug}/{str(git_hash)[:8]}/branch_controls.json"
  matches = [p for p in run["output_paths"] if str(p).replace("\\", "/").endswith(suffix)]
  ok &= _report("output path well-formed", bool(matches), suffix if not matches else "")
  if not matches:
    return False

  controls_path = Path(matches[0])
  if not controls_path.is_file():
    return _report("controls file exists", False, str(controls_path))
  controls = json.loads(controls_path.read_text(encoding="utf-8"))

  # The closure rule is only as good as its declarations. launch_wave.sh records
  # which files the run really loaded (scripts/redsox/closure_hook); compare that to
  # the row's closure. A run from before the hook has no file, which is reported
  # without failing: the gate never required it.
  loaded_path = controls_path.parent / "loaded_files.json"
  if loaded_path.is_file():
    closure = default_closure_for(slug)
    loaded = json.loads(loaded_path.read_text(encoding="utf-8")).get("loaded", [])
    if closure is None:
      ok &= _report("loaded files inside closure", False, "closure unavailable")
    else:
      outside = loaded_outside_closure(loaded, closure)
      ok &= _report(
        "loaded files inside closure",
        not outside,
        f"{len(loaded)} loaded" if not outside else f"NOT in closure: {outside[:4]}",
      )
  else:
    logger.info("    [n/a ] loaded files inside closure    no loaded_files.json (run predates the hook)")

  ok &= _report(
    "controls clean == pass", controls.get("clean") == "pass", repr(controls.get("clean")),
  )
  mutants = controls.get("mutants", {})
  ok &= _report(
    "controls mutants == rows",
    set(mutants) == row_ids,
    "" if set(mutants) == row_ids else f"{sorted(set(mutants))}",
  )
  not_failed = [k for k, v in mutants.items() if v != "failed"]
  ok &= _report(
    "every control failed", not not_failed, f"not failed: {not_failed}" if not_failed else "",
  )

  # The gate requires a non-empty weights map only for slugs matching
  # _WEIGHT_PREFIXES ("pottsmpnn_", "lasermpnn_") -- which NO vehicle slug in
  # branch_manifest.toml matches, so the requirement is inert here (debt: the
  # prefixes read like knob slugs, not vehicle slugs). Reporting it as a hard
  # FAIL, as this script first did, condemns a run the gate would have graded.
  # The per-key check below is NOT conditional: weights that are present must
  # resolve in checkpoint_registry.json, and that is the trap that actually
  # fires -- controls written before 6cb81d49 key by absolute path and never
  # validate.
  weights = controls.get("weights", {})
  required = _weights_required(slug)
  ok &= _report(
    "weights present",
    bool(weights) or not required,
    "" if weights else f"empty; required={required}",
  )
  for artifact, sha in weights.items():
    resolved = default_registry_sha256(artifact)
    ok &= _report(
      "weights key resolves",
      resolved == sha,
      artifact if resolved == sha else f"{artifact} -> {resolved!r} != {sha!r}",
    )
  return bool(ok)


def _git_porcelain(repo: Path) -> str | None:
  """Return ``git status --porcelain`` stdout for ``repo``, or ``None`` outside git."""
  if not (repo / ".git").exists():
    return None
  git_bin = shutil.which("git") or "git"
  completed = subprocess.run(  # noqa: S603 -- fixed git binary and status args
    [git_bin, "status", "--porcelain"],
    cwd=repo,
    capture_output=True,
    text=True,
    check=False,
  )
  if completed.returncode != 0:
    return None
  return completed.stdout


def verify_ci_registry(repo: Path = REPO) -> bool:
  """Run the repo-wide CI registry suites at ``repo`` and verify tree cleanliness (#3432)."""
  logger.info("=== ci-registry preflight")
  missing = [suite for suite in CI_REGISTRY_SUITES if not (repo / suite).exists()]
  if missing:
    return _report("ci-registry paths exist", False, f"missing: {', '.join(missing)}")

  before = _git_porcelain(repo)
  uv_bin = shutil.which("uv") or "uv"
  env = dict(os.environ)
  env["JAX_PLATFORMS"] = "cpu"
  completed = subprocess.run(  # noqa: S603 -- fixed uv/pytest command and suite paths
    [uv_bin, "run", "--no-sync", "pytest", "-m", CI_REGISTRY_MARKER, *CI_REGISTRY_SUITES],
    cwd=repo,
    env=env,
    check=False,
  )
  ok = _report("ci-registry suites pass", completed.returncode == 0, f"rc={completed.returncode}")
  after = _git_porcelain(repo)
  if before is not None and after is not None:
    ok &= _report(
      "ci-registry leaves tree clean",
      before == after,
      "" if before == after else "working tree changed (check .praxia/audits.jsonl)",
    )
  return bool(ok)


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--run",
    action="append",
    default=[],
    metavar="SLUG=RUNID",
    help="override a slug's run id; repeatable. Defaults to the ledger.",
  )
  parser.add_argument(
    "--family",
    type=str,
    default=None,
    help="filter verification to a specific family shard (e.g. 'potts')",
  )
  parser.add_argument(
    "--all",
    action="store_true",
    help="evaluate all families in aggregate (default)",
  )
  parser.add_argument(
    "--with-ci-registry",
    action="store_true",
    help="also run the repo-wide CI registry preflight suites at HEAD (debt #3432)",
  )
  args = parser.parse_args(argv)
  logging.basicConfig(level=logging.INFO, format="%(message)s")

  family = None if args.all else args.family
  ledgers_dir = REPO / "tests" / "knob_gate" / LEDGERS_DIRNAME
  try:
    ids = ledger_ids(ledgers_dir, family)
    scoped = rows_for_family(load_manifest_rows(REPO / "tests" / "knob_gate" / MANIFEST_NAME), family)
  except LedgerError as exc:
    logger.info("REFUSING: %s", exc)
    return 2
  overrides: list[str] = []
  for pair in args.run:
    slug, _, rid = pair.partition("=")
    overrides.append(slug)
    ids[slug] = rid

  # Manifest slugs come from the UNFILTERED family scope, so a slug with no ledger entry is
  # counted as missing rather than dropped from the check.
  rows = sidecar_slugs(scoped)

  if family is not None:
    # An explicit --run is the operator's own instruction. A family read that does not name the
    # slug would otherwise log it as ignored and exit 0, so the override is refused instead.
    refused = sorted(slug for slug in overrides if slug not in rows)
    if refused:
      logger.info(
        "REFUSING: --run names slug(s) the %s family's manifest rows do not name: %s",
        family,
        ", ".join(refused),
      )
      return 2

  if not ids and not rows:
    logger.info("no run ids and no manifest rows: nothing to verify")
    return 2

  results = {}
  for slug in sorted(ids):
    if slug not in rows:
      if family is not None:
        # A family read sees only its own shard; an entry there for a slug the family's
        # manifest rows do not name is not this family's to grade.
        logger.info("=== %s  ignored: no %s manifest row names this slug", slug, family)
        continue
      logger.info("=== %s  SKIPPED: no manifest rows for this slug", slug)
      results[slug] = False
      continue
    results[slug] = verify(slug, ids[slug], rows[slug])
    logger.info("")

  missing = sorted(set(rows) - set(ids))
  for slug in missing:
    elsewhere = recorded_elsewhere(ledgers_dir, family, slug) if family else None
    hint = f" (recorded in ledgers/{elsewhere}, not this family's shard)" if elsewhere else ""
    logger.info("no run id yet for: %s%s", slug, hint)
  good = sorted(s for s, v in results.items() if v)
  bad = sorted(s for s, v in results.items() if not v)
  logger.info("would grade: %s", ", ".join(good) if good else "(none)")
  logger.info("would NOT grade: %s", ", ".join(bad) if bad else "(none)")

  ci_ok = True
  if args.with_ci_registry:
    logger.info("")
    ci_ok = verify_ci_registry(REPO)

  return 0 if not bad and not missing and ci_ok else 1


if __name__ == "__main__":
  raise SystemExit(main())
