"""Decide how the unit-test matrix is split for one CI run.

Run by the `select` job in .github/workflows/ci.yml. Standard library only, so it runs before any
`uv sync`. It reads the selector's `--json` output on pull requests and nothing on pushes.

Modes:
- push-full: a push to main (or scheduled run). Every shard runs the full suite
  (scripts/ci/shard_tests.py).
- pr-full: a pull request whose diff selection covers at least `threshold` of the test files, or
  where the selector fell back to the full suite (mode "full", or no test files known). Every shard
  runs the full suite, without coverage.
- pr-selected: a pull request with a bounded selection (< `threshold`). Runs the selected test
  files across 1..full_shard_count shards sized to `--target-shard-seconds` and/or
  `--max-files-per-shard`, avoiding the single-VM cliff on medium selections.

Outputs, written to `--github-output` when given (otherwise printed):
- mode: one of the three modes above.
- shards: JSON array of shard indices, e.g. [0,1,2,3] or [0].
- shard_total: len(shards). Every shard passes this as `--total` to the sharder,
  and it is also the number of matrix legs. The aggregate job checks the two agree.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import statistics
import sys
from collections.abc import Mapping
from pathlib import Path

log = logging.getLogger("choose_shards")

MODE_PUSH_FULL = "push-full"
MODE_PR_FULL = "pr-full"
MODE_PR_SELECTED = "pr-selected"


def _load_durations(path: Path | None) -> dict[str, float]:
  if path is None or not path.is_file():
    return {}
  raw = json.loads(path.read_text(encoding="utf-8"))
  if not isinstance(raw, dict):
    raise TypeError(f"durations file {path} must contain a JSON object")
  out: dict[str, float] = {}
  for key, val in raw.items():
    if not isinstance(key, str) or isinstance(val, bool) or not isinstance(val, (int, float)):
      raise TypeError(f"invalid duration entry {key!r}: {val!r} in {path}")
    fval = float(val)
    if not math.isfinite(fval) or fval < 0:
      raise ValueError(f"negative or non-finite duration for {key!r}: {val!r} in {path}")
    out[key] = fval
  return out


def _estimate_selected_seconds(
  selected_tests: list[str],
  durations: Mapping[str, float],
) -> float:
  if not selected_tests or not durations:
    return 0.0
  known_values = list(durations.values())
  fallback = max(0.5, float(statistics.median(known_values))) if known_values else 1.0
  total = 0.0
  for test_path in selected_tests:
    norm = test_path.strip().removeprefix("./")
    total += durations.get(norm, fallback)
  return total


def choose(
  event: str,
  selector: dict | None,
  full_shard_count: int,
  threshold: float,
  *,
  durations: Mapping[str, float] | None = None,
  target_shard_seconds: float | None = None,
  max_files_per_shard: int | None = None,
) -> tuple[str, list[int]]:
  """Return ``(mode, shard_indices)`` for one run.

  ``selector`` is the parsed `select_affected_tests.py --json` payload. It is required for
  pull requests and ignored for pushes. ``threshold`` is the fraction of test files at or above
  which a pull request runs the full suite as shards.
  """
  if full_shard_count < 1:
    raise ValueError("full_shard_count must be >= 1")
  if not 0 < threshold <= 1:
    raise ValueError(f"threshold must satisfy 0 < threshold <= 1, got {threshold}")
  if target_shard_seconds is not None and target_shard_seconds <= 0:
    raise ValueError(f"target_shard_seconds must be > 0, got {target_shard_seconds}")
  if max_files_per_shard is not None and max_files_per_shard < 1:
    raise ValueError(f"max_files_per_shard must be >= 1, got {max_files_per_shard}")
  full = list(range(full_shard_count))
  if event != "pull_request":
    return MODE_PUSH_FULL, full
  if selector is None:
    raise ValueError("a pull_request run needs the selector JSON")
  try:
    mode = selector["mode"]
    selected_tests = list(selector["selected_tests"])
    selected = len(selected_tests)
    total = int(selector["total_tests"])
  except (KeyError, TypeError) as exc:
    raise ValueError(f"selector JSON is missing a required field: {exc}") from exc
  if mode == "full" or total == 0:
    log.info("selector mode=%s total=%d: full suite as %d shards", mode, total, full_shard_count)
    return MODE_PR_FULL, full
  fraction = selected / total
  if fraction >= threshold:
    log.info(
      "selected %d of %d files (%.1f%% >= %.1f%%): full suite as %d shards",
      selected,
      total,
      100 * fraction,
      100 * threshold,
      full_shard_count,
    )
    return MODE_PR_FULL, full

  shards_needed = 1
  est_seconds = 0.0
  if target_shard_seconds is not None and durations and selected > 0:
    est_seconds = _estimate_selected_seconds(selected_tests, durations)
    shards_needed = max(shards_needed, math.ceil(est_seconds / target_shard_seconds))
  if max_files_per_shard is not None and selected > 0:
    shards_needed = max(shards_needed, math.ceil(selected / max_files_per_shard))
  shard_count = min(full_shard_count, max(1, selected), max(1, shards_needed))
  log.info(
    "selected %d of %d files (%.1f%% < %.1f%%, est=%.1fs): %d selected shard(s)",
    selected,
    total,
    100 * fraction,
    100 * threshold,
    est_seconds,
    shard_count,
  )
  return MODE_PR_SELECTED, list(range(shard_count))


def main(argv: list[str] | None = None) -> int:
  logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
  parser = argparse.ArgumentParser(
    description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  parser.add_argument("--event", default=os.environ.get("GITHUB_EVENT_NAME", "push"))
  parser.add_argument("--selector-json", type=Path, help="selector --json output (pull requests)")
  parser.add_argument("--full-shard-count", type=int, required=True)
  parser.add_argument("--threshold", type=float, default=0.5)
  parser.add_argument(
    "--durations",
    type=Path,
    default=None,
    help="optional JSON map of test path -> seconds for pr-selected shard sizing",
  )
  parser.add_argument(
    "--target-shard-seconds",
    type=float,
    default=None,
    help="target runtime seconds per shard in pr-selected mode",
  )
  parser.add_argument(
    "--max-files-per-shard",
    type=int,
    default=None,
    help="maximum test files per shard in pr-selected mode",
  )
  parser.add_argument("--github-output", type=Path, help="append key=value lines here")
  args = parser.parse_args(argv)

  selector = None
  if args.selector_json is not None:
    selector = json.loads(args.selector_json.read_text(encoding="utf-8"))
  durations = _load_durations(args.durations)
  mode, shards = choose(
    args.event,
    selector,
    args.full_shard_count,
    args.threshold,
    durations=durations or None,
    target_shard_seconds=args.target_shard_seconds,
    max_files_per_shard=args.max_files_per_shard,
  )
  lines = [f"mode={mode}", f"shards={json.dumps(shards)}", f"shard_total={len(shards)}"]
  text = "\n".join(lines) + "\n"
  if args.github_output is not None:
    with args.github_output.open("a", encoding="utf-8") as fh:
      fh.write(text)
  else:
    sys.stdout.write(text)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
