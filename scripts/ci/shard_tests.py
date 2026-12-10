"""Split test files into balanced, deterministic shards for the CI matrix.

Uses Longest Processing Time (LPT) scheduling onto the lightest shard. Every test file
lands in exactly one shard, so the shards together run the same set as one full-suite run.

Weights come from a committed per-file duration map (``scripts/ci/test_durations.json``)
seeded from pytest JUnit XML timings, falling back to median known duration for newly
added files and to file size (``st_size``) when no duration map applies.

Discovery uses the same name rule as ``scripts/ci/select_affected_tests.is_test_file``
(``test_*.py`` and ``*_test.py``). ``tests/ci/test_shard_tests.py`` asserts the two agree on this repo.

Exit codes: 0 when the shard was written, including an empty shard (its file is empty and CI skips
pytest). 2 when no test files are discovered at all, so a wrong ``--root`` fails loudly. A relative
``--root`` resolves against the repository root, not the current directory.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import statistics
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DURATIONS_PATH = Path(__file__).with_name("test_durations.json")
_EXIT_NO_FILES = 2
_MIN_FILE_WEIGHT = 0.01
_MIN_UNKNOWN_WEIGHT = 0.5

log = logging.getLogger("shard_tests")


def discover(root: Path) -> list[Path]:
  """Return every pytest-collectable test module under ``root``, sorted."""
  found = set(root.rglob("test_*.py")) | set(root.rglob("*_test.py"))
  return sorted(p for p in found if "__pycache__" not in p.parts)


def load_durations(path: Path) -> dict[str, float]:
  """Load a repo-relative POSIX test path -> duration (seconds) JSON mapping."""
  if not path.is_file():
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


def _rel_posix(path: Path, repo_root: Path) -> str:
  resolved_path = path.resolve()
  resolved_root = repo_root.resolve()
  if resolved_path.is_relative_to(resolved_root):
    return resolved_path.relative_to(resolved_root).as_posix()
  return path.as_posix().lstrip("./")


def _build_weights(
  files: Sequence[Path],
  durations: Mapping[str, float] | None,
  repo_root: Path,
) -> dict[Path, float]:
  if durations:
    rel_map = {p: _rel_posix(p, repo_root) for p in files}
    matched = [durations[rel] for rel in rel_map.values() if rel in durations]
    if matched:
      unknown_weight = max(_MIN_UNKNOWN_WEIGHT, float(statistics.median(matched)))
      return {
        p: max(_MIN_FILE_WEIGHT, float(durations[rel])) if rel in durations else unknown_weight
        for p, rel in rel_map.items()
      }
  return {p: float(p.stat().st_size) for p in files}


def shard(
  files: list[Path],
  total: int,
  *,
  durations: Mapping[str, float] | None = None,
  repo_root: Path | None = None,
) -> list[list[Path]]:
  """Assign ``files`` to ``total`` shards, heaviest file first onto the lightest shard."""
  if total < 1:
    raise ValueError("total shards must be >= 1")
  root = repo_root if repo_root is not None else _REPO_ROOT
  weights = _build_weights(files, durations, root)
  shards: list[list[Path]] = [[] for _ in range(total)]
  loads = [0.0] * total
  for path in sorted(files, key=lambda p: (-weights[p], str(p))):
    i = min(range(total), key=lambda k: (loads[k], k))
    shards[i].append(path)
    loads[i] += weights[path]
  return [sorted(s) for s in shards]


def _build_classname_index(repo_root: Path) -> dict[str, str]:
  """Map dotted pytest module names to repo-relative POSIX test paths."""
  tests_root = repo_root / "tests"
  if not tests_root.is_dir():
    return {}
  index: dict[str, str] = {}
  for path in discover(tests_root):
    rel = path.relative_to(repo_root).as_posix()
    dotted_full = rel.removesuffix(".py").replace("/", ".")
    index[dotted_full] = rel
    if dotted_full.startswith("tests."):
      short = dotted_full.removeprefix("tests.")
      index.setdefault(short, rel)
  return index


def _resolve_classname(classname: str, index: Mapping[str, str]) -> str | None:
  parts = [part for part in classname.strip().split(".") if part]
  for length in range(len(parts), 0, -1):
    candidate = ".".join(parts[:length])
    if candidate in index:
      return index[candidate]
  return None


def parse_junit_durations(
  junit_paths: Sequence[Path],
  repo_root: Path = _REPO_ROOT,
) -> dict[str, float]:
  """Aggregate per-test-file execution seconds from one or more pytest JUnit XML files."""
  index = _build_classname_index(repo_root)
  totals: dict[str, float] = {}
  for xml_path in junit_paths:
    tree = ET.parse(xml_path)  # noqa: S314
    for tc in tree.getroot().iter("testcase"):
      classname = tc.attrib.get("classname", "")
      rel = _resolve_classname(classname, index)
      if rel is None:
        continue
      try:
        sec = max(0.0, float(tc.attrib.get("time", "0")))
      except ValueError:
        sec = 0.0
      totals[rel] = totals.get(rel, 0.0) + sec
  return {k: round(v, 2) for k, v in sorted(totals.items())}


def merge_durations(
  existing: Mapping[str, float],
  measured: Mapping[str, float],
  *,
  valid_files: Iterable[str] | None = None,
) -> dict[str, float]:
  """Merge newly measured per-file durations into an existing duration map."""
  merged = dict(existing)
  merged.update(measured)
  if valid_files is not None:
    keep = set(valid_files)
    merged = {k: v for k, v in merged.items() if k in keep}
  return {k: round(float(v), 2) for k, v in sorted(merged.items())}


def _load_targets_file(targets_file: Path, root: Path, repo_root: Path) -> list[Path]:
  lines = [
    line.strip() for line in targets_file.read_text(encoding="utf-8").splitlines() if line.strip()
  ]
  if not lines:
    return []
  if lines == ["."]:
    return discover(root)
  paths: list[Path] = []
  seen: set[Path] = set()
  for raw in lines:
    candidate = Path(raw)
    resolved = candidate if candidate.is_absolute() else (repo_root / candidate)
    if resolved.is_dir():
      for child in discover(resolved):
        if child not in seen:
          seen.add(child)
          paths.append(child)
    elif resolved.is_file() and resolved not in seen:
      seen.add(resolved)
      paths.append(resolved)
  return sorted(paths)


def main(argv: list[str] | None = None) -> int:
  logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
  parser = argparse.ArgumentParser(
    description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  parser.add_argument("--index", type=int, help="0-based shard index")
  parser.add_argument("--total", type=int, help="number of shards")
  parser.add_argument(
    "--root",
    type=Path,
    default=Path("tests"),
    help="directory to scan; a relative path resolves against the repository root",
  )
  parser.add_argument(
    "--targets-file",
    type=Path,
    help="optional file containing newline-separated test paths to shard instead of scanning --root",
  )
  parser.add_argument(
    "--durations",
    type=Path,
    default=None,
    help="path to JSON per-file durations map (defaults to scripts/ci/test_durations.json if present)",
  )
  parser.add_argument(
    "--no-durations",
    action="store_true",
    help="ignore committed durations file and fall back to file size weights",
  )
  parser.add_argument("--write-pytest-args", type=Path, help="file to write one path per line")
  parser.add_argument(
    "--seed-from-junit",
    type=Path,
    nargs="+",
    help="parse pytest JUnit XML report(s) and update --durations (or default test_durations.json)",
  )
  args = parser.parse_args(argv)

  root = args.root if args.root.is_absolute() else _REPO_ROOT / args.root

  if args.seed_from_junit:
    out_path = args.durations if args.durations is not None else DEFAULT_DURATIONS_PATH
    existing = load_durations(out_path)
    measured = parse_junit_durations(args.seed_from_junit, repo_root=_REPO_ROOT)
    valid = [p.relative_to(_REPO_ROOT).as_posix() for p in discover(_REPO_ROOT / "tests")]
    merged = merge_durations(existing, measured, valid_files=valid)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log.info(
      "wrote %d file durations (%d updated from JUnit) to %s",
      len(merged),
      len(measured),
      out_path,
    )
    return 0

  if args.index is None or args.total is None or args.write_pytest_args is None:
    parser.error(
      "--index, --total, and --write-pytest-args are required unless --seed-from-junit is set",
    )
  if not 0 <= args.index < args.total:
    parser.error("--index must satisfy 0 <= index < total")

  if args.targets_file is not None:
    discovered = _load_targets_file(args.targets_file, root, _REPO_ROOT)
  else:
    discovered = discover(root)

  if not discovered:
    log.error("no test files discovered under %s; refusing to write an empty plan", root)
    return _EXIT_NO_FILES

  durations: dict[str, float] | None = None
  if not args.no_durations:
    dur_path = args.durations if args.durations is not None else DEFAULT_DURATIONS_PATH
    if dur_path.is_file():
      durations = load_durations(dur_path)

  selected = shard(discovered, args.total, durations=durations, repo_root=_REPO_ROOT)[args.index]
  args.write_pytest_args.write_text("".join(f"{p}\n" for p in selected), encoding="utf-8")
  if not selected:
    log.info(
      "shard %d/%d is empty (%d files discovered); nothing to run",
      args.index,
      args.total,
      len(discovered),
    )
    return 0
  weights = _build_weights(selected, durations, _REPO_ROOT)
  mode_label = "durations" if durations else "file-size"
  log.info(
    "shard %d/%d: %d of %d files (weight=%.1f via %s)",
    args.index,
    args.total,
    len(selected),
    len(discovered),
    sum(weights.values()),
    mode_label,
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
