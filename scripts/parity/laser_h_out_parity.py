"""Graded LASEr backbone-H and titratable-H parity (do not run from the fixer).

Reads the sealed ``laser_h_out/h_out_{f32,f64}.npz`` dumps. Pass requires Tier K
f32 and f64, Tier P, the writer check, the synthetic rows, and coverage of the
pinned checkpoints, fixtures and synthetic rows, and requires every negative
control to fail. Tolerances are the pre-registered values in
``laser_h_out_parity.bth.toml`` and are not revised after measurement.

A missing ``$BTH_RESULTS_PATH`` is fatal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

_TESTS = str(Path(__file__).resolve().parents[2] / "tests")
if _TESTS not in sys.path:
  sys.path.insert(0, _TESTS)

import numpy as np
from port.reference.laser_h_out.algo import expected_writer_names, near_miss

from aminx.families.laser_mpnn.featurize import (
  LASER_ALPHABET,
  build_rotamers,
  featurize,
)
from aminx.families.laser_mpnn.hydrogens_out import cleanup_titratable, impute_backbone_nh
from aminx.families.laser_mpnn.pdb_sink import build_full_protein

# Fixed a priori. See the sidecar. Not revisable after a measurement.
_K_ATOL = {"f32": 5e-5, "f64": 1e-9}
_P_ATOL = 1e-4
_PDB_ATOL = 5e-4
_CASES = ("cys_2.0", "cys_2.5", "cys_3.0", "cys_self", "cys_many", "his")
_SYNTHETIC_FIELDS = ("fa_pre", "fa_post", "sequence", "batch_indices")
_FIXTURE_FIELDS = (
  "fa_pre",
  "phi",
  "sequence",
  "batch_indices",
  "nh",
  "fa_post",
  "writer_names",
  "writer_coords",
  "writer_counts",
)
# Same three ids ``dump_laser_oracles.CHECKPOINTS`` writes into the npz.
_PINNED_CHECKPOINTS = (
  "nothing_heldout",
  "noise_ligandmpnn_split",
  "soluble_65000",
)
_HIS = LASER_ALPHABET.index("H")
_N_CONTROLS = 3

logger = logging.getLogger("laser_h_out_parity")


def _repo() -> Path:
  return Path(__file__).resolve().parents[2]


def _oracle_root() -> Path:
  raw = os.environ.get(
    "AMINX_LASER_ORACLE_DIR",
    "~/projects/aminx-oracles/dumps/b3_laser_owned",
  )
  return Path(raw).expanduser()


def _results_path() -> Path:
  env = os.environ.get("BTH_RESULTS_PATH")
  if not env:
    msg = "laser_h_out_parity requires $BTH_RESULTS_PATH"
    raise SystemExit(msg)
  return Path(env)


def _sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


def _dtype(precision: str) -> type[np.floating]:
  if precision == "f64":
    return np.float64
  return np.float32


def _load(root: Path, precision: str) -> np.lib.npyio.NpzFile:
  relative = f"laser_h_out/h_out_{precision}.npz"
  path = root / relative
  if not path.is_file():
    msg = f"oracle dump absent: {path}"
    raise FileNotFoundError(msg)
  manifest = root / "oracle_manifest.toml"
  expected = None
  if manifest.is_file():
    document = tomllib.loads(manifest.read_text(encoding="utf-8"))
    for row in document.get("dump", []):
      if isinstance(row, dict) and str(row.get("path", "")).replace("\\", "/") == relative:
        expected = row.get("sha256")
  if expected is None:
    msg = f"no sha256 entry for {relative}"
    raise RuntimeError(msg)
  actual = _sha256(path)
  if actual != expected:
    msg = f"sealed npz hash mismatch: {actual} != {expected}"
    raise RuntimeError(msg)
  return np.load(path)


def _require(data: np.lib.npyio.NpzFile, key: str) -> np.ndarray:
  if key not in data.files:
    msg = f"laser_h_out dump is missing {key}"
    raise RuntimeError(msg)
  return np.asarray(data[key])


def _match_width(got: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  if got.shape == ref.shape:
    return got, ref
  if (
    got.ndim == 3
    and ref.ndim == 3
    and got.shape[0] == ref.shape[0]
    and got.shape[2] == ref.shape[2]
  ):
    if got.shape[1] == ref.shape[1] + 1 and not bool(np.isfinite(got[:, -1]).any()):
      return got[:, :-1], ref
    if ref.shape[1] == got.shape[1] + 1 and not bool(np.isfinite(ref[:, -1]).any()):
      return got, ref[:, :-1]
  return got, ref


def _worst(got: np.ndarray, ref: np.ndarray, *, atol: float, rtol: float) -> tuple[bool, float]:
  """NaN masks must match. Returns whether the finite values are inside the band, and the max abs error."""
  got, ref = _match_width(np.asarray(got), np.asarray(ref))
  if got.shape != ref.shape or not np.array_equal(np.isnan(got), np.isnan(ref)):
    return False, 1.0
  present = ~np.isnan(ref)
  if not bool(np.any(present)):
    return True, 0.0
  delta = np.abs(got[present].astype(np.float64) - ref[present].astype(np.float64))
  worst = float(np.max(delta)) if delta.size else 0.0
  limit = atol + rtol * np.abs(ref[present].astype(np.float64))
  return bool(np.all(delta <= limit)), worst


def _kernel(
  fa: np.ndarray,
  phi: np.ndarray,
  sequence: np.ndarray,
  batch: np.ndarray,
  precision: str,
) -> tuple[np.ndarray, np.ndarray]:
  dtype = _dtype(precision)
  nh = impute_backbone_nh(fa, sequence, phi, dtype=dtype)
  post = cleanup_titratable(fa, sequence, batch)
  return np.asarray(nh), np.asarray(post)


def _finite_error(got: np.ndarray, ref: np.ndarray) -> float:
  present = np.isfinite(np.asarray(ref)).all(axis=-1)
  if not bool(np.any(present)):
    return 0.0
  return float(
    np.max(
      np.abs(
        np.asarray(got)[present].astype(np.float64) - np.asarray(ref)[present].astype(np.float64)
      )
    )
  )


def _fixture_path(name: str) -> Path:
  if name == "4jnj-1_prot":
    root = Path(os.environ.get("AMINX_LASER_ROOT", "~/repos/LASErMPNN")).expanduser()
    return root / "example_pdbs" / "4jnj-1_prot.pdb"
  return _repo() / "tests" / "fixtures" / "laser" / f"{name}.pdb"


def _names(values: np.ndarray) -> list[str]:
  return [str(item) for item in np.asarray(values).tolist()]


def _tier_k(data: np.lib.npyio.NpzFile, precision: str) -> tuple[bool, float]:
  ok = True
  worst = 0.0
  atol = _K_ATOL[precision]
  for checkpoint in _names(data["checkpoint_ids"]):
    for fixture in _names(data["fixture_names"]):
      prefix = f"{checkpoint}__{fixture}__"
      nh, post = _kernel(
        _require(data, prefix + "fa_pre"),
        _require(data, prefix + "phi"),
        _require(data, prefix + "sequence").astype(np.int64, copy=False),
        _require(data, prefix + "batch_indices").astype(np.int64, copy=False),
        precision,
      )
      for label, got, ref in (
        ("nh", nh, _require(data, prefix + "nh")),
        ("fa_post", post, _require(data, prefix + "fa_post")),
      ):
        passed, err = _worst(got, ref, atol=atol, rtol=0.0)
        worst = max(worst, err)
        if not passed:
          ok = False
          logger.info("Tier K %s %s%s missed, max abs %s", precision, prefix, label, err)
  return ok, worst


def _tier_p(data: np.lib.npyio.NpzFile, precision: str) -> tuple[bool, float]:
  ok = True
  worst = 0.0
  dtype = _dtype(precision)
  for checkpoint in _names(data["checkpoint_ids"]):
    for fixture in _names(data["fixture_names"]):
      prefix = f"{checkpoint}__{fixture}__"
      path = _fixture_path(fixture)
      features = featurize(path, dtype=dtype)
      sequence = np.asarray(features.sequence_indices, dtype=np.int64)
      coords = build_rotamers(
        np.asarray(features.backbone_coords),
        np.asarray(features.chi_angles),
        sequence,
        dtype,
        add_nonrotatable_hydrogens=True,
      )
      nh, post = _kernel(
        np.asarray(coords),
        np.asarray(features.phi_psi_angles[:, :1]),
        sequence,
        np.asarray(features.batch_indices, dtype=np.int64),
        precision,
      )
      for got, ref in (
        (nh, _require(data, prefix + "nh")),
        (post, _require(data, prefix + "fa_post")),
      ):
        passed, err = _worst(got, ref, atol=_P_ATOL, rtol=0.0)
        worst = max(worst, err)
        if not passed:
          ok = False
          logger.info("Tier P %s %s missed, max abs %s", precision, prefix, err)
  return ok, worst


def _writer_groups(protein: object) -> list[tuple[list[str], np.ndarray]]:
  names = [str(name) for name in protein.atom_names]  # type: ignore[attr-defined]
  coords = np.asarray(protein.full_coordinates, dtype=np.float64)  # type: ignore[attr-defined]
  hetero = np.asarray(protein.hetero, dtype=bool)  # type: ignore[attr-defined]
  chains = [str(chain) for chain in protein.atom_chain_ids]  # type: ignore[attr-defined]
  resnums = np.asarray(protein.atom_res_index)  # type: ignore[attr-defined]
  icodes = [str(code) for code in protein.insertion_codes]  # type: ignore[attr-defined]
  groups: list[tuple[list[str], list[np.ndarray]]] = []
  current: tuple[str, int, str] | None = None
  for index, name in enumerate(names):
    if hetero[index]:
      continue
    key = (chains[index], int(resnums[index]), icodes[index])
    if key != current:
      groups.append(([], []))
      current = key
    groups[-1][0].append(name)
    groups[-1][1].append(coords[index])
  packed: list[tuple[list[str], np.ndarray]] = []
  for row_names, row_coords in groups:
    stacked = np.stack(row_coords) if row_coords else np.zeros((0, 3), dtype=np.float64)
    packed.append((row_names, stacked))
  return packed


def _writer(data: np.lib.npyio.NpzFile) -> tuple[bool, int]:
  ok = True
  n_remapped = 0
  for checkpoint in _names(data["checkpoint_ids"]):
    for fixture in _names(data["fixture_names"]):
      prefix = f"{checkpoint}__{fixture}__"
      features = featurize(_fixture_path(fixture))
      sequence = _require(data, prefix + "sequence").astype(np.int64, copy=False)
      phi = _require(data, prefix + "phi").reshape(-1)
      angles = np.zeros((sequence.shape[0], 2), dtype=np.float64)
      angles[:, 0] = phi
      features = replace(features, phi_psi_angles=angles)
      protein = build_full_protein(
        features,
        sequence,
        _require(data, prefix + "fa_pre"),
        np.ones(sequence.shape[0], dtype=np.float32),
      )
      built = _writer_groups(protein)
      dumped_names = _require(data, prefix + "writer_names")
      dumped_coords = _require(data, prefix + "writer_coords")
      counts = _require(data, prefix + "writer_counts").astype(np.int64, copy=False)
      dumped = [
        (
          [str(name) for name in dumped_names[index, : int(counts[index])]],
          dumped_coords[index, : int(counts[index])],
        )
        for index in range(int(counts.shape[0]))
        if int(counts[index])
      ]
      present = [index for index in range(int(counts.shape[0])) if int(counts[index])]
      if len(built) != len(dumped) or len(present) != len(dumped):
        ok = False
        logger.info("writer %s group count %s vs %s", prefix, len(built), len(dumped))
        continue
      if sequence.shape[0] != counts.shape[0]:
        ok = False
        logger.info(
          "writer %s sequence length %s != writer rows %s",
          prefix,
          sequence.shape[0],
          counts.shape[0],
        )
        continue
      for seq_i, ((got_names, got_coords), (ref_names, ref_coords)) in zip(
        present,
        zip(built, dumped, strict=True),
        strict=True,
      ):
        expected, remapped = expected_writer_names(ref_names, int(sequence[seq_i]))
        n_remapped += int(remapped)
        passed, _err = _worst(got_coords, ref_coords, atol=_PDB_ATOL, rtol=0.0)
        if got_names != expected or not passed:
          ok = False
          logger.info("writer %s names or coordinates missed", prefix)
  return ok, n_remapped


def _synthetic(data: np.lib.npyio.NpzFile) -> bool:
  cases = tuple(_names(_require(data, "synthetic_cases")))
  if cases != _CASES:
    logger.info("synthetic case list %s", cases)
    return False
  ok = True
  for case in _CASES:
    prefix = f"synthetic__{case}__"
    post = cleanup_titratable(
      _require(data, prefix + "fa_pre"),
      _require(data, prefix + "sequence").astype(np.int64, copy=False),
      _require(data, prefix + "batch_indices").astype(np.int64, copy=False),
    )
    passed, err = _worst(post, _require(data, prefix + "fa_post"), atol=0.0, rtol=0.0)
    if not passed or err != 0.0:
      ok = False
      logger.info("synthetic %s missed, max abs %s", case, err)
  return ok


def _expected_fixtures() -> list[str]:
  """``fixtures_manifest`` ordered_ids plus ``4jnj-1_prot``, the dump's fixture list."""
  path = _repo() / "tests" / "fixtures" / "laser" / "fixtures_manifest.toml"
  ordered = tomllib.loads(path.read_text(encoding="utf-8"))["ordered_ids"]
  return [str(item) for item in ordered] + ["4jnj-1_prot"]


def _has(data: np.lib.npyio.NpzFile, key: str) -> bool:
  return key in data.files


def _coverage_gap(data: np.lib.npyio.NpzFile, fixtures: list[str]) -> str | None:
  gap: str | None = None
  if not _has(data, "checkpoint_ids") or not _has(data, "fixture_names"):
    gap = "missing checkpoint_ids or fixture_names"
  elif _names(data["checkpoint_ids"]) != list(_PINNED_CHECKPOINTS):
    gap = f"checkpoint ids {_names(data['checkpoint_ids'])}"
  elif _names(data["fixture_names"]) != fixtures:
    gap = f"fixture names {_names(data['fixture_names'])}"
  elif not _has(data, "synthetic_cases") or tuple(_names(data["synthetic_cases"])) != _CASES:
    gap = "synthetic case list"
  if gap is not None:
    return gap
  for case in _CASES:
    for field in _SYNTHETIC_FIELDS:
      if not _has(data, f"synthetic__{case}__{field}"):
        return f"missing synthetic row {case} {field}"
  for checkpoint in _PINNED_CHECKPOINTS:
    for fixture in fixtures:
      for field in _FIXTURE_FIELDS:
        if not _has(data, f"{checkpoint}__{fixture}__{field}"):
          return f"missing {checkpoint} {fixture} {field}"
  return None


def _coverage_one(data: np.lib.npyio.NpzFile, fixtures: list[str]) -> bool:
  gap = _coverage_gap(data, fixtures)
  if gap is not None:
    logger.info("%s", gap)
    return False
  return True


def _coverage(f32: np.lib.npyio.NpzFile, f64: np.lib.npyio.NpzFile) -> bool:
  fixtures = _expected_fixtures()
  return _coverage_one(f32, fixtures) and _coverage_one(f64, fixtures)


def _without_cleanup(fa: np.ndarray) -> np.ndarray:
  """Aminx pass-through: coordinates that never go through ``cleanup_titratable``."""
  return np.array(fa, copy=True)


def _nan_mask_differs(got: np.ndarray, ref: np.ndarray) -> bool:
  got, ref = _match_width(np.asarray(got), np.asarray(ref))
  if got.shape != ref.shape:
    return True
  return not np.array_equal(np.isnan(got), np.isnan(ref))


def _cleanup_control_failed(data: np.lib.npyio.NpzFile) -> bool:
  """Uncleaned aminx coordinates disagree with ``fa_post`` on the pinned rows.

  Real histidine rows are rebuilt with ``build_rotamers`` and are not cleaned.
  The synthetic Cys 2.0 A row is the stored input, passed through the same way.
  """
  cys_passed = _without_cleanup(_require(data, "synthetic__cys_2.0__fa_pre"))
  cys_failed = _nan_mask_differs(cys_passed, _require(data, "synthetic__cys_2.0__fa_post"))
  saw_his = False
  every_his = True
  for checkpoint in _names(data["checkpoint_ids"]):
    for fixture in _names(data["fixture_names"]):
      prefix = f"{checkpoint}__{fixture}__"
      sequence = _require(data, prefix + "sequence").astype(np.int64, copy=False)
      his = np.flatnonzero(sequence == _HIS)
      if his.size == 0:
        continue
      features = featurize(_fixture_path(fixture), dtype=np.float32)
      built = build_rotamers(
        np.asarray(features.backbone_coords),
        np.asarray(features.chi_angles),
        np.asarray(features.sequence_indices, dtype=np.int64),
        np.float32,
        add_nonrotatable_hydrogens=True,
      )
      passed = _without_cleanup(built)
      post = _require(data, prefix + "fa_post")
      if passed.shape[0] != post.shape[0] or passed.shape[0] != sequence.shape[0]:
        logger.info("cleanup control length mismatch at %s", prefix)
        return False
      for index in his:
        saw_his = True
        row = int(index)
        if not _nan_mask_differs(passed[row : row + 1], post[row : row + 1]):
          every_his = False
          logger.info("cleanup control His row %s of %s matched fa_post", row, prefix)
  his_failed = saw_his and every_his
  logger.info("cleanup control cys_2.0=%s his_rows=%s", cys_failed, his_failed)
  return cys_failed and his_failed


def _controls(data: np.lib.npyio.NpzFile) -> int:
  """How many negative controls fail, which is what a pass requires of all of them."""
  worst_bond = 0.0
  worst_dihedral = 0.0
  saw_finite = False
  for checkpoint in _names(data["checkpoint_ids"]):
    for fixture in _names(data["fixture_names"]):
      prefix = f"{checkpoint}__{fixture}__"
      reference = _require(data, prefix + "nh")
      if bool(np.isfinite(reference).any()):
        saw_finite = True
      fa = _require(data, prefix + "fa_pre")
      phi = _require(data, prefix + "phi")
      worst_bond = max(
        worst_bond,
        _finite_error(near_miss(fa, phi, bond=1.001, plus_180=True), reference),
      )
      worst_dihedral = max(
        worst_dihedral,
        _finite_error(near_miss(fa, phi, bond=1.0, plus_180=False), reference),
      )
  bond_failed = saw_finite and worst_bond > _K_ATOL["f32"]
  dihedral_failed = saw_finite and worst_dihedral > _K_ATOL["f32"]
  cleanup_failed = _cleanup_control_failed(data)
  logger.info(
    "controls bond=%s (%s) dihedral=%s (%s) cleanup=%s",
    bond_failed,
    worst_bond,
    dihedral_failed,
    worst_dihedral,
    cleanup_failed,
  )
  return int(bond_failed) + int(dihedral_failed) + int(cleanup_failed)


def _fail_payload() -> dict[str, object]:
  return {
    "clean": "fail",
    "tier_k_f32": 1.0,
    "tier_k_f64": 1.0,
    "tier_p": 1.0,
    "writer": "fail",
    "synthetic": "fail",
    "n_controls": _N_CONTROLS,
    "n_controls_failed": 0,
    "coverage_ok": False,
    "n_x_residues_remapped": 0,
  }


def _evaluate(root: Path) -> dict[str, object]:
  f32 = _load(root, "f32")
  f64 = _load(root, "f64")
  try:
    coverage_ok = _coverage(f32, f64)
    if not coverage_ok:
      logger.info("h_out coverage mismatch")
      return _fail_payload()
    k32_ok, k32 = _tier_k(f32, "f32")
    k64_ok, k64 = _tier_k(f64, "f64")
    p32_ok, p32 = _tier_p(f32, "f32")
    p64_ok, p64 = _tier_p(f64, "f64")
    writer_ok, n_x_residues_remapped = _writer(f32)
    synthetic_ok = _synthetic(f32) and _synthetic(f64)
    failed = _controls(f32)
  finally:
    f32.close()
    f64.close()
  clean = (
    "pass" if k32_ok and k64_ok and p32_ok and p64_ok and writer_ok and synthetic_ok else "fail"
  )
  return {
    "clean": clean,
    "tier_k_f32": k32,
    "tier_k_f64": k64,
    "tier_p": max(p32, p64),
    "writer": "pass" if writer_ok else "fail",
    "synthetic": "pass" if synthetic_ok else "fail",
    "n_controls": _N_CONTROLS,
    "n_controls_failed": failed,
    "coverage_ok": True,
    "n_x_residues_remapped": n_x_residues_remapped,
  }


def main(argv: list[str] | None = None) -> None:
  logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--oracle-dir", type=Path, default=None)
  args = parser.parse_args(argv)
  path = _results_path()
  root = args.oracle_dir if args.oracle_dir is not None else _oracle_root()
  try:
    payload = _evaluate(root)
  except (FileNotFoundError, RuntimeError) as exc:
    logger.info("%s", exc)
    payload = _fail_payload()
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
  logger.info("wrote %s clean=%s", path, payload["clean"])


if __name__ == "__main__":
  main()
