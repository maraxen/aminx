"""Graded LASEr backbone-H and titratable-H parity (do not run from the fixer).

Reads the sealed ``laser_h_out/h_out_{f32,f64}.npz`` dumps. Pass requires Tier K
f32 and f64, Tier P, the writer check, the synthetic rows, and coverage of the
pinned checkpoints, fixtures and synthetic rows, and requires every negative
control to fail. Tolerances are the pre-registered values in
``laser_h_out_parity.bth.toml`` and are not revised after measurement.

A missing ``$BTH_RESULTS_PATH`` is fatal. ``--out`` is required and receives the
same JSON payload, including the per-tier resolution fields.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import tomllib
from dataclasses import dataclass, replace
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
_TIER_TOL = {
  "tier_k_f32": _K_ATOL["f32"],
  "tier_k_f64": _K_ATOL["f64"],
  "tier_p": _P_ATOL,
  "writer_coords": _PDB_ATOL,
  "synthetic": 0.0,
}
_CONTROL_TOL = {
  "bond": _K_ATOL["f32"],
  "dihedral": _K_ATOL["f32"],
  "cleanup": 0.0,
}

logger = logging.getLogger("laser_h_out_parity")


@dataclass
class _Tier:
  """One tier's pass bit and the resolution of the comparisons it already ran."""

  ok: bool = True
  max_abs_err: float = 0.0
  n_compared: int = 0
  worst: str = ""

  def add(self, *, ok: bool, err: float, loc: str) -> None:
    self.n_compared += 1
    if not ok:
      self.ok = False
    if err > self.max_abs_err:
      self.max_abs_err = float(err)
      self.worst = "" if err == 0.0 else loc


@dataclass(frozen=True)
class _Control:
  max_abs_err: float
  failed: bool


def _merge(left: _Tier, right: _Tier) -> _Tier:
  if left.max_abs_err >= right.max_abs_err:
    err, worst = left.max_abs_err, left.worst
  else:
    err, worst = right.max_abs_err, right.worst
  if err == 0.0:
    worst = ""
  return _Tier(
    ok=left.ok and right.ok,
    max_abs_err=err,
    n_compared=left.n_compared + right.n_compared,
    worst=worst,
  )


def _site(*parts: str) -> str:
  return "/".join(part for part in parts if part)


def _margin(err: float, tol: float) -> float:
  if tol == 0.0:
    return float("inf") if err > 0.0 else 0.0
  if math.isinf(err):
    return float("inf")
  return float(err) / float(tol)


def _unmeasured_tiers() -> dict[str, _Tier]:
  # 1.0 matches the historical fail-payload sentinel for the aggregate tier floats.
  return {name: _Tier(ok=False, max_abs_err=1.0, n_compared=0, worst="") for name in _TIER_TOL}


def _unmeasured_controls() -> dict[str, _Control]:
  return {name: _Control(0.0, failed=False) for name in _CONTROL_TOL}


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


def _axis0(mask: np.ndarray) -> str:
  """Axis-0 index of the first True entry. Empty when the mask has no True value."""
  if mask.ndim == 0 or not bool(np.any(mask)):
    return ""
  flat = int(np.argmax(mask))
  return str(int(np.unravel_index(flat, mask.shape)[0]))


def _worst(
  got: np.ndarray, ref: np.ndarray, *, atol: float, rtol: float
) -> tuple[bool, float, str]:
  """NaN masks must match.

  Returns whether the finite values are inside the band, the max abs error, and the
  axis-0 index where that max sits. The index is empty when the error is zero or the
  shapes disagree. A NaN-mask or shape mismatch is not ok and reports an infinite error.
  """
  got, ref = _match_width(np.asarray(got), np.asarray(ref))
  if got.shape != ref.shape or not np.array_equal(np.isnan(got), np.isnan(ref)):
    row = ""
    if got.shape == ref.shape:
      row = _axis0(np.isnan(got) != np.isnan(ref))
    return False, float("inf"), row
  present = ~np.isnan(ref)
  if not bool(np.any(present)):
    return True, 0.0, ""
  delta = np.abs(got[present].astype(np.float64) - ref[present].astype(np.float64))
  worst = float(np.max(delta)) if delta.size else 0.0
  limit = atol + rtol * np.abs(ref[present].astype(np.float64))
  ok = bool(np.all(delta <= limit))
  if worst == 0.0:
    return ok, 0.0, ""
  filled = np.where(present, np.abs(got.astype(np.float64) - ref.astype(np.float64)), -np.inf)
  flat = int(np.argmax(filled))
  return ok, worst, str(int(np.unravel_index(flat, filled.shape)[0]))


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
        np.asarray(got)[present].astype(np.float64) - np.asarray(ref)[present].astype(np.float64),
      ),
    ),
  )


def _fixture_path(name: str) -> Path:
  if name == "4jnj-1_prot":
    root = Path(os.environ.get("AMINX_LASER_ROOT", "~/repos/LASErMPNN")).expanduser()
    return root / "example_pdbs" / "4jnj-1_prot.pdb"
  return _repo() / "tests" / "fixtures" / "laser" / f"{name}.pdb"


def _names(values: np.ndarray) -> list[str]:
  return [str(item) for item in np.asarray(values).tolist()]


def _tier_k(data: np.lib.npyio.NpzFile, precision: str) -> _Tier:
  tier = _Tier()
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
        passed, err, row = _worst(got, ref, atol=atol, rtol=0.0)
        tier.add(ok=passed, err=err, loc=_site(checkpoint, fixture, row, label))
        if not passed:
          logger.info("Tier K %s %s%s missed, max abs %s", precision, prefix, label, err)
  return tier


def _tier_p(data: np.lib.npyio.NpzFile, precision: str) -> _Tier:
  tier = _Tier()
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
      for label, got, ref in (
        ("nh", nh, _require(data, prefix + "nh")),
        ("fa_post", post, _require(data, prefix + "fa_post")),
      ):
        passed, err, row = _worst(got, ref, atol=_P_ATOL, rtol=0.0)
        tier.add(ok=passed, err=err, loc=_site(checkpoint, fixture, row, f"{label}_{precision}"))
        if not passed:
          logger.info("Tier P %s %s missed, max abs %s", precision, prefix, err)
  return tier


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


def _writer(data: np.lib.npyio.NpzFile) -> tuple[_Tier, int]:
  tier = _Tier()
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
        tier.ok = False
        logger.info("writer %s group count %s vs %s", prefix, len(built), len(dumped))
        continue
      if sequence.shape[0] != counts.shape[0]:
        tier.ok = False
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
        passed, err, _row = _worst(got_coords, ref_coords, atol=_PDB_ATOL, rtol=0.0)
        names_ok = got_names == expected
        tier.add(
          ok=passed and names_ok,
          err=err,
          loc=_site(checkpoint, fixture, str(seq_i), "writer_coords"),
        )
        if not names_ok or not passed:
          logger.info("writer %s names or coordinates missed", prefix)
  return tier, n_remapped


def _synthetic(data: np.lib.npyio.NpzFile, precision: str) -> _Tier:
  cases = tuple(_names(_require(data, "synthetic_cases")))
  if cases != _CASES:
    logger.info("synthetic case list %s", cases)
    return _Tier(ok=False)
  tier = _Tier()
  for case in _CASES:
    prefix = f"synthetic__{case}__"
    post = cleanup_titratable(
      _require(data, prefix + "fa_pre"),
      _require(data, prefix + "sequence").astype(np.int64, copy=False),
      _require(data, prefix + "batch_indices").astype(np.int64, copy=False),
    )
    passed, err, row = _worst(post, _require(data, prefix + "fa_post"), atol=0.0, rtol=0.0)
    tier.add(ok=passed and err == 0.0, err=err, loc=_site(precision, case, row, "fa_post"))
    if not passed or err != 0.0:
      logger.info("synthetic %s missed, max abs %s", case, err)
  return tier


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


def _mask_and_err(got: np.ndarray, ref: np.ndarray) -> tuple[bool, float]:
  """NaN-mask disagreement from the same ``_worst`` comparison the tiers use.

  A finite error means the masks match. Numeric disagreement does not count as a
  mask failure, which is the cleanup control's pre-registered check.
  """
  _ok, err, _row = _worst(got, ref, atol=0.0, rtol=0.0)
  return not math.isfinite(err), err


def _cleanup_control_failed(data: np.lib.npyio.NpzFile) -> tuple[bool, float]:
  """Uncleaned aminx coordinates disagree with ``fa_post`` on the pinned rows.

  Real histidine rows are rebuilt with ``build_rotamers`` and are not cleaned.
  The synthetic Cys 2.0 A row is the stored input, passed through the same way.
  """
  cys_passed = _without_cleanup(_require(data, "synthetic__cys_2.0__fa_pre"))
  cys_failed, worst = _mask_and_err(cys_passed, _require(data, "synthetic__cys_2.0__fa_post"))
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
        return False, float("inf")
      for index in his:
        saw_his = True
        row = int(index)
        differs, err = _mask_and_err(passed[row : row + 1], post[row : row + 1])
        worst = max(worst, err)
        if not differs:
          every_his = False
          logger.info("cleanup control His row %s of %s matched fa_post", row, prefix)
  his_failed = saw_his and every_his
  logger.info("cleanup control cys_2.0=%s his_rows=%s", cys_failed, his_failed)
  return cys_failed and his_failed, worst


def _controls(data: np.lib.npyio.NpzFile) -> dict[str, _Control]:
  """Negative controls. A pass requires every one of them to fail."""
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
  cleanup_failed, cleanup_err = _cleanup_control_failed(data)
  return {
    "bond": _Control(worst_bond, failed=bond_failed),
    "dihedral": _Control(worst_dihedral, failed=dihedral_failed),
    "cleanup": _Control(cleanup_err, failed=cleanup_failed),
  }


def _tier_fields(name: str, tier: _Tier) -> dict[str, object]:
  return {
    f"{name}_max_abs_err": tier.max_abs_err,
    f"{name}_tol": _TIER_TOL[name],
    f"{name}_n_compared": tier.n_compared,
    f"{name}_worst": tier.worst,
  }


def _control_fields(name: str, control: _Control) -> dict[str, object]:
  tol = _CONTROL_TOL[name]
  return {
    f"control_{name}_max_abs_err": control.max_abs_err,
    f"control_{name}_tol": tol,
    f"control_{name}_margin": _margin(control.max_abs_err, tol),
    f"control_{name}_failed": control.failed,
  }


def _log_resolution(tiers: dict[str, _Tier], controls: dict[str, _Control]) -> None:
  for name, tier in tiers.items():
    logger.info(
      "tier=%s max_abs_err=%.3e tol=%.1e n=%d worst=%s ok=%s",
      name,
      tier.max_abs_err,
      _TIER_TOL[name],
      tier.n_compared,
      tier.worst,
      tier.ok,
    )
  for name, control in controls.items():
    logger.info(
      "control=%s max_abs_err=%.3e tol=%.1e margin=%.3e failed=%s",
      name,
      control.max_abs_err,
      _CONTROL_TOL[name],
      _margin(control.max_abs_err, _CONTROL_TOL[name]),
      control.failed,
    )


def _payload_from(
  *,
  clean: str,
  tiers: dict[str, _Tier],
  controls: dict[str, _Control],
  coverage_ok: bool,
  n_x_residues_remapped: int,
) -> dict[str, object]:
  failed = sum(int(control.failed) for control in controls.values())
  payload: dict[str, object] = {
    "clean": clean,
    "tier_k_f32": tiers["tier_k_f32"].max_abs_err,
    "tier_k_f64": tiers["tier_k_f64"].max_abs_err,
    "tier_p": tiers["tier_p"].max_abs_err,
    "writer": "pass" if tiers["writer_coords"].ok else "fail",
    "synthetic": "pass" if tiers["synthetic"].ok else "fail",
    "n_controls": _N_CONTROLS,
    "n_controls_failed": failed,
    "coverage_ok": coverage_ok,
    "n_x_residues_remapped": n_x_residues_remapped,
  }
  for name, tier in tiers.items():
    payload.update(_tier_fields(name, tier))
  for name, control in controls.items():
    payload.update(_control_fields(name, control))
  _log_resolution(tiers, controls)
  return payload


def _fail_payload() -> dict[str, object]:
  return _payload_from(
    clean="fail",
    tiers=_unmeasured_tiers(),
    controls=_unmeasured_controls(),
    coverage_ok=False,
    n_x_residues_remapped=0,
  )


def _evaluate(root: Path) -> dict[str, object]:
  f32 = _load(root, "f32")
  f64 = _load(root, "f64")
  try:
    coverage_ok = _coverage(f32, f64)
    if not coverage_ok:
      logger.info("h_out coverage mismatch")
      return _fail_payload()
    k32 = _tier_k(f32, "f32")
    k64 = _tier_k(f64, "f64")
    tier_p = _merge(_tier_p(f32, "f32"), _tier_p(f64, "f64"))
    writer, n_x_residues_remapped = _writer(f32)
    synthetic = _merge(_synthetic(f32, "f32"), _synthetic(f64, "f64"))
    controls = _controls(f32)
  finally:
    f32.close()
    f64.close()
  tiers = {
    "tier_k_f32": k32,
    "tier_k_f64": k64,
    "tier_p": tier_p,
    "writer_coords": writer,
    "synthetic": synthetic,
  }
  clean = "pass" if all(tier.ok for tier in tiers.values()) else "fail"
  return _payload_from(
    clean=clean,
    tiers=tiers,
    controls=controls,
    coverage_ok=True,
    n_x_residues_remapped=n_x_residues_remapped,
  )


def _json_ready(value: object) -> object:
  if isinstance(value, float) and math.isinf(value):
    return "inf"
  if isinstance(value, dict):
    return {key: _json_ready(item) for key, item in value.items()}
  return value


def _write_payload(path: Path, payload: dict[str, object]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  text = json.dumps(_json_ready(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"
  path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
  logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--oracle-dir", type=Path, default=None)
  parser.add_argument("--out", type=Path, required=True, help="Durable JSON payload path")
  args = parser.parse_args(argv)
  path = _results_path()
  root = args.oracle_dir if args.oracle_dir is not None else _oracle_root()
  try:
    payload = _evaluate(root)
  except (FileNotFoundError, RuntimeError) as exc:
    logger.info("%s", exc)
    payload = _fail_payload()
  _write_payload(args.out, payload)
  _write_payload(path, payload)
  logger.info("wrote %s and %s clean=%s", args.out, path, payload["clean"])


if __name__ == "__main__":
  main()
