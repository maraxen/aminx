# ruff: noqa: S101, INP001
"""laser_h_out wave.

Tier K feeds upstream ``fa_pre`` and ``phi`` into the aminx functions.
Tier P featurizes the same PDB and rebuilds rotamers, then compares NH and the
cleaned coordinates at the laser_rotamers f32 floor. The writer check compares
per-residue atom names, order, and coordinates at PDB column precision.
Synthetic cleanup rows match exactly. A missing manifest sha fails in the
loader. An absent oracle directory skips the wave.

f32 Tier K is rtol=0, atol=5e-5. f64 Tier K is rtol=0, atol=1e-9. Both are
fixed a priori. See targets/laser_h_out.toml.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from port.a1_compare import names, open_dump, x64_context
from port.reference.laser_h_out.algo import OracleAbsentError
from port.reference.laser_h_out.algo import load as load_h_out

from aminx.families.laser_mpnn.featurize import (
  _extend,  # same NeRF extension upstream extend_coordinates uses
  build_rotamers,
  featurize,
)
from aminx.families.laser_mpnn.hydrogens_out import cleanup_titratable, impute_backbone_nh
from aminx.families.laser_mpnn.pdb_sink import build_full_protein

pytestmark = [pytest.mark.port_wave("laser_h_out"), pytest.mark.parity_heavy]

# Tier K. Tier P uses _TIER_P_ATOL and is not this band.
_RTOL = {"f64": 0.0, "f32": 0.0}
_ATOL = {"f64": 1e-9, "f32": 5e-5}
_TIER_P_ATOL = 1e-4
_PDB_ATOL = 5e-4
_REPO = Path(__file__).resolve().parents[2]
_CASES = ("cys_2.0", "cys_2.5", "cys_3.0", "cys_self", "cys_many", "his")


def _laser_root() -> Path:
  return Path(os.environ.get("AMINX_LASER_ROOT", "~/repos/LASErMPNN")).expanduser()


def _fixture_path(name: str) -> Path:
  if name == "4jnj-1_prot":
    return _laser_root() / "example_pdbs" / "4jnj-1_prot.pdb"
  return _REPO / "tests" / "fixtures" / "laser" / f"{name}.pdb"


def _dtype(precision: str) -> type[np.floating]:
  if precision == "f64":
    return np.float64
  return np.float32


def _require(data: np.lib.npyio.NpzFile, key: str) -> np.ndarray:
  if key not in data.files:
    msg = f"laser_h_out dump is missing {key}"
    raise AssertionError(msg)
  return np.asarray(data[key])


def _match_width(got: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Drop one trailing all-NaN column when the two builds disagree only on padding."""
  if got.shape == ref.shape:
    return got, ref
  if (
    got.ndim == 3
    and ref.ndim == 3
    and got.shape[0] == ref.shape[0]
    and got.shape[2] == ref.shape[2]
  ):
    if got.shape[1] == ref.shape[1] + 1 and not np.isfinite(got[:, -1]).any():
      return got[:, :-1], ref
    if ref.shape[1] == got.shape[1] + 1 and not np.isfinite(ref[:, -1]).any():
      return got, ref[:, :-1]
  return got, ref


def _compare(
  got: np.ndarray,
  ref: np.ndarray,
  *,
  rtol: float,
  atol: float,
  label: str,
) -> float:
  got, ref = _match_width(got, ref)
  if got.shape != ref.shape:
    msg = f"{label}: shape {got.shape} vs {ref.shape}"
    raise AssertionError(msg)
  if not np.array_equal(np.isnan(got), np.isnan(ref)):
    msg = f"{label}: NaN masks differ"
    raise AssertionError(msg)
  present = ~np.isnan(ref)
  if not bool(np.any(present)):
    return 0.0
  delta = np.abs(got[present].astype(np.float64) - ref[present].astype(np.float64))
  worst = float(np.max(delta)) if delta.size else 0.0
  limit = atol + rtol * np.abs(ref[present].astype(np.float64))
  n_bad = int(np.sum(delta > limit))
  if n_bad:
    msg = f"{label}: {n_bad} values exceed atol={atol:g} rtol={rtol:g}; max {worst:.6e}"
    raise AssertionError(msg)
  return worst


def _exact(got: np.ndarray, ref: np.ndarray, label: str) -> None:
  got, ref = _match_width(np.asarray(got), np.asarray(ref))
  if got.shape != ref.shape or not np.array_equal(np.isnan(got), np.isnan(ref)):
    msg = f"{label}: shape or NaN mask mismatch"
    raise AssertionError(msg)
  present = ~np.isnan(ref)
  if bool(np.any(present)) and not np.array_equal(got[present], ref[present]):
    msg = f"{label}: finite coordinates changed"
    raise AssertionError(msg)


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


def _near_miss(fa: np.ndarray, phi: np.ndarray, *, bond: float, plus_180: bool) -> np.ndarray:
  working = np.dtype(np.float32)
  coords = np.asarray(fa, dtype=working)
  angle_phi = np.asarray(phi, dtype=working).reshape(-1, 1)
  parents = np.stack((coords[:, 2], coords[:, 1], coords[:, 0]), axis=1)
  length = np.full((coords.shape[0], 1), working.type(bond), dtype=working)
  angle = np.full(
    (coords.shape[0], 1),
    np.deg2rad(np.asarray(working.type(120), dtype=working)),
    dtype=working,
  )
  dihedral = angle_phi + working.type(180) if plus_180 else angle_phi
  return np.asarray(_extend(parents, length, angle, np.deg2rad(dihedral), working), dtype=working)


def _finite_error(got: np.ndarray, ref: np.ndarray) -> float:
  present = np.isfinite(ref).all(axis=-1)
  if not bool(np.any(present)):
    return 0.0
  return float(np.max(np.abs(got[present].astype(np.float64) - ref[present].astype(np.float64))))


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


def _oracle_pairs() -> list[tuple[str, str]]:
  data: np.lib.npyio.NpzFile | None = None
  for precision in ("f64", "f32"):
    try:
      data = load_h_out(precision)
    except OracleAbsentError:
      continue
    break
  if data is None:
    return []
  try:
    checkpoints = names(data["checkpoint_ids"])
    fixtures = names(data["fixture_names"])
  finally:
    data.close()
  return [(checkpoint, fixture) for checkpoint in checkpoints for fixture in fixtures]


_PAIRS = _oracle_pairs()
_PAIR_IDS = [f"{checkpoint}-{fixture}" for checkpoint, fixture in _PAIRS]


def _skip_absent_oracle() -> None:
  if not _PAIRS:
    pytest.skip("laser_h_out oracle absent")


def _run_kernel(data: np.lib.npyio.NpzFile, precision: str, checkpoint: str, fixture: str) -> None:
  prefix = f"{checkpoint}__{fixture}__"
  fa = _require(data, prefix + "fa_pre")
  phi = _require(data, prefix + "phi")
  sequence = _require(data, prefix + "sequence").astype(np.int64, copy=False)
  batch = _require(data, prefix + "batch_indices").astype(np.int64, copy=False)
  with x64_context(precision):
    nh, post = _kernel(fa, phi, sequence, batch, precision)
    _compare(
      nh,
      _require(data, prefix + "nh"),
      rtol=_RTOL[precision],
      atol=_ATOL[precision],
      label=f"nh {prefix}",
    )
    _compare(
      post,
      _require(data, prefix + "fa_post"),
      rtol=_RTOL[precision],
      atol=_ATOL[precision],
      label=f"fa_post {prefix}",
    )


@pytest.mark.tier_2
@pytest.mark.parametrize(("checkpoint", "fixture"), _PAIRS, ids=_PAIR_IDS)
def test_tier_k_f64(oracle: object, checkpoint: str, fixture: str) -> None:
  """f64 kernel matches at rtol=0, atol=1e-9, including NaN masks."""
  _skip_absent_oracle()
  data = open_dump(oracle, "f64")
  try:
    _run_kernel(data, "f64", checkpoint, fixture)
  finally:
    data.close()


@pytest.mark.tier_3
@pytest.mark.parametrize(("checkpoint", "fixture"), _PAIRS, ids=_PAIR_IDS)
def test_tier_k_f32(oracle: object, checkpoint: str, fixture: str) -> None:
  """f32 kernel matches at rtol=0, atol=5e-5, including NaN masks."""
  _skip_absent_oracle()
  data = open_dump(oracle, "f32")
  try:
    _run_kernel(data, "f32", checkpoint, fixture)
  finally:
    data.close()


@pytest.mark.tier_3
@pytest.mark.parametrize(("checkpoint", "fixture"), _PAIRS, ids=_PAIR_IDS)
def test_tier_p(oracle: object, checkpoint: str, fixture: str) -> None:
  """Aminx featurize plus build_rotamers matches upstream NH and fa_post at 1e-4."""
  _skip_absent_oracle()
  for precision in ("f64", "f32"):
    data = open_dump(oracle, precision)
    try:
      prefix = f"{checkpoint}__{fixture}__"
      path = _fixture_path(fixture)
      if not path.is_file():
        pytest.skip(f"LASEr fixture absent: {path}")
      dtype = _dtype(precision)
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
      _compare(
        nh, _require(data, prefix + "nh"), rtol=0.0, atol=_TIER_P_ATOL, label=f"tier P nh {prefix}"
      )
      _compare(
        post,
        _require(data, prefix + "fa_post"),
        rtol=0.0,
        atol=_TIER_P_ATOL,
        label=f"tier P fa_post {prefix}",
      )
    finally:
      data.close()


@pytest.mark.tier_3
@pytest.mark.parametrize(("checkpoint", "fixture"), _PAIRS, ids=_PAIR_IDS)
def test_writer_atom_order(oracle: object, checkpoint: str, fixture: str) -> None:
  """Per-residue names and order match upstream, and coordinates agree at PDB precision."""
  _skip_absent_oracle()
  data = open_dump(oracle, "f32")
  try:
    prefix = f"{checkpoint}__{fixture}__"
    path = _fixture_path(fixture)
    if not path.is_file():
      pytest.skip(f"LASEr fixture absent: {path}")
    features = featurize(path)
    sequence = _require(data, prefix + "sequence").astype(np.int64, copy=False)
    if features.phi_psi_angles.shape[0] != sequence.shape[0]:
      msg = f"{prefix} featurize length {features.phi_psi_angles.shape[0]} != {sequence.shape[0]}"
      raise AssertionError(msg)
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
      for index in range(counts.shape[0])
      if int(counts[index])
    ]
    if len(built) != len(dumped):
      msg = f"{prefix} writer groups {len(built)} vs {len(dumped)}"
      raise AssertionError(msg)
    for (got_names, got_coords), (ref_names, ref_coords) in zip(built, dumped, strict=True):
      if got_names != ref_names:
        msg = f"{prefix} atom names {got_names} vs {ref_names}"
        raise AssertionError(msg)
      _compare(got_coords, ref_coords, rtol=0.0, atol=_PDB_ATOL, label=f"writer coords {prefix}")
  finally:
    data.close()


def test_synthetic_rows_match_exactly(oracle: object) -> None:
  """Synthetic Cys and His rows are NaN masks over unchanged coordinates."""
  _skip_absent_oracle()
  data = open_dump(oracle, "f32")
  try:
    cases = names(_require(data, "synthetic_cases"))
    if tuple(cases) != _CASES:
      msg = f"synthetic cases {cases} != {list(_CASES)}"
      raise AssertionError(msg)
    for case in _CASES:
      prefix = f"synthetic__{case}__"
      sequence = _require(data, prefix + "sequence").astype(np.int64, copy=False)
      batch = _require(data, prefix + "batch_indices").astype(np.int64, copy=False)
      pre = _require(data, prefix + "fa_pre")
      post = cleanup_titratable(pre, sequence, batch)
      _exact(post, _require(data, prefix + "fa_post"), case)
  finally:
    data.close()


def test_negative_controls_fail_against_the_oracle(oracle: object) -> None:
  """Bond 1.001, a missing +180, and skipped cleanup all miss the pre-registered checks."""
  _skip_absent_oracle()
  data = open_dump(oracle, "f32")
  try:
    checkpoints = names(data["checkpoint_ids"])
    fixtures = names(data["fixture_names"])
    worst_bond = 0.0
    worst_dihedral = 0.0
    for checkpoint in checkpoints:
      for fixture in fixtures:
        prefix = f"{checkpoint}__{fixture}__"
        reference = _require(data, prefix + "nh")
        guess_bond = _near_miss(
          _require(data, prefix + "fa_pre"),
          _require(data, prefix + "phi"),
          bond=1.001,
          plus_180=True,
        )
        guess_dihedral = _near_miss(
          _require(data, prefix + "fa_pre"),
          _require(data, prefix + "phi"),
          bond=1.0,
          plus_180=False,
        )
        worst_bond = max(worst_bond, _finite_error(guess_bond, reference))
        worst_dihedral = max(worst_dihedral, _finite_error(guess_dihedral, reference))
    assert worst_bond > _ATOL["f32"]
    assert worst_dihedral > _ATOL["f32"]
    cys = _require(data, "synthetic__cys_2.0__fa_pre")
    cys_post = _require(data, "synthetic__cys_2.0__fa_post")
    his = _require(data, "synthetic__his__fa_pre")
    his_post = _require(data, "synthetic__his__fa_post")
    assert not np.array_equal(np.isnan(cys), np.isnan(cys_post))
    assert not np.array_equal(np.isnan(his), np.isnan(his_post))
  finally:
    data.close()
