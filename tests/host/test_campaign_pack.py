"""Tests for campaign row kind ``task="pack_residues"`` (#3492)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

import aminx.families.fampnn.driver as fampnn_driver_mod
from aminx.families.fampnn.constants import (
  AMINX_ALPHABET,
  AMINX_TO_FAMPNN_PERM,
  NON_BB_IDXS_ARR,
  RESTYPE_ATOM37_MASK,
)
from aminx.families.fampnn.model import FAMPNNModel
from aminx.families.fampnn.pdb import read_fampnn_pdb
from aminx.families.fampnn.sampler import parse_fixed_positions
from aminx.host.campaign import execute_manifest, row_compile_key, write_manifest
from aminx.host.campaign_pack import (
  PACK_RESIDUES_TASK,
  PackResiduesUnit,
  execute_pack_residues_unit,
  export_packed_sample_mmcif,
  export_packed_sample_pdb,
  packed_atom37_to_pdb_text,
  plan_pack_residues_manifest,
  read_pack_residues_store,
  resolve_pack_targets,
  write_pack_residues_store,
)

_CHAIN_A = ("ALA", "CYS", "ASP", "GLU", "PHE", "GLY")
_CHAIN_B = ((5, "ALA"), (6, "LEU"), (7, "SER"), (8, "VAL"))


def _write_multichain_pdb(path: Path, *, chain_b7: str = "SER") -> Path:
  lines: list[str] = []
  serial = 1
  for idx, resname in enumerate(_CHAIN_A, start=1):
    x0 = idx * 3.8
    atoms: list[tuple[str, tuple[float, float, float]]] = [
      ("N", (x0 - 1.2, 0.5, 0.0)),
      ("CA", (x0, 0.0, 0.0)),
      ("C", (x0 + 1.3, 0.4, 0.1)),
      ("O", (x0 + 1.8, 1.4, 0.2)),
    ]
    if resname != "GLY":
      atoms.append(("CB", (x0 + 0.1, -1.1, 0.9)))
    for name, (ax, ay, az) in atoms:
      lines.append(
        f"ATOM  {serial:5d}  {name:<3s} {resname:>3s} A{idx:4d}    "
        f"{ax:8.3f}{ay:8.3f}{az:8.3f}  1.00 10.00           {name[0]:>1s}",
      )
      serial += 1
  lines.append("TER")
  for b_pos, (resseq, orig_name) in enumerate(_CHAIN_B):
    resname = chain_b7 if resseq == 7 else orig_name
    x0 = 30.0 + b_pos * 3.8
    atoms = [
      ("N", (x0 - 1.2, 0.6, 1.0)),
      ("CA", (x0, 0.2, 1.0)),
      ("C", (x0 + 1.3, 0.5, 1.1)),
      ("O", (x0 + 1.7, 1.5, 1.2)),
      ("CB", (x0 + 0.2, -1.0, 1.8)),
    ]
    if resname == "SER":
      atoms.append(("OG", (x0 + 0.4, -2.0, 2.5)))
    for name, (ax, ay, az) in atoms:
      lines.append(
        f"ATOM  {serial:5d}  {name:<3s} {resname:>3s} B{resseq:4d}    "
        f"{ax:8.3f}{ay:8.3f}{az:8.3f}  1.00 10.00           {name[0]:>1s}",
      )
      serial += 1
  lines.extend(["TER", "END"])
  path.write_text("\n".join(lines) + "\n", encoding="utf-8")
  return path


def _tiny_fampnn_model() -> FAMPNNModel:
  return FAMPNNModel(
    num_encoder_layers=1,
    num_decoder_layers=1,
    use_sidechain_features=True,
    num_gvp_layers=1,
    gvp_w_out_mode="gvp",
    gvp_rotate_out=False,
    has_w_out=True,
    scn_depth=1,
    has_f_embedder=True,
    has_confidence=True,
    conf_has_upstream_heads=True,
    conf_num_bins=33,
    scn_sigma_data=0.64,
    key=jax.random.PRNGKey(19),
  )


@pytest.fixture
def patched_fampnn_load(monkeypatch: pytest.MonkeyPatch) -> FAMPNNModel:
  model = _tiny_fampnn_model()
  monkeypatch.setattr(
    fampnn_driver_mod,
    "_resolve_driver_checkpoint",
    lambda spec, family, checkpoint_id=None: "/nowhere/fampnn_0_3.eqx.zst",
  )
  monkeypatch.setattr(
    fampnn_driver_mod,
    "_load_fampnn_eqx",
    lambda path, checkpoint_id: model,
  )
  return model


def _plan(root: Path, *units: PackResiduesUnit) -> list[dict[str, Any]]:
  return plan_pack_residues_manifest(
    list(units),
    campaign_id="pack_camp",
    output_root=root / "out",
    git_sha="0" * 40,
    git_provenance_source="explicit",
  )


def _manifest(root: Path, rows: list[dict[str, Any]], name: str = "manifest.json") -> Path:
  path = root / name
  write_manifest(path, rows, metadata={"campaign_id": "pack_camp"})
  return path


def test_pack_residues_plan_validation_rejects_bad_inputs(tmp_path: Path) -> None:
  pdb_path = _write_multichain_pdb(tmp_path / "peptide_pocket.pdb")

  bad_units: list[tuple[dict[str, Any], type[Exception], str]] = [
    ({"mutations": {}}, ValueError, "non-empty mapping"),
    ({"mutations": {"B7": "X"}}, ValueError, "uppercase standard letter"),
    ({"mutations": {"B7": "EE"}}, ValueError, "uppercase standard letter"),
    ({"mutations": {"B7": "e"}}, ValueError, "uppercase standard letter"),
    ({"mutations": {"B5-7": "E"}}, ValueError, "one residue"),
    ({"mutations": {"B-1": "E"}}, ValueError, "one residue"),
    ({"mutations": {"Z7": "E"}}, ValueError, "chain 'Z'"),
    ({"mutations": {"B99": "E"}}, ValueError, "matched no residue"),
    ({"checkpoint_id": "ligandmpnn_v_32_020_25"}, ValueError, "not supported"),
    ({"num_samples": 0}, ValueError, "num_samples must be >= 1"),
    ({"num_scn_steps": 0}, ValueError, "num_scn_steps must be >= 1"),
    ({"step_scale": 0.0}, ValueError, "step_scale must be > 0"),
    ({"step_scale": float("nan")}, ValueError, "step_scale must be finite"),
    ({"step_scale": float("inf")}, ValueError, "step_scale must be finite"),
    ({"step_scale": True}, TypeError, "must be a real number"),
    ({"s_churn": -0.1}, ValueError, "s_churn must be >= 0"),
    ({"s_churn": float("nan")}, ValueError, "s_churn must be finite"),
    ({"s_churn": False}, TypeError, "must be a real number"),
    ({"mutations": {"B7": "E", " B7 ": "W"}}, ValueError, "duplicate normalized"),
    ({"extra": {"fixed_pos_scn": "A1-6"}}, ValueError, "cannot be overridden"),
    ({"structure": str(tmp_path / "missing.pdb")}, FileNotFoundError, "not a file"),
  ]
  for overrides, exc_type, match in bad_units:
    kwargs: dict[str, Any] = {
      "label": "bad",
      "structure": str(pdb_path),
      "mutations": {"B7": "E"},
    }
    kwargs.update(overrides)
    with pytest.raises(exc_type, match=match):
      _plan(tmp_path, PackResiduesUnit(**kwargs))

  with pytest.raises(ValueError, match="empty manifest"):
    plan_pack_residues_manifest(
      [],
      campaign_id="pack_camp",
      output_root=tmp_path / "out",
      git_sha="0" * 40,
      git_provenance_source="explicit",
    )


def test_resolve_pack_targets_roundtrip_and_native_repack(tmp_path: Path) -> None:
  pdb_path = _write_multichain_pdb(tmp_path / "peptide_pocket.pdb")
  struct = read_fampnn_pdb(pdb_path)

  # B7 is index 8 (A has 6 residues 0..5, B5=6, B6=7, B7=8, B8=9)
  res_mut = resolve_pack_targets(pdb_path, {"B7": "E"})
  assert res_mut["length"] == 10
  assert res_mut["target_indices"] == [8]
  assert res_mut["non_target_indices"] == [0, 1, 2, 3, 4, 5, 6, 7, 9]
  assert res_mut["fixed_pos_scn"] == "A1-6,B5-6,B8"
  assert AMINX_ALPHABET[res_mut["fixed_tokens"][8]] == "E"
  parsed = parse_fixed_positions(
    res_mut["fixed_pos_scn"],
    struct.chain_id_mapping,
    struct.residue_index,
    struct.chain_index,
  )
  assert parsed == res_mut["non_target_indices"]

  # Repack at native identity (SER) produces identical masks, native token E->S
  res_native = resolve_pack_targets(pdb_path, {"B7": "S"})
  assert res_native["target_indices"] == [8]
  assert res_native["fixed_pos_scn"] == "A1-6,B5-6,B8"
  assert AMINX_ALPHABET[res_native["fixed_tokens"][8]] == "S"

  # Multi-residue mutation across both chains
  res_multi = resolve_pack_targets(pdb_path, {"A2": "K", "B7": "W"})
  assert res_multi["target_indices"] == [1, 8]
  assert res_multi["fixed_pos_scn"] == "A1,A3-6,B5-6,B8"
  assert AMINX_ALPHABET[res_multi["fixed_tokens"][1]] == "K"
  assert AMINX_ALPHABET[res_multi["fixed_tokens"][8]] == "W"


def test_execute_manifest_pack_residues_bitwise_fixed_and_resume(
  tmp_path: Path,
  patched_fampnn_load: FAMPNNModel,
) -> None:
  del patched_fampnn_load
  pdb_path = _write_multichain_pdb(tmp_path / "peptide_pocket.pdb")
  struct = read_fampnn_pdb(pdb_path)
  input_xyz = np.asarray(struct.atom37_xyz, dtype=np.float32)
  input_mask = np.asarray(struct.atom37_mask, dtype=np.float32)

  rows = _plan(
    tmp_path,
    PackResiduesUnit(
      label="P1p_E",
      structure=str(pdb_path),
      mutations={"B7": "E"},
      num_samples=2,
      num_scn_steps=3,
      random_seed=7,
    ),
    PackResiduesUnit(
      label="P1p_W",
      structure=str(pdb_path),
      mutations={"B7": "W"},
      num_samples=2,
      num_scn_steps=3,
      random_seed=7,
    ),
  )
  manifest = _manifest(tmp_path, rows)
  report = execute_manifest(manifest)
  assert report["successful_rows"] == 2

  bb_idxs = np.array([0, 1, 2, 4], dtype=np.int64)
  non_bb = np.asarray(NON_BB_IDXS_ARR, dtype=np.int64)
  restype_mask = np.asarray(RESTYPE_ATOM37_MASK, dtype=np.float32)

  for row, target_aa in zip(rows, ("E", "W"), strict=True):
    store = read_pack_residues_store(row["output_h5_path"])
    xyz = store["packed_atom37_xyz"]
    mask = store["atom37_mask"]
    seqs = store["sequences"]
    packed_mask = store["packed_mask"]

    assert xyz.shape == (2, 10, 37, 3)
    assert seqs.shape == (2, 10)
    assert packed_mask.tolist() == [0, 0, 0, 0, 0, 0, 0, 0, 1, 0]
    assert np.all(np.isfinite(xyz))

    # Fixed residues (all other 9 positions, all 37 atom slots) are bitwise identical to input.
    fixed_idx = np.array([0, 1, 2, 3, 4, 5, 6, 7, 9], dtype=np.int64)
    np.testing.assert_array_equal(
      xyz[:, fixed_idx],
      np.broadcast_to(input_xyz[fixed_idx], (2, 9, 37, 3)),
    )
    # Target residue backbone (N, CA, C, O) is bitwise identical to input.
    np.testing.assert_array_equal(
      xyz[:, 8, bb_idxs],
      np.broadcast_to(input_xyz[8, bb_idxs], (2, 4, 3)),
    )
    # Target residue identity matches requested mutation across both samples.
    aa_tok = AMINX_ALPHABET.index(target_aa)
    assert seqs[:, 8].tolist() == [aa_tok, aa_tok]
    # Samples differ on target sidechain atoms.
    assert not np.allclose(xyz[0, 8, non_bb], xyz[1, 8, non_bb], atol=1e-4)
    # Updated atom37_mask reflects new amino acid's sidechain atoms and input fixed atoms.
    fampnn_tok = AMINX_TO_FAMPNN_PERM[aa_tok]
    np.testing.assert_array_equal(mask[8, non_bb], restype_mask[fampnn_tok, non_bb])
    np.testing.assert_array_equal(mask[fixed_idx], input_mask[fixed_idx])

  # Second execute_manifest reuses both completed stores.
  resumed = execute_manifest(manifest)
  decisions = {r["manifest_row_hash"]: (r["reuse"] or {}).get("decision") for r in resumed["row_results"]}
  assert all(decisions[r["manifest_row_hash"]] == "reused" for r in rows)

  # Modifying the input PDB bytes detects input_hash_mismatch and fails closed on stale structure_sha256.
  _write_multichain_pdb(pdb_path, chain_b7="ALA")
  failed = execute_manifest(manifest, continue_on_error=True)
  assert failed["failed_rows"] == 2
  assert all("no longer matches the sha256" in str(r.get("error", "")) for r in failed["row_results"])


def test_execute_manifest_pack_residues_deterministic_seed(
  tmp_path: Path,
  patched_fampnn_load: FAMPNNModel,
) -> None:
  del patched_fampnn_load
  pdb_path = _write_multichain_pdb(tmp_path / "peptide_pocket.pdb")
  unit = PackResiduesUnit(
    label="P1p_E",
    structure=str(pdb_path),
    mutations={"B7": "E"},
    num_samples=2,
    num_scn_steps=3,
    random_seed=42,
  )
  rows_a = plan_pack_residues_manifest(
    [unit],
    campaign_id="camp_a",
    output_root=tmp_path / "out_a",
    git_sha="0" * 40,
    git_provenance_source="explicit",
  )
  rows_b = plan_pack_residues_manifest(
    [unit],
    campaign_id="camp_b",
    output_root=tmp_path / "out_b",
    git_sha="0" * 40,
    git_provenance_source="explicit",
  )
  execute_manifest(_manifest(tmp_path, rows_a, "m_a.json"))
  execute_manifest(_manifest(tmp_path, rows_b, "m_b.json"))

  store_a = read_pack_residues_store(rows_a[0]["output_h5_path"])
  store_b = read_pack_residues_store(rows_b[0]["output_h5_path"])
  np.testing.assert_array_equal(store_a["packed_atom37_xyz"], store_b["packed_atom37_xyz"])
  np.testing.assert_array_equal(store_a["psce"], store_b["psce"])


def test_export_packed_sample_pdb_roundtrip(
  tmp_path: Path,
  patched_fampnn_load: FAMPNNModel,
) -> None:
  del patched_fampnn_load
  pdb_path = _write_multichain_pdb(tmp_path / "peptide_pocket.pdb")
  rows = _plan(
    tmp_path,
    PackResiduesUnit(
      label="P1p_E",
      structure=str(pdb_path),
      mutations={"B7": "E"},
      num_samples=2,
      num_scn_steps=3,
      random_seed=11,
    ),
  )
  execute_manifest(_manifest(tmp_path, rows))

  store_path = rows[0]["output_h5_path"]
  store = read_pack_residues_store(store_path)
  out_pdb = export_packed_sample_pdb(store_path, tmp_path / "sample1.pdb", sample_index=1)
  reparsed = read_fampnn_pdb(out_pdb)

  assert reparsed.chain_id_mapping == {"A": 0, "B": 1}
  assert reparsed.residue_index.tolist() == [1, 2, 3, 4, 5, 6, 5, 6, 7, 8]
  # Mutated B7 (index 8) is now GLU with glutamate side-chain mask.
  glu_fampnn = AMINX_TO_FAMPNN_PERM[AMINX_ALPHABET.index("E")]
  assert int(reparsed.aatype[8]) == glu_fampnn
  mask = store["atom37_mask"].astype(bool)
  np.testing.assert_allclose(
    reparsed.atom37_xyz[mask],
    store["packed_atom37_xyz"][1][mask],
    atol=1e-3,
  )

  with pytest.raises(IndexError, match="out of range"):
    export_packed_sample_pdb(store_path, tmp_path / "bad.pdb", sample_index=2)

  # Direct mmCIF export roundtrips cleanly through read_fampnn_pdb
  out_cif = export_packed_sample_mmcif(store_path, tmp_path / "sample1.cif", sample_index=1)
  reparsed_cif = read_fampnn_pdb(out_cif)
  assert reparsed_cif.chain_id_mapping == {"A": 0, "B": 1}
  assert reparsed_cif.residue_index.tolist() == [1, 2, 3, 4, 5, 6, 5, 6, 7, 8]
  assert int(reparsed_cif.aatype[8]) == glu_fampnn
  np.testing.assert_allclose(
    reparsed_cif.atom37_xyz[mask],
    store["packed_atom37_xyz"][1][mask],
    atol=1e-3,
  )

  # Zarr v3 metadata is written at root and read back; legacy Zarr v2 stores also read back
  assert (Path(store_path) / "zarr.json").exists()
  assert not (Path(store_path) / ".zgroup").exists()


def test_export_packed_sample_mmcif_fallback_and_zarr_v2_read_compat(tmp_path: Path) -> None:
  """Overflowing PDB fields fall back to mmCIF when requested, and legacy v2 stores still load."""
  import zarr

  # Store with residue_index=10000 (> 9999 fixed-width PDB limit)
  overflow_store_path = tmp_path / "overflow.zarr"
  xyz = np.zeros((1, 1, 37, 3), dtype=np.float32)
  xyz[0, 0, :4] = [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.0, 1.2, 0.0], [1.5, 2.3, 0.0]]
  mask = np.zeros((1, 37), dtype=np.float32)
  mask[0, :4] = 1.0
  write_pack_residues_store(
    overflow_store_path,
    packed_atom37_xyz=xyz,
    atom37_mask=mask,
    sequences=np.array([[0]], dtype=np.int32),
    psce=np.zeros((1, 1, 37), dtype=np.float32),
    residue_index=np.array([10000], dtype=np.int32),
    chain_index=np.array([0], dtype=np.int32),
    packed_mask=np.array([1], dtype=np.int8),
    attrs={"chain_id_mapping": {"A": 0}},
  )

  with pytest.raises(ValueError, match="write_mmcif"):
    export_packed_sample_pdb(overflow_store_path, tmp_path / "overflow.pdb")

  fallback_path = export_packed_sample_pdb(
    overflow_store_path,
    tmp_path / "overflow.pdb",
    fallback_mmcif=True,
  )
  assert fallback_path == tmp_path / "overflow.cif"
  assert fallback_path.exists()
  reparsed = read_fampnn_pdb(fallback_path)
  assert reparsed.residue_index.tolist() == [10000]

  # Blank-chain PDB formatting via packed_atom37_to_pdb_text succeeds through proxide.write_pdb
  blank_text = packed_atom37_to_pdb_text(
    {
      "packed_atom37_xyz": xyz,
      "atom37_mask": mask,
      "sequences": np.array([[0]], dtype=np.int32),
      "residue_index": np.array([1], dtype=np.int32),
      "chain_index": np.array([0], dtype=np.int32),
      "attrs": {"chain_id_mapping": {" ": 0}},
    },
  )
  assert "ATOM      1  N   ALA     1" in blank_text

  # Legacy Zarr v2 fixture remains readable by read_pack_residues_store
  v2_path = tmp_path / "legacy_v2.zarr"
  grp = zarr.open_group(str(v2_path), mode="w", zarr_format=2)
  grp.attrs.update({"chain_id_mapping": {"A": 0}})
  grp.create_array("packed_atom37_xyz", data=xyz)
  grp.create_array("atom37_mask", data=mask)
  grp.create_array("sequences", data=np.array([[0]], dtype=np.int32))
  grp.create_array("psce", data=np.zeros((1, 1, 37), dtype=np.float32))
  grp.create_array("residue_index", data=np.array([1], dtype=np.int32))
  grp.create_array("chain_index", data=np.array([0], dtype=np.int32))
  grp.create_array("packed_mask", data=np.array([1], dtype=np.int8))
  loaded_v2 = read_pack_residues_store(v2_path)
  np.testing.assert_array_equal(loaded_v2["packed_atom37_xyz"], xyz)


def test_pack_compile_key_and_row_compile_key_never_raises(tmp_path: Path) -> None:
  pdb_path = _write_multichain_pdb(tmp_path / "peptide_pocket.pdb")
  rows = _plan(
    tmp_path,
    PackResiduesUnit(
      label="P1p_E",
      structure=str(pdb_path),
      mutations={"B7": "E"},
      num_scn_steps=4,
    ),
  )
  assert row_compile_key(rows[0]) == (PACK_RESIDUES_TASK, "fampnn", "fampnn_0_3", 10, 4)
  assert row_compile_key({"task": PACK_RESIDUES_TASK, "unit_spec": {}}) is None
  assert row_compile_key({"task": "unknown_task", "unit_spec": {}}) is None


def test_pack_residues_blank_chain_s_churn_and_runtime_guards(
  tmp_path: Path,
  patched_fampnn_load: FAMPNNModel,
) -> None:
  """Blank-chain selectors, s_churn > 0, missing O atom, and runtime guards work cleanly."""
  del patched_fampnn_load
  # Single blank-chain peptide with residue 7 missing backbone O atom.
  lines = [
    "ATOM      1  N   SER     6      10.000   0.000   0.000  1.00 10.00           N",
    "ATOM      2  CA  SER     6      11.400   0.000   0.000  1.00 10.00           C",
    "ATOM      3  C   SER     6      12.000   1.200   0.000  1.00 10.00           C",
    "ATOM      4  O   SER     6      11.400   2.300   0.000  1.00 10.00           O",
    "ATOM      5  CB  SER     6      11.800  -1.100   0.900  1.00 10.00           C",
    "ATOM      6  N   SER     7      13.300   1.200   0.000  1.00 10.00           N",
    "ATOM      7  CA  SER     7      14.100   2.400   0.000  1.00 10.00           C",
    "ATOM      8  C   SER     7      15.500   2.100   0.000  1.00 10.00           C",
    "TER",
    "END",
  ]
  blank_pdb = tmp_path / "blank_chain.pdb"
  blank_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")

  res = resolve_pack_targets(blank_pdb, {"7": "K"})
  assert res["fixed_pos_scn"] == "6"

  local_ckpt = tmp_path / "local.eqx.zst"
  local_ckpt.write_bytes(b"weights-v1")
  rows = _plan(
    tmp_path,
    PackResiduesUnit(
      label="blank_k",
      structure=str(blank_pdb),
      mutations={"7": "K"},
      num_samples=1,
      num_scn_steps=3,
      s_churn=0.5,
      model_local_path=str(local_ckpt),
    ),
  )
  execute_manifest(_manifest(tmp_path, rows, "m_blank.json"))
  store = read_pack_residues_store(rows[0]["output_h5_path"])
  assert store["packed_atom37_xyz"].shape == (1, 2, 37, 3)

  payload = dict(rows[0]["unit_spec"])
  with pytest.raises(ValueError, match="num_scn_steps must be >= 1"):
    execute_pack_residues_unit({**payload, "num_scn_steps": 0}, tmp_path / "p1")
  with pytest.raises(ValueError, match="single-structure inputs list"):
    execute_pack_residues_unit({**payload, "inputs": []}, tmp_path / "p2")
  local_ckpt.write_bytes(b"weights-v2")
  with pytest.raises(ValueError, match="model_local_path_sha256"):
    execute_pack_residues_unit(payload, tmp_path / "p3")
