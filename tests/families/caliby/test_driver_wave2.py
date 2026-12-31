# ruff: noqa: S101
"""Wave 2 unit tests for CalibyDriver (#3288, #3121, #3240, #3123, #3124, #3239, #3242, #3243)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.families.caliby.driver import (
  CalibyDriver,
  CalibyPrepared,
  _CalibyStages,
  _derive_sample_key,
  _derive_struct_key,
  _load_caliby_eqx,
  _potts_21_with_graph,
  _prepare_structure,
  _resolve_sampling_temperatures,
)
from aminx.families.caliby.model import CalibyModel
from aminx.families.caliby.potts import (
  AMINX21_ALPHABET,
  aggregate_ensemble_potts_params,
  slice_potts_params,
)
from aminx.families.caliby.sidechain_diffusion import (
  AF2_BB_IDXS,
  CalibySidechainMLP,
)
from aminx.host.family_driver import FamilyBatch
from aminx.run.options import CalibyOptions
from aminx.run.specs import SamplingSpecification


def _format_pdb_atom(
  serial: int,
  atom_name: str,
  resname: str,
  chain: str,
  resseq: int,
  xyz: tuple[float, float, float],
  *,
  rec: str = "ATOM",
  occ: float = 1.0,
) -> str:
  name_col = f" {atom_name:<3s}" if len(atom_name) < 4 else atom_name[:4]
  x, y, z = xyz
  return (
    f"{rec:<6s}{serial:5d} {name_col} {resname:>3s} {chain:1s}{resseq:4d}    "
    f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f} 20.00           C  "
  )


def _write_test_pdb(
  path: Path,
  residues: list[tuple[str, int, str, dict[str, tuple[float, float, float]], str]],
) -> Path:
  """Write a minimal PDB with arbitrary chain order, residue IDs, and heavy atoms."""
  lines: list[str] = []
  serial = 1
  for chain, resseq, resname, atoms, rec in residues:
    for atom_name, xyz in atoms.items():
      lines.append(_format_pdb_atom(serial, atom_name, resname, chain, resseq, xyz, rec=rec))
      serial += 1
  lines.append("END")
  path.write_text("\n".join(lines) + "\n", encoding="utf-8")
  return path


def _bb_atoms(cx: float, cy: float = 0.0, cz: float = 0.0) -> dict[str, tuple[float, float, float]]:
  return {
    "N": (cx - 1.46, cy + 0.1, cz - 0.2),
    "CA": (cx, cy, cz),
    "C": (cx + 0.54, cy + 1.42, cz + 0.15),
    "O": (cx + 1.75, cy + 1.65, cz + 0.35),
  }


def _toy_potts_model(seed: int = 42) -> CalibyModel:
  return CalibyModel(
    num_encoder_layers=1,
    num_decoder_layers=1,
    key=jax.random.PRNGKey(seed),
  )


def _toy_packer_model(seed: int = 42) -> CalibySidechainMLP:
  return CalibySidechainMLP(
    depth=1,
    num_encoder_layers=1,
    num_decoder_layers=1,
    key=jax.random.PRNGKey(seed),
  )


def test_knob_semantics_caliby_seed_contract(tmp_path: Path) -> None:
  """Verify deterministic JAX fold_in seed contract and zero collisions across idx/t_idx >= 100 (#3243, #3121(2))."""
  # 1. Collision-freedom of chained fold_in vs old additive (seed + idx * 100 + t_idx)
  base_key = jax.random.PRNGKey(0)
  k_old_collision_a = _derive_sample_key(base_key, seed=0, idx=1, t_idx=0)
  k_old_collision_b = _derive_sample_key(base_key, seed=0, idx=0, t_idx=100)
  assert not np.array_equal(np.asarray(k_old_collision_a), np.asarray(k_old_collision_b))

  k_seed_idx_a = _derive_struct_key(base_key, seed=1, idx=0)
  k_seed_idx_b = _derive_struct_key(base_key, seed=0, idx=1)
  assert not np.array_equal(np.asarray(k_seed_idx_a), np.asarray(k_seed_idx_b))

  # 2. Deterministic reproducibility & distinctness across seeds on Potts sampling,
  #    Gaussian ensembles, and Atom37 sidechain packing.
  pdb_path = _write_test_pdb(
    tmp_path / "seed_test.pdb",
    [
      ("A", i + 1, "ALA", {**_bb_atoms(3.8 * i), "CB": (3.8 * i, -1.2, 0.5)}, "ATOM")
      for i in range(6)
    ],
  )
  prep = _prepare_structure(pdb_path, None)
  batch = FamilyBatch(input_indices=(0,), arrays={"prepared": (prep,)}, skipped=(), lengths=(6,))

  potts_model = _toy_potts_model()
  opts_potts = CalibyOptions(
    potts_sweeps=8,
    ensemble_conformers=3,
    ensemble_noise_std=0.25,
    potts_temperature=1.0,
  )

  def _run_potts(seed: int) -> dict[str, np.ndarray]:
    spec = SimpleNamespace(
      caliby=opts_potts,
      random_seed=seed,
      num_samples=4,
      temperature=None,
      sequences_to_score=None,
    )
    out = _CalibyStages(potts_model, spec, "sample")(
      batch,
      chunk_start=0,
      chunk_count=spec.num_samples,
      scalar_dropout=False,
      dropout_key=jax.random.PRNGKey(13),
    )
    return {k: np.asarray(v) for k, v in out.items()}

  p1_a = _run_potts(7)
  p1_b = _run_potts(7)
  p2 = _run_potts(8)
  np.testing.assert_array_equal(p1_a["sequences"], p1_b["sequences"])
  np.testing.assert_array_equal(p1_a["energy"], p1_b["energy"])
  assert not np.array_equal(p1_a["sequences"], p2["sequences"])

  packer = _toy_packer_model()
  opts_pack = CalibyOptions(checkpoint_id="caliby_packer_010", packer_num_steps=4)

  def _run_pack(seed: int) -> np.ndarray:
    spec = SimpleNamespace(
      checkpoint_id="caliby_packer_010",
      caliby=opts_pack,
      random_seed=seed,
      sequences_to_score=None,
    )
    out = _CalibyStages(packer, spec, "sample")(
      batch,
      chunk_start=0,
      chunk_count=1,
      scalar_dropout=False,
      dropout_key=jax.random.PRNGKey(13),
    )
    return np.asarray(out["packed_atom37_xyz"])

  pk1_a = _run_pack(7)
  pk1_b = _run_pack(7)
  pk2 = _run_pack(8)
  np.testing.assert_array_equal(pk1_a, pk1_b)
  assert float(np.max(np.abs(pk1_a - pk2))) > 1e-4


def test_prepare_structure_preserves_chain_order_real_res_id_drops_gaps_and_extracts_atom14_atom37(
  tmp_path: Path,
) -> None:
  """Verify upgraded _prepare_structure (#3124 Caliby half) on multi-chain PDB with gaps & sidechains."""
  trp_atoms = {
    **_bb_atoms(0.0),
    "CB": (0.2, -1.5, 0.3),
    "CG": (0.5, -2.6, 0.8),
    "CD1": (1.6, -3.1, 1.2),
    "CD2": (-0.4, -3.5, 1.1),
    "NE1": (1.4, -4.3, 1.8),
    "CE2": (0.1, -4.6, 1.7),
    "CE3": (-1.7, -3.6, 0.9),
    "CZ2": (-0.6, -5.7, 2.2),
    "CZ3": (-2.4, -4.7, 1.4),
    "CH2": (-1.9, -5.8, 2.0),
  }
  arg_atoms = {
    **_bb_atoms(3.8),
    "CB": (4.0, -1.4, -0.3),
    "CG": (4.5, -2.5, -0.9),
    "CD": (4.8, -3.7, -0.2),
    "NE": (5.2, -4.8, -0.9),
    "CZ": (5.6, -5.9, -0.4),
    "NH1": (5.7, -6.1, 0.9),
    "NH2": (5.9, -6.9, -1.2),
  }
  # Unresolved residue missing backbone C (must be dropped via RemoveUnresolvedTokens semantics)
  incomplete_atoms = {
    "N": (7.0, 0.0, 0.0),
    "CA": (7.6, 0.0, 0.0),
  }
  mse_atoms = {
    **_bb_atoms(11.4),
    "CB": (11.6, -1.4, 0.2),
    "CG": (12.1, -2.5, 0.6),
    "SD": (12.5, -3.9, -0.1),
    "CE": (13.0, -4.9, 0.9),
  }
  ala_atoms = {**_bb_atoms(15.2), "CB": (15.4, -1.3, -0.4)}

  # Chain B deliberately appears BEFORE chain A, with non-contiguous res_ids (10, 15, [18 dropped], 22)
  pdb_path = _write_test_pdb(
    tmp_path / "multichain_gap.pdb",
    [
      ("B", 10, "TRP", trp_atoms, "ATOM"),
      ("B", 15, "ARG", arg_atoms, "ATOM"),
      ("B", 18, "GLY", incomplete_atoms, "ATOM"),
      ("B", 22, "MSE", mse_atoms, "HETATM"),
      ("A", 50, "ALA", ala_atoms, "ATOM"),
    ],
  )

  prep = _prepare_structure(pdb_path, None)

  # 4 resolved residues kept (incomplete res B:18 dropped; NO synthetic NaN gap rows for 11..14, 16..21)
  assert prep.atom23_xyz.shape == (4, 23, 3)
  assert np.all(np.isfinite(prep.atom23_xyz))
  np.testing.assert_array_equal(prep.token_mask, np.ones((4,), dtype=np.float32))

  # Chain order preserved: B then A (NOT alphabetically re-sorted to A then B)
  assert prep.chain_ids == ("B", "B", "B", "A")
  np.testing.assert_array_equal(prep.asym_id, np.array([0, 0, 0, 1], dtype=np.int32))

  # Real PDB res_id preserved AND 0-based within-chain residue_idx computed for TokenFeatures
  assert prep.pdb_res_id is not None
  np.testing.assert_array_equal(prep.pdb_res_id, np.array([10, 15, 22, 50], dtype=np.int32))
  np.testing.assert_array_equal(prep.residue_idx, np.array([0, 1, 2, 0], dtype=np.int32))

  # Sequence: W, R, M (MSE -> MET), A
  seq_str = "".join(AMINX21_ALPHABET[i] for i in prep.aatype_aminx)
  assert seq_str == "WRMA"

  # Full Atom14 sidechains extracted in atom23_xyz[:, 4:14] and atom14_mask[:, 4:14]
  assert prep.atom14_mask is not None
  assert np.all(prep.atom14_mask[0, :14] == 1.0)  # TRP has all 14 heavy atoms
  np.testing.assert_allclose(prep.atom23_xyz[0, 13], np.array([-1.9, -5.8, 2.0], dtype=np.float32))
  assert np.all(prep.atom14_mask[1, :11] == 1.0)  # ARG has 11 heavy atoms
  assert np.all(prep.atom14_mask[1, 11:] == 0.0)
  np.testing.assert_allclose(prep.atom23_xyz[1, 10], np.array([5.9, -6.9, -1.2], dtype=np.float32))

  # Unconditional MPNN conditioning mask remains backbone-only (0..3) so s7 parity is preserved
  assert np.all(prep.atom23_mask[:, :4] == 1.0)
  assert np.all(prep.atom23_mask[:, 4:] == 0.0)

  # Full Atom37 coordinates & mask populated including high-index TRP CH2 (slot 28) & ARG NH2 (slot 30)
  assert prep.atom37_xyz is not None
  assert prep.atom37_mask is not None
  assert prep.atom37_xyz.shape == (4, 37, 3)
  assert prep.atom37_mask[0, 28] == 1.0
  np.testing.assert_allclose(prep.atom37_xyz[0, 28], np.array([-1.9, -5.8, 2.0], dtype=np.float32))
  assert prep.atom37_mask[1, 30] == 1.0
  np.testing.assert_allclose(prep.atom37_xyz[1, 30], np.array([5.9, -6.9, -1.2], dtype=np.float32))

  # Also check real 1ubq.pdb parses cleanly with full sidechains and 0-based residue_idx
  ubq_pdb = Path(__file__).resolve().parents[2] / "data" / "1ubq.pdb"
  ubq = _prepare_structure(ubq_pdb, None)
  assert ubq.atom23_xyz.shape == (76, 23, 3)
  assert ubq.pdb_res_id is not None
  np.testing.assert_array_equal(ubq.pdb_res_id, np.arange(1, 77, dtype=np.int32))
  np.testing.assert_array_equal(ubq.residue_idx, np.arange(76, dtype=np.int32))
  assert ubq.atom14_mask is not None
  assert float(ubq.atom14_mask[:, 4:].sum()) > 100.0


def test_conformer_file_ensemble_wiring_alignment_and_aggregation(tmp_path: Path) -> None:
  """Verify multi-PDB conformer-file ensembles (#3239) including alignment validation & mask intersection."""
  pdb0 = _write_test_pdb(
    tmp_path / "conf0.pdb",
    [("A", i + 1, "ALA", _bb_atoms(3.8 * i), "ATOM") for i in range(6)],
  )
  pdb1 = _write_test_pdb(
    tmp_path / "conf1.pdb",
    [("A", i + 1, "VAL", _bb_atoms(3.8 * i + 0.15, cy=0.1), "ATOM") for i in range(6)],
  )
  pdb_misaligned_res = _write_test_pdb(
    tmp_path / "conf_bad_res.pdb",
    [("A", i + 2, "ALA", _bb_atoms(3.8 * i + 0.15), "ATOM") for i in range(6)],
  )
  pdb_misaligned_chain = _write_test_pdb(
    tmp_path / "conf_bad_chain.pdb",
    [
      ("A", 1, "ALA", _bb_atoms(0.0), "ATOM"),
      ("A", 2, "ALA", _bb_atoms(3.8), "ATOM"),
      ("A", 3, "ALA", _bb_atoms(7.6), "ATOM"),
      ("B", 1, "ALA", _bb_atoms(11.4), "ATOM"),
      ("B", 2, "ALA", _bb_atoms(15.2), "ATOM"),
      ("B", 3, "ALA", _bb_atoms(19.0), "ATOM"),
    ],
  )

  drv = CalibyDriver()

  # 1. Default use_primary_res_type=True copies conformer 0 residue types (ALA) onto conformer 1
  spec_primary = SimpleNamespace(
    inputs=[[pdb0, pdb1]],
    caliby=CalibyOptions(potts_sweeps=6, use_primary_res_type=True),
    random_seed=5,
    num_samples=3,
    temperature=None,
    sequences_to_score=None,
  )
  batch_primary = next(iter(drv.batches(spec_primary)))
  prep_primary = batch_primary.arrays["prepared"][0]
  assert isinstance(prep_primary, CalibyPrepared)
  assert prep_primary.conformers is not None
  assert len(prep_primary.conformers) == 2
  np.testing.assert_array_equal(
    prep_primary.conformers[1].aatype_aminx,
    prep_primary.conformers[0].aatype_aminx,
  )

  # 2. use_primary_res_type=False preserves conformer 1's own sequence (VAL)
  spec_keep = SimpleNamespace(
    inputs=[[pdb0, pdb1]],
    caliby=CalibyOptions(potts_sweeps=6, use_primary_res_type=False),
    random_seed=5,
    num_samples=3,
    temperature=None,
    sequences_to_score=None,
  )
  prep_keep = next(iter(drv.batches(spec_keep))).arrays["prepared"][0]
  assert prep_keep.conformers is not None
  assert not np.array_equal(
    prep_keep.conformers[1].aatype_aminx,
    prep_keep.conformers[0].aatype_aminx,
  )

  # 3. Misaligned residue_idx / pdb_res_id or asym_id raises unless ensemble_ignore_res_idx_mismatch=True
  for bad_pdb, match_text in (
    (pdb_misaligned_res, "Residue index mismatch"),
    (pdb_misaligned_chain, "Chain ID mismatch"),
  ):
    with pytest.raises(ValueError, match=match_text):
      _prepare_structure(
        [pdb0, bad_pdb],
        SimpleNamespace(caliby=CalibyOptions(ensemble_ignore_res_idx_mismatch=False)),
      )
    ok_prep = _prepare_structure(
      [pdb0, bad_pdb],
      SimpleNamespace(caliby=CalibyOptions(ensemble_ignore_res_idx_mismatch=True)),
    )
    assert ok_prep.conformers is not None
    assert len(ok_prep.conformers) == 2

  # 4. Potts ensemble aggregation via lax.map matches manual mean and intersects node masks
  model = _toy_potts_model()
  h_ens, j_ens, e_idx_ens, mask_i_ens, mask_ij_ens = _potts_21_with_graph(
    model,
    prep_primary,
    CalibyOptions(),
    key=jax.random.PRNGKey(0),
  )
  assert e_idx_ens is None  # dense ensemble graph
  np.testing.assert_array_equal(np.asarray(mask_i_ens), np.ones((6,), dtype=np.float32))
  assert mask_ij_ens.shape == (6, 6)

  # Verify against manual conformer-by-conformer evaluation
  h_manual = []
  j_manual = []
  for conf in prep_primary.conformers:
    out_c = model(
      jnp.asarray(conf.atom23_xyz),
      jnp.asarray(conf.atom23_mask),
      jnp.asarray(conf.token_mask),
      jnp.asarray(conf.residue_idx),
      jnp.asarray(conf.token_idx),
      jnp.asarray(conf.asym_id),
      jnp.asarray(conf.entity_id),
      jnp.asarray(conf.sym_id),
    )
    h_manual.append(out_c.h_32)
    j_manual.append(out_c.j_32)
  h_ref_32, j_ref_32 = aggregate_ensemble_potts_params(jnp.stack(h_manual), jnp.stack(j_manual))
  h_ref_21, j_ref_21 = slice_potts_params(h_ref_32, j_ref_32, to_aminx_alphabet=True)
  np.testing.assert_allclose(np.asarray(h_ens), np.asarray(h_ref_21), atol=1e-5, rtol=1e-5)
  np.testing.assert_allclose(np.asarray(j_ens), np.asarray(j_ref_21), atol=1e-5, rtol=1e-5)

  # 5. Intersection node mask: masking residue 2 in conformer 1 zeroes residue 2 in mask_i_ens & h_ens
  conf1_masked = prep_primary.conformers[1]._replace(
    token_mask=np.array([1.0, 1.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float32),
  )
  prep_masked = prep_primary._replace(conformers=(prep_primary.conformers[0], conf1_masked))
  h_m, j_m, _, mask_i_m, mask_ij_m = _potts_21_with_graph(
    model,
    prep_masked,
    CalibyOptions(),
    key=jax.random.PRNGKey(0),
  )
  assert float(mask_i_m[2]) == 0.0
  assert float(jnp.max(jnp.abs(h_m[2]))) == 0.0
  assert float(jnp.max(jnp.abs(j_m[2, :]))) == 0.0
  assert float(jnp.max(jnp.abs(mask_ij_m[2, :]))) == 0.0

  # 6. End-to-end sample and score:energy stages succeed on conformer-file batch
  sample_out = drv.stages(spec_primary, "sample", model)(
    batch_primary,
    chunk_start=0,
    chunk_count=spec_primary.num_samples,
    scalar_dropout=False,
    dropout_key=jax.random.PRNGKey(0),
  )
  assert sample_out["sequences"].shape == (1, 3, 1, 6)
  assert sample_out["energy"].shape == (1, 3, 1)
  assert int(jnp.sum(sample_out["sequences"] == 20)) == 0


def test_packer_driver_returns_atom37_and_reads_manifest_metadata(tmp_path: Path) -> None:
  """Verify driver packer returns packed_atom37_xyz (B, L, 37, 3) and _load_caliby_eqx reads manifest (#3240)."""
  pdb_path = _write_test_pdb(
    tmp_path / "pack.pdb",
    [("A", i + 1, "TRP", _bb_atoms(3.8 * i), "ATOM") for i in range(5)],
  )
  prep = _prepare_structure(pdb_path, None)
  batch = FamilyBatch(input_indices=(0,), arrays={"prepared": (prep,)}, skipped=(), lengths=(5,))

  packer = _toy_packer_model()
  drv = CalibyDriver()
  spec = SimpleNamespace(
    checkpoint_id="caliby_packer_010",
    caliby=CalibyOptions(checkpoint_id="caliby_packer_010", packer_num_steps=4),
    random_seed=11,
    sequences_to_score=None,
  )
  schema = drv.result_schema(spec, "sample")
  assert set(schema) == {"sequences", "packed_atom37_xyz"}
  assert "packed_atom23_xyz" not in schema

  out = drv.stages(spec, "sample", packer)(
    batch,
    chunk_start=0,
    chunk_count=1,
    scalar_dropout=False,
    dropout_key=jax.random.PRNGKey(3),
  )
  assert set(out) == {"sequences", "packed_atom37_xyz"}
  packed = np.asarray(out["packed_atom37_xyz"])
  assert packed.shape == (1, 5, 37, 3)
  assert np.all(np.isfinite(packed))
  # Backbone N, CA, C, O at Atom37 slots (0, 1, 2, 4) match input backbone coordinates
  np.testing.assert_allclose(
    packed[0][:, list(AF2_BB_IDXS), :],
    prep.atom23_xyz[:, :4, :],
    atol=1e-5,
  )

  # Verify _load_caliby_eqx reads use_multichain_encoding, s_min, s_max, rho from manifest.json
  packer_ref = CalibySidechainMLP(
    depth=2,
    num_encoder_layers=1,
    num_decoder_layers=1,
    model_version=0,
    update_decoder_edges=True,
    has_w_out=True,
    sigma_data=0.64,
    s_min=0.02,
    s_max=60.0,
    rho=5.5,
    key=jax.random.PRNGKey(77),
  )
  eqx_path = tmp_path / "caliby_packer_010.eqx"
  eqx.tree_serialise_leaves(eqx_path, packer_ref)
  manifest = {
    "checkpoint_id": "caliby_packer_010",
    "family": "caliby",
    "kind": "packer",
    "model_version": 0,
    "in_channels": 230,
    "out_channels": 99,
    "depth": 2,
    "num_encoder_layers": 1,
    "num_decoder_layers": 1,
    "update_decoder_edges": True,
    "has_w_out": True,
    "sigma_data": 0.64,
    "use_multichain_encoding": True,
    "s_min": 0.02,
    "s_max": 60.0,
    "rho": 5.5,
  }
  eqx_path.with_suffix(".manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

  loaded = _load_caliby_eqx(eqx_path, "caliby_packer_010")
  assert isinstance(loaded, CalibySidechainMLP)
  assert loaded.mpnn.features.embeddings.use_multichain_encoding is True
  assert loaded.s_min == pytest.approx(0.02)
  assert loaded.s_max == pytest.approx(60.0)
  assert loaded.rho == pytest.approx(5.5)
  assert loaded.sigma_data == pytest.approx(0.64)
  np.testing.assert_allclose(
    np.asarray(loaded.x_embedder.weight),
    np.asarray(packer_ref.x_embedder.weight),
  )


def test_default_sampling_specification_uses_caliby_potts_temperature() -> None:
  """Unset SamplingSpecification temperature resolves to 0.01 (not ProteinMPNN's 0.1)."""
  default_spec = SamplingSpecification(inputs=(), model_family="caliby", checkpoint_id="caliby")
  assert default_spec.temperature == (0.01,)  # unset is stored as potts_temperature
  assert _resolve_sampling_temperatures(default_spec, CalibyOptions()) == [0.01]
  assert _resolve_sampling_temperatures(default_spec, CalibyOptions(potts_temperature=0.05)) == [
    0.05
  ]

  explicit_spec = SamplingSpecification(
    inputs=(),
    model_family="caliby",
    checkpoint_id="caliby",
    temperature=0.2,
  )
  assert _resolve_sampling_temperatures(explicit_spec, CalibyOptions()) == [0.2]

  with pytest.raises(ValueError, match="Conflicting Caliby sampling temperatures"):
    _resolve_sampling_temperatures(explicit_spec, CalibyOptions(potts_temperature=0.05))

  sweep_spec = SamplingSpecification(
    inputs=(),
    model_family="caliby",
    checkpoint_id="caliby",
    temperature=(0.01, 0.2),
  )
  assert _resolve_sampling_temperatures(sweep_spec, CalibyOptions(potts_temperature=0.05)) == [
    0.01,
    0.2,
  ]
