"""Regression tests for FAMPNN residue numbering, chain ordering, and gap/mmCIF handling (#3753).

Verifies that ``aminx.families.fampnn.pdb.read_fampnn_pdb`` and ``FAMPNNDriver``:
* preserve input PDB/mmCIF file chain order (never alphabetically re-sorting chains),
* preserve real PDB residue numbering (``res.id[1] + insertion_code_offset`` reset per chain),
* drop gaps cleanly with zero NaN coordinate leakage into features, logits, NLL, or samples,
* handle distinct HETATMs sharing a residue number and interleaved/split residue lines,
* match upstream ``fampnn.data.protein.read_pdb`` directly when local upstream source is present,
* keep single-chain gap-free ``tests/data/1ubq.pdb`` bit-identical.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.families.fampnn.driver import FAMPNNDriver, _prepare_structure
from aminx.families.fampnn.features import FAMPNNProteinFeatures
from aminx.families.fampnn.model import FAMPNNModel
from aminx.families.fampnn.pdb import FampnnStructure, read_fampnn_pdb
from aminx.families.fampnn.sampler import override_masks
from aminx.run.options import FAMPNNOptions
from aminx.run.specs import SamplingSpecification

ROOT = Path(__file__).resolve().parents[3]
UBQ_PDB = ROOT / "tests" / "data" / "1ubq.pdb"
CIF_1BC8 = ROOT / "tests" / "data" / "1BC8.cif"
UPSTREAM_FAMPNN_ROOT = Path(
  os.environ.get("AMINX_FAMPNN_ROOT", str(Path.home() / "repos" / "fampnn")),
)


def _atom_line(
  serial: int,
  name: str,
  resname: str,
  chain: str,
  resseq: int,
  xyz: tuple[float, float, float],
  *,
  record: str = "ATOM",
  icode: str = " ",
  altloc: str = " ",
) -> str:
  atom_field = name.rjust(4) if len(name) == 4 else f" {name:<3s}"
  element = name[0]
  return (
    f"{record:<6s}{serial:5d} {atom_field}{altloc}{resname:>3s} {chain}"
    f"{resseq:4d}{icode}   {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
    f"  1.00 10.00          {element:>2s}"
  )


def _backbone_residue(
  serial: int,
  resname: str,
  chain: str,
  resseq: int,
  origin: tuple[float, float, float],
  *,
  icode: str = " ",
  include_o: bool = True,
  include_cb: bool = False,
) -> tuple[list[str], int]:
  ox, oy, oz = origin
  atoms: list[tuple[str, tuple[float, float, float]]] = [
    ("N", (ox - 1.458, oy, oz)),
    ("CA", (ox, oy, oz)),
    ("C", (ox + 1.525, oy + 0.2, oz)),
  ]
  if include_o:
    atoms.append(("O", (ox + 2.1, oy + 1.25, oz)))
  if include_cb:
    atoms.append(("CB", (ox + 0.5, oy - 1.4, oz + 0.5)))
  lines: list[str] = []
  for name, coords in atoms:
    lines.append(_atom_line(serial, name, resname, chain, resseq, coords, icode=icode))
    serial += 1
  return lines, serial


def _write_multichain_gapped_pdb(path: Path) -> Path:
  """Write a multi-chain PDB with non-alphabetical chains (B then A), gaps, and insertion codes.

  Chain B: resseq 10 (ALA), 12 (GLY, gap 10->12), 15A (SER, icode -> off=1 -> ridx=16),
           20 (VAL, gap 15A->20, off=1 -> ridx=21, missing O atom).
  Chain A: resseq 5 (LEU, off resets to 0 -> ridx=5), 8 (LYS, gap 5->8 -> ridx=8, missing sidechain),
           8A (ASP, icode -> off=1 -> ridx=9), 12 (PHE, gap 8A->12, off=1 -> ridx=13).
  """
  lines: list[str] = []
  serial = 1
  specs = [
    ("B", 10, " ", "ALA", (0.0, 0.0, 0.0), True, True),
    ("B", 12, " ", "GLY", (3.8, 0.2, 0.0), True, False),
    ("B", 15, "A", "SER", (7.6, 0.0, 0.3), True, True),
    ("B", 20, " ", "VAL", (11.4, 0.4, 0.0), False, False),
    ("A", 5, " ", "LEU", (0.0, 8.0, 0.0), True, True),
    ("A", 8, " ", "LYS", (3.8, 8.2, 0.0), True, False),
    ("A", 8, "A", "ASP", (7.6, 8.0, 0.2), True, True),
    ("A", 12, " ", "PHE", (11.4, 8.3, 0.0), True, True),
  ]
  prev_chain = None
  for chain, resseq, icode, resname, origin, inc_o, inc_cb in specs:
    if prev_chain is not None and chain != prev_chain:
      lines.append("TER")
    res_lines, serial = _backbone_residue(
      serial, resname, chain, resseq, origin, icode=icode, include_o=inc_o, include_cb=inc_cb,
    )
    lines.extend(res_lines)
    prev_chain = chain
  lines.append("END")
  path.write_text("\n".join(lines) + "\n", encoding="utf-8")
  return path


def _load_upstream_read_pdb() -> Any:  # noqa: ANN401
  """Import upstream ``fampnn.data.protein.read_pdb`` directly (Biopython + NumPy only, no torch)."""
  if not (UPSTREAM_FAMPNN_ROOT / "fampnn" / "data" / "protein.py").is_file():
    pytest.skip("local upstream fampnn repo not present")
  pytest.importorskip("Bio.PDB")
  root_str = str(UPSTREAM_FAMPNN_ROOT.resolve())
  if root_str not in sys.path:
    sys.path.insert(0, root_str)
  from fampnn.data import protein as upstream_protein  # noqa: PLC0415
  from fampnn.data import residue_constants as upstream_rc  # noqa: PLC0415

  return upstream_protein, upstream_rc


def _assert_matches_upstream_parser(path: Path) -> FampnnStructure:
  """Assert ``read_fampnn_pdb(path)`` matches upstream ``protein.read_pdb(path)`` tensor-for-tensor."""
  upstream_protein, upstream_rc = _load_upstream_read_pdb()
  prot, cmap = upstream_protein.read_pdb(str(path))
  st = read_fampnn_pdb(path)

  assert st.chain_id_mapping == cmap
  np.testing.assert_array_equal(st.aatype, prot.aatype)
  np.testing.assert_array_equal(st.residue_index, prot.residue_index)
  np.testing.assert_array_equal(st.chain_index, prot.chain_index)
  np.testing.assert_array_equal(st.atom37_mask, prot.atom_mask)
  np.testing.assert_array_equal(
    st.atom37_xyz.astype(np.float32),
    prot.atom_positions.astype(np.float32),
  )
  # Reproduce upstream load_feats_from_pdb missing_atom_mask without torch
  ghost = 1.0 - np.asarray(upstream_rc.restype_atom37_mask, dtype=np.float64)[prot.aatype]
  expected_missing = (1.0 - prot.atom_mask) * (1.0 - ghost)
  np.testing.assert_array_equal(st.missing_atom_mask, expected_missing)
  return st


def test_multichain_non_alphabetical_order_and_real_numbering_gapped_icode(tmp_path: Path) -> None:
  """Chain B before A keeps file order; gaps drop cleanly; insertion offsets reset per chain."""
  pdb = _write_multichain_gapped_pdb(tmp_path / "b_then_a_gapped.pdb")
  st = read_fampnn_pdb(pdb)

  # File chain order preserved: B -> 0, A -> 1 (NOT sorted to A -> 0, B -> 1)
  assert list(st.chain_id_mapping.items()) == [("B", 0), ("A", 1)]
  np.testing.assert_array_equal(st.chain_index, np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64))

  # Real PDB residue numbers + per-chain insertion-code offset (no 1..n rebuild, no gap filler rows)
  expected_ridx = np.array([10, 12, 16, 21, 5, 8, 9, 13], dtype=np.int64)
  np.testing.assert_array_equal(st.residue_index, expected_ridx)

  # Zero NaNs anywhere, exact 8 real residues (no NaN gap fillers)
  assert st.atom37_xyz.shape == (8, 37, 3)
  assert bool(np.all(np.isfinite(st.atom37_xyz)))
  assert bool(np.all(np.isfinite(st.atom37_mask)))
  assert bool(np.all(np.isfinite(st.missing_atom_mask)))

  # Driver _prepare_structure preserves all fields and passes chain_id_mapping through
  prep = _prepare_structure(pdb)
  assert prep.chain_id_mapping == {"B": 0, "A": 1}
  np.testing.assert_array_equal(prep.chain_idx, np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32))
  np.testing.assert_array_equal(prep.residue_idx, expected_ridx.astype(np.int32))
  np.testing.assert_array_equal(prep.mask, np.ones((8,), dtype=np.float32))
  assert bool(np.all(np.isfinite(prep.atom37_xyz)))

  # Fixed-position selection honors file-order chain_id_mapping and real residue_index
  aov, sov = override_masks("B10,B16,A5,A13", "B10,A5", prep.chain_id_mapping, prep.residue_idx, prep.chain_idx)
  np.testing.assert_array_equal(np.asarray(aov), np.array([1, 0, 1, 0, 1, 0, 0, 1], dtype=np.float32))
  np.testing.assert_array_equal(np.asarray(sov), np.array([1, 0, 0, 0, 1, 0, 0, 0], dtype=np.float32))


def test_driver_end_to_end_score_and_sample_on_gapped_multichain_pdb_zero_nans(tmp_path: Path) -> None:
  """FAMPNNDriver score:logits, score:nll, and sample run cleanly with zero NaNs on gapped multi-chain PDB."""
  pdb = _write_multichain_gapped_pdb(tmp_path / "b_then_a_gapped.pdb")
  spec = SamplingSpecification(
    inputs=(pdb,),
    model_family="fampnn",
    fampnn=FAMPNNOptions(
      checkpoint_id="fampnn_0_3_cath",
      num_seq_steps=2,
      num_scn_steps=2,
      repack_last=False,
      psce_threshold=None,
      fixed_pos_seq="B10,A5",
      fixed_pos_scn="B10",
    ),
    num_samples=1,
    temperature=0.1,
  )
  drv = FAMPNNDriver()
  batches = list(drv.batches(spec))
  assert len(batches) == 1
  batch = batches[0]
  assert batch.lengths == (8,)
  assert batch.skipped == ()

  key = jax.random.PRNGKey(17)
  model = FAMPNNModel(has_confidence=False, has_f_embedder=True, key=key)

  logits_out = drv.stages(spec, "score:logits", model)(
    batch, chunk_start=0, chunk_count=1, scalar_dropout=False, dropout_key=key,
  )
  assert logits_out["logits"].shape == (1, 8, 21)
  assert bool(jnp.all(jnp.isfinite(logits_out["logits"])))

  nll_out = drv.stages(spec, "score:nll", model)(
    batch, chunk_start=0, chunk_count=1, scalar_dropout=False, dropout_key=key,
  )
  assert nll_out["nll"].shape == (1, 8)
  assert bool(jnp.all(jnp.isfinite(nll_out["nll"])))

  sample_out = drv.stages(spec, "sample", model)(
    batch, chunk_start=0, chunk_count=1, scalar_dropout=False, dropout_key=key,
  )
  assert sample_out["sequences"].shape == (1, 1, 1, 8)
  assert sample_out["logits"].shape == (1, 1, 1, 8, 21)
  assert sample_out["packed_atom37_xyz"].shape == (1, 1, 1, 8, 37, 3)
  assert bool(jnp.all(jnp.isfinite(sample_out["logits"])))
  assert bool(jnp.all(jnp.isfinite(sample_out["packed_atom37_xyz"])))
  # Fixed positions B10 (idx 0) and A5 (idx 4) retain wild-type amino acids
  prep = batch.arrays["prepared"][0]
  sampled_seq = np.asarray(sample_out["sequences"])[0, 0, 0]
  assert int(sampled_seq[0]) == int(prep.aatype_aminx[0])
  assert int(sampled_seq[4]) == int(prep.aatype_aminx[4])


def test_real_residue_numbering_and_chain_boundaries_affect_featurizer(tmp_path: Path) -> None:
  """Relative positional encoding uses real gapped residue_idx and chain_idx rather than 1..n."""
  pdb = _write_multichain_gapped_pdb(tmp_path / "b_then_a_gapped.pdb")
  prep = _prepare_structure(pdb)
  pf = FAMPNNProteinFeatures(edge_features=32, top_k=8, key=jax.random.PRNGKey(5))

  xyz = jnp.asarray(prep.atom37_xyz, dtype=jnp.float32)
  mask = jnp.asarray(prep.mask, dtype=jnp.float32)
  real_ridx = jnp.asarray(prep.residue_idx, dtype=jnp.int32)
  real_cidx = jnp.asarray(prep.chain_idx, dtype=jnp.int32)

  e_real, _ = pf(xyz, mask, real_ridx, real_cidx)
  e_contiguous, _ = pf(xyz, mask, jnp.arange(1, 9, dtype=jnp.int32), real_cidx)
  e_single_chain, _ = pf(xyz, mask, real_ridx, jnp.zeros((8,), dtype=jnp.int32))

  assert bool(jnp.all(jnp.isfinite(e_real)))
  assert float(jnp.max(jnp.abs(e_real - e_contiguous))) > 1e-3
  assert float(jnp.max(jnp.abs(e_real - e_single_chain))) > 1e-3


def test_same_resseq_distinct_hetatm_and_interleaved_chains(tmp_path: Path) -> None:
  """Distinct HETATMs sharing resseq (GOL + MSE) do not collide; interleaved lines merge per residue."""
  het_pdb = tmp_path / "same_resseq_hetatm.pdb"
  het_pdb.write_text(
    "\n".join([
      _atom_line(1, "N", "ALA", "A", 1, (0.0, 0.0, 0.0)),
      _atom_line(2, "CA", "ALA", "A", 1, (1.458, 0.0, 0.0)),
      _atom_line(3, "C1", "GOL", "A", 10, (3.0, 0.0, 0.0), record="HETATM"),
      _atom_line(4, "N", "MSE", "A", 10, (4.0, 0.0, 0.0), record="HETATM"),
      _atom_line(5, "CA", "MSE", "A", 10, (5.458, 0.0, 0.0), record="HETATM"),
      "END",
    ])
    + "\n",
    encoding="utf-8",
  )
  st_het = read_fampnn_pdb(het_pdb)
  assert st_het.aatype.tolist() == [0, 20]  # ALA + MSE (mapped NCAA -> X)
  assert st_het.residue_index.tolist() == [1, 10]

  interleaved_pdb = tmp_path / "interleaved.pdb"
  interleaved_pdb.write_text(
    "\n".join([
      _atom_line(1, "N", "ALA", "B", 10, (0.0, 0.0, 0.0)),
      _atom_line(2, "CA", "ALA", "B", 10, (1.458, 0.0, 0.0)),
      _atom_line(3, "N", "GLY", "A", 1, (5.0, 0.0, 0.0)),
      _atom_line(4, "CA", "GLY", "A", 1, (6.458, 0.0, 0.0)),
      _atom_line(5, "C", "ALA", "B", 10, (2.009, 1.420, 0.0)),
      "END",
    ])
    + "\n",
    encoding="utf-8",
  )
  st_int = read_fampnn_pdb(interleaved_pdb)
  assert list(st_int.chain_id_mapping.items()) == [("B", 0), ("A", 1)]
  assert st_int.residue_index.tolist() == [10, 1]
  assert st_int.chain_index.tolist() == [0, 1]
  assert st_int.atom37_mask[0, 0] == 1.0 and st_int.atom37_mask[0, 1] == 1.0 and st_int.atom37_mask[0, 2] == 1.0


def test_upstream_protein_read_pdb_parity_multichain_gapped_and_edge_cases(tmp_path: Path) -> None:
  """Direct tensor-for-tensor comparison against upstream fampnn.data.protein.read_pdb."""
  gapped_pdb = _write_multichain_gapped_pdb(tmp_path / "gapped_ba.pdb")
  _assert_matches_upstream_parser(gapped_pdb)

  # Same-resseq HETATM (GOL + MSE)
  het_pdb = tmp_path / "het_collision.pdb"
  het_pdb.write_text(
    "\n".join([
      _atom_line(1, "N", "ALA", "B", 10, (0.0, 0.0, 0.0)),
      _atom_line(2, "CA", "ALA", "B", 10, (1.458, 0.0, 0.0)),
      _atom_line(3, "C1", "GOL", "B", 20, (3.0, 0.0, 0.0), record="HETATM"),
      _atom_line(4, "N", "MSE", "B", 20, (4.0, 0.0, 0.0), record="HETATM"),
      _atom_line(5, "CA", "MSE", "B", 20, (5.458, 0.0, 0.0), record="HETATM"),
      "END",
    ])
    + "\n",
    encoding="utf-8",
  )
  _assert_matches_upstream_parser(het_pdb)

  # Interleaved residue atoms across non-alphabetical chains
  interleaved_pdb = tmp_path / "interleaved_ba.pdb"
  interleaved_pdb.write_text(
    "\n".join([
      _atom_line(1, "N", "ALA", "C", 50, (0.0, 0.0, 0.0)),
      _atom_line(2, "CA", "ALA", "C", 50, (1.458, 0.0, 0.0)),
      _atom_line(3, "N", "GLY", "A", 1, (5.0, 0.0, 0.0)),
      _atom_line(4, "CA", "GLY", "A", 1, (6.458, 0.0, 0.0)),
      _atom_line(5, "C", "ALA", "C", 50, (2.009, 1.420, 0.0)),
      "END",
    ])
    + "\n",
    encoding="utf-8",
  )
  _assert_matches_upstream_parser(interleaved_pdb)


def test_mmcif_multichain_and_1bc8_match_upstream(tmp_path: Path) -> None:
  """mmCIF input (1BC8.cif and synthetic multi-chain gapped/icode/multi-model CIF) matches upstream."""
  st_1bc8 = read_fampnn_pdb(CIF_1BC8)
  # 1BC8.cif has DNA chains A, B (skipped residues, preserved in chain_id_mapping) and protein chain C
  assert list(st_1bc8.chain_id_mapping.items()) == [("A", 0), ("B", 1), ("C", 2)]
  assert st_1bc8.aatype.shape == (93,)
  assert bool(np.all(st_1bc8.chain_index == 2))
  assert bool(np.all(np.isfinite(st_1bc8.atom37_xyz)))

  # Synthetic multi-chain non-alphabetical gapped + insertion-code + 2-model mmCIF
  cif_path = tmp_path / "multichain_gapped.cif"
  cif_path.write_text(
    "\n".join([
      "data_test",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.id",
      "_atom_site.type_symbol",
      "_atom_site.label_atom_id",
      "_atom_site.label_alt_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_seq_id",
      "_atom_site.pdbx_PDB_ins_code",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "_atom_site.occupancy",
      "_atom_site.B_iso_or_equiv",
      "_atom_site.auth_seq_id",
      "_atom_site.auth_asym_id",
      "_atom_site.pdbx_PDB_model_num",
      "ATOM 1 N N . ALA B 1 ? 0.000 0.000 0.000 1.00 10.00 10 B 1",
      "ATOM 2 C CA . ALA B 1 ? 1.458 0.000 0.000 1.00 10.00 10 B 1",
      "ATOM 3 N N . GLY B 2 A 3.800 0.000 0.000 1.00 10.00 15 B 1",
      "ATOM 4 C CA . GLY B 2 A 5.258 0.000 0.000 1.00 10.00 15 B 1",
      "ATOM 5 N N . VAL B 3 ? 7.600 0.000 0.000 1.00 10.00 20 B 1",
      "ATOM 6 C CA . VAL B 3 ? 9.058 0.000 0.000 1.00 10.00 20 B 1",
      "ATOM 7 N N . LEU A 1 ? 0.000 8.000 0.000 1.00 10.00 5 A 1",
      "ATOM 8 C CA . LEU A 1 ? 1.458 8.000 0.000 1.00 10.00 5 A 1",
      # Model 2 must be ignored (first model only)
      "ATOM 9 N N . ALA B 1 ? 99.000 99.000 99.000 1.00 10.00 10 B 2",
      "ATOM 10 C CA . ALA B 1 ? 98.000 99.000 99.000 1.00 10.00 10 B 2",
      "#",
    ])
    + "\n",
    encoding="utf-8",
  )
  st_cif = read_fampnn_pdb(cif_path)
  assert list(st_cif.chain_id_mapping.items()) == [("B", 0), ("A", 1)]
  np.testing.assert_array_equal(st_cif.chain_index, np.array([0, 0, 0, 1], dtype=np.int64))
  np.testing.assert_array_equal(st_cif.residue_index, np.array([10, 16, 21, 5], dtype=np.int64))

  _assert_matches_upstream_parser(CIF_1BC8)
  _assert_matches_upstream_parser(cif_path)


def test_1ubq_single_chain_gap_free_stays_bit_identical() -> None:
  """Single-chain gap-free 1ubq.pdb stays 1..76, chain A=0, zero NaNs, bit-identical to upstream."""
  st = read_fampnn_pdb(UBQ_PDB)
  assert st.aatype.shape == (76,)
  assert st.chain_id_mapping == {"A": 0}
  np.testing.assert_array_equal(st.residue_index, np.arange(1, 77, dtype=np.int64))
  np.testing.assert_array_equal(st.chain_index, np.zeros((76,), dtype=np.int64))
  assert bool(np.all(np.isfinite(st.atom37_xyz)))

  prep = _prepare_structure(UBQ_PDB)
  assert prep.atom37_xyz.shape == (76, 37, 3)
  np.testing.assert_array_equal(prep.residue_idx, np.arange(1, 77, dtype=np.int32))
  np.testing.assert_array_equal(prep.chain_idx, np.zeros((76,), dtype=np.int32))
  assert prep.chain_id_mapping == {"A": 0}

  _assert_matches_upstream_parser(UBQ_PDB)


def test_altloc_smallest_conformer_wins_over_file_order(tmp_path: Path) -> None:
  """Altloc B emitted before A still selects A (matching Biopython DisorderedAtom sorting)."""
  pdb_path = tmp_path / "altloc_b_before_a.pdb"
  pdb_path.write_text(
    "\n".join([
      _atom_line(1, "N", "ALA", "A", 1, (0.0, 0.0, 0.0)),
      _atom_line(2, "CA", "ALA", "A", 1, (9.0, 9.0, 9.0), altloc="B"),
      _atom_line(3, "CA", "ALA", "A", 1, (1.458, 0.0, 0.0), altloc="A"),
      _atom_line(4, "C", "ALA", "A", 1, (2.0, 1.4, 0.0)),
      # Duplicate altloc 'A' keeps the later record (matching DisorderedAtom.disordered_add).
      _atom_line(5, "O", "ALA", "A", 1, (3.0, 2.0, 0.0), altloc="A"),
      _atom_line(6, "O", "ALA", "A", 1, (3.5, 2.5, 0.0), altloc="A"),
      "END",
    ])
    + "\n",
    encoding="utf-8",
  )
  st_pdb = read_fampnn_pdb(pdb_path)
  np.testing.assert_allclose(st_pdb.atom37_xyz[0, 1], [1.458, 0.0, 0.0], atol=1e-6)
  np.testing.assert_allclose(st_pdb.atom37_xyz[0, 4], [3.5, 2.5, 0.0], atol=1e-6)
  _assert_matches_upstream_parser(pdb_path)

  cif_path = tmp_path / "altloc_b_before_a.cif"
  cif_path.write_text(
    "\n".join([
      "data_altloc",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.id",
      "_atom_site.type_symbol",
      "_atom_site.label_atom_id",
      "_atom_site.label_alt_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_seq_id",
      "_atom_site.pdbx_PDB_ins_code",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "_atom_site.occupancy",
      "_atom_site.B_iso_or_equiv",
      "_atom_site.auth_seq_id",
      "_atom_site.auth_asym_id",
      "_atom_site.pdbx_PDB_model_num",
      "ATOM 1 N N . ALA A 1 ? 0.000 0.000 0.000 1.00 10.00 1 A 1",
      "ATOM 2 C CA B ALA A 1 ? 9.000 9.000 9.000 0.50 10.00 1 A 1",
      "ATOM 3 C CA A ALA A 1 ? 1.458 0.000 0.000 0.50 10.00 1 A 1",
      "ATOM 4 C C . ALA A 1 ? 2.000 1.400 0.000 1.00 10.00 1 A 1",
      "#",
    ])
    + "\n",
    encoding="utf-8",
  )
  st_cif = read_fampnn_pdb(cif_path)
  np.testing.assert_allclose(st_cif.atom37_xyz[0, 1], [1.458, 0.0, 0.0], atol=1e-6)
  _assert_matches_upstream_parser(cif_path)
