# ruff: noqa: S101
"""Tests for CHARMM histidine (HSD/HSE/HSP) and terminal oxygen (OT1/OT2) normalization (#3505)."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

from unittest.mock import patch

import numpy as np
import pytest
from proxide.chem.residues import restype_order_with_x
from proxide.core.containers import atom_order
from proxide.ops.dataset import create_protein_dataset

from aminx.host.prep import _proxide_parse_kwargs, prep_protein_stream_and_model
from aminx.io.charmm import (
  normalize_cif_charmm_text,
  normalize_pdb_charmm_text,
  normalized_charmm_inputs,
  normalized_charmm_path,
)
from aminx.io.parsing import parse_structure
from aminx.run.specs import SamplingSpecification
from aminx.utils.aa_convert import af_to_mpnn

_AF_HIS = restype_order_with_x["H"]
_AF_ALA = restype_order_with_x["A"]
_O_ATOM37_IDX = atom_order["O"]

# 4-residue peptide: ALA1 - HSD2 - HSE3 - HSP4(OT1, OT2)
_CHARMM_PDB = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  CB  ALA A   1       1.986  -0.760  -1.210  1.00  0.00           C
ATOM      6  N   HSD A   2       3.320   1.520   0.000  1.00  0.00           N
ATOM      7  CA  HSD A   2       3.970   2.820   0.000  1.00  0.00           C
ATOM      8  C   HSD A   2       5.480   2.700   0.000  1.00  0.00           C
ATOM      9  O   HSD A   2       6.050   1.610   0.000  1.00  0.00           O
ATOM     10  CB  HSD A   2       3.500   3.650   1.200  1.00  0.00           C
ATOM     11  N   HSE A   3       6.120   3.860   0.000  1.00  0.00           N
ATOM     12  CA  HSE A   3       7.570   3.900   0.000  1.00  0.00           C
ATOM     13  C   HSE A   3       8.100   5.330   0.000  1.00  0.00           C
ATOM     14  O   HSE A   3       7.350   6.300   0.000  1.00  0.00           O
ATOM     15  CB  HSE A   3       8.100   3.140  -1.210  1.00  0.00           C
ATOM     16  N   HSP A   4       9.410   5.430   0.000  1.00  0.00           N
ATOM     17  CA  HSP A   4      10.060   6.730   0.000  1.00  0.00           C
ATOM     18  C   HSP A   4      11.570   6.610   0.000  1.00  0.00           C
ATOM     19  OT1 HSP A   4      12.140   5.520   0.000  1.00  0.00           O
ATOM     20  OT2 HSP A   4      12.180   7.700   0.000  1.00  0.00           O
ATOM     21  CB  HSP A   4       9.590   7.560   1.200  1.00  0.00           C
TER      22      HSP A   4
END
"""

_STANDARD_PDB = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  CB  ALA A   1       1.986  -0.760  -1.210  1.00  0.00           C
ATOM      6  N   HIS A   2       3.320   1.520   0.000  1.00  0.00           N
ATOM      7  CA  HIS A   2       3.970   2.820   0.000  1.00  0.00           C
ATOM      8  C   HIS A   2       5.480   2.700   0.000  1.00  0.00           C
ATOM      9  O   HIS A   2       6.050   1.610   0.000  1.00  0.00           O
ATOM     10  CB  HIS A   2       3.500   3.650   1.200  1.00  0.00           C
ATOM     11  N   HIS A   3       6.120   3.860   0.000  1.00  0.00           N
ATOM     12  CA  HIS A   3       7.570   3.900   0.000  1.00  0.00           C
ATOM     13  C   HIS A   3       8.100   5.330   0.000  1.00  0.00           C
ATOM     14  O   HIS A   3       7.350   6.300   0.000  1.00  0.00           O
ATOM     15  CB  HIS A   3       8.100   3.140  -1.210  1.00  0.00           C
ATOM     16  N   HIS A   4       9.410   5.430   0.000  1.00  0.00           N
ATOM     17  CA  HIS A   4      10.060   6.730   0.000  1.00  0.00           C
ATOM     18  C   HIS A   4      11.570   6.610   0.000  1.00  0.00           C
ATOM     19  O   HIS A   4      12.140   5.520   0.000  1.00  0.00           O
ATOM     20  OXT HIS A   4      12.180   7.700   0.000  1.00  0.00           O
ATOM     21  CB  HIS A   4       9.590   7.560   1.200  1.00  0.00           C
TER      22      HIS A   4
END
"""

_CHARMM_CIF = """\
data_charmm
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
ATOM 1  N N   . ALA A 1 1 ?  0.000  0.000  0.000 1.00 0.00 1 ALA A N   1
ATOM 2  C CA  . ALA A 1 1 ?  1.458  0.000  0.000 1.00 0.00 1 ALA A CA  1
ATOM 3  C C   . ALA A 1 1 ?  2.009  1.420  0.000 1.00 0.00 1 ALA A C   1
ATOM 4  O O   . ALA A 1 1 ?  1.251  2.390  0.000 1.00 0.00 1 ALA A O   1
ATOM 5  C CB  . ALA A 1 1 ?  1.986 -0.760 -1.210 1.00 0.00 1 ALA A CB  1
ATOM 6  N N   . HSD A 1 2 ?  3.320  1.520  0.000 1.00 0.00 2 HSD A N   1
ATOM 7  C CA  . HSD A 1 2 ?  3.970  2.820  0.000 1.00 0.00 2 HSD A CA  1
ATOM 8  C C   . HSD A 1 2 ?  5.480  2.700  0.000 1.00 0.00 2 HSD A C   1
ATOM 9  O O   . HSD A 1 2 ?  6.050  1.610  0.000 1.00 0.00 2 HSD A O   1
ATOM 10 C CB  . HSD A 1 2 ?  3.500  3.650  1.200 1.00 0.00 2 HSD A CB  1
ATOM 11 N N   . HSE A 1 3 ?  6.120  3.860  0.000 1.00 0.00 3 HSE A N   1
ATOM 12 C CA  . HSE A 1 3 ?  7.570  3.900  0.000 1.00 0.00 3 HSE A CA  1
ATOM 13 C C   . HSE A 1 3 ?  8.100  5.330  0.000 1.00 0.00 3 HSE A C   1
ATOM 14 O O   . HSE A 1 3 ?  7.350  6.300  0.000 1.00 0.00 3 HSE A O   1
ATOM 15 C CB  . HSE A 1 3 ?  8.100  3.140 -1.210 1.00 0.00 3 HSE A CB  1
ATOM 16 N N   . HSP A 1 4 ?  9.410  5.430  0.000 1.00 0.00 4 HSP A N   1
ATOM 17 C CA  . HSP A 1 4 ? 10.060  6.730  0.000 1.00 0.00 4 HSP A CA  1
ATOM 18 C C   . HSP A 1 4 ? 11.570  6.610  0.000 1.00 0.00 4 HSP A C   1
ATOM 19 O OT1 . HSP A 1 4 ? 12.140  5.520  0.000 1.00 0.00 4 HSP A OT1 1
ATOM 20 O OT2 . HSP A 1 4 ? 12.180  7.700  0.000 1.00 0.00 4 HSP A OT2 1
ATOM 21 C CB  . HSP A 1 4 ?  9.590  7.560  1.200 1.00 0.00 4 HSP A CB  1
#
"""

_STANDARD_CIF = (
  _CHARMM_CIF.replace("HSD", "HIS")
  .replace("HSE", "HIS")
  .replace("HSP", "HIS")
  .replace("OT1", "O  ")
  .replace("OT2", "OXT")
)


def _runner_spec() -> SimpleNamespace:
  return SimpleNamespace(chain_id=None, model=None, altloc=None, topology=None)


@pytest.mark.parametrize(
  ("ext", "charmm_text", "standard_text"),
  [
    (".pdb", _CHARMM_PDB, _STANDARD_PDB),
    (".cif", _CHARMM_CIF, _STANDARD_CIF),
  ],
  ids=["pdb", "cif"],
)
def test_proxide_parse_structure_normalizes_charmm_names(
  tmp_path: Path,
  ext: str,
  charmm_text: str,
  standard_text: str,
) -> None:
  charmm_path = tmp_path / f"charmm{ext}"
  standard_path = tmp_path / f"standard{ext}"
  charmm_path.write_text(charmm_text, encoding="utf-8")
  standard_path.write_text(standard_text, encoding="utf-8")

  charmm_prot = parse_structure(charmm_path)
  std_prot = parse_structure(standard_path)

  assert charmm_prot.source == str(charmm_path)
  assert np.asarray(charmm_prot.aatype).tolist() == [_AF_ALA, _AF_HIS, _AF_HIS, _AF_HIS]
  assert np.asarray(af_to_mpnn(np.asarray(charmm_prot.aatype))).tolist() == (
    np.asarray(af_to_mpnn(np.asarray(std_prot.aatype))).tolist()
  )
  # Terminal residue keeps backbone O from OT1 with matching coordinates.
  assert float(np.asarray(charmm_prot.atom_mask)[3, _O_ATOM37_IDX]) == 1.0
  np.testing.assert_allclose(
    np.asarray(charmm_prot.coordinates)[3, _O_ATOM37_IDX],
    np.array([12.140, 5.520, 0.000], dtype=np.float32),
    atol=1e-4,
  )
  np.testing.assert_array_equal(np.asarray(charmm_prot.atom_mask), np.asarray(std_prot.atom_mask))
  np.testing.assert_allclose(
    np.asarray(charmm_prot.coordinates),
    np.asarray(std_prot.coordinates),
    atol=1e-6,
  )


@pytest.mark.parametrize(
  ("ext", "charmm_text", "standard_text"),
  [
    (".pdb", _CHARMM_PDB, _STANDARD_PDB),
    (".cif", _CHARMM_CIF, _STANDARD_CIF),
  ],
  ids=["pdb", "cif"],
)
def test_runner_dataset_path_normalizes_charmm_names(
  tmp_path: Path,
  ext: str,
  charmm_text: str,
  standard_text: str,
) -> None:
  """The host/prep.py runner path normalizes CHARMM inputs before proxide parses them."""
  charmm_path = tmp_path / f"charmm{ext}"
  standard_path = tmp_path / f"standard{ext}"
  charmm_path.write_text(charmm_text, encoding="utf-8")
  standard_path.write_text(standard_text, encoding="utf-8")

  parse_kwargs = _proxide_parse_kwargs(_runner_spec())
  with normalized_charmm_inputs([str(charmm_path)], chain_id=parse_kwargs.get("chain_id")) as (
    norm_inputs,
    _,
  ):
    charmm_ds = create_protein_dataset(
      norm_inputs,
      batch_size=1,
      parse_kwargs=dict(parse_kwargs),
      max_length=8,
      use_electrostatics=False,
      use_vdw=False,
    )
  std_ds = create_protein_dataset(
    [str(standard_path)],
    batch_size=1,
    parse_kwargs=dict(parse_kwargs),
    max_length=8,
    use_electrostatics=False,
    use_vdw=False,
  )
  charmm_batch = next(iter(charmm_ds))
  std_batch = next(iter(std_ds))

  assert np.asarray(charmm_batch.aatype)[0, :4].tolist() == [_AF_ALA, _AF_HIS, _AF_HIS, _AF_HIS]
  assert float(np.asarray(charmm_batch.atom_mask)[0, 3, _O_ATOM37_IDX]) == 1.0
  np.testing.assert_allclose(
    np.asarray(charmm_batch.coordinates)[0, :4],
    np.asarray(std_batch.coordinates)[0, :4],
    atol=1e-6,
  )


def test_standard_inputs_are_not_rewritten(tmp_path: Path) -> None:
  std_pdb = tmp_path / "standard.pdb"
  std_cif = tmp_path / "standard.cif"
  std_pdb.write_text(_STANDARD_PDB, encoding="utf-8")
  std_cif.write_text(_STANDARD_CIF, encoding="utf-8")

  assert normalize_pdb_charmm_text(_STANDARD_PDB) == (_STANDARD_PDB, False)
  assert normalize_cif_charmm_text(_STANDARD_CIF) == (_STANDARD_CIF, False)

  for path in (std_pdb, std_cif):
    with normalized_charmm_path(path) as (resolved, changed):
      assert resolved == path
      assert changed is False

  raw_list = [str(std_pdb), str(std_cif)]
  with normalized_charmm_inputs(raw_list) as (norm_inputs, _):
    assert norm_inputs is raw_list


def test_hetatm_ligand_ot1_ot2_preserved_on_text_normalizers() -> None:
  pdb_with_lig = _CHARMM_PDB.replace(
    "END\n",
    "HETATM   23  OT1 LIG A 100      20.000  20.000  20.000  1.00  0.00           O\nEND\n",
  )
  norm_pdb, changed_pdb = normalize_pdb_charmm_text(pdb_with_lig)
  assert changed_pdb is True
  assert "HETATM   23  OT1 LIG A 100" in norm_pdb
  assert "ATOM     19  O   HIS A   4" in norm_pdb
  assert "ATOM     20  OXT HIS A   4" in norm_pdb

  cif_with_lig = _CHARMM_CIF.replace(
    "#\n",
    "HETATM 22 O OT1 . LIG A 2 100 ? 20.000 20.000 20.000 1.00 0.00 100 LIG A OT1 1\n#\n",
  )
  norm_cif, changed_cif = normalize_cif_charmm_text(cif_with_lig)
  assert changed_cif is True
  assert "HETATM 22 O OT1 . LIG A 2 100" in norm_cif
  assert "ATOM 19 O O . HIS A 1 4" in norm_cif
  assert "ATOM 20 O OXT . HIS A 1 4" in norm_cif


def test_normalized_charmm_inputs_handles_stringio_and_chain_dict(tmp_path: Path) -> None:
  charmm_path = tmp_path / "charmm.pdb"
  charmm_path.write_text(_CHARMM_PDB, encoding="utf-8")

  chain_map = {str(charmm_path): "A"}
  with normalized_charmm_inputs([str(charmm_path)], chain_id=chain_map) as (norm_inputs, norm_map):
    assert norm_inputs[0] != str(charmm_path)
    assert norm_map[norm_inputs[0]] == "A"
    assert str(charmm_path) in norm_map

  stream = io.StringIO(_CHARMM_PDB)
  with normalized_charmm_inputs((stream,)) as (norm_streams, _):
    text = norm_streams[0].read()
    assert "HSD" not in text
    assert "HSE" not in text
    assert "HSP" not in text
    assert "OT1" not in text
    assert "OT2" not in text


@pytest.mark.parametrize(
  ("ext", "charmm_text", "standard_text"),
  [
    (".pdb", _CHARMM_PDB, _STANDARD_PDB),
    (".cif", _CHARMM_CIF, _STANDARD_CIF),
  ],
  ids=["pdb", "cif"],
)
def test_laser_featurizer_normalizes_charmm_and_keeps_terminal_protein(
  tmp_path: Path,
  ext: str,
  charmm_text: str,
  standard_text: str,
) -> None:
  pytest.importorskip("prody", reason="needs the laser extra")
  from aminx.families.laser_mpnn.featurize import LASER_ALPHABET, featurize  # noqa: PLC0415

  charmm_path = tmp_path / f"charmm{ext}"
  standard_path = tmp_path / f"standard{ext}"
  charmm_path.write_text(charmm_text, encoding="utf-8")
  standard_path.write_text(standard_text, encoding="utf-8")

  charmm_feat = featurize(charmm_path)
  std_feat = featurize(standard_path)

  letters = [LASER_ALPHABET[int(i)] for i in charmm_feat.sequence_indices]
  assert letters == ["A", "H", "H", "H"]
  # Zero protein residues routed to the ligand sink.
  assert charmm_feat.ligand_coords.shape == (0, 3)
  assert charmm_feat.ligand_res_names == ()
  assert charmm_feat.ligand_atom_names == ()
  # Terminal residue stays in protein with finite backbone O.
  assert np.isfinite(charmm_feat.backbone_coords[3]).all()
  np.testing.assert_array_equal(charmm_feat.sequence_indices, std_feat.sequence_indices)
  np.testing.assert_allclose(charmm_feat.backbone_coords, std_feat.backbone_coords, atol=1e-6)
  np.testing.assert_allclose(
    charmm_feat.heavy_atom_coords,
    std_feat.heavy_atom_coords,
    atol=1e-6,
    equal_nan=True,
  )


def test_laser_featurizer_keeps_hetatm_ligand_with_ot1_in_sink(tmp_path: Path) -> None:
  pytest.importorskip("prody", reason="needs the laser extra")
  from aminx.families.laser_mpnn.featurize import LASER_ALPHABET, featurize  # noqa: PLC0415

  pdb_with_lig = _CHARMM_PDB.replace(
    "END\n",
    "HETATM   23  OT1 LIG A 100      20.000  20.000  20.000  1.00  0.00           O\nEND\n",
  )
  path = tmp_path / "charmm_lig.pdb"
  path.write_text(pdb_with_lig, encoding="utf-8")

  feat = featurize(path)
  assert [LASER_ALPHABET[int(i)] for i in feat.sequence_indices] == ["A", "H", "H", "H"]
  assert feat.ligand_coords.shape == (1, 3)
  assert feat.ligand_res_names == ("LIG",)
  assert feat.ligand_atom_names == ("OT1",)


@pytest.mark.parametrize(
  ("ext", "charmm_text"),
  [
    (".pdb", _CHARMM_PDB),
    (".cif", _CHARMM_CIF),
  ],
  ids=["pdb", "cif"],
)
def test_prep_protein_stream_and_model_normalizes_charmm(
  tmp_path: Path,
  ext: str,
  charmm_text: str,
) -> None:
  charmm_path = tmp_path / f"charmm{ext}"
  charmm_path.write_text(charmm_text, encoding="utf-8")
  spec = SamplingSpecification(inputs=str(charmm_path), max_length=8)
  with (
    patch("aminx.host.prep.load_model", return_value=SimpleNamespace()),
    patch("aminx.host.prep.eqx.nn.inference_mode", side_effect=lambda m, value: m),
  ):
    protein_iter, _ = prep_protein_stream_and_model(spec)
  batch = next(iter(protein_iter))
  assert np.asarray(batch.aatype)[0, :4].tolist() == [_AF_ALA, _AF_HIS, _AF_HIS, _AF_HIS]
  assert float(np.asarray(batch.atom_mask)[0, 3, _O_ATOM37_IDX]) == 1.0
