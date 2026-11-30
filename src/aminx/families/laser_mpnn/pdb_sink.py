"""Write one LASEr sample as a full-atom PDB through ``proxide.write_pdb``.

Divergences from upstream LASErMPNN (``~/repos/LASErMPNN/run_inference.py``).

Upstream ``output_protein_structure`` (the writer ``run_inference`` calls) sets
the B-factor to ``softmax(sequence_logits)`` gathered at the sampled token, one
value per residue, repeated across that residue's atoms. A missing tensor
becomes 1. Fixed positions (``--fix_beta``) still use that probability of the
kept token; the input B-factor of 1.0 is only the fix flag, not the written
column. Occupancy is 1.0. ``output_ligand_structure`` does not set betas. The
unused ``output_protein_structure_numpy`` writes 1.0 on every protein atom.

This writer follows that probability rule, including at positions the user
fixed, and writes ligand B-factors as 0.0. Further divergences:

- His is always HIE, as upstream; the residue name stays ``HIS``. Every
  histidine loses HD1.
- A disulfide-bonded cysteine loses HG when its SG is strictly under 2.5 Å
  from another cysteine SG in the same structure.
- Heavy-width output gets that cleanup but no backbone amide N-H. Upstream
  always protonates. Protonated output appends backbone ``H`` after the
  residue's other atoms when the imputed coordinate is finite.
- Atom order within a residue is dataset slot order, not IUPAC order. The
  backbone ``H``, when present, is last.
- Ligand coordinates are the input coordinates, not the noised backbone.
  Noncanonical methyl caps are synthetic and are not written.
- B-factors print with the PDB column's two decimals.
- Residue names are the canonical name of the sampled letter (``X`` is
  ``UNK``, histidine is ``HIS``). Input residue names are not preserved.
  A residue skipped because its backbone N, CA or C is missing is absent,
  which leaves a gap in the residue numbering.
- UNK (X) residues name their two alpha hydrogens HA2/HA3; upstream labels
  them CB/HA (alanine's names on glycine geometry).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from jaxtyping import Float, Int
from proxide import write_pdb
from proxide.core.containers import Protein

from aminx.families.laser_mpnn.featurize import (
  LASER_ALPHABET,
  MAX_ATOMS,
  MAX_PROTONATED_ATOMS,
  LaserFeatures,
  canonical_resname,
  residue_atom_names,
)
from aminx.families.laser_mpnn.hydrogens_out import cleanup_titratable, impute_backbone_nh

_MAX_PDB_ATOMS = 99_999
_Provenance = Literal["none", "sidecar"]


def _name_table(*, protonated: bool) -> np.ndarray:
  width = MAX_PROTONATED_ATOMS if protonated else MAX_ATOMS
  table = np.full((len(LASER_ALPHABET), width), "", dtype=object)
  for index, letter in enumerate(LASER_ALPHABET):
    names = residue_atom_names(letter, protonated=protonated)
    table[index, : len(names)] = names
  return table


_HEAVY_NAMES = _name_table(protonated=False)
_PROTONATED_NAMES = _name_table(protonated=True)
_RESNAMES = np.array([canonical_resname(letter) for letter in LASER_ALPHABET], dtype=object)


def _first_character(names: np.ndarray) -> np.ndarray:
  """Element letter of each atom name. Dataset names start with that letter."""
  wide = np.asarray(names, dtype="U8")
  characters = wide.view(np.dtype("<U1")).reshape(wide.shape[0], -1)
  return characters[:, 0]


def _blank_to_space(codes: tuple[str, ...]) -> np.ndarray:
  raw = np.asarray(codes, dtype=object)
  text = np.array([str(code) for code in raw.tolist()], dtype="U1")
  return np.where(text == "", " ", text)


def _check_layout(
  features: LaserFeatures,
  sequence: np.ndarray,
  xyz: np.ndarray,
  probability: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
  if xyz.ndim != 3 or xyz.shape[-1] != 3:
    msg = f"coords must be (L, atom, 3), got {xyz.shape}"
    raise ValueError(msg)
  length, width, _three = xyz.shape
  if sequence.shape != (length,) or probability.shape != (length,):
    msg = f"sequence {sequence.shape} and probability {probability.shape} must both be ({length},)"
    raise ValueError(msg)
  resnums = int(np.asarray(features.pdb_resnums).shape[0])
  if resnums != length:
    msg = f"pdb_resnums length {resnums} does not match sequence length {length}"
    raise ValueError(msg)
  phi_psi = np.asarray(features.phi_psi_angles)
  if phi_psi.shape != (length, 2):
    msg = f"phi_psi_angles shape {phi_psi.shape} != ({length}, 2)"
    raise ValueError(msg)
  # ``build_rotamers(..., add_nonrotatable_hydrogens=True)`` pads one NaN column
  # past the protonated name table. Drop it. A finite value there is not an atom.
  if width == MAX_PROTONATED_ATOMS + 1:
    if bool(np.isfinite(xyz[:, -1, :]).any()):
      msg = f"protonated width {width} sentinel column holds a finite coordinate"
      raise ValueError(msg)
    return _PROTONATED_NAMES, xyz[:, :-1]
  if width == MAX_PROTONATED_ATOMS:
    return _PROTONATED_NAMES, xyz
  if width == MAX_ATOMS:
    return _HEAVY_NAMES, xyz
  msg = f"atom width {width} is neither heavy ({MAX_ATOMS}) nor protonated ({MAX_PROTONATED_ATOMS})"
  raise ValueError(msg)


def _with_backbone_nh(
  names: np.ndarray,
  xyz: np.ndarray,
  present: np.ndarray,
  nh: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Append one backbone ``H`` column. A non-finite NH is not an atom."""
  if nh is None:
    return names, xyz, present
  amide = np.asarray(nh, dtype=np.float32)
  finite = np.isfinite(amide).all(axis=-1)
  return (
    np.concatenate([names, np.full((names.shape[0], 1), "H", dtype=object)], axis=1),
    np.concatenate([xyz, amide[:, None, :]], axis=1),
    np.concatenate([present, finite[:, None]], axis=1),
  )


def _protein_rows(
  features: LaserFeatures,
  sequence: np.ndarray,
  xyz: np.ndarray,
  probability: np.ndarray,
  table: np.ndarray,
  nh: np.ndarray | None = None,
) -> tuple[np.ndarray, ...]:
  names = np.asarray(table[sequence], dtype=object)
  present = np.isfinite(xyz).all(axis=-1)
  names, xyz, present = _with_backbone_nh(names, xyz, present, nh)
  if bool((present & (names == "")).any()):
    msg = "a placed atom has no dataset name"
    raise ValueError(msg)
  flat_present = present.reshape(-1)
  counts = present.sum(axis=1).astype(np.int64, copy=False)
  return (
    names.reshape(-1)[flat_present],
    xyz.reshape(-1, 3)[flat_present].astype(np.float32, copy=False),
    np.repeat(_RESNAMES[sequence], counts),
    np.repeat(np.asarray(features.pdb_chain_ids, dtype=object), counts),
    np.repeat(np.asarray(features.pdb_resnums, dtype=np.int64), counts),
    np.repeat(_blank_to_space(features.pdb_icodes), counts),
    np.repeat(probability, counts).astype(np.float32, copy=False),
  )


def _append_real_ligand(
  features: LaserFeatures,
  rows: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, ...]:
  names, xyz, res_names, chains, resindex, insertion, b_factors = rows
  ligand_xyz = np.asarray(features.ligand_coords, dtype=np.float32)
  synthetic = np.asarray(features.ligand_synthetic, dtype=np.bool_)
  if ligand_xyz.shape[0] != synthetic.shape[0]:
    msg = "ligand_synthetic does not match ligand_coords"
    raise ValueError(msg)
  real = ~synthetic
  ligand_xyz = ligand_xyz[real]
  if ligand_xyz.size and not bool(np.isfinite(ligand_xyz).all()):
    msg = "ligand coordinates are non-finite"
    raise ValueError(msg)
  if ligand_xyz.shape[0] == 0:
    elements = _first_character(names)
    hetero = np.zeros(names.shape[0], dtype=np.bool_)
    return (names, xyz, res_names, chains, resindex, insertion, b_factors, elements, hetero)
  ligand_names = np.asarray(features.ligand_atom_names, dtype=object)[real]
  ligand_elements = np.asarray(features.ligand_elements, dtype=object)[real]
  if bool((ligand_names == "").any() or (ligand_elements == "").any()):
    msg = "a ligand atom is missing its name or element"
    raise ValueError(msg)
  return (
    np.concatenate([names, ligand_names]),
    np.concatenate([xyz, ligand_xyz]),
    np.concatenate([res_names, np.asarray(features.ligand_res_names, dtype=object)[real]]),
    np.concatenate([chains, np.asarray(features.ligand_chain_ids, dtype=object)[real]]),
    np.concatenate([resindex, np.asarray(features.ligand_resnums, dtype=np.int64)[real]]),
    np.concatenate([insertion, _blank_to_space(features.ligand_icodes)[real]]),
    np.concatenate([b_factors, np.zeros(ligand_xyz.shape[0], dtype=np.float32)]),
    np.concatenate([_first_character(names), ligand_elements.astype(str)]),
    np.concatenate(
      [
        np.zeros(names.shape[0], dtype=np.bool_),
        np.ones(ligand_xyz.shape[0], dtype=np.bool_),
      ],
    ),
  )


def _as_protein(rows: tuple[np.ndarray, ...]) -> Protein:
  names, xyz, res_names, chains, resindex, insertion, b_factors, elements, hetero = rows
  chain_ids = np.unique(np.asarray(chains, dtype=str))
  chain_index = np.searchsorted(chain_ids, np.asarray(chains, dtype=str)).astype(np.int32)
  n_atoms = int(xyz.shape[0])
  return Protein(
    coordinates=np.zeros((n_atoms, 37, 3), dtype=np.float32),
    aatype=np.zeros((n_atoms,), dtype=np.int32),
    residue_index=resindex.astype(np.int32, copy=False),
    chain_index=chain_index,
    format="Full",
    full_coordinates=xyz,
    atom_names=names.tolist(),
    res_names=res_names.tolist(),
    atom_res_index=resindex.astype(np.int32, copy=False),
    elements=elements.tolist(),
    atom_chain_ids=np.asarray(chains, dtype=str).tolist(),
    chain_ids=chain_ids.tolist(),
    b_factors=b_factors,
    occupancies=np.ones((n_atoms,), dtype=np.float32),
    insertion_codes=insertion.astype(str).tolist(),
    hetero=hetero,
  )


def build_full_protein(
  features: LaserFeatures,
  laser_sequence: Int[np.ndarray, " L"],
  coords: Float[np.ndarray, "L atom xyz"],
  token_prob: Float[np.ndarray, " L"],
) -> Protein:
  """Full-layout ``Protein`` for one sample. No I/O. NaN slots are dropped."""
  sequence = np.asarray(laser_sequence, dtype=np.int64)
  xyz = np.asarray(coords)
  probability = np.asarray(token_prob, dtype=np.float32)
  table, xyz = _check_layout(features, sequence, xyz, probability)
  length = int(sequence.shape[0])
  phi = np.asarray(features.phi_psi_angles[:, :1], dtype=np.float32)
  batch = np.zeros(length, dtype=np.int64)
  cleaned = cleanup_titratable(xyz, sequence, batch)
  nh = None
  if table is _PROTONATED_NAMES:
    nh = impute_backbone_nh(xyz, sequence, phi, dtype=np.float32)
  rows = _protein_rows(features, sequence, cleaned, probability, table, nh)
  return _as_protein(_append_real_ligand(features, rows))


def write_sample_pdb(
  features: LaserFeatures,
  laser_sequence: Int[np.ndarray, " L"],
  coords: Float[np.ndarray, "L atom xyz"],
  token_prob: Float[np.ndarray, " L"],
  path: Path,
  *,
  structure_id: str,
  provenance: _Provenance,
) -> None:
  """Write ``path`` in place. A proxide ``ValueError`` is re-raised with ``structure_id``."""
  protein = build_full_protein(features, laser_sequence, coords, token_prob)
  destination = Path(path)
  destination.parent.mkdir(parents=True, exist_ok=True)
  try:
    write_pdb(
      protein,
      destination,
      record_type="source",
      insertion_codes="write",
      provenance=provenance,
    )
  except ValueError as exc:
    msg = f"{structure_id}: {exc}"
    raise ValueError(msg) from exc
