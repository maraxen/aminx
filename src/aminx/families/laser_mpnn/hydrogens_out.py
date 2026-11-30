"""Backbone amide H and titratable-H cleanup for the LASEr PDB sink.

Upstream ``RotamerBuilder.impute_backbone_nh_coords`` and
``cleanup_titratable_hydrogens`` (``utils/build_rotamers.py``). The working
dtype defaults to float32. Inputs are cast before the angle constants are
built, and the 120 degree angle is converted in that dtype.

The sink passes LASEr alphabet indices (``laser_of[sequence]``), so residue
letters come from ``LASER_ALPHABET``.
"""

from __future__ import annotations

import numpy as np
from jaxtyping import Float, Int

from aminx.families.laser_mpnn.featurize import (
  LASER_ALPHABET,
  _extend,  # same NeRF extension upstream extend_coordinates uses
  residue_atom_names,
)

_FloatDtype = np.dtype[np.floating] | type[np.floating]
_PRO = LASER_ALPHABET.index("P")
_CYS = LASER_ALPHABET.index("C")
_HIS = LASER_ALPHABET.index("H")
_UNK = LASER_ALPHABET.index("X")
_GLY = LASER_ALPHABET.index("G")
_SG = residue_atom_names("C", protonated=False).index("SG")
_HG = residue_atom_names("C", protonated=False).index("HG")
_HD1 = residue_atom_names("H", protonated=False).index("HD1")


def _working_dtype(dtype: _FloatDtype) -> np.dtype[np.floating]:
  resolved = np.dtype(dtype)
  if resolved.kind != "f":
    msg = f"dtype must be floating, got {resolved}"
    raise TypeError(msg)
  return resolved


def impute_backbone_nh(
  fa_coords: Float[np.ndarray, "L atom xyz"],
  laser_index: Int[np.ndarray, " L"],
  phi_deg: Float[np.ndarray, "L 1"],
  *,
  dtype: _FloatDtype = np.float32,
) -> Float[np.ndarray, "L xyz"]:
  """Backbone amide H from parents C, CA, N.

  Bond length is 1 angstrom, the angle is 120 degrees, and the dihedral is
  ``phi + 180``. Proline is NaN. A NaN phi stays NaN, which drops chain starts
  and chain breaks.
  """
  working = _working_dtype(dtype)
  scalar = working.type
  coords = np.asarray(fa_coords, dtype=working)
  phi = np.asarray(phi_deg, dtype=working)
  if phi.ndim == 1:
    phi = phi.reshape(-1, 1)
  if phi.shape[-1] != 1:
    msg = f"phi_deg must be (L,) or (L, 1), got {phi.shape}"
    raise ValueError(msg)
  length = int(coords.shape[0])
  if phi.shape[0] != length:
    msg = f"phi length {phi.shape[0]} does not match coordinates {length}"
    raise ValueError(msg)
  if length == 0:
    return np.zeros((0, 3), dtype=working)
  parents = np.stack((coords[:, 2], coords[:, 1], coords[:, 0]), axis=1)
  bond = np.full((length, 1), scalar(1.0), dtype=working)
  angle = np.full(
    (length, 1),
    np.deg2rad(np.asarray(scalar(120), dtype=working)),
    dtype=working,
  )
  dihedral = np.deg2rad(phi + scalar(180))
  placed = np.asarray(_extend(parents, bond, angle, dihedral, working), dtype=working)
  output = np.full((length, 3), np.nan, dtype=working)
  keep = np.asarray(laser_index, dtype=np.int64).reshape(-1) != _PRO
  output[keep] = placed[keep]
  return output


def cleanup_titratable(
  fa_coords: Float[np.ndarray, "L atom xyz"],
  laser_index: Int[np.ndarray, " L"],
  batch_indices: Int[np.ndarray, " L"],
  *,
  cys_cutoff: float = 2.5,
) -> Float[np.ndarray, "L atom xyz"]:
  """Copy of ``fa_coords`` with disulfide HG and every histidine HD1 removed.

  A cysteine loses HG when its SG is strictly closer than ``cys_cutoff`` to
  another cysteine SG in the same batch. The residue itself is excluded. ``X``
  is remapped to ``G`` before the letter tests, matching upstream, and that
  remap does not by itself move any atom.
  """
  coords = np.array(fa_coords, copy=True)
  index = np.asarray(laser_index, dtype=np.int64).reshape(-1).copy()
  batch = np.asarray(batch_indices, dtype=np.int64).reshape(-1)
  if index.shape[0] != coords.shape[0] or batch.shape[0] != coords.shape[0]:
    msg = (
      f"sequence {index.shape[0]} and batch {batch.shape[0]} "
      f"must match coordinate length {coords.shape[0]}"
    )
    raise ValueError(msg)
  index[index == _UNK] = _GLY
  cys_idx = np.flatnonzero(index == _CYS)
  if cys_idx.size:
    # Upstream compares torch.cdist on .float() coordinates, so the cutoff test runs in float32.
    sulfur = np.asarray(coords[cys_idx, _SG], dtype=np.float32)
    delta = sulfur[:, None, :] - sulfur[None, :, :]
    distance = np.linalg.norm(delta, axis=-1)
    same_batch = batch[cys_idx, None] == batch[cys_idx][None, :]
    paired = (distance < cys_cutoff) & ~np.eye(cys_idx.size, dtype=bool) & same_batch
    coords[cys_idx[np.any(paired, axis=-1)], _HG] = np.nan
  coords[index == _HIS, _HD1] = np.nan
  return coords
