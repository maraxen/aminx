"""Caliby family driver for ``score:energy``, ``score:nll``, ``score:logits``, and ``sample``.

Supports all 8 upstream Caliby checkpoints (kept as separate sequence-design and
sidechain-packing runs, matching upstream ``CalibyModel.sample`` vs ``sidechain_pack``):
- 5 Potts checkpoints (``caliby``, ``soluble_caliby``, ``soluble_caliby_v1``,
  ``caliby_distill``, ``soluble_caliby_distill``)
- 3 sidechain diffusion packer checkpoints (``caliby_packer_000``,
  ``caliby_packer_010``, ``caliby_packer_030``)

Seed Contract (``#3243``, ``#3121(2)``)
---------------------------------------
Upstream Caliby seeds PyTorch/NumPy/Python globally via ``L.seed_everything(seed)``.
JAX's functional PRNG cannot reproduce PyTorch random streams bit-for-bit, so
``CalibyDriver`` enforces a deterministic, collision-free JAX key derivation contract
using chained ``jax.random.fold_in`` calls (never additive index offsets):

- Conformer ensemble noise key:
  ``fold_in(fold_in(dropout_key, seed), struct_idx)``
- Potts MCMC sampling key per ``(struct_idx, temp_idx)``:
  ``fold_in(fold_in(fold_in(dropout_key, seed), struct_idx), temp_idx)``
- Sidechain packer ODE prior key per ``struct_idx``:
  ``fold_in(fold_in(dropout_key, seed), struct_idx)``

Identical ``(dropout_key, random_seed)`` and inputs guarantee bitwise-identical outputs
within ``aminx``; distinct seeds, structure indices, or temperature indices (including
``temp_idx >= 100``) yield independent, collision-free PRNG streams.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from alphex import Policy, SpecialKind, convert, known
from proxide.chem.residues import restype_3to1
from xtrax.tiling import AxisSpec

from aminx.families.caliby.constraints import (
  CALIBY_DISTILL_CHECKPOINTS,
  CalibyPosConstraints,
  ResolvedPosConstraints,
  fold_symmetry_pos,
  parse_pos_constraint_csv,
  resolve_pos_constraints,
  unfold_symmetry_pos,
  validate_constraints_for_checkpoint,
)
from aminx.families.caliby.convert import (
  CALIBY_PACKER_CHECKPOINTS,
  convert_caliby_packer_state_dict,
  convert_caliby_potts_state_dict,
)
from aminx.families.caliby.features import CalibyPositionalEncodings
from aminx.families.caliby.model import CalibyModel, CalibyPottsOutput
from aminx.families.caliby.potts import (
  AMINX21_ALPHABET,
  aggregate_ensemble_potts_params,
  compute_caliby_potts_energy,
  generate_gaussian_ensemble,
  slice_potts_params,
)
from aminx.families.caliby.potts_sampler import dense_to_sparse_potts_couplings, sample_potts
from aminx.families.caliby.sidechain_diffusion import (
  EDM_DEFAULT_RHO,
  EDM_DEFAULT_S_MAX,
  EDM_DEFAULT_S_MIN,
  CalibySidechainMLP,
  sample_sidechains_atom37,
)
from aminx.host.bucketing import bucket_ladder
from aminx.host.design_options import (
  REFUSED_BY_EVERY_DRIVER,
  DesignSupport,
  Partial,
  other_family_blocks,
)
from aminx.host.family_driver import FAMILY_DRIVERS, FamilyBatch, FamilyStages, SinkArraySpec
from aminx.host.omit_aa_bias import omit_aa_is_active, omit_letter_indices
from aminx.host.prep import _resolve_driver_checkpoint
from aminx.io.torch_checkpoint import load_restricted_torch_checkpoint
from aminx.io.upstream_pdb import PottsInputError
from aminx.run.options import CalibyOptions

_HANDLED: frozenset[str] = frozenset(
  {
    "sample",
    "score:energy",
    "score:nll",
    "score:logits",
  },
)

_DEFAULT_POTTS_TEMPERATURE = CalibyOptions().potts_temperature
_MPNN_UNKNOWN_IDX = known.MPNN_X_21.specials[SpecialKind.UNKNOWN]

# Standard AF2 Atom37 atom order (matches sidechain_diffusion.AF2_STANDARD_ATOM37_MASK).
_ATOM37_NAMES: tuple[str, ...] = (
  "N",
  "CA",
  "C",
  "CB",
  "O",
  "CG",
  "CG1",
  "CG2",
  "OG",
  "OG1",
  "SG",
  "CD",
  "CD1",
  "CD2",
  "ND1",
  "ND2",
  "OD1",
  "OD2",
  "SD",
  "CE",
  "CE1",
  "CE2",
  "CE3",
  "NE",
  "NE1",
  "NE2",
  "OE1",
  "OE2",
  "CH2",
  "NH1",
  "NH2",
  "OH",
  "CZ",
  "CZ2",
  "CZ3",
  "NZ",
  "OXT",
)
_ATOM37_ORDER: dict[str, int] = {name: i for i, name in enumerate(_ATOM37_NAMES)}

# Standard AF2 Atom14 heavy-atom names per residue type (slots 0..3 are always N, CA, C, O).
_RESTYPE_ATOM14_NAMES: dict[str, tuple[str, ...]] = {
  "ALA": ("N", "CA", "C", "O", "CB"),
  "ARG": ("N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"),
  "ASN": ("N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"),
  "ASP": ("N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"),
  "CYS": ("N", "CA", "C", "O", "CB", "SG"),
  "GLN": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"),
  "GLU": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"),
  "GLY": ("N", "CA", "C", "O"),
  "HIS": ("N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"),
  "ILE": ("N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"),
  "LEU": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"),
  "LYS": ("N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"),
  "MET": ("N", "CA", "C", "O", "CB", "CG", "SD", "CE"),
  "PHE": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
  "PRO": ("N", "CA", "C", "O", "CB", "CG", "CD"),
  "SER": ("N", "CA", "C", "O", "CB", "OG"),
  "THR": ("N", "CA", "C", "O", "CB", "OG1", "CG2"),
  "TRP": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
  "TYR": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"),
  "VAL": ("N", "CA", "C", "O", "CB", "CG1", "CG2"),
  "UNK": ("N", "CA", "C", "O"),
}

# Upstream MaskResiduesWithSpecificUnresolvedAtoms frame atoms (sd_featurizer.py:68-73).
_PROTEIN_FRAME_ATOMS: tuple[str, str, str] = ("N", "CA", "C")


class CalibyPrepared(NamedTuple):
  """Prepared single-structure or conformer-ensemble inputs for Caliby scoring or sampling.

  Attributes
  ----------
  atom23_xyz : np.ndarray
    Atom23 coordinates of shape ``(L, 23, 3)`` carrying full parsed AF2 Atom14 coordinates
    in slots ``0..13`` (backbone ``N, CA, C, O`` in ``0..3`` and heavy sidechain atoms in
    ``4..13``) and zeros in ``14..22``.
  atom23_mask : np.ndarray
    MPNN conditioning mask of shape ``(L, 23)`` (backbone ``N, CA, C, O`` validity in
    ``0..3`` for unconditional design, matching upstream ``atom14_cond_mask``).
  token_mask : np.ndarray
    Token validity mask of shape ``(L,)``.
  residue_idx : np.ndarray
    0-based within-chain residue indices of shape ``(L,)`` for ``CalibyTokenFeatures``
    (matching upstream ``AddWithinChainInstanceResIdx``).
  token_idx : np.ndarray
    Monotonic token indices of shape ``(L,)``.
  asym_id : np.ndarray
    0-based chain IDs of shape ``(L,)`` in input PDB chain appearance order.
  entity_id : np.ndarray
    Entity IDs of shape ``(L,)``.
  sym_id : np.ndarray
    Symmetry IDs of shape ``(L,)``.
  aatype_aminx : np.ndarray
    Wild-type sequence encoded in Aminx 21-token alphabet ``(L,)``.
  aatype_caliby : np.ndarray
    Wild-type sequence encoded in Caliby AF3 21-token alphabet ``(L,)``.
  candidate_sequences_aminx : np.ndarray
    Candidate sequences of shape ``(N_cand, L)`` in Aminx alphabet.
  pdb_res_id : np.ndarray | None
    Real PDB residue sequence numbers (``resseq``) of shape ``(L,)`` when parsed from PDB.
  chain_ids : tuple[str, ...] | None
    Per-token PDB chain identifiers of length ``L`` in input chain appearance order.
  atom14_mask : np.ndarray | None
    Full resolved AF2 Atom14 heavy-atom presence mask of shape ``(L, 14)`` (including
    resolved sidechain atoms in slots ``4..13``).
  atom37_xyz : np.ndarray | None
    Full resolved AF2 Atom37 coordinates of shape ``(L, 37, 3)``.
  atom37_mask : np.ndarray | None
    Full resolved AF2 Atom37 heavy-atom presence mask of shape ``(L, 37)``.
  conformers : tuple[CalibyPrepared, ...] | None
    Optional multi-PDB conformer-file ensemble (with conformer 0 as the primary structure).
  pdb_key : str | None
    Optional PDB/CIF stem without extension for matching ``pos_constraint_csv`` rows.
  """

  atom23_xyz: np.ndarray
  atom23_mask: np.ndarray
  token_mask: np.ndarray
  residue_idx: np.ndarray
  token_idx: np.ndarray
  asym_id: np.ndarray
  entity_id: np.ndarray
  sym_id: np.ndarray
  aatype_aminx: np.ndarray
  aatype_caliby: np.ndarray
  candidate_sequences_aminx: np.ndarray
  pdb_res_id: np.ndarray | None = None
  chain_ids: tuple[str, ...] | None = None
  atom14_mask: np.ndarray | None = None
  atom37_xyz: np.ndarray | None = None
  atom37_mask: np.ndarray | None = None
  conformers: tuple[CalibyPrepared, ...] | None = None
  pdb_key: str | None = None


def _options(spec: Any) -> CalibyOptions:  # noqa: ANN401
  opt = getattr(spec, "caliby", None)
  if opt is None:
    return CalibyOptions()
  return cast("CalibyOptions", opt)


_DEFAULT_CHECKPOINT_ID = "caliby"


def _checkpoint_id(spec: Any) -> str:  # noqa: ANN401
  """Effective Caliby checkpoint id: ``spec.checkpoint_id``, else ``spec.caliby.checkpoint_id``.

  A run that sets neither gets ``caliby``, the Potts default. A run that sets both must set
  them equal.

  Raises
  ------
  ValueError
    If both are set and differ.
  """
  spec_id = getattr(spec, "checkpoint_id", None)
  options_id = _options(spec).checkpoint_id
  if spec_id is not None and options_id is not None and spec_id != options_id:
    msg = (
      f"conflicting Caliby checkpoint ids: spec.checkpoint_id={spec_id!r} but "
      f"spec.caliby.checkpoint_id={options_id!r}; set one of them, or make them equal"
    )
    raise ValueError(msg)
  return str(spec_id or options_id or _DEFAULT_CHECKPOINT_ID)


def _is_packer_checkpoint(spec: Any) -> bool:  # noqa: ANN401
  """Return whether ``spec`` selects a Caliby sidechain packer checkpoint.

  Checkpoint id resolution matches ``CalibyDriver.load`` through :func:`_checkpoint_id`.
  A path whose name contains ``packer`` is also a packer. The default id ``caliby`` stays Potts.
  """
  ckpt_id = _checkpoint_id(spec)
  local = getattr(spec, "model_local_path", None)
  path_name = Path(str(local)).name if local is not None else ""
  return ckpt_id in CALIBY_PACKER_CHECKPOINTS or "packer" in path_name


# Spec fields that constrain decoding but that no Caliby stage reads (verified by rg over
# src/aminx/families/caliby: none of these names is referenced). Setting one would otherwise
# return unconstrained output with no error, so ``load`` refuses the run instead.
# ``omit_aa`` and ``omit_aa_per_position`` are applied by Potts checkpoints and refused on packers.
_UNSUPPORTED_CONSTRAINT_FIELDS: tuple[str, ...] = (
  "fixed_positions",
  "fixed_tokens",
  "fixed_mask",
  "bias",
)

_STANDARD_AA_COUNT = 20
_STANDARD_AA_INDICES: frozenset[int] = frozenset(range(_STANDARD_AA_COUNT))


def _is_set(value: Any) -> bool:  # noqa: ANN401
  return value is not None and not (isinstance(value, (tuple, list, Mapping)) and len(value) == 0)


def _normalize_omit_aa(spec: Any) -> tuple[str, ...]:  # noqa: ANN401
  raw = getattr(spec, "omit_aa", ())
  if raw is None:
    return ()
  if isinstance(raw, str):
    return (raw,)
  return tuple(str(token) for token in raw)


def _normalize_omit_aa_per_position(spec: Any) -> dict[int, str] | None:  # noqa: ANN401
  raw = getattr(spec, "omit_aa_per_position", None)
  if raw is None:
    return None
  merged: dict[int, str] = {}
  for pos, letters in raw.items():
    position = int(pos)
    merged[position] = merged.get(position, "") + str(letters)
  return merged


def _validate_omit_aa(spec: Any, *, is_packer: bool | None = None) -> None:  # noqa: ANN401
  """Validate ``spec.omit_aa`` and ``spec.omit_aa_per_position`` before execution.

  Raises
  ------
  ValueError
    If omit constraints are set on a packer checkpoint, contain an invalid amino acid letter,
    use a negative position index, or omit all 20 standard amino acids at any position.
  """
  omit_aa = _normalize_omit_aa(spec)
  per_position = _normalize_omit_aa_per_position(spec)
  if not omit_aa_is_active(omit_aa, per_position):
    return

  packer = _is_packer_checkpoint(spec) if is_packer is None else is_packer
  if packer:
    active_fields = [
      name
      for name, active in (
        ("omit_aa", any(token for token in omit_aa)),
        ("omit_aa_per_position", bool(per_position)),
      )
      if active
    ]
    msg = (
      f"caliby packer does not apply {', '.join(active_fields)}; sidechain packing keeps the "
      "input sequence fixed. Unset these fields for caliby packer checkpoints."
    )
    raise ValueError(msg)

  global_idxs = set(omit_letter_indices(omit_aa))
  if _STANDARD_AA_INDICES.issubset(global_idxs):
    msg = "omit_aa omits all 20 standard amino acids; at least one amino acid must remain allowed"
    raise ValueError(msg)

  if per_position is not None:
    for position, letters in per_position.items():
      if position < 0:
        msg = f"omit_aa_per_position key {position} must be non-negative"
        raise ValueError(msg)
      pos_idxs = set(omit_letter_indices((letters,)))
      if _STANDARD_AA_INDICES.issubset(global_idxs | pos_idxs):
        msg = (
          f"omit_aa and omit_aa_per_position omit all 20 standard amino acids at position "
          f"{position}; at least one amino acid must remain allowed"
        )
        raise ValueError(msg)


def _build_omit_mask(spec: Any, seq_len: int) -> jax.Array | None:  # noqa: ANN401
  """Build an ``(L, 21)`` boolean mask (``True`` = omitted) in ``AMINX21_ALPHABET`` order.

  Returns ``None`` when neither ``omit_aa`` nor ``omit_aa_per_position`` omits any letter, so
  unconstrained runs keep the exact unmasked code path.

  Raises
  ------
  ValueError
    If any amino acid letter is unknown, any per-position key is outside ``0..seq_len - 1``,
    or all 20 standard amino acids are omitted at any position.
  """
  omit_aa = _normalize_omit_aa(spec)
  per_position = _normalize_omit_aa_per_position(spec)
  if not omit_aa_is_active(omit_aa, per_position):
    return None

  mask = np.zeros((seq_len, len(AMINX21_ALPHABET)), dtype=bool)
  for aa_idx in omit_letter_indices(omit_aa):
    mask[:, aa_idx] = True

  if per_position is not None:
    for position, letters in per_position.items():
      if position < 0 or position >= seq_len:
        msg = f"omit_aa_per_position key {position} is outside 0..{seq_len - 1}"
        raise ValueError(msg)
      for aa_idx in omit_letter_indices((letters,)):
        mask[position, aa_idx] = True

  all_standard_omitted = np.all(mask[:, :_STANDARD_AA_COUNT], axis=-1)
  if np.any(all_standard_omitted):
    bad_positions = np.flatnonzero(all_standard_omitted).tolist()
    msg = (
      f"omit_aa omits all 20 standard amino acids at position(s) {bad_positions}; "
      "at least one amino acid must remain allowed"
    )
    raise ValueError(msg)

  if not np.any(mask):
    return None
  return jnp.asarray(mask, dtype=jnp.bool_)


def _apply_omit_mask(logits: jax.Array, omit_mask: jax.Array | None) -> jax.Array:
  """Mask omitted amino acid logits to ``-inf`` while leaving allowed logits untouched."""
  if omit_mask is None:
    return logits
  return jnp.where(omit_mask, jnp.asarray(-jnp.inf, dtype=logits.dtype), logits)


def _is_distill_checkpoint_id(ckpt_id: str) -> bool:
  """Return whether ``ckpt_id`` identifies a distilled Caliby sequence-design checkpoint."""
  norm = ckpt_id.strip().lower()
  return norm in CALIBY_DISTILL_CHECKPOINTS or "distill" in norm or "student-seq_des" in norm


def _validate_pos_constraint_csv(
  spec: Any,  # noqa: ANN401
  *,
  is_packer: bool | None = None,
) -> dict[str, CalibyPosConstraints] | None:
  """Parse and checkpoint-validate ``CalibyOptions.pos_constraint_csv`` when configured.

  Raises
  ------
  ValueError
    If ``pos_constraint_csv`` is set on a packer checkpoint, fails CSV validation, or sets
    ``fixed_pos_scn`` on a distilled checkpoint (``caliby_distill`` / ``soluble_caliby_distill``).
  """
  csv_path = _options(spec).pos_constraint_csv
  if csv_path is None:
    return None

  packer = _is_packer_checkpoint(spec) if is_packer is None else is_packer
  if packer:
    msg = (
      "caliby packer does not apply pos_constraint_csv; sidechain packing keeps the "
      "input sequence fixed. Unset pos_constraint_csv for caliby packer checkpoints."
    )
    raise ValueError(msg)

  constraints_map = parse_pos_constraint_csv(csv_path)
  validate_constraints_for_checkpoint(constraints_map, _checkpoint_id(spec))
  return constraints_map


def _resolved_atom23_mask(item: CalibyPrepared) -> np.ndarray:
  """Return full resolved Atom23 mask ``(L, 23)`` including Atom14 sidechains in slots ``4..13``."""
  mask = np.asarray(item.atom23_mask, dtype=np.float32).copy()
  if item.atom14_mask is not None:
    n_cols = min(mask.shape[1], item.atom14_mask.shape[1])
    mask[:, :n_cols] = np.maximum(
      mask[:, :n_cols],
      np.asarray(item.atom14_mask[:, :n_cols], dtype=np.float32),
    )
  return mask


def _apply_scn_cond_mask(item: CalibyPrepared, scn_cond_mask: np.ndarray) -> np.ndarray:
  """Build MPNN ``atom23_mask`` revealing sidechain atoms only where ``scn_cond_mask`` is True."""
  resolved_mask = _resolved_atom23_mask(item)
  bb_only = np.zeros_like(resolved_mask)
  bb_only[:, :4] = resolved_mask[:, :4]
  return np.where(scn_cond_mask[:, None], resolved_mask, bb_only).astype(np.float32)


def _resolve_item_constraints(
  item: CalibyPrepared,
  constraints_map: Mapping[str, CalibyPosConstraints] | None,
  ckpt_id: str,
) -> ResolvedPosConstraints | None:
  """Resolve the matching ``pos_constraint_csv`` row onto ``item`` and validate for ``ckpt_id``."""
  if constraints_map is None:
    return None
  if item.pdb_key is None:
    msg = (
      "pos_constraint_csv requires PDB file inputs or CalibyPrepared.pdb_key "
      "to match rows by pdb_key."
    )
    raise ValueError(msg)
  row = constraints_map.get(item.pdb_key)
  if row is None or row.is_empty:
    return None

  chain_ids = (
    item.chain_ids
    if item.chain_ids is not None
    else tuple(chr(ord("A") + int(c)) for c in item.asym_id)
  )
  res_ids = (
    item.pdb_res_id
    if item.pdb_res_id is not None
    else (np.asarray(item.residue_idx, dtype=np.int32) + 1)
  )
  resolved = resolve_pos_constraints(
    row,
    chain_ids=chain_ids,
    residue_idx=res_ids,
    aatype=item.aatype_aminx,
    token_mask=item.token_mask,
    atom23_mask=_resolved_atom23_mask(item),
    alphabet=AMINX21_ALPHABET,
  )
  validate_constraints_for_checkpoint(resolved, ckpt_id)
  return resolved


def _apply_constraints_to_prepared(
  item: CalibyPrepared,
  resolved: ResolvedPosConstraints | None,
) -> CalibyPrepared:
  """Apply resolved ``fixed_pos_scn`` and ``fixed_pos_override_seq`` onto ``CalibyPrepared``."""
  if resolved is None:
    return item

  aa_aminx = np.asarray(resolved.aatype, dtype=np.int32)
  aa_caliby = convert(aa_aminx, known.MPNN_X_21, known.AF_X_21, policy=Policy.RAISE)
  scn_cond_np = np.asarray(resolved.scn_cond_mask, dtype=bool)
  override_np = np.asarray(resolved.override_mask, dtype=bool)
  atom23_mask = (
    np.asarray(resolved.atom_cond_mask, dtype=np.float32)
    if resolved.atom_cond_mask is not None
    else _apply_scn_cond_mask(item, scn_cond_np)
  )

  updated_conformers: tuple[CalibyPrepared, ...] | None = None
  if item.conformers is not None:
    conf_list: list[CalibyPrepared] = []
    for conf in item.conformers:
      conf_mask = _apply_scn_cond_mask(conf, scn_cond_np)
      conf_aa_aminx = np.where(override_np, aa_aminx, conf.aatype_aminx).astype(np.int32)
      conf_aa_caliby = convert(conf_aa_aminx, known.MPNN_X_21, known.AF_X_21, policy=Policy.RAISE)
      conf_list.append(
        conf._replace(
          atom23_mask=conf_mask,
          aatype_aminx=conf_aa_aminx,
          aatype_caliby=conf_aa_caliby,
        ),
      )
    updated_conformers = tuple(conf_list)

  return item._replace(
    atom23_mask=atom23_mask,
    aatype_aminx=aa_aminx,
    aatype_caliby=aa_caliby,
    conformers=updated_conformers,
  )


def _combine_omit_and_restrict_masks(
  spec_omit: jax.Array | None,
  resolved: ResolvedPosConstraints | None,
) -> jax.Array | None:
  """Union ``omit_aa`` / ``omit_aa_per_position`` with ``pos_restrict_aatype`` into one omit mask."""
  if resolved is None:
    return spec_omit

  res_omit_np = np.asarray(resolved.omit_mask, dtype=bool)
  has_res_omit = bool(np.any(res_omit_np))
  if spec_omit is None and not has_res_omit:
    return None

  combined_np = res_omit_np.copy()
  if spec_omit is not None:
    combined_np |= np.asarray(spec_omit, dtype=bool)

  for group in resolved.symmetry_groups:
    grp_idx = list(group)
    combined_np[grp_idx] = np.any(combined_np[grp_idx], axis=0)

  free_mask = np.asarray(resolved.mask_sample, dtype=bool)
  all_banned = free_mask & np.all(combined_np[:, :_STANDARD_AA_COUNT], axis=-1)
  if np.any(all_banned):
    bad_positions = np.flatnonzero(all_banned).tolist()
    msg = (
      f"omit_aa and pos_restrict_aatype ban all 20 standard amino acids at position(s) "
      f"{bad_positions}; at least one amino acid must remain allowed"
    )
    raise ValueError(msg)

  if not np.any(combined_np):
    return None
  return jnp.asarray(combined_np, dtype=jnp.bool_)


def _mpnn_seq_cond_mask(
  resolved: ResolvedPosConstraints | None,
  options: CalibyOptions,
  ckpt_id: str,
) -> jax.Array | None:
  """Return model-level MPNN ``seq_cond_mask`` honoring ``potts_only_cond`` and distill rules.

  Matches upstream ``atom_mpnn_denoiser.py:168-176``: when ``potts_only_cond=True`` or the
  checkpoint is distilled (``caliby_distill`` / ``soluble_caliby_distill`` / ``student-seq_des``),
  model-level sequence conditioning is zeroed out (returning ``None``) while Potts-level fixed
  sequence constraints remain active.
  """
  if resolved is None:
    return None
  if bool(options.potts_only_cond) or _is_distill_checkpoint_id(ckpt_id):
    return None
  if not bool(np.any(np.asarray(resolved.seq_cond_mask))):
    return None
  return resolved.seq_cond_mask


def _reject_unsupported_constraints(spec: Any) -> None:  # noqa: ANN401
  """Raise ``ValueError`` if ``spec`` sets a constraint field the Caliby driver would drop.

  Raises
  ------
  ValueError
    If any field in ``_UNSUPPORTED_CONSTRAINT_FIELDS`` is set to a non-empty value, if
    ``omit_aa`` / ``omit_aa_per_position`` are invalid or set on a packer checkpoint, or if
    ``CalibyOptions.pos_constraint_csv`` is invalid for the selected checkpoint.
  """
  present = [name for name in _UNSUPPORTED_CONSTRAINT_FIELDS if _is_set(getattr(spec, name, None))]
  if present:
    msg = (
      f"caliby does not apply {', '.join(present)}; the run would ignore them and return "
      "unconstrained sequences. Unset these fields for caliby (use "
      "CalibyOptions.pos_constraint_csv for Caliby positional constraints)."
    )
    raise ValueError(msg)
  _validate_omit_aa(spec)
  _validate_pos_constraint_csv(spec)


def _inputs(spec: Any) -> list[Any]:  # noqa: ANN401
  raw = getattr(spec, "inputs", ())
  if isinstance(raw, (str, Path)):
    return [raw]
  return list(raw)


def _encode_aminx_seq(seq_str: str) -> np.ndarray:
  return np.asarray(
    [
      known.MPNN_X_21.index_of(ch) if ch in known.MPNN_X_21.symbols else _MPNN_UNKNOWN_IDX
      for ch in seq_str
    ],
    dtype=np.int32,
  )


def _parse_pdb_atom_line(
  line: str,
) -> tuple[str, int, str, str, str, tuple[float, float, float]] | None:
  """Parse one PDB ``ATOM`` or ``HETATM MSE`` line into ``(chain, resseq, icode, resname, atom, xyz)``."""
  rec = line[:6].strip()
  if rec == "HETATM" and line[17:20].strip() == "MSE":
    resname = "MET"
  elif rec == "ATOM":
    resname = line[17:20].strip()
  else:
    return None
  if len(line) < 54:
    return None

  occ_field = line[54:60].strip() if len(line) >= 60 else ""
  if occ_field:
    try:
      if float(occ_field) <= 0.0:
        return None
    except ValueError:
      pass

  try:
    x = float(line[30:38])
    y = float(line[38:46])
    z = float(line[46:54])
    resseq = int(line[22:26])
  except ValueError:
    return None
  if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
    return None

  return line[21:22], resseq, line[26:27], resname, line[12:16].strip(), (x, y, z)


def _parse_caliby_pdb_residues(path: Path) -> tuple[list[str], dict[str, list[dict[str, Any]]]]:
  """Parse a PDB file's first model preserving input chain order and all heavy atoms.

  Implements upstream ``sd_featurizer.py:68-82`` semantics:
  - First model only (stops at ``ENDMDL``).
  - ``ATOM`` records plus ``HETATM`` ``MSE`` mapped to ``MET``.
  - Preserves exact chain appearance order (no alphabetical re-sorting).
  - Skips unresolved atoms (non-finite coords or explicit occupancy ``<= 0``).
  - Drops residues missing any protein frame atom (``N``, ``CA``, ``C``) instead of
    emitting synthetic NaN/gap rows (``RemoveUnresolvedTokens`` semantics).
  """
  if path.suffix.lower() != ".pdb":
    raise PottsInputError("caliby_requires_pdb_or_prepared")

  chain_order: list[str] = []
  chain_residues: dict[str, list[dict[str, Any]]] = {}
  chain_res_lookup: dict[str, dict[tuple[int, str], dict[str, Any]]] = {}

  with path.open("rb") as handle:
    for raw in handle:
      line = raw.decode("utf-8", "ignore").rstrip("\r\n")
      if line[:6].strip() == "ENDMDL":
        break
      parsed = _parse_pdb_atom_line(line)
      if parsed is None:
        continue
      chain, resseq, icode, resname, atom_name, xyz = parsed

      if chain not in chain_residues:
        chain_order.append(chain)
        chain_residues[chain] = []
        chain_res_lookup[chain] = {}

      res_key = (resseq, icode)
      res_map = chain_res_lookup[chain]
      entry = res_map.get(res_key)
      if entry is None:
        entry = {
          "chain": chain,
          "resseq": resseq,
          "icode": icode,
          "resname": resname,
          "atoms": {},
        }
        res_map[res_key] = entry
        chain_residues[chain].append(entry)

      # Keep first conformer/altloc seen per atom name (matches upstream/Biopython first altloc).
      if atom_name not in entry["atoms"]:
        entry["atoms"][atom_name] = xyz

  return chain_order, chain_residues


def _populate_atom_arrays(
  kept_rows: list[tuple[dict[str, Any], int, int]],
) -> tuple[
  np.ndarray,
  np.ndarray,
  np.ndarray,
  np.ndarray,
  np.ndarray,
  np.ndarray,
  np.ndarray,
  np.ndarray,
  tuple[str, ...],
  str,
]:
  """Populate Atom23/Atom14/Atom37 coordinate and mask arrays from kept PDB residues."""
  num_l = len(kept_rows)
  atom23_xyz = np.zeros((num_l, 23, 3), dtype=np.float32)
  atom23_mask = np.zeros((num_l, 23), dtype=np.float32)
  atom14_mask = np.zeros((num_l, 14), dtype=np.float32)
  atom37_xyz = np.zeros((num_l, 37, 3), dtype=np.float32)
  atom37_mask = np.zeros((num_l, 37), dtype=np.float32)
  residue_idx = np.zeros((num_l,), dtype=np.int32)
  pdb_res_id = np.zeros((num_l,), dtype=np.int32)
  asym_id = np.zeros((num_l,), dtype=np.int32)
  chain_ids_list: list[str] = []
  seq_chars: list[str] = []

  for tok_i, (res, c_idx, within_idx) in enumerate(kept_rows):
    resname = str(res["resname"])
    atoms = cast("dict[str, tuple[float, float, float]]", res["atoms"])
    seq_chars.append(restype_3to1.get(resname, "X"))
    residue_idx[tok_i] = within_idx
    pdb_res_id[tok_i] = int(res["resseq"])
    asym_id[tok_i] = c_idx
    chain_ids_list.append(str(res["chain"]))

    atom14_names = _RESTYPE_ATOM14_NAMES.get(resname, _RESTYPE_ATOM14_NAMES["UNK"])
    for a14_idx, atom_name in enumerate(atom14_names):
      coord = atoms.get(atom_name)
      if coord is not None:
        atom23_xyz[tok_i, a14_idx] = coord
        atom14_mask[tok_i, a14_idx] = 1.0
        if a14_idx < 4:
          # Unconditional MPNN conditioning mask uses backbone N, CA, C, O (slots 0..3),
          # matching upstream initialize_sampling_masks (seq_des_utils.py:540).
          atom23_mask[tok_i, a14_idx] = 1.0

    for atom_name, coord in atoms.items():
      a37_idx = _ATOM37_ORDER.get(atom_name)
      if a37_idx is not None:
        atom37_xyz[tok_i, a37_idx] = coord
        atom37_mask[tok_i, a37_idx] = 1.0

  return (
    atom23_xyz,
    atom23_mask,
    atom14_mask,
    atom37_xyz,
    atom37_mask,
    residue_idx,
    pdb_res_id,
    asym_id,
    tuple(chain_ids_list),
    "".join(seq_chars),
  )


def _prepare_single_structure(item: Any, spec: Any) -> CalibyPrepared:  # noqa: ANN401
  """Prepare a single PDB path or pre-built :class:`CalibyPrepared` structure."""
  if isinstance(item, CalibyPrepared):
    return item
  if not isinstance(item, (str, Path)):
    raise PottsInputError("caliby_requires_pdb_or_prepared")

  chain_order, chain_residues = _parse_caliby_pdb_residues(Path(item))

  kept_rows: list[tuple[dict[str, Any], int, int]] = []
  for c_idx, chain in enumerate(chain_order):
    within_idx = 0
    for res in chain_residues[chain]:
      atoms = res["atoms"]
      # MaskResiduesWithSpecificUnresolvedAtoms + RemoveUnresolvedTokens: drop residues
      # lacking any protein backbone frame atom (N, CA, C).
      if not all(frame_atom in atoms for frame_atom in _PROTEIN_FRAME_ATOMS):
        continue
      kept_rows.append((res, c_idx, within_idx))
      within_idx += 1

  if not kept_rows:
    raise PottsInputError("caliby_no_resolved_residues")

  (
    atom23_xyz,
    atom23_mask,
    atom14_mask,
    atom37_xyz,
    atom37_mask,
    residue_idx,
    pdb_res_id,
    asym_id,
    chain_ids,
    wt_seq_str,
  ) = _populate_atom_arrays(kept_rows)

  num_l = len(kept_rows)
  aatype_aminx = _encode_aminx_seq(wt_seq_str)
  aatype_caliby = convert(aatype_aminx, known.MPNN_X_21, known.AF_X_21, policy=Policy.RAISE)

  raw_cands = getattr(spec, "sequences_to_score", None)
  if raw_cands:
    candidates = np.stack([_encode_aminx_seq(str(s)) for s in raw_cands], axis=0)
  else:
    candidates = aatype_aminx[None, :]

  return CalibyPrepared(
    atom23_xyz=atom23_xyz,
    atom23_mask=atom23_mask,
    token_mask=np.ones((num_l,), dtype=np.float32),
    residue_idx=residue_idx,
    token_idx=np.arange(num_l, dtype=np.int32),
    asym_id=asym_id,
    entity_id=asym_id.copy(),
    sym_id=np.zeros((num_l,), dtype=np.int32),
    aatype_aminx=aatype_aminx,
    aatype_caliby=aatype_caliby,
    candidate_sequences_aminx=candidates,
    pdb_res_id=pdb_res_id,
    chain_ids=chain_ids,
    atom14_mask=atom14_mask,
    atom37_xyz=atom37_xyz,
    atom37_mask=atom37_mask,
    pdb_key=Path(item).stem,
  )


def _align_conformer_ensemble(
  conformers: Sequence[CalibyPrepared],
  options: CalibyOptions,
) -> tuple[CalibyPrepared, ...]:
  """Validate alignment and apply ``use_primary_res_type`` across conformer-file ensembles.

  Matches upstream ``_validate_ensemble_alignment`` (``seq_des_utils.py:1025-1040``) and
  ``use_primary_res_type`` (``seq_des_utils.py:236-248``).
  """
  if not conformers:
    raise PottsInputError("caliby_empty_conformer_ensemble")

  primary = conformers[0]
  num_l = int(primary.atom23_xyz.shape[0])
  ignore_mismatch = bool(options.ensemble_ignore_res_idx_mismatch)
  use_primary_res = bool(options.use_primary_res_type)

  aligned: list[CalibyPrepared] = [primary]
  for conf_idx, conf in enumerate(conformers[1:], start=1):
    conf_l = int(conf.atom23_xyz.shape[0])
    if conf_l != num_l:
      msg = (
        f"Conformer {conf_idx} length {conf_l} does not match primary conformer length {num_l}; "
        "all ensemble conformers must have the same number of resolved residues."
      )
      raise ValueError(msg)

    if not ignore_mismatch:
      if not np.array_equal(conf.asym_id, primary.asym_id):
        msg = (
          f"Chain ID mismatch between conformer 0 and conformer {conf_idx}. "
          "If positions are not aligned, aggregation of Potts parameters will be incorrect. "
          "If this was intentional, set ensemble_ignore_res_idx_mismatch=True."
        )
        raise ValueError(msg)
      res_idx_mismatch = not np.array_equal(conf.residue_idx, primary.residue_idx)
      pdb_res_mismatch = (
        conf.pdb_res_id is not None
        and primary.pdb_res_id is not None
        and not np.array_equal(conf.pdb_res_id, primary.pdb_res_id)
      )
      if res_idx_mismatch or pdb_res_mismatch:
        msg = (
          f"Residue index mismatch between conformer 0 and conformer {conf_idx}. "
          "If positions are not aligned, aggregation of Potts parameters will be incorrect. "
          "If this was intentional, set ensemble_ignore_res_idx_mismatch=True."
        )
        raise ValueError(msg)

    aligned_conf = (
      conf._replace(
        aatype_aminx=primary.aatype_aminx.copy(),
        aatype_caliby=primary.aatype_caliby.copy(),
      )
      if use_primary_res
      else conf
    )
    aligned.append(aligned_conf)

  return tuple(aligned)


def _prepare_structure(item: Any, spec: Any) -> CalibyPrepared:  # noqa: ANN401
  """Prepare a single structure or multi-PDB conformer-file ensemble for Caliby."""
  if isinstance(item, CalibyPrepared):
    return item
  if isinstance(item, Sequence) and not isinstance(item, (str, bytes, Path)):
    if len(item) == 0:
      raise PottsInputError("caliby_empty_conformer_ensemble")
    raw_confs = [_prepare_single_structure(sub, spec) for sub in item]
    if len(raw_confs) == 1:
      return raw_confs[0]
    aligned = _align_conformer_ensemble(raw_confs, _options(spec))
    return aligned[0]._replace(conformers=aligned)
  return _prepare_single_structure(item, spec)


def _derive_struct_key(dropout_key: jax.Array, seed: int, idx: int) -> jax.Array:
  """Derive a per-structure PRNG key via chained ``fold_in``."""
  return jax.random.fold_in(jax.random.fold_in(dropout_key, int(seed)), int(idx))


def _derive_sample_key(dropout_key: jax.Array, seed: int, idx: int, t_idx: int) -> jax.Array:
  """Derive a per-(structure, temperature) PRNG key via chained ``fold_in``."""
  return jax.random.fold_in(
    jax.random.fold_in(jax.random.fold_in(dropout_key, int(seed)), int(idx)),
    int(t_idx),
  )


def _resolve_sampling_temperatures(spec: Any, options: CalibyOptions) -> list[float]:  # noqa: ANN401
  """Resolve Potts sampling temperatures from ``spec.temperature`` and ``options.potts_temperature``.

  ``SamplingSpecification`` resolves ``UNSET`` temperature to ProteinMPNN's default ``(0.1,)`` in
  ``aminx.run.specs``. A missing/empty value or lone resolved ``0.1`` is therefore treated as unset
  so Caliby defaults to upstream ``options.potts_temperature`` (``0.01``). An explicit single
  temperature other than ``0.1`` is honored and checked against any non-default
  ``options.potts_temperature`` override; multi-temperature sweeps are preserved.
  """
  opt_temp = float(options.potts_temperature)
  temps_raw = getattr(spec, "temperature", None)
  if temps_raw is None:
    return [opt_temp]
  if isinstance(temps_raw, (int, float)) and not isinstance(temps_raw, bool):
    temps = [float(temps_raw)]
  else:
    temps = [float(t) for t in temps_raw]
  if not temps or (len(temps) == 1 and temps[0] == 0.1):
    return [opt_temp]
  if len(temps) == 1:
    if opt_temp != _DEFAULT_POTTS_TEMPERATURE and temps[0] != opt_temp:
      msg = (
        f"Conflicting Caliby sampling temperatures: spec.temperature={temps[0]!r} vs "
        f"CalibyOptions.potts_temperature={opt_temp!r}"
      )
      raise ValueError(msg)
    return temps
  return temps


def _dense_reciprocal_edge_mask(
  e_idx: jax.Array,
  tok_mask: jax.Array,
  k_neighbors_potts: int,
) -> jax.Array:
  """Build dense ``(L, L)`` reciprocal kNN edge presence mask for ensemble aggregation."""
  num_l = tok_mask.shape[0]
  k_eff = min(k_neighbors_potts, e_idx.shape[1])
  e_trunc = e_idx[:, :k_eff]
  row_idx = jnp.arange(num_l, dtype=jnp.int32)[:, None]
  non_self = (e_trunc != row_idx).astype(jnp.float32)
  pair_valid = tok_mask[:, None] * tok_mask[None, :]
  valid_trunc = jnp.take_along_axis(pair_valid, e_trunc, axis=1) * non_self
  rows_2d = jnp.broadcast_to(row_idx, (num_l, k_eff))
  adj = jnp.zeros((num_l, num_l), dtype=jnp.float32).at[rows_2d, e_trunc].add(valid_trunc)
  return ((adj > 0) & (jnp.swapaxes(adj, 0, 1) > 0)).astype(jnp.float32)


def _build_conformer_stacks(
  aligned_confs: Sequence[CalibyPrepared],
  options: CalibyOptions,
  *,
  use_gaussian: bool,
  key: jax.Array,
) -> tuple[
  jax.Array,
  jax.Array,
  jax.Array,
  jax.Array,
  jax.Array,
  jax.Array,
  jax.Array,
  jax.Array,
]:
  """Stack conformer arrays and optionally expand with Gaussian coordinate perturbations."""
  xyz_stack = jnp.stack([jnp.asarray(c.atom23_xyz, dtype=jnp.float32) for c in aligned_confs])
  mask23_stack = jnp.stack([jnp.asarray(c.atom23_mask, dtype=jnp.float32) for c in aligned_confs])
  tok_mask_stack = jnp.stack([jnp.asarray(c.token_mask, dtype=jnp.float32) for c in aligned_confs])
  res_idx_stack = jnp.stack([jnp.asarray(c.residue_idx, dtype=jnp.int32) for c in aligned_confs])
  tok_idx_stack = jnp.stack([jnp.asarray(c.token_idx, dtype=jnp.int32) for c in aligned_confs])
  asym_stack = jnp.stack([jnp.asarray(c.asym_id, dtype=jnp.int32) for c in aligned_confs])
  ent_stack = jnp.stack([jnp.asarray(c.entity_id, dtype=jnp.int32) for c in aligned_confs])
  sym_stack = jnp.stack([jnp.asarray(c.sym_id, dtype=jnp.int32) for c in aligned_confs])

  if not use_gaussian:
    return (
      xyz_stack,
      mask23_stack,
      tok_mask_stack,
      res_idx_stack,
      tok_idx_stack,
      asym_stack,
      ent_stack,
      sym_stack,
    )

  n_base = xyz_stack.shape[0]
  n_gauss = options.ensemble_conformers
  if n_base == 1:
    xyz_stack = generate_gaussian_ensemble(
      xyz_stack[0],
      mask23_stack[0],
      num_conformers=n_gauss,
      noise_std=options.ensemble_noise_std,
      key=key,
    )
  else:
    conf_keys = jax.random.split(key, n_base)

    def _noise_one(args: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
      c_xyz, c_m23, c_key = args
      return generate_gaussian_ensemble(
        c_xyz,
        c_m23,
        num_conformers=n_gauss,
        noise_std=options.ensemble_noise_std,
        key=c_key,
      )

    noised = jax.lax.map(_noise_one, (xyz_stack, mask23_stack, conf_keys))
    xyz_stack = noised.reshape(n_base * n_gauss, *xyz_stack.shape[1:])

  return (
    xyz_stack,
    jnp.repeat(mask23_stack, n_gauss, axis=0),
    jnp.repeat(tok_mask_stack, n_gauss, axis=0),
    jnp.repeat(res_idx_stack, n_gauss, axis=0),
    jnp.repeat(tok_idx_stack, n_gauss, axis=0),
    jnp.repeat(asym_stack, n_gauss, axis=0),
    jnp.repeat(ent_stack, n_gauss, axis=0),
    jnp.repeat(sym_stack, n_gauss, axis=0),
  )


def _mpnn_aatype_for(
  model: CalibyModel,
  aatype_caliby: np.ndarray | jax.Array,
  seq_cond_mask: jax.Array | None,
) -> jax.Array | None:
  """Build MPNN ``aatype`` tokens masking unfixed sites to AF3 gap token ``31`` (``<G>``)."""
  if seq_cond_mask is None:
    return None
  gap_tok = (model.mpnn.W_s.num_embeddings - 1) if model.mpnn.W_s is not None else 31
  aa_cal = jnp.asarray(aatype_caliby, dtype=jnp.int32)
  return jnp.where(seq_cond_mask.astype(jnp.bool_), aa_cal, jnp.asarray(gap_tok, dtype=jnp.int32))


def _run_potts_model(
  model: CalibyModel,
  xyz: jax.Array,
  mask23: jax.Array,
  tok_mask: jax.Array,
  res_idx: jax.Array,
  tok_idx: jax.Array,
  asym_id: jax.Array,
  ent_id: jax.Array,
  sym_id: jax.Array,
  mpnn_aatype: jax.Array | None = None,
) -> CalibyPottsOutput:
  """Evaluate ``CalibyModel``, forwarding ``mpnn_aatype`` to ``model.mpnn`` when active."""
  if mpnn_aatype is None:
    return model(xyz, mask23, tok_mask, res_idx, tok_idx, asym_id, ent_id, sym_id)
  h_v, h_e, e_idx, mask_attend = model.mpnn(
    atom23_xyz=xyz,
    atom23_mask=mask23,
    token_mask=tok_mask,
    residue_idx=res_idx,
    token_idx=tok_idx,
    asym_id=asym_id,
    entity_id=ent_id,
    sym_id=sym_id,
    aatype=mpnn_aatype,
  )
  h_32, j_32 = model.potts_decoder(
    h_v=h_v,
    h_e=h_e,
    e_idx=e_idx,
    mask_i=tok_mask.astype(h_v.dtype),
    mask_ij=mask_attend,
  )
  return CalibyPottsOutput(h_32=h_32, j_32=j_32, h_v=h_v, h_e=h_e, e_idx=e_idx)


def _potts_21_with_graph(
  model: CalibyModel,
  prep: CalibyPrepared,
  options: CalibyOptions,
  *,
  key: jax.Array,
  mpnn_seq_cond_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array, jax.Array]:
  """Compute 21-state Aminx-order Potts parameters plus ``(edge_idx, mask_i, mask_ij)``.

  Supports both single-structure inference, synthetic Gaussian conformer ensembles
  (``ensemble_conformers > 1`` and ``ensemble_noise_std > 0``), and multi-PDB
  conformer-file ensembles (``prep.conformers``). Conformer evaluations run via
  ``jax.lax.map`` with zero Python loops and zero ``jax.vmap`` (L-DRV R1 compliant).
  """
  has_file_ensemble = prep.conformers is not None and len(prep.conformers) > 1
  use_gaussian = options.ensemble_conformers > 1 and options.ensemble_noise_std > 0.0

  if not has_file_ensemble and not use_gaussian:
    xyz = jnp.asarray(prep.atom23_xyz, dtype=jnp.float32)
    mask23 = jnp.asarray(prep.atom23_mask, dtype=jnp.float32)
    tok_mask = jnp.asarray(prep.token_mask, dtype=jnp.float32)
    res_idx = jnp.asarray(prep.residue_idx, dtype=jnp.int32)
    tok_idx = jnp.asarray(prep.token_idx, dtype=jnp.int32)
    asym_id = jnp.asarray(prep.asym_id, dtype=jnp.int32)
    ent_id = jnp.asarray(prep.entity_id, dtype=jnp.int32)
    sym_id = jnp.asarray(prep.sym_id, dtype=jnp.int32)
    mpnn_aa = _mpnn_aatype_for(model, prep.aatype_caliby, mpnn_seq_cond_mask)

    out = _run_potts_model(
      model,
      xyz,
      mask23,
      tok_mask,
      res_idx,
      tok_idx,
      asym_id,
      ent_id,
      sym_id,
      mpnn_aa,
    )
    h_21, j_21 = slice_potts_params(out.h_32, out.j_32, to_aminx_alphabet=True)
    num_l = int(tok_mask.shape[0])
    k_eff = min(model.potts_decoder.k_neighbors_potts, out.e_idx.shape[1])
    if k_eff < num_l:
      e_trunc = out.e_idx[:, :k_eff]
      row_idx = jnp.arange(num_l, dtype=jnp.int32)[:, None]
      non_self = (e_trunc != row_idx).astype(jnp.float32)
      mask_ij = non_self * tok_mask[:, None] * tok_mask[e_trunc]
      return h_21, j_21, e_trunc, tok_mask, mask_ij
    non_self_dense = 1.0 - jnp.eye(num_l, dtype=jnp.float32)
    mask_ij_dense = non_self_dense * tok_mask[:, None] * tok_mask[None, :]
    return h_21, j_21, None, tok_mask, mask_ij_dense

  if has_file_ensemble:
    assert prep.conformers is not None  # noqa: S101
    aligned_confs = _align_conformer_ensemble(prep.conformers, options)
  else:
    aligned_confs = (prep,)

  stacks = _build_conformer_stacks(aligned_confs, options, use_gaussian=use_gaussian, key=key)
  tok_mask_stack = stacks[2]
  k_potts = model.potts_decoder.k_neighbors_potts

  if mpnn_seq_cond_mask is None:

    def _eval_conformer(
      conf_in: tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
      ],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
      c_xyz, c_m23, c_tok, c_res, c_tidx, c_asym, c_ent, c_sym = conf_in
      out_c = model(c_xyz, c_m23, c_tok, c_res, c_tidx, c_asym, c_ent, c_sym)
      valid_edge_c = _dense_reciprocal_edge_mask(out_c.e_idx, c_tok, k_potts)
      return out_c.h_32, out_c.j_32, valid_edge_c

    h_stack, j_stack, valid_edge_stack = jax.lax.map(_eval_conformer, stacks)
  else:
    aa_list = [
      cast("jax.Array", _mpnn_aatype_for(model, c.aatype_caliby, mpnn_seq_cond_mask))
      for c in aligned_confs
    ]
    aa_stack = jnp.stack(aa_list)
    if use_gaussian:
      aa_stack = jnp.repeat(aa_stack, options.ensemble_conformers, axis=0)

    def _eval_conformer_with_seq(
      conf_in: tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
      ],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
      c_xyz, c_m23, c_tok, c_res, c_tidx, c_asym, c_ent, c_sym, c_aa = conf_in
      out_c = _run_potts_model(
        model,
        c_xyz,
        c_m23,
        c_tok,
        c_res,
        c_tidx,
        c_asym,
        c_ent,
        c_sym,
        c_aa,
      )
      valid_edge_c = _dense_reciprocal_edge_mask(out_c.e_idx, c_tok, k_potts)
      return out_c.h_32, out_c.j_32, valid_edge_c

    h_stack, j_stack, valid_edge_stack = jax.lax.map(_eval_conformer_with_seq, (*stacks, aa_stack))

  h_32, j_32, mask_i_agg, mask_ij_agg = aggregate_ensemble_potts_params(
    h_stack,
    j_stack,
    mask_i=tok_mask_stack,
    valid_edge=valid_edge_stack,
    return_masks=True,
  )
  h_21, j_21 = slice_potts_params(h_32, j_32, to_aminx_alphabet=True)
  return h_21, j_21, None, mask_i_agg, mask_ij_agg


def _potts_21_in_aminx_order(
  model: CalibyModel,
  prep: CalibyPrepared,
  options: CalibyOptions,
  seed: int,
  *,
  key: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Compute 21-state Potts parameters ``(h_21, J_21)`` in Aminx canonical alphabet order."""
  eff_key = jax.random.PRNGKey(int(seed)) if key is None else key
  h_21, j_21, _, _, _ = _potts_21_with_graph(model, prep, options, key=eff_key)
  return h_21, j_21


class _CalibyStages:
  """Execution stage callable for Caliby scoring and sampling."""

  def __init__(self, model: eqx.Module, spec: Any, purpose: str) -> None:  # noqa: ANN401
    """Initialize ``_CalibyStages``.

    Parameters
    ----------
    model : eqx.Module
      Loaded Caliby model.
    spec : Any
      Run or score specification.
    purpose : str
      Execution purpose string.

    Returns
    -------
    None
      Initializes instance state.
    """
    self._model = model
    self._spec = spec
    self._purpose = purpose
    self._options = _options(spec)
    self._ckpt_id = _checkpoint_id(spec)
    is_packer: bool | None = (
      True
      if isinstance(model, CalibySidechainMLP)
      else False
      if isinstance(model, CalibyModel)
      else None
    )
    _validate_omit_aa(spec, is_packer=is_packer)
    self._constraints_map = _validate_pos_constraint_csv(spec, is_packer=is_packer)

  def _prepare_constrained_item(
    self,
    item: CalibyPrepared,
  ) -> tuple[CalibyPrepared, ResolvedPosConstraints | None, jax.Array | None]:
    """Resolve and apply per-structure ``pos_constraint_csv`` masks and MPNN seq conditioning."""
    resolved = _resolve_item_constraints(item, self._constraints_map, self._ckpt_id)
    eff_item = _apply_constraints_to_prepared(item, resolved)
    mpnn_seq_cond = _mpnn_seq_cond_mask(resolved, self._options, self._ckpt_id)
    return eff_item, resolved, mpnn_seq_cond

  def _run_packer(
    self,
    prepared: tuple[CalibyPrepared, ...],
    dropout_key: jax.Array,
    seed: int,
  ) -> Mapping[str, jax.Array]:
    """Run deterministic Euler EDM sidechain packing returning Atom37 ``(B, L, 37, 3)``."""
    packer = cast("CalibySidechainMLP", self._model)
    packed_rows: list[jax.Array] = []
    seq_rows: list[jax.Array] = []
    for idx, item in enumerate(prepared):
      step_key = _derive_struct_key(dropout_key, seed, idx)
      packed = sample_sidechains_atom37(
        packer,
        jnp.asarray(item.atom23_xyz, dtype=jnp.float32),
        jnp.asarray(item.atom23_mask, dtype=jnp.float32),
        jnp.asarray(item.token_mask, dtype=jnp.float32),
        jnp.asarray(item.residue_idx, dtype=jnp.int32),
        jnp.asarray(item.token_idx, dtype=jnp.int32),
        jnp.asarray(item.asym_id, dtype=jnp.int32),
        jnp.asarray(item.entity_id, dtype=jnp.int32),
        jnp.asarray(item.sym_id, dtype=jnp.int32),
        jnp.asarray(item.aatype_caliby, dtype=jnp.int32),
        num_steps=self._options.packer_num_steps,
        step_scale=self._options.packer_step_scale,
        key=step_key,
      )
      packed_rows.append(packed.astype(jnp.float32))
      seq_rows.append(jnp.asarray(item.aatype_aminx, dtype=jnp.int32)[None, None, :])
    return {
      "sequences": jnp.stack(seq_rows, axis=0),
      "packed_atom37_xyz": jnp.stack(packed_rows, axis=0),
    }

  def _run_potts_sample(
    self,
    potts_model: CalibyModel,
    prepared: tuple[CalibyPrepared, ...],
    dropout_key: jax.Array,
    seed: int,
    *,
    first_sample: int,
    num_samples: int,
  ) -> Mapping[str, jax.Array]:
    """Sample sequences from the Caliby Potts model via ``sample_potts`` (DLMC / Chromatic Gibbs).

    Draws designs ``first_sample .. first_sample + num_samples - 1`` of each structure, so
    consecutive chunks equal one call for all of them.

    Vectorizes ``num_samples`` natively over the explicit ``(B, L)`` batch axis inside
    :func:`aminx.families.caliby.potts_sampler.sample_potts` with exact ``-inf`` masking
    for ``"X"``, ``omit_aa`` / ``omit_aa_per_position``, and ``pos_constraint_csv``
    (``fixed_pos_seq``, ``fixed_pos_scn``, ``fixed_pos_override_seq``, ``pos_restrict_aatype``,
    ``symmetry_pos``), honoring ``potts_only_cond`` and deriving collision-free
    per-``(seed, struct_idx, temp_idx)`` PRNG keys via chained ``jax.random.fold_in``.
    """
    temps = _resolve_sampling_temperatures(self._spec, self._options)
    seq_batches: list[jax.Array] = []
    energy_batches: list[jax.Array] = []

    for idx, item in enumerate(prepared):
      num_l = int(item.atom23_xyz.shape[0])
      eff_item, resolved, mpnn_seq_cond = self._prepare_constrained_item(item)
      spec_omit = _build_omit_mask(self._spec, num_l)
      omit_mask = _combine_omit_and_restrict_masks(spec_omit, resolved)
      ens_key = _derive_struct_key(dropout_key, seed, idx)
      h_21, j_21, edge_idx, mask_i, mask_ij = _potts_21_with_graph(
        potts_model,
        eff_item,
        self._options,
        key=ens_key,
        mpnn_seq_cond_mask=mpnn_seq_cond,
      )
      asym_id = jnp.asarray(eff_item.asym_id, dtype=jnp.int32)
      j_sampler = j_21 if edge_idx is None else dense_to_sparse_potts_couplings(j_21, edge_idx)

      if resolved is not None and resolved.has_symmetry:
        folded = fold_symmetry_pos(
          h_21,
          j_sampler,
          edge_idx,
          mask_i,
          mask_ij,
          resolved.symmetry_groups,
        )
        h_use, j_use, e_use, mi_use, mij_use = (
          folded.h,
          folded.J,
          folded.edge_idx,
          folded.mask_i,
          folded.mask_ij,
        )
      else:
        h_use, j_use, e_use, mi_use, mij_use = h_21, j_sampler, edge_idx, mask_i, mask_ij

      s_in = resolved.aatype if resolved is not None else None
      mask_sample_in = resolved.mask_sample if resolved is not None else None

      temp_seqs: list[jax.Array] = []
      temp_energies: list[jax.Array] = []
      for t_idx, temp in enumerate(temps):
        t_eff = max(float(temp), 1e-4)
        sample_key = _derive_sample_key(dropout_key, seed, idx, t_idx)
        sampled_seqs, sampled_energies = sample_potts(
          h_use,
          j_use,
          edge_idx=e_use,
          mask_i=mi_use,
          mask_ij=mij_use,
          S=s_in,
          mask_sample=mask_sample_in,
          num_samples=num_samples,
          num_sweeps=self._options.potts_sweeps,
          temperature=t_eff,
          temperature_init=self._options.temperature_init,
          annealing_fraction=self._options.annealing_fraction,
          proposal=self._options.potts_proposal,
          rejection_step=self._options.rejection_step,
          regularization=self._options.regularization,
          asym_id=asym_id,
          omit_mask=omit_mask,
          alphabet=AMINX21_ALPHABET,
          ban_unknown=True,
          # One key per design; ``split`` is prefix-stable, so design i has one key however the
          # designs are chunked.
          key=jax.random.split(sample_key, first_sample + num_samples)[first_sample:],
        )
        if resolved is not None and resolved.has_symmetry:
          sampled_seqs = unfold_symmetry_pos(sampled_seqs, resolved.symmetry_groups)
        temp_seqs.append(sampled_seqs.astype(jnp.int32))
        temp_energies.append(sampled_energies.astype(jnp.float32))
      seq_batches.append(jnp.stack(temp_seqs, axis=1))
      energy_batches.append(jnp.stack(temp_energies, axis=1))

    return {
      "sequences": jnp.stack(seq_batches, axis=0),
      "energy": jnp.stack(energy_batches, axis=0),
    }

  def __call__(
    self,
    batch: FamilyBatch,
    *,
    chunk_start: int,
    chunk_count: int,
    scalar_dropout: bool,
    dropout_key: jax.Array,
  ) -> Mapping[str, jax.Array]:
    """Execute one Caliby batch stage.

    Parameters
    ----------
    batch : FamilyBatch
      Prepared structure batch.
    chunk_start : int
      Chunk start index.
    chunk_count : int
      Number of items in chunk.
    scalar_dropout : bool
      Whether scalar dropout is enabled.
    dropout_key : jax.Array
      PRNG key for sampling/dropout.

    Returns
    -------
    Mapping[str, jax.Array]
      Output arrays keyed by sink schema name.
    """
    del scalar_dropout
    prepared = cast("tuple[CalibyPrepared, ...]", batch.arrays["prepared"])
    seed = int(getattr(self._spec, "random_seed", 0) or 0)

    if isinstance(self._model, CalibySidechainMLP):
      if self._purpose != "sample":
        msg = f"caliby packer supports only purpose 'sample', got {self._purpose!r}"
        raise ValueError(msg)
      return self._run_packer(prepared, dropout_key, seed)

    potts_model = cast("CalibyModel", self._model)
    if self._purpose == "score:energy":
      energy_rows: list[jax.Array] = []
      cand_ids: list[jax.Array] = []
      for idx, item in enumerate(prepared):
        _ = _build_omit_mask(self._spec, int(item.atom23_xyz.shape[0]))
        eff_item, _, mpnn_seq_cond = self._prepare_constrained_item(item)
        ens_key = _derive_struct_key(dropout_key, seed, idx)
        h_21, j_21, _, mask_i, _ = _potts_21_with_graph(
          potts_model,
          eff_item,
          self._options,
          key=ens_key,
          mpnn_seq_cond_mask=mpnn_seq_cond,
        )
        cands = jnp.asarray(eff_item.candidate_sequences_aminx, dtype=jnp.int32)
        energies = compute_caliby_potts_energy(h_21, j_21, cands, mask_i)
        energy_rows.append(energies.astype(jnp.float32))
        cand_ids.append(jnp.arange(cands.shape[0], dtype=jnp.int32))
      return {
        "energy": jnp.stack(energy_rows, axis=0),
        "candidate_ids": jnp.stack(cand_ids, axis=0),
      }

    if self._purpose in ("score:logits", "score:nll"):
      logit_rows: list[jax.Array] = []
      nll_rows: list[jax.Array] = []
      for idx, item in enumerate(prepared):
        num_l = int(item.atom23_xyz.shape[0])
        eff_item, resolved, mpnn_seq_cond = self._prepare_constrained_item(item)
        spec_omit = _build_omit_mask(self._spec, num_l)
        omit_mask = _combine_omit_and_restrict_masks(spec_omit, resolved)
        ens_key = _derive_struct_key(dropout_key, seed, idx)
        h_21, j_21, _, _, _ = _potts_21_with_graph(
          potts_model,
          eff_item,
          self._options,
          key=ens_key,
          mpnn_seq_cond_mask=mpnn_seq_cond,
        )
        wt_oh = jax.nn.one_hot(
          jnp.asarray(eff_item.aatype_aminx, dtype=jnp.int32),
          21,
          dtype=jnp.float32,
        )
        off_diag = (1.0 - jnp.eye(num_l, dtype=jnp.float32))[:, :, None, None]
        cond_field = h_21 + jnp.einsum("ijab,jb->ia", j_21 * off_diag, wt_oh)
        pseudo_logits = _apply_omit_mask(-cond_field, omit_mask)
        # Normalised over all 21 states including GAP, unmasked when omit_aa is inactive: this
        # matches upstream Caliby scoring (caliby potts.py:348), keeping NLL parity.
        log_probs = jax.nn.log_softmax(pseudo_logits, axis=-1)
        picked = jnp.take_along_axis(
          log_probs,
          jnp.asarray(eff_item.aatype_aminx, dtype=jnp.int32)[:, None],
          axis=-1,
        )[:, 0]
        logit_rows.append(pseudo_logits)
        nll_rows.append(-picked)
      if self._purpose == "score:logits":
        return {"logits": jnp.stack(logit_rows, axis=0)}
      return {"nll": jnp.stack(nll_rows, axis=0)}

    return self._run_potts_sample(
      potts_model,
      prepared,
      dropout_key,
      seed,
      first_sample=chunk_start,
      num_samples=chunk_count,
    )


def _apply_multichain_encoding(
  skeleton: eqx.Module,
  *,
  use_multichain_encoding: bool,
) -> eqx.Module:
  """Set ``use_multichain_encoding`` on a ``CalibyModel`` or ``CalibySidechainMLP`` skeleton."""
  old_emb = cast("CalibyPositionalEncodings", skeleton.mpnn.features.embeddings)  # type: ignore[attr-defined]
  if old_emb.use_multichain_encoding == use_multichain_encoding:
    return skeleton
  new_emb = CalibyPositionalEncodings(
    num_embeddings=int(old_emb.linear.weight.shape[0]),
    max_relative_feature=old_emb.max_relative_feature,
    use_multichain_encoding=use_multichain_encoding,
    key=jax.random.PRNGKey(0),
  )
  return eqx.tree_at(lambda m: m.mpnn.features.embeddings, skeleton, new_emb)


def _load_caliby_eqx(path: Path, checkpoint_id: str) -> eqx.Module:
  base_path = Path(str(path).removesuffix(".zst"))
  manifest_path = base_path.with_suffix(".manifest.json")
  model_version = (
    1 if ("v1" in checkpoint_id or "distill" in checkpoint_id or "packer" in checkpoint_id) else 0
  )
  kind = (
    "packer" if checkpoint_id in CALIBY_PACKER_CHECKPOINTS or "packer" in path.name else "potts"
  )
  meta: dict[str, Any] = {}
  if manifest_path.is_file():
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    kind = str(meta.get("kind", kind))
    model_version = int(meta.get("model_version", model_version))

  default_use_mc = (kind == "packer") or (checkpoint_id == "soluble_caliby_v1")
  use_multichain_encoding = bool(meta.get("use_multichain_encoding", default_use_mc))

  if kind == "packer":
    skeleton: eqx.Module = CalibySidechainMLP(
      in_channels=int(meta.get("in_channels", 230)),
      out_channels=int(meta.get("out_channels", 99)),
      depth=int(meta.get("depth", 4)),
      num_encoder_layers=int(meta.get("num_encoder_layers", 10)),
      num_decoder_layers=int(meta.get("num_decoder_layers", 10)),
      model_version=model_version,
      update_decoder_edges=bool(meta.get("update_decoder_edges", True)),
      has_w_out=bool(meta.get("has_w_out", True)),
      sigma_data=float(meta.get("sigma_data", 1.0)),
      s_min=float(meta.get("s_min", EDM_DEFAULT_S_MIN)),
      s_max=float(meta.get("s_max", EDM_DEFAULT_S_MAX)),
      rho=float(meta.get("rho", EDM_DEFAULT_RHO)),
      key=jax.random.PRNGKey(0),
    )
  else:
    skeleton = CalibyModel(
      num_encoder_layers=int(meta.get("num_encoder_layers", 3)),
      num_decoder_layers=int(meta.get("num_decoder_layers", 3)),
      model_version=model_version,
      parameterization=str(meta.get("parameterization", "factor")),
      use_sequence=bool(meta.get("use_sequence", True)),
      update_decoder_edges=bool(meta.get("update_decoder_edges", True)),
      has_w_out=bool(meta.get("has_w_out", False)),
      has_bg=bool(meta.get("has_bg", False)),
      bg_dim=int(meta.get("bg_dim", 1)),
      key=jax.random.PRNGKey(0),
    )

  skeleton = _apply_multichain_encoding(skeleton, use_multichain_encoding=use_multichain_encoding)

  if path.suffix == ".zst":
    import io  # noqa: PLC0415

    import zstandard as zstd  # noqa: PLC0415

    raw_bytes = zstd.ZstdDecompressor().decompress(path.read_bytes())
    return eqx.tree_deserialise_leaves(io.BytesIO(raw_bytes), skeleton)
  return eqx.tree_deserialise_leaves(path, skeleton)


def _load_caliby_torch(path: Path) -> eqx.Module:
  raw = load_restricted_torch_checkpoint(path)
  if "packer" in path.name:
    return convert_caliby_packer_state_dict(raw)
  return convert_caliby_potts_state_dict(raw)


class CalibyDriver:
  """FamilyDriver implementation for the Caliby model family."""

  name = "caliby"
  options_type = CalibyOptions
  mpnn_fallback_purposes: frozenset[str] = frozenset()
  design_support = DesignSupport(
    honoured={
      "sample_start": ("sample",),
      "num_samples": ("sample",),
      "omit_aa": ("sample",),
      "omit_aa_per_position": ("sample",),
      "caliby": ("sample", "score:*"),
    },
    partial={
      "temperature": Partial(
        ("sample",),
        "a lone 0.1 counts as unset and caliby.potts_temperature is used",
      ),
      "sequences_to_score": Partial(
        ("score:*",),
        "candidates for score:energy; the driver refuses them itself for score:nll and logits",
      ),
    },
    not_relevant={"ligand_ablation": "protein-only model; no ligand atoms are read"},
    refused=(
      *REFUSED_BY_EVERY_DRIVER,
      "num_samples_per_pdb",
      "bias",
      "fixed_positions",
      "fixed_mask",
      "fixed_tokens",
      "tied_positions",
      "backbone_noise",
      "ligand_conditioning",
      *other_family_blocks("caliby"),
    ),
    advice=dict.fromkeys(("fixed_positions", "fixed_mask", "fixed_tokens", "tied_positions"), "Express position constraints through caliby.pos_constraint_csv."),
  )

  def refused_design_options(self, spec: Any, purpose: str) -> dict[str, str]:  # noqa: ANN401
    """A packer checkpoint packs the input sequence once per structure."""
    del purpose
    if not _is_packer_checkpoint(spec):
      return {}
    advice = "A packer checkpoint keeps the input sequence and returns one packing; unset it."
    return {"num_samples": advice, "temperature": advice, "sample_start": advice}

  def handles(self, spec: Any, purpose: str) -> bool:  # noqa: ANN401
    """Return whether ``purpose`` is handled for this checkpoint.

    A packer checkpoint handles only ``sample``. A Potts checkpoint handles
    ``sample``, ``score:energy``, ``score:nll``, and ``score:logits``.

    Parameters
    ----------
    spec : Any
      Run or score specification.
    purpose : str
      Execution purpose string.

    Returns
    -------
    bool
      Whether ``purpose`` is handled natively by ``CalibyDriver``.
    """
    if _is_packer_checkpoint(spec):
      return purpose == "sample"
    return purpose in _HANDLED

  def load(self, spec: Any) -> eqx.Module:  # noqa: ANN401
    """Load a converted ``CalibyModel`` or ``CalibySidechainMLP`` checkpoint.

    Sequence design (Potts) and sidechain packing (EDM diffusion) remain separate
    single-checkpoint runs, matching upstream ``CalibyModel.sample`` vs ``sidechain_pack``.

    Parameters
    ----------
    spec : Any
      Run or score specification.

    Returns
    -------
    eqx.Module
      Loaded ``CalibyModel`` or ``CalibySidechainMLP``.
    """
    _reject_unsupported_constraints(spec)
    ckpt_id = _checkpoint_id(spec)
    local = getattr(spec, "model_local_path", None)
    if local is not None:
      path = Path(str(local))
      if path.suffix.lower() in (".ckpt", ".pt", ".pth"):
        return _load_caliby_torch(path)
      return _load_caliby_eqx(path, ckpt_id)
    artifact = _resolve_driver_checkpoint(spec, "caliby", checkpoint_id=ckpt_id)
    if artifact is None:
      msg = (
        "CalibyDriver requires model_local_path, a checkpoint registry entry with sha256, "
        "or a checkpoint_id in the pinned family table (aminx.io.weights.family_checkpoints)"
      )
      raise ValueError(msg)
    return _load_caliby_eqx(Path(artifact), ckpt_id)

  def mpnn_core(self, model: eqx.Module) -> Any:  # noqa: ANN401
    """Caliby uses its own 32-token AF3 vocabulary and does not expose a stock 21-token Aminx core.

    Parameters
    ----------
    model : eqx.Module
      Loaded Caliby model.

    Returns
    -------
    Any
      Never returns; always raises ``ValueError``.

    Raises
    ------
    ValueError
      Always raised if a non-handled fallback purpose requests ``mpnn_core``.
    """
    del model
    msg = "caliby does not support stock ProteinMPNN fallback purposes"
    raise ValueError(msg)

  def batches(self, spec: Any) -> Iterator[FamilyBatch]:  # noqa: ANN401
    """Yield one ``FamilyBatch`` per input structure or conformer-file ensemble.

    Parameters
    ----------
    spec : Any
      Run or score specification.

    Returns
    -------
    Iterator[FamilyBatch]
      Iterator of prepared single-structure batches.
    """
    pending: list[tuple[int, str]] = []
    for index, item in enumerate(_inputs(spec)):
      try:
        prepared = _prepare_structure(item, spec)
      except PottsInputError as exc:
        pending.append((index, str(exc)))
        continue
      yield FamilyBatch(
        input_indices=(index,),
        arrays={"prepared": (prepared,)},
        skipped=tuple(pending),
        lengths=(int(prepared.atom23_xyz.shape[0]),),
      )
      pending = []
    if pending:
      yield FamilyBatch(
        input_indices=(),
        arrays={"prepared": ()},
        skipped=tuple(pending),
        lengths=(),
      )

  def axes(self, spec: Any, purpose: str, batch: FamilyBatch) -> list[AxisSpec]:  # noqa: ANN401
    """Plan tiling axes for Caliby execution.

    Parameters
    ----------
    spec : Any
      Run or score specification.
    purpose : str
      Execution purpose string.
    batch : FamilyBatch
      Current structure batch.

    Returns
    -------
    list[AxisSpec]
      Planned axis specifications.
    """
    del spec, purpose
    return [
      AxisSpec(
        name="structures",
        cardinality=max(len(batch.input_indices), 1),
        default_batch_size=1,
        heterogeneous=True,
        bucket_boundaries=bucket_ladder(),
      ),
    ]

  def stages(self, spec: Any, purpose: str, model: eqx.Module) -> FamilyStages:  # noqa: ANN401
    """Return the execution stage callable for ``purpose``.

    Parameters
    ----------
    spec : Any
      Run or score specification.
    purpose : str
      Execution purpose string.
    model : eqx.Module
      Loaded Caliby model.

    Returns
    -------
    FamilyStages
      Stage callable.

    Raises
    ------
    ValueError
      If ``purpose`` is ``score:nll`` or ``score:logits`` and ``sequences_to_score`` is set. Those
      purposes score the wild-type sequence only; the candidates are used by ``score:energy``.
    """
    candidates = tuple(getattr(spec, "sequences_to_score", ()) or ())
    if purpose in ("score:nll", "score:logits") and candidates:
      msg = (
        f"caliby {purpose} scores the wild-type sequence only and does not apply "
        "sequences_to_score; unset sequences_to_score, or use score:energy to score candidates"
      )
      raise ValueError(msg)
    return _CalibyStages(model, spec, purpose)

  def result_schema(self, spec: Any, purpose: str) -> Mapping[str, SinkArraySpec]:  # noqa: ANN401
    """Return sink array schema for ``purpose``.

    Parameters
    ----------
    spec : Any
      Run or score specification.
    purpose : str
      Execution purpose string.

    Returns
    -------
    Mapping[str, SinkArraySpec]
      Output array specifications.
    """
    if _is_packer_checkpoint(spec):
      if purpose != "sample":
        msg = f"caliby packer does not support purpose {purpose!r}"
        raise ValueError(msg)
      return {
        "sequences": SinkArraySpec(dims=("N_samples", "D_temp", "L"), dtype="int32", attrs={}),
        "packed_atom37_xyz": SinkArraySpec(dims=("L", "A", "3"), dtype="float32", attrs={}),
      }
    if purpose == "score:energy":
      return {
        "energy": SinkArraySpec(dims=("N_cand",), dtype="float32", attrs={}),
        "candidate_ids": SinkArraySpec(dims=("N_cand",), dtype="int32", attrs={}),
      }
    if purpose == "score:logits":
      return {
        "logits": SinkArraySpec(dims=("L", "A"), dtype="float32", attrs={}),
      }
    if purpose == "score:nll":
      return {
        "nll": SinkArraySpec(dims=("L",), dtype="float32", attrs={}),
      }
    if purpose == "sample":
      return {
        "sequences": SinkArraySpec(dims=("N_samples", "D_temp", "L"), dtype="int32", attrs={}),
        "energy": SinkArraySpec(dims=("N_samples", "D_temp"), dtype="float32", attrs={}),
      }
    msg = f"caliby does not support purpose {purpose!r}"
    raise ValueError(msg)


FAMILY_DRIVERS.register("caliby")(CalibyDriver())
