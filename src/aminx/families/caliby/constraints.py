"""Caliby positional constraints (``pos_constraint_csv``) and Potts symmetry folding.

Ports upstream ``ProteinDesignLab/caliby`` positional constraint parsing, checkpoint
validation, and Potts parameter symmetry folding/unfolding to pure JAX/NumPy with zero
``jax.vmap`` (L-DRV R1 compliant):

- ``caliby/eval/eval_utils/seq_des_utils.py`` (lines 35-62, 553-996):
  5-column ``pos_constraint_csv`` parsing (``fixed_pos_seq``, ``fixed_pos_scn``,
  ``fixed_pos_override_seq``, ``pos_restrict_aatype``, ``symmetry_pos``)
- ``caliby/model/seq_denoiser/denoisers/atom_mpnn_denoiser.py`` (lines 168-247,
  321-336, 578-659): distill checkpoint sidechain conditioning guard and Potts
  ``_fold_symmetry_pos`` / ``_unfold_symmetry_pos``.
"""

from __future__ import annotations

import csv
import io
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, TextIO, cast

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int

from aminx.families.caliby.potts import AMINX21_ALPHABET

VALID_POS_CONSTRAINT_COLUMNS: tuple[str, ...] = (
  "pdb_key",
  "fixed_pos_seq",
  "fixed_pos_scn",
  "fixed_pos_override_seq",
  "pos_restrict_aatype",
  "symmetry_pos",
)

CALIBY_DISTILL_CHECKPOINTS: frozenset[str] = frozenset(
  {
    "caliby_distill",
    "soluble_caliby_distill",
    "student-seq_des",
  },
)

_STANDARD_AA_SET: frozenset[str] = frozenset("ACDEFGHIKLMNPQRSTVWY")
_BACKBONE_ATOM_COUNT: int = 4

_RE_POS_RANGE = re.compile(r"^([A-Za-z])(\d+)(?:-(\d+))?$")
_RE_CHAIN_ONLY = re.compile(r"^([A-Za-z])$")


@dataclass(frozen=True)
class CalibyPosConstraints:
  """Raw per-structure positional constraints from a ``pos_constraint_csv`` row.

  Attributes
  ----------
  pdb_key : str
    Structure identifier (PDB/CIF stem without extension) matching the CSV ``pdb_key``.
  fixed_pos_seq : str | None
    Comma-separated PDB residue/range/chain selectors whose sequence identity is held
    fixed (e.g., ``"A1-5,B10"`` or ``"A"``).
  fixed_pos_scn : str | None
    Comma-separated selectors whose resolved sidechain atoms are conditioned on.
    Unsupported on distilled checkpoints (``caliby_distill``, ``soluble_caliby_distill``,
    ``student-seq_des``).
  fixed_pos_override_seq : str | None
    Comma-separated ``<selector>:<AA>`` mutations applied to the input sequence and
    automatically added to ``fixed_pos_seq`` (e.g., ``"A5:W,B12:C"``).
  pos_restrict_aatype : str | None
    Comma-separated ``<selector>:<allowed_AAs>`` per-position sampling restrictions
    (e.g., ``"A3:ACDE,B7:FYW"``).
  symmetry_pos : str | None
    Pipe-separated symmetry groups of comma-separated selectors that must receive
    identical sampled residues (e.g., ``"A1,B1|A2,B2"``).
  """

  pdb_key: str = ""
  fixed_pos_seq: str | None = None
  fixed_pos_scn: str | None = None
  fixed_pos_override_seq: str | None = None
  pos_restrict_aatype: str | None = None
  symmetry_pos: str | None = None

  @property
  def has_sidechain_conditioning(self) -> bool:
    """Return ``True`` if ``fixed_pos_scn`` specifies any sidechain positions."""
    return bool(self.fixed_pos_scn and self.fixed_pos_scn.strip())

  @property
  def is_empty(self) -> bool:
    """Return ``True`` if all five constraint fields are unset or empty."""
    return not any(
      field and field.strip()
      for field in (
        self.fixed_pos_seq,
        self.fixed_pos_scn,
        self.fixed_pos_override_seq,
        self.pos_restrict_aatype,
        self.symmetry_pos,
      )
    )


@dataclass(frozen=True)
class ResolvedPosConstraints:
  """Resolved token- and atom-level constraint masks for one structure of length ``L``.

  All array fields are pure JAX arrays directly compatible with
  :func:`aminx.families.caliby.potts_sampler.sample_potts`.

  Attributes
  ----------
  seq_cond_mask : Bool[Array, " L"]
    ``True`` at tokens whose sequence identity is fixed (``fixed_pos_seq`` union
    ``fixed_pos_override_seq``, propagated across symmetry groups).
  mask_sample : Bool[Array, " L"]
    ``True`` at valid tokens free to be sampled (``(~seq_cond_mask) & token_mask``).
  scn_cond_mask : Bool[Array, " L"]
    ``True`` at tokens selected by ``fixed_pos_scn``.
  atom_cond_mask : Float[Array, "L A"] | None
    Per-atom conditioning mask when ``atom23_mask`` is supplied: resolved backbone atoms
    ``0..3`` are conditioned everywhere, and sidechain atoms ``4..A-1`` are conditioned
    only where ``scn_cond_mask`` is ``True``.
  aatype : Int[Array, " L"]
    Input sequence tokens in ``alphabet`` order with ``fixed_pos_override_seq`` mutations
    applied.
  override_mask : Bool[Array, " L"]
    ``True`` at tokens mutated by ``fixed_pos_override_seq``.
  restrict_pos_mask : Bool[Array, " L"]
    ``True`` at tokens constrained by ``pos_restrict_aatype``.
  allowed_aatype_mask : Bool[Array, "L C"]
    Allowed state boolean mask (``True`` = allowed) in ``alphabet`` order.
  omit_mask : Bool[Array, "L C"]
    Disallowed state boolean mask (``True`` = banned at restricted positions) directly
    compatible with ``sample_potts(..., omit_mask=...)``.
  logit_mask : Float[Array, "L C"]
    Additive logit mask (``0.0`` allowed, ``-inf`` disallowed at restricted positions).
  symmetry_groups : tuple[tuple[int, ...], ...]
    Disjoint groups of 0-based token indices tied symmetrically; index ``0`` of each
    group is the representative position folded onto by :func:`fold_symmetry_pos`.
  alphabet : str
    Amino-acid token alphabet corresponding to axis ``C`` and ``aatype`` indices.
  """

  seq_cond_mask: Bool[Array, " L"]
  mask_sample: Bool[Array, " L"]
  scn_cond_mask: Bool[Array, " L"]
  atom_cond_mask: Float[Array, "L A"] | None
  aatype: Int[Array, " L"]
  override_mask: Bool[Array, " L"]
  restrict_pos_mask: Bool[Array, " L"]
  allowed_aatype_mask: Bool[Array, "L C"]
  omit_mask: Bool[Array, "L C"]
  logit_mask: Float[Array, "L C"]
  symmetry_groups: tuple[tuple[int, ...], ...]
  alphabet: str = AMINX21_ALPHABET

  @property
  def pos_restrict_aatype(self) -> tuple[Bool[Array, " L"], Bool[Array, "L C"]] | None:
    """Return ``(restrict_pos_mask, allowed_aatype_mask)`` for ``sample_potts``, or ``None``."""
    if not bool(np.any(np.asarray(self.restrict_pos_mask))):
      return None
    return (self.restrict_pos_mask, self.allowed_aatype_mask)

  @property
  def has_sidechain_conditioning(self) -> bool:
    """Return ``True`` if any token or sidechain atom has sidechain conditioning active."""
    if bool(np.any(np.asarray(self.scn_cond_mask))):
      return True
    if self.atom_cond_mask is not None and self.atom_cond_mask.shape[-1] > _BACKBONE_ATOM_COUNT:
      return bool(np.any(np.asarray(self.atom_cond_mask)[..., _BACKBONE_ATOM_COUNT:] > 0))
    return False

  @property
  def has_symmetry(self) -> bool:
    """Return ``True`` if at least one symmetry group is present."""
    return len(self.symmetry_groups) > 0


class FoldedPottsParams(NamedTuple):
  """Potts model parameters returned by :func:`fold_symmetry_pos`.

  Attributes
  ----------
  h : Float[Array, "... L C"]
    Folded sitewise fields with non-representative symmetric sites zeroed.
  J : Float[Array, "... L K C C"]
    Folded pairwise couplings (dense ``K = L`` when folded) with non-representative
    symmetric rows/columns zeroed.
  edge_idx : Int[Array, "... L K"]
    Neighbor index table (dense ``0..L-1`` when folded).
  mask_i : Float[Array, "... L"]
    Node mask with non-representative symmetric sites set to ``0.0``.
  mask_ij : Float[Array, "... L K"]
    Edge mask with non-representative symmetric rows/columns set to ``0.0``.
  """

  h: Float[Array, "... L C"]
  J: Float[Array, "... L K C C"]
  edge_idx: Int[Array, "... L K"]
  mask_i: Float[Array, "... L"]
  mask_ij: Float[Array, "... L K"]


def _clean_cell(raw: str | None) -> str | None:
  """Normalize an optional CSV cell to ``None`` when blank."""
  if raw is None:
    return None
  return raw.strip() or None


def _parse_csv_stream(stream: TextIO) -> dict[str, CalibyPosConstraints]:
  """Parse a ``pos_constraint_csv`` text stream into a ``pdb_key``-indexed mapping."""
  reader = csv.DictReader(stream)
  fieldnames = reader.fieldnames
  if fieldnames is None or len(fieldnames) == 0:
    msg = "pos_constraint_csv is empty or missing a header row."
    raise ValueError(msg)

  cleaned_fields = [name.strip() for name in fieldnames]
  if len(set(cleaned_fields)) != len(cleaned_fields):
    msg = f"Duplicate columns in pos_constraint_csv header: {cleaned_fields}"
    raise ValueError(msg)
  if "pdb_key" not in cleaned_fields:
    msg = f"pos_constraint_csv must contain a 'pdb_key' column; found columns: {cleaned_fields}"
    raise ValueError(msg)
  invalid_cols = sorted(set(cleaned_fields) - set(VALID_POS_CONSTRAINT_COLUMNS))
  if invalid_cols:
    msg = (
      f"Invalid columns in pos_constraint_csv: {invalid_cols}. "
      f"Expected subset of {list(VALID_POS_CONSTRAINT_COLUMNS)}."
    )
    raise ValueError(msg)

  reader.fieldnames = cleaned_fields
  parsed: dict[str, CalibyPosConstraints] = {}

  for line_no, row in enumerate(reader, start=2):
    if None in row:
      msg = (
        f"pos_constraint_csv row {line_no} has extra unnamed fields: {row[None]!r}. "
        "Quote fields containing commas."
      )
      raise ValueError(msg)

    # Skip completely blank lines
    if all(_clean_cell(val) is None for val in row.values()):
      continue

    pdb_key = _clean_cell(row.get("pdb_key"))
    if pdb_key is None:
      msg = f"pos_constraint_csv row {line_no} is missing a non-empty 'pdb_key'."
      raise ValueError(msg)
    if pdb_key in parsed:
      msg = f"Duplicate pdb_key {pdb_key!r} in pos_constraint_csv (row {line_no})."
      raise ValueError(msg)

    parsed[pdb_key] = CalibyPosConstraints(
      pdb_key=pdb_key,
      fixed_pos_seq=_clean_cell(row.get("fixed_pos_seq")),
      fixed_pos_scn=_clean_cell(row.get("fixed_pos_scn")),
      fixed_pos_override_seq=_clean_cell(row.get("fixed_pos_override_seq")),
      pos_restrict_aatype=_clean_cell(row.get("pos_restrict_aatype")),
      symmetry_pos=_clean_cell(row.get("symmetry_pos")),
    )

  return parsed


def parse_pos_constraint_csv_text(text: str) -> dict[str, CalibyPosConstraints]:
  """Parse Caliby ``pos_constraint_csv`` content from an in-memory string.

  Parameters
  ----------
  text : str
    CSV text with a ``pdb_key`` column and any subset of the 5 constraint columns.

  Returns
  -------
  dict[str, CalibyPosConstraints]
    Mapping from ``pdb_key`` to :class:`CalibyPosConstraints`.
  """
  return _parse_csv_stream(io.StringIO(text))


def parse_pos_constraint_csv(
  source: str | os.PathLike[str] | TextIO,
) -> dict[str, CalibyPosConstraints]:
  """Parse a Caliby ``pos_constraint_csv`` file or text stream.

  Parameters
  ----------
  source : str | os.PathLike[str] | TextIO
    Filesystem path to a CSV file or an open text stream.

  Returns
  -------
  dict[str, CalibyPosConstraints]
    Mapping from ``pdb_key`` to :class:`CalibyPosConstraints`.
  """
  if isinstance(source, (str, os.PathLike)):
    path = Path(os.fspath(source))
    with path.open("r", encoding="utf-8", newline="") as handle:
      return _parse_csv_stream(handle)
  return _parse_csv_stream(source)


def _is_distill_checkpoint(checkpoint_id: str, *, task: str | None = None) -> bool:
  """Return ``True`` if ``checkpoint_id`` or ``task`` identifies a distilled Caliby model."""
  if task is not None and task.strip().lower() == "student-seq_des":
    return True
  norm = checkpoint_id.strip().lower()
  if norm in CALIBY_DISTILL_CHECKPOINTS:
    return True
  return "distill" in norm or "student-seq_des" in norm


def validate_constraints_for_checkpoint(
  constraints: (
    CalibyPosConstraints | ResolvedPosConstraints | Mapping[str, CalibyPosConstraints] | None
  ),
  checkpoint_id: str,
  *,
  task: str | None = None,
) -> None:
  """Validate positional constraints against a Caliby checkpoint's supported features.

  Matches upstream ``AtomMPNNDenoiser._validate_no_sidechain_conditioning``
  (``atom_mpnn_denoiser.py:321-336``): distilled checkpoints (``caliby_distill``,
  ``soluble_caliby_distill``, ``student-seq_des``) do not support sidechain atom
  conditioning (``fixed_pos_scn``).

  Parameters
  ----------
  constraints : CalibyPosConstraints | ResolvedPosConstraints | Mapping[str, CalibyPosConstraints] | None
    Raw constraints, resolved constraints, or a parsed ``pdb_key`` mapping.
  checkpoint_id : str
    Caliby checkpoint identifier (e.g., ``"caliby"``, ``"caliby_distill"``,
    ``"soluble_caliby_distill"``, ``"student-seq_des"``).
  task : str | None, optional
    Optional upstream task name (e.g., ``"student-seq_des"``).

  Returns
  -------
  None
    Returns ``None`` if valid; raises ``ValueError`` otherwise.
  """
  if constraints is None:
    return
  if isinstance(constraints, Mapping):
    mapping = cast("Mapping[str, CalibyPosConstraints]", constraints)
    for item in mapping.values():
      validate_constraints_for_checkpoint(item, checkpoint_id, task=task)
    return

  if _is_distill_checkpoint(checkpoint_id, task=task) and constraints.has_sidechain_conditioning:
    msg = (
      f"Checkpoint {checkpoint_id!r} (caliby_distill/student-seq_des) does not support "
      "conditioning on sidechain atoms (fixed_pos_scn). Use fixed_pos_seq to fix sequence "
      "identities, or use a non-distilled Caliby checkpoint when fixed_pos_scn is required."
    )
    raise ValueError(msg)


class _ResidueIndexMap:
  """Fast lookup from PDB ``(chain_id, res_id)`` selectors to 0-based token indices."""

  def __init__(
    self,
    chain_ids: Sequence[str] | np.ndarray,
    residue_idx: np.ndarray,
    token_mask: np.ndarray,
  ) -> None:
    self.chain_to_indices: dict[str, list[int]] = {}
    self.pos_to_index: dict[tuple[str, int], int] = {}
    self.index_to_label: dict[int, str] = {}

    for idx in range(residue_idx.shape[0]):
      if not bool(token_mask[idx]):
        continue
      chain = str(chain_ids[idx]).strip()
      res_id = int(residue_idx[idx])
      key = (chain, res_id)
      if key in self.pos_to_index:
        msg = (
          f"Duplicate valid residue selector {chain}{res_id} at token indices "
          f"{self.pos_to_index[key]} and {idx}."
        )
        raise ValueError(msg)
      self.pos_to_index[key] = idx
      self.chain_to_indices.setdefault(chain, []).append(idx)
      self.index_to_label[idx] = f"{chain}{res_id}"

  @property
  def available_chains(self) -> list[str]:
    return sorted(self.chain_to_indices.keys())

  def resolve_single_selector(
    self,
    selector: str,
    *,
    allow_missing_in_ranges: bool = False,
  ) -> list[int]:
    """Resolve one selector token (``'A'``, ``'A10'``, or ``'A10-25'``) to token indices."""
    token = selector.strip()
    if not token:
      msg = "Empty position selector encountered."
      raise ValueError(msg)

    match_range = _RE_POS_RANGE.match(token)
    if match_range is not None:
      chain = match_range.group(1)
      start_res = int(match_range.group(2))
      end_str = match_range.group(3)
      end_res = int(end_str) if end_str is not None else start_res

      if end_res < start_res:
        msg = f"Invalid residue range {token!r}: start residue {start_res} > end residue {end_res}."
        raise ValueError(msg)
      if chain not in self.chain_to_indices:
        msg = (
          f"Unknown chain ID {chain!r} in selector {token!r}; "
          f"available chains: {self.available_chains}."
        )
        raise ValueError(msg)

      if end_str is None:
        key = (chain, start_res)
        if key not in self.pos_to_index:
          msg = f"Unknown residue {token!r}: residue {start_res} not found in chain {chain!r}."
          raise ValueError(msg)
        return [self.pos_to_index[key]]

      indices: list[int] = []
      missing: list[int] = []
      for res_id in range(start_res, end_res + 1):
        key = (chain, res_id)
        if key in self.pos_to_index:
          indices.append(self.pos_to_index[key])
        else:
          missing.append(res_id)

      if missing and not allow_missing_in_ranges:
        sample_missing = ", ".join(f"{chain}{r}" for r in missing[:5])
        suffix = "..." if len(missing) > 5 else ""
        msg = (
          f"Unknown residue(s) in range selector {token!r}: "
          f"{sample_missing}{suffix} not found in chain {chain!r}."
        )
        raise ValueError(msg)
      if not indices:
        msg = f"Range selector {token!r} matched zero residues in chain {chain!r}."
        raise ValueError(msg)
      return indices

    match_chain = _RE_CHAIN_ONLY.match(token)
    if match_chain is not None:
      chain = match_chain.group(1)
      if chain not in self.chain_to_indices:
        msg = (
          f"Unknown chain ID {chain!r} in selector {token!r}; "
          f"available chains: {self.available_chains}."
        )
        raise ValueError(msg)
      return list(self.chain_to_indices[chain])

    msg = (
      f"Invalid position selector {token!r}; expected '<chain>', '<chain><res_id>', "
      "or '<chain><start>-<end>' (e.g., 'A', 'B10', 'A1-5')."
    )
    raise ValueError(msg)

  def resolve_selector_list(
    self,
    selector_str: str | None,
    *,
    allow_missing_in_ranges: bool = False,
  ) -> list[int]:
    """Resolve a comma-separated selector string to an ordered list of token indices."""
    if selector_str is None:
      return []
    stripped = selector_str.strip()
    if not stripped:
      return []
    raw_items = stripped.split(",")
    indices: list[int] = []
    for raw_item in raw_items:
      item = raw_item.strip()
      if not item:
        msg = f"Malformed selector list {selector_str!r}: empty entry between commas."
        raise ValueError(msg)
      indices.extend(
        self.resolve_single_selector(item, allow_missing_in_ranges=allow_missing_in_ranges),
      )
    return indices


def _validate_alphabet(alphabet: str) -> dict[str, int]:
  """Validate that ``alphabet`` covers all 20 standard amino acids and return letter->idx."""
  missing = sorted(_STANDARD_AA_SET - set(alphabet))
  if missing:
    msg = f"Alphabet {alphabet!r} is missing standard amino acids: {missing}."
    raise ValueError(msg)
  return {ch: idx for idx, ch in enumerate(alphabet)}


def _parse_override_entries(
  override_str: str | None,
  index_map: _ResidueIndexMap,
  aa_to_idx: Mapping[str, int],
  *,
  allow_missing_in_ranges: bool,
) -> dict[int, int]:
  """Parse ``fixed_pos_override_seq`` (e.g., ``'A5:W,B10:C'``) into ``{token_idx: aa_idx}``."""
  if override_str is None or not override_str.strip():
    return {}
  overrides: dict[int, int] = {}
  for raw_item in override_str.strip().split(","):
    item = raw_item.strip()
    if not item:
      msg = f"Malformed fixed_pos_override_seq {override_str!r}: empty entry between commas."
      raise ValueError(msg)
    parts = item.split(":")
    if len(parts) != 2:
      msg = f"Invalid override format {item!r}; expected '<selector>:<AA>' (e.g., 'A5:W')."
      raise ValueError(msg)
    pos_str, aa_str = parts[0].strip(), parts[1].strip()
    if len(aa_str) != 1 or aa_str not in _STANDARD_AA_SET:
      msg = (
        f"Invalid override amino acid {aa_str!r} in {item!r}; expected a single standard "
        "uppercase amino acid letter (ACDEFGHIKLMNPQRSTVWY)."
      )
      raise ValueError(msg)
    aa_idx = aa_to_idx[aa_str]
    for tok_idx in index_map.resolve_single_selector(
      pos_str,
      allow_missing_in_ranges=allow_missing_in_ranges,
    ):
      prev = overrides.get(tok_idx)
      if prev is not None and prev != aa_idx:
        label = index_map.index_to_label[tok_idx]
        msg = (
          f"Conflicting fixed_pos_override_seq entries for position {label}: "
          f"cannot override to two different amino acids."
        )
        raise ValueError(msg)
      overrides[tok_idx] = aa_idx
  return overrides


def _parse_restrict_entries(
  restrict_str: str | None,
  index_map: _ResidueIndexMap,
  aa_to_idx: Mapping[str, int],
  *,
  allow_missing_in_ranges: bool,
) -> dict[int, set[int]]:
  """Parse ``pos_restrict_aatype`` (e.g., ``'A3:ACDE,B7:FYW'``) into ``{token_idx: allowed_set}``."""
  if restrict_str is None or not restrict_str.strip():
    return {}
  restrictions: dict[int, set[int]] = {}
  for raw_item in restrict_str.strip().split(","):
    item = raw_item.strip()
    if not item:
      msg = f"Malformed pos_restrict_aatype {restrict_str!r}: empty entry between commas."
      raise ValueError(msg)
    parts = item.split(":")
    if len(parts) != 2:
      msg = f"Invalid restriction format {item!r}; expected '<selector>:<AAs>' (e.g., 'A3:ACDE')."
      raise ValueError(msg)
    pos_str, aa_str = parts[0].strip(), parts[1].strip()
    if not aa_str:
      msg = f"Empty allowed amino acid set in pos_restrict_aatype entry {item!r}."
      raise ValueError(msg)
    allowed_idxs: set[int] = set()
    for ch in aa_str:
      if ch not in _STANDARD_AA_SET:
        msg = (
          f"Invalid amino acid {ch!r} in pos_restrict_aatype entry {item!r}; expected standard "
          "uppercase amino acid letters (ACDEFGHIKLMNPQRSTVWY)."
        )
        raise ValueError(msg)
      allowed_idxs.add(aa_to_idx[ch])

    for tok_idx in index_map.resolve_single_selector(
      pos_str,
      allow_missing_in_ranges=allow_missing_in_ranges,
    ):
      if tok_idx in restrictions:
        inter = restrictions[tok_idx] & allowed_idxs
        if not inter:
          label = index_map.index_to_label[tok_idx]
          msg = (
            f"Conflicting pos_restrict_aatype entries for position {label}: "
            "intersection of allowed amino acid sets is empty."
          )
          raise ValueError(msg)
        restrictions[tok_idx] = inter
      else:
        restrictions[tok_idx] = set(allowed_idxs)
  return restrictions


def _parse_symmetry_groups(
  symmetry_str: str | None,
  index_map: _ResidueIndexMap,
  *,
  allow_missing_in_ranges: bool,
) -> tuple[tuple[int, ...], ...]:
  """Parse ``symmetry_pos`` (e.g., ``'A1,B1|A2,B2'``) into disjoint token index groups."""
  if symmetry_str is None or not symmetry_str.strip():
    return ()

  groups: list[tuple[int, ...]] = []
  seen_global: dict[int, int] = {}
  for group_idx, raw_group in enumerate(symmetry_str.strip().split("|")):
    group_str = raw_group.strip()
    if not group_str:
      msg = f"Malformed symmetry_pos {symmetry_str!r}: empty group between '|' separators."
      raise ValueError(msg)
    indices = index_map.resolve_selector_list(
      group_str,
      allow_missing_in_ranges=allow_missing_in_ranges,
    )
    if len(indices) < 2:
      msg = f"Symmetry group {group_str!r} must contain at least 2 positions; got {len(indices)}."
      raise ValueError(msg)
    seen_local: set[int] = set()
    for tok_idx in indices:
      label = index_map.index_to_label[tok_idx]
      if tok_idx in seen_local:
        msg = f"Duplicate position {label} within symmetry group {group_str!r}."
        raise ValueError(msg)
      if tok_idx in seen_global:
        msg = (
          f"Conflicting symmetry_pos: position {label} appears in multiple symmetry groups "
          f"(group {seen_global[tok_idx]} and group {group_idx})."
        )
        raise ValueError(msg)
      seen_local.add(tok_idx)
      seen_global[tok_idx] = group_idx
    groups.append(tuple(indices))
  return tuple(groups)


def _reconcile_symmetry_constraints(
  symmetry_groups: tuple[tuple[int, ...], ...],
  seq_cond_mask: np.ndarray,
  aatype_np: np.ndarray,
  restrict_pos_mask: np.ndarray,
  allowed_aatype_mask: np.ndarray,
  index_map: _ResidueIndexMap,
) -> None:
  """Validate and propagate fixed-sequence / AA-restriction constraints within symmetry groups."""
  for group in symmetry_groups:
    fixed_members = [idx for idx in group if bool(seq_cond_mask[idx])]
    restricted_members = [idx for idx in group if bool(restrict_pos_mask[idx])]
    labels = [index_map.index_to_label[idx] for idx in group]

    if fixed_members:
      fixed_aas = {int(aatype_np[idx]) for idx in fixed_members}
      if len(fixed_aas) > 1:
        msg = (
          f"Conflicting fixed amino acids within symmetry group {labels}: "
          "all fixed positions in a symmetry group must share the same residue type."
        )
        raise ValueError(msg)
      target_aa = next(iter(fixed_aas))
      for r_idx in restricted_members:
        if not bool(allowed_aatype_mask[r_idx, target_aa]):
          r_label = index_map.index_to_label[r_idx]
          msg = (
            f"Conflicting fixed sequence and pos_restrict_aatype at {r_label} within "
            f"symmetry group {labels}: fixed residue is disallowed by restriction."
          )
          raise ValueError(msg)
      # Propagate the fixed residue identity to every member (including representative group[0])
      for idx in group:
        aatype_np[idx] = target_aa
        seq_cond_mask[idx] = True
        restrict_pos_mask[idx] = False
        allowed_aatype_mask[idx, :] = False
        allowed_aatype_mask[idx, target_aa] = True
    elif restricted_members:
      joint_allowed = np.ones((allowed_aatype_mask.shape[-1],), dtype=bool)
      for r_idx in restricted_members:
        joint_allowed &= allowed_aatype_mask[r_idx]
      if not bool(np.any(joint_allowed)):
        msg = (
          f"Conflicting pos_restrict_aatype constraints within symmetry group {labels}: "
          "intersection of allowed amino acids across symmetric positions is empty."
        )
        raise ValueError(msg)
      for idx in group:
        restrict_pos_mask[idx] = True
        allowed_aatype_mask[idx, :] = joint_allowed


def _validate_structure_inputs(
  chain_ids: Sequence[str] | np.ndarray,
  residue_idx: Sequence[int] | np.ndarray | jax.Array,
  aatype: Sequence[int] | np.ndarray | jax.Array,
  token_mask: np.ndarray | jax.Array | None,
  atom23_mask: np.ndarray | jax.Array | None,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
  """Validate structure metadata arrays and convert them to host NumPy arrays."""
  chain_list = [str(c).strip() for c in chain_ids]
  res_np = np.asarray(residue_idx, dtype=np.int32)
  aa_np = np.asarray(aatype, dtype=np.int32).copy()

  if res_np.ndim != 1 or aa_np.ndim != 1:
    msg = f"residue_idx and aatype must be 1D; got shapes {res_np.shape} and {aa_np.shape}."
    raise ValueError(msg)
  seq_len = int(res_np.shape[0])
  if len(chain_list) != seq_len or int(aa_np.shape[0]) != seq_len:
    msg = (
      f"Length mismatch: len(chain_ids)={len(chain_list)}, "
      f"len(residue_idx)={seq_len}, len(aatype)={aa_np.shape[0]}."
    )
    raise ValueError(msg)

  if token_mask is None:
    tok_mask_bool = np.ones((seq_len,), dtype=bool)
  else:
    tm_np = np.asarray(token_mask)
    if tm_np.ndim != 1 or int(tm_np.shape[0]) != seq_len:
      msg = f"token_mask must have shape ({seq_len},), got {tm_np.shape}."
      raise ValueError(msg)
    tok_mask_bool = tm_np > 0

  atom_resolved_np: np.ndarray | None = None
  if atom23_mask is not None:
    atom_resolved_np = np.asarray(atom23_mask, dtype=np.float32)
    if (
      atom_resolved_np.ndim != 2
      or int(atom_resolved_np.shape[0]) != seq_len
      or int(atom_resolved_np.shape[1]) < _BACKBONE_ATOM_COUNT
    ):
      msg = (
        f"atom23_mask must have shape ({seq_len}, A) with A >= {_BACKBONE_ATOM_COUNT}, "
        f"got {atom_resolved_np.shape}."
      )
      raise ValueError(msg)

  return chain_list, res_np, aa_np, tok_mask_bool, atom_resolved_np


def _apply_constraint_fields(
  constraints: CalibyPosConstraints,
  index_map: _ResidueIndexMap,
  aa_to_idx: Mapping[str, int],
  *,
  aa_np: np.ndarray,
  seq_cond_np: np.ndarray,
  scn_cond_np: np.ndarray,
  override_np: np.ndarray,
  restrict_pos_np: np.ndarray,
  allowed_aa_np: np.ndarray,
  allow_missing_in_ranges: bool,
) -> tuple[tuple[int, ...], ...]:
  """Apply all five constraint columns in place and return parsed symmetry groups."""
  # 1. fixed_pos_override_seq (mutates aatype and adds to seq_cond_mask)
  overrides = _parse_override_entries(
    constraints.fixed_pos_override_seq,
    index_map,
    aa_to_idx,
    allow_missing_in_ranges=allow_missing_in_ranges,
  )
  for tok_idx, aa_idx in overrides.items():
    aa_np[tok_idx] = aa_idx
    override_np[tok_idx] = True
    seq_cond_np[tok_idx] = True

  # 2. fixed_pos_seq
  for tok_idx in index_map.resolve_selector_list(
    constraints.fixed_pos_seq,
    allow_missing_in_ranges=allow_missing_in_ranges,
  ):
    seq_cond_np[tok_idx] = True

  # 3. fixed_pos_scn (must not overlap with fixed_pos_override_seq)
  fixed_scn_idxs = index_map.resolve_selector_list(
    constraints.fixed_pos_scn,
    allow_missing_in_ranges=allow_missing_in_ranges,
  )
  override_scn_overlap = sorted(set(fixed_scn_idxs) & set(overrides.keys()))
  if override_scn_overlap:
    labels = [index_map.index_to_label[i] for i in override_scn_overlap]
    msg = (
      "Cannot fix sidechains (fixed_pos_scn) at positions where the sequence from "
      f"the PDB is overridden (fixed_pos_override_seq): {labels}."
    )
    raise ValueError(msg)
  for tok_idx in fixed_scn_idxs:
    scn_cond_np[tok_idx] = True

  # 4. pos_restrict_aatype (must not conflict with fixed_pos_seq / fixed_pos_override_seq)
  restrictions = _parse_restrict_entries(
    constraints.pos_restrict_aatype,
    index_map,
    aa_to_idx,
    allow_missing_in_ranges=allow_missing_in_ranges,
  )
  fixed_restrict_overlap = sorted(set(restrictions.keys()) & set(np.flatnonzero(seq_cond_np)))
  if fixed_restrict_overlap:
    labels = [index_map.index_to_label[i] for i in fixed_restrict_overlap]
    msg = (
      "Conflicting constraints at position(s) "
      f"{labels}: cannot simultaneously fix sequence identity (fixed_pos_seq/"
      "fixed_pos_override_seq) and restrict sampled amino acids (pos_restrict_aatype)."
    )
    raise ValueError(msg)
  for tok_idx, allowed_idxs in restrictions.items():
    restrict_pos_np[tok_idx] = True
    allowed_aa_np[tok_idx, :] = False
    for aa_idx in allowed_idxs:
      allowed_aa_np[tok_idx, aa_idx] = True

  # 5. symmetry_pos
  symmetry_groups = _parse_symmetry_groups(
    constraints.symmetry_pos,
    index_map,
    allow_missing_in_ranges=allow_missing_in_ranges,
  )
  if symmetry_groups:
    _reconcile_symmetry_constraints(
      symmetry_groups,
      seq_cond_np,
      aa_np,
      restrict_pos_np,
      allowed_aa_np,
      index_map,
    )
  return symmetry_groups


def resolve_pos_constraints(
  constraints: CalibyPosConstraints | None,
  *,
  chain_ids: Sequence[str] | np.ndarray,
  residue_idx: Sequence[int] | np.ndarray | jax.Array,
  aatype: Sequence[int] | np.ndarray | jax.Array,
  token_mask: np.ndarray | jax.Array | None = None,
  atom23_mask: np.ndarray | jax.Array | None = None,
  alphabet: str = AMINX21_ALPHABET,
  allow_missing_in_ranges: bool = False,
) -> ResolvedPosConstraints:
  """Resolve raw :class:`CalibyPosConstraints` onto token- and atom-level JAX masks.

  Parameters
  ----------
  constraints : CalibyPosConstraints | None
    Parsed row from :func:`parse_pos_constraint_csv`, or ``None`` for unconstrained design.
  chain_ids : Sequence[str] | np.ndarray
    Per-token PDB chain letters of length ``L`` (e.g., ``["A", "A", "B", "B"]``).
  residue_idx : Sequence[int] | np.ndarray | jax.Array
    Per-token integer PDB residue numbers (``res_id``) of length ``L``.
  aatype : Sequence[int] | np.ndarray | jax.Array
    Per-token integer sequence of length ``L`` encoded in ``alphabet``.
  token_mask : np.ndarray | jax.Array | None, optional
    Valid token mask of shape ``(L,)``. Defaults to all ones.
  atom23_mask : np.ndarray | jax.Array | None, optional
    Resolved atom mask of shape ``(L, A)`` with ``A >= 4`` where indices ``0..3`` are
    protein backbone atoms ``(N, CA, C, O)`` and ``4..A-1`` are sidechain atoms.
  alphabet : str, default=AMINX21_ALPHABET
    Token alphabet used for ``aatype`` and ``allowed_aatype_mask`` / ``omit_mask``.
  allow_missing_in_ranges : bool, default=False
    When ``False`` (default), any missing residue inside a range selector ``A1-10``
    raises ``ValueError``. Set ``True`` to skip missing residues inside ranges (single
    missing residues and empty ranges still raise ``ValueError``).

  Returns
  -------
  ResolvedPosConstraints
    Resolved JAX arrays and symmetry groups ready for :func:`fold_symmetry_pos` and
    :func:`aminx.families.caliby.potts_sampler.sample_potts`.
  """
  aa_to_idx = _validate_alphabet(alphabet)
  num_states = len(alphabet)
  chain_list, res_np, aa_np, tok_mask_bool, atom_resolved_np = _validate_structure_inputs(
    chain_ids,
    residue_idx,
    aatype,
    token_mask,
    atom23_mask,
  )
  seq_len = int(res_np.shape[0])

  seq_cond_np = np.zeros((seq_len,), dtype=bool)
  scn_cond_np = np.zeros((seq_len,), dtype=bool)
  override_np = np.zeros((seq_len,), dtype=bool)
  restrict_pos_np = np.zeros((seq_len,), dtype=bool)
  allowed_aa_np = np.zeros((seq_len, num_states), dtype=bool)
  for ch in _STANDARD_AA_SET:
    allowed_aa_np[:, aa_to_idx[ch]] = True
  symmetry_groups: tuple[tuple[int, ...], ...] = ()

  if constraints is not None and not constraints.is_empty:
    index_map = _ResidueIndexMap(chain_list, res_np, tok_mask_bool)
    symmetry_groups = _apply_constraint_fields(
      constraints,
      index_map,
      aa_to_idx,
      aa_np=aa_np,
      seq_cond_np=seq_cond_np,
      scn_cond_np=scn_cond_np,
      override_np=override_np,
      restrict_pos_np=restrict_pos_np,
      allowed_aa_np=allowed_aa_np,
      allow_missing_in_ranges=allow_missing_in_ranges,
    )

  mask_sample_np = (~seq_cond_np) & tok_mask_bool
  omit_mask_np = restrict_pos_np[:, None] & (~allowed_aa_np)
  logit_mask_np = np.where(omit_mask_np, -np.inf, 0.0).astype(np.float32)

  atom_cond_arr: jax.Array | None = None
  if atom_resolved_np is not None:
    bb_only = np.zeros_like(atom_resolved_np)
    bb_only[:, :_BACKBONE_ATOM_COUNT] = atom_resolved_np[:, :_BACKBONE_ATOM_COUNT]
    atom_cond_np = np.where(scn_cond_np[:, None], atom_resolved_np, bb_only)
    atom_cond_arr = jnp.asarray(atom_cond_np, dtype=jnp.float32)

  return ResolvedPosConstraints(
    seq_cond_mask=jnp.asarray(seq_cond_np, dtype=jnp.bool_),
    mask_sample=jnp.asarray(mask_sample_np, dtype=jnp.bool_),
    scn_cond_mask=jnp.asarray(scn_cond_np, dtype=jnp.bool_),
    atom_cond_mask=atom_cond_arr,
    aatype=jnp.asarray(aa_np, dtype=jnp.int32),
    override_mask=jnp.asarray(override_np, dtype=jnp.bool_),
    restrict_pos_mask=jnp.asarray(restrict_pos_np, dtype=jnp.bool_),
    allowed_aatype_mask=jnp.asarray(allowed_aa_np, dtype=jnp.bool_),
    omit_mask=jnp.asarray(omit_mask_np, dtype=jnp.bool_),
    logit_mask=jnp.asarray(logit_mask_np, dtype=jnp.float32),
    symmetry_groups=symmetry_groups,
    alphabet=alphabet,
  )


def _normalize_batch_symmetry_groups(
  symmetry_pos: Sequence[Sequence[int]] | Sequence[Sequence[Sequence[int]]],
  batch_size: int,
  seq_len: int,
  *,
  allow_per_batch: bool,
) -> list[list[list[int]]]:
  """Normalize shared or per-batch symmetry group specs into ``list[list[list[int]]]``."""
  if len(symmetry_pos) == 0:
    return [[] for _ in range(batch_size)]

  # Determine whether symmetry_pos is a single structure's groups (depth 2: list[list[int]])
  # or a per-batch list of group lists (depth 3: list[list[list[int]]]).
  first = symmetry_pos[0]
  is_per_batch = False
  if isinstance(first, Sequence) and not isinstance(first, (str, bytes)):
    if len(first) == 0:
      # Empty inner sequence: could be [[]]` per-batch (batch item with no symmetry)
      is_per_batch = allow_per_batch and len(symmetry_pos) == batch_size
    elif isinstance(first[0], Sequence) and not isinstance(first[0], (str, bytes)):
      is_per_batch = True
    elif not isinstance(first[0], (int, np.integer)):
      msg = f"Invalid symmetry_pos entry type: {type(first[0]).__name__}"
      raise TypeError(msg)
  else:
    msg = "symmetry_pos must be a sequence of symmetry index groups (e.g., [(0, 5), (1, 6)])."
    raise TypeError(msg)

  if is_per_batch:
    if not allow_per_batch:
      msg = "Per-batch symmetry_pos requires batched input tensors."
      raise ValueError(msg)
    if len(symmetry_pos) != batch_size:
      msg = f"Per-batch symmetry_pos length {len(symmetry_pos)} != batch size {batch_size}."
      raise ValueError(msg)
    batched_spec = cast("Sequence[Sequence[Sequence[int]]]", symmetry_pos)
    raw_batch = [[[int(idx) for idx in group] for group in item] for item in batched_spec]
  else:
    shared_spec = cast("Sequence[Sequence[int]]", symmetry_pos)
    shared = [[int(idx) for idx in group] for group in shared_spec]
    raw_batch = [shared for _ in range(batch_size)]

  # Validate bounds and disjointness for every batch item
  for bi, groups in enumerate(raw_batch):
    seen: set[int] = set()
    for group in groups:
      if len(group) == 0:
        msg = f"Empty symmetry group encountered at batch index {bi}."
        raise ValueError(msg)
      for idx in group:
        if idx < 0 or idx >= seq_len:
          msg = f"Symmetry index {idx} out of bounds for sequence length {seq_len}."
          raise ValueError(msg)
        if idx in seen:
          msg = f"Duplicate symmetry index {idx} in batch index {bi}."
          raise ValueError(msg)
        seen.add(idx)

  return raw_batch


def _build_rep_maps(
  batch_groups: list[list[list[int]]],
  seq_len: int,
) -> tuple[np.ndarray, bool]:
  """Build ``(B, L)`` representative index maps where ``rep_map[b, i] = group[0]``."""
  batch_size = len(batch_groups)
  base = np.arange(seq_len, dtype=np.int32)[None, :]
  rep_maps = np.broadcast_to(base, (batch_size, seq_len)).copy()
  has_any_fold = False
  for bi, groups in enumerate(batch_groups):
    for group in groups:
      if len(group) >= 2:
        dst = group[0]
        for src in group[1:]:
          rep_maps[bi, src] = dst
        has_any_fold = True
  return rep_maps, has_any_fold


def _normalize_potts_graph_for_fold(
  h_b: Float[Array, "B L C"],
  j_b: Float[Array, "B L K C C"],
  e_b: Int[Array, "B L K"] | None,
  mi_b: Float[Array, "B L"] | None,
  mij_b: Float[Array, "B L K"] | None,
) -> tuple[
  Int[Array, "B L K"],
  Float[Array, "B L"],
  Float[Array, "B L K"],
  bool,
]:
  """Validate shapes and resolve default ``edge_idx``, ``mask_i``, and ``mask_ij``."""
  batch_size, seq_len, num_states = h_b.shape
  dtype = h_b.dtype
  if (
    j_b.ndim != 5
    or j_b.shape[:2] != (batch_size, seq_len)
    or j_b.shape[3:] != (num_states, num_states)
  ):
    msg = (
      f"Expected J with shape ({batch_size}, {seq_len}, K, {num_states}, {num_states}), "
      f"got {j_b.shape}."
    )
    raise ValueError(msg)
  num_k = int(j_b.shape[2])

  if e_b is None:
    if num_k != seq_len:
      msg = f"edge_idx is required for sparse J with K={num_k} != L={seq_len}."
      raise ValueError(msg)
    e_use = jnp.broadcast_to(
      jnp.arange(seq_len, dtype=jnp.int32)[None, None, :],
      (batch_size, seq_len, seq_len),
    )
    scatter_through_edges = False
  else:
    if e_b.shape != (batch_size, seq_len, num_k):
      msg = f"Expected edge_idx with shape ({batch_size}, {seq_len}, {num_k}), got {e_b.shape}."
      raise ValueError(msg)
    e_use = e_b.astype(jnp.int32)
    scatter_through_edges = True

  mi_use = jnp.ones((batch_size, seq_len), dtype=dtype) if mi_b is None else mi_b.astype(dtype)
  b_idx_3d = jnp.arange(batch_size, dtype=jnp.int32)[:, None, None]
  i_idx_3d = jnp.arange(seq_len, dtype=jnp.int32)[None, :, None]

  if mij_b is None:
    non_self = (e_use != i_idx_3d).astype(dtype)
    mij_use = non_self * mi_use[:, :, None] * mi_use[b_idx_3d, e_use]
  else:
    if mij_b.shape != (batch_size, seq_len, num_k):
      msg = f"Expected mask_ij with shape ({batch_size}, {seq_len}, {num_k}), got {mij_b.shape}."
      raise ValueError(msg)
    mij_use = mij_b.astype(dtype)

  return e_use, mi_use, mij_use, scatter_through_edges


def _densify_potts_graph(
  j_b: Float[Array, "B L K C C"],
  e_use: Int[Array, "B L K"],
  mi_use: Float[Array, "B L"],
  mij_use: Float[Array, "B L K"],
  *,
  scatter_through_edges: bool,
) -> tuple[Float[Array, "B L L C C"], Int[Array, "B L L"], Float[Array, "B L L"]]:
  """Expand sparse or kNN-ordered ``(B, L, K, ...)`` couplings to dense ``(B, L, L, ...)``."""
  batch_size, seq_len, num_k, num_states, _ = j_b.shape
  dtype = mi_use.dtype
  b_idx_3d = jnp.arange(batch_size, dtype=jnp.int32)[:, None, None]
  i_idx_3d = jnp.arange(seq_len, dtype=jnp.int32)[None, :, None]
  j_masked = j_b * mij_use[..., None, None]

  if scatter_through_edges or num_k != seq_len:
    edge_counts = (
      jnp.zeros((batch_size, seq_len, seq_len), dtype=dtype)
      .at[b_idx_3d, i_idx_3d, e_use]
      .add(mij_use)
    )
    j_dense = (
      jnp.zeros((batch_size, seq_len, seq_len, num_states, num_states), dtype=j_b.dtype)
      .at[b_idx_3d, i_idx_3d, e_use]
      .add(j_masked)
    )
    mij_dense = (edge_counts > 0).astype(dtype) * (mi_use[:, :, None] * mi_use[:, None, :])
  else:
    j_dense = j_masked
    mij_dense = mij_use * (mi_use[:, :, None] * mi_use[:, None, :])

  j_dense = j_dense * mij_dense[..., None, None]
  e_dense = jnp.broadcast_to(
    jnp.arange(seq_len, dtype=jnp.int32)[None, None, :],
    (batch_size, seq_len, seq_len),
  )
  return j_dense, e_dense, mij_dense


def fold_symmetry_pos(
  h: Float[Array, "... L C"],
  J: Float[Array, "... L K C C"],  # noqa: N803
  edge_idx: Int[Array, "... L K"] | None = None,
  mask_i: Float[Array, "... L"] | None = None,
  mask_ij: Float[Array, "... L K"] | None = None,
  symmetry_pos: Sequence[Sequence[int]] | Sequence[Sequence[Sequence[int]]] = (),
) -> FoldedPottsParams:
  """Fold Potts site fields and pairwise couplings onto symmetry group representatives.

  Ports upstream ``_fold_symmetry_pos`` (``atom_mpnn_denoiser.py:578-643``) to pure
  vectorized JAX without ``jax.vmap``: for each symmetry group ``[r, s_1, ..., s_m]``,
  all sitewise fields ``h`` and pairwise couplings ``J`` incident on ``s_1..s_m`` are
  summed onto representative index ``r``, and ``s_1..s_m`` are zeroed in ``h``, ``J``,
  ``mask_i``, and ``mask_ij``. Consequently, for any symmetric assignment ``S``, the
  folded Potts energy equals the unfolded Potts energy identically.

  Parameters
  ----------
  h : Float[Array, "... L C"]
    Sitewise Potts fields of shape ``(L, C)`` or ``(B, L, C)``.
  J : Float[Array, "... L K C C"]
    Pairwise Potts couplings of shape ``(L, K, C, C)`` or ``(B, L, K, C, C)`` (sparse
    kNN or dense ``K = L``).
  edge_idx : Int[Array, "... L K"] | None, optional
    Neighbor indices of shape ``(L, K)`` or ``(B, L, K)``. Required when ``K != L``;
    defaults to dense ``0..L-1`` when ``K == L``.
  mask_i : Float[Array, "... L"] | None, optional
    Valid node mask of shape ``(L,)`` or ``(B, L)``. Defaults to all ones.
  mask_ij : Float[Array, "... L K"] | None, optional
    Valid edge mask of shape ``(L, K)`` or ``(B, L, K)``. Defaults to non-self valid edges.
  symmetry_pos : Sequence[Sequence[int]] | Sequence[Sequence[Sequence[int]]], optional
    Symmetry groups ``[(r, s1, ...), ...]`` (shared across batch) or per-batch list of
    symmetry groups.

  Returns
  -------
  FoldedPottsParams
    NamedTuple ``(h, J, edge_idx, mask_i, mask_ij)`` matching the input batch rank.
  """
  if h.ndim not in (2, 3):
    msg = f"Expected h with shape (L, C) or (B, L, C), got {h.shape}."
    raise ValueError(msg)
  unbatched = h.ndim == 2

  h_b = h[None, :, :] if unbatched else h
  j_b = J[None, ...] if unbatched else J
  e_b = None if edge_idx is None else (edge_idx[None, ...] if unbatched else edge_idx)
  mi_b = None if mask_i is None else (mask_i[None, ...] if unbatched else mask_i)
  mij_b = None if mask_ij is None else (mask_ij[None, ...] if unbatched else mask_ij)

  e_use, mi_use, mij_use, scatter_through_edges = _normalize_potts_graph_for_fold(
    h_b,
    j_b,
    e_b,
    mi_b,
    mij_b,
  )
  batch_size, seq_len, _ = h_b.shape
  dtype = h_b.dtype

  batch_groups = _normalize_batch_symmetry_groups(
    symmetry_pos,
    batch_size,
    seq_len,
    allow_per_batch=not unbatched,
  )
  rep_maps_np, has_any_fold = _build_rep_maps(batch_groups, seq_len)

  if not has_any_fold:
    if unbatched:
      return FoldedPottsParams(h_b[0], j_b[0], e_use[0], mi_use[0], mij_use[0])
    return FoldedPottsParams(h_b, j_b, e_use, mi_use, mij_use)

  j_dense, e_dense, mij_dense = _densify_potts_graph(
    j_b,
    e_use,
    mi_use,
    mij_use,
    scatter_through_edges=scatter_through_edges,
  )

  # Vectorized fold onto representatives via rep_maps (B, L)
  b_idx_2d = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
  b_grid = jnp.broadcast_to(b_idx_2d[:, :, None], (batch_size, seq_len, seq_len))
  i_grid = jnp.broadcast_to(
    jnp.arange(seq_len, dtype=jnp.int32)[None, :, None],
    (batch_size, seq_len, seq_len),
  )
  rep_maps = jnp.asarray(rep_maps_np, dtype=jnp.int32)
  rep_j_grid = jnp.broadcast_to(rep_maps[:, None, :], (batch_size, seq_len, seq_len))

  h_masked = h_b * mi_use[..., None]
  h_fold = jnp.zeros_like(h_masked).at[b_idx_2d, rep_maps].add(h_masked)
  mi_fold = (jnp.zeros_like(mi_use).at[b_idx_2d, rep_maps].add(mi_use) > 0).astype(dtype)

  j_row = jnp.zeros_like(j_dense).at[b_idx_2d, rep_maps].add(j_dense)
  j_fold = jnp.zeros_like(j_row).at[b_grid, i_grid, rep_j_grid].add(j_row)

  m_row = jnp.zeros_like(mij_dense).at[b_idx_2d, rep_maps].add(mij_dense)
  m_fold = (jnp.zeros_like(m_row).at[b_grid, i_grid, rep_j_grid].add(m_row) > 0).astype(dtype)

  if unbatched:
    return FoldedPottsParams(h_fold[0], j_fold[0], e_dense[0], mi_fold[0], m_fold[0])
  return FoldedPottsParams(h_fold, j_fold, e_dense, mi_fold, m_fold)


def unfold_symmetry_pos(
  S: Int[Array, "... L"],  # noqa: N803
  symmetry_pos: Sequence[Sequence[int]] | Sequence[Sequence[Sequence[int]]],
) -> Int[Array, "... L"]:
  """Broadcast sampled representative tokens back across all symmetric copies.

  Ports upstream ``_unfold_symmetry_pos`` (``atom_mpnn_denoiser.py:646-659``) to pure
  vectorized JAX without mutating ``S`` in place.

  Parameters
  ----------
  S : Int[Array, "... L"]
    Sampled token indices of shape ``(L,)``, ``(B, L)``, or arbitrary ``(..., L)``.
  symmetry_pos : Sequence[Sequence[int]] | Sequence[Sequence[Sequence[int]]]
    Shared symmetry groups ``[(r, s1, ...), ...]`` (applicable to any leading shape)
    or per-batch symmetry groups (for 2D ``(B, L)`` inputs).

  Returns
  -------
  Int[Array, "... L"]
    Token array of the same shape and dtype as ``S`` where every symmetric copy matches
    its group representative ``group[0]``.
  """
  if S.ndim < 1:
    msg = f"Expected S with ndim >= 1, got shape {S.shape}."
    raise ValueError(msg)
  seq_len = int(S.shape[-1])
  if len(symmetry_pos) == 0:
    return S

  if S.ndim == 2:
    batch_size = int(S.shape[0])
    batch_groups = _normalize_batch_symmetry_groups(
      symmetry_pos,
      batch_size,
      seq_len,
      allow_per_batch=True,
    )
    rep_maps_np, has_any_fold = _build_rep_maps(batch_groups, seq_len)
    if not has_any_fold:
      return S
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    return S[b_idx, jnp.asarray(rep_maps_np, dtype=jnp.int32)]

  batch_groups = _normalize_batch_symmetry_groups(
    symmetry_pos,
    1,
    seq_len,
    allow_per_batch=False,
  )
  rep_maps_np, has_any_fold = _build_rep_maps(batch_groups, seq_len)
  if not has_any_fold:
    return S
  gather_idx = jnp.asarray(rep_maps_np[0], dtype=jnp.int32)
  return jnp.take(S, gather_idx, axis=-1)


__all__ = [
  "CALIBY_DISTILL_CHECKPOINTS",
  "VALID_POS_CONSTRAINT_COLUMNS",
  "CalibyPosConstraints",
  "FoldedPottsParams",
  "ResolvedPosConstraints",
  "fold_symmetry_pos",
  "parse_pos_constraint_csv",
  "parse_pos_constraint_csv_text",
  "resolve_pos_constraints",
  "unfold_symmetry_pos",
  "validate_constraints_for_checkpoint",
]
