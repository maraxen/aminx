"""Campaign row kind ``task="score_conditionals"``: teacher-forced, mask-conditioned logits (#3486).

A design-arm screen needs, for ONE fixed structure and context, the per-position conditional
logits of a few fixed sequences under K matched visibility masks (decoding orders), so that two
conditions scored under the same K masks can be differenced position by position. Before this row
kind the only route was ``runner.score(..., ar_mask=(L, L), return_logits=True)`` once per mask,
which bypassed the campaign layer, so the consumer re-implemented done markers, input hashes,
locks and resume. A ``score_conditionals`` row runs through :func:`aminx.host.campaign.run_manifest_row`
with the same lock, done-marker, input-hash and quarantine semantics as a sampling row.

Row contract
------------
A row is a JSON object with ``task = "score_conditionals"`` and a ``unit_spec`` payload (sampling rows
keep ``sampling_spec``; :func:`aminx.host.campaign._row_unit_payload` reads either). The payload
names everything that determines the output:

* ``inputs``: exactly one structure file; ``chain_id``: chain selection (a list keeps, e.g., a
  protein chain and its own peptide copy);
* ``checkpoint_id`` (weights hashed by the campaign input hash by sha256) and the derived
  ``model_family``;
* ``sequences``: N fixed sequences as MPNN-alphabet LETTERS, all of the masks' length L. Letters,
  not token ids: an AF-order token array is a valid-looking MPNN token array and silently scores
  the wrong residues, so ids are never accepted here and the letter round trip is asserted;
* ``ar_masks_path``: a ``.npy`` of shape ``(K, L, L)``, ``ar_masks[k, i, j] == 1`` iff position
  ``i`` SEES position ``j``; zero diagonal; no all-zero mask; no all-zero row at a designable
  position. Two rows of a matched pair reference the same file, so "same K orders" is checkable
  by its sha256, which enters both the row hash and the unit input hash;
* ``designable_mask``: ``(L,)`` 0/1; ``fixed_position_context``: a free-text label of the rule
  the masks were built with (recorded and hashed, not interpreted);
* ``ligand_context_path`` (optional, LigandMPNN only): its bytes enter the input hash;
* ``fixed_mask`` (optional, LigandMPNN only, #3534): ``(L,)`` 0/1 vector naming positions whose
  input-structure heavy side-chain atoms (``atom_37``) condition LigandMPNN's atomic-context
  encoder (``1`` = fixed/revealed side chain, ``0`` = masked). Orthogonal to ``ar_masks``
  visibility: ``fixed_mask`` gates geometric side-chain atom context in the encoder
  (``chain_mask = 1 - fixed_mask``), while ``ar_masks`` gates sequence-token visibility in the
  decoder. Included in the row hash, ``unit_spec``, input hash, and store attrs only when set, so
  existing hashes stay golden-stable when unset;
* ``random_seed``: recorded; the scores do not depend on it (pinned by a test);
* ``max_length``, ``logits_memory_budget_mb`` and the campaign flags.

Output: a Zarr store with ``logits`` ``(K, N, L, 21)`` float32 (trimmed to the L scored
residues), ``nll`` ``(K, N)``, and root attrs naming the schema, sequences, structure, checkpoint,
mask sha256 and mask semantics. Temperature is not an input: teacher-forced logits do not depend
on it, and a ``temperature`` key in the payload is refused.

task_id: 261118_aminx-campaign-teacher-forced-scoring
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from aminx.host.bucketing import ligand_atom_rung, rung_for, sequence_count_rung
from aminx.host.campaign import SCORE_CONDITIONALS_TASK
from aminx.io.altloc import check_altloc
from aminx.io.residue_numbering import check_residue_numbering, resolve_residue_numbering
from aminx.io.residue_reading import check_residue_reading

logger = logging.getLogger(__name__)

SCORE_CONDITIONALS_SCHEMA_VERSION = "score_conditionals_v1"
SCORE_CONDITIONALS_ROW_SCHEMA_VERSION = "score_conditionals_row_v1"
MASK_SEMANTICS = "ar_masks[k, i, j] == 1 iff position i SEES position j; diagonal 0"
_MPNN_LETTERS = frozenset("ACDEFGHIKLMNPQRSTVWYX")
_REFUSED_PAYLOAD_KEYS = ("temperature", "sequence_tokens", "orders")


@dataclass(frozen=True)
class ScoreConditionalsUnit:
  """One unit of a teacher-forced conditional-logits screen: one structure, N sequences, K masks.

  Parameters
  ----------
  label : str
    Condition name (e.g. ``"P1p_E__ligand_on"``); part of the row hash and the gate cell.
  structure : str
    Path to the structure file.
  checkpoint_id : str
    Weights identifier (``proteinmpnn_v_48_020``, ``solublempnn_v_48_020``,
    ``ligandmpnn_v_32_020_25``, ...).
  sequences : Sequence[str]
    N sequences in MPNN-alphabet letters, each exactly L long.
  ar_masks_path : str
    ``.npy`` holding the ``(K, L, L)`` int mask stack.
  designable_mask : Sequence[int]
    ``(L,)`` 0/1 designable positions.
  logits_memory_budget_mb : int
    Upper bound on the unit's logits (``K * N * L * 21 * 4`` bytes) -- refused at plan time when
    exceeded, so an oversized unit never reaches a worker.
  chain_id : str | Sequence[str] | None
    Chain selection, passed to the loader as ``ScoringSpecification.chain_id``.
  ligand_context_path : str | None
    LigandMPNN ligand context (``.npz``); requires a ``ligandmpnn`` checkpoint.
  fixed_mask : Sequence[int] | None
    Optional ``(L,)`` 0/1 mask enabling LigandMPNN side-chain conditioning (#3534). Positions with
    ``1`` reveal their input-structure side-chain atoms (``atom_37``) to the LigandMPNN encoder;
    positions with ``0`` mask them out. Orthogonal to ``ar_masks`` sequence visibility. Requires a
    ``ligandmpnn`` checkpoint.
  fixed_position_context : str
    Label of the mask-construction rule, recorded and hashed.
  random_seed : int
    Recorded; scores do not depend on it.
  max_length : int
    Loader padding length (the runner trims to its length rung).
  residue_reading : str
    Which records become residues (``ScoringSpecification.residue_reading``).
  residue_numbering : str | None
    The position each residue gets (``ScoringSpecification.residue_numbering``).
  altloc : str
    Which position to read for an atom at several alternate locations
    (``ScoringSpecification.altloc``).
  """

  label: str
  structure: str
  checkpoint_id: str
  sequences: Sequence[str]
  ar_masks_path: str
  designable_mask: Sequence[int]
  logits_memory_budget_mb: int
  chain_id: str | Sequence[str] | None = None
  ligand_context_path: str | None = None
  fixed_mask: Sequence[int] | None = None
  fixed_position_context: str = "explicit_masks"
  random_seed: int = 0
  max_length: int = 512
  altloc: str = "first"
  residue_reading: str = "unknown"
  residue_numbering: str | None = None
  extra: Mapping[str, Any] = field(default_factory=dict)


def _sha256(path: str | Path) -> str:
  digest = hashlib.sha256()
  with Path(path).open("rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


_SUPPORTED_CHECKPOINT_PREFIXES = {
  "proteinmpnn_v_": "proteinmpnn",
  "solublempnn_v_": "proteinmpnn",
  "ligandmpnn_v_": "ligandmpnn",
}


def model_family_for_checkpoint(checkpoint_id: str) -> str:
  """Model family for a checkpoint this row kind supports; anything else is refused.

  The ar_masks split-score path serves ProteinMPNN, SolubleMPNN and LigandMPNN (``ligandmpnn_v_*``,
  including side-chain-conditioned scoring via ``fixed_mask``) weights. Family drivers (LASEr,
  Potts, Caliby, ...) would score under their own visibility rule, and non-sequence or other MPNN
  variants (the ``ligandmpnn_sc_*`` side-chain packer, membrane, CA) are refused at plan time.
  """
  for prefix, family in _SUPPORTED_CHECKPOINT_PREFIXES.items():
    if checkpoint_id.startswith(prefix):
      return family
  msg = (
    f"score_conditionals: checkpoint {checkpoint_id!r} is not supported; use a "
    f"{'/'.join(p.rstrip('_v') + '*' for p in _SUPPORTED_CHECKPOINT_PREFIXES)} checkpoint."
  )
  raise ValueError(msg)


def _validate_fixed_mask(fixed_mask: Sequence[int], length: int) -> list[int]:
  """Validate a ``(L,)`` 0/1 side-chain conditioning ``fixed_mask`` and return canonical ints."""
  arr = np.asarray(fixed_mask)
  if (
    arr.ndim != 1
    or arr.dtype.kind not in ("i", "u", "b", "f")
    or not np.all((arr == 0) | (arr == 1))
  ):
    msg = (
      f"score_conditionals: fixed_mask must be a 1-D binary (0/1) vector, "
      f"got shape {arr.shape} and dtype {arr.dtype}."
    )
    raise ValueError(msg)
  if arr.shape[0] != length:
    msg = f"score_conditionals: fixed_mask covers {arr.shape[0]} positions but the sequences have {length}."
    raise ValueError(msg)
  return [int(v) for v in arr.tolist()]


def validate_mpnn_sequences(sequences: Sequence[str]) -> int:
  """Assert MPNN-alphabet letters of one common length; return that length.

  Round-trips each sequence through ``aminx``'s own MPNN tokeniser so an alphabet mismatch is
  caught here, not as quietly wrong logits.
  """
  from aminx.utils.aa_convert import (  # noqa: PLC0415
    protein_sequence_to_string,
    string_to_protein_sequence,
  )

  if not sequences:
    msg = "score_conditionals: at least one sequence is required."
    raise ValueError(msg)
  lengths = set()
  for seq in sequences:
    if not isinstance(seq, str):
      msg = (
        f"score_conditionals: sequences must be MPNN-alphabet letter strings, got {type(seq).__name__}. "
        "Token ids are refused: an AF-order id array scores the wrong residues without error."
      )
      raise TypeError(msg)
    bad = sorted(set(seq) - _MPNN_LETTERS)
    if bad:
      msg = f"score_conditionals: sequence has non-MPNN letters {bad}."
      raise ValueError(msg)
    if protein_sequence_to_string(string_to_protein_sequence(seq)) != seq:
      msg = f"score_conditionals: MPNN tokenise/detokenise round trip changed {seq!r}."
      raise ValueError(msg)
    lengths.add(len(seq))
  if len(lengths) != 1:
    msg = f"score_conditionals: all sequences must share one length, got {sorted(lengths)}."
    raise ValueError(msg)
  return lengths.pop()


def load_and_validate_masks(
  path: str | Path,
  designable_mask: Sequence[int],
  length: int,
) -> np.ndarray:
  """Load the ``(K, L, L)`` stack and apply ScoringSpecification's mask + designable checks."""
  from aminx.run.specs import (  # noqa: PLC0415
    _validated_designable_mask,
    _validated_scoring_ar_masks,
  )

  masks = _validated_scoring_ar_masks(np.load(Path(path), allow_pickle=False))
  if masks.shape[-1] != length:
    msg = f"score_conditionals: masks cover {masks.shape[-1]} positions but the sequences have {length}."
    raise ValueError(msg)
  _validated_designable_mask(np.asarray(designable_mask), masks)
  return masks


def logits_bytes(k: int, n: int, length: int) -> int:
  """Bytes of the unit's float32 ``(K, N, L, 21)`` logits."""
  return int(k) * int(n) * int(length) * 21 * 4


def build_score_conditionals_row(  # noqa: PLR0915
  unit: ScoreConditionalsUnit,
  *,
  campaign_id: str,
  job_index: int,
  output_root: str | Path,
  git_sha: str,
  git_provenance_source: str,
  planner_version: str = "planner_v1",
  dataset_fingerprint: str = "unknown",
  environment_image: str = "unknown",
  config_hash: str = "unknown",
) -> dict[str, Any]:
  """Validate one unit and build its manifest row (hash, gate fields, ``unit_spec`` payload)."""
  from xtrax.run import canonical_json_bytes  # noqa: PLC0415

  from aminx.host.campaign import _row_output_path  # noqa: PLC0415 -- campaign imports lazily

  check_altloc(unit.altloc)
  check_residue_reading(unit.residue_reading)
  numbering = (
    {}
    if unit.residue_numbering is None
    else {"residue_numbering": check_residue_numbering(unit.residue_numbering)}
  )
  length = validate_mpnn_sequences(unit.sequences)
  masks = load_and_validate_masks(unit.ar_masks_path, unit.designable_mask, length)
  k, n = int(masks.shape[0]), len(unit.sequences)
  family = model_family_for_checkpoint(unit.checkpoint_id)
  if unit.ligand_context_path is not None:
    if family != "ligandmpnn":
      msg = (
        f"score_conditionals: ligand_context_path is set but {unit.checkpoint_id!r} has no ligand "
        "channel; the ligand would be ignored."
      )
      raise ValueError(msg)
    if not Path(unit.ligand_context_path).is_file():
      msg = f"score_conditionals: ligand_context_path {unit.ligand_context_path!r} is not a file."
      raise FileNotFoundError(msg)
  fixed_mask_list: list[int] | None = None
  if unit.fixed_mask is not None:
    if family != "ligandmpnn":
      msg = (
        f"score_conditionals: fixed_mask (side-chain conditioning) is set but "
        f"{unit.checkpoint_id!r} has no side-chain/ligand channel; use a ligandmpnn checkpoint."
      )
      raise ValueError(msg)
    fixed_mask_list = _validate_fixed_mask(unit.fixed_mask, length)
  if not Path(unit.structure).is_file():
    msg = f"score_conditionals: structure {unit.structure!r} is not a file."
    raise FileNotFoundError(msg)
  budget = int(unit.logits_memory_budget_mb)
  if budget <= 0 or logits_bytes(k, n, length) > budget * (1 << 20):
    msg = (
      f"score_conditionals: unit {unit.label!r} holds {logits_bytes(k, n, length) / (1 << 20):.1f} MiB of "
      f"logits (K={k}, N={n}, L={length}) but logits_memory_budget_mb={budget}. Split the masks "
      "across rows or raise the budget."
    )
    raise ValueError(msg)
  refused = [key for key in _REFUSED_PAYLOAD_KEYS if key in unit.extra]
  if refused:
    msg = f"score_conditionals: payload keys {refused} are not inputs of this row kind."
    raise ValueError(msg)

  masks_sha = _sha256(unit.ar_masks_path)
  ligand_sha = None if unit.ligand_context_path is None else _sha256(unit.ligand_context_path)
  chain = (
    None
    if unit.chain_id is None
    else ([unit.chain_id] if isinstance(unit.chain_id, str) else [str(c) for c in unit.chain_id])
  )
  hash_payload: dict[str, Any] = {
    "schema_version": SCORE_CONDITIONALS_ROW_SCHEMA_VERSION,
    "task": SCORE_CONDITIONALS_TASK,
    "campaign_id": campaign_id,
    "label": unit.label,
    "structure_sha256": _sha256(unit.structure),
    "chain_id": chain,
    "checkpoint_id": unit.checkpoint_id,
    "sequences": list(unit.sequences),
    "ar_masks_sha256": masks_sha,
    "designable_mask": [int(v) for v in unit.designable_mask],
    "ligand_context_sha256": ligand_sha,
    "fixed_position_context": unit.fixed_position_context,
    "random_seed": int(unit.random_seed),
    "max_length": int(unit.max_length),
  }
  if fixed_mask_list is not None:
    hash_payload["fixed_mask"] = fixed_mask_list
  if unit.altloc != "first":
    hash_payload["altloc"] = unit.altloc
  if unit.residue_reading != "unknown":
    hash_payload["residue_reading"] = unit.residue_reading
  hash_payload.update(numbering)
  row_hash = hashlib.sha256(canonical_json_bytes(hash_payload)).hexdigest()
  output_path = _row_output_path(Path(output_root), campaign_id=campaign_id, row_hash=row_hash)
  unit_spec: dict[str, Any] = {
    "task": SCORE_CONDITIONALS_TASK,
    "inputs": [str(unit.structure)],
    "chain_id": chain,
    "altloc": unit.altloc,
    "residue_reading": unit.residue_reading,
    **numbering,
    "checkpoint_id": unit.checkpoint_id,
    "model_family": family,
    "sequences": list(unit.sequences),
    "ar_masks_path": str(unit.ar_masks_path),
    "ar_masks_sha256": masks_sha,
    "designable_mask": [int(v) for v in unit.designable_mask],
    "fixed_position_context": unit.fixed_position_context,
    "ligand_context_path": None
    if unit.ligand_context_path is None
    else str(unit.ligand_context_path),
    "ligand_context_sha256": ligand_sha,
    "random_seed": int(unit.random_seed),
    "max_length": int(unit.max_length),
    "backbone_noise": [0.0],
    "campaign_mode": True,
    "grid_mode": True,
    "return_logits": True,
    "allow_logits_in_campaign": True,
    "logits_memory_budget_mb": budget,
    "output_path": output_path,
    "output_zarr_path": output_path,
    "output_h5_path": output_path,
  }
  if fixed_mask_list is not None:
    # Include side-chain fields ONLY when fixed_mask is set so existing rows' unit input hashes
    # stay golden-stable when side-chain conditioning is unused (#3534).
    unit_spec["fixed_mask"] = fixed_mask_list
    unit_spec["sidechain_conditioning"] = True
    unit_spec["ligand_mpnn_use_side_chain_context"] = True
  return {
    "manifest_row_hash": row_hash,
    "task": SCORE_CONDITIONALS_TASK,
    "label": unit.label,
    "job_id": f"{campaign_id}-job-{job_index}",
    "job_index": int(job_index),
    "chunk_id": 0,
    "sample_start": 0,
    "sample_count": k * n,
    # Gate-cell fields shared with sampling rows. A score row designs nothing and fixes nothing,
    # so its arm is the no-arm sentinel; the condition is carried by ``label``.
    "fixed_policy": "none",
    "state_weight_profile": "equal",
    "multi_state_strategy": "arithmetic_mean",
    "temperature": [],
    "backbone_noise": [0.0],
    "ligand_conditioning": unit.ligand_context_path is not None,
    "sidechain_conditioning": fixed_mask_list is not None,
    "checkpoint_id": unit.checkpoint_id,
    "model_family": family,
    "n_masks": k,
    "n_sequences": n,
    "length": length,
    "planner_version": planner_version,
    "dataset_fingerprint": dataset_fingerprint,
    "environment_image": environment_image,
    "git_sha": git_sha,
    "git_provenance_source": git_provenance_source,
    "config_hash": config_hash,
    "output_h5_path": output_path,
    "unit_spec": unit_spec,
  }


def plan_score_conditionals_manifest(
  units: Sequence[ScoreConditionalsUnit],
  *,
  campaign_id: str,
  output_root: str | Path,
  git_sha: str | None = None,
  git_provenance_source: str | None = None,
  planner_version: str = "planner_v1",
  dataset_fingerprint: str = "unknown",
  environment_image: str = "unknown",
  config_hash: str = "unknown",
) -> list[dict[str, Any]]:
  """Plan one ``score_conditionals`` row per unit; validated like every other manifest."""
  from aminx.host.campaign import _resolve_git_provenance, validate_manifest_rows  # noqa: PLC0415

  if not units:
    msg = "plan_score_conditionals_manifest: no units; an empty manifest is not a plan."
    raise ValueError(msg)
  sha, source = _resolve_git_provenance(git_sha, git_provenance_source)
  rows = [
    build_score_conditionals_row(
      unit,
      campaign_id=campaign_id,
      job_index=index,
      output_root=output_root,
      git_sha=sha,
      git_provenance_source=source,
      planner_version=planner_version,
      dataset_fingerprint=dataset_fingerprint,
      environment_image=environment_image,
      config_hash=config_hash,
    )
    for index, unit in enumerate(units)
  ]
  validate_manifest_rows(rows)
  return rows


def task_input_files(payload: Mapping[str, Any]) -> dict[str, Any]:
  """Files whose BYTES determine a score_conditionals unit, for ``compute_unit_input_hash``.

  Always a full sha256 of the current bytes (a few MB at most), never the size+mtime-keyed cache
  used for large ``inputs``: a same-size, same-mtime replacement must not be resumed as done.
  """

  def _entry(path: str) -> dict[str, Any]:
    try:
      return {"value": path, "kind": "file", "sha256": _sha256(path)}
    except OSError as exc:
      from aminx.host.campaign import InputHashUnavailableError  # noqa: PLC0415

      msg = f"cannot read {path!r} to hash it: {exc}"
      raise InputHashUnavailableError(msg) from exc

  files: dict[str, Any] = {"ar_masks": _entry(str(payload["ar_masks_path"]))}
  if payload.get("ligand_context_path"):
    files["ligand_context"] = _entry(str(payload["ligand_context_path"]))
  return files


@lru_cache(maxsize=256)
def _cached_ligand_atom_count(
  resolved_path: str,
  mtime_ns: int,
  size: int,
  structure_ids: tuple[str, ...],
) -> int:
  """Read and cache the per-structure ligand atom-axis length from ``resolved_path``."""
  del mtime_ns, size
  from aminx.host._sampling_helper import _split_ligand_payload_key  # noqa: PLC0415

  with np.load(resolved_path, allow_pickle=False) as npz:
    keyed_y_m: dict[str, int] = {}
    for file_key in npz.files:
      split = _split_ligand_payload_key(file_key)
      if split is not None and split[1] == "Y_m":
        keyed_y_m[split[0]] = int(npz[file_key].shape[-1])
    if keyed_y_m:
      if structure_ids:
        missing = [sid for sid in structure_ids if sid not in keyed_y_m]
        if missing:
          msg = f"{resolved_path}: missing keyed Y_m for structure IDs {missing}"
          raise ValueError(msg)
        return max(keyed_y_m[sid] for sid in structure_ids)
      return max(keyed_y_m.values())
    if "Y_m" in npz.files:
      return int(npz["Y_m"].shape[-1])
  msg = f"{resolved_path}: no Y_m array"
  raise ValueError(msg)


def _ligand_atom_count(
  path: str,
  canonical_structure_ids: Sequence[str] | None = None,
) -> int:
  """Ligand atom-axis length (``Y_m``'s last axis) for a unit's canonical structures (#3524)."""
  resolved = Path(path).resolve()
  stat = resolved.stat()
  return _cached_ligand_atom_count(
    str(resolved),
    stat.st_mtime_ns,
    stat.st_size,
    tuple(canonical_structure_ids or ()),
  )


def _normalize_chain_id_key(chain_id: Any) -> str | tuple[str, ...] | None:  # noqa: ANN401
  """Validate and hashably normalize ``chain_id`` for compile-key structure caching."""
  if chain_id is None or isinstance(chain_id, str):
    return chain_id
  if isinstance(chain_id, Sequence) and not isinstance(chain_id, (bytes, bytearray)):
    items = tuple(chain_id)
    if not all(isinstance(item, str) for item in items):
      msg = f"chain_id sequence entries must be str, got {[type(i).__name__ for i in items]}"
      raise TypeError(msg)
    return items
  msg = f"chain_id must be str, sequence of str, or None, got {type(chain_id).__name__}"
  raise TypeError(msg)


@lru_cache(maxsize=256)
def _cached_structure_span_and_len(
  resolved_path: str,
  mtime_ns: int,
  size: int,
  chain_id_key: str | tuple[str, ...] | None,
  max_length: int | None,
  truncation_strategy: str = "random_crop",
) -> tuple[int, int]:
  """Read and cache ``(batch_span(mask), struct_len)`` for one input structure (#3524)."""
  del mtime_ns, size
  from proxide.ops.dataset import create_protein_dataset  # noqa: PLC0415

  from aminx.host.bucketing import batch_span  # noqa: PLC0415
  from aminx.io.charmm import normalized_charmm_inputs  # noqa: PLC0415
  from aminx.io.parsing.dispatch import (  # noqa: PLC0415
    MODIFIED_RESIDUE_TYPING,
    require_modified_residue_typing_support,
  )

  require_modified_residue_typing_support()
  chain_id: Any = list(chain_id_key) if isinstance(chain_id_key, tuple) else chain_id_key
  parse_kwargs: dict[str, Any] = {
    "chain_id": chain_id,
    "modified_residue_typing": MODIFIED_RESIDUE_TYPING,
  }
  spans: list[int] = []
  lens: list[int] = []
  with normalized_charmm_inputs([resolved_path], chain_id=chain_id) as (
    loader_inputs,
    norm_chain_id,
  ):
    if norm_chain_id is not chain_id:
      parse_kwargs = {**parse_kwargs, "chain_id": norm_chain_id}
    dataset = create_protein_dataset(
      loader_inputs,
      batch_size=1,
      parse_kwargs=parse_kwargs,
      max_length=max_length,
      truncation_strategy=truncation_strategy,
    )
    for batch in dataset:
      spans.append(batch_span(batch.mask))
      lens.append(int(batch.coordinates.shape[1]))
  if not lens:
    msg = f"{resolved_path}: yielded no structures"
    raise ValueError(msg)
  return max(spans), max(lens)


def _structure_span_and_len(
  inputs: Sequence[str],
  *,
  chain_id: str | Sequence[str] | None,
  max_length: int | None,
  truncation_strategy: str = "random_crop",
) -> tuple[int, int]:
  """Compute ``(max_span, max_struct_len)`` over ``inputs`` using the host mask span cache."""
  chain_id_key = _normalize_chain_id_key(chain_id)
  spans: list[int] = []
  lens: list[int] = []
  for raw_input in inputs:
    resolved = Path(raw_input).resolve()
    stat = resolved.stat()
    span, struct_len = _cached_structure_span_and_len(
      str(resolved),
      stat.st_mtime_ns,
      stat.st_size,
      chain_id_key,
      max_length,
      truncation_strategy,
    )
    spans.append(span)
    lens.append(struct_len)
  return max(spans), max(lens)


def sequence_bucket(n_sequences: int, *, k: int, length: int, budget_mb: int) -> int:
  """The padded sequence count a unit runs with (#3510).

  The :func:`sequence_count_rung` rung, unless padding to it would exceed the unit's
  ``logits_memory_budget_mb``. Then the unit runs unpadded, so every unit planning accepts
  (planning checks the real N, as in 0.5.4) also executes, at the cost of its own compile.
  """
  rung = sequence_count_rung(n_sequences)
  if logits_bytes(k, rung, length) > int(budget_mb) * (1 << 20):
    return n_sequences
  return rung


def score_compile_key(payload: Mapping[str, Any]) -> tuple[Any, ...]:
  """The compile shape class of a score_conditionals unit (#3510, #3524, #3534).

  ``(task, model_family, checkpoint_id, residue_rung, K, N_bucket, ligand_atom_rung)`` (plus a
  trailing ``"sidechain"`` tag when ``fixed_mask`` side-chain conditioning is enabled): units
  sharing a key reuse one set of compiled kernels in a process. Uses cached structure-mask span
  reads (matching :func:`aminx.host.bucketing.score_rung`), cached per-structure ligand atom counts
  keyed by canonical structure ID, and the mask ``.npy`` header.

  Side-chain conditioning changes the compiled encoder program because
  ``PrxteinLigandMPNN.ligand_mpnn_use_side_chain_context`` is a static Equinox field and the
  encoder traces ``atom_37``, ``atom_37_mask``, and ``fixed_mask``; the values inside
  ``fixed_mask`` are traced ``(L,)`` arrays, so SC units with different masks of the same shape
  share one compile class.
  """
  from aminx.host._sampling_helper import _canonical_structure_id  # noqa: PLC0415

  masks = np.load(str(payload["ar_masks_path"]), mmap_mode="r", allow_pickle=False)
  k, length = int(masks.shape[0]), int(masks.shape[-1])
  raw_max_length = payload.get("max_length")
  max_length_int = None if raw_max_length is None else int(raw_max_length)
  raw_inputs = payload.get("inputs") or []
  inputs = (
    [str(raw_inputs)] if isinstance(raw_inputs, (str, Path)) else [str(item) for item in raw_inputs]
  )
  truncation_strategy = str(payload.get("truncation_strategy") or "random_crop")
  if inputs:
    span, struct_len = _structure_span_and_len(
      inputs,
      chain_id=payload.get("chain_id"),
      max_length=max_length_int,
      truncation_strategy=truncation_strategy,
    )
    effective_span = max(span, length)
    rung = (
      rung_for(effective_span, struct_len, enabled=True) if max_length_int is not None else None
    )
    residue_rung: Any = rung if (rung is not None and rung < struct_len) else struct_len
  else:
    rung = rung_for(length, max_length_int, enabled=True)
    residue_rung = rung if rung is not None else raw_max_length
  canonical_ids = tuple(_canonical_structure_id(inp, idx) for idx, inp in enumerate(inputs))
  ligand = payload.get("ligand_context_path")
  ligand_rung = ligand_atom_rung(_ligand_atom_count(str(ligand), canonical_ids)) if ligand else 0
  base_key: tuple[Any, ...] = (
    SCORE_CONDITIONALS_TASK,
    str(payload["model_family"]),
    str(payload["checkpoint_id"]),
    residue_rung,
    k,
    sequence_bucket(
      len(payload["sequences"]),
      k=k,
      length=length,
      budget_mb=int(payload["logits_memory_budget_mb"]),
    ),
    ligand_rung,
  )
  if payload.get("fixed_mask") is not None or bool(payload.get("sidechain_conditioning")):
    return (*base_key, "sidechain")
  return base_key


def scoring_spec_for_unit(
  payload: Mapping[str, Any],
  masks: np.ndarray,
  sequences: Sequence[str] | None = None,
) -> Any:  # noqa: ANN401
  """The ScoringSpecification a worker runs for this unit.

  ``sequences`` overrides the payload's list (the N-bucket padded list, #3510).
  """
  from aminx.run.specs import ScoringSpecification  # noqa: PLC0415

  ligand = payload.get("ligand_context_path")
  fixed_mask = payload.get("fixed_mask")
  extra_kwargs: dict[str, Any] = {}
  if payload.get("truncation_strategy") is not None:
    extra_kwargs["truncation_strategy"] = str(payload["truncation_strategy"])
  if fixed_mask is not None:
    extra_kwargs.update(
      {
        "fixed_mask": np.asarray(fixed_mask, np.int8),
        "sidechain_conditioning": True,
        "ligand_mpnn_use_side_chain_context": True,
      },
    )
  return ScoringSpecification(
    inputs=list(payload["inputs"]),
    chain_id=payload.get("chain_id"),
    altloc=payload.get("altloc") or "first",
    residue_reading=payload.get("residue_reading") or "unknown",
    residue_numbering=payload.get("residue_numbering"),
    checkpoint_id=str(payload["checkpoint_id"]),
    model_family=str(payload["model_family"]),
    sequences_to_score=list(payload["sequences"] if sequences is None else sequences),
    ar_masks=masks,
    designable_mask=np.asarray(payload["designable_mask"], np.int8),
    ligand_context_path=ligand,
    ligand_conditioning=bool(ligand),
    return_logits=True,
    backbone_noise=0.0,
    random_seed=int(payload["random_seed"]),
    max_length=int(payload["max_length"]),
    **extra_kwargs,
  )


# Process-wide memo for side-chain activation estimates (parallels runner._ACTIVATION_ESTIMATE_CACHE).
_SC_ACTIVATION_ESTIMATE_CACHE: dict[Hashable, int] = {}
_SC_ACTIVATION_ESTIMATE_CACHE_MAX = 64


@lru_cache(maxsize=1)
def _get_sc_encode_kernel() -> Any:  # noqa: ANN401
  """Build once per process the jitted LigandMPNN side-chain encoder kernel (#3534)."""
  import equinox as eqx  # noqa: PLC0415
  import jax  # noqa: PLC0415
  import jax.numpy as jnp  # noqa: PLC0415

  from aminx.inference import score_conditional  # noqa: PLC0415
  from aminx.inference.bundle_builder import build_inference_bundle  # noqa: PLC0415

  @eqx.filter_jit
  def _encode_structure_with_sidechain_kernel(
    model: Any,  # noqa: ANN401
    structure_coordinates: jax.Array,
    mask: jax.Array,
    residue_index: jax.Array,
    chain_index: jax.Array,
    ligand_coords: jax.Array | None,
    ligand_atom_types: jax.Array | None,
    ligand_mask: jax.Array | None,
    atom_37: jax.Array,
    atom_37_mask: jax.Array,
    fixed_mask: jax.Array,
  ) -> Any:  # noqa: ANN401
    bundle, config = build_inference_bundle(
      coords=structure_coordinates,
      mask=mask,
      residue_index=residue_index,
      chain_index=chain_index,
      backbone_noise=jnp.asarray(0.0, dtype=jnp.float32),
      ligand_coords=ligand_coords,
      ligand_atom_types=ligand_atom_types,
      ligand_mask=ligand_mask,
      atom_37=atom_37,
      atom_37_mask=atom_37_mask,
      fixed_mask=fixed_mask,
      mode="score_conditional",
      inference=True,
    )
    k_enc, _ = score_conditional.split_keys(jax.random.PRNGKey(0))
    return score_conditional.encode(model, k_enc, bundle, config)

  return _encode_structure_with_sidechain_kernel


def _sc_candidate_activation_bytes(
  model: Any,  # noqa: ANN401
  encode_sc_kernel: Any,  # noqa: ANN401
  split_fns: Any,  # noqa: ANN401
  multi_state_strategy: str,
  coords: Any,  # noqa: ANN401
  mask: Any,  # noqa: ANN401
  residue_index: Any,  # noqa: ANN401
  chain_index: Any,  # noqa: ANN401
  ligand: tuple[Any, Any, Any],
  atom_37: Any,  # noqa: ANN401
  atom_37_mask: Any,  # noqa: ANN401
  fixed_mask: Any,  # noqa: ANN401
  sample_key: Any,  # noqa: ANN401
  sample_sequence: Any,  # noqa: ANN401
  *,
  batch_size: int,
  model_signature: Hashable,
) -> int:
  """Per-candidate live bytes for side-chain-conditioned pair decoding (#3534)."""
  import jax  # noqa: PLC0415
  from xtrax.tiling import lowered_memory_estimate  # noqa: PLC0415

  c0, m0, r0, ch0, lig0, a37_0, a37m_0, fm0 = jax.tree.map(
    lambda a: a[0],
    (coords, mask, residue_index, chain_index, ligand, atom_37, atom_37_mask, fixed_mask),
  )
  encoding = jax.eval_shape(
    lambda *a: encode_sc_kernel(model, *a),
    c0,
    m0,
    r0,
    ch0,
    lig0[0],
    lig0[1],
    lig0[2],
    a37_0,
    a37m_0,
    fm0,
  )

  def _one_candidate(
    key: jax.Array,
    seq: jax.Array,
    enc: Any,  # noqa: ANN401
    c: jax.Array,
    m: jax.Array,
    r: jax.Array,
    ch: jax.Array,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    return split_fns.score_candidate(
      key,
      jax.nn.one_hot(seq, 21),
      enc,
      c,
      m,
      r,
      ch,
      multi_state_strategy=multi_state_strategy,
    )

  args = (sample_key, sample_sequence, encoding, c0, m0, r0, ch0)
  cache_key = (
    model_signature,
    multi_state_strategy,
    tuple((tuple(leaf.shape), str(leaf.dtype)) for leaf in jax.tree.leaves(args)),
  )
  per_structure = _SC_ACTIVATION_ESTIMATE_CACHE.get(cache_key)
  if per_structure is None:
    try:
      per_structure = lowered_memory_estimate(_one_candidate, *args)
    except RuntimeError:
      logger.warning(
        "score_conditionals: backend gave no memory analysis; using an analytic lower bound "
        "(encoder tensors + logits) for the side-chain pair memory estimate.",
      )
      per_structure = (
        sum(int(leaf.size) * leaf.dtype.itemsize for leaf in jax.tree.leaves(encoding))
        + int(c0.shape[0]) * 21 * 4
      )
    if len(_SC_ACTIVATION_ESTIMATE_CACHE) >= _SC_ACTIVATION_ESTIMATE_CACHE_MAX:
      _SC_ACTIVATION_ESTIMATE_CACHE.pop(next(iter(_SC_ACTIVATION_ESTIMATE_CACHE)))
    _SC_ACTIVATION_ESTIMATE_CACHE[cache_key] = per_structure
  return int(per_structure) * batch_size


def _prepare_sc_batch_tensors(
  spec: Any,  # noqa: ANN401
  batched_ensemble: Any,  # noqa: ANN401
  *,
  sequence_indices_list: Sequence[Any],
  masks: np.ndarray,
  fixed_arr: np.ndarray,
  canonical_structure_ids: Sequence[str],
  batch_structure_ids: Sequence[str],
  longest_sequence: int,
) -> tuple[Any, ...]:
  """Pad, attach ligand/side-chain tensors, and trim one batch to its length rung (#3534)."""
  import jax.numpy as jnp  # noqa: PLC0415

  from aminx.host._sampling_helper import _prepare_ligand_context  # noqa: PLC0415
  from aminx.host.bucketing import score_rung, trim_residue_axis  # noqa: PLC0415
  from aminx.host.runner import _pad_scoring_ar_masks  # noqa: PLC0415

  batch_size = int(batched_ensemble.coordinates.shape[0])
  struct_len = int(batched_ensemble.coordinates.shape[1])
  mask_len = int(masks.shape[-1])

  padded_seqs = []
  for seq_idx in sequence_indices_list:
    if seq_idx.shape[0] > struct_len:
      msg = (
        f"Sequence too long for batch starting at structure "
        f"{batch_structure_ids[0]}: structure has {struct_len} residues, but "
        f"sequence has {seq_idx.shape[0]} residues"
      )
      raise ValueError(msg)
    if seq_idx.shape[0] < struct_len:
      pad = jnp.full((struct_len - seq_idx.shape[0],), 20, dtype=seq_idx.dtype)
      seq_idx = jnp.concatenate([seq_idx, pad])  # noqa: PLW2901
    padded_seqs.append(seq_idx)
  stacked_sequences = jnp.stack(padded_seqs, axis=0)

  valid = [int(v) for v in np.asarray(batched_ensemble.mask).reshape(batch_size, -1).sum(axis=1)]
  if any(v != mask_len for v in valid):
    msg = (
      f"score_conditionals: ar_masks cover {mask_len} positions but the structure batch starting at "
      f"{batch_structure_ids[0]} has {valid} valid residues; with ar_masks every structure "
      "must have exactly L residues after chain selection (check chain_id)."
    )
    raise ValueError(msg)
  batch_ar_masks = _pad_scoring_ar_masks(masks, sequence_indices_list, struct_len)

  # Pad fixed_mask from L to struct_len with 0 (padded tail is never fixed).
  padded_fixed = np.zeros((struct_len,), dtype=np.float32)
  padded_fixed[:mask_len] = fixed_arr
  batch_spec = replace(spec, fixed_mask=padded_fixed)
  ligand_context = _prepare_ligand_context(
    batch_spec,  # type: ignore[arg-type]
    batched_ensemble,
    batch_size,
    struct_len,
    canonical_structure_ids=canonical_structure_ids,
    batch_structure_ids=batch_structure_ids,
    ablate_ligand=not bool(spec.ligand_context_path),
    allow_extra_structure_ids=True,
  )
  score_coords = batched_ensemble.coordinates
  score_mask = batched_ensemble.mask
  score_residue_index = batched_ensemble.residue_index
  score_chain_index = batched_ensemble.chain_index
  score_sequences = stacked_sequences
  score_ligand = (ligand_context["Y"], ligand_context["Y_t"], ligand_context["Y_m"])
  score_atom_37 = ligand_context["atom_37"]
  score_atom_37_mask = ligand_context["atom_37_mask"]
  score_fixed_mask = jnp.broadcast_to(
    jnp.asarray(padded_fixed, dtype=jnp.float32)[None, :],
    (batch_size, struct_len),
  )

  rung = score_rung(
    batched_ensemble.mask,
    struct_len,
    max_length=spec.max_length,
    enabled=spec.length_bucketing,
    pass_mode=spec.pass_mode,
    longest_sequence=longest_sequence,
  )
  if rung is not None:
    score_coords = trim_residue_axis(score_coords, rung, 1)
    score_mask = trim_residue_axis(score_mask, rung, 1)
    score_residue_index = trim_residue_axis(score_residue_index, rung, 1)
    score_chain_index = trim_residue_axis(score_chain_index, rung, 1)
    score_sequences = trim_residue_axis(score_sequences, rung, 1)
    score_ligand = tuple(trim_residue_axis(part, rung, 1) for part in score_ligand)
    score_atom_37 = trim_residue_axis(score_atom_37, rung, 1)
    score_atom_37_mask = trim_residue_axis(score_atom_37_mask, rung, 1)
    score_fixed_mask = trim_residue_axis(score_fixed_mask, rung, 1)
    batch_ar_masks = batch_ar_masks[:, :rung, :rung]

  return (
    rung,
    struct_len,
    score_coords,
    score_mask,
    score_residue_index,
    score_chain_index,
    score_sequences,
    score_ligand,
    score_atom_37,
    score_atom_37_mask,
    score_fixed_mask,
    batch_ar_masks,
  )


def _score_sidechain_conditioned_unit(spec: Any, masks: np.ndarray) -> dict[str, Any]:  # noqa: ANN401
  """Score a LigandMPNN ``score_conditionals`` unit with ``fixed_mask`` side-chain context (#3534).

  ``fixed_mask`` flows into the LigandMPNN encoder alongside ligand context (via ``atom_37``,
  ``atom_37_mask``, and ``chain_mask = 1 - fixed_mask``), matching ``runner.sample``; the encoded
  representation is then decoded across all ``K x N`` ``(ar_mask, sequence)`` pairs by the shared
  ``make_score_split_fns(model).score_pairs`` kernel.
  """
  import jax  # noqa: PLC0415
  import jax.numpy as jnp  # noqa: PLC0415

  from aminx.host._sampling_helper import (  # noqa: PLC0415
    _canonical_structure_ids_for_spec,
    _structure_ids_for_batch,
  )
  from aminx.host.bucketing import repad_residue_axis  # noqa: PLC0415
  from aminx.host.prep import prep_protein_stream_and_model  # noqa: PLC0415
  from aminx.host.runner import _model_signature, _pair_tile  # noqa: PLC0415
  from aminx.scoring.score import make_score_split_fns  # noqa: PLC0415
  from aminx.tiling.axes import N_CANDIDATES  # noqa: PLC0415
  from aminx.tiling.planner import plan_axis_strategy  # noqa: PLC0415
  from aminx.utils.aa_convert import string_to_protein_sequence  # noqa: PLC0415

  protein_iterator, model = prep_protein_stream_and_model(spec)
  split_fns = make_score_split_fns(model)  # type: ignore[arg-type]
  encode_sc_kernel = _get_sc_encode_kernel()
  model_signature = _model_signature(model)

  sequence_indices_list = [string_to_protein_sequence(seq) for seq in spec.sequences_to_score]
  longest_sequence = max((int(seq.shape[0]) for seq in sequence_indices_list), default=0)
  canonical_structure_ids = _canonical_structure_ids_for_spec(spec)
  resolved_structure_ids: list[str] = []
  structure_offset = 0
  prng_key = jax.random.PRNGKey(spec.run_spec.sampling.random_seed)
  fixed_arr = np.asarray(spec.fixed_mask, dtype=np.float32)

  all_scores: list[jax.Array] = []
  all_logits: list[jax.Array] = []
  for batched_ensemble in protein_iterator:
    batch_size = int(batched_ensemble.coordinates.shape[0])
    batch_structure_ids = _structure_ids_for_batch(
      canonical_structure_ids,
      structure_offset=structure_offset,
      batch_size=batch_size,
    )
    (
      rung,
      struct_len,
      score_coords,
      score_mask,
      score_residue_index,
      score_chain_index,
      score_sequences,
      score_ligand,
      score_atom_37,
      score_atom_37_mask,
      score_fixed_mask,
      batch_ar_masks,
    ) = _prepare_sc_batch_tensors(
      spec,
      batched_ensemble,
      sequence_indices_list=sequence_indices_list,
      masks=masks,
      fixed_arr=fixed_arr,
      canonical_structure_ids=canonical_structure_ids,
      batch_structure_ids=batch_structure_ids,
      longest_sequence=longest_sequence,
    )
    n_candidates = int(score_sequences.shape[0])

    flat_keys = []
    for _ in range(batch_size * n_candidates):
      prng_key, subkey = jax.random.split(prng_key)
      flat_keys.append(subkey)
    batch_keys = jnp.stack(flat_keys, axis=0).reshape(batch_size, n_candidates, -1)

    activation_bytes = _sc_candidate_activation_bytes(
      model,
      encode_sc_kernel,
      split_fns,
      spec.multi_state_strategy,
      score_coords,
      score_mask,
      score_residue_index,
      score_chain_index,
      score_ligand,
      score_atom_37,
      score_atom_37_mask,
      score_fixed_mask,
      batch_keys[0, 0],
      score_sequences[0],
      batch_size=batch_size,
      model_signature=model_signature,
    )
    n_masks = int(batch_ar_masks.shape[0])
    strategy = plan_axis_strategy(
      N_CANDIDATES,
      n_masks * n_candidates,
      None,
      activation_bytes_per_element=activation_bytes,
      size_unsized_tiles=True,
    )
    pair_chunk = _pair_tile(strategy, n_masks * n_candidates)

    def _score_structure(
      struct_coords: jax.Array,
      struct_mask: jax.Array,
      struct_residue_index: jax.Array,
      struct_chain_index: jax.Array,
      struct_keys: jax.Array,
      struct_ligand: tuple[jax.Array | None, jax.Array | None, jax.Array | None],
      struct_atom_37: jax.Array,
      struct_atom_37_mask: jax.Array,
      struct_fixed_mask: jax.Array,
      _stacked_sequences: jax.Array = score_sequences,
      _ar_masks: jax.Array = batch_ar_masks,
      _pair_chunk: int | None = pair_chunk,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
      encoding = encode_sc_kernel(
        model,
        struct_coords,
        struct_mask,
        struct_residue_index,
        struct_chain_index,
        struct_ligand[0],
        struct_ligand[1],
        struct_ligand[2],
        struct_atom_37,
        struct_atom_37_mask,
        struct_fixed_mask,
      )
      out = split_fns.score_pairs(
        struct_keys,
        _stacked_sequences,
        _ar_masks,
        encoding,
        struct_coords,
        struct_mask,
        struct_residue_index,
        struct_chain_index,
        multi_state_strategy=spec.multi_state_strategy,
        chunk_size=_pair_chunk,
      )
      k_masks, c_seq = _ar_masks.shape[0], _stacked_sequences.shape[0]
      return jax.tree.map(lambda leaf: leaf.reshape(k_masks, c_seq, *leaf.shape[1:]), out)

    batch_scores, batch_logits, _ = jax.vmap(_score_structure)(
      score_coords,
      score_mask,
      score_residue_index,
      score_chain_index,
      batch_keys,
      score_ligand,
      score_atom_37,
      score_atom_37_mask,
      score_fixed_mask,
    )
    if rung is not None:
      batch_logits = repad_residue_axis(batch_logits, struct_len, -2)

    all_scores.append(batch_scores)
    all_logits.append(batch_logits)
    resolved_structure_ids.extend(batch_structure_ids)
    structure_offset += batch_size

  return {
    "scores": jnp.concatenate(all_scores, axis=0),
    "logits": jnp.concatenate(all_logits, axis=0),
    "metadata": {"structure_ids": resolved_structure_ids},
  }


def execute_score_conditionals_unit(
  payload: Mapping[str, Any],
  partial_path: Path,
) -> dict[str, Any]:
  """Score one unit and write its store at ``partial_path``; the caller commits it."""
  from aminx.host.runner import score  # noqa: PLC0415
  from aminx.io.sink_provenance import resolve_aminx_version  # noqa: PLC0415

  refused = [key for key in _REFUSED_PAYLOAD_KEYS if key in payload]
  if refused:
    msg = f"score_conditionals: payload keys {refused} are not inputs of this row kind."
    raise ValueError(msg)
  length = validate_mpnn_sequences(payload["sequences"])
  if _sha256(payload["ar_masks_path"]) != payload["ar_masks_sha256"]:
    msg = (
      f"score_conditionals: {payload['ar_masks_path']} no longer matches the sha256 the row was "
      "planned with; re-plan the manifest rather than score different masks under this row."
    )
    raise ValueError(msg)
  masks = load_and_validate_masks(payload["ar_masks_path"], payload["designable_mask"], length)
  raw_fixed_mask = payload.get("fixed_mask")
  if payload.get("sidechain_conditioning") and raw_fixed_mask is None:
    msg = "score_conditionals: sidechain_conditioning=True requires fixed_mask."
    raise ValueError(msg)
  fixed_mask_list: list[int] | None = None
  if raw_fixed_mask is not None:
    family = model_family_for_checkpoint(str(payload["checkpoint_id"]))
    if family != "ligandmpnn":
      msg = (
        f"score_conditionals: fixed_mask (side-chain conditioning) is set but "
        f"{payload['checkpoint_id']!r} has no side-chain/ligand channel; use a ligandmpnn checkpoint."
      )
      raise ValueError(msg)
    fixed_mask_list = _validate_fixed_mask(raw_fixed_mask, length)
  # N bucketing (#3510): pad the sequence axis to a ladder rung with copies of row 0, so units
  # with different N share compiled kernels. The copies are scored and dropped before the store
  # is written. Rows are scored independently; the only effect on real rows is the float
  # reassociation bounded by SCORE_BATCH_COMPOSITION_ATOL (#3487). A unit whose padded N would
  # exceed its logits budget runs unpadded (``sequence_bucket``), so planning and execution accept
  # the same units.
  n_sequences = len(payload["sequences"])
  n_bucket = sequence_bucket(
    n_sequences,
    k=int(masks.shape[0]),
    length=length,
    budget_mb=int(payload["logits_memory_budget_mb"]),
  )
  padding = [payload["sequences"][0]] * (n_bucket - n_sequences)
  padded_sequences = [*payload["sequences"], *padding]
  if logits_bytes(masks.shape[0], n_bucket, length) > int(
    payload["logits_memory_budget_mb"],
  ) * (1 << 20):
    msg = "score_conditionals: unit exceeds logits_memory_budget_mb."
    raise ValueError(msg)
  spec = scoring_spec_for_unit(payload, masks, padded_sequences)
  result = (
    _score_sidechain_conditioned_unit(spec, masks)
    if fixed_mask_list is not None
    else score(spec, _allow_extra_ligand_structure_ids=True)
  )
  n_structures = int(np.asarray(result["scores"]).shape[0])
  if n_structures != 1:
    msg = (
      f"score_conditionals: {payload['inputs']} yielded {n_structures} structures (models or "
      "frames); a unit scores exactly one. Split the file or select one model."
    )
    raise ValueError(msg)
  # Shapes: logits (K, N, L, 21), nll (K, N).
  logits = np.asarray(result["logits"])[0][:, :n_sequences, :length, :].astype(np.float32)
  nll = np.asarray(result["scores"])[0][:, :n_sequences].astype(np.float32)
  structure_ids = result["metadata"].get("structure_ids") or ["structure_0"]
  store_attrs: dict[str, Any] = {
    "schema_version": SCORE_CONDITIONALS_SCHEMA_VERSION,
    "task": SCORE_CONDITIONALS_TASK,
    "structure_id": str(structure_ids[0]),
    "inputs": list(payload["inputs"]),
    "chain_id": payload.get("chain_id"),
    "altloc": payload.get("altloc") or "first",
    "residue_reading": payload.get("residue_reading") or "unknown",
    "residue_numbering": resolve_residue_numbering(
      payload.get("residue_numbering"), payload["model_family"],
    ),
    "checkpoint_id": payload["checkpoint_id"],
    "model_family": payload["model_family"],
    "sequences": list(payload["sequences"]),
    "ar_masks_sha256": payload["ar_masks_sha256"],
    "mask_semantics": MASK_SEMANTICS,
    "designable_mask": list(payload["designable_mask"]),
    "fixed_position_context": payload.get("fixed_position_context"),
    "ligand_context_sha256": payload.get("ligand_context_sha256"),
    "random_seed": int(payload["random_seed"]),
    "n_sequences": n_sequences,
    "n_sequences_bucket": n_bucket,
    "axes": {"logits": ["mask", "sequence", "position", "token"], "nll": ["mask", "sequence"]},
    # nll is score()'s masked mean over EVERY valid position (fixed and designable alike);
    # per-position or designable-only quantities come from ``logits``.
    "nll_definition": "mean over all valid structure positions of -log p(s_i); designable_mask not applied",
    "aminx_version": resolve_aminx_version() or "unknown",
  }
  if fixed_mask_list is not None:
    store_attrs["fixed_mask"] = fixed_mask_list
    store_attrs["sidechain_conditioning"] = True
  write_score_conditionals_store(
    partial_path,
    logits=logits,
    nll=nll,
    attrs=store_attrs,
  )
  # Both arrays: campaign._collect_sink_arrays forwards ndarray values to the unified sink.
  return {
    "status": "completed",
    "logits_shape": list(logits.shape),
    "logits": logits,
    "nll": nll,
    "n_sequences": n_sequences,
    "n_sequences_bucket": n_bucket,
  }


def write_score_conditionals_store(
  path: Path,
  *,
  logits: np.ndarray,
  nll: np.ndarray,
  attrs: Mapping[str, Any],
) -> None:
  """Write the unit store in Zarr v3 layout."""
  import zarr  # noqa: PLC0415

  group = zarr.open_group(str(path), mode="w", zarr_format=3)
  group.attrs.update(dict(attrs))
  for name, data in (("logits", logits), ("nll", nll)):
    group.create_array(name, data=data)


def read_score_conditionals_store(path: str | Path) -> dict[str, Any]:
  """Read a unit store back: ``{"logits": (K, N, L, 21), "nll": (K, N), "attrs": {...}}``."""
  import zarr  # noqa: PLC0415

  group = zarr.open_group(str(path), mode="r")
  logits = np.asarray(group["logits"][...])
  attrs = dict(group.attrs)
  # Stores written before 0.5.5 carry no N-bucket attrs; they were never padded.
  attrs.setdefault("n_sequences", int(logits.shape[1]))
  attrs.setdefault("n_sequences_bucket", int(logits.shape[1]))
  return {"logits": logits, "nll": np.asarray(group["nll"][...]), "attrs": attrs}
