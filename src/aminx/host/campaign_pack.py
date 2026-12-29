"""Campaign row kind ``task="pack_residues"``: fixed-backbone/fixed-sidechain packing (#3492).

A ligand-conditioned scoring campaign needs mutant side-chain coordinates for specific target
residues (e.g. a peptide P1' residue mutated ``S->E/K/F/V/P/W``) while holding every other residue's
heavy atoms and every target residue's backbone coordinates fixed at the input structure. This
module wraps ``FAMPNN`` ``sidechain_pack`` under :func:`aminx.host.campaign.run_manifest_row`
with deterministic input-hash, lock, done-marker, bitwise fixed-atom verification, and PDB export.
"""

from __future__ import annotations

import hashlib
import logging
import math
import numbers
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from aminx.host.campaign import PACK_RESIDUES_TASK

if TYPE_CHECKING:
  from collections.abc import Sequence

  from proxide.core.containers import Protein

logger = logging.getLogger(__name__)

PACK_RESIDUES_SCHEMA_VERSION = "pack_residues_v1"
PACK_RESIDUES_ROW_SCHEMA_VERSION = "pack_residues_row_v1"

_STANDARD_AA_LETTERS = frozenset("ACDEFGHIKLMNPQRSTVWY")
_SUPPORTED_PACK_CHECKPOINTS = frozenset({"fampnn_0_0", "fampnn_0_3", "fampnn_0_3_cath"})
_REFUSED_PAYLOAD_KEYS = (
  "residue_reading",
  "temperature",
  "fixed_pos_seq",
  "fixed_pos_scn",
  "fixed_tokens",
  "fixed_positions",
  "fixed_mask",
)
_BB_ATOM37_IDXS = (0, 1, 2, 4)  # N, CA, C, O
_SELECTOR_RE = re.compile(r"^([A-Za-z])?(\d+)$")


@dataclass(frozen=True)
class PackResiduesUnit:
  """One unit of a targeted residue side-chain packing campaign (#3492).

  Parameters
  ----------
  label : str
    Condition name (e.g. ``"P1p_E"``); part of the row hash and manifest gate cell.
  structure : str
    Path to the input PDB/mmCIF structure.
  mutations : Mapping[str, str]
    Single-residue selector (``"[chain]<resseq>"``, e.g. ``"B7"`` or ``"7"``) mapped to one
    uppercase standard amino-acid letter (``ACDEFGHIKLMNPQRSTVWY``). Naming the native residue
    repacks that side chain while holding all other residues at input coordinates.
  checkpoint_id : str
    FAMPNN checkpoint identifier (``fampnn_0_0``, ``fampnn_0_3``, or ``fampnn_0_3_cath``).
  num_samples : int
    Number of packed side-chain conformations to sample for this unit.
  num_scn_steps : int
    Side-chain EDM diffusion steps passed to ``FAMPNNOptions.num_scn_steps``.
  step_scale : float
    EDM noise step scale passed to ``FAMPNNOptions.step_scale``.
  s_churn : float
    EDM stochastic churn passed to ``FAMPNNOptions.s_churn``.
  random_seed : int
    Random seed controlling side-chain EDM noise draws.
  model_local_path : str | None
    Optional explicit local checkpoint override hashed into provenance.
  extra : Mapping[str, Any]
    Optional extra metadata checked for forbidden FAMPNN override keys.
  """

  label: str
  structure: str
  mutations: Mapping[str, str]
  checkpoint_id: str = "fampnn_0_3"
  num_samples: int = 1
  num_scn_steps: int = 50
  step_scale: float = 1.0
  s_churn: float = 0.0
  random_seed: int = 0
  model_local_path: str | None = None
  extra: Mapping[str, Any] = field(default_factory=dict)


def _sha256(path: str | Path) -> str:
  digest = hashlib.sha256()
  with Path(path).open("rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


def pack_model_family_for_checkpoint(checkpoint_id: str) -> str:
  """Return ``"fampnn"`` for supported FAMPNN packer checkpoints; refuse anything else."""
  if checkpoint_id in _SUPPORTED_PACK_CHECKPOINTS:
    return "fampnn"
  msg = (
    f"pack_residues: checkpoint {checkpoint_id!r} is not supported; use one of "
    f"{sorted(_SUPPORTED_PACK_CHECKPOINTS)}."
  )
  raise ValueError(msg)


def _parse_selector(selector: str) -> tuple[str, int]:
  match = _SELECTOR_RE.match(selector)
  if not match:
    msg = (
      f"pack_residues: mutation selector {selector!r} must name one residue like 'B7' or '7' "
      "(single optional ASCII chain letter plus non-negative integer residue index)."
    )
    raise ValueError(msg)
  return (match.group(1) or " ", int(match.group(2)))


def validate_pack_mutations(mutations: Mapping[str, str]) -> dict[str, str]:
  """Validate and canonically normalize single-residue mutation selectors and target AAs."""
  if not isinstance(mutations, Mapping):
    msg = f"pack_residues: mutations must be a mapping, got {type(mutations).__name__}."
    raise TypeError(msg)
  if not mutations:
    msg = "pack_residues: mutations must be a non-empty mapping."
    raise ValueError(msg)
  normalized: dict[str, str] = {}
  for raw_key, raw_aa in sorted(mutations.items(), key=lambda kv: str(kv[0])):
    if not isinstance(raw_key, str):
      msg = f"pack_residues: mutation key must be str, got {type(raw_key).__name__}."
      raise TypeError(msg)
    key = raw_key.strip()
    _parse_selector(key)
    if key in normalized:
      msg = f"pack_residues: duplicate normalized mutation selector {key!r}."
      raise ValueError(msg)
    if not isinstance(raw_aa, str):
      msg = (
        f"pack_residues: target amino acid for {key!r} must be str, got {type(raw_aa).__name__}."
      )
      raise TypeError(msg)
    if len(raw_aa) != 1 or raw_aa not in _STANDARD_AA_LETTERS:
      msg = (
        f"pack_residues: target amino acid for {key!r} must be one uppercase standard letter "
        f"(ACDEFGHIKLMNPQRSTVWY), got {raw_aa!r}."
      )
      raise ValueError(msg)
    normalized[key] = raw_aa
  return normalized


def _format_fixed_pos_scn(
  non_target_indices: Sequence[int],
  inv_chain: Mapping[int, str],
  residue_idx: np.ndarray,
  chain_idx: np.ndarray,
) -> str:
  if not non_target_indices:
    return ""
  spans: list[str] = []
  cur_ch: str | None = None
  cur_start = 0
  cur_end = 0
  prev_idx = -2

  def _flush() -> None:
    if cur_ch is None:
      return
    prefix = "" if cur_ch == " " else cur_ch
    spans.append(
      f"{prefix}{cur_start}" if cur_start == cur_end else f"{prefix}{cur_start}-{cur_end}",
    )

  for idx in non_target_indices:
    cid = int(chain_idx[idx])
    rnum = int(residue_idx[idx])
    ch = inv_chain.get(cid)
    if (
      ch is None or rnum < 0 or (ch != " " and not (len(ch) == 1 and ch.isascii() and ch.isalpha()))
    ):
      msg = (
        f"pack_residues: non-target residue index {idx} has chain={ch!r}, residue_index={rnum}, "
        "which cannot be represented by FAMPNN fixed_pos_scn selectors."
      )
      raise ValueError(msg)
    if ch == cur_ch and idx == prev_idx + 1 and rnum == cur_end + 1:
      cur_end = rnum
    else:
      _flush()
      cur_ch = ch
      cur_start = rnum
      cur_end = rnum
    prev_idx = idx
  _flush()
  return ",".join(spans)


def resolve_pack_targets(
  structure_path: str | Path,
  mutations: Mapping[str, str],
) -> dict[str, Any]:
  """Resolve single-residue selectors to structure indices and round-trip-verified FAMPNN masks."""
  from aminx.families.fampnn.constants import AMINX_ALPHABET, FAMPNN_TO_AMINX_PERM  # noqa: PLC0415
  from aminx.families.fampnn.pdb import read_fampnn_pdb  # noqa: PLC0415
  from aminx.families.fampnn.sampler import parse_fixed_positions  # noqa: PLC0415

  canonical_mutations = validate_pack_mutations(mutations)
  struct = read_fampnn_pdb(structure_path)
  length = int(struct.atom37_xyz.shape[0])
  ridx = np.asarray(struct.residue_index, dtype=np.int64)
  cidx = np.asarray(struct.chain_index, dtype=np.int64)

  seen_targets: dict[int, str] = {}
  for selector, aa in canonical_mutations.items():
    chain_letter, resnum = _parse_selector(selector)
    if chain_letter not in struct.chain_id_mapping:
      msg = (
        f"pack_residues: chain {chain_letter!r} from selector {selector!r} not found in "
        f"{structure_path} (chains: {sorted(struct.chain_id_mapping)})."
      )
      raise ValueError(msg)
    cid = struct.chain_id_mapping[chain_letter]
    hits = np.flatnonzero((cidx == cid) & (ridx == resnum))
    if hits.size == 0:
      msg = f"pack_residues: selector {selector!r} matched no residue in {structure_path}."
      raise ValueError(msg)
    if hits.size > 1:
      msg = (
        f"pack_residues: selector {selector!r} matched {hits.size} residues at indices "
        f"{hits.tolist()} in {structure_path}; unique resolution required."
      )
      raise ValueError(msg)
    target_idx = int(hits[0])
    if target_idx in seen_targets:
      msg = f"pack_residues: multiple selectors resolved to structure index {target_idx}."
      raise ValueError(msg)
    seen_targets[target_idx] = aa

  target_indices = sorted(seen_targets)
  target_set = set(target_indices)
  non_target_indices = [i for i in range(length) if i not in target_set]

  fampnn_to_aminx = np.asarray(FAMPNN_TO_AMINX_PERM, dtype=np.int32)
  aminx_seq = fampnn_to_aminx[np.asarray(struct.aatype, dtype=np.int32)].tolist()
  for target_idx, aa in seen_targets.items():
    aminx_seq[target_idx] = AMINX_ALPHABET.index(aa)

  inv_chain = {cid: letter for letter, cid in struct.chain_id_mapping.items()}
  fixed_pos_scn = _format_fixed_pos_scn(non_target_indices, inv_chain, ridx, cidx)
  parsed = parse_fixed_positions(fixed_pos_scn, struct.chain_id_mapping, ridx, cidx)
  if sorted(parsed) != non_target_indices:
    msg = (
      f"pack_residues: generated fixed_pos_scn={fixed_pos_scn!r} resolved to {sorted(parsed)}, "
      f"expected {non_target_indices}."
    )
    raise ValueError(msg)

  return {
    "struct": struct,
    "length": length,
    "mutations": canonical_mutations,
    "target_indices": target_indices,
    "non_target_indices": non_target_indices,
    "fixed_mask": [1] * length,
    "fixed_tokens": aminx_seq,
    "fixed_pos_scn": fixed_pos_scn,
  }


def _validate_hyperparameter_values(
  *,
  num_samples: Any,  # noqa: ANN401
  num_scn_steps: Any,  # noqa: ANN401
  step_scale: Any,  # noqa: ANN401
  s_churn: Any,  # noqa: ANN401
  random_seed: Any,  # noqa: ANN401
) -> None:
  for name, val in (
    ("num_samples", num_samples),
    ("num_scn_steps", num_scn_steps),
    ("random_seed", random_seed),
  ):
    if isinstance(val, bool) or not isinstance(val, numbers.Integral):
      msg = f"pack_residues: {name} must be an integer, got {type(val).__name__}."
      raise TypeError(msg)
  if int(num_samples) < 1:
    msg = f"pack_residues: num_samples must be >= 1, got {num_samples}."
    raise ValueError(msg)
  if int(num_scn_steps) < 1:
    msg = f"pack_residues: num_scn_steps must be >= 1, got {num_scn_steps}."
    raise ValueError(msg)
  for name, val in (("step_scale", step_scale), ("s_churn", s_churn)):
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
      msg = f"pack_residues: {name} must be a real number, got {type(val).__name__}."
      raise TypeError(msg)
    if not math.isfinite(float(val)):
      msg = f"pack_residues: {name} must be finite, got {val!r}."
      raise ValueError(msg)
  if float(step_scale) <= 0.0:
    msg = f"pack_residues: step_scale must be > 0, got {step_scale}."
    raise ValueError(msg)
  if float(s_churn) < 0.0:
    msg = f"pack_residues: s_churn must be >= 0, got {s_churn}."
    raise ValueError(msg)


def _validate_unit_hyperparameters(unit: PackResiduesUnit) -> None:
  if not str(unit.label).strip():
    msg = "pack_residues: label must be non-empty."
    raise ValueError(msg)
  pack_model_family_for_checkpoint(unit.checkpoint_id)
  if not Path(unit.structure).is_file():
    msg = f"pack_residues: structure {unit.structure!r} is not a file."
    raise FileNotFoundError(msg)
  if unit.model_local_path is not None and not Path(unit.model_local_path).is_file():
    msg = f"pack_residues: model_local_path {unit.model_local_path!r} is not a file."
    raise FileNotFoundError(msg)
  _validate_hyperparameter_values(
    num_samples=unit.num_samples,
    num_scn_steps=unit.num_scn_steps,
    step_scale=unit.step_scale,
    s_churn=unit.s_churn,
    random_seed=unit.random_seed,
  )
  refused = [key for key in _REFUSED_PAYLOAD_KEYS if key in unit.extra]
  if refused:
    msg = (
      f"pack_residues: payload keys {refused} are derived from mutations and cannot be overridden."
    )
    raise ValueError(msg)


def build_pack_residues_row(
  unit: PackResiduesUnit,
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

  from aminx.host.campaign import _row_output_path  # noqa: PLC0415

  _validate_unit_hyperparameters(unit)
  family = pack_model_family_for_checkpoint(unit.checkpoint_id)
  resolved = resolve_pack_targets(unit.structure, unit.mutations)

  struct_sha = _sha256(unit.structure)
  local_sha = None if unit.model_local_path is None else _sha256(unit.model_local_path)
  hash_payload: dict[str, Any] = {
    "schema_version": PACK_RESIDUES_ROW_SCHEMA_VERSION,
    "task": PACK_RESIDUES_TASK,
    "campaign_id": campaign_id,
    "label": unit.label,
    "structure_sha256": struct_sha,
    "checkpoint_id": unit.checkpoint_id,
    "mutations": resolved["mutations"],
    "num_samples": int(unit.num_samples),
    "num_scn_steps": int(unit.num_scn_steps),
    "step_scale": float(unit.step_scale),
    "s_churn": float(unit.s_churn),
    "random_seed": int(unit.random_seed),
  }
  if local_sha is not None:
    hash_payload["model_local_path_sha256"] = local_sha

  row_hash = hashlib.sha256(canonical_json_bytes(hash_payload)).hexdigest()
  output_path = _row_output_path(Path(output_root), campaign_id=campaign_id, row_hash=row_hash)

  unit_spec: dict[str, Any] = {
    "task": PACK_RESIDUES_TASK,
    "inputs": [str(unit.structure)],
    "checkpoint_id": unit.checkpoint_id,
    "model_family": family,
    "mutations": resolved["mutations"],
    "target_indices": resolved["target_indices"],
    "length": int(resolved["length"]),
    "num_samples": int(unit.num_samples),
    "num_scn_steps": int(unit.num_scn_steps),
    "step_scale": float(unit.step_scale),
    "s_churn": float(unit.s_churn),
    "random_seed": int(unit.random_seed),
    "structure_sha256": struct_sha,
    "output_path": output_path,
    "output_zarr_path": output_path,
    "output_h5_path": output_path,
  }
  if unit.model_local_path is not None:
    unit_spec["model_local_path"] = str(unit.model_local_path)
    unit_spec["model_local_path_sha256"] = local_sha

  return {
    "manifest_row_hash": row_hash,
    "task": PACK_RESIDUES_TASK,
    "label": unit.label,
    "job_id": f"{campaign_id}-job-{job_index}",
    "job_index": int(job_index),
    "chunk_id": 0,
    "sample_start": 0,
    "sample_count": int(unit.num_samples),
    "fixed_policy": "none",
    "state_weight_profile": "equal",
    "multi_state_strategy": "arithmetic_mean",
    "temperature": [],
    "backbone_noise": [0.0],
    "ligand_conditioning": False,
    "sidechain_conditioning": True,
    "checkpoint_id": unit.checkpoint_id,
    "model_family": family,
    "length": int(resolved["length"]),
    "planner_version": planner_version,
    "dataset_fingerprint": dataset_fingerprint,
    "environment_image": environment_image,
    "git_sha": git_sha,
    "git_provenance_source": git_provenance_source,
    "config_hash": config_hash,
    "output_h5_path": output_path,
    "unit_spec": unit_spec,
  }


def plan_pack_residues_manifest(
  units: Sequence[PackResiduesUnit],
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
  """Plan one ``pack_residues`` row per unit; validated via ``validate_manifest_rows``."""
  from aminx.host.campaign import _resolve_git_provenance, validate_manifest_rows  # noqa: PLC0415

  if not units:
    msg = "plan_pack_residues_manifest: no units; an empty manifest is not a plan."
    raise ValueError(msg)
  sha, source = _resolve_git_provenance(git_sha, git_provenance_source)
  rows = [
    build_pack_residues_row(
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
  """Files whose bytes determine a ``pack_residues`` unit, for ``compute_unit_input_hash``."""

  def _entry(path: str) -> dict[str, Any]:
    try:
      return {"value": path, "kind": "file", "sha256": _sha256(path)}
    except OSError as exc:
      from aminx.host.campaign import InputHashUnavailableError  # noqa: PLC0415

      msg = f"cannot read {path!r} to hash it: {exc}"
      raise InputHashUnavailableError(msg) from exc

  inputs = payload.get("inputs") or []
  struct_path = str(inputs) if isinstance(inputs, str | Path) else str(inputs[0])
  files: dict[str, Any] = {"structure": _entry(struct_path)}
  if payload.get("model_local_path"):
    files["model_local_path"] = _entry(str(payload["model_local_path"]))
  return files


def pack_compile_key(payload: Mapping[str, Any]) -> tuple[Any, ...]:
  """Compile shape class of a ``pack_residues`` unit (#3492)."""
  return (
    PACK_RESIDUES_TASK,
    str(payload["model_family"]),
    str(payload["checkpoint_id"]),
    int(payload["length"]),
    int(payload["num_scn_steps"]),
  )


def packing_spec_for_unit(
  payload: Mapping[str, Any],
  *,
  resolved: Mapping[str, Any] | None = None,
) -> Any:  # noqa: ANN401
  """Construct the ``SamplingSpecification`` passed to ``runner.sidechain_pack``."""
  from aminx.run.options import FAMPNNOptions  # noqa: PLC0415
  from aminx.run.specs import SamplingSpecification  # noqa: PLC0415

  res = (
    resolved
    if resolved is not None
    else resolve_pack_targets(payload["inputs"][0], payload["mutations"])
  )
  return SamplingSpecification(
    inputs=list(payload["inputs"]),
    model_family="fampnn",
    checkpoint_id=str(payload["checkpoint_id"]),
    model_local_path=payload.get("model_local_path"),
    num_samples=int(payload["num_samples"]),
    random_seed=int(payload["random_seed"]),
    return_logits=False,
    fixed_mask=np.asarray(res["fixed_mask"], dtype=np.int8),
    fixed_tokens=np.asarray(res["fixed_tokens"], dtype=np.int32),
    fampnn=FAMPNNOptions(
      num_scn_steps=int(payload["num_scn_steps"]),
      step_scale=float(payload["step_scale"]),
      s_churn=float(payload["s_churn"]),
      fixed_pos_scn=str(res["fixed_pos_scn"]),
    ),
  )


def _verify_packed_invariants(
  *,
  packed_xyz: np.ndarray,
  sequences: np.ndarray,
  struct: Any,  # noqa: ANN401
  expected_tokens: Sequence[int],
  target_indices: Sequence[int],
  non_target_indices: Sequence[int],
  num_samples: int,
) -> None:
  expected_seq = np.asarray(expected_tokens, dtype=np.int32)
  for sample_idx in range(num_samples):
    if not np.array_equal(sequences[sample_idx], expected_seq):
      msg = (
        f"pack_residues: sample {sample_idx} sequence mismatch against fixed_tokens; "
        "sidechain_pack failed to hold residue identities."
      )
      raise RuntimeError(msg)

  if not bool(np.all(np.isfinite(packed_xyz))):
    msg = "pack_residues: packed coordinates contain non-finite values."
    raise RuntimeError(msg)

  input_xyz = np.asarray(struct.atom37_xyz, dtype=np.float32)
  input_mask = np.asarray(struct.atom37_mask, dtype=np.float32)
  if non_target_indices:
    non_idx = np.asarray(non_target_indices, dtype=np.int64)
    expected_fixed = np.broadcast_to(input_xyz[non_idx], (num_samples, len(non_idx), 37, 3))
    if not np.array_equal(packed_xyz[:, non_idx], expected_fixed):
      msg = (
        "pack_residues: fixed non-target coordinates changed relative to input structure; "
        "refusing non-bitwise output."
      )
      raise RuntimeError(msg)

  bb_idxs = np.asarray(_BB_ATOM37_IDXS, dtype=np.int64)
  for idx in target_indices:
    for bb_pos in bb_idxs:
      if input_mask[idx, bb_pos] > 0.0:
        expected_bb = np.broadcast_to(input_xyz[idx, bb_pos], (num_samples, 3))
        if not np.array_equal(packed_xyz[:, idx, bb_pos], expected_bb):
          msg = (
            f"pack_residues: target residue index {idx} backbone atom slot {int(bb_pos)} changed "
            "relative to input structure; refusing non-bitwise output."
          )
          raise RuntimeError(msg)


def _updated_atom37_mask(
  struct: Any,  # noqa: ANN401
  *,
  expected_tokens: Sequence[int],
  target_indices: Sequence[int],
) -> np.ndarray:
  from aminx.families.fampnn.constants import (  # noqa: PLC0415
    AMINX_TO_FAMPNN_PERM,
    NON_BB_IDXS_ARR,
    RESTYPE_ATOM37_MASK,
  )

  mask = np.asarray(struct.atom37_mask, dtype=np.float32).copy()
  non_bb = np.asarray(NON_BB_IDXS_ARR, dtype=np.int64)
  restype_mask = np.asarray(RESTYPE_ATOM37_MASK, dtype=np.float32)
  for idx in target_indices:
    fampnn_tok = AMINX_TO_FAMPNN_PERM[int(expected_tokens[idx])]
    mask[idx, non_bb] = restype_mask[fampnn_tok, non_bb]
  return mask


def execute_pack_residues_unit(
  payload: Mapping[str, Any],
  partial_path: Path,
) -> dict[str, Any]:
  """Run FAMPNN ``sidechain_pack`` for one unit, verify invariants, and write Zarr at ``partial_path``."""
  from aminx.host.runner import sidechain_pack  # noqa: PLC0415
  from aminx.io.sink_provenance import resolve_aminx_version  # noqa: PLC0415

  refused = [key for key in _REFUSED_PAYLOAD_KEYS if key in payload]
  if refused:
    msg = f"pack_residues: payload keys {refused} are not inputs of this row kind."
    raise ValueError(msg)
  pack_model_family_for_checkpoint(str(payload["checkpoint_id"]))
  _validate_hyperparameter_values(
    num_samples=payload["num_samples"],
    num_scn_steps=payload["num_scn_steps"],
    step_scale=payload["step_scale"],
    s_churn=payload["s_churn"],
    random_seed=payload["random_seed"],
  )
  raw_inputs = payload.get("inputs")
  if not isinstance(raw_inputs, list | tuple) or len(raw_inputs) != 1:
    msg = f"pack_residues: expected single-structure inputs list, got {raw_inputs!r}."
    raise ValueError(msg)
  struct_path = str(raw_inputs[0])
  if _sha256(struct_path) != payload["structure_sha256"]:
    msg = (
      f"pack_residues: {struct_path} no longer matches the sha256 the row was planned with; "
      "re-plan the manifest rather than pack a changed structure under this row."
    )
    raise ValueError(msg)
  local_ckpt = payload.get("model_local_path")
  expected_local_sha = payload.get("model_local_path_sha256")
  if (
    local_ckpt is not None
    and expected_local_sha is not None
    and _sha256(str(local_ckpt)) != expected_local_sha
  ):
    msg = (
      f"pack_residues: {local_ckpt} no longer matches model_local_path_sha256; "
      "re-plan the manifest rather than pack with changed weights under this row."
    )
    raise ValueError(msg)

  resolved = resolve_pack_targets(struct_path, payload["mutations"])
  spec = packing_spec_for_unit(payload, resolved=resolved)
  result = sidechain_pack(spec)

  structs = result.get("structures", {})
  if len(structs) != 1 or "0" not in structs:
    msg = f"pack_residues: expected single structure result from sidechain_pack, got keys {list(structs)}."
    raise RuntimeError(msg)
  arrays = structs["0"]["arrays"]
  sequences = np.asarray(arrays["sequences"], dtype=np.int32)
  packed_xyz = np.asarray(arrays["packed_atom37_xyz"], dtype=np.float32)
  psce = np.asarray(arrays["psce"], dtype=np.float32)

  struct = resolved["struct"]
  length = int(resolved["length"])
  num_samples = int(payload["num_samples"])
  target_indices: list[int] = list(resolved["target_indices"])
  non_target_indices: list[int] = list(resolved["non_target_indices"])
  expected_tokens: list[int] = list(resolved["fixed_tokens"])

  if sequences.shape != (num_samples, length) or packed_xyz.shape != (num_samples, length, 37, 3):
    msg = (
      f"pack_residues: unexpected shapes sequences={sequences.shape}, "
      f"packed_atom37_xyz={packed_xyz.shape} for (S={num_samples}, L={length})."
    )
    raise RuntimeError(msg)

  _verify_packed_invariants(
    packed_xyz=packed_xyz,
    sequences=sequences,
    struct=struct,
    expected_tokens=expected_tokens,
    target_indices=target_indices,
    non_target_indices=non_target_indices,
    num_samples=num_samples,
  )
  updated_mask = _updated_atom37_mask(
    struct,
    expected_tokens=expected_tokens,
    target_indices=target_indices,
  )
  packed_mask = np.zeros((length,), dtype=np.int8)
  packed_mask[target_indices] = 1

  store_attrs: dict[str, Any] = {
    "schema_version": PACK_RESIDUES_SCHEMA_VERSION,
    "task": PACK_RESIDUES_TASK,
    "inputs": list(payload["inputs"]),
    "structure_sha256": str(payload["structure_sha256"]),
    "checkpoint_id": str(payload["checkpoint_id"]),
    "model_family": "fampnn",
    "mutations": dict(resolved["mutations"]),
    "target_indices": target_indices,
    "non_target_indices": non_target_indices,
    "fixed_pos_scn": str(resolved["fixed_pos_scn"]),
    "chain_id_mapping": {str(k): int(v) for k, v in struct.chain_id_mapping.items()},
    "num_samples": num_samples,
    "num_scn_steps": int(payload["num_scn_steps"]),
    "step_scale": float(payload["step_scale"]),
    "s_churn": float(payload["s_churn"]),
    "random_seed": int(payload["random_seed"]),
    "aminx_version": resolve_aminx_version() or "unknown",
  }
  write_pack_residues_store(
    partial_path,
    packed_atom37_xyz=packed_xyz,
    atom37_mask=updated_mask,
    sequences=sequences,
    psce=psce,
    residue_index=np.asarray(struct.residue_index, dtype=np.int32),
    chain_index=np.asarray(struct.chain_index, dtype=np.int32),
    packed_mask=packed_mask,
    attrs=store_attrs,
  )
  return {
    "status": "completed",
    "packed_atom37_xyz_shape": list(packed_xyz.shape),
    "num_samples": num_samples,
    "target_indices": target_indices,
    "packed_atom37_xyz": packed_xyz,
    "atom37_mask": updated_mask,
    "sequences": sequences,
    "psce": psce,
  }


def write_pack_residues_store(
  path: Path,
  *,
  packed_atom37_xyz: np.ndarray,
  atom37_mask: np.ndarray,
  sequences: np.ndarray,
  psce: np.ndarray,
  residue_index: np.ndarray,
  chain_index: np.ndarray,
  packed_mask: np.ndarray,
  attrs: Mapping[str, Any],
) -> None:
  """Write a ``pack_residues`` unit store in Zarr v3 layout."""
  import zarr  # noqa: PLC0415

  group = zarr.open_group(str(path), mode="w", zarr_format=3)
  group.attrs.update(dict(attrs))
  arrays = (
    ("packed_atom37_xyz", packed_atom37_xyz),
    ("atom37_mask", atom37_mask),
    ("sequences", sequences),
    ("psce", psce),
    ("residue_index", residue_index),
    ("chain_index", chain_index),
    ("packed_mask", packed_mask),
  )
  for name, data in arrays:
    group.create_array(name, data=data)


def read_pack_residues_store(path: str | Path) -> dict[str, Any]:
  """Read a ``pack_residues`` Zarr store and its root metadata."""
  import zarr  # noqa: PLC0415

  group = zarr.open_group(str(path), mode="r")
  keys = (
    "packed_atom37_xyz",
    "atom37_mask",
    "sequences",
    "psce",
    "residue_index",
    "chain_index",
    "packed_mask",
  )
  out: dict[str, Any] = {name: np.asarray(group[name][...]) for name in keys}
  out["attrs"] = dict(group.attrs)
  return out


def _packed_sample_protein(
  store: Mapping[str, Any],
  *,
  sample_index: int = 0,
) -> Protein:
  """Construct an Atom37 ``proxide.core.containers.Protein`` for one packed sample."""
  from proxide.core.containers import Protein  # noqa: PLC0415

  from aminx.families.fampnn.constants import AMINX_TO_FAMPNN_PERM  # noqa: PLC0415

  xyz_all = np.asarray(store["packed_atom37_xyz"], dtype=np.float32)
  num_samples = int(xyz_all.shape[0])
  if sample_index < 0 or sample_index >= num_samples:
    msg = f"pack_residues: sample_index={sample_index} out of range for num_samples={num_samples}."
    raise IndexError(msg)

  mask = np.asarray(store["atom37_mask"], dtype=np.float32)
  if mask.ndim == 3:
    mask = mask[sample_index]
  atom_mask = (mask > 0.0).astype(np.float32)

  seq = np.asarray(store["sequences"][sample_index], dtype=np.int32)
  perm = np.asarray(AMINX_TO_FAMPNN_PERM, dtype=np.int32)
  safe_seq = np.where((seq >= 0) & (seq < len(perm)), seq, len(perm) - 1)
  aatype = perm[safe_seq]

  residue_index = np.asarray(store["residue_index"], dtype=np.int32)
  raw_chain_idx = np.asarray(store["chain_index"], dtype=np.int32)

  attrs = store.get("attrs") or {}
  raw_map = attrs.get("chain_id_mapping") or {}
  inv_chain = {int(cid): str(letter) for letter, cid in raw_map.items()}
  unique_cids = sorted({int(c) for c in raw_chain_idx.tolist()})
  cid_to_pos = {cid: pos for pos, cid in enumerate(unique_cids)}
  chain_index = np.asarray([cid_to_pos[int(c)] for c in raw_chain_idx.tolist()], dtype=np.int32)
  chain_ids = [inv_chain.get(cid, chr(ord("A") + (cid % 26))) for cid in unique_cids]

  return Protein(
    coordinates=xyz_all[sample_index],
    aatype=aatype,
    residue_index=residue_index,
    chain_index=chain_index,
    atom_mask=atom_mask,
    chain_ids=chain_ids,
    format="Atom37",
  )


def packed_atom37_to_pdb_text(
  store: Mapping[str, Any],
  *,
  sample_index: int = 0,
) -> str:
  """Format one packed sample from a ``pack_residues`` store dict as PDB text via ``proxide``."""
  from proxide import write_pdb  # noqa: PLC0415

  protein = _packed_sample_protein(store, sample_index=sample_index)
  with tempfile.TemporaryDirectory() as tmpdir:
    tmp_pdb = Path(tmpdir) / "sample.pdb"
    write_pdb(
      protein,
      tmp_pdb,
      record_type="source",
      insertion_codes="write",
      provenance="none",
    )
    return tmp_pdb.read_text(encoding="utf-8")


def export_packed_sample_mmcif(
  store_path: str | Path,
  output_mmcif_path: str | Path,
  *,
  sample_index: int = 0,
) -> Path:
  """Read a ``pack_residues`` Zarr store and write sample ``sample_index`` to an mmCIF file."""
  from proxide import write_mmcif  # noqa: PLC0415

  store = read_pack_residues_store(store_path)
  protein = _packed_sample_protein(store, sample_index=sample_index)
  out_path = Path(output_mmcif_path)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  write_mmcif(
    protein,
    out_path,
    record_type="source",
    insertion_codes="write",
    provenance="none",
  )
  return out_path


def export_packed_sample_pdb(
  store_path: str | Path,
  output_pdb_path: str | Path,
  *,
  sample_index: int = 0,
  fallback_mmcif: bool = False,
) -> Path:
  """Read a ``pack_residues`` Zarr store and write sample ``sample_index`` to a PDB (or mmCIF) file."""
  from proxide import write_mmcif, write_pdb  # noqa: PLC0415

  store = read_pack_residues_store(store_path)
  protein = _packed_sample_protein(store, sample_index=sample_index)
  out_path = Path(output_pdb_path)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  if out_path.suffix.lower() in {".cif", ".mmcif"}:
    write_mmcif(
      protein,
      out_path,
      record_type="source",
      insertion_codes="write",
      provenance="none",
    )
    return out_path
  try:
    write_pdb(
      protein,
      out_path,
      record_type="source",
      insertion_codes="write",
      provenance="none",
    )
  except ValueError:
    if not fallback_mmcif:
      raise
    cif_path = out_path.with_suffix(".cif")
    write_mmcif(
      protein,
      cif_path,
      record_type="source",
      insertion_codes="write",
      provenance="none",
    )
    return cif_path
  return out_path
