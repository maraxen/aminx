"""Planner and worker entrypoints for scheduler-agnostic campaign manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import uuid
from collections.abc import Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, fields, replace
from functools import lru_cache
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from xtrax import jax_cache
from xtrax.profiling import count_backend_compiles
from xtrax.run import (
  canonical_json_bytes,
  fsync_directory,
  fsync_file,
  fsync_tree,
  zarr_content_digest,
)

# campaign manifest functions are implemented in this module (see build_manifest_row et al.)
from aminx.host._sampling_grid_lineage import _SEED_HASH_SCHEMA_PIN, _SEED_SCOPE_SCHEMA_PIN
from aminx.host.design_options import unhonoured_options
from aminx.host.family_driver import FAMILY_DRIVERS, refuse_driver_family
from aminx.host.plan import HoistedTopologyExecutor  # noqa: TID251
from aminx.host.runner import _family_driver_for, sample, score
from aminx.host.schema_versions import GRID_SCHEMA_VERSION, SAMPLING_SCHEMA_VERSION
from aminx.host.spec_partition import CAMPAIGN_OWNED_KEYS, campaign_sampling_spec_payload
from aminx.io.altloc import ALTLOC_MODES, altloc_leaves_unchanged
from aminx.io.campaign_sink import UnifiedCampaignSink
from aminx.io.residue_numbering import (
  RESIDUE_NUMBERINGS,
  numbering_leaves_unchanged,
  resolve_residue_numbering,
)
from aminx.io.residue_reading import RESIDUE_READINGS
from aminx.io.sink_provenance import resolve_aminx_version
from aminx.io.weights import REVISION_ENV, WEIGHTS_DIR_ENV, family_checkpoints, weight_provenance
from aminx.run.spec import mpnn_temperatures
from aminx.run.spec_json import _coerce_field_value, migrate_removed_spec_keys
from aminx.run.specs import SamplingSpecification, ScoringSpecification
from aminx.runtime import configure_multiprocessing
from aminx.sampling.multistate_poe import sample_multistate_poe_campaign_row
from aminx.utils.compile_telemetry import jax_compilation_cache_setting

if TYPE_CHECKING:
  from aminx.types.host_protocols import DistributedLockBackend

logger = logging.getLogger(__name__)

LOCK_SCHEMA_VERSION = "campaign_lock_v1"
DONE_MARKER_SCHEMA_VERSION = "campaign_done_marker_v3"
LEGACY_DONE_MARKER_SCHEMA_VERSION = "campaign_done_marker_v2"
ADOPT_LEGACY_REPORT_SCHEMA_VERSION = "campaign_adopt_legacy_report_v1"
# Bump BY HAND when a change moves the sampled numbers for a given spec and seed (e.g. a decode or key-derivation
# change). It is part of every unit's input hash, so a bump invalidates stamps written before it instead of letting a
# resumed campaign mix outputs from two numerics (aminx #2421).
# S8 length bucketing changes seeded sample outputs, so stamps from epoch 1 are not reused.
# Epoch 3 (#3510, 0.5.5): LigandMPNN ligand atom-axis padding and score_conditionals N padding change
# outputs by float reassociation, so a campaign resumed across 0.5.4 -> 0.5.5 recomputes.
# Epoch 4 (#3501): plan_axis_strategy enables size_unsized_tiles=True on legacy callers, changing
# float reduction order for over-budget axes, so resumed campaigns recompute rather than mix epochs.
# Epoch 5 (#3288, #3121, #3240, #3242, #3243): Caliby Potts sampling switches from the 1-sweep
# placeholder to 500-sweep DLMC/Chromatic sampling with exact -inf X masking, chained PRNG fold_in
# keys, all-conformer Gaussian noising, and 50-step Euler Atom37 sidechain packing.
# Epoch 7: ``altloc`` is honoured. (6 also stamped an intermediate state with other multi-state
# numerics, so it is not used.) Before, the run path kept the last position of every atom with
# alternate locations while the spec said "first", so no earlier stamp may stand for "first".
# The same epoch covers the multi-state fixes: a ``state_position_map`` that renumbers or drops a
# residue reaches each state's decoder, means skip states that lack a position, the score and integer ties use the
# reference order, bucket padding no longer joins padded positions to a tie group, and fused
# sampling honours ``wave`` and ``decoding_order_fn``.
# Epoch 8: residues that share a number through insertion codes get positions of their own
# (``residue_numbering``), so the same settings give other features for such files.
# Epoch 9: family drivers number designs from ``sample_start``, so a later chunk no longer repeats
# the first, and a given Caliby ``temperature`` of 0.1 is used.
# Epoch 10: ThermoMPNN reads residue letters from a structure file in the model's order; stamps of
# its rows from earlier epochs hold the values of another sequence. It also applies ``altloc`` now.
SAMPLING_NUMERICS_EPOCH = 10
_MAX_HASHED_DIR_FILES = 5000
MANIFEST_ROW_SCHEMA_VERSION = "campaign_manifest_row_v1"
MANIFEST_SCHEMA_VERSION = "campaign_manifest_v1"
DEFAULT_LOCK_LEASE_SECONDS = 1800
DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 60
GateCellKey = tuple[str, str, str, tuple[str, ...], tuple[str, ...], bool, bool]
ScaleStageResult = dict[str, Any]


@dataclass(frozen=True)
class BackendArmSpec:
  """Specification for a single backend arm in a multi-backend campaign.

  Attributes
  ----------
  arm_id : str
    Unique identifier for this arm within a campaign (e.g. ``"soluble"``, ``"caliby"``).
  model_family : str
    Host model family (e.g. ``"mpnn"``, ``"ligandmpnn"``, ``"potts"``, ``"protdiff"``,
    ``"caliby"``, ``"fampnn"``, ``"thermompnn"``).
  checkpoint_id : str
    Canonical checkpoint identifier.
  model_weights : str | None
    Vanilla MPNN weight family when ``model_family in ("mpnn", "ligandmpnn")``.
  model_version : str | None
    Vanilla MPNN weight version when ``model_family in ("mpnn", "ligandmpnn")``.
  family_options : Mapping[str, Any]
    Optional family-specific option overrides serialized into the manifest row.
  """

  arm_id: str
  model_family: str
  checkpoint_id: str
  model_weights: str | None = None
  model_version: str | None = None
  family_options: Mapping[str, Any] = field(default_factory=dict)


_VANILLA_ARM_DEFAULTS: dict[str, tuple[str, str, str, str]] = {
  "original": ("proteinmpnn", "proteinmpnn_v_48_020", "original", "v_48_020"),
  "proteinmpnn": ("proteinmpnn", "proteinmpnn_v_48_020", "original", "v_48_020"),
  "soluble": ("proteinmpnn", "solublempnn_v_48_020", "soluble", "v_48_020"),
  "solublempnn": ("proteinmpnn", "solublempnn_v_48_020", "soluble", "v_48_020"),
  "abmpnn": ("proteinmpnn", "abmpnn_v_48_020", "abmpnn", "v_48_020"),
  "hyper": ("proteinmpnn", "hypermpnn_v_48_020", "hypermpnn", "v_48_020"),
  "hypermpnn": ("proteinmpnn", "hypermpnn_v_48_020", "hypermpnn", "v_48_020"),
  "cyclic": ("proteinmpnn", "cyclicmpnn_v_48_010", "cyclicmpnn", "v_48_010"),
  "cyclicmpnn": ("proteinmpnn", "cyclicmpnn_v_48_010", "cyclicmpnn", "v_48_010"),
  "antibmpnn": ("proteinmpnn", "antibmpnn_v_48_000", "antibmpnn", "v_48_000"),
  "ca": ("proteinmpnn", "ca_v_48_020", "ca", "v_48_020"),
  "campnn": ("proteinmpnn", "ca_v_48_020", "ca", "v_48_020"),
  "mem": ("membrane", "global_label_membrane_mpnn_v_48_020", "membrane", "v_48_020"),
  "membrane": ("membrane", "global_label_membrane_mpnn_v_48_020", "membrane", "v_48_020"),
  "global_label_membrane_mpnn": (
    "membrane",
    "global_label_membrane_mpnn_v_48_020",
    "membrane",
    "v_48_020",
  ),
  "ligand": ("ligandmpnn", "ligandmpnn_v_32_010_25", "ligand", "v_32_010_25"),
  "ligandmpnn": ("ligandmpnn", "ligandmpnn_v_32_010_25", "ligand", "v_32_010_25"),
  "sidechain": ("ligandmpnn", "ligandmpnn_sc_v_32_002_16", "sc", "v_32_002_16"),
}

_DRIVER_FAMILY_DEFAULTS: dict[str, tuple[str, str]] = {
  "potts": ("pottsmpnn", "pottsmpnn_vanilla_20"),
  "pottsmpnn": ("pottsmpnn", "pottsmpnn_vanilla_20"),
  "protonpotts": ("protonpottsmpnn", "protonpottsmpnn_v6_30"),
  "protonpottsmpnn": ("protonpottsmpnn", "protonpottsmpnn_v6_30"),
  "protdiff": ("lasermpnn", "lasermpnn_nothing_heldout"),
  "lasermpnn": ("lasermpnn", "lasermpnn_nothing_heldout"),
  "caliby": ("caliby", "caliby"),
  "soluble_caliby": ("caliby", "soluble_caliby"),
  "fampnn": ("fampnn", "fampnn_0_3"),
  "fampnn_0_0": ("fampnn", "fampnn_0_0"),
  "fampnn_0_3": ("fampnn", "fampnn_0_3"),
  "fampnn_0_3_cath": ("fampnn", "fampnn_0_3_cath"),
  "thermompnn": ("thermompnn", "thermo_mpnn_v1_default"),
  "thermo_mpnn_v1_default": ("thermompnn", "thermo_mpnn_v1_default"),
  "thermo_mpnn_v2_ensemble": ("thermompnn", "thermo_mpnn_v2_ensemble"),
  "thermo_mpnn_d_ensemble": ("thermompnn", "thermo_mpnn_d_ensemble"),
}


def normalize_backend_arm(spec_or_id: str | BackendArmSpec) -> BackendArmSpec:
  """Resolve a backend arm shorthand string or ``BackendArmSpec`` into a canonical ``BackendArmSpec``.

  Parameters
  ----------
  spec_or_id : str | BackendArmSpec
    Shorthand arm/checkpoint string or explicit ``BackendArmSpec``.

  Returns
  -------
  BackendArmSpec
    Normalized ``BackendArmSpec`` instance.
  """
  if isinstance(spec_or_id, BackendArmSpec):
    if not spec_or_id.arm_id or not spec_or_id.checkpoint_id:
      msg = "BackendArmSpec requires non-empty arm_id and checkpoint_id."
      raise ValueError(msg)
    return spec_or_id

  if not isinstance(spec_or_id, str) or not spec_or_id.strip():
    msg = (
      f"Backend arm identifier must be a non-empty string or BackendArmSpec, got {spec_or_id!r}."
    )
    raise ValueError(msg)

  key = spec_or_id.strip()
  if key in _VANILLA_ARM_DEFAULTS:
    fam, ckpt, mw, mv = _VANILLA_ARM_DEFAULTS[key]
    return BackendArmSpec(
      arm_id=key,
      model_family=fam,
      checkpoint_id=ckpt,
      model_weights=mw,
      model_version=mv,
    )

  if key in _DRIVER_FAMILY_DEFAULTS:
    fam, ckpt = _DRIVER_FAMILY_DEFAULTS[key]
    return BackendArmSpec(
      arm_id=key,
      model_family=fam,
      checkpoint_id=ckpt,
    )

  # Check family_checkpoints registry
  fam_table = family_checkpoints()
  if key in fam_table:
    entry = fam_table[key]
    return BackendArmSpec(
      arm_id=key,
      model_family=entry.family,
      checkpoint_id=key,
    )

  # Check packaged weight provenance
  try:
    wp = weight_provenance(key)
    fam = "ligandmpnn" if key.startswith("ligandmpnn") else "proteinmpnn"
    return BackendArmSpec(
      arm_id=key,
      model_family=fam,
      checkpoint_id=wp.filename.removesuffix(".zst").removesuffix(".eqx"),
    )
  except Exception as exc:
    msg = f"Unknown backend arm or checkpoint identifier: {key!r}"
    raise ValueError(msg) from exc


def build_manifest_row(
  spec: SamplingSpecification,
  *,
  campaign_id: str,
  job_index: int,
  chunk_id: int,
  sample_start: int,
  sample_count: int,
  fixed_policy: str,
  state_weight_profile: str,
  planner_version: str,
  dataset_fingerprint: str,
  environment_image: str,
  git_sha: str,
  config_hash: str,
  job_id: str,
  declared_state_weights: Sequence[float] | None = None,
  git_provenance_source: str = "unknown",
  backend_arm: BackendArmSpec | None = None,
) -> dict[str, Any]:
  """Build a deterministic manifest row with SHA256 hash.

  Parameters
  ----------
  spec : SamplingSpecification
    Parameter ``spec``.
  campaign_id : str
    Parameter ``campaign_id``.
  job_index : int
    Parameter ``job_index``.
  chunk_id : int
    Parameter ``chunk_id``.
  sample_start : int
    Parameter ``sample_start``.
  sample_count : int
    Parameter ``sample_count``.
  fixed_policy : str
    Parameter ``fixed_policy``.
  state_weight_profile : str
    Parameter ``state_weight_profile``.
  planner_version : str
    Parameter ``planner_version``.
  dataset_fingerprint : str
    Parameter ``dataset_fingerprint``.
  environment_image : str
    Parameter ``environment_image``.
  git_sha : str
    Parameter ``git_sha``.
  config_hash : str
    Parameter ``config_hash``.
  job_id : str
    Parameter ``job_id``.
  declared_state_weights : Sequence[float] | None
    Parameter ``declared_state_weights``.
  git_provenance_source : str
    Parameter ``git_provenance_source``.
  backend_arm : BackendArmSpec | None
    Parameter ``backend_arm``.

  Returns
  -------
  dict[str, Any]
    Result of ``build_manifest_row``.
  """
  if backend_arm is None:
    refuse_driver_family(spec, surface="campaign")
  temperature_list = list(mpnn_temperatures(spec.run_spec))
  backbone_noise_list = (
    list(spec.run_spec.sampling.backbone_noise) if spec.run_spec.sampling.backbone_noise else []
  )
  hash_payload = {
    "schema_version": MANIFEST_ROW_SCHEMA_VERSION,
    "campaign_id": campaign_id,
    "job_id": job_id,
    "chunk_id": int(chunk_id),
    "sample_start": int(sample_start),
    "sample_count": int(sample_count),
    "fixed_policy": fixed_policy,
    "state_weight_profile": state_weight_profile,
    "model_family": str(spec.model_family or ""),
    "ligand_conditioning": bool(spec.ligand_conditioning),
    "sidechain_conditioning": bool(spec.sidechain_conditioning),
    "multi_state_strategy": str(spec.multi_state_strategy or ""),
    "temperature": [str(float(t)) for t in temperature_list],
    "backbone_noise": [str(float(n)) for n in backbone_noise_list],
  }
  if getattr(spec, "gap_averaging", None) is not None:
    hash_payload["gap_averaging"] = spec.gap_averaging
  if getattr(spec, "residue_numbering", None) is not None:
    hash_payload["residue_numbering"] = spec.residue_numbering
  if getattr(spec, "tie_combination", None) is not None:
    hash_payload["tie_combination"] = spec.tie_combination
    if spec.tie_weights is not None:
      hash_payload["tie_weights"] = [str(float(w)) for w in spec.tie_weights]
  if declared_state_weights is not None:
    hash_payload["state_weights"] = [str(float(w)) for w in declared_state_weights]
  if backend_arm is not None:
    hash_payload["backend_arm_id"] = backend_arm.arm_id
    hash_payload["checkpoint_id"] = backend_arm.checkpoint_id
    if backend_arm.family_options:
      hash_payload["family_options"] = dict(backend_arm.family_options)
  seed_scope_key = getattr(spec, "seed_scope_key", None)
  if seed_scope_key is not None:
    hash_payload["seed_scope_key"] = seed_scope_key
  # Added only when not the default, so rows that leave it alone keep their identity. Two plans
  # that differ only in altloc must not share a row hash, and so an output path.
  altloc = getattr(spec, "altloc", "first")
  if altloc != "first":
    hash_payload["altloc"] = altloc
  reading = getattr(spec, "residue_reading", "unknown")
  if reading != "unknown":
    hash_payload["residue_reading"] = reading
  row_hash = hashlib.sha256(canonical_json_bytes(hash_payload)).hexdigest()
  return {
    "manifest_row_hash": row_hash,
    "job_id": job_id,
    "job_index": int(job_index),
    "chunk_id": int(chunk_id),
    "sample_start": int(sample_start),
    "sample_count": int(sample_count),
    "fixed_policy": fixed_policy,
    "state_weight_profile": state_weight_profile,
    "multi_state_strategy": str(spec.multi_state_strategy or ""),
    "temperature": temperature_list,
    "backbone_noise": backbone_noise_list,
    "ligand_conditioning": bool(spec.ligand_conditioning),
    "sidechain_conditioning": bool(spec.sidechain_conditioning),
    "checkpoint_id": spec.checkpoint_id,
    "planner_version": planner_version,
    "dataset_fingerprint": dataset_fingerprint,
    "environment_image": environment_image,
    "git_sha": git_sha,
    "git_provenance_source": git_provenance_source,
    "config_hash": config_hash,
    **(
      {
        "backend_arm_id": backend_arm.arm_id,
        "model_family": backend_arm.model_family,
        "checkpoint_id": backend_arm.checkpoint_id,
        "family_options": dict(backend_arm.family_options),
      }
      if backend_arm is not None
      else {}
    ),
  }


def load_manifest(manifest_path: str | Path) -> dict[str, Any]:
  """Load and validate a campaign manifest JSON file.

  Parameters
  ----------
  manifest_path : str | Path
    Parameter ``manifest_path``.

  Returns
  -------
  dict[str, Any]
    Result of ``load_manifest``.
  """
  path = Path(manifest_path)
  if not path.exists():
    msg = f"Manifest file not found: {path}"
    raise FileNotFoundError(msg)
  try:
    payload = json.loads(path.read_bytes().decode("utf-8"))
  except json.JSONDecodeError as exc:
    msg = f"Invalid JSON in manifest file {path}: {exc}"
    raise ValueError(msg) from exc
  except UnicodeDecodeError as exc:
    msg = f"Manifest file {path} is not valid UTF-8: {exc}"
    raise ValueError(msg) from exc
  if not isinstance(payload, dict):
    msg = f"Manifest payload must be a JSON object, got {type(payload).__name__}"
    raise TypeError(msg)
  if "rows" not in payload:
    msg = "Manifest payload must include 'rows' key"
    raise ValueError(msg)
  rows = payload["rows"]
  if not isinstance(rows, list):
    msg = f"Manifest 'rows' must be a list, got {type(rows).__name__}"
    raise TypeError(msg)
  for idx, row in enumerate(rows):
    if not isinstance(row, dict):
      msg = f"Manifest row {idx} must be a JSON object, got {type(row).__name__}"
      raise TypeError(msg)
  return payload


def _default_campaign_max_length() -> int:
  return int(next(f.default for f in fields(SamplingSpecification) if f.name == "max_length"))


class _CampaignOutputError(ValueError):
  """Invalid campaign output-structure options (mode / logits flags / memory budget)."""


class _OmitAaError(ValueError):
  """Invalid ``--omit-aa`` / ``--omit-aa-per-position`` value, or one the family cannot honour."""


_CAMPAIGN_OUTPUT_MODES = frozenset({"sequences", "sequences_and_logits"})
_OMIT_AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"


def _validate_max_length(max_length: int | None) -> int | None:
  if max_length is not None and (
    isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0
  ):
    msg = f"--max-length must be a positive integer (> 0), got {max_length!r}."
    raise ValueError(msg)
  return max_length


def _resolve_campaign_output_settings(
  base_spec: SamplingSpecification,
  *,
  campaign_output_mode: str | None = None,
  return_logits: bool | None = None,
  allow_logits_in_campaign: bool | None = None,
  logits_memory_budget_mb: int | None = None,
) -> tuple[bool, bool, int | None]:
  """Resolve campaign output-structure settings into ``(return_logits, allow_logits, budget_mb)``.

  Default mode (``"sequences"`` or unset) keeps ``return_logits=False`` so existing campaign
  unit input hashes stay unchanged.
  """
  mode: str | None = None
  if campaign_output_mode is not None:
    mode = str(campaign_output_mode).strip()
    if mode not in _CAMPAIGN_OUTPUT_MODES:
      choices = ", ".join(sorted(_CAMPAIGN_OUTPUT_MODES))
      msg = f"campaign_output_mode must be one of {{{choices}}}, got {campaign_output_mode!r}."
      raise _CampaignOutputError(msg)

  effective_budget = (
    logits_memory_budget_mb
    if logits_memory_budget_mb is not None
    else base_spec.logits_memory_budget_mb
  )
  if effective_budget is not None and (
    isinstance(effective_budget, bool)
    or not isinstance(effective_budget, int)
    or effective_budget <= 0
  ):
    msg = f"--logits-memory-budget-mb must be a positive integer (> 0), got {effective_budget!r}."
    raise _CampaignOutputError(msg)

  if mode == "sequences_and_logits":
    if return_logits is False:
      msg = (
        "Conflicting options: campaign_output_mode='sequences_and_logits' cannot be "
        "combined with return_logits=False."
      )
      raise _CampaignOutputError(msg)
    if allow_logits_in_campaign is False:
      msg = (
        "Conflicting options: campaign_output_mode='sequences_and_logits' cannot be "
        "combined with allow_logits_in_campaign=False."
      )
      raise _CampaignOutputError(msg)
    if effective_budget is None:
      msg = (
        "campaign_output_mode='sequences_and_logits' requires --logits-memory-budget-mb (> 0) "
        "to bound per-unit logit memory."
      )
      raise _CampaignOutputError(msg)
    return True, True, int(effective_budget)

  if return_logits is True:
    if mode == "sequences":
      msg = (
        "Conflicting options: campaign_output_mode='sequences' cannot be combined with "
        "return_logits=True; use --campaign-output-mode sequences_and_logits."
      )
      raise _CampaignOutputError(msg)
    eff_allow = (
      allow_logits_in_campaign
      if allow_logits_in_campaign is not None
      else base_spec.allow_logits_in_campaign
    )
    if not eff_allow:
      msg = (
        "return_logits=True in a campaign requires allow_logits_in_campaign=True "
        "(or --campaign-output-mode sequences_and_logits) and --logits-memory-budget-mb (> 0)."
      )
      raise _CampaignOutputError(msg)
    if effective_budget is None:
      msg = (
        "return_logits=True in a campaign requires --logits-memory-budget-mb (> 0) "
        "to be explicitly set."
      )
      raise _CampaignOutputError(msg)
    return True, True, int(effective_budget)

  # Default (mode unset or "sequences", or return_logits=False): logits stay OFF, exactly as
  # before this surface existed, so existing unit input hashes do not move.
  eff_allow = (
    bool(allow_logits_in_campaign)
    if allow_logits_in_campaign is not None
    else base_spec.allow_logits_in_campaign
  )
  return False, eff_allow, (int(effective_budget) if effective_budget is not None else None)


def _canonical_omit_letters(tokens: Sequence[str], *, flag: str, where: str = "") -> str:
  """Sorted, deduplicated, uppercase MPNN letters from ``tokens`` (``CM`` == ``MC`` == ``C,M``).

  Sorting makes the stored value, and therefore the manifest row's unit input hash, independent
  of the order the letters were typed in.
  """
  letters: set[str] = set()
  for token in tokens:
    for piece in re.split(r"[\s,]+", str(token).strip()):
      for ch in piece:
        upper = ch.upper()
        if upper not in _OMIT_AA_ALPHABET:
          msg = (
            f"{flag}{where} contains invalid amino acid letter {ch!r}; "
            f"expected letters from {_OMIT_AA_ALPHABET!r}."
          )
          raise _OmitAaError(msg)
        letters.add(upper)
  if not letters:
    msg = (
      f"{flag}{where} cannot be empty; provide amino acid letters from {_OMIT_AA_ALPHABET!r} "
      "(e.g. --omit-aa CM or --omit-aa C --omit-aa M)."
    )
    raise _OmitAaError(msg)
  return "".join(sorted(letters))


def _parse_omit_aa(values: Sequence[str] | str | None) -> tuple[str, ...]:
  """Parse global ``--omit-aa`` tokens into canonical (sorted, unique) single uppercase letters."""
  if values is None:
    return ()
  raw_items = [values] if isinstance(values, str) else list(values)
  if not raw_items:
    return ()
  return tuple(_canonical_omit_letters(raw_items, flag="--omit-aa"))


def _normalize_omit_aa_per_position(mapping: Mapping[Any, Any]) -> dict[int, str]:
  """Validate and canonicalize a ``{position: letters}`` omit mapping (sorted positions/letters)."""
  flag = "--omit-aa-per-position"
  normalized: dict[int, str] = {}
  sources: dict[int, Any] = {}
  for raw_pos, raw_letters in mapping.items():
    bad_index = f"{flag} residue index must be a non-negative integer, got {raw_pos!r}."
    if isinstance(raw_pos, bool):
      raise _OmitAaError(bad_index)
    try:
      pos = int(raw_pos) if isinstance(raw_pos, int) else int(str(raw_pos).strip())
    except (TypeError, ValueError) as exc:
      raise _OmitAaError(bad_index) from exc
    if pos < 0:
      msg = f"{flag} residue index must be >= 0, got {raw_pos!r}."
      raise _OmitAaError(msg)
    if pos in normalized:
      msg = (
        f"{flag} gives residue index {pos} twice ({sources[pos]!r} and {raw_pos!r}); "
        "list each residue once and put all its letters in one value."
      )
      raise _OmitAaError(msg)
    if isinstance(raw_letters, str):
      raw_tokens = [raw_letters]
    elif isinstance(raw_letters, list | tuple) and all(isinstance(x, str) for x in raw_letters):
      raw_tokens = list(raw_letters)
    else:
      msg = (
        f"{flag} value for index {pos} must be a string of amino acid letters "
        f"(or list of letters), got {raw_letters!r}."
      )
      raise _OmitAaError(msg)
    normalized[pos] = _canonical_omit_letters(raw_tokens, flag=flag, where=f" at index {pos}")
    sources[pos] = raw_pos
  return dict(sorted(normalized.items()))


def _load_omit_json(text: str, *, origin: str) -> Any:  # noqa: ANN401 -- arbitrary JSON value
  try:
    return json.loads(text)
  except json.JSONDecodeError as exc:
    msg = f"--omit-aa-per-position {origin} is not valid JSON: {exc}"
    raise _OmitAaError(msg) from exc


def _parse_omit_aa_per_position(
  raw: str | Path | Mapping[Any, Any] | None,
) -> dict[int, str] | None:
  """Parse ``--omit-aa-per-position`` from a JSON string, path to a JSON file, or mapping."""
  if raw is None:
    return None
  if isinstance(raw, Mapping):
    return _normalize_omit_aa_per_position(raw)
  usage = 'pass a JSON object string (e.g. \'{"0": "CP"}\') or the path to a JSON file'
  if isinstance(raw, Path) or (
    isinstance(raw, str) and raw.strip() and not raw.strip().startswith("{")
  ):
    candidate = raw if isinstance(raw, Path) else Path(raw.strip())
    if candidate.is_file():
      parsed = _load_omit_json(candidate.read_text(encoding="utf-8"), origin=f"file {candidate}")
    elif isinstance(raw, Path):
      msg = f"--omit-aa-per-position file not found: {raw}"
      raise _OmitAaError(msg)
    else:
      try:
        parsed = json.loads(raw.strip())
      except json.JSONDecodeError as exc:
        msg = (
          f"--omit-aa-per-position must be a JSON object string or the path to an existing JSON "
          f"file; could not load {raw!r}."
        )
        raise _OmitAaError(msg) from exc
  else:
    stripped = str(raw).strip()
    if not stripped:
      msg = f"--omit-aa-per-position cannot be empty; {usage}."
      raise _OmitAaError(msg)
    parsed = _load_omit_json(stripped, origin="value")
  if not isinstance(parsed, dict):
    msg = (
      "--omit-aa-per-position must decode to a JSON object mapping integer residue indices "
      f"to amino acid letters, got {type(parsed).__name__}."
    )
    raise _OmitAaError(msg)
  return _normalize_omit_aa_per_position(parsed)


# Families whose sampler ignores ``omit_aa_per_position``. Empty now that Potts-MPNN and
# ProtonPotts honour ``omit_aa_per_position`` (#3819); kept so any future family can fail closed.
_OMIT_PER_POSITION_UNSUPPORTED_FAMILIES: frozenset[str] = frozenset()


def _refuse_unsupported_omit_per_position(
  model_family: str | None,
  omit_aa_per_position: Mapping[int, str] | None,
) -> None:
  """Fail closed when ``omit_aa_per_position`` is set for a family that would ignore it."""
  if omit_aa_per_position and model_family in _OMIT_PER_POSITION_UNSUPPORTED_FAMILIES:
    msg = (
      f"--omit-aa-per-position is not yet supported for model_family={model_family!r} "
      "(Potts-MPNN / ProtonPotts sampling would silently ignore it; tracked in #3819). "
      "Use the global --omit-aa, or a different family."
    )
    raise _OmitAaError(msg)


def _validate_sampling_spec_lengths(
  spec_payload: Mapping[str, Any],
  *,
  row_hash: str,
) -> None:
  """Validate per-position array lengths against ``max_length`` in a sampling_spec."""
  if "max_length" not in spec_payload:
    return
  raw_max_length = spec_payload.get("max_length")
  if raw_max_length is None:
    return
  if isinstance(raw_max_length, bool) or not isinstance(raw_max_length, int) or raw_max_length <= 0:
    msg = (
      f"Row {row_hash} has invalid sampling_spec.max_length={raw_max_length!r}; "
      f"max_length must be a positive integer (> 0)."
    )
    raise ValueError(msg)
  max_length = int(raw_max_length)

  from aminx.run.batch_mapping import MappedBy  # noqa: PLC0415

  for field_name, expected_ndim in (
    ("fixed_mask", 1),
    ("fixed_tokens", 1),
    ("tie_group_map", 1),
    ("tie_weights", 1),
    ("bias", 2),
  ):
    value = spec_payload.get(field_name)
    if value is None or isinstance(value, (MappedBy, Mapping)):
      continue
    arr = np.asarray(value)
    if arr.ndim != expected_ndim:
      msg = (
        f"Row {row_hash} sampling_spec.{field_name} has shape {arr.shape}; "
        f"expected {expected_ndim}-D array with leading length {max_length} matching "
        f"max_length={max_length}."
      )
      raise ValueError(msg)
    if arr.shape[0] != max_length:
      msg = (
        f"Row {row_hash} sampling_spec.{field_name} has length {arr.shape[0]} "
        f"(shape {arr.shape}), which does not match sampling_spec.max_length={max_length}."
      )
      raise ValueError(msg)


def _validate_sampling_spec_logits(spec_payload: Mapping[str, Any], *, row_hash: str) -> None:
  """A row that stores logits must opt in and carry a positive memory budget (#2136)."""
  if not bool(spec_payload.get("return_logits")):
    return
  if not bool(spec_payload.get("allow_logits_in_campaign")):
    msg = (
      f"Row {row_hash} sets sampling_spec.return_logits=True without allow_logits_in_campaign=True."
    )
    raise ValueError(msg)
  budget = spec_payload.get("logits_memory_budget_mb")
  if budget is None or isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
    msg = (
      f"Row {row_hash} sets sampling_spec.return_logits=True with invalid "
      f"logits_memory_budget_mb={budget!r}; must be a positive integer (> 0)."
    )
    raise ValueError(msg)


def validate_manifest_rows(rows: list[dict[str, Any]]) -> None:
  """Validate manifest rows for uniqueness and required fields.

  Parameters
  ----------
  rows : list[dict[str, Any]]
    Parameter ``rows``.

  Returns
  -------
  None
    Result of ``validate_manifest_rows``.
  """
  hashes_seen: set[str] = set()
  for idx, row in enumerate(rows):
    if not isinstance(row, dict):  # pragma: no cover - guarded by load_manifest
      msg = f"Row {idx} is not a dict"
      raise TypeError(msg)
    row_hash = row.get("manifest_row_hash")
    if not row_hash:
      msg = f"Row {idx} missing or empty manifest_row_hash"
      raise ValueError(msg)
    row_hash_str = str(row_hash)
    if row_hash_str in hashes_seen:
      msg = f"Duplicate manifest_row_hash: {row_hash_str!r}"
      raise ValueError(msg)
    hashes_seen.add(row_hash_str)
  for row in rows:
    row_hash = str(row.get("manifest_row_hash", "unknown"))
    checkpoint_id = row.get("checkpoint_id")
    # Guard against None and against "None" (the string produced when spec.checkpoint_id=None
    # is stored via str() serialization in a caller that doesn't validate upstream).
    if (
      checkpoint_id is None
      or not str(checkpoint_id).strip()
      or str(checkpoint_id).strip() == "None"
    ):
      msg = f"Row {row_hash} has empty or missing checkpoint_id"
      raise ValueError(msg)
    fixed_policy = row.get("fixed_policy")
    if fixed_policy is None or not str(fixed_policy).strip():
      msg = f"Row {row_hash} has empty or missing fixed_policy"
      raise ValueError(msg)
    state_weight_profile = row.get("state_weight_profile")
    if state_weight_profile is None or not str(state_weight_profile).strip():
      msg = f"Row {row_hash} has empty or missing state_weight_profile"
      raise ValueError(msg)
    if _row_task(row) is not None:
      unit_payload = _row_unit_payload(row)
      if not isinstance(unit_payload, dict) or not unit_payload.get("output_h5_path"):
        msg = (
          f"Row {row_hash} (task={row.get('task')!r}) must carry a unit_spec with output_h5_path."
        )
        raise ValueError(msg)
      if str(fixed_policy).strip() != _NO_ARM:
        msg = f"Row {row_hash} (task={row.get('task')!r}) fixes nothing; its fixed_policy must be {_NO_ARM!r}."
        raise ValueError(msg)
      if unit_payload.get("task") != row.get("task"):
        # compute_unit_input_hash keys the task-file hashing on the PAYLOAD's task.
        msg = (
          f"Row {row_hash}: task {row.get('task')!r} but unit_spec task {unit_payload.get('task')!r}; "
          "they must agree or the unit's file bytes would not enter its input hash."
        )
        raise ValueError(msg)
      continue
    # A row that names an arm must CARRY that arm's mask. Checks the row against itself --
    # unlike the deleted `required_fixed_policies` arm, which checked the planner's output
    # against the planner's own input and therefore could never fail.
    spec_payload = row.get("sampling_spec") or {}
    if str(fixed_policy).strip() != _NO_ARM:
      arm_mask = spec_payload.get("fixed_mask")
      if arm_mask is None or not np.any(np.asarray(arm_mask)):
        msg = (
          f"Row {row_hash} declares fixed_policy={fixed_policy!r} but its sampling_spec "
          f"carries no fixed_mask with any set position. The worker reconstructs its spec "
          f"from sampling_spec alone, so this row would design every residue while claiming "
          f"otherwise -- the exact failure that voided an 882-bead library. Use "
          f"fixed_policy={_NO_ARM!r} if nothing should be fixed."
        )
        raise ValueError(msg)
    if isinstance(spec_payload, Mapping):
      _validate_sampling_spec_lengths(spec_payload, row_hash=row_hash)
      _validate_sampling_spec_logits(spec_payload, row_hash=row_hash)


def write_manifest(
  manifest_path: str | Path,
  rows: list[dict[str, Any]],
  *,
  metadata: dict[str, Any] | None = None,
) -> Path:
  """Write campaign manifest JSON atomically with indented formatting.

  Parameters
  ----------
  manifest_path : str | Path
    Parameter ``manifest_path``.
  rows : list[dict[str, Any]]
    Parameter ``rows``.
  metadata : dict[str, Any] | None
    Parameter ``metadata``.

  Returns
  -------
  Path
    Result of ``write_manifest``.
  """
  path = Path(manifest_path).resolve()
  path.parent.mkdir(parents=True, exist_ok=True)
  payload: dict[str, Any] = {"schema_version": MANIFEST_SCHEMA_VERSION}
  if metadata is not None:
    payload["metadata"] = metadata
  payload["rows"] = rows
  raw = json.dumps(
    payload,
    indent=2,
    sort_keys=True,
    ensure_ascii=False,
    allow_nan=False,
  ).encode("utf-8")
  tmp_path = path.with_name(f"{path.name}.tmp.{uuid.uuid4().hex}")
  tmp_path.write_bytes(raw)
  fsync_file(tmp_path)
  tmp_path.replace(path)
  fsync_directory(path.parent)
  return path


@dataclass
class ManifestGateState:
  """Gate-relevant status collected from a campaign manifest."""

  manifest_path: Path
  total_rows: int
  completed_rows: int
  digest_by_hash: dict[str, str]
  cell_to_hashes: dict[GateCellKey, set[str]]
  metadata_issues: list[str]
  checkpoint_issues: list[str]
  runtime_issues: list[str]


# Row kinds (#3486). A row without ``task`` is a sampling row (``sampling_spec`` payload), exactly
# as before; its hashes and dispatch are untouched. Other kinds carry a ``unit_spec`` payload and
# are executed by their own handler, under the same lock / done-marker / input-hash semantics.
SCORE_CONDITIONALS_TASK = (
  "score_conditionals"  # campaign_score.SCORE_CONDITIONALS_TASK is this object
)
PACK_RESIDUES_TASK = "pack_residues"  # campaign_pack.PACK_RESIDUES_TASK is this object
_ROW_TASKS = frozenset({SCORE_CONDITIONALS_TASK, PACK_RESIDUES_TASK})


def _row_task(row: Mapping[str, Any]) -> str | None:
  """The row's ``task``, or ``None`` for a sampling row. Unknown tasks are refused."""
  task = row.get("task")
  if task is None:
    return None
  if task not in _ROW_TASKS:
    msg = f"Manifest row {row.get('manifest_row_hash')!r} has unknown task {task!r}; known: {sorted(_ROW_TASKS)}."
    raise ValueError(msg)
  return str(task)


def _row_unit_payload(row: Mapping[str, Any]) -> Any:  # noqa: ANN401
  """The row's unit payload: ``unit_spec`` for task rows, ``sampling_spec`` for sampling rows."""
  return row.get("unit_spec") if _row_task(row) is not None else row.get("sampling_spec")


# Shape classes this process has already executed a unit of (#3510); see ``row_compile_key``.
_SEEN_SHAPE_CLASSES: set[str] = set()
COMPILE_TELEMETRY_SCHEMA_VERSION = "campaign_compile_telemetry_v1"


def row_compile_key(row: Mapping[str, Any]) -> tuple[Any, ...] | None:
  """The compile shape class of a manifest row, or ``None`` when it cannot be determined (#3510).

  Rows sharing a key reuse one set of compiled kernels within a process. ``score_conditionals``
  rows get the exact key (architecture, residue rung, K, N bucket, ligand atom rung) from file
  headers (``campaign_score.score_compile_key``). Sampling rows get a coarse model-level key
  ``("sampling", model_family, checkpoint_id, n_inputs, max_length)``: it groups rows of one
  model, but a sampling class may still compile more than once.

  Never raises: a row whose key cannot be read (missing file, bad header) returns ``None`` and
  keeps its manifest position, so the real error surfaces inside ``run_manifest_row`` under its
  lock and quarantine semantics.
  """
  try:
    task = _row_task(row)
    payload = _row_unit_payload(row)
    if not isinstance(payload, Mapping):
      return None
    if task == SCORE_CONDITIONALS_TASK:
      from aminx.host.campaign_score import score_compile_key  # noqa: PLC0415

      return score_compile_key(payload)
    if task == PACK_RESIDUES_TASK:
      from aminx.host.campaign_pack import pack_compile_key  # noqa: PLC0415

      return pack_compile_key(payload)
    return (
      "sampling",
      str(payload.get("model_family")),
      str(payload.get("checkpoint_id")),
      len(_normalize_inputs(payload.get("inputs") or [])),
      payload.get("max_length"),
    )
  except Exception:  # noqa: BLE001 -- ordering only; run_manifest_row reports the real error
    return None


def _shape_class_label(key: tuple[Any, ...] | None) -> str | None:
  return None if key is None else json.dumps([str(part) for part in key])


def _normalize_inputs(inputs: Any) -> list[str]:  # noqa: ANN401
  if isinstance(inputs, str):
    return [inputs]
  try:
    normalized = [str(item) for item in inputs]
  except TypeError as exc:  # pragma: no cover - defensive
    msg = "Campaign planner requires string-like inputs."
    raise ValueError(msg) from exc
  if not normalized:
    msg = "Campaign planner requires at least one input structure path."
    raise ValueError(msg)
  return normalized


def _row_output_path(base_dir: Path, campaign_id: str, row_hash: str) -> str:
  return str((base_dir / campaign_id / f"{row_hash}.h5").resolve())


def _lock_path(output_h5_path: Path) -> Path:
  return output_h5_path.with_name(f"{output_h5_path.name}.lock")


def _done_marker_path(output_h5_path: Path) -> Path:
  return output_h5_path.with_name(f"{output_h5_path.name}.done.json")


def _partial_output_path(output_h5_path: Path, attempt_id: str) -> Path:
  return output_h5_path.with_name(f"{output_h5_path.name}.partial.{attempt_id}")


def _write_lock_file_exclusive(path: Path, payload: dict[str, Any]) -> None:
  lock_bytes = canonical_json_bytes(payload)
  fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
  try:
    os.write(fd, lock_bytes)
    os.fsync(fd)
  finally:
    os.close(fd)
  fsync_directory(path.parent)


def _write_lock_file_atomic(path: Path, payload: dict[str, Any]) -> None:
  tmp_path = path.with_name(f"{path.name}.tmp.{uuid.uuid4().hex}")
  tmp_path.write_bytes(canonical_json_bytes(payload))
  fsync_file(tmp_path)
  tmp_path.replace(path)
  fsync_directory(path.parent)


def _read_lock_file(path: Path) -> tuple[dict[str, Any], bytes]:
  raw = path.read_bytes()
  parsed = json.loads(raw.decode("utf-8"))
  if not isinstance(parsed, dict):
    msg = f"Invalid lock payload at {path}: expected object."
    raise TypeError(msg)
  return parsed, raw


def _acquire_local_fs_lock(
  *,
  lock_path: Path,
  owner_token: str,
  manifest_row_hash: str,
  attempt_id: str,
  lease_seconds: int,
) -> None:
  now = time.time()
  payload: dict[str, Any] = {
    "schema_version": LOCK_SCHEMA_VERSION,
    "owner_token": owner_token,
    "manifest_row_hash": manifest_row_hash,
    "attempt_id": attempt_id,
    "created_at_unix_s": now,
    "heartbeat_at_unix_s": now,
    "lease_expires_at_unix_s": now + lease_seconds,
  }
  try:
    _write_lock_file_exclusive(lock_path, payload)
  except FileExistsError as exc:
    existing, existing_raw = _read_lock_file(lock_path)
    expires_at = float(existing.get("lease_expires_at_unix_s", 0.0))
    if expires_at >= now:
      msg = (
        f"Active lock already held for output {lock_path}: "
        f"owner={existing.get('owner_token')!r}, expires_at={expires_at}."
      )
      raise RuntimeError(msg) from exc

    # Stale-lock recovery with compare-and-swap precondition:
    # only steal if the lock bytes are unchanged from the observed stale state.
    tmp_payload_path = lock_path.with_name(f"{lock_path.name}.steal.{attempt_id}.tmp")
    tmp_payload_path.write_bytes(canonical_json_bytes(payload))
    fsync_file(tmp_payload_path)
    current_raw = lock_path.read_bytes()
    if current_raw != existing_raw:
      tmp_payload_path.unlink(missing_ok=True)
      msg = f"Lock at {lock_path} changed during stale-lock recovery; aborting steal."
      raise RuntimeError(msg) from exc
    tmp_payload_path.replace(lock_path)
    fsync_directory(lock_path.parent)
    observed, _ = _read_lock_file(lock_path)
    if observed.get("owner_token") != owner_token:
      msg = f"Failed to claim stale lock at {lock_path}: ownership did not transfer."
      raise RuntimeError(msg) from exc


def _heartbeat_local_fs_lock(
  *,
  lock_path: Path,
  owner_token: str,
  lease_seconds: int,
) -> None:
  lock_payload, _ = _read_lock_file(lock_path)
  if lock_payload.get("owner_token") != owner_token:
    msg = (
      f"Cannot refresh lock {lock_path}: owner mismatch "
      f"(expected {owner_token!r}, observed {lock_payload.get('owner_token')!r})."
    )
    raise RuntimeError(msg)
  now = time.time()
  lock_payload["heartbeat_at_unix_s"] = now
  lock_payload["lease_expires_at_unix_s"] = now + lease_seconds
  _write_lock_file_atomic(lock_path, lock_payload)


def _release_local_fs_lock(*, lock_path: Path, owner_token: str) -> None:
  if not lock_path.exists():
    return
  lock_payload, _ = _read_lock_file(lock_path)
  if lock_payload.get("owner_token") != owner_token:
    msg = (
      f"Cannot release lock {lock_path}: owner mismatch "
      f"(expected {owner_token!r}, observed {lock_payload.get('owner_token')!r})."
    )
    raise RuntimeError(msg)
  lock_path.unlink()
  fsync_directory(lock_path.parent)


@contextmanager
def _campaign_lock_context(  # noqa: PLR0915
  *,
  lock_backend: str,
  distributed_lock_backend: DistributedLockBackend | None,
  lock_key_path: Path,
  owner_token: str,
  manifest_row_hash: str,
  attempt_id: str,
  lease_seconds: int,
  heartbeat_interval_seconds: int,
) -> Generator[list[Exception]]:
  heartbeat_errors: list[Exception] = []
  stop_event = threading.Event()

  if lock_backend == "local_fs":
    _acquire_local_fs_lock(
      lock_path=lock_key_path,
      owner_token=owner_token,
      manifest_row_hash=manifest_row_hash,
      attempt_id=attempt_id,
      lease_seconds=lease_seconds,
    )

    def _heartbeat() -> None:
      while not stop_event.wait(heartbeat_interval_seconds):
        try:
          _heartbeat_local_fs_lock(
            lock_path=lock_key_path,
            owner_token=owner_token,
            lease_seconds=lease_seconds,
          )
        except Exception as exc:  # noqa: BLE001
          heartbeat_errors.append(exc)
          return

    heartbeat_thread = threading.Thread(target=_heartbeat, daemon=True)
    heartbeat_thread.start()
    try:
      yield heartbeat_errors
    finally:
      stop_event.set()
      heartbeat_thread.join(timeout=heartbeat_interval_seconds + 1)
      try:
        _release_local_fs_lock(lock_path=lock_key_path, owner_token=owner_token)
      except Exception:
        if not heartbeat_errors:
          raise
        logger.exception("Failed to release local lock after heartbeat failure.")
    return

  if lock_backend != "distributed":
    msg = f"Unknown lock backend: {lock_backend!r}."
    raise ValueError(msg)
  if distributed_lock_backend is None:
    msg = (
      "lock_backend='distributed' requires a DistributedLockBackend implementation "
      "when calling run_manifest_row from Python."
    )
    raise ValueError(msg)
  lock_key = str(lock_key_path.resolve())
  distributed_lock_backend.acquire(
    lock_key=lock_key,
    owner_token=owner_token,
    lease_seconds=lease_seconds,
  )

  def _distributed_heartbeat() -> None:
    while not stop_event.wait(heartbeat_interval_seconds):
      try:
        distributed_lock_backend.heartbeat(
          lock_key=lock_key,
          owner_token=owner_token,
          lease_seconds=lease_seconds,
        )
      except Exception as exc:  # noqa: BLE001
        heartbeat_errors.append(exc)
        return

  heartbeat_thread = threading.Thread(target=_distributed_heartbeat, daemon=True)
  heartbeat_thread.start()
  try:
    yield heartbeat_errors
  finally:
    stop_event.set()
    heartbeat_thread.join(timeout=heartbeat_interval_seconds + 1)
    try:
      distributed_lock_backend.release(lock_key=lock_key, owner_token=owner_token)
    except Exception:
      if not heartbeat_errors:
        raise
      logger.exception("Failed to release distributed lock after heartbeat failure.")


def _read_done_marker(path: Path) -> dict[str, Any] | None:
  if not path.exists():
    return None
  payload = json.loads(path.read_text(encoding="utf-8"))
  if not isinstance(payload, dict):
    msg = f"Done marker at {path} must be a JSON object."
    raise TypeError(msg)
  return payload


class StaleDoneMarkerSchemaError(ValueError):
  """A done marker predates DONE_MARKER_SCHEMA_VERSION (e.g. pre-Zarr-migration HDF5).

  Distinct from the other _validate_done_marker failures (hash/digest mismatch),
  which indicate real corruption and must stay hard errors: a schema-version
  mismatch means the row is safe to invalidate and recompute under the current
  storage format.
  """


def _invalidate_stale_output(*, marker_path: Path, output_h5_path: Path) -> None:
  """Discard a done marker and its output artifact written under a superseded schema."""
  if output_h5_path.is_dir():
    shutil.rmtree(output_h5_path)
  elif output_h5_path.exists():
    output_h5_path.unlink()
  marker_path.unlink(missing_ok=True)


class LegacyV2DoneMarkerError(StaleDoneMarkerSchemaError):
  """A valid-looking v2 marker. Its output may be perfectly good, so it is quarantined, never deleted.

  v1 (pre-Zarr) outputs were unusable, which is why :class:`StaleDoneMarkerSchemaError` handling deletes them. v2 outputs
  are real, digest-verified Zarr stores, and v2 carries no input hash, so reusing one would be an unverifiable claim.
  The default is therefore recompute (keeping the old store aside); ``adopt-legacy`` is the explicit, auditable way
  to keep it.
  """


class InputHashMismatchError(ValueError):
  """A v3 stamp was written for different inputs than this run's: the artifact is for another computation."""


class InputHashUnavailableError(RuntimeError):
  """The unit's inputs cannot be hashed here (e.g. the checkpoint cannot be resolved), so reuse cannot be judged.

  Raised rather than guessed: reusing on an unverifiable claim, or discarding a good artifact because the environment
  could not resolve weights, are both worse than stopping.
  """


def _sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for block in iter(lambda: handle.read(1 << 20), b""):
      digest.update(block)
  return digest.hexdigest()


@lru_cache(maxsize=64)
def _sha256_file_cached(path_str: str, size: int, mtime_ns: int) -> str:  # noqa: ARG001 -- size/mtime key the cache
  return _sha256_file(Path(path_str))


def _file_identity(path: str | Path) -> str:
  resolved = Path(path).expanduser()
  try:
    stat = resolved.stat()
    if stat.st_size <= 65536:
      return _sha256_file(resolved)
    return _sha256_file_cached(str(resolved.resolve()), stat.st_size, stat.st_mtime_ns)
  except OSError as exc:
    msg = f"cannot read {str(path)!r} to hash it: {exc}"
    raise InputHashUnavailableError(msg) from exc


def _hash_input_entry(entry: str) -> dict[str, Any]:
  """Identify one ``inputs`` entry by content when it is a file or directory, else by its string alone."""
  path = Path(entry).expanduser()
  try:
    if path.is_file():
      return {
        "value": entry,
        "kind": "file",
        "bytes": path.stat().st_size,
        "sha256": _file_identity(path),
      }
    if path.is_dir():
      files = sorted(f for f in path.rglob("*") if f.is_file())
      if len(files) > _MAX_HASHED_DIR_FILES:
        return {"value": entry, "kind": "dir_unhashed", "files": len(files)}
      digest = hashlib.sha256()
      for f in files:
        digest.update(f.relative_to(path).as_posix().encode())
        digest.update(b"\0")
        digest.update(_file_identity(f).encode())
        digest.update(b"\n")
      return {"value": entry, "kind": "dir", "files": len(files), "sha256": digest.hexdigest()}
  except OSError as exc:
    msg = f"cannot read input {entry!r} to hash it: {exc}"
    raise InputHashUnavailableError(msg) from exc
  return {
    "value": entry,
    "kind": "unresolved",
  }  # an id, a URL, or a path that does not exist: identity by string only


@lru_cache(maxsize=16)
def _checkpoint_id_identity(
  checkpoint_id: str,
  weights_dir_env: str | None,
  revision_env: str | None,
) -> dict[str, Any]:
  del weights_dir_env, revision_env
  try:
    wp = weight_provenance(checkpoint_id)
  except Exception as exc:
    fam_table = family_checkpoints()
    if checkpoint_id in fam_table:
      entry = fam_table[checkpoint_id]
      return {
        "route": "family_checkpoint_id",
        "checkpoint_id": checkpoint_id,
        "family": entry.family,
        "filename": entry.filename,
        "sha256": entry.sha256,
      }
    ensemble_members = {
      "thermo_mpnn_v2_ensemble": (
        "thermo_mpnn_v2_ens1",
        "thermo_mpnn_v2_ens2",
        "thermo_mpnn_v2_ens3",
      ),
      "thermo_mpnn_d_ensemble": ("thermo_mpnn_d_ens1", "thermo_mpnn_d_ens2", "thermo_mpnn_d_ens3"),
    }.get(checkpoint_id)
    if ensemble_members and all(m in fam_table for m in ensemble_members):
      combined_sha = hashlib.sha256(
        "|".join(fam_table[m].sha256 for m in ensemble_members).encode("utf-8"),
      ).hexdigest()
      return {
        "route": "family_checkpoint_id",
        "checkpoint_id": checkpoint_id,
        "family": "thermompnn",
        "filename": ",".join(fam_table[m].filename for m in ensemble_members),
        "sha256": combined_sha,
      }
    msg = f"cannot resolve checkpoint {checkpoint_id!r} to hash its weights: {exc}"
    raise InputHashUnavailableError(msg) from exc
  else:
    # Debt #3737: identify by weight bytes (sha256) when present rather than folding
    # wp.hub_revision into the hash, so additive/byte-identical Hub revision bumps do not
    # rehash existing campaign units. Keep hub_revision only as a fallback when sha256 is absent.
    identity: dict[str, Any] = {
      "route": "checkpoint_id",
      "checkpoint_id": checkpoint_id,
      "filename": wp.filename,
      "source": wp.source,
      "sha256": wp.sha256,
    }
    if not wp.sha256:
      identity["hub_revision"] = wp.hub_revision
    return identity


def _checkpoint_identity(payload: Mapping[str, Any]) -> dict[str, Any]:
  """Which weights this unit would run on, identified by their bytes where a file is reachable."""
  local = payload.get("model_local_path")
  registry = payload.get("checkpoint_registry_path")
  checkpoint_id = payload.get("checkpoint_id")
  if local:
    return {"route": "local_path", "path": str(local), "sha256": _file_identity(local)}
  if registry:
    return {
      "route": "registry",
      "path": str(registry),
      "registry_sha256": _file_identity(registry),
      "checkpoint_id": checkpoint_id,
    }
  if checkpoint_id:
    return _checkpoint_id_identity(
      str(checkpoint_id),
      os.environ.get(WEIGHTS_DIR_ENV),
      os.environ.get(REVISION_ENV),
    )
  return {
    "route": "model_weights_version",
    "model_weights": payload.get("model_weights", "original"),
    "model_version": payload.get("model_version", "v_48_020"),
    "sha256": None,  # packaged-resource route with no checkpoint_id: named, not hashed
  }


_DEFAULT_INACTIVE_PSSM_VALUES: Mapping[str, Any] = {
  "pssm_jsonl": None,
  "pssm_multi": 0.0,
  "pssm_threshold": 0.0,
  "pssm_log_odds_flag": False,
  "pssm_bias_flag": False,
}


def _is_inactive_pssm_default(key: str, value: object) -> bool:
  if key not in _DEFAULT_INACTIVE_PSSM_VALUES:
    return False
  default_val = _DEFAULT_INACTIVE_PSSM_VALUES[key]
  return (
    (default_val is None and value is None)
    or (isinstance(default_val, bool) and value is default_val)
    or (
      isinstance(default_val, float)
      and isinstance(value, (int, float))
      and not isinstance(value, bool)
      and float(value) == default_val
    )
  )


def compute_unit_input_hash(sampling_spec_payload: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
  """Hash everything that determines a unit's output, so reuse can be refused when any of it changed.

  Parameters
  ----------
  sampling_spec_payload : Mapping[str, Any]
    Parameter ``sampling_spec_payload``.

  Returns
  -------
  tuple[str, dict[str, Any]]
    Result of ``compute_unit_input_hash``.
  """
  spec_without_output = {
    k: v
    for k, v in sampling_spec_payload.items()
    if k not in ("output_h5_path", "output_path", "output_zarr_path")
    and not _is_inactive_pssm_default(k, v)
    and not (k == "residue_reading" and v == "unknown")
    and not (
      k
      in ("seed_scope_key", "gap_averaging", "tie_combination", "tie_weights", "residue_numbering")
      and v is None
    )
  }
  seed_scope_key = sampling_spec_payload.get("seed_scope_key")
  seed_hash_schema_pin = (
    _SEED_SCOPE_SCHEMA_PIN if seed_scope_key is not None else _SEED_HASH_SCHEMA_PIN
  )
  components: dict[str, Any] = {
    "spec_sha256": hashlib.sha256(canonical_json_bytes(spec_without_output)).hexdigest(),
    "inputs": [
      _hash_input_entry(entry)
      for entry in _normalize_inputs(sampling_spec_payload.get("inputs", []))
    ]
    if sampling_spec_payload.get("inputs")
    else [],
    "checkpoint": _checkpoint_identity(sampling_spec_payload),
    "versions": {
      "manifest_row_schema": MANIFEST_ROW_SCHEMA_VERSION,
      "sampling_schema": SAMPLING_SCHEMA_VERSION,
      "grid_schema": GRID_SCHEMA_VERSION,
      "seed_hash_schema_pin": seed_hash_schema_pin,
      "numerics_epoch": SAMPLING_NUMERICS_EPOCH,
    },
  }
  # Task rows (#3486, #3492): files named in the payload whose BYTES determine the output.
  # Added only for task payloads, so sampling-row hashes are unchanged.
  if sampling_spec_payload.get("task") == SCORE_CONDITIONALS_TASK:
    from aminx.host.campaign_score import task_input_files  # noqa: PLC0415

    components["task_files"] = task_input_files(sampling_spec_payload)
  elif sampling_spec_payload.get("task") == PACK_RESIDUES_TASK:
    from aminx.host.campaign_pack import task_input_files as pack_task_input_files  # noqa: PLC0415

    components["task_files"] = pack_task_input_files(sampling_spec_payload)
  # Only seed 0. Adding the key for any other seed would change that unit's hash.
  recorded_seed = sampling_spec_payload.get("random_seed")
  if recorded_seed == 0 and not isinstance(recorded_seed, bool):
    components["seed0_semantics"] = 2
  return hashlib.sha256(canonical_json_bytes(components)).hexdigest(), components


def _campaign_aminx_version() -> str:
  """Resolve aminx version from distribution metadata, falling back to ``"unknown"``."""
  try:
    return resolve_aminx_version() or "unknown"
  except PackageNotFoundError:
    return "unknown"


def _row_git_provenance(
  row: Mapping[str, Any],
  *,
  fallback_sha: str | None = None,
  fallback_source: str | None = None,
) -> tuple[str, str]:
  """Resolve git SHA and provenance source from a manifest row, optional fallback, or capture()."""
  raw_sha = row.get("git_sha")
  raw_source = row.get("git_provenance_source")
  return _resolve_git_provenance(
    raw_sha if isinstance(raw_sha, str) else fallback_sha,
    raw_source if isinstance(raw_source, str) else fallback_source,
  )


def _stamp_zarr_root_attrs(
  store_path: Path,
  *,
  aminx_version: str,
  git_sha: str,
  git_provenance_source: str,
) -> None:
  """Stamp aminx version and git/build SHA into a campaign Zarr store's root_attrs."""
  if not store_path.is_dir():
    return
  import zarr  # noqa: PLC0415

  root = zarr.open_group(str(store_path), mode="a")
  root.attrs.update(
    {
      "aminx_version": aminx_version,
      "git_sha": git_sha,
      "git_provenance_source": git_provenance_source,
    },
  )


def _producer_info() -> dict[str, str]:
  aminx_version = _campaign_aminx_version()
  try:
    xtrax_version = _package_version("xtrax") or "unknown"
  except PackageNotFoundError:
    xtrax_version = "unknown"
  return {"aminx": aminx_version, "xtrax": xtrax_version}


def _quarantine_output(
  *,
  marker_path: Path,
  output_h5_path: Path,
  reason: str,
) -> dict[str, str | None]:
  """Move a superseded output and its marker aside (never delete): the operator decides when to reclaim the space."""
  suffix = f".superseded.{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.{uuid.uuid4().hex[:6]}"
  moved: dict[str, str | None] = {"output": None, "marker": None, "reason": reason}
  if output_h5_path.exists():
    target = output_h5_path.with_name(output_h5_path.name + suffix)
    output_h5_path.replace(target)
    moved["output"] = str(target)
  if marker_path.exists():
    target = marker_path.with_name(marker_path.name + suffix)
    marker_path.replace(target)
    moved["marker"] = str(target)
  fsync_directory(output_h5_path.parent)
  return moved


def _validate_done_marker(
  *,
  marker: dict[str, Any],
  marker_path: Path,
  output_h5_path: Path,
  manifest_row_hash: str,
  input_hash: str | None = None,
) -> None:
  if marker.get("schema_version") == LEGACY_DONE_MARKER_SCHEMA_VERSION:
    msg = (
      f"Done marker at {marker_path} is schema {LEGACY_DONE_MARKER_SCHEMA_VERSION!r}: it carries no input hash, "
      f"so its output cannot be verified against this run's inputs. Recomputing (the old output is kept aside); "
      f"run `adopt-legacy` first to keep outputs you know were produced from the current manifest."
    )
    raise LegacyV2DoneMarkerError(msg)
  if marker.get("schema_version") != DONE_MARKER_SCHEMA_VERSION:
    msg = (
      f"Done marker schema mismatch at {marker_path}: "
      f"expected {DONE_MARKER_SCHEMA_VERSION!r}, got {marker.get('schema_version')!r}."
    )
    raise StaleDoneMarkerSchemaError(msg)
  if marker.get("manifest_row_hash") != manifest_row_hash:
    msg = (
      f"Done marker manifest hash mismatch at {marker_path}: "
      f"expected {manifest_row_hash!r}, got {marker.get('manifest_row_hash')!r}."
    )
    raise ValueError(msg)
  if not output_h5_path.exists():
    msg = f"Done marker exists at {marker_path} but output store is missing: {output_h5_path}."
    raise ValueError(msg)
  if input_hash is not None and marker.get("input_hash") != input_hash:
    msg = (
      f"Done marker at {marker_path} was written for different inputs: "
      f"stamped input_hash {marker.get('input_hash')!r}, this run {input_hash!r}."
    )
    raise InputHashMismatchError(msg)
  observed_content_digest = zarr_content_digest(output_h5_path)
  expected_content_digest = marker.get("content_digest_sha256")
  if observed_content_digest != expected_content_digest:
    msg = (
      f"Done marker content digest mismatch at {marker_path}: "
      f"expected {expected_content_digest!r}, observed {observed_content_digest!r}."
    )
    raise ValueError(msg)


def _write_done_marker(
  *,
  marker_path: Path,
  output_h5_path: Path,
  manifest_row_hash: str,
  attempt_id: str,
  content_digest_sha256: str,
  lock_backend: str,
  input_hash: str | None = None,
  input_hash_components: dict[str, Any] | None = None,
  adopted_from: dict[str, Any] | None = None,
  completed_at_unix_s: float | None = None,
  compile_telemetry: dict[str, Any] | None = None,
) -> None:
  marker_payload: dict[str, Any] = {
    "schema_version": DONE_MARKER_SCHEMA_VERSION,
    "manifest_row_hash": manifest_row_hash,
    "attempt_id": attempt_id,
    "output_h5_path": str(output_h5_path.resolve()),
    "content_digest_sha256": content_digest_sha256,
    "lock_backend": lock_backend,
    "completed_at_unix_s": time.time() if completed_at_unix_s is None else completed_at_unix_s,
  }
  if input_hash is not None:
    producer = _producer_info()
    marker_payload["input_hash"] = input_hash
    marker_payload["input_hash_components"] = input_hash_components
    marker_payload["digest_algo"] = f"xtrax.run.zarr_content_digest@{producer['xtrax']}"
    marker_payload["producer"] = producer
  if compile_telemetry is not None:
    # Optional v3 field (#3510). Never part of any digest: compile counts differ between
    # otherwise identical runs.
    marker_payload["compile_telemetry"] = compile_telemetry
  if adopted_from is not None:
    marker_payload["adopted_from_v2"] = True
    marker_payload["adopted_from"] = adopted_from
  tmp_marker_path = marker_path.with_name(f"{marker_path.name}.tmp.{attempt_id}")
  tmp_marker_path.write_bytes(canonical_json_bytes(marker_payload))
  fsync_file(tmp_marker_path)
  tmp_marker_path.replace(marker_path)
  fsync_directory(marker_path.parent)


# The label for "nothing is fixed". A first-class arm, not an absence -- so the row's
# fixed_policy field stays non-empty and "design everything" is something you can name, grid
# on, and see in a manifest diff.
_NO_ARM = "none"


# `H38|D73|C143` -- an IDENTITY letter and a canonical (0-based) index, per position.
_ARM_RESIDUE_RE = re.compile(r"^([A-Z])(\d+)$")


def _parse_arm_declaration(label: str, text: str, *, length: int) -> tuple[np.ndarray, np.ndarray]:
  """Parse ``H38|D73|C143`` into a (mask, tokens) pair.

  **The letter is the point.** A bare position list would say *where* to freeze but not *what*
  to, and the two are one decision -- freezing without stating the identity locks every frozen
  position to token 0 (Alanine), which is why `_prepare_fixed_controls` refuses the pair. The
  letters supply `fixed_tokens` directly, so nothing has to infer them: no structure parsing
  at plan time, and no alphabet to get wrong.

  It also makes the deliberate overrides *visible*. TEV's 1LVB is a C151A mutant -- the
  crystal carries Ala where the catalysis needs Cys -- and `C143` says "hold Cys here" in the
  declaration itself, where a reader sees it, rather than in a comment somewhere else.

  And it is self-checking in a way a position list can never be. `CATALYTIC_PDB_IDS =
  [135,181,183]` shipped in a consumer for weeks as "the catalytic triad"; those indices hold
  **Ser/Ser/Pro**. Nothing about a bare `[127,173,175]` could have flagged that. `S127|S173|P175`
  would have looked wrong to anyone who knows what a catalytic triad is -- and a worker holding
  the structure can check the claim outright.

  Pipe-separated, never comma: `_parse_csv` splits on comma and would shatter this into
  separate bogus arms.

  Args:
    label: The arm's label, for error messages.
    text: The declaration, e.g. ``"H38|D73|C143"``.
    length: Mask length -- ``base_spec.max_length``, since the dataset op pads to it.

  Returns:
    ``(mask, tokens)``: a 1-D ``float32`` mask and a 1-D ``int32`` MPNN token array.

  Raises:
    ValueError: malformed entry, unknown residue letter, or an out-of-range index.

  """
  from aminx.utils.aa_convert import MPNN_ALPHABET  # noqa: PLC0415

  mask = np.zeros(length, dtype=np.float32)
  tokens = np.zeros(length, dtype=np.int32)
  for entry in (e.strip() for e in text.split("|") if e.strip()):
    match = _ARM_RESIDUE_RE.match(entry)
    if match is None:
      msg = (
        f"fixed_arms[{label!r}]: {entry!r} is not a RESIDUE+POSITION like 'H38'. Declare the "
        f"identity, not just the position -- freezing a position without saying what to hold "
        f"it at locks it to Alanine. Example: catalytic_triad=H38|D73|C143"
      )
      raise ValueError(msg)
    letter, index = match.group(1), int(match.group(2))
    if letter not in MPNN_ALPHABET:
      msg = f"fixed_arms[{label!r}]: {letter!r} in {entry!r} is not an amino acid letter."
      raise ValueError(msg)
    if not 0 <= index < length:
      msg = (
        f"fixed_arms[{label!r}]: position {index} in {entry!r} is outside [0, {length}). "
        f"Positions are 0-based CANONICAL indices (the reference state's own numbering), not "
        f"author/PDB numbering -- for TEV the catalytic triad His46/Asp81/Cys151 is "
        f"[38, 73, 143], i.e. author number minus 8."
      )
      raise ValueError(msg)
    mask[index] = 1.0
    tokens[index] = MPNN_ALPHABET.index(letter)
  if not np.any(mask):
    msg = f"fixed_arms[{label!r}]: {text!r} declares no positions."
    raise ValueError(msg)
  return mask, tokens


def _resolve_arm(
  label: str,
  source: Any,  # noqa: ANN401 -- str declaration | ArrayLike | PathLike | None
  *,
  length: int,
) -> tuple[Any, Any]:
  """Resolve an arm SOURCE into ``(mask, tokens)``. Tokens are None unless declared.

  Three shapes, in the order a caller is likely to reach for them:
    - ``"H38|D73|C143"`` -- the inline declaration. No file needed for the common case, which
      is the whole point: materialising a `.npy` to say "hold three residues" is friction.
    - a path to a ``.npy`` -- the escape hatch for large sets (an 84-residue active-site shell
      is not worth typing). Carries a mask only, so `fixed_tokens` must come from elsewhere.
    - an array -- library callers who already have one.

  Raises:
    ValueError: the mask is not 1-D. Per-state `(S, L)` masks are refused HERE, at the
      declaration, rather than at `multistate_poe.py`'s much later guard -- same verdict, but
      the error arrives while the caller still has the context to fix it.

  """
  if source is None:
    return None, None

  if isinstance(source, str) and not source.endswith(".npy"):
    return _parse_arm_declaration(label, source, length=length)

  mask = np.load(Path(source)) if isinstance(source, (str, Path)) else source
  mask = np.asarray(mask)
  if mask.ndim != 1:
    msg = (
      f"fixed_arms[{label!r}] has shape {mask.shape}; a fixed_mask must be 1-D (L,) in the "
      f"canonical reference frame. Per-state (S, L) masks are not supported: one sequence is "
      f"sampled, so a position is either designed or it is not (decode broadcasts the mask "
      f"over the group axis, and sampling/multistate_poe.py refuses a per-state mask "
      f"outright). Cross-state index shifts are what state_position_map resolves -- set that "
      f"instead."
    )
    raise ValueError(msg)
  if mask.shape[0] != length:
    msg = (
      f"fixed_arms[{label!r}] has length {mask.shape[0]} (shape {mask.shape}), "
      f"expected length {length} to match campaign max_length."
    )
    raise ValueError(msg)
  return mask, None


# The one profile label aminx can resolve without being told what it means: "no weighting".
# It resolves to ``state_weights=None`` -- the exact value every campaign row carried before
# profiles resolved to anything -- so the default ``("equal",)`` changes no sampled output.
_EQUAL_PROFILE = "equal"

_WEIGHT_SPLIT_RE = re.compile(r"[|,]")


def _parse_weight_declaration(label: str, text: str) -> np.ndarray:
  """Parse ``0.7|0.3`` (or ``0.7,0.3``) into a 1-D float32 weight vector."""
  parts = [part.strip() for part in _WEIGHT_SPLIT_RE.split(text) if part.strip()]
  if not parts:
    msg = f"state_weight_profiles[{label!r}]: {text!r} declares no weights."
    raise ValueError(msg)
  try:
    return np.asarray([float(part) for part in parts], dtype=np.float32)
  except ValueError as exc:
    msg = (
      f"state_weight_profiles[{label!r}]: {text!r} is not a list of numbers like '0.7|0.3' "
      f"(one weight per state, pipe- or comma-separated) or a path to a 1-D .npy."
    )
    raise ValueError(msg) from exc


def _resolve_state_weight_profile(label: str, source: Any) -> np.ndarray | None:  # noqa: ANN401
  """Resolve one profile SOURCE into a weight vector, or None for the ``"equal"`` profile.

  Shapes, mirroring ``_resolve_arm``: ``None``/``"equal"`` (no weighting), an inline
  ``"0.7|0.3"``, a path to a 1-D ``.npy``, or an array/sequence of numbers.

  Raises:
    ValueError: not 1-D, empty, non-finite, negative, or summing to zero. The vector's length
      cannot be checked against the number of states here (the planner parses no structure);
      ``inference/logits.py`` refuses a mismatch when the row runs.

  """
  if source is None or (isinstance(source, str) and source.strip() == _EQUAL_PROFILE):
    return None
  if isinstance(source, str) and not source.endswith(".npy"):
    weights = _parse_weight_declaration(label, source)
  elif isinstance(source, (str, Path)):
    weights = np.asarray(np.load(Path(source)), dtype=np.float32)
  else:
    weights = np.asarray(source, dtype=np.float32)
  if weights.ndim != 1 or weights.size == 0:
    msg = (
      f"state_weight_profiles[{label!r}] has shape {weights.shape}; state weights must be a "
      f"non-empty 1-D vector with one entry per state."
    )
    raise ValueError(msg)
  if not np.all(np.isfinite(weights)) or np.any(weights < 0) or float(weights.sum()) <= 0.0:
    msg = (
      f"state_weight_profiles[{label!r}] = {weights.tolist()} must be finite, non-negative and "
      f"not all zero."
    )
    raise ValueError(msg)
  return weights


def _resolve_state_weight_profiles(
  profiles: Mapping[str, Any] | Sequence[str] | str,
) -> dict[str, np.ndarray | None]:
  """Resolve the ``state_weight_profiles`` declaration into ``{label: weights | None}``.

  **The declaration must carry its own referent** -- the same fix ``fixed_arms`` got for the
  same bug. ``state_weight_profiles`` used to be ``tuple[str, ...]`` of bare names: aminx
  cannot know what ``"weighted"`` means, so the name was hashed into the row, written to the
  row, checked for non-emptiness, and never reached ``SamplingSpecification.state_weights``.
  ``--state-weight-profiles equal,weighted`` produced two row-sets, differently labelled and
  identically weighted: duplicate work counted as an ablation.

  A ``Mapping`` ``label -> weights`` is the honest form. A bare sequence of names is still
  accepted for back-compat, but only ``"equal"`` is resolvable; any other bare name RAISES
  instead of becoming a label with no meaning.

  Raises:
    ValueError: empty declaration, empty label, an unresolvable bare name, ``"equal"`` mapped
      to weights, an invalid vector, or two labels that resolve to the same vector (a second
      row-set that cannot differ from the first is not a second profile).

  """
  if isinstance(profiles, str):
    profiles = (profiles,)
  if not profiles:
    msg = "state_weight_profiles is empty; pass ('equal',) for no weighting (the default)."
    raise ValueError(msg)

  declared: Mapping[str, Any]
  if isinstance(profiles, Mapping):
    declared = profiles
  else:
    declared = {}
    for name in profiles:
      if str(name).strip() != _EQUAL_PROFILE:
        msg = (
          f"state_weight_profiles: {name!r} is a bare name aminx cannot resolve -- it would be "
          f"written to the manifest as a label and never reach state_weights, so the row-set "
          f"would be weighted exactly like 'equal'. Declare the weights: "
          f"--state-weight-profile {name}=0.7|0.3 (CLI) or "
          f"state_weight_profiles={{{name!r}: [0.7, 0.3]}} (API)."
        )
        raise ValueError(msg)
      if str(name).strip() in declared:
        msg = f"state_weight_profiles: {str(name).strip()!r} listed twice; labels must be unique."
        raise ValueError(msg)
      declared[str(name).strip()] = None

  resolved: dict[str, np.ndarray | None] = {}
  for raw_label, source in declared.items():
    label = str(raw_label).strip()
    if not label:
      msg = "state_weight_profiles has an empty label."
      raise ValueError(msg)
    weights = _resolve_state_weight_profile(label, source)
    if label == _EQUAL_PROFILE and weights is not None:
      msg = (
        f"state_weight_profiles[{_EQUAL_PROFILE!r}] is reserved for 'no weighting' but was "
        f"given weights {weights.tolist()}. Use another label."
      )
      raise ValueError(msg)
    resolved[label] = weights

  seen: dict[tuple[float, ...] | None, str] = {}
  for label, weights in resolved.items():
    key = None if weights is None else tuple(float(w) for w in weights)
    if key in seen:
      msg = (
        f"state_weight_profiles: {label!r} and {seen[key]!r} resolve to the same weights; the "
        f"second row-set would duplicate the first and be counted as diversity."
      )
      raise ValueError(msg)
    seen[key] = label
  return resolved


def _resolve_git_provenance(
  git_sha: str | None,
  git_provenance_source: str | None,
) -> tuple[str, str]:
  """Resolve the recorded git SHA and the label for where it came from.

  An explicit ``git_sha`` is kept. Its source is ``"argument"`` unless the
  caller already passed ``git_provenance_source``. When ``git_sha`` is
  ``None``, both values come from ``aminx.agent.provenance.capture``.
  """
  if git_sha is not None:
    source = "argument" if git_provenance_source is None else git_provenance_source
    return git_sha, source
  from aminx.agent.provenance import capture  # noqa: PLC0415

  info = capture()
  sha = info.get("sha")
  source = info.get("provenance_source")
  resolved_sha = sha if isinstance(sha, str) and sha else "unknown"
  resolved_source = source if isinstance(source, str) and source else "unknown"
  return resolved_sha, resolved_source


# Families whose campaign rows run a family driver rather than the stock MPNN path.
_DRIVER_ARM_FAMILIES = (
  "thermompnn",
  "pottsmpnn",
  "protonpottsmpnn",
  "lasermpnn",
  "caliby",
  "fampnn",
)


def plan_campaign_manifest(  # noqa: PLR0915
  *,
  base_spec: SamplingSpecification,
  campaign_id: str,
  designs_per_library_type: int,
  samples_chunk_size: int,
  output_root: str | Path,
  fixed_arms: Mapping[str, Any] | None = None,
  state_weight_profiles: Mapping[str, Any] | Sequence[str] = ("equal",),
  backends: Sequence[str | BackendArmSpec] | None = None,
  campaign_output_mode: str | None = None,
  return_logits: bool | None = None,
  allow_logits_in_campaign: bool | None = None,
  logits_memory_budget_mb: int | None = None,
  omit_aa: Sequence[str] | str | None = None,
  omit_aa_per_position: Mapping[int, str] | str | Path | None = None,
  planner_version: str = "planner_v1",
  dataset_fingerprint: str = "unknown",
  environment_image: str = "unknown",
  git_sha: str | None = None,
  git_provenance_source: str | None = None,
  config_hash: str = "unknown",
) -> list[dict[str, Any]]:
  """Plan campaign rows for all library/fixed-arm/profile combinations.

  .. deprecated::
    **Frozen / deprecated legacy planner (#3984).** New campaigns should plan via
    :func:`xtrax.campaign.plan_campaign` (content-addressed, arm-insertion-stable rows)
    and bridge into ``aminx`` through :mod:`aminx.host.xtrax_campaign`
    (:func:`~aminx.host.xtrax_campaign.rows_from_xtrax`,
    :func:`~aminx.host.xtrax_campaign.spec_from_xtrax_row`,
    :func:`~aminx.host.xtrax_campaign.attach_client_input_hashes`,
    :func:`~aminx.host.xtrax_campaign.make_aminx_unit_fn`, and
    :func:`~aminx.host.xtrax_campaign.audit_aminx_campaign_seed_policy`).
    This legacy entrypoint is retained unmodified for existing manifests and S0/S1
    backward-compatibility goldens; do not add new features here.

  Parameters
  ----------
  base_spec : SamplingSpecification
    Parameter ``base_spec``.
  campaign_id : str
    Parameter ``campaign_id``.
  designs_per_library_type : int
    Parameter ``designs_per_library_type``.
  samples_chunk_size : int
    Parameter ``samples_chunk_size``.
  output_root : str | Path
    Parameter ``output_root``.
  fixed_arms : Mapping[str, Any] | None
    Parameter ``fixed_arms``.
  state_weight_profiles : Mapping[str, Any] | Sequence[str]
    Parameter ``state_weight_profiles``.
  backends : Sequence[str | BackendArmSpec] | None
    Parameter ``backends``.
  campaign_output_mode : str | None
    Campaign output structure: ``"sequences"`` (default, ``return_logits=False``) or
    ``"sequences_and_logits"`` (sets ``return_logits=True`` and
    ``allow_logits_in_campaign=True``; requires positive ``logits_memory_budget_mb``).
  return_logits : bool | None
    Explicit override for ``SamplingSpecification.return_logits``.
  allow_logits_in_campaign : bool | None
    Explicit override for ``SamplingSpecification.allow_logits_in_campaign``.
  logits_memory_budget_mb : int | None
    Maximum per-unit memory budget in MB (> 0) for storing logits when enabled.
  omit_aa : Sequence[str] | str | None
    Optional global amino acid letters to omit at designed positions.
  omit_aa_per_position : Mapping[int, str] | str | Path | None
    Optional per-position omit mapping (0-based residue index -> letters), JSON string, or JSON file path.
  planner_version : str
    Parameter ``planner_version``.
  dataset_fingerprint : str
    Parameter ``dataset_fingerprint``.
  environment_image : str
    Parameter ``environment_image``.
  git_sha : str | None
    Parameter ``git_sha``.
  git_provenance_source : str | None
    Parameter ``git_provenance_source``.
  config_hash : str
    Parameter ``config_hash``.

  Returns
  -------
  list[dict[str, Any]]
    Result of ``plan_campaign_manifest``.
  """
  resolved_sha, resolved_source = _resolve_git_provenance(git_sha, git_provenance_source)
  if designs_per_library_type <= 0:
    msg = "designs_per_library_type must be positive."
    raise ValueError(msg)
  if samples_chunk_size <= 0:
    msg = "samples_chunk_size must be positive."
    raise ValueError(msg)

  resolved_return_logits, resolved_allow_logits, resolved_logits_budget = (
    _resolve_campaign_output_settings(
      base_spec,
      campaign_output_mode=campaign_output_mode,
      return_logits=return_logits,
      allow_logits_in_campaign=allow_logits_in_campaign,
      logits_memory_budget_mb=logits_memory_budget_mb,
    )
  )

  # `{}` is a contradiction, not a default. Distinct from `None` ("I did not ask for fixing"),
  # which yields the no-arm row-set below. The predecessor silently returned ZERO rows for an
  # empty policy set: the policy loop was outermost, so the body never ran, and
  # validate_manifest_rows then skipped every check because its own guard is
  # `if required_fixed_policies:`. An empty manifest is not a plan.
  if fixed_arms is not None and not fixed_arms:
    msg = (
      "fixed_arms is an empty mapping, which asks for arms and then supplies none. Pass "
      "fixed_arms=None to design every residue (the default), or supply at least one "
      "label -> 1-D canonical fixed_mask."
    )
    raise ValueError(msg)

  # The no-arm sentinel. `_NO_ARM` keeps the row's fixed_policy field non-empty so
  # validate_manifest_rows' existing emptiness check still means something, and keeps
  # "nothing fixed" a first-class, nameable arm rather than an absence.
  arms: Mapping[str, Any] = fixed_arms if fixed_arms is not None else {_NO_ARM: None}
  # Length comes from base_spec.max_length: the dataset op pads to it (prep.py:117), and
  # _prepare_fixed_controls sizes the mask against the PARSED structure. The planner parses
  # nothing, so this is the only length it can honestly use.
  _validate_max_length(base_spec.max_length)
  arm_length = (
    base_spec.max_length if base_spec.max_length is not None else _default_campaign_max_length()
  )
  resolved_arms = {
    label: _resolve_arm(label, src, length=arm_length) for label, src in arms.items()
  }

  resolved_omit_aa = (
    _parse_omit_aa(omit_aa) if omit_aa is not None else base_spec.run_spec.sampling.omit_aa
  )
  resolved_omit_aa_per_position = (
    _parse_omit_aa_per_position(omit_aa_per_position)
    if omit_aa_per_position is not None
    else base_spec.run_spec.sampling.omit_aa_per_position
  )
  if resolved_omit_aa_per_position is not None:
    for pos in resolved_omit_aa_per_position:
      if pos < 0 or pos >= arm_length:
        msg = (
          f"omit_aa_per_position key {pos} is outside 0..{arm_length - 1} "
          f"(max_length={arm_length})."
        )
        raise _OmitAaError(msg)

  resolved_profiles = _resolve_state_weight_profiles(state_weight_profiles)

  resolved_backends: list[BackendArmSpec | None]
  if backends is None:
    resolved_backends = [None]
  else:
    if len(backends) == 0:
      msg = "backends cannot be an empty sequence; pass backends=None for single-backend default."
      raise ValueError(msg)
    norm_arms = [normalize_backend_arm(b) for b in backends]
    seen_arm_ids: set[str] = set()
    for b_arm in norm_arms:
      if b_arm.arm_id in seen_arm_ids:
        msg = f"Duplicate backend arm_id in backends: {b_arm.arm_id!r}"
        raise ValueError(msg)
      seen_arm_ids.add(b_arm.arm_id)
    resolved_backends = list(norm_arms)

  for backend_arm in resolved_backends:
    _refuse_unsupported_omit_per_position(
      backend_arm.model_family if backend_arm is not None else base_spec.model_family,
      resolved_omit_aa_per_position,
    )

  output_root_path = Path(output_root)
  rows: list[dict[str, Any]] = []
  job_index = 0

  for backend_arm in resolved_backends:
    arm_family = backend_arm.model_family if backend_arm is not None else base_spec.model_family
    is_driver_arm = arm_family in _DRIVER_ARM_FAMILIES
    reads_ligand = arm_family == "lasermpnn" and not getattr(base_spec.laser, "ignore_ligand", False)
    if reads_ligand and base_spec.ligand_conditioning is False:
      msg = (
        "ligand_conditioning=False is not applied to a lasermpnn campaign arm, which reads the "
        "structure's ligand. Remove the ligand_conditioning key: a specification from an "
        "earlier version holds false and did read the ligand. To leave the ligand out, which "
        "changes the results, sample through the Python API with laser.ignore_ligand=True."
      )
      raise ValueError(msg)
    conditioning_pairs = (
      ((False, False),)
      if is_driver_arm
      else ((False, False), (False, True), (True, False), (True, True))
    )
    for fixed_policy, (arm_mask, arm_tokens) in resolved_arms.items():
      for state_weight_profile, profile_weights in resolved_profiles.items():
        for ligand_on, sidechain_on in conditioning_pairs:
          # sidechain_conditioning=True only does anything if the MODEL was built with the
          # side-chain branch (`ligand_mpnn_use_side_chain_context`) -- two switches for one
          # capability (#115). The planner owns the sidechain axis, so it owns the derivation
          # too: a sidechain-on row on a LigandMPNN model states the model-level flag in its
          # own sampling_spec rather than relying on prep.py to imply it at load time. (prep
          # still implies it, so sampled output is unchanged; this makes the manifest
          # self-describing and lets the knob harness observe it.) An EXPLICIT caller value is
          # never overridden -- a contradiction (False with sidechain on) still raises in
          # prep_protein_stream_and_model. No CLI flag is exposed for it on purpose: the 2x2
          # grid always contains both a sidechain-on and a sidechain-off row, and True would
          # crash the off rows (the branch needs atom_37) while False would contradict the
          # on rows, so any explicit campaign-wide value could only be wrong for half the grid.
          eff_family = (
            backend_arm.model_family if backend_arm is not None else base_spec.model_family
          )
          side_chain_context = base_spec.ligand_mpnn_use_side_chain_context
          if sidechain_on and side_chain_context is None and eff_family == "ligandmpnn":
            side_chain_context = True
          backend_overrides: dict[str, Any] = {}
          if backend_arm is not None:
            backend_overrides["checkpoint_id"] = backend_arm.checkpoint_id
            if backend_arm.model_family in (
              "proteinmpnn",
              "ligandmpnn",
              "membrane",
              "pottsmpnn",
              "protonpottsmpnn",
              "lasermpnn",
              "thermompnn",
              "caliby",
              "fampnn",
            ):
              backend_overrides["model_family"] = backend_arm.model_family
            if backend_arm.model_weights is not None:
              backend_overrides["model_weights"] = backend_arm.model_weights
            if backend_arm.model_version is not None:
              backend_overrides["model_version"] = backend_arm.model_version
          spec_variant = replace(
            base_spec,
            inputs=_normalize_inputs(base_spec.inputs),
            campaign_mode=True,
            return_logits=resolved_return_logits,
            allow_logits_in_campaign=resolved_allow_logits,
            logits_memory_budget_mb=resolved_logits_budget,
            # A LASErMPNN row states what its run does with the ligand.
            ligand_conditioning=True if reads_ligand else ligand_on,
            sidechain_conditioning=sidechain_on,
            ligand_mpnn_use_side_chain_context=side_chain_context,
            fixed_mask=arm_mask if arm_mask is not None else base_spec.fixed_mask,
            fixed_tokens=arm_tokens if arm_tokens is not None else base_spec.fixed_tokens,
            state_weights=(
              profile_weights if profile_weights is not None else base_spec.state_weights
            ),
            omit_aa=resolved_omit_aa,
            omit_aa_per_position=resolved_omit_aa_per_position,
            **backend_overrides,
          )
          if arm_family == "thermompnn":
            _refuse_thermompnn_options(spec_variant)
          if is_driver_arm and designs_per_library_type > 1:
            _refuse_unchunkable_designs(spec_variant, str(arm_family), designs_per_library_type)
          for chunk_index, sample_start in enumerate(
            range(0, designs_per_library_type, samples_chunk_size),
          ):
            sample_count = min(samples_chunk_size, designs_per_library_type - sample_start)
            # A family driver draws num_samples designs, so the row states its own share.
            row_variant = (
              replace(spec_variant, num_samples=sample_count) if is_driver_arm else spec_variant
            )
            row = build_manifest_row(
              row_variant,
              campaign_id=campaign_id,
              job_index=job_index,
              chunk_id=chunk_index,
              sample_start=sample_start,
              sample_count=sample_count,
              fixed_policy=fixed_policy,
              state_weight_profile=state_weight_profile,
              planner_version=planner_version,
              dataset_fingerprint=dataset_fingerprint,
              environment_image=environment_image,
              git_sha=resolved_sha,
              git_provenance_source=resolved_source,
              config_hash=config_hash,
              job_id=f"{campaign_id}-job-{job_index}",
              declared_state_weights=profile_weights,
              backend_arm=backend_arm,
            )
            row["output_h5_path"] = _row_output_path(
              output_root_path,
              campaign_id=campaign_id,
              row_hash=row["manifest_row_hash"],
            )
            # Built from dataclasses.fields(), NOT hand-listed. The hand-written 23-key literal
            # this replaces drifted from an 88-field dataclass with nothing enforcing the sync,
            # which is the single root cause of all twelve silently-dropped knobs -- including
            # fixed_mask, i.e. no residue was ever actually held fixed in any produced design.
            # spec_partition raises at import if any field is classified nowhere.
            row["sampling_spec"] = campaign_sampling_spec_payload(
              row_variant,
              campaign_owned={
                "grid_mode": True,
                # The planner owns chunking; the caller's samples_chunk_size is replaced, not
                # dropped -- this row covers exactly sample_count designs.
                "samples_chunk_size": sample_count,
                "job_id": row["job_id"],
                "chunk_id": row["chunk_id"],
                "sample_start": row["sample_start"],
                "sample_count": row["sample_count"],
                "output_path": row["output_h5_path"],
                "output_zarr_path": row["output_h5_path"],
                "output_h5_path": row["output_h5_path"],
              },
            )
            rows.append(row)
          job_index += 1

  validate_manifest_rows(rows)
  return rows


def _thermompnn_score_spec(spec: Any, arm_id: str | None = None) -> Any:  # noqa: ANN401
  """The ddG specification of a ThermoMPNN row, after refusing what it would not carry.

  The row is run as a new ``ScoringSpecification`` that holds only the fields below, so an option
  on the row's sampling specification is refused here or it is lost.

  The arm ``"thermompnn"`` fills in the v1 id for a caller who named none. With weights given by
  path that id is not handed on: the network is read from the weights, and a warning about an
  ignored id is for an id somebody gave.
  """
  _refuse_thermompnn_options(spec)
  checkpoint_id = spec.checkpoint_id
  family_default = _DRIVER_FAMILY_DEFAULTS["thermompnn"][1]
  if arm_id == "thermompnn" and spec.model_local_path and checkpoint_id == family_default:
    checkpoint_id = None
  return ScoringSpecification(
    inputs=spec.inputs,
    model_family="thermompnn",
    checkpoint_id=checkpoint_id,
    thermompnn=spec.thermompnn,
    model_local_path=spec.model_local_path,
    checkpoint_registry_path=spec.checkpoint_registry_path,
    residue_numbering=spec.residue_numbering,
    altloc=spec.altloc,
    output_kind="ddg",
    random_seed=spec.random_seed,
    return_logits=False,
  )


def _scored_thermompnn_structure(result: Any) -> Mapping[str, Any]:  # noqa: ANN401
  """The first scored structure of a row's ``score`` result, or ``ValueError`` when none was."""
  result_map = result if isinstance(result, Mapping) else {}
  structures = result_map.get("structures") or {}
  first = next(iter(structures.values()), {})
  if first.get("arrays", {}).get("ddg") is None:
    skipped = "; ".join(
      f"input {entry['input_index']}: {entry['reason']}"
      for entry in result_map.get("skipped_inputs", ())
    )
    msg = f"No ThermoMPNN structure was scored. {skipped or 'No reason was recorded.'}"
    raise ValueError(msg)
  return first


def _refuse_thermompnn_options(spec: Any) -> None:  # noqa: ANN401
  """Raise when a campaign row sets an option that ThermoMPNN ddG scoring would not apply."""
  driver = _family_driver_for(spec)
  planner_owned = CAMPAIGN_OWNED_KEYS | {"num_samples"}
  found = [
    (name, advice)
    for name, advice in unhonoured_options(driver, spec, "score:ddg")
    if name not in planner_owned
  ]
  if not found:
    return
  names = ", ".join(name for name, _ in found)
  advice = " ".join(f"{name}: {text}" for name, text in found)
  msg = (
    f"thermompnn campaign rows do not apply {names}; the row would ignore it and return results "
    f"as if it were unset. {advice}"
  )
  raise ValueError(msg)


def _refuse_unchunkable_designs(spec: Any, family: str, designs: int) -> None:  # noqa: ANN401
  """Refuse, at planning, a design count that ``family``'s driver cannot number.

  Asks the driver what the run-time check will ask: whether it honours ``num_samples`` and a
  later chunk's ``sample_start``. A driver that does not sample (score only) is left alone.
  """
  driver = _family_driver_for(spec)
  probe = replace(spec, num_samples=designs, sample_start=1)
  if driver is None or not driver.handles(probe, "sample"):
    return
  found = [
    (name, advice)
    for name, advice in unhonoured_options(driver, probe, "sample")
    if name in ("num_samples", "sample_start")
  ]
  if not found:
    return
  advice = " ".join(f"{name}: {text}" for name, text in found)
  msg = (
    f"model_family={family!r} cannot make designs_per_library_type={designs} designs in campaign "
    f"rows. Plan it with designs_per_library_type=1, or make the designs in a direct Python "
    f"call. {advice}"
  )
  raise ValueError(msg)


def write_campaign_manifest(
  *,
  base_spec: SamplingSpecification,
  campaign_id: str,
  manifest_path: str | Path,
  designs_per_library_type: int,
  samples_chunk_size: int,
  output_root: str | Path,
  fixed_arms: Mapping[str, Any] | None = None,
  state_weight_profiles: Mapping[str, Any] | Sequence[str] = ("equal",),
  backends: Sequence[str | BackendArmSpec] | None = None,
  campaign_output_mode: str | None = None,
  return_logits: bool | None = None,
  allow_logits_in_campaign: bool | None = None,
  logits_memory_budget_mb: int | None = None,
  omit_aa: Sequence[str] | str | None = None,
  omit_aa_per_position: Mapping[int, str] | str | Path | None = None,
  planner_version: str = "planner_v1",
  dataset_fingerprint: str = "unknown",
  environment_image: str = "unknown",
  git_sha: str | None = None,
  config_hash: str = "unknown",
) -> Path:
  """Plan rows and write campaign manifest JSON. See `plan_campaign_manifest` for fixed_arms.

  Parameters
  ----------
  base_spec : SamplingSpecification
    Parameter ``base_spec``.
  campaign_id : str
    Parameter ``campaign_id``.
  manifest_path : str | Path
    Parameter ``manifest_path``.
  designs_per_library_type : int
    Parameter ``designs_per_library_type``.
  samples_chunk_size : int
    Parameter ``samples_chunk_size``.
  output_root : str | Path
    Parameter ``output_root``.
  fixed_arms : Mapping[str, Any] | None
    Parameter ``fixed_arms``.
  state_weight_profiles : Mapping[str, Any] | Sequence[str]
    Parameter ``state_weight_profiles``.
  backends : Sequence[str | BackendArmSpec] | None
    Parameter ``backends``.
  campaign_output_mode : str | None
    Campaign output structure (``"sequences"`` or ``"sequences_and_logits"``).
  return_logits : bool | None
    Explicit override for ``SamplingSpecification.return_logits``.
  allow_logits_in_campaign : bool | None
    Explicit override for ``SamplingSpecification.allow_logits_in_campaign``.
  logits_memory_budget_mb : int | None
    Maximum per-unit memory budget in MB (> 0) for storing logits when enabled.
  omit_aa : Sequence[str] | str | None
    Optional global amino acid letters to omit at designed positions.
  omit_aa_per_position : Mapping[int, str] | str | Path | None
    Optional per-position omit mapping (0-based residue index -> letters), JSON string, or JSON file path.
  planner_version : str
    Parameter ``planner_version``.
  dataset_fingerprint : str
    Parameter ``dataset_fingerprint``.
  environment_image : str
    Parameter ``environment_image``.
  git_sha : str | None
    Parameter ``git_sha``.
  config_hash : str
    Parameter ``config_hash``.

  Returns
  -------
  Path
    Result of ``write_campaign_manifest``.
  """
  resolved_sha, resolved_source = _resolve_git_provenance(git_sha, None)
  rows = plan_campaign_manifest(
    base_spec=base_spec,
    campaign_id=campaign_id,
    designs_per_library_type=designs_per_library_type,
    samples_chunk_size=samples_chunk_size,
    output_root=output_root,
    fixed_arms=fixed_arms,
    state_weight_profiles=state_weight_profiles,
    backends=backends,
    campaign_output_mode=campaign_output_mode,
    return_logits=return_logits,
    allow_logits_in_campaign=allow_logits_in_campaign,
    logits_memory_budget_mb=logits_memory_budget_mb,
    omit_aa=omit_aa,
    omit_aa_per_position=omit_aa_per_position,
    planner_version=planner_version,
    dataset_fingerprint=dataset_fingerprint,
    environment_image=environment_image,
    git_sha=resolved_sha,
    git_provenance_source=resolved_source,
    config_hash=config_hash,
  )
  metadata = {
    "campaign_id": campaign_id,
    "planner_version": planner_version,
    "designs_per_library_type": designs_per_library_type,
    "samples_chunk_size": samples_chunk_size,
    "aminx_version": _campaign_aminx_version(),
    "git_sha": resolved_sha,
    "git_provenance_source": resolved_source,
  }
  return write_manifest(manifest_path, rows, metadata=metadata)


def _select_row(
  rows: list[dict[str, Any]],
  *,
  row_index: int | None = None,
  row_hash: str | None = None,
) -> dict[str, Any]:
  if row_hash is not None:
    for row in rows:
      if row.get("manifest_row_hash") == row_hash:
        return row
    msg = f"Manifest row hash not found: {row_hash}"
    raise ValueError(msg)

  resolved_index = 0 if row_index is None else row_index
  if resolved_index < 0 or resolved_index >= len(rows):
    msg = f"Manifest row index out of range: {resolved_index}"
    raise IndexError(msg)
  return rows[resolved_index]


def _already_done_result(
  marker: dict[str, Any],
  *,
  output_h5_path: Path,
  done_marker_path: Path,
  manifest_hash: str,
  input_hash: str,
) -> dict[str, Any]:
  return {
    "status": "already_done",
    "output_h5_path": str(output_h5_path),
    "manifest_row_hash": manifest_hash,
    "done_marker_path": str(done_marker_path),
    "attempt_id": marker.get("attempt_id"),
    "input_hash": input_hash,
    "reuse": {
      "decision": "reused",
      "reason": "stamp_verified",
      "input_hash": input_hash,
      "artifact_digest": marker.get("content_digest_sha256"),
      "stamp_attempt_id": marker.get("attempt_id"),
      "completed_at_unix_s": marker.get("completed_at_unix_s"),
      "adopted_from_v2": bool(marker.get("adopted_from_v2", False)),
    },
  }


def _collect_sink_arrays(
  output_h5_path: Path,
  sample_result: object,
) -> dict[str, np.ndarray]:
  """Extract numpy arrays from a completed row result or Zarr store for UnifiedCampaignSink."""
  arrays: dict[str, np.ndarray] = {}
  if isinstance(sample_result, Mapping):
    structures = sample_result.get("structures")
    if isinstance(structures, Mapping):
      for s_key, s_val in structures.items():
        if isinstance(s_val, Mapping) and isinstance(s_val.get("arrays"), Mapping):
          for a_name, a_val in s_val["arrays"].items():
            arrays[f"s{s_key}_{a_name}"] = np.asarray(a_val)
    for k, v in sample_result.items():
      if isinstance(v, np.ndarray):
        arrays[str(k)] = v
  if not arrays and output_h5_path.is_dir():
    try:
      import zarr  # noqa: PLC0415

      grp = zarr.open_group(str(output_h5_path), mode="r")
      for arr_key in grp.array_keys():
        arrays[str(arr_key)] = np.asarray(grp[arr_key][...])
      for sub_name in grp.group_keys():
        sub = grp[sub_name]
        for arr_key in sub.array_keys():
          arrays[f"{sub_name}_{arr_key}"] = np.asarray(sub[arr_key][...])
        for chunk_name in sub.group_keys():
          c_grp = sub[chunk_name]
          for arr_key in c_grp.array_keys():
            arrays[f"{sub_name}_{chunk_name}_{arr_key}"] = np.asarray(c_grp[arr_key][...])
    except Exception:  # noqa: BLE001, S110
      pass
  if not arrays:
    arrays["completed"] = np.ones((1,), dtype=np.int32)
  return arrays


_SHAPE_CLASS_UNSET: Any = object()


def run_manifest_row(  # noqa: PLR0915
  manifest_path: str | Path | Sequence[dict[str, Any]],
  *,
  row_index: int | None = None,
  row_hash: str | None = None,
  lock_backend: str = "local_fs",
  distributed_lock_backend: DistributedLockBackend | None = None,
  lock_lease_seconds: int = DEFAULT_LOCK_LEASE_SECONDS,
  heartbeat_interval_seconds: int = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
  unified_sink: UnifiedCampaignSink | None = None,
  sink_root: str | Path | None = None,
  hoisted_executor: HoistedTopologyExecutor | None = None,
  _precomputed_shape_class: Any = _SHAPE_CLASS_UNSET,  # noqa: ANN401
) -> dict[str, Any]:
  """Execute one manifest row through the standard sampling or driver runtime.

  Parameters
  ----------
  manifest_path : str | Path | Sequence[dict[str, Any]]
    Parameter ``manifest_path``.
  row_index : int | None
    Parameter ``row_index``.
  row_hash : str | None
    Parameter ``row_hash``.
  lock_backend : str
    Parameter ``lock_backend``.
  distributed_lock_backend : DistributedLockBackend | None
    Parameter ``distributed_lock_backend``.
  lock_lease_seconds : int
    Parameter ``lock_lease_seconds``.
  heartbeat_interval_seconds : int
    Parameter ``heartbeat_interval_seconds``.
  unified_sink : UnifiedCampaignSink | None, optional
    Optional unified multi-arm sink instance.
  sink_root : str | Path | None, optional
    Optional root directory to initialize a ``UnifiedCampaignSink``.
  hoisted_executor : HoistedTopologyExecutor | None, optional
    Optional shared topology executor for same-topology weight hoisting.

  Returns
  -------
  dict[str, Any]
    Result of ``run_manifest_row``.
  """
  del hoisted_executor
  payload = (
    load_manifest(manifest_path)
    if isinstance(manifest_path, (str, Path))
    else {"rows": list(manifest_path)}
  )
  rows = _manifest_rows(manifest_path)

  row = _select_row(rows, row_index=row_index, row_hash=row_hash)
  row_task = _row_task(row)
  payload_key = "sampling_spec" if row_task is None else "unit_spec"
  sampling_spec_payload = _row_unit_payload(row)
  if not isinstance(sampling_spec_payload, dict):
    msg = f"Manifest row must include a '{payload_key}' object."
    raise TypeError(msg)

  raw_output_path = sampling_spec_payload.get("output_h5_path")
  if raw_output_path is None:
    msg = f"Manifest row {payload_key} must include output_h5_path."
    raise ValueError(msg)
  output_h5_path = Path(raw_output_path).resolve()
  output_h5_path.parent.mkdir(parents=True, exist_ok=True)
  lock_path = _lock_path(output_h5_path)
  done_marker_path = _done_marker_path(output_h5_path)
  manifest_hash = str(row["manifest_row_hash"])

  # Everything that determines this unit's output, hashed up front: reuse is only valid if it matches the stamp.
  input_hash, input_hash_components = compute_unit_input_hash(sampling_spec_payload)
  reuse: dict[str, Any] = {
    "decision": "computed",
    "reason": "no_prior_artifact",
    "input_hash": input_hash,
  }
  compile_telemetry: dict[str, Any] | None = None

  existing_marker = _read_done_marker(done_marker_path)
  marker_needs_replacement = False
  if existing_marker is not None:
    try:
      _validate_done_marker(
        marker=existing_marker,
        marker_path=done_marker_path,
        output_h5_path=output_h5_path,
        manifest_row_hash=manifest_hash,
        input_hash=input_hash,
      )
    except (StaleDoneMarkerSchemaError, InputHashMismatchError):
      marker_needs_replacement = True
    else:
      return _already_done_result(
        existing_marker,
        output_h5_path=output_h5_path,
        done_marker_path=done_marker_path,
        manifest_hash=manifest_hash,
        input_hash=input_hash,
      )
  if not marker_needs_replacement and output_h5_path.exists():
    msg = (
      f"Output file already exists without done marker for manifest row {manifest_hash}: "
      f"{output_h5_path}"
    )
    raise RuntimeError(msg)

  attempt_id = uuid.uuid4().hex
  owner_token = f"{manifest_hash}:{attempt_id}"
  partial_path = _partial_output_path(output_h5_path, attempt_id)
  with _campaign_lock_context(
    lock_backend=lock_backend,
    distributed_lock_backend=distributed_lock_backend,
    lock_key_path=lock_path,
    owner_token=owner_token,
    manifest_row_hash=manifest_hash,
    attempt_id=attempt_id,
    lease_seconds=lock_lease_seconds,
    heartbeat_interval_seconds=heartbeat_interval_seconds,
  ) as heartbeat_errors:
    existing_marker = _read_done_marker(done_marker_path)
    if existing_marker is not None:
      try:
        _validate_done_marker(
          marker=existing_marker,
          marker_path=done_marker_path,
          output_h5_path=output_h5_path,
          manifest_row_hash=manifest_hash,
          input_hash=input_hash,
        )
      except LegacyV2DoneMarkerError as exc:
        logger.warning("Recomputing manifest row %s: %s", manifest_hash, exc)
        reuse = {
          "decision": "recomputed",
          "reason": "legacy_v2_marker",
          "input_hash": input_hash,
          "quarantined": _quarantine_output(
            marker_path=done_marker_path,
            output_h5_path=output_h5_path,
            reason="legacy_v2_marker",
          ),
        }
      except InputHashMismatchError as exc:
        logger.warning("Recomputing manifest row %s: %s", manifest_hash, exc)
        reuse = {
          "decision": "recomputed",
          "reason": "input_hash_mismatch",
          "input_hash": input_hash,
          "stamped_input_hash": existing_marker.get("input_hash"),
          "quarantined": _quarantine_output(
            marker_path=done_marker_path,
            output_h5_path=output_h5_path,
            reason="input_hash_mismatch",
          ),
        }
      except StaleDoneMarkerSchemaError as exc:
        logger.warning(
          "Discarding stale done marker for manifest row %s, recomputing: %s",
          manifest_hash,
          exc,
        )
        _invalidate_stale_output(marker_path=done_marker_path, output_h5_path=output_h5_path)
        reuse = {
          "decision": "recomputed",
          "reason": "stale_marker_schema",
          "input_hash": input_hash,
        }
      else:
        return _already_done_result(
          existing_marker,
          output_h5_path=output_h5_path,
          done_marker_path=done_marker_path,
          manifest_hash=manifest_hash,
          input_hash=input_hash,
        )
    if output_h5_path.exists():
      msg = (
        f"Output file already exists without done marker for manifest row {manifest_hash}: "
        f"{output_h5_path}"
      )
      raise RuntimeError(msg)

    sampling_spec: SamplingSpecification | None = None
    if row_task is None:
      worker_payload = dict(sampling_spec_payload)
      worker_payload["output_path"] = str(partial_path)
      worker_payload["output_zarr_path"] = str(partial_path)
      worker_payload["output_h5_path"] = str(partial_path)
      worker_payload = migrate_removed_spec_keys(worker_payload)
      worker_payload = {
        key: _coerce_field_value(SamplingSpecification, key, value)
        for key, value in worker_payload.items()
      }
      sampling_spec = SamplingSpecification(**worker_payload)
      is_multi_backend_arm = "backend_arm_id" in row
      if not is_multi_backend_arm:
        refuse_driver_family(sampling_spec, surface="campaign")
      _validate_sampling_spec_lengths(
        {
          "max_length": sampling_spec.max_length,
          "fixed_mask": sampling_spec.fixed_mask,
          "fixed_tokens": sampling_spec.fixed_tokens,
          "bias": sampling_spec.bias,
          "tie_group_map": sampling_spec.tie_group_map,
          "tie_weights": sampling_spec.tie_weights,
        },
        row_hash=manifest_hash,
      )

    shape_class = (
      _shape_class_label(row_compile_key(row))
      if _precomputed_shape_class is _SHAPE_CLASS_UNSET
      else _precomputed_shape_class
    )
    first_of_class = shape_class is None or shape_class not in _SEEN_SHAPE_CLASSES
    # Count this unit's backend compiles with xtrax's counter (#3510); closed as soon as the
    # executor returns, and in ``finally`` on failure.
    compile_scope = ExitStack()
    is_multistate_poe_row = sampling_spec is not None and (
      isinstance(sampling_spec.inputs, (list, tuple)) and len(sampling_spec.inputs) > 1
    )
    try:
      compile_stats = compile_scope.enter_context(count_backend_compiles())
      if row_task == SCORE_CONDITIONALS_TASK:
        # Teacher-forced conditional logits under K explicit masks (#3486); writes its own store
        # at partial_path, committed below exactly as a sampling store is.
        from aminx.host.campaign_score import execute_score_conditionals_unit  # noqa: PLC0415

        sample_result = execute_score_conditionals_unit(sampling_spec_payload, partial_path)
      elif row_task == PACK_RESIDUES_TASK:
        # Single/multi-residue side-chain packing with other coordinates held bitwise (#3492).
        from aminx.host.campaign_pack import execute_pack_residues_unit  # noqa: PLC0415

        sample_result = execute_pack_residues_unit(sampling_spec_payload, partial_path)
      elif sampling_spec is None:  # pragma: no cover - _row_task refuses unknown tasks
        msg = f"no executor for task {row_task!r}"
        raise RuntimeError(msg)
      elif sampling_spec.model_family == "thermompnn":
        score_spec = _thermompnn_score_spec(sampling_spec, row.get("backend_arm_id"))
        sample_result = score(score_spec)
        thermo_drv = FAMILY_DRIVERS.get("thermompnn")
        first_struct = _scored_thermompnn_structure(sample_result)
        thermo_drv.write_outputs(
          partial_path,
          first_struct["arrays"],
          structure_id=str(first_struct.get("structure_id", "structure_0")),
        )
      elif is_multistate_poe_row:
        sample_result = sample_multistate_poe_campaign_row(sampling_spec)
      else:
        sample_result = sample(sampling_spec)
      compile_scope.close()
      compile_telemetry = {
        "schema_version": COMPILE_TELEMETRY_SCHEMA_VERSION,
        "shape_class": shape_class,
        "backend_compiles": int(compile_stats.count),
        "backend_compile_seconds": float(compile_stats.seconds),
        "shape_classes_seen_before_in_process": len(_SEEN_SHAPE_CLASSES),
        "first_unit_of_class_in_process": first_of_class,
        "jax_compilation_cache": jax_compilation_cache_setting(),
      }
      if heartbeat_errors:
        msg = (
          f"Lock heartbeat failed while executing manifest row {manifest_hash}: "
          f"{heartbeat_errors[0]}"
        )
        raise RuntimeError(msg) from heartbeat_errors[0]
      if not partial_path.exists():
        msg = f"Worker did not produce expected partial output store: {partial_path}"
        raise RuntimeError(msg)
      row_git_sha, row_git_source = _row_git_provenance(row)
      _stamp_zarr_root_attrs(
        partial_path,
        aminx_version=_campaign_aminx_version(),
        git_sha=row_git_sha,
        git_provenance_source=row_git_source,
      )
      fsync_tree(partial_path)
      content_digest_sha256 = zarr_content_digest(partial_path)
      partial_path.replace(output_h5_path)
      fsync_directory(output_h5_path.parent)
      _write_done_marker(
        marker_path=done_marker_path,
        output_h5_path=output_h5_path,
        manifest_row_hash=manifest_hash,
        attempt_id=attempt_id,
        content_digest_sha256=content_digest_sha256,
        lock_backend=lock_backend,
        input_hash=input_hash,
        input_hash_components=input_hash_components,
        compile_telemetry=compile_telemetry,
      )
      reuse["artifact_digest"] = content_digest_sha256
      if shape_class is not None:
        _SEEN_SHAPE_CLASSES.add(shape_class)
    finally:
      compile_scope.close()
      if partial_path.exists():
        shutil.rmtree(partial_path)

  active_sink = unified_sink
  if active_sink is None and sink_root is not None:
    sink_git_sha, _ = _row_git_provenance(row)
    active_sink = UnifiedCampaignSink(
      sink_root,
      campaign_id=str(row.get("campaign_id") or payload.get("campaign_id") or "campaign"),
      git_sha=sink_git_sha,
    )
  if active_sink is not None:
    sink_family = (
      sampling_spec.model_family
      if sampling_spec is not None
      else sampling_spec_payload.get("model_family")
    )
    sink_checkpoint = (
      sampling_spec.checkpoint_id
      if sampling_spec is not None
      else sampling_spec_payload.get("checkpoint_id")
    )
    arm_id = str(row.get("backend_arm_id") or row.get("label") or sink_family or "default")
    sink_arrays = _collect_sink_arrays(output_h5_path, sample_result)
    active_sink.write_arm_results(
      arm_id=arm_id,
      model_family=str(sink_family or "proteinmpnn"),
      checkpoint_id=str(sink_checkpoint or ""),
      manifest_row_hash=manifest_hash,
      records=[
        {
          "arm_id": arm_id,
          "manifest_row_hash": manifest_hash,
          "status": "completed",
        },
      ],
      arrays=sink_arrays,
    )

  result_payload = (
    dict(sample_result) if isinstance(sample_result, dict) else {"sample_result": sample_result}
  )
  result_payload.update(
    {
      "status": str(result_payload.get("status", "completed")),
      "output_h5_path": str(output_h5_path),
      "manifest_row_hash": manifest_hash,
      "attempt_id": attempt_id,
      "done_marker_path": str(done_marker_path),
      "lock_backend": lock_backend,
      "input_hash": input_hash,
      "reuse": reuse,
      "compile_telemetry": compile_telemetry,
    },
  )
  return result_payload


def _manifest_rows(
  manifest_path: str | Path | Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
  if isinstance(manifest_path, (str, Path)):
    payload = load_manifest(manifest_path)
    rows = payload["rows"]
  else:
    rows = list(manifest_path)
  if not isinstance(rows, list):  # pragma: no cover - guarded by load_manifest
    msg = "Manifest rows payload must be a list."
    raise TypeError(msg)
  normalized_rows: list[dict[str, Any]] = []
  for row in rows:
    if not isinstance(row, dict):  # pragma: no cover - guarded by load_manifest
      msg = "Manifest rows must be JSON objects."
      raise TypeError(msg)
    normalized_rows.append(row)
  return normalized_rows


def _open_execute_sink(
  manifest_path: str | Path | Sequence[dict[str, Any]],
  rows: Sequence[Mapping[str, Any]],
  sink_root: str | Path,
) -> UnifiedCampaignSink:
  """Initialize a ``UnifiedCampaignSink`` for ``execute_manifest`` with resolved git provenance."""
  meta: Mapping[str, Any] = {}
  cid: Any = None
  if isinstance(manifest_path, (str, Path)):
    manifest_payload = load_manifest(manifest_path)
    raw_meta = manifest_payload.get("metadata")
    if isinstance(raw_meta, Mapping):
      meta = raw_meta
    cid = manifest_payload.get("campaign_id") or meta.get("campaign_id")
  if not cid and rows:
    cid = rows[0].get("campaign_id")
  meta_sha = meta.get("git_sha") if isinstance(meta.get("git_sha"), str) else None
  meta_source = (
    meta.get("git_provenance_source")
    if isinstance(meta.get("git_provenance_source"), str)
    else None
  )
  sink_git_sha, _ = _row_git_provenance(
    rows[0] if rows else {},
    fallback_sha=meta_sha,
    fallback_source=meta_source,
  )
  return UnifiedCampaignSink(
    sink_root,
    campaign_id=str(cid or "campaign"),
    git_sha=sink_git_sha,
  )


def execute_manifest(
  manifest_path: str | Path | Sequence[dict[str, Any]],
  *,
  row_hashes: Sequence[str] | None = None,
  continue_on_error: bool = False,
  lock_backend: str = "local_fs",
  distributed_lock_backend: DistributedLockBackend | None = None,
  lock_lease_seconds: int = DEFAULT_LOCK_LEASE_SECONDS,
  heartbeat_interval_seconds: int = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
  unified_sink: UnifiedCampaignSink | None = None,
  sink_root: str | Path | None = None,
  hoisted_executor: HoistedTopologyExecutor | None = None,
  group_by_shape_class: bool = True,
) -> dict[str, Any]:
  """Execute all (or selected) manifest rows and return a structured summary.

  Rows run grouped by compile shape class (``row_compile_key``), classes in order of first
  appearance and rows in manifest order within a class, so each class compiles once per process
  (#3510). Ordering changes nothing else: each row keeps its own lock, done marker and input-hash
  reuse check, and ``row_results`` is reported in manifest order. With ``continue_on_error=False``
  the row that stops the run is the first failure in execution order, which can differ from the
  first failing row in manifest order. ``group_by_shape_class=False`` restores manifest order.

  Grouping acts within one call's row selection. A job array that shards rows by index or hash
  compiles every class present in each shard; shard by ``row_compile_key`` to compile each class
  in one task.

  Parameters
  ----------
  manifest_path : str | Path | Sequence[dict[str, Any]]
    Parameter ``manifest_path``.
  row_hashes : Sequence[str] | None
    Parameter ``row_hashes``.
  continue_on_error : bool
    Parameter ``continue_on_error``.
  lock_backend : str
    Parameter ``lock_backend``.
  distributed_lock_backend : DistributedLockBackend | None
    Parameter ``distributed_lock_backend``.
  lock_lease_seconds : int
    Parameter ``lock_lease_seconds``.
  heartbeat_interval_seconds : int
    Parameter ``heartbeat_interval_seconds``.
  unified_sink : UnifiedCampaignSink | None, optional
    Optional unified campaign sink instance.
  sink_root : str | Path | None, optional
    Optional directory root for a ``UnifiedCampaignSink``.
  hoisted_executor : HoistedTopologyExecutor | None, optional
    Optional ``HoistedTopologyExecutor`` for weight hoisting across same-topology checkpoints.
  group_by_shape_class : bool, optional
    Execute rows grouped by compile shape class. Default True.

  Returns
  -------
  dict[str, Any]
    Result of ``execute_manifest``. ``shape_classes`` summarizes compiles per class: the first
    unit's backend compiles and the total over later units (0 when the class is warm).
  """
  rows = _manifest_rows(manifest_path)
  requested_hashes = tuple(row_hashes or ())
  requested_hash_set = set(requested_hashes)
  available_hashes = {str(row["manifest_row_hash"]) for row in rows}
  missing_hashes = sorted(requested_hash_set - available_hashes)
  if missing_hashes:
    msg = f"Requested manifest row hashes not found: {missing_hashes}"
    raise ValueError(msg)

  selected_rows = (
    [row for row in rows if str(row["manifest_row_hash"]) in requested_hash_set]
    if requested_hashes
    else rows
  )
  active_executor = hoisted_executor if hoisted_executor is not None else HoistedTopologyExecutor()
  active_sink = unified_sink
  if active_sink is None and sink_root is not None:
    active_sink = _open_execute_sink(manifest_path, rows, sink_root)
  success_statuses = {"ok", "completed", "already_done"}
  results_by_index: dict[int, dict[str, Any]] = {}
  successful_rows = 0
  failed_rows = 0

  keyed = [
    (index, row, _shape_class_label(row_compile_key(row)))
    for index, row in enumerate(selected_rows)
  ]
  if group_by_shape_class:
    class_order: dict[str, int] = {}
    for index, _row, label in keyed:
      class_order.setdefault(label if label is not None else f"__unkeyed_{index}", index)
    execution_order = sorted(
      keyed,
      key=lambda item: (
        class_order[item[2] if item[2] is not None else f"__unkeyed_{item[0]}"],
        item[0],
      ),
    )
  else:
    execution_order = keyed

  for index, row, shape_class in execution_order:
    row_hash = str(row["manifest_row_hash"])
    try:
      result = run_manifest_row(
        manifest_path,
        row_hash=row_hash,
        lock_backend=lock_backend,
        distributed_lock_backend=distributed_lock_backend,
        lock_lease_seconds=lock_lease_seconds,
        heartbeat_interval_seconds=heartbeat_interval_seconds,
        unified_sink=active_sink,
        hoisted_executor=active_executor,
        _precomputed_shape_class=shape_class,
      )
      row_status = str(result.get("status", "completed"))
      results_by_index[index] = {
        "manifest_row_hash": row_hash,
        "status": row_status,
        "output_h5_path": result.get("output_h5_path"),
        "reuse": result.get("reuse"),
        "shape_class": shape_class,
        "execution_position": len(results_by_index),
        "compile_telemetry": result.get("compile_telemetry"),
      }
      if row_status in success_statuses:
        successful_rows += 1
      else:
        failed_rows += 1
    except Exception as exc:
      failed_rows += 1
      results_by_index[index] = {
        "manifest_row_hash": row_hash,
        "status": "error",
        "error": str(exc),
        "shape_class": shape_class,
        "execution_position": len(results_by_index),
      }
      if not continue_on_error:
        msg = f"Execution failed for manifest row {row_hash}: {exc}"
        raise RuntimeError(msg) from exc

  row_results = [results_by_index[index] for index in sorted(results_by_index)]
  return {
    "schema_version": "campaign_execute_report_v1",
    "manifest_path": (
      str(Path(manifest_path).resolve())
      if isinstance(manifest_path, (str, Path))
      else "<in-memory>"
    ),
    "selected_rows": len(selected_rows),
    "successful_rows": successful_rows,
    "failed_rows": failed_rows,
    "reused_rows": sum(
      1 for r in row_results if (r.get("reuse") or {}).get("decision") == "reused"
    ),
    "recomputed_rows": sum(
      1 for r in row_results if (r.get("reuse") or {}).get("decision") == "recomputed"
    ),
    "hoisted_compiles": active_executor.total_compiles(),
    "shape_classes": _summarize_shape_classes(row_results),
    "row_results": row_results,
  }


def _summarize_shape_classes(row_results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
  """Per shape class: rows computed, first computed unit's compiles, compiles over later units."""
  summary: dict[str, dict[str, Any]] = {}
  for result in sorted(row_results, key=lambda r: r.get("execution_position", 0)):
    telemetry = result.get("compile_telemetry")
    label = result.get("shape_class")
    if label is None or not isinstance(telemetry, Mapping):
      continue
    entry = summary.setdefault(
      str(label),
      {
        "shape_class": label,
        "computed_rows": 0,
        "first_unit_compiles": None,
        "later_unit_compiles": 0,
      },
    )
    compiles = int(telemetry.get("backend_compiles", 0))
    if entry["computed_rows"] == 0:
      entry["first_unit_compiles"] = compiles
    else:
      entry["later_unit_compiles"] += compiles
    entry["computed_rows"] += 1
  return list(summary.values())


def adopt_legacy_done_markers(
  manifest_path: str | Path,
  *,
  row_hashes: Sequence[str] | None = None,
  dry_run: bool = False,
) -> dict[str, Any]:
  """Upgrade valid v2 done markers to v3 so their outputs are reused instead of recomputed.

  Parameters
  ----------
  manifest_path : str | Path
    Parameter ``manifest_path``.
  row_hashes : Sequence[str] | None
    Parameter ``row_hashes``.
  dry_run : bool
    Parameter ``dry_run``.

  Returns
  -------
  dict[str, Any]
    Result of ``adopt_legacy_done_markers``.
  """
  rows = _manifest_rows(manifest_path)
  wanted = set(row_hashes or ())
  entries: list[dict[str, Any]] = []
  for row in rows:
    row_hash = str(row["manifest_row_hash"])
    if wanted and row_hash not in wanted:
      continue
    entry: dict[str, Any] = {"manifest_row_hash": row_hash, "adopted": False}
    entries.append(entry)
    spec_payload = _row_unit_payload(row)
    raw_output = spec_payload.get("output_h5_path") if isinstance(spec_payload, dict) else None
    if raw_output is None:
      entry["skipped"] = "no_output_path"
      continue
    output_h5_path = Path(raw_output).resolve()
    marker_path = _done_marker_path(output_h5_path)
    entry["output_h5_path"] = str(output_h5_path)
    marker = _read_done_marker(marker_path)
    if marker is None:
      entry["skipped"] = "no_marker"
    elif marker.get("schema_version") == DONE_MARKER_SCHEMA_VERSION:
      entry["skipped"] = "already_v3"
    elif marker.get("schema_version") != LEGACY_DONE_MARKER_SCHEMA_VERSION:
      entry["skipped"] = f"not_v2:{marker.get('schema_version')}"
    elif marker.get("manifest_row_hash") != row_hash:
      entry["skipped"] = "manifest_row_hash_mismatch"
    elif not output_h5_path.exists():
      entry["skipped"] = "output_missing"
    elif zarr_content_digest(output_h5_path) != marker.get("content_digest_sha256"):
      entry["skipped"] = "artifact_digest_mismatch"
    elif not altloc_leaves_unchanged(
      _normalize_inputs(spec_payload.get("inputs") or []),
      spec_payload.get("altloc") or "first",
    ):
      # A v2 marker predates the altloc repair: its output read the last position.
      entry["skipped"] = "altloc_last_position_output"
    elif (spec_payload.get("residue_reading") or "unknown") != "unknown":
      # A v2 marker predates the setting: its output kept every residue.
      entry["skipped"] = "residue_reading_output"
    elif not numbering_leaves_unchanged(
      _normalize_inputs(spec_payload.get("inputs") or []),
      resolve_residue_numbering(
        spec_payload.get("residue_numbering"), spec_payload.get("model_family"),
      ),
    ):
      # A v2 marker predates the setting: its output used the printed numbers.
      entry["skipped"] = "pdb_number_output"
    else:
      try:
        input_hash, components = compute_unit_input_hash(spec_payload)
      except InputHashUnavailableError as exc:
        entry["skipped"] = f"input_hash_unavailable: {exc}"
        continue
      entry["input_hash"] = input_hash
      if not dry_run:
        backup = marker_path.with_name(marker_path.name + ".v2.bak")
        marker_path.replace(backup)
        _write_done_marker(
          marker_path=marker_path,
          output_h5_path=output_h5_path,
          manifest_row_hash=row_hash,
          attempt_id=str(marker.get("attempt_id", "adopted")),
          content_digest_sha256=str(marker["content_digest_sha256"]),
          lock_backend=str(marker.get("lock_backend", "local_fs")),
          input_hash=input_hash,
          input_hash_components=components,
          adopted_from=marker,
          completed_at_unix_s=marker.get("completed_at_unix_s"),
        )
        entry["backup"] = str(backup)
      entry["adopted"] = True
  return {
    "schema_version": ADOPT_LEGACY_REPORT_SCHEMA_VERSION,
    "manifest_path": str(Path(manifest_path).resolve()),
    "dry_run": dry_run,
    "selected_rows": len(entries),
    "adopted_rows": sum(1 for e in entries if e["adopted"]),
    "skipped_rows": sum(1 for e in entries if not e["adopted"]),
    "rows": entries,
  }


def plan_scale_ramp(
  *,
  base_spec: SamplingSpecification,
  campaign_id: str,
  manifest_dir: str | Path,
  output_root: str | Path,
  stage_designs_per_library_type: Sequence[int],
  samples_chunk_size: int,
  fixed_arms: Mapping[str, Any] | None = None,
  state_weight_profiles: Mapping[str, Any] | Sequence[str] = ("equal",),
  backends: Sequence[str | BackendArmSpec] | None = None,
  campaign_output_mode: str | None = None,
  return_logits: bool | None = None,
  allow_logits_in_campaign: bool | None = None,
  logits_memory_budget_mb: int | None = None,
  omit_aa: Sequence[str] | str | None = None,
  omit_aa_per_position: Mapping[int, str] | str | Path | None = None,
  planner_version: str = "planner_v1",
  dataset_fingerprint: str = "unknown",
  environment_image: str = "unknown",
  git_sha: str | None = None,
  config_hash: str = "unknown",
) -> dict[str, Any]:
  """Create staged manifests for pilot-to-scale rollout.

  Parameters
  ----------
  base_spec : SamplingSpecification
    Parameter ``base_spec``.
  campaign_id : str
    Parameter ``campaign_id``.
  manifest_dir : str | Path
    Parameter ``manifest_dir``.
  output_root : str | Path
    Parameter ``output_root``.
  stage_designs_per_library_type : Sequence[int]
    Parameter ``stage_designs_per_library_type``.
  samples_chunk_size : int
    Parameter ``samples_chunk_size``.
  fixed_arms : Mapping[str, Any] | None
    Parameter ``fixed_arms``.
  state_weight_profiles : Mapping[str, Any] | Sequence[str]
    Parameter ``state_weight_profiles``.
  backends : Sequence[str | BackendArmSpec] | None
    Parameter ``backends``.
  campaign_output_mode : str | None
    Campaign output structure (``"sequences"`` or ``"sequences_and_logits"``).
  return_logits : bool | None
    Explicit override for ``SamplingSpecification.return_logits``.
  allow_logits_in_campaign : bool | None
    Explicit override for ``SamplingSpecification.allow_logits_in_campaign``.
  logits_memory_budget_mb : int | None
    Maximum per-unit memory budget in MB (> 0) for storing logits when enabled.
  omit_aa : Sequence[str] | str | None
    Optional global amino acid letters to omit at designed positions.
  omit_aa_per_position : Mapping[int, str] | str | Path | None
    Optional per-position omit mapping (0-based residue index -> letters), JSON string, or JSON file path.
  planner_version : str
    Parameter ``planner_version``.
  dataset_fingerprint : str
    Parameter ``dataset_fingerprint``.
  environment_image : str
    Parameter ``environment_image``.
  git_sha : str | None
    Parameter ``git_sha``.
  config_hash : str
    Parameter ``config_hash``.

  Returns
  -------
  dict[str, Any]
    Result of ``plan_scale_ramp``.
  """
  if not stage_designs_per_library_type:
    msg = "stage_designs_per_library_type must contain at least one stage."
    raise ValueError(msg)
  stage_sizes = tuple(int(size) for size in stage_designs_per_library_type)
  if any(size <= 0 for size in stage_sizes):
    msg = "All stage designs_per_library_type values must be positive."
    raise ValueError(msg)
  if any(current <= previous for previous, current in pairwise(stage_sizes)):
    msg = "Stage sizes must be strictly increasing for ramp planning."
    raise ValueError(msg)

  manifest_dir_path = Path(manifest_dir).resolve()
  output_root_path = Path(output_root).resolve()
  manifest_dir_path.mkdir(parents=True, exist_ok=True)
  output_root_path.mkdir(parents=True, exist_ok=True)

  stages: list[ScaleStageResult] = []
  for stage_index, designs_per_library_type in enumerate(stage_sizes):
    stage_campaign_id = f"{campaign_id}-dpl-{designs_per_library_type}"
    stage_manifest_path = manifest_dir_path / f"{stage_campaign_id}.manifest.json"
    stage_output_root = output_root_path / f"dpl_{designs_per_library_type}"
    write_campaign_manifest(
      base_spec=base_spec,
      campaign_id=stage_campaign_id,
      manifest_path=stage_manifest_path,
      designs_per_library_type=designs_per_library_type,
      samples_chunk_size=samples_chunk_size,
      output_root=stage_output_root,
      fixed_arms=fixed_arms,
      state_weight_profiles=state_weight_profiles,
      backends=backends,
      campaign_output_mode=campaign_output_mode,
      return_logits=return_logits,
      allow_logits_in_campaign=allow_logits_in_campaign,
      logits_memory_budget_mb=logits_memory_budget_mb,
      omit_aa=omit_aa,
      omit_aa_per_position=omit_aa_per_position,
      planner_version=planner_version,
      dataset_fingerprint=dataset_fingerprint,
      environment_image=environment_image,
      git_sha=git_sha,
      config_hash=config_hash,
    )
    stages.append(
      {
        "stage_index": stage_index,
        "designs_per_library_type": designs_per_library_type,
        "campaign_id": stage_campaign_id,
        "manifest_path": str(stage_manifest_path),
        "output_root": str(stage_output_root),
      },
    )

  return {
    "schema_version": "campaign_scale_ramp_plan_v1",
    "campaign_id": campaign_id,
    "samples_chunk_size": samples_chunk_size,
    "stages": stages,
    "rollback_triggers": [
      "integrity_failure",
      "determinism_drift",
      "resource_envelope_violation",
      "lock_integrity_anomaly",
    ],
  }


def evaluate_scale_ramp_reports(report_paths: Sequence[str | Path]) -> dict[str, Any]:
  """Evaluate staged gate reports and produce promote/rollback recommendation.

  Parameters
  ----------
  report_paths : Sequence[str | Path]
    Parameter ``report_paths``.

  Returns
  -------
  dict[str, Any]
    Result of ``evaluate_scale_ramp_reports``.
  """
  if not report_paths:
    msg = "At least one gate report path is required for rollout evaluation."
    raise ValueError(msg)

  stage_summaries: list[dict[str, Any]] = []
  rollback_stage_index: int | None = None
  rollback_reasons: set[str] = set()

  for stage_index, report_path in enumerate(report_paths):
    report_payload = json.loads(Path(report_path).read_text(encoding="utf-8"))
    if not isinstance(report_payload, dict):
      msg = f"Gate report at {report_path} must be a JSON object."
      raise TypeError(msg)
    if report_payload.get("schema_version") != "campaign_gate_report_v1":
      msg = (
        f"Unsupported gate report schema at {report_path}: "
        f"{report_payload.get('schema_version')!r}."
      )
      raise ValueError(msg)
    gates = report_payload.get("gates")
    if not isinstance(gates, dict):
      msg = f"Gate report at {report_path} is missing 'gates' object."
      raise TypeError(msg)
    promote = bool(report_payload.get("promote"))
    integrity_failure = not (
      bool(gates.get("zero_crashes"))
      and bool(gates.get("zero_lineage_collisions"))
      and bool(gates.get("metadata_complete"))
      and bool(gates.get("checkpoint_preflight_pass"))
    )
    determinism_drift = not bool(gates.get("determinism_pass"))
    resource_violation = not bool(gates.get("resource_envelope_within_limits"))
    base_payload = report_payload.get("base")
    runtime_issues = (
      base_payload.get("runtime_issues")
      if isinstance(base_payload, dict) and isinstance(base_payload.get("runtime_issues"), list)
      else []
    )
    lock_anomaly = any("lock" in str(issue).lower() for issue in runtime_issues)

    if integrity_failure:
      rollback_reasons.add("integrity_failure")
    if determinism_drift:
      rollback_reasons.add("determinism_drift")
    if resource_violation:
      rollback_reasons.add("resource_envelope_violation")
    if lock_anomaly:
      rollback_reasons.add("lock_integrity_anomaly")

    if not promote and rollback_stage_index is None:
      rollback_stage_index = stage_index

    stage_summaries.append(
      {
        "stage_index": stage_index,
        "report_path": str(Path(report_path).resolve()),
        "manifest_path": report_payload.get("manifest_path"),
        "promote": promote,
        "gate_failures": sorted(
          reason
          for reason, failed in (
            ("integrity_failure", integrity_failure),
            ("determinism_drift", determinism_drift),
            ("resource_envelope_violation", resource_violation),
            ("lock_integrity_anomaly", lock_anomaly),
          )
          if failed
        ),
      },
    )

  promote = rollback_stage_index is None
  return {
    "schema_version": "campaign_scale_ramp_report_v1",
    "promote": promote,
    "rollback_stage_index": rollback_stage_index,
    "rollback_reasons": sorted(rollback_reasons),
    "stages": stage_summaries,
  }


def _row_cell_key(row: dict[str, Any]) -> GateCellKey:
  if _row_task(row) is not None:
    # A task row's cell is its condition: task, label, checkpoint, ligand on/off, sidechain on/off.
    return (
      str(row["task"]),
      str(row.get("label", "")),
      str(row.get("checkpoint_id", "")),
      (),
      (),
      bool(row.get("ligand_conditioning")),
      bool(row.get("sidechain_conditioning")),
    )
  return (
    str(row["fixed_policy"]),
    str(row["state_weight_profile"]),
    str(row["multi_state_strategy"]),
    tuple(str(value) for value in row["temperature"]),
    tuple(str(value) for value in row["backbone_noise"]),
    bool(row["ligand_conditioning"]),
    bool(row["sidechain_conditioning"]),
  )


def _collect_manifest_gate_state(manifest_path: str | Path) -> ManifestGateState:  # noqa: PLR0915
  payload = load_manifest(manifest_path)
  rows = payload["rows"]
  if not isinstance(rows, list):  # pragma: no cover - guarded by load_manifest
    msg = "Manifest rows payload must be a list."
    raise TypeError(msg)
  state = ManifestGateState(
    manifest_path=Path(manifest_path).resolve(),
    total_rows=len(rows),
    completed_rows=0,
    digest_by_hash={},
    cell_to_hashes={},
    metadata_issues=[],
    checkpoint_issues=[],
    runtime_issues=[],
  )
  for row in rows:
    if not isinstance(row, dict):  # pragma: no cover - guarded by load_manifest
      state.metadata_issues.append("Encountered non-object manifest row.")
      continue
    manifest_hash = str(row.get("manifest_row_hash", ""))
    if not manifest_hash:
      state.metadata_issues.append("Manifest row missing manifest_row_hash.")
      continue
    try:
      sampling_spec_payload = _row_unit_payload(row)
    except ValueError as exc:  # unknown task: report the row, keep evaluating the rest
      state.metadata_issues.append(f"Manifest row {manifest_hash}: {exc}")
      continue
    if not isinstance(sampling_spec_payload, dict):
      state.metadata_issues.append(
        f"Manifest row {manifest_hash} is missing its sampling_spec/unit_spec payload.",
      )
      continue
    output_value = sampling_spec_payload.get("output_h5_path")
    if output_value is None:
      state.metadata_issues.append(
        f"Manifest row {manifest_hash} is missing sampling_spec.output_h5_path.",
      )
      continue
    output_h5_path = Path(output_value).resolve()
    # A row committed by `campaign run --pack` carries an xtrax unit record (unit.json) instead
    # of a done marker. Its gate digest is the zarr_content_digest taken at commit, the same
    # algorithm a done marker records, so packed and unpacked reruns compare directly.
    if (output_h5_path / "unit.json").exists():
      # Deferred: pack_shim imports this module.
      from aminx.host.pack_shim import packed_unit_gate_digest  # noqa: PLC0415

      try:
        row_digest = packed_unit_gate_digest(output_h5_path, manifest_row_hash=manifest_hash)
      except (OSError, TypeError, ValueError) as exc:
        state.metadata_issues.append(f"Manifest row {manifest_hash}: {exc}")
        continue
    else:
      done_marker = _read_done_marker(_done_marker_path(output_h5_path))
      if done_marker is None:
        state.metadata_issues.append(
          f"Manifest row {manifest_hash} missing done marker for output {output_h5_path}.",
        )
        continue
      try:
        _validate_done_marker(
          marker=done_marker,
          marker_path=_done_marker_path(output_h5_path),
          output_h5_path=output_h5_path,
          manifest_row_hash=manifest_hash,
        )
      except (OSError, TypeError, ValueError, RuntimeError) as exc:
        state.metadata_issues.append(str(exc))
        continue
      row_digest = str(done_marker["content_digest_sha256"])

    state.completed_rows += 1
    state.digest_by_hash[manifest_hash] = str(row_digest)
    cell_key = _row_cell_key(row)
    state.cell_to_hashes.setdefault(cell_key, set()).add(manifest_hash)

    checkpoint_id = str(row.get("checkpoint_id", "")).strip()
    if not checkpoint_id:
      state.checkpoint_issues.append(f"Manifest row {manifest_hash} has empty checkpoint_id.")

    campaign_mode = bool(sampling_spec_payload.get("campaign_mode"))
    grid_mode = bool(sampling_spec_payload.get("grid_mode"))
    if not campaign_mode or not grid_mode:
      state.runtime_issues.append(
        f"Manifest row {manifest_hash} must run with campaign_mode=True and grid_mode=True.",
      )
    return_logits = bool(sampling_spec_payload.get("return_logits"))
    allow_logits = bool(sampling_spec_payload.get("allow_logits_in_campaign"))
    logits_budget = sampling_spec_payload.get("logits_memory_budget_mb")
    if return_logits and (not allow_logits or logits_budget is None):
      state.runtime_issues.append(
        f"Manifest row {manifest_hash} has invalid campaign logits configuration.",
      )
  return state


def evaluate_campaign_gates(
  manifest_path: str | Path,
  *,
  rerun_manifest_paths: tuple[str | Path, ...] = (),
  require_full_cell_rerun: bool = True,
) -> dict[str, Any]:
  """Evaluate campaign gating status for pilot promotion/rollback decisions.

  Parameters
  ----------
  manifest_path : str | Path
    Parameter ``manifest_path``.
  rerun_manifest_paths : tuple[str | Path, ...]
    Parameter ``rerun_manifest_paths``.
  require_full_cell_rerun : bool
    Parameter ``require_full_cell_rerun``.

  Returns
  -------
  dict[str, Any]
    Result of ``evaluate_campaign_gates``.
  """
  base_state = _collect_manifest_gate_state(manifest_path)
  rerun_reports: list[dict[str, Any]] = []
  mismatched_hashes: set[str] = set()
  full_cell_rerun = False

  for rerun_manifest_path in rerun_manifest_paths:
    rerun_state = _collect_manifest_gate_state(rerun_manifest_path)
    shared_hashes = set(base_state.digest_by_hash).intersection(rerun_state.digest_by_hash)
    matched_hashes = {
      row_hash
      for row_hash in shared_hashes
      if base_state.digest_by_hash[row_hash] == rerun_state.digest_by_hash[row_hash]
    }
    mismatched = shared_hashes - matched_hashes
    mismatched_hashes.update(mismatched)
    if not full_cell_rerun:
      full_cell_rerun = any(
        row_hashes.issubset(matched_hashes) and bool(row_hashes)
        for row_hashes in base_state.cell_to_hashes.values()
      )
    rerun_reports.append(
      {
        "manifest_path": str(rerun_state.manifest_path),
        "total_rows": rerun_state.total_rows,
        "completed_rows": rerun_state.completed_rows,
        "shared_rows": len(shared_hashes),
        "matched_rows": len(matched_hashes),
        "mismatched_rows": len(mismatched),
        "metadata_issues": rerun_state.metadata_issues,
        "checkpoint_issues": rerun_state.checkpoint_issues,
        "runtime_issues": rerun_state.runtime_issues,
      },
    )

  rerun_supplied = bool(rerun_manifest_paths)
  if require_full_cell_rerun:
    determinism_pass = rerun_supplied and not mismatched_hashes and full_cell_rerun
  else:
    determinism_pass = (not mismatched_hashes) and (not rerun_supplied or full_cell_rerun)

  gates = {
    "zero_crashes": base_state.completed_rows == base_state.total_rows,
    "zero_lineage_collisions": True,  # enforced by load_manifest/validate_manifest_rows
    "metadata_complete": len(base_state.metadata_issues) == 0,
    "checkpoint_preflight_pass": len(base_state.checkpoint_issues) == 0,
    "determinism_pass": determinism_pass,
    "resource_envelope_within_limits": len(base_state.runtime_issues) == 0,
  }
  promote = all(gates.values())
  return {
    "schema_version": "campaign_gate_report_v1",
    "manifest_path": str(base_state.manifest_path),
    "promote": promote,
    "gates": gates,
    "base": {
      "total_rows": base_state.total_rows,
      "completed_rows": base_state.completed_rows,
      "metadata_issues": base_state.metadata_issues,
      "checkpoint_issues": base_state.checkpoint_issues,
      "runtime_issues": base_state.runtime_issues,
    },
    "reruns": {
      "required_full_cell_rerun": require_full_cell_rerun,
      "supplied": rerun_supplied,
      "full_cell_rerun": full_cell_rerun,
      "mismatched_row_hashes": sorted(mismatched_hashes),
      "reports": rerun_reports,
    },
  }


def _parse_csv(value: str) -> tuple[str, ...]:
  return tuple(item.strip() for item in value.split(",") if item.strip())


def parse_fixed_arms(values: Sequence[str] | None) -> dict[str, str] | None:
  """Parse repeated ``label=declaration`` into a ``fixed_arms`` mapping.

  Parameters
  ----------
  values : Sequence[str] | None
    Parameter ``values``.

  Returns
  -------
  dict[str, str] | None
    Result of ``parse_fixed_arms``.
  """
  if not values:
    return None
  arms: dict[str, str] = {}
  for raw in values:
    label, sep, path = raw.partition("=")
    label, path = label.strip(), path.strip()
    if not sep or not label or not path:
      msg = (
        f"--fixed-arm expects LABEL=DECLARATION (e.g. --fixed-arm "
        f"catalytic_triad=H38|D73|C143), got {raw!r}. Repeat the flag for additional arms; "
        f"each becomes its own row-set. A .npy mask path also works for large sets."
      )
      raise ValueError(msg)
    if label in arms:
      msg = f"--fixed-arm {label!r} given twice; arm labels must be unique."
      raise ValueError(msg)
    arms[label] = path
  return arms


def _load_campaign_npy(flag: str, path: str | Path) -> np.ndarray:
  source = Path(path)
  if not source.is_file() or source.suffix != ".npy":
    msg = f"{flag} expects a path to an existing .npy file, got {str(path)!r}."
    raise ValueError(msg)
  return np.load(source, allow_pickle=False)


def load_campaign_bias(path: str | Path, *, length: int) -> np.ndarray:
  """Load ``--bias``: a ``(L, 21)`` float ``.npy`` of per-position, per-token logit bias.

  Parameters
  ----------
  path : str | Path
    Parameter ``path``.
  length : int
    Parameter ``length``.

  Returns
  -------
  np.ndarray
    Result of ``load_campaign_bias``.
  """
  bias = np.asarray(_load_campaign_npy("--bias", path), dtype=np.float32)
  if bias.shape != (length, 21):
    msg = (
      f"--bias {str(path)!r} has shape {bias.shape}; expected ({length}, 21): one logit bias "
      f"per position (padded campaign length {length}) and per token (MPNN alphabet, 21)."
    )
    raise ValueError(msg)
  if not np.all(np.isfinite(bias)):
    msg = f"--bias {str(path)!r} contains non-finite values."
    raise ValueError(msg)
  return bias


def load_campaign_tie_group_map(path: str | Path, *, length: int) -> np.ndarray:
  """Load ``--tie-group-map``: a ``(L,)`` non-negative integer ``.npy`` of tie-group ids.

  Parameters
  ----------
  path : str | Path
    Parameter ``path``.
  length : int
    Parameter ``length``.

  Returns
  -------
  np.ndarray
    Result of ``load_campaign_tie_group_map``.
  """
  raw = _load_campaign_npy("--tie-group-map", path)
  if raw.shape != (length,):
    msg = (
      f"--tie-group-map {str(path)!r} has shape {raw.shape}; expected ({length},): one integer "
      f"tie-group id per position (padded campaign length {length})."
    )
    raise ValueError(msg)
  if raw.dtype.kind not in "iu" and not (
    raw.dtype.kind == "f" and np.all(np.isfinite(raw)) and np.all(raw == np.floor(raw))
  ):
    msg = f"--tie-group-map {str(path)!r} must hold integer group ids, got dtype {raw.dtype}."
    raise ValueError(msg)
  groups = raw.astype(np.int32)
  if np.any(groups < 0):
    msg = f"--tie-group-map {str(path)!r} has negative group ids; ids must be >= 0."
    raise ValueError(msg)
  return groups


def campaign_residue_overrides(
  bias_path: str | Path | None,
  tie_group_map_path: str | Path | None,
  max_length: int | None = None,
  *,
  gap_averaging: str | None = None,
  tie_combination: str | None = None,
  tie_weights_path: str | Path | None = None,
) -> dict[str, Any]:
  """``SamplingSpecification`` kwargs for the per-residue and tie options (empty if none given).

  Parameters
  ----------
  bias_path : str | Path | None
    Parameter ``bias_path``.
  tie_group_map_path : str | Path | None
    Parameter ``tie_group_map_path``.
  max_length : int | None
    Campaign padded length; falls back to ``SamplingSpecification.max_length`` (512) when ``None``.
  gap_averaging : str | None
    ``--gap-averaging``: means where a state lacks a position.
  tie_combination : str | None
    ``--tie-combination``: how tied positions combine.
  tie_weights_path : str | Path | None
    ``--tie-weights``: ``(n,)`` float ``.npy``, ``n`` at most the padded length, padded with 1.

  Returns
  -------
  dict[str, Any]
    Result of ``campaign_residue_overrides``.
  """
  _validate_max_length(max_length)
  length = max_length if max_length is not None else _default_campaign_max_length()
  overrides: dict[str, np.ndarray] = {}
  if bias_path is not None:
    overrides["bias"] = load_campaign_bias(bias_path, length=length)
  if tie_group_map_path is not None:
    overrides["tie_group_map"] = load_campaign_tie_group_map(tie_group_map_path, length=length)
  if gap_averaging is not None:
    overrides["gap_averaging"] = gap_averaging
  if tie_combination is not None:
    overrides["tie_combination"] = tie_combination
  if tie_weights_path is not None:
    weights = _load_campaign_npy("--tie-weights", tie_weights_path)
    if weights.ndim != 1 or weights.shape[0] > length:
      msg = (
        f"--tie-weights {str(tie_weights_path)!r} has shape {weights.shape}; expected (n,) with "
        f"n <= the padded campaign length {length}."
      )
      raise ValueError(msg)
    overrides["tie_weights"] = np.pad(
      weights.astype(np.float32), (0, length - weights.shape[0]), constant_values=1.0,
    )
  return overrides


def parse_state_weight_profiles(
  names_csv: str | None,
  declarations: Sequence[str] | None,
) -> dict[str, Any]:
  """Combine ``--state-weight-profiles`` (names) and ``--state-weight-profile`` (LABEL=WEIGHTS).

  Parameters
  ----------
  names_csv : str | None
    Parameter ``names_csv``.
  declarations : Sequence[str] | None
    Parameter ``declarations``.

  Returns
  -------
  dict[str, Any]
    Result of ``parse_state_weight_profiles``.
  """
  declared: dict[str, str] = {}
  for raw in declarations or ():
    label, sep, weights = raw.partition("=")
    label, weights = label.strip(), weights.strip()
    if not sep or not label or not weights:
      msg = (
        f"--state-weight-profile expects LABEL=WEIGHTS (e.g. --state-weight-profile "
        f"pocket_heavy=0.7|0.3; a 1-D .npy path also works), got {raw!r}. Repeat the flag for "
        f"more profiles; each becomes its own row-set."
      )
      raise ValueError(msg)
    if label in declared:
      msg = f"--state-weight-profile {label!r} given twice; profile labels must be unique."
      raise ValueError(msg)
    declared[label] = weights

  if names_csv is None and not declared:
    return {_EQUAL_PROFILE: None}
  profiles: dict[str, Any] = {}
  for name in _parse_csv(names_csv) if names_csv is not None else ():
    if name == _EQUAL_PROFILE:
      profiles[name] = None
    elif name in declared:
      profiles[name] = declared[name]
    else:
      msg = (
        f"--state-weight-profiles names {name!r}, which has no weights. A bare name is a label "
        f"aminx cannot resolve; declare it: --state-weight-profile {name}=0.7|0.3"
      )
      raise ValueError(msg)
  for label, weights in declared.items():
    profiles.setdefault(label, weights)
  return profiles


def _parse_int_csv(value: str) -> tuple[int, ...]:
  parsed: list[int] = []
  for item in value.split(","):
    stripped = item.strip()
    if not stripped:
      continue
    parsed.append(int(stripped))
  return tuple(parsed)


def _emit_json(payload: dict[str, Any], output_path: str | None = None) -> None:
  rendered = json.dumps(payload, sort_keys=True, indent=2)
  if output_path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(rendered + "\n", encoding="utf-8")
  sys.stdout.write(rendered + "\n")


def _add_state_weight_arguments(parser: argparse.ArgumentParser) -> None:
  parser.add_argument(
    "--state-weight-profiles",
    default=None,
    help="Comma-separated profile NAMES; only 'equal' is resolvable by name. Default: equal "
    "(unless --state-weight-profile is given).",
  )
  parser.add_argument(
    "--state-weight-profile",
    action="append",
    default=None,
    metavar="LABEL=WEIGHTS",
    help="Profile LABEL=WEIGHTS, e.g. pocket_heavy=0.7|0.3 (one weight per state; a 1-D .npy "
    "path also works). Reaches each row's sampling_spec state_weights. Repeatable.",
  )


def _add_residue_override_arguments(parser: argparse.ArgumentParser) -> None:
  parser.add_argument(
    "--bias",
    default=None,
    metavar="PATH.npy",
    help="(L, 21) float .npy of per-position, per-token logit bias, applied to every row.",
  )
  parser.add_argument(
    "--tie-group-map",
    "--tie-group",
    dest="tie_group_map",
    default=None,
    metavar="PATH.npy",
    help="(L,) integer .npy of per-position tie-group ids (equal ids are decoded tied), "
    "applied to every row.",
  )
  parser.add_argument(
    "--gap-averaging",
    choices=("present_states", "all_states"),
    default=None,
    help="Means where a state lacks a position (default: present_states).",
  )
  parser.add_argument(
    "--tie-combination",
    choices=("product_of_experts", "weighted_mean"),
    default=None,
    help="How tied positions combine (default: product_of_experts).",
  )
  parser.add_argument(
    "--tie-weights",
    default=None,
    metavar="PATH.npy",
    help="(n,) float .npy of per-position weights for weighted_mean (negative allowed).",
  )


def _add_campaign_output_arguments(parser: argparse.ArgumentParser) -> None:
  parser.add_argument(
    "--campaign-output-mode",
    choices=("sequences", "sequences_and_logits"),
    default=None,
    help=(
      "Campaign output structure (default: sequences). 'sequences' (compact: return_logits=False, omits "
      "per-position (N, L, 21) float32 logits) or 'sequences_and_logits' (sets return_logits=True "
      "and allow_logits_in_campaign=True). Memory tradeoff: storing logits scales host RAM and "
      "disk by samples * L * 21 * 4 bytes, so 'sequences_and_logits' requires "
      "--logits-memory-budget-mb (> 0)."
    ),
  )
  parser.add_argument(
    "--return-logits",
    action=argparse.BooleanOptionalAction,
    default=None,
    help=(
      "Explicitly store per-position logit tensors in campaign outputs. Requires "
      "--allow-logits-in-campaign and --logits-memory-budget-mb (> 0); prefer "
      "--campaign-output-mode sequences_and_logits."
    ),
  )
  parser.add_argument(
    "--allow-logits-in-campaign",
    action=argparse.BooleanOptionalAction,
    default=None,
    help=(
      "Opt in to storing logit tensors in campaign mode (guardrail against memory/disk blowup). "
      "Automatically enabled by --campaign-output-mode sequences_and_logits."
    ),
  )
  parser.add_argument(
    "--logits-memory-budget-mb",
    type=int,
    default=None,
    help=(
      "Maximum per-unit memory budget (MB, > 0) for storing logits when enabled "
      "(required with --campaign-output-mode sequences_and_logits or --return-logits)."
    ),
  )


def _add_omit_aa_arguments(parser: argparse.ArgumentParser) -> None:
  parser.add_argument(
    "--omit-aa",
    action="append",
    default=None,
    help=(
      "Global amino acid letters to omit at designed positions (e.g. --omit-aa ACG or "
      "repeatable --omit-aa C --omit-aa M)."
    ),
  )
  parser.add_argument(
    "--omit-aa-per-position",
    default=None,
    help=(
      'Per-position amino acids to omit: JSON object string (e.g. \'{"0": "CP"}\') or '
      "path to a JSON file mapping 0-based residue index to amino acid letters."
    ),
  )


def _add_plan_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
  parser = subparsers.add_parser("plan", help="Generate campaign manifest.")
  parser.add_argument("--inputs", required=True, help="Comma-separated input paths.")
  parser.add_argument("--campaign-id", required=True)
  parser.add_argument("--manifest-path", required=True)
  parser.add_argument("--output-root", required=True)
  parser.add_argument("--designs-per-library-type", type=int, required=True)
  parser.add_argument("--samples-chunk-size", type=int, required=True)
  # Repeatable LABEL=PATH, not a CSV of bare names. A bare name was unresolvable --
  # aminx cannot know any protein's catalytic triad -- so it was written to the row as a
  # label and never reached the model. Absent => fix nothing.
  parser.add_argument(
    "--fixed-arm",
    action="append",
    default=None,
    metavar="LABEL=PATH",
    help=(
      "Arm LABEL=DECLARATION, e.g. catalytic_triad=H38|D73|C143 (residue letter + 0-based "
      "canonical index). A .npy mask path also works. Repeatable."
    ),
  )
  _add_state_weight_arguments(parser)
  _add_residue_override_arguments(parser)
  _add_campaign_output_arguments(parser)
  _add_omit_aa_arguments(parser)
  _add_altloc_argument(parser)
  _add_residue_reading_argument(parser)
  _add_residue_numbering_argument(parser)
  parser.add_argument(
    "--max-length",
    type=int,
    default=None,
    help=(
      "Padded sequence length for the campaign (default: SamplingSpecification.max_length). "
      "Must be > 0; sizes --fixed-arm, --bias, and --tie-group-map."
    ),
  )


def _add_worker_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
  parser = subparsers.add_parser("worker", help="Execute one manifest row.")
  parser.add_argument("--manifest-path", required=True)
  parser.add_argument("--row-index", type=int, default=None)
  parser.add_argument("--row-hash", default=None)
  parser.add_argument("--lock-backend", default="local_fs")
  parser.add_argument("--lock-lease-seconds", type=int, default=DEFAULT_LOCK_LEASE_SECONDS)
  parser.add_argument(
    "--heartbeat-interval-seconds",
    type=int,
    default=DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
  )


def _add_run_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
  parser = subparsers.add_parser("run", help="Execute manifest rows sequentially.")
  parser.add_argument("--manifest-path", required=True)
  parser.add_argument(
    "--row-hash",
    action="append",
    default=[],
    help="Optional row hash filter; repeat to run specific rows only.",
  )
  parser.add_argument("--continue-on-error", action="store_true")
  parser.add_argument("--summary-path", default=None)
  parser.add_argument("--lock-backend", default="local_fs")
  parser.add_argument("--lock-lease-seconds", type=int, default=DEFAULT_LOCK_LEASE_SECONDS)
  parser.add_argument(
    "--heartbeat-interval-seconds",
    type=int,
    default=DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
  )


def _add_adopt_legacy_parser(
  subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
  parser = subparsers.add_parser(
    "adopt-legacy",
    help="Upgrade valid v2 done markers to v3 (operator attests the outputs match the current manifest).",
  )
  parser.add_argument("--manifest-path", required=True)
  parser.add_argument(
    "--row-hash",
    action="append",
    default=[],
    help="Row hash filter (repeatable)",
  )
  parser.add_argument(
    "--dry-run",
    action="store_true",
    help="Report what would be adopted without changing anything",
  )
  parser.add_argument("--summary-path", default=None)


def _add_gates_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
  parser = subparsers.add_parser("gates", help="Evaluate pilot campaign gates.")
  parser.add_argument("--manifest-path", required=True)
  parser.add_argument(
    "--rerun-manifest-path",
    action="append",
    default=[],
    help="Optional rerun manifest path; may be passed multiple times.",
  )
  parser.add_argument("--report-path", default=None)
  parser.add_argument(
    "--allow-missing-rerun",
    action="store_true",
    help="Allow determinism gate without a full-cell rerun.",
  )


def _add_ramp_plan_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
  parser = subparsers.add_parser("ramp-plan", help="Generate staged ramp manifests.")
  parser.add_argument("--inputs", required=True, help="Comma-separated input paths.")
  parser.add_argument("--campaign-id", required=True)
  parser.add_argument("--manifest-dir", required=True)
  parser.add_argument("--output-root", required=True)
  parser.add_argument("--stage-designs-per-library-type", required=True)
  parser.add_argument("--samples-chunk-size", type=int, required=True)
  # Repeatable LABEL=PATH, not a CSV of bare names. A bare name was unresolvable --
  # aminx cannot know any protein's catalytic triad -- so it was written to the row as a
  # label and never reached the model. Absent => fix nothing.
  parser.add_argument(
    "--fixed-arm",
    action="append",
    default=None,
    metavar="LABEL=PATH",
    help=(
      "Arm LABEL=DECLARATION, e.g. catalytic_triad=H38|D73|C143 (residue letter + 0-based "
      "canonical index). A .npy mask path also works. Repeatable."
    ),
  )
  _add_state_weight_arguments(parser)
  _add_residue_override_arguments(parser)
  _add_campaign_output_arguments(parser)
  _add_omit_aa_arguments(parser)
  _add_altloc_argument(parser)
  _add_residue_reading_argument(parser)
  _add_residue_numbering_argument(parser)
  parser.add_argument(
    "--max-length",
    type=int,
    default=None,
    help=(
      "Padded sequence length for the campaign (default: SamplingSpecification.max_length). "
      "Must be > 0; sizes --fixed-arm, --bias, and --tie-group-map."
    ),
  )
  parser.add_argument("--plan-path", default=None)


def _add_ramp_eval_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
  parser = subparsers.add_parser("ramp-evaluate", help="Evaluate staged gate reports.")
  parser.add_argument(
    "--report-path",
    action="append",
    required=True,
    help="Stage gate report path; pass in stage order.",
  )
  parser.add_argument("--summary-path", default=None)


def _add_altloc_argument(parser: argparse.ArgumentParser) -> None:
  parser.add_argument(
    "--altloc",
    choices=ALTLOC_MODES,
    default="first",
    help=(
      "Which position to read for an atom at several alternate locations. all: protein atoms "
      "keep the last position, with a warning; last: the same, no warning."
    ),
  )


def _add_residue_reading_argument(parser: argparse.ArgumentParser) -> None:
  parser.add_argument(
    "--residue-reading",
    choices=RESIDUE_READINGS,
    default="unknown",
    help=(
      "Which records become residues. proteinmpnn: as the original ProteinMPNN reads a PDB file "
      "(HETATM MSE is M, other HETATM records are skipped, incomplete backbones are masked)."
    ),
  )


def _add_residue_numbering_argument(parser: argparse.ArgumentParser) -> None:
  parser.add_argument(
    "--residue-numbering",
    choices=RESIDUE_NUMBERINGS,
    default=None,
    help=(
      "Position of each residue for the model. Default: the rule of the model family's "
      "original. pdb_number: the printed number, shared by residues with insertion codes."
    ),
  )


def _handle_plan_command(args: argparse.Namespace) -> int:
  _validate_max_length(args.max_length)
  parsed_omit_aa = _parse_omit_aa(args.omit_aa)
  parsed_omit_aa_per_position = _parse_omit_aa_per_position(args.omit_aa_per_position)
  base_spec = SamplingSpecification(
    inputs=_parse_csv(args.inputs),
    return_logits=False,
    altloc=args.altloc,
    residue_reading=args.residue_reading,
    residue_numbering=args.residue_numbering,
    **({"max_length": args.max_length} if args.max_length is not None else {}),
    **campaign_residue_overrides(
      args.bias,
      args.tie_group_map,
      max_length=args.max_length,
      gap_averaging=args.gap_averaging,
      tie_combination=args.tie_combination,
      tie_weights_path=args.tie_weights,
    ),
    **({"omit_aa": parsed_omit_aa} if parsed_omit_aa else {}),
    **(
      {"omit_aa_per_position": parsed_omit_aa_per_position}
      if parsed_omit_aa_per_position is not None
      else {}
    ),
  )
  write_campaign_manifest(
    base_spec=base_spec,
    campaign_id=args.campaign_id,
    manifest_path=args.manifest_path,
    designs_per_library_type=args.designs_per_library_type,
    samples_chunk_size=args.samples_chunk_size,
    output_root=args.output_root,
    fixed_arms=parse_fixed_arms(args.fixed_arm),
    state_weight_profiles=parse_state_weight_profiles(
      args.state_weight_profiles,
      args.state_weight_profile,
    ),
    campaign_output_mode=args.campaign_output_mode,
    return_logits=args.return_logits,
    allow_logits_in_campaign=args.allow_logits_in_campaign,
    logits_memory_budget_mb=args.logits_memory_budget_mb,
  )
  return 0


def _handle_worker_command(args: argparse.Namespace) -> int:
  run_manifest_row(
    args.manifest_path,
    row_index=args.row_index,
    row_hash=args.row_hash,
    lock_backend=args.lock_backend,
    lock_lease_seconds=args.lock_lease_seconds,
    heartbeat_interval_seconds=args.heartbeat_interval_seconds,
  )
  return 0


def _handle_run_command(args: argparse.Namespace) -> int:
  summary = execute_manifest(
    args.manifest_path,
    row_hashes=tuple(args.row_hash),
    continue_on_error=args.continue_on_error,
    lock_backend=args.lock_backend,
    lock_lease_seconds=args.lock_lease_seconds,
    heartbeat_interval_seconds=args.heartbeat_interval_seconds,
  )
  _emit_json(summary, args.summary_path)
  return 0 if summary["failed_rows"] == 0 else 1


def _handle_adopt_legacy_command(args: argparse.Namespace) -> int:
  report = adopt_legacy_done_markers(
    args.manifest_path,
    row_hashes=tuple(args.row_hash),
    dry_run=args.dry_run,
  )
  _emit_json(report, args.summary_path)
  return 0


def _handle_gates_command(args: argparse.Namespace) -> int:
  report = evaluate_campaign_gates(
    args.manifest_path,
    rerun_manifest_paths=tuple(args.rerun_manifest_path),
    require_full_cell_rerun=not args.allow_missing_rerun,
  )
  _emit_json(report, args.report_path)
  return 0 if report["promote"] else 2


def _handle_ramp_plan_command(args: argparse.Namespace) -> int:
  _validate_max_length(args.max_length)
  parsed_omit_aa = _parse_omit_aa(args.omit_aa)
  parsed_omit_aa_per_position = _parse_omit_aa_per_position(args.omit_aa_per_position)
  base_spec = SamplingSpecification(
    inputs=_parse_csv(args.inputs),
    return_logits=False,
    altloc=args.altloc,
    residue_reading=args.residue_reading,
    residue_numbering=args.residue_numbering,
    **({"max_length": args.max_length} if args.max_length is not None else {}),
    **campaign_residue_overrides(
      args.bias,
      args.tie_group_map,
      max_length=args.max_length,
      gap_averaging=args.gap_averaging,
      tie_combination=args.tie_combination,
      tie_weights_path=args.tie_weights,
    ),
    **({"omit_aa": parsed_omit_aa} if parsed_omit_aa else {}),
    **(
      {"omit_aa_per_position": parsed_omit_aa_per_position}
      if parsed_omit_aa_per_position is not None
      else {}
    ),
  )
  plan_payload = plan_scale_ramp(
    base_spec=base_spec,
    campaign_id=args.campaign_id,
    manifest_dir=args.manifest_dir,
    output_root=args.output_root,
    stage_designs_per_library_type=_parse_int_csv(args.stage_designs_per_library_type),
    samples_chunk_size=args.samples_chunk_size,
    fixed_arms=parse_fixed_arms(args.fixed_arm),
    state_weight_profiles=parse_state_weight_profiles(
      args.state_weight_profiles,
      args.state_weight_profile,
    ),
    campaign_output_mode=args.campaign_output_mode,
    return_logits=args.return_logits,
    allow_logits_in_campaign=args.allow_logits_in_campaign,
    logits_memory_budget_mb=args.logits_memory_budget_mb,
  )
  _emit_json(plan_payload, args.plan_path)
  return 0


def _handle_ramp_eval_command(args: argparse.Namespace) -> int:
  summary = evaluate_scale_ramp_reports(tuple(args.report_path))
  _emit_json(summary, args.summary_path)
  return 0 if summary["promote"] else 2


def main(argv: list[str] | None = None) -> int:
  """CLI entrypoint for campaign planner and worker operations.

  Parameters
  ----------
  argv : list[str] | None
    Parameter ``argv``.

  Returns
  -------
  int
    Result of ``main``.
  """
  configure_multiprocessing()
  jax_cache.configure()
  parser = argparse.ArgumentParser(description="Campaign planner/worker runner.")
  subparsers = parser.add_subparsers(dest="command", required=True)
  _add_plan_parser(subparsers)
  _add_worker_parser(subparsers)
  _add_run_parser(subparsers)
  _add_adopt_legacy_parser(subparsers)
  _add_gates_parser(subparsers)
  _add_ramp_plan_parser(subparsers)
  _add_ramp_eval_parser(subparsers)

  args = parser.parse_args(argv)
  handlers = {
    "plan": _handle_plan_command,
    "worker": _handle_worker_command,
    "run": _handle_run_command,
    "adopt-legacy": _handle_adopt_legacy_command,
    "gates": _handle_gates_command,
    "ramp-plan": _handle_ramp_plan_command,
    "ramp-evaluate": _handle_ramp_eval_command,
  }
  handler = handlers.get(args.command)
  if handler is None:
    msg = f"Unsupported command: {args.command!r}"
    raise ValueError(msg)
  try:
    return handler(args)
  except (_CampaignOutputError, _OmitAaError) as exc:
    parser.error(str(exc))


if __name__ == "__main__":  # pragma: no cover
  raise SystemExit(main())
