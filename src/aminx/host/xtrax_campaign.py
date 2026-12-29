"""Bridge between ``xtrax.campaign`` planning/execution and ``aminx`` sampling compute.

For ``xtrax``-planned campaigns, ``xtrax.campaign`` is the single owner of manifest
planning, content-addressed row identity, file leasing, attempt staging, per-unit
timeouts, and ``.done.json`` completion markers. This module provides the thin
``aminx``-side adapter:

- :func:`spec_from_xtrax_row` / :func:`rows_from_xtrax`: map stripped
  :class:`xtrax.campaign.ManifestRow` records into :class:`SamplingSpecification`
  instances and ``campaign_sampling_spec_payload`` dicts without silently dropping
  or mis-wiring any control knob.
- :func:`compute_xtrax_row_input_hash` / :func:`attach_client_input_hashes`: attach
  ``aminx``'s full input/checkpoint/numerics-epoch hash onto ``ManifestRow.client_input_hash``
  via ``dataclasses.replace`` without perturbing ``xtrax``'s verified row hashes.
- :func:`make_aminx_unit_fn`: picklable inner-compute callable for
  ``LocalSequentialExecutor`` / ``LocalProcessPoolExecutor`` / ``SlurmArrayExecutor``
  that writes directly into ``row.output_locator`` (redirected to ``attempt_dir`` by
  ``xtrax``) and never delegates to legacy ``run_manifest_row``.
- :func:`audit_aminx_campaign_seed_policy`: ``aminx`` domain C3 seed-policy audit
  (companion to :func:`xtrax.campaign.audit_campaign_seed_policy`).
"""

from __future__ import annotations

import dataclasses
import difflib
import functools
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from aminx.host import campaign as campaign_rules
from aminx.host.campaign import (
  _ARM_RESIDUE_RE,
  _EQUAL_PROFILE,
  _NO_ARM,
  InputHashMismatchError,
  _default_campaign_max_length,
  _normalize_inputs,
  _parse_omit_aa,
  _parse_omit_aa_per_position,
  _refuse_unsupported_omit_per_position,
  _resolve_arm,
  _resolve_campaign_output_settings,
  _resolve_state_weight_profile,
  _validate_max_length,
  _validate_sampling_spec_lengths,
  _validate_sampling_spec_logits,
  compute_unit_input_hash,
  normalize_backend_arm,
)
from aminx.host.family_driver import (
  DRIVER_MODEL_FAMILIES,
  FAMILY_DRIVERS,
  MODEL_FAMILIES,
)
from aminx.host.runner import sample, score
from aminx.host.spec_partition import (
  CAMPAIGN_OWNED_KEYS,
  DERIVED_FIELDS,
  EXCLUDED_WITH_REASON,
  SpecPartitionError,
  campaign_sampling_spec_payload,
)
from aminx.run.spec import mpnn_temperatures
from aminx.run.spec_json import _coerce_field_value, migrate_removed_spec_keys
from aminx.run.specs import SamplingSpecification, ScoringSpecification
from aminx.sampling.multistate_poe import sample_multistate_poe_campaign_row

if TYPE_CHECKING:
  from xtrax.campaign.manifest import CampaignManifest, ManifestRow

_GENERIC_AMINX_BACKENDS: frozenset[str] = frozenset({"aminx", "mpnn"})

# Row parameter holding the row's ``aminx`` input hash (inputs, checkpoint, settings and numerics
# epoch). It is part of the row's identity, so a change in any of them moves the unit to a new store.
_REUSE_KEY = "aminx_reuse_key"

# Known campaign-layer parameters that xtrax or aminx campaign configs legitimately place in
# ManifestRow.parameters and that are translated (or explicitly accounted for) by this bridge.
_BRIDGE_PARAMETER_KEYS: frozenset[str] = frozenset(
  {
    "replicate",
    "fixed_policy",
    "state_weight_profile",
    "campaign_output_mode",
    "family_options",
  },
)

_FAMILY_OPTIONS_FIELD: Mapping[str, str] = {
  "pottsmpnn": "potts_mpnn",
  "protonpottsmpnn": "protonpotts",
  "lasermpnn": "laser",
  "caliby": "caliby",
  "fampnn": "fampnn",
  "thermompnn": "thermompnn",
  "frustrampnn": "frustrampnn",
}

_VALID_SPEC_INIT_FIELDS: frozenset[str] = (
  frozenset(f.name for f in fields(SamplingSpecification) if f.init)
  - frozenset(EXCLUDED_WITH_REASON)
  - DERIVED_FIELDS
)

_INLINE_WEIGHT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


@dataclass(frozen=True, slots=True)
class AminxC3AuditFinding:
  """Single domain-level finding emitted by :func:`audit_aminx_campaign_seed_policy`."""

  code: str
  severity: Literal["error", "warning"]
  message: str
  seed_scope_key: str | None = None
  job_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AminxC3AuditReport:
  """Report produced by :func:`audit_aminx_campaign_seed_policy`."""

  ok: bool
  findings: tuple[AminxC3AuditFinding, ...]
  rows_audited: int
  scoped_groups_audited: int


def strip_xtrax_chunk_suffix(job_id: str, chunk_id: int) -> str:
  """Strip trailing ``_chunk_{chunk_id:03d}`` from an ``xtrax`` ``job_id``.

  Under legacy ``grid_v1`` (``seed_scope_key is None``), ``_grid_job_seed_hash``
  hashes ``job_id`` without ``chunk_id`` so chunks of the same logical job share a
  base PRNG key (with ``sample_start`` distinguishing per-sample draws). Stripping
  the ``_chunk_{chunk_id:03d}`` suffix embedded by :func:`xtrax.campaign.plan_campaign`
  restores chunk invariance.
  """
  if not isinstance(job_id, str) or not job_id.strip():
    msg = f"job_id must be a non-empty string, got {job_id!r}."
    raise ValueError(msg)
  if isinstance(chunk_id, bool) or not isinstance(chunk_id, int) or chunk_id < 0:
    msg = f"chunk_id must be a non-negative integer, got {chunk_id!r}."
    raise ValueError(msg)
  expected_suffix = f"_chunk_{chunk_id:03d}"
  if job_id.endswith(expected_suffix):
    stripped = job_id[: -len(expected_suffix)]
    if stripped:
      return stripped
  return job_id


def _resolve_locator_path(output_locator: str, output_dir: str | Path | None) -> str:
  if not isinstance(output_locator, str) or not output_locator.strip():
    msg = f"ManifestRow.output_locator must be a non-empty path string, got {output_locator!r}."
    raise ValueError(msg)
  loc = Path(output_locator)
  if loc.is_absolute() or output_dir is None:
    return str(loc)
  resolved_dir = Path(output_dir).resolve()
  if len(loc.parts) > 1 and resolved_dir.name == loc.parts[0]:
    return str(resolved_dir / Path(*loc.parts[1:]))
  return str(resolved_dir / loc)


def _looks_like_inline_arm_declaration(text: str) -> bool:
  parts = [part.strip() for part in text.split("|") if part.strip()]
  return bool(parts) and all(_ARM_RESIDUE_RE.match(part) is not None for part in parts)


def _looks_like_inline_weight_declaration(text: str) -> bool:
  parts = [part.strip() for part in re.split(r"[|,]", text) if part.strip()]
  return bool(parts) and all(_INLINE_WEIGHT_RE.match(part) is not None for part in parts)


def _validate_row_envelope(row: ManifestRow) -> None:
  if not isinstance(row.job_id, str) or not row.job_id.strip():
    msg = f"ManifestRow.job_id must be a non-empty string, got {row.job_id!r}."
    raise ValueError(msg)
  if isinstance(row.chunk_id, bool) or not isinstance(row.chunk_id, int) or row.chunk_id < 0:
    msg = f"ManifestRow({row.job_id!r}).chunk_id must be a non-negative int, got {row.chunk_id!r}."
    raise ValueError(msg)
  if (
    isinstance(row.sample_start, bool)
    or not isinstance(row.sample_start, int)
    or row.sample_start < 0
  ):
    msg = (
      f"ManifestRow({row.job_id!r}).sample_start must be a non-negative int, "
      f"got {row.sample_start!r}."
    )
    raise ValueError(msg)
  if (
    isinstance(row.sample_count, bool)
    or not isinstance(row.sample_count, int)
    or row.sample_count <= 0
  ):
    msg = (
      f"ManifestRow({row.job_id!r}).sample_count must be a positive int, got {row.sample_count!r}."
    )
    raise ValueError(msg)
  if isinstance(row.seed, bool) or not isinstance(row.seed, int):
    msg = f"ManifestRow({row.job_id!r}).seed must be an int, got {row.seed!r}."
    raise TypeError(msg)
  if not isinstance(row.parameters, Mapping):
    msg = (
      f"ManifestRow({row.job_id!r}).parameters must be a mapping, "
      f"got {type(row.parameters).__name__}."
    )
    raise TypeError(msg)


def _validate_parameter_keys(params: Mapping[str, Any], *, job_id: str) -> None:
  excluded_set = [k for k in sorted(params) if k in EXCLUDED_WITH_REASON and params[k] is not None]
  if excluded_set:
    details = "; ".join(f"{k!r} ({EXCLUDED_WITH_REASON[k]})" for k in excluded_set)
    msg = (
      f"ManifestRow({job_id!r}).parameters sets non-serializable/excluded "
      f"SamplingSpecification field(s): {details}."
    )
    raise SpecPartitionError(msg)

  derived_set = [k for k in sorted(params) if k in DERIVED_FIELDS and params[k] is not None]
  if derived_set:
    msg = (
      f"ManifestRow({job_id!r}).parameters sets derived field(s) {derived_set}; "
      "set the serialized fields (e.g. backbone_noise) instead."
    )
    raise ValueError(msg)

  allowed = (
    _VALID_SPEC_INIT_FIELDS | _BRIDGE_PARAMETER_KEYS | set(EXCLUDED_WITH_REASON) | {_REUSE_KEY}
  )
  unknown = sorted(set(params) - allowed)
  if unknown:
    candidates = sorted(_VALID_SPEC_INIT_FIELDS | _BRIDGE_PARAMETER_KEYS)
    parts: list[str] = []
    for key in unknown:
      matches = difflib.get_close_matches(key, candidates, n=1, cutoff=0.6)
      if matches:
        parts.append(f"{key!r} (did you mean {matches[0]!r}?)")
      else:
        parts.append(repr(key))
    msg = (
      f"ManifestRow({job_id!r}).parameters contains unknown knob(s): "
      + "; ".join(parts)
      + ". Refusing to silently drop unrecognized campaign parameters."
    )
    raise ValueError(msg)


def _row_seed_scope_key(row: ManifestRow) -> str | None:
  val: object = getattr(row, "seed_scope_key", None)
  return None if val is None else str(val)


def _row_client_input_hash(row: ManifestRow) -> str | None:
  val: object = getattr(row, "client_input_hash", None)
  return None if val is None else str(val)


def _extract_manifest_rows(
  manifest: CampaignManifest | Sequence[ManifestRow],
) -> Sequence[ManifestRow]:
  if isinstance(manifest, Sequence):
    return cast("Sequence[ManifestRow]", manifest)
  return manifest.rows


def _validate_authoritative_row_fields(
  row: ManifestRow,
  params: Mapping[str, Any],
  *,
  logical_job_id: str,
  resolved_output_path: str,
) -> None:
  if "replicate" in params:
    rep = params["replicate"]
    if isinstance(rep, bool) or not isinstance(rep, int) or rep < 0:
      msg = (
        f"ManifestRow({row.job_id!r}).parameters['replicate'] must be a non-negative int, "
        f"got {rep!r}."
      )
      raise ValueError(msg)

  if "campaign_mode" in params and params["campaign_mode"] is not True:
    msg = (
      f"ManifestRow({row.job_id!r}).parameters['campaign_mode'] must be True for campaign rows, "
      f"got {params['campaign_mode']!r}."
    )
    raise ValueError(msg)

  if "grid_mode" in params and params["grid_mode"] is not True:
    msg = (
      f"ManifestRow({row.job_id!r}).parameters['grid_mode'] must be True for campaign rows, "
      f"got {params['grid_mode']!r}."
    )
    raise ValueError(msg)

  if "random_seed" in params and params["random_seed"] is not None:
    raw_seed = params["random_seed"]
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, int) or raw_seed != row.seed:
      msg = (
        f"ManifestRow({row.job_id!r}) has conflicting parameters['random_seed']={raw_seed!r} "
        f"and row.seed={row.seed!r}."
      )
      raise ValueError(msg)

  row_scope_key = _row_seed_scope_key(row)
  if "seed_scope_key" in params and params["seed_scope_key"] != row_scope_key:
    msg = (
      f"ManifestRow({row.job_id!r}) has conflicting "
      f"parameters['seed_scope_key']={params['seed_scope_key']!r} "
      f"and row.seed_scope_key={row_scope_key!r}."
    )
    raise ValueError(msg)

  if "job_id" in params and params["job_id"] is not None:
    p_job_id = str(params["job_id"])
    if p_job_id not in {row.job_id, logical_job_id}:
      msg = (
        f"ManifestRow({row.job_id!r}) has conflicting parameters['job_id']={p_job_id!r} "
        f"(row.job_id={row.job_id!r}, logical_job_id={logical_job_id!r})."
      )
      raise ValueError(msg)

  for field_name, expected_val in (
    ("chunk_id", row.chunk_id),
    ("sample_start", row.sample_start),
    ("sample_count", row.sample_count),
    ("samples_chunk_size", row.sample_count),
  ):
    if field_name in params and params[field_name] is not None:
      val = params[field_name]
      if isinstance(val, bool) or not isinstance(val, int) or val != expected_val:
        msg = (
          f"ManifestRow({row.job_id!r}) has conflicting parameters[{field_name!r}]={val!r}; "
          f"expected {expected_val!r} from ManifestRow."
        )
        raise ValueError(msg)

  for path_key in ("output_path", "output_zarr_path", "output_h5_path"):
    if path_key in params and params[path_key] is not None:
      p_val = str(params[path_key])
      if p_val not in {row.output_locator, resolved_output_path}:
        msg = (
          f"ManifestRow({row.job_id!r}) has conflicting parameters[{path_key!r}]={p_val!r}; "
          f"expected output_locator={row.output_locator!r}."
        )
        raise ValueError(msg)


def _resolve_backend_fields(
  row: ManifestRow,
  params: Mapping[str, Any],
  *,
  base_spec: SamplingSpecification | None,
) -> dict[str, Any]:
  backend = row.arm_backend
  if not isinstance(backend, str) or not backend.strip():
    msg = f"ManifestRow({row.job_id!r}).arm_backend must be a non-empty string, got {backend!r}."
    raise ValueError(msg)
  backend_key = backend.strip()
  explicit_family = params.get("model_family")
  out: dict[str, Any] = {}

  if backend_key in _GENERIC_AMINX_BACKENDS:
    if explicit_family is not None:
      if (
        base_spec is not None
        and base_spec.checkpoint_id is not None
        and base_spec.model_family != explicit_family
        and "checkpoint_id" not in params
      ):
        msg = (
          f"ManifestRow({row.job_id!r}) switches model_family from "
          f"base_spec.model_family={base_spec.model_family!r} to {explicit_family!r} "
          f"without overriding checkpoint_id (base_spec.checkpoint_id={base_spec.checkpoint_id!r}). "
          "Pass an explicit checkpoint_id in row.parameters or use a backend shorthand arm."
        )
        raise ValueError(msg)
      out["model_family"] = explicit_family
    elif "checkpoint_id" in params and base_spec is not None:
      # Re-derive model_family from the arm's checkpoint_id rather than keeping a stale base_spec family.
      out["model_family"] = None
    return out

  if backend_key in MODEL_FAMILIES:
    if explicit_family is not None and explicit_family != backend_key:
      msg = (
        f"ManifestRow({row.job_id!r}) has conflicting arm_backend={backend_key!r} and "
        f"parameters['model_family']={explicit_family!r}."
      )
      raise ValueError(msg)
    if (
      base_spec is not None
      and base_spec.checkpoint_id is not None
      and base_spec.model_family != backend_key
      and "checkpoint_id" not in params
    ):
      msg = (
        f"ManifestRow({row.job_id!r}) switches model_family from "
        f"base_spec.model_family={base_spec.model_family!r} to arm_backend={backend_key!r} "
        f"without overriding checkpoint_id (base_spec.checkpoint_id={base_spec.checkpoint_id!r}). "
        "Pass an explicit checkpoint_id in row.parameters or use a backend shorthand arm."
      )
      raise ValueError(msg)
    out["model_family"] = backend_key
    return out

  try:
    arm_defaults = normalize_backend_arm(backend_key)
  except ValueError as exc:
    valid_names = ", ".join(repr(m) for m in (*sorted(_GENERIC_AMINX_BACKENDS), *MODEL_FAMILIES))
    msg = (
      f"Unsupported xtrax arm_backend={backend_key!r} for job_id={row.job_id!r}; "
      f"expected one of {valid_names}, or a known aminx backend arm shorthand."
    )
    raise ValueError(msg) from exc

  if explicit_family is not None and explicit_family != arm_defaults.model_family:
    msg = (
      f"ManifestRow({row.job_id!r}) arm_backend={backend_key!r} resolves to "
      f"model_family={arm_defaults.model_family!r}, conflicting with "
      f"parameters['model_family']={explicit_family!r}."
    )
    raise ValueError(msg)

  out["model_family"] = arm_defaults.model_family
  if "checkpoint_id" not in params:
    out["checkpoint_id"] = arm_defaults.checkpoint_id
  if arm_defaults.model_weights is not None and "model_weights" not in params:
    out["model_weights"] = arm_defaults.model_weights
  if arm_defaults.model_version is not None and "model_version" not in params:
    out["model_version"] = arm_defaults.model_version
  return out


def _resolve_row_inputs(row: ManifestRow, params: Mapping[str, Any]) -> list[str]:
  if "inputs" in params and params["inputs"] is not None:
    raw_inputs = params["inputs"]
    if isinstance(raw_inputs, str):
      if not raw_inputs.strip():
        msg = f"ManifestRow({row.job_id!r}).parameters['inputs'] cannot be an empty string."
        raise ValueError(msg)
      return [raw_inputs]
    if isinstance(raw_inputs, Sequence) and not isinstance(raw_inputs, (bytes, bytearray)):
      items: list[str] = []
      for idx, item in enumerate(raw_inputs):
        if not isinstance(item, str) or not item.strip():
          msg = (
            f"ManifestRow({row.job_id!r}).parameters['inputs'][{idx}] must be a non-empty "
            f"string, got {item!r}."
          )
          raise ValueError(msg)
        items.append(item)
      if not items:
        msg = f"ManifestRow({row.job_id!r}).parameters['inputs'] cannot be empty."
        raise ValueError(msg)
      return items
    msg = (
      f"ManifestRow({row.job_id!r}).parameters['inputs'] must be a str or non-empty list[str], "
      f"got {type(raw_inputs).__name__}."
    )
    raise TypeError(msg)

  if isinstance(row.target_input, str) and row.target_input.strip():
    return [row.target_input]

  msg = (
    f"ManifestRow({row.job_id!r}) must provide a non-empty target_input or parameters['inputs']."
  )
  raise ValueError(msg)


def _resolve_named_fixed_policy(
  row: ManifestRow,
  *,
  policy_label: str,
  fixed_arms: Mapping[str, Any] | None,
  has_param_mask: bool,
  param_mask: Any,  # noqa: ANN401
  param_tokens: Any,  # noqa: ANN401
  base_mask: Any,  # noqa: ANN401
  base_tokens: Any,  # noqa: ANN401
  base_fixed_group: str | None,
  arm_length: int,
) -> tuple[Any, Any]:
  if fixed_arms is not None and policy_label in fixed_arms:
    arm_mask, arm_tokens = _resolve_arm(policy_label, fixed_arms[policy_label], length=arm_length)
    if param_mask is not None and not np.array_equal(
      np.asarray(param_mask, dtype=np.float32),
      np.asarray(arm_mask, dtype=np.float32),
    ):
      msg = f"ManifestRow({row.job_id!r}) fixed_mask disagrees with fixed_arms[{policy_label!r}]."
      raise ValueError(msg)
    if (
      arm_tokens is not None
      and param_tokens is not None
      and not np.array_equal(
        np.asarray(param_tokens, dtype=np.int32),
        np.asarray(arm_tokens, dtype=np.int32),
      )
    ):
      msg = f"ManifestRow({row.job_id!r}) fixed_tokens disagrees with fixed_arms[{policy_label!r}]."
      raise ValueError(msg)
    return arm_mask, arm_tokens
  if fixed_arms is not None and not has_param_mask:
    msg = (
      f"ManifestRow({row.job_id!r}) declares fixed_policy={policy_label!r} which is not present "
      f"in fixed_arms={sorted(fixed_arms)} and carries no fixed_mask."
    )
    raise ValueError(msg)
  if has_param_mask:
    return param_mask, param_tokens
  if policy_label.endswith(".npy") or _looks_like_inline_arm_declaration(policy_label):
    return _resolve_arm(policy_label, policy_label, length=arm_length)
  if base_mask is not None and np.any(np.asarray(base_mask)):
    if base_fixed_group is not None and base_fixed_group != policy_label:
      msg = (
        f"ManifestRow({row.job_id!r}) declares fixed_policy={policy_label!r}, which conflicts "
        f"with base_spec.fixed_group={base_fixed_group!r}. Pass fixed_arms or an explicit "
        "fixed_mask rather than silently reusing another policy's mask."
      )
      raise ValueError(msg)
    return base_mask, base_tokens
  msg = (
    f"ManifestRow({row.job_id!r}) declares fixed_policy={policy_label!r} without a "
    "fixed_mask, inline residue declaration (e.g. 'H38|D73|C143'), or matching fixed_arms "
    "entry. Refusing to silently design every residue."
  )
  raise ValueError(msg)


def _resolve_fixed_controls_for_row(
  row: ManifestRow,
  params: Mapping[str, Any],
  *,
  base_spec: SamplingSpecification | None,
  fixed_arms: Mapping[str, Any] | None,
  arm_length: int,
) -> tuple[str, Any, Any, str | None]:
  raw_policy = params.get("fixed_policy")
  if raw_policy is not None and (not isinstance(raw_policy, str) or not raw_policy.strip()):
    msg = (
      f"ManifestRow({row.job_id!r}).parameters['fixed_policy'] must be a non-empty string or "
      f"None, got {raw_policy!r}."
    )
    raise ValueError(msg)
  policy_label = raw_policy.strip() if isinstance(raw_policy, str) else None

  has_param_mask = "fixed_mask" in params and params["fixed_mask"] is not None
  has_param_tokens = "fixed_tokens" in params and params["fixed_tokens"] is not None
  param_mask = (
    _coerce_field_value(SamplingSpecification, "fixed_mask", params["fixed_mask"])
    if has_param_mask
    else None
  )
  param_tokens = (
    _coerce_field_value(SamplingSpecification, "fixed_tokens", params["fixed_tokens"])
    if has_param_tokens
    else None
  )
  base_mask = base_spec.fixed_mask if base_spec is not None else None
  base_tokens = base_spec.fixed_tokens if base_spec is not None else None
  explicit_fixed_group = params.get("fixed_group")

  if policy_label is None:
    resolved_mask = param_mask if has_param_mask else base_mask
    resolved_tokens = param_tokens if has_param_tokens else base_tokens
    resolved_group = (
      str(explicit_fixed_group)
      if explicit_fixed_group is not None
      else (base_spec.fixed_group if base_spec is not None else None)
    )
    return _NO_ARM, resolved_mask, resolved_tokens, resolved_group

  if policy_label == _NO_ARM:
    if param_mask is not None and np.any(np.asarray(param_mask)):
      msg = (
        f"ManifestRow({row.job_id!r}) declares fixed_policy={_NO_ARM!r} while also supplying "
        "a non-empty fixed_mask. Refusing contradictory fixed-position configuration."
      )
      raise ValueError(msg)
    if explicit_fixed_group is not None and str(explicit_fixed_group) != _NO_ARM:
      msg = (
        f"ManifestRow({row.job_id!r}) has conflicting fixed_policy={_NO_ARM!r} and "
        f"fixed_group={explicit_fixed_group!r}."
      )
      raise ValueError(msg)
    return _NO_ARM, None, None, explicit_fixed_group

  if explicit_fixed_group is not None and str(explicit_fixed_group) != policy_label:
    msg = (
      f"ManifestRow({row.job_id!r}) has conflicting fixed_policy={policy_label!r} and "
      f"fixed_group={explicit_fixed_group!r}."
    )
    raise ValueError(msg)

  arm_mask, arm_tokens = _resolve_named_fixed_policy(
    row,
    policy_label=policy_label,
    fixed_arms=fixed_arms,
    has_param_mask=has_param_mask,
    param_mask=param_mask,
    param_tokens=param_tokens,
    base_mask=base_mask,
    base_tokens=base_tokens,
    base_fixed_group=base_spec.fixed_group if base_spec is not None else None,
    arm_length=arm_length,
  )
  if arm_mask is None or not np.any(np.asarray(arm_mask)):
    msg = (
      f"ManifestRow({row.job_id!r}) declares fixed_policy={policy_label!r} but resolved "
      f"fixed_mask has no fixed positions. Use fixed_policy={_NO_ARM!r} if nothing should be fixed."
    )
    raise ValueError(msg)

  final_tokens = (
    arm_tokens if arm_tokens is not None else (param_tokens if has_param_tokens else base_tokens)
  )
  return policy_label, arm_mask, final_tokens, policy_label


def _resolve_state_weights_for_row(
  row: ManifestRow,
  params: Mapping[str, Any],
  *,
  base_spec: SamplingSpecification | None,
  state_weight_profiles: Mapping[str, Any] | None,
) -> tuple[str, Any, str | None]:
  raw_profile = params.get("state_weight_profile")
  if raw_profile is not None and (not isinstance(raw_profile, str) or not raw_profile.strip()):
    msg = (
      f"ManifestRow({row.job_id!r}).parameters['state_weight_profile'] must be a non-empty "
      f"string or None, got {raw_profile!r}."
    )
    raise ValueError(msg)
  profile_label = raw_profile.strip() if isinstance(raw_profile, str) else None

  has_param_weights = "state_weights" in params and params["state_weights"] is not None
  param_weights = (
    _resolve_state_weight_profile(profile_label or "state_weights", params["state_weights"])
    if has_param_weights
    else None
  )
  base_weights = base_spec.state_weights if base_spec is not None else None
  explicit_weight_profile = params.get("weight_profile")

  if profile_label is None:
    resolved_weights = param_weights if has_param_weights else base_weights
    resolved_wp = (
      str(explicit_weight_profile)
      if explicit_weight_profile is not None
      else (base_spec.weight_profile if base_spec is not None else None)
    )
    return _EQUAL_PROFILE, resolved_weights, resolved_wp

  if profile_label == _EQUAL_PROFILE:
    if param_weights is not None:
      msg = (
        f"ManifestRow({row.job_id!r}) declares state_weight_profile={_EQUAL_PROFILE!r} while "
        "also supplying non-None state_weights. Use a distinct profile label."
      )
      raise ValueError(msg)
    if explicit_weight_profile is not None and str(explicit_weight_profile) != _EQUAL_PROFILE:
      msg = (
        f"ManifestRow({row.job_id!r}) has conflicting state_weight_profile={_EQUAL_PROFILE!r} "
        f"and weight_profile={explicit_weight_profile!r}."
      )
      raise ValueError(msg)
    return _EQUAL_PROFILE, None, explicit_weight_profile

  if explicit_weight_profile is not None and str(explicit_weight_profile) != profile_label:
    msg = (
      f"ManifestRow({row.job_id!r}) has conflicting state_weight_profile={profile_label!r} "
      f"and weight_profile={explicit_weight_profile!r}."
    )
    raise ValueError(msg)

  if state_weight_profiles is not None and profile_label in state_weight_profiles:
    resolved_weights = _resolve_state_weight_profile(
      profile_label,
      state_weight_profiles[profile_label],
    )
    if (
      param_weights is not None
      and resolved_weights is not None
      and not np.allclose(param_weights, resolved_weights)
    ):
      msg = (
        f"ManifestRow({row.job_id!r}) state_weights disagrees with "
        f"state_weight_profiles[{profile_label!r}]."
      )
      raise ValueError(msg)
  elif state_weight_profiles is not None and not has_param_weights:
    msg = (
      f"ManifestRow({row.job_id!r}) declares state_weight_profile={profile_label!r} which is "
      f"not present in state_weight_profiles={sorted(state_weight_profiles)} and carries no "
      "state_weights."
    )
    raise ValueError(msg)
  elif has_param_weights:
    resolved_weights = param_weights
  elif profile_label.endswith(".npy") or _looks_like_inline_weight_declaration(profile_label):
    resolved_weights = _resolve_state_weight_profile(profile_label, profile_label)
  elif base_weights is not None:
    resolved_weights = base_weights
  else:
    msg = (
      f"ManifestRow({row.job_id!r}) declares state_weight_profile={profile_label!r} without "
      "state_weights, an inline weight vector (e.g. '0.7|0.3'), or a matching "
      "state_weight_profiles entry. Refusing to silently run equal weights."
    )
    raise ValueError(msg)

  return profile_label, resolved_weights, profile_label


def _apply_post_init_family_options_and_sidechain(
  prelim_spec: SamplingSpecification,
  params: Mapping[str, Any],
  *,
  job_id: str,
) -> SamplingSpecification:
  if "family_options" in params and params["family_options"] is not None:
    fam_opts = params["family_options"]
    if not isinstance(fam_opts, Mapping):
      msg = (
        f"ManifestRow({job_id!r}).parameters['family_options'] must be a mapping, "
        f"got {type(fam_opts).__name__}."
      )
      raise TypeError(msg)
    if fam_opts:
      opt_field = _FAMILY_OPTIONS_FIELD.get(str(prelim_spec.model_family))
      if opt_field is None:
        msg = (
          f"ManifestRow({job_id!r}) supplies family_options for "
          f"model_family={prelim_spec.model_family!r}, which has no family options dataclass."
        )
        raise ValueError(msg)
      if opt_field in params and params[opt_field] is not None:
        msg = (
          f"ManifestRow({job_id!r}) specifies both 'family_options' and {opt_field!r}; "
          "specify only one."
        )
        raise ValueError(msg)
      coerced_opts = _coerce_field_value(SamplingSpecification, opt_field, fam_opts)
      prelim_spec = replace(prelim_spec, **{opt_field: coerced_opts})

  if (
    prelim_spec.sidechain_conditioning
    and prelim_spec.ligand_mpnn_use_side_chain_context is None
    and prelim_spec.model_family == "ligandmpnn"
  ):
    prelim_spec = replace(prelim_spec, ligand_mpnn_use_side_chain_context=True)
  return prelim_spec


def _build_payload_and_metadata(
  row: ManifestRow,
  *,
  base_spec: SamplingSpecification | None = None,
  output_dir: str | Path | None = None,
  fixed_arms: Mapping[str, Any] | None = None,
  state_weight_profiles: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], SamplingSpecification, dict[str, Any]]:
  _validate_row_envelope(row)
  params = {key: value for key, value in row.parameters.items() if key != _REUSE_KEY}
  _validate_parameter_keys(params, job_id=row.job_id)

  logical_job_id = strip_xtrax_chunk_suffix(row.job_id, row.chunk_id)
  resolved_output_path = _resolve_locator_path(row.output_locator, output_dir)
  _validate_authoritative_row_fields(
    row,
    params,
    logical_job_id=logical_job_id,
    resolved_output_path=resolved_output_path,
  )

  resolved_inputs = _resolve_row_inputs(row, params)
  backend_fields = _resolve_backend_fields(row, params, base_spec=base_spec)

  # Resolve max_length before resolving fixed_arms / omit_aa_per_position so bounds match.
  raw_max_length = (
    params["max_length"]
    if "max_length" in params
    else (base_spec.max_length if base_spec is not None else _default_campaign_max_length())
  )
  _validate_max_length(raw_max_length)
  arm_length = int(raw_max_length) if raw_max_length is not None else _default_campaign_max_length()

  resolved_fixed_policy, resolved_fixed_mask, resolved_fixed_tokens, resolved_fixed_group = (
    _resolve_fixed_controls_for_row(
      row,
      params,
      base_spec=base_spec,
      fixed_arms=fixed_arms,
      arm_length=arm_length,
    )
  )
  resolved_sw_profile, resolved_state_weights, resolved_weight_profile = (
    _resolve_state_weights_for_row(
      row,
      params,
      base_spec=base_spec,
      state_weight_profiles=state_weight_profiles,
    )
  )

  # Build kwargs for spec_variant cleanly from row.parameters (plus backend defaults).
  # Skip keys handled explicitly below or owned per row by campaign_owned.
  handled_separately = (
    CAMPAIGN_OWNED_KEYS
    | _BRIDGE_PARAMETER_KEYS
    | {
      "inputs",
      "random_seed",
      "seed_scope_key",
      "campaign_mode",
      "return_logits",
      "allow_logits_in_campaign",
      "logits_memory_budget_mb",
      "fixed_mask",
      "fixed_tokens",
      "fixed_group",
      "state_weights",
      "weight_profile",
      "omit_aa",
      "omit_aa_per_position",
    }
  )
  spec_overrides: dict[str, Any] = dict(backend_fields)
  for key, raw_val in params.items():
    if key in handled_separately or key in EXCLUDED_WITH_REASON:
      continue
    spec_overrides[key] = _coerce_field_value(SamplingSpecification, key, raw_val)

  # Resolve campaign output / logits settings via campaign.py's canonical resolver.
  effective_base_for_logits = base_spec or SamplingSpecification(
    inputs=resolved_inputs,
    campaign_mode=True,
    return_logits=False,
  )
  resolved_return_logits, resolved_allow_logits, resolved_logits_budget = (
    _resolve_campaign_output_settings(
      effective_base_for_logits,
      campaign_output_mode=params.get("campaign_output_mode"),
      return_logits=params.get("return_logits"),
      allow_logits_in_campaign=params.get("allow_logits_in_campaign"),
      logits_memory_budget_mb=params.get("logits_memory_budget_mb"),
    )
  )

  # Resolve omit_aa and omit_aa_per_position consistently with plan_campaign_manifest.
  resolved_omit_aa = (
    _parse_omit_aa(params["omit_aa"])
    if "omit_aa" in params and params["omit_aa"] is not None
    else (base_spec.run_spec.sampling.omit_aa if base_spec is not None else ())
  )
  resolved_omit_aa_per_position = (
    _parse_omit_aa_per_position(params["omit_aa_per_position"])
    if "omit_aa_per_position" in params and params["omit_aa_per_position"] is not None
    else (base_spec.run_spec.sampling.omit_aa_per_position if base_spec is not None else None)
  )
  if resolved_omit_aa_per_position is not None:
    for pos in resolved_omit_aa_per_position:
      if pos < 0 or pos >= arm_length:
        msg = (
          f"ManifestRow({row.job_id!r}) omit_aa_per_position key {pos} is outside "
          f"0..{arm_length - 1} (max_length={arm_length})."
        )
        raise ValueError(msg)

  # Default batch_size for multistate PoE rows whenever not explicitly set in row.parameters
  # (regardless of base_spec, since SamplingSpecification.batch_size defaults to 32 while
  # sample_multistate_poe_bead requires spec.batch_size == len(spec.inputs)).
  if len(resolved_inputs) > 1 and "batch_size" not in params:
    spec_overrides["batch_size"] = len(resolved_inputs)

  # ManifestRow.sample_count is authoritative for both stock and driver-backed families
  # (run_family_driver reads spec.num_samples rather than spec.sample_count).
  if "num_samples" not in params or params["num_samples"] is None:
    spec_overrides["num_samples"] = row.sample_count

  spec_overrides.update(
    {
      "inputs": resolved_inputs,
      "campaign_mode": True,
      "return_logits": resolved_return_logits,
      "allow_logits_in_campaign": resolved_allow_logits,
      "logits_memory_budget_mb": resolved_logits_budget,
      "random_seed": row.seed,
      "seed_scope_key": _row_seed_scope_key(row),
      "fixed_mask": resolved_fixed_mask,
      "fixed_tokens": resolved_fixed_tokens,
      "fixed_group": resolved_fixed_group,
      "state_weights": resolved_state_weights,
      "weight_profile": resolved_weight_profile,
      "omit_aa": resolved_omit_aa,
      "omit_aa_per_position": resolved_omit_aa_per_position,
    },
  )

  # Construct an initial variant spec (with grid_mode=False before campaign_sampling_spec_payload
  # stamps CAMPAIGN_OWNED_KEYS, matching plan_campaign_manifest's partition contract).
  if base_spec is not None:
    prelim_spec = replace(base_spec, grid_mode=False, **spec_overrides)
  else:
    prelim_spec = SamplingSpecification(grid_mode=False, **spec_overrides)

  # Validate omit_aa_per_position against final resolved model_family.
  _refuse_unsupported_omit_per_position(prelim_spec.model_family, resolved_omit_aa_per_position)
  prelim_spec = _apply_post_init_family_options_and_sidechain(
    prelim_spec,
    params,
    job_id=row.job_id,
  )

  # Route strictly through campaign_sampling_spec_payload so every SamplingSpecification field
  # is accounted for by spec_partition and CAMPAIGN_OWNED_KEYS are stamped uniformly.
  campaign_owned: dict[str, Any] = {
    "grid_mode": True,
    "samples_chunk_size": row.sample_count,
    "job_id": logical_job_id,
    "chunk_id": row.chunk_id,
    "sample_start": row.sample_start,
    "sample_count": row.sample_count,
    "output_path": resolved_output_path,
    "output_zarr_path": resolved_output_path,
    "output_h5_path": resolved_output_path,
  }
  payload = campaign_sampling_spec_payload(prelim_spec, campaign_owned=campaign_owned)
  _validate_sampling_spec_lengths(payload, row_hash=row.manifest_row_hash)
  _validate_sampling_spec_logits(payload, row_hash=row.manifest_row_hash)

  spec = sampling_spec_from_payload(payload)
  metadata = {
    "logical_job_id": logical_job_id,
    "resolved_output_path": resolved_output_path,
    "fixed_policy": resolved_fixed_policy,
    "state_weight_profile": resolved_sw_profile,
  }
  return payload, spec, metadata


def sampling_spec_from_payload(payload: Mapping[str, Any]) -> SamplingSpecification:
  """Reconstruct a :class:`SamplingSpecification` from a ``campaign_sampling_spec_payload`` dict."""
  migrated = migrate_removed_spec_keys(payload)
  coerced = {
    key: _coerce_field_value(SamplingSpecification, key, value) for key, value in migrated.items()
  }
  return SamplingSpecification(**coerced)


def sampling_spec_payload_from_xtrax_row(
  row: ManifestRow,
  *,
  base_spec: SamplingSpecification | None = None,
  output_dir: str | Path | None = None,
  fixed_arms: Mapping[str, Any] | None = None,
  state_weight_profiles: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  """Build the canonical ``campaign_sampling_spec_payload`` dict for an ``xtrax`` row."""
  payload, _, _ = _build_payload_and_metadata(
    row,
    base_spec=base_spec,
    output_dir=output_dir,
    fixed_arms=fixed_arms,
    state_weight_profiles=state_weight_profiles,
  )
  return payload


def spec_from_xtrax_row(
  row: ManifestRow,
  *,
  base_spec: SamplingSpecification | None = None,
  output_dir: str | Path | None = None,
  fixed_arms: Mapping[str, Any] | None = None,
  state_weight_profiles: Mapping[str, Any] | None = None,
) -> SamplingSpecification:
  """Map a stripped :class:`xtrax.campaign.ManifestRow` into a :class:`SamplingSpecification`.

  Routes strictly through :func:`aminx.host.spec_partition.campaign_sampling_spec_payload`
  so every control knob is validated and round-trips losslessly. Strips trailing
  ``_chunk_{chunk_id:03d}`` from ``row.job_id`` so ``grid_v1`` chunk invariance holds.
  """
  _, spec, _ = _build_payload_and_metadata(
    row,
    base_spec=base_spec,
    output_dir=output_dir,
    fixed_arms=fixed_arms,
    state_weight_profiles=state_weight_profiles,
  )
  return spec


def rows_from_xtrax(
  manifest: CampaignManifest | Sequence[ManifestRow],
  *,
  base_spec: SamplingSpecification | None = None,
  output_dir: str | Path | None = None,
  fixed_arms: Mapping[str, Any] | None = None,
  state_weight_profiles: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
  """Convert an ``xtrax`` :class:`CampaignManifest` (or row sequence) to ``aminx`` row dicts.

  Each returned dict carries ``"sampling_spec"`` (built via
  :func:`campaign_sampling_spec_payload`), stripped ``"job_id"``, resolved
  ``"output_h5_path"``, ``"fixed_policy"``, ``"state_weight_profile"``, and maps
  ``row.arm_id`` -> ``"backend_arm_id"`` whenever the resolved ``model_family`` is
  driver-backed (:data:`DRIVER_MODEL_FAMILIES`).
  """
  source_rows = _extract_manifest_rows(manifest)
  out: list[dict[str, Any]] = []
  for row in source_rows:
    payload, spec, meta = _build_payload_and_metadata(
      row,
      base_spec=base_spec,
      output_dir=output_dir,
      fixed_arms=fixed_arms,
      state_weight_profiles=state_weight_profiles,
    )
    row_dict: dict[str, Any] = {
      "manifest_row_hash": row.manifest_row_hash,
      "input_hash": row.input_hash,
      "campaign_id": row.campaign_id,
      "job_id": meta["logical_job_id"],
      "xtrax_job_id": row.job_id,
      "chunk_id": row.chunk_id,
      "sample_start": row.sample_start,
      "sample_count": row.sample_count,
      "arm_id": row.arm_id,
      "arm_backend": row.arm_backend,
      "model_family": spec.model_family,
      "checkpoint_id": spec.checkpoint_id,
      "fixed_policy": meta["fixed_policy"],
      "state_weight_profile": meta["state_weight_profile"],
      "output_locator": row.output_locator,
      "output_h5_path": meta["resolved_output_path"],
      "sampling_spec": payload,
    }
    row_client_hash = _row_client_input_hash(row)
    if row_client_hash is not None:
      row_dict["client_input_hash"] = row_client_hash
    row_scope_key = _row_seed_scope_key(row)
    if row_scope_key is not None:
      row_dict["seed_scope_key"] = row_scope_key
    if spec.model_family in DRIVER_MODEL_FAMILIES:
      row_dict["backend_arm_id"] = row.arm_id
    out.append(row_dict)
  return out


def compute_xtrax_row_input_hash(
  row: ManifestRow,
  *,
  base_spec: SamplingSpecification | None = None,
  output_dir: str | Path | None = None,
  fixed_arms: Mapping[str, Any] | None = None,
  state_weight_profiles: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
  """Compute ``aminx``'s unit input hash and components for an ``xtrax`` :class:`ManifestRow`.

  Because :func:`aminx.host.campaign.compute_unit_input_hash` excludes output paths, the
  returned digest is invariant to ``row.output_locator`` (including ``xtrax``'s attempt-dir
  redirection during execution).
  """
  payload = sampling_spec_payload_from_xtrax_row(
    row,
    base_spec=base_spec,
    output_dir=output_dir,
    fixed_arms=fixed_arms,
    state_weight_profiles=state_weight_profiles,
  )
  return compute_unit_input_hash(payload)


def attach_client_input_hashes(
  manifest: CampaignManifest,
  *,
  base_spec: SamplingSpecification | None = None,
  output_dir: str | Path | None = None,
  fixed_arms: Mapping[str, Any] | None = None,
  state_weight_profiles: Mapping[str, Any] | None = None,
) -> CampaignManifest:
  """Return a copy of ``manifest`` whose rows carry their ``aminx`` input hash.

  The hash is stored as ``client_input_hash`` and in the row's parameters, so it is part of
  ``xtrax``'s ``input_hash``, ``manifest_row_hash`` and default output locator: a unit computed
  under other settings, inputs or numerics is a different unit and is recomputed into its own
  store. A locator that is not the default is kept.
  """
  from xtrax.campaign.manifest import build_manifest_row, default_output_locator  # noqa: PLC0415

  updated_rows = []
  for row in manifest.rows:
    client_hash, _ = compute_xtrax_row_input_hash(
      row,
      base_spec=base_spec,
      output_dir=output_dir,
      fixed_arms=fixed_arms,
      state_weight_profiles=state_weight_profiles,
    )
    custom = row.output_locator != default_output_locator(row.campaign_id, row.manifest_row_hash)
    updated_rows.append(
      build_manifest_row(
        campaign_id=row.campaign_id,
        job_id=row.job_id,
        chunk_id=row.chunk_id,
        sample_start=row.sample_start,
        sample_count=row.sample_count,
        target_input=row.target_input,
        arm_id=row.arm_id,
        arm_backend=row.arm_backend,
        seed=row.seed,
        parameters={**row.parameters, _REUSE_KEY: _reuse_key(client_hash)},
        output_locator=row.output_locator if custom else None,
        resource_requirements=row.resource_requirements,
        client_input_hash=client_hash,
        seed_scope_key=row.seed_scope_key,
      ),
    )
  return dataclasses.replace(manifest, rows=updated_rows)


@dataclass(frozen=True)
class AminxCampaignUnitFn:
  """Picklable inner-compute callable for ``xtrax.campaign`` executors.

  Executes ``aminx``'s inner compute directly into ``row.output_locator`` (which
  ``xtrax`` redirects to an isolated ``attempt_dir`` while holding the unit lease):

  - multistate rows (``len(spec.inputs) > 1``) -> :func:`sample_multistate_poe_campaign_row`
  - ``thermompnn`` rows -> :func:`score` + driver ``write_outputs``
  - all other rows -> :func:`sample`

  Never calls legacy ``run_manifest_row``: ``xtrax`` owns leasing, staging, timeouts,
  and ``.done.json`` markers.
  """

  base_spec: SamplingSpecification | None = None
  output_dir: str | Path | None = None
  fixed_arms: Mapping[str, Any] | None = None
  state_weight_profiles: Mapping[str, Any] | None = None
  verify_client_input_hash: bool = True
  sample_fn: Callable[[SamplingSpecification], dict[str, Any]] | None = None
  multistate_poe_fn: Callable[[SamplingSpecification], dict[str, Any]] | None = None

  def check_reuse(
    self,
    manifest: CampaignManifest,
    output_dir: str | Path,
    row_indices: Sequence[int] | None = None,
  ) -> None:
    """Refuse a run that could reuse a unit computed under other settings or numerics.

    ``xtrax`` skips a finished unit without calling any client code, matching only its own row
    hashes. Every scheduled row must therefore carry the input hash this code computes for it,
    and a store at a row's path must be that row's. Nothing is moved or written.

    Raises:
        InputHashMismatchError: A row has no reuse key or another one, or its store belongs to
          another unit.
    """
    indices = range(len(manifest.rows)) if row_indices is None else row_indices
    for index in indices:
      row = manifest.rows[index]
      self._require_current(row)
      store = Path(_resolve_locator_path(row.output_locator, output_dir))
      marker = store.with_name(f"{store.name}.done.json")
      if marker.exists():
        found = json.loads(marker.read_text(encoding="utf-8")).get("manifest_row_hash")
        if found != row.manifest_row_hash:
          msg = (
            f"ManifestRow({row.job_id!r}): {store} holds another unit's output. It is left "
            "as it is; use a new output folder."
          )
          raise InputHashMismatchError(msg)

  def _require_current(self, row: ManifestRow) -> None:
    current, _ = compute_xtrax_row_input_hash(
      row,
      base_spec=self.base_spec,
      output_dir=self.output_dir,
      fixed_arms=self.fixed_arms,
      state_weight_profiles=self.state_weight_profiles,
    )
    recorded = row.parameters.get(_REUSE_KEY)
    if recorded == _reuse_key(current):
      return
    what = "no reuse key" if recorded is None else "another reuse key"
    msg = (
      f"ManifestRow({row.job_id!r}) records {what}: it was not planned for these settings, "
      "inputs and numerics, and an output already stored for it is not reused or changed. "
      "Call attach_client_input_hashes on the manifest and run the result (units go to new "
      "stores). A new output folder alone does not help: the rows would still be refused."
    )
    raise InputHashMismatchError(msg)

  def __call__(self, row: ManifestRow) -> dict[str, Any]:
    self._require_current(row)
    payload, spec, meta = _build_payload_and_metadata(
      row,
      base_spec=self.base_spec,
      output_dir=self.output_dir,
      fixed_arms=self.fixed_arms,
      state_weight_profiles=self.state_weight_profiles,
    )
    row_client_hash = _row_client_input_hash(row)
    if self.verify_client_input_hash and row_client_hash is not None:
      recomputed_hash, _ = compute_unit_input_hash(payload)
      if recomputed_hash != row_client_hash:
        msg = (
          f"ManifestRow({row.job_id!r}) client_input_hash mismatch: "
          f"expected {row_client_hash!r}, recomputed {recomputed_hash!r}."
        )
        raise InputHashMismatchError(msg)

    output_target = Path(meta["resolved_output_path"])
    output_target.parent.mkdir(parents=True, exist_ok=True)

    is_multistate_poe = isinstance(spec.inputs, (list, tuple)) and len(spec.inputs) > 1
    if spec.model_family == "thermompnn":
      score_spec = ScoringSpecification(
        inputs=spec.inputs,
        model_family="thermompnn",
        checkpoint_id=spec.checkpoint_id,
        thermompnn=spec.thermompnn,
        output_kind="ddg",
        random_seed=spec.random_seed,
        return_logits=False,
      )
      result = score(score_spec)
      thermo_drv: Any = FAMILY_DRIVERS.get("thermompnn")
      if thermo_drv is None:
        msg = "thermompnn family driver is not registered."
        raise RuntimeError(msg)
      structs: Mapping[str, Any] = (
        result.get("structures", {}) if isinstance(result, Mapping) else {}
      )
      first_raw: Any = next(iter(structs.values()), {})
      first_struct: Mapping[str, Any] = first_raw if isinstance(first_raw, Mapping) else {}
      thermo_arrays = first_struct.get("arrays", {})
      thermo_drv.write_outputs(
        output_target,
        thermo_arrays,
        structure_id=str(first_struct.get("structure_id", "structure_0")),
      )
    elif is_multistate_poe:
      poe_runner = self.multistate_poe_fn or sample_multistate_poe_campaign_row
      result = poe_runner(spec)
    else:
      ar_runner = self.sample_fn or sample
      result = ar_runner(spec)

    if not output_target.exists():
      msg = (
        f"Inner aminx compute for job_id={row.job_id!r} completed without creating expected "
        f"output store at {output_target}."
      )
      raise RuntimeError(msg)
    return result


def _reuse_key(input_hash: str) -> str:
  """``"<epoch>:<input hash>"``: the epoch stays readable where the hash cannot be recomputed."""
  return f"{campaign_rules.SAMPLING_NUMERICS_EPOCH}:{input_hash}"


def _is_aminx_row(row: ManifestRow) -> bool:
  backend = str(row.arm_backend).strip()
  if backend in _GENERIC_AMINX_BACKENDS or backend in MODEL_FAMILIES:
    return True
  try:
    normalize_backend_arm(backend)
  except ValueError:
    return False
  return True


def _refuse_finished_stale(
  manifest: CampaignManifest,
  output_dir: str | Path,
  row_indices: Sequence[int] | None,
) -> None:
  """For a unit function this module cannot look into: refuse a finished row by its epoch alone.

  The full key needs the function's ``base_spec``, so only the recorded epoch is compared.
  """
  indices = range(len(manifest.rows)) if row_indices is None else row_indices
  for index in indices:
    row = manifest.rows[index]
    epoch = str(row.parameters.get(_REUSE_KEY, "")).partition(":")[0]
    if not _is_aminx_row(row) or epoch == str(campaign_rules.SAMPLING_NUMERICS_EPOCH):
      continue
    store = Path(_resolve_locator_path(row.output_locator, output_dir))
    if store.with_name(f"{store.name}.done.json").exists():
      msg = (
        f"ManifestRow({row.job_id!r}) records "
        f"{f'numerics epoch {epoch}' if epoch else 'no numerics epoch'}, not "
        f"{campaign_rules.SAMPLING_NUMERICS_EPOCH}, and {store} is finished, so it would be "
        "reused. It is left as it is. For aminx rows, call attach_client_input_hashes on the "
        "manifest and run the result (units go to new stores); a new output folder works for "
        "one run only, and the next resume there is refused again. If these rows belong to "
        "another package that shares a backend name with aminx, attaching does not apply: "
        "resume them in a process that does not import aminx.host.xtrax_campaign."
      )
      raise InputHashMismatchError(msg)


def _check_before_skip(
  unit_fn: object,
  fn_spec: str | None,
  manifest: CampaignManifest,
  output_dir: str | Path,
  row_indices: Sequence[int] | None,
) -> None:
  """Check the unit function that will compute, before ``xtrax`` skips anything.

  ``SlurmArrayExecutor`` drops the unit function it is given: its tasks import ``fn_spec``.
  """
  if fn_spec:
    from xtrax.cli.loader import load_fn  # noqa: PLC0415

    try:
      unit_fn = load_fn(fn_spec)
    except Exception:  # noqa: BLE001 - unimportable here: the row check below still applies
      unit_fn = None
  if isinstance(unit_fn, AminxCampaignUnitFn):
    unit_fn.check_reuse(manifest, output_dir, row_indices)
  else:
    _refuse_finished_stale(manifest, output_dir, row_indices)


def _guard_xtrax_executors() -> None:
  """Wrap the ``xtrax`` executors so ``aminx`` rows are checked before a unit is skipped.

  ``xtrax`` has no hook for this. Rows of other backends are not looked at.
  """
  try:
    from xtrax import campaign  # noqa: PLC0415
  except ImportError:
    return

  def _wrap_run(run: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(run)
    def guarded(self: Any, manifest: Any, unit_fn: Any, **kwargs: Any) -> Any:  # noqa: ANN401
      _check_before_skip(
        unit_fn,
        getattr(self, "fn_spec", None),
        manifest,
        kwargs["output_dir"],
        kwargs.get("row_indices"),
      )
      return run(self, manifest, unit_fn, **kwargs)

    return guarded

  def _wrap_script(generate: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(generate)
    def guarded(
      self: Any,  # noqa: ANN401
      manifest: Any,  # noqa: ANN401
      output_dir: Any,  # noqa: ANN401
      **kwargs: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
      if kwargs.get("resume", True):
        _check_before_skip(
          None,
          kwargs.get("fn_spec") or self.fn_spec,
          manifest,
          output_dir,
          kwargs.get("row_indices"),
        )
      return generate(self, manifest, output_dir, **kwargs)

    return guarded

  for name, method, wrap in (
    ("LocalSequentialExecutor", "run", _wrap_run),
    ("LocalProcessPoolExecutor", "run", _wrap_run),
    ("SlurmArrayExecutor", "run", _wrap_run),
    ("SlurmArrayExecutor", "generate_script", _wrap_script),
  ):
    # No default: a renamed class or method must fail here, not go unguarded.
    executor = getattr(campaign, name)
    if getattr(getattr(executor, method), "_aminx_reuse_guard", False):
      continue
    guarded = wrap(getattr(executor, method))
    guarded._aminx_reuse_guard = True  # type: ignore[attr-defined]  # noqa: SLF001
    setattr(executor, method, guarded)


# At import, not when a unit function is built: in ``executor.run(manifest, make_aminx_unit_fn())``
# Python looks ``run`` up before it builds the argument.
_guard_xtrax_executors()


def make_aminx_unit_fn(
  *,
  base_spec: SamplingSpecification | None = None,
  output_dir: str | Path | None = None,
  fixed_arms: Mapping[str, Any] | None = None,
  state_weight_profiles: Mapping[str, Any] | None = None,
  verify_client_input_hash: bool = True,
  sample_fn: Callable[[SamplingSpecification], dict[str, Any]] | None = None,
  multistate_poe_fn: Callable[[SamplingSpecification], dict[str, Any]] | None = None,
) -> AminxCampaignUnitFn:
  """Construct a picklable inner-compute ``unit_fn`` for ``xtrax.campaign`` executors."""
  return AminxCampaignUnitFn(
    base_spec=base_spec,
    output_dir=output_dir,
    fixed_arms=fixed_arms,
    state_weight_profiles=state_weight_profiles,
    verify_client_input_hash=verify_client_input_hash,
    sample_fn=sample_fn,
    multistate_poe_fn=multistate_poe_fn,
  )


def _runtime_path_kind(spec: SamplingSpecification) -> Literal["single_state_ar", "multistate_poe"]:
  if isinstance(spec.inputs, (list, tuple)) and len(spec.inputs) > 1:
    return "multistate_poe"
  return "single_state_ar"


def _poe_noise_schedule(spec: SamplingSpecification) -> tuple[float, ...]:
  noise_val = spec.run_spec.sampling.backbone_noise
  if isinstance(noise_val, (list, tuple)):
    return tuple(float(v) for v in noise_val)
  return (float(noise_val),)


def _poe_temperature_schedule(spec: SamplingSpecification) -> tuple[float | None, ...]:
  return tuple(None if t is None else float(t) for t in mpnn_temperatures(spec.run_spec))


def audit_aminx_campaign_seed_policy(
  manifest: CampaignManifest | Sequence[ManifestRow],
  *,
  base_spec: SamplingSpecification | None = None,
  output_dir: str | Path | None = None,
  fixed_arms: Mapping[str, Any] | None = None,
  state_weight_profiles: Mapping[str, Any] | None = None,
) -> AminxC3AuditReport:
  """Run ``aminx`` domain C3 seed-policy invariants across an ``xtrax`` manifest.

  Companion to :func:`xtrax.campaign.audit_campaign_seed_policy`. For every group of
  rows sharing a non-``None`` ``seed_scope_key``, verifies:

  1. Equal ``decoding_order_seed``.
  2. Equal ``fixed_position_context``.
  3. Identical structure list & order (``spec.inputs``).
  4. Uniform runtime path: refuses mixing single-state AR (``sample``) and multistate
     PoE (``sample_multistate_poe_campaign_row``) under one ``seed_scope_key``.
  5. For multistate PoE rows sharing a ``seed_scope_key``, verifies matching
     ``sample_start`` alignment across partner units/chunks and matching positional
     ``(noise_idx, temp_idx)`` schedules (``backbone_noise`` and ``temperature`` tuples).
  """
  source_rows = _extract_manifest_rows(manifest)
  findings: list[AminxC3AuditFinding] = []

  if not source_rows:
    findings.append(
      AminxC3AuditFinding(
        code="empty_manifest",
        severity="error",
        message="Manifest contains no rows to audit.",
      ),
    )
    return AminxC3AuditReport(
      ok=False,
      findings=tuple(findings),
      rows_audited=0,
      scoped_groups_audited=0,
    )

  scoped_groups: dict[str, list[tuple[ManifestRow, SamplingSpecification]]] = {}
  for row in source_rows:
    row_scope_key = _row_seed_scope_key(row)
    try:
      spec = spec_from_xtrax_row(
        row,
        base_spec=base_spec,
        output_dir=output_dir,
        fixed_arms=fixed_arms,
        state_weight_profiles=state_weight_profiles,
      )
    except (ValueError, TypeError, SpecPartitionError) as exc:
      findings.append(
        AminxC3AuditFinding(
          code="invalid_row_spec",
          severity="error",
          message=f"Row {row.job_id!r} failed aminx spec validation: {exc}",
          seed_scope_key=row_scope_key,
          job_ids=(row.job_id,),
        ),
      )
      continue
    if row_scope_key is not None:
      scoped_groups.setdefault(row_scope_key, []).append((row, spec))

  for scope_key, group in sorted(scoped_groups.items()):
    group_job_ids = tuple(r.job_id for r, _ in group)

    # 1. Equal decoding_order_seed
    decoding_seeds = {spec.run_spec.sampling.decoding_order_seed for _, spec in group}
    if len(decoding_seeds) > 1:
      findings.append(
        AminxC3AuditFinding(
          code="decoding_order_seed_mismatch",
          severity="error",
          message=(
            f"Rows sharing seed_scope_key={scope_key!r} disagree on decoding_order_seed: "
            f"{sorted(decoding_seeds, key=lambda x: (-1 if x is None else 0, x or 0))}."
          ),
          seed_scope_key=scope_key,
          job_ids=group_job_ids,
        ),
      )

    # 2. Equal fixed_position_context
    fixed_contexts = {spec.run_spec.sampling.fixed_position_context for _, spec in group}
    if len(fixed_contexts) > 1:
      findings.append(
        AminxC3AuditFinding(
          code="fixed_position_context_mismatch",
          severity="error",
          message=(
            f"Rows sharing seed_scope_key={scope_key!r} disagree on fixed_position_context: "
            f"{sorted(fixed_contexts)}."
          ),
          seed_scope_key=scope_key,
          job_ids=group_job_ids,
        ),
      )

    # 3. Uniform runtime path: refuse AR-vs-PoE sharing a seed_scope_key
    runtime_paths = {_runtime_path_kind(spec) for _, spec in group}
    if len(runtime_paths) > 1:
      findings.append(
        AminxC3AuditFinding(
          code="ar_vs_poe_scope_collision",
          severity="error",
          message=(
            f"Rows sharing seed_scope_key={scope_key!r} mix single-state AR and multistate PoE "
            "runtime paths; seed_scope_key may only pair draws within the same runtime path."
          ),
          seed_scope_key=scope_key,
          job_ids=group_job_ids,
        ),
      )

    # 4. Identical structure list & order
    structure_lists = {tuple(_normalize_inputs(spec.inputs)) for _, spec in group}
    if len(structure_lists) > 1:
      findings.append(
        AminxC3AuditFinding(
          code="structure_list_mismatch",
          severity="error",
          message=(
            f"Rows sharing seed_scope_key={scope_key!r} disagree on structure list or order: "
            f"{sorted(structure_lists)}."
          ),
          seed_scope_key=scope_key,
          job_ids=group_job_ids,
        ),
      )

    # 5. For PoE rows sharing a seed_scope_key, verify matching (sample_start, noise_idx, temp_idx)
    if runtime_paths == {"multistate_poe"}:
      # Verify sample_start alignment across partner units (respecting legitimate multi-chunk
      # splitting where each partner unit carries the same (chunk_id, sample_start) schedule).
      unit_chunk_schedules: dict[tuple[str, str], set[tuple[int, int]]] = {}
      chunk_to_starts: dict[int, set[int]] = {}
      for row, _ in group:
        logical_id = strip_xtrax_chunk_suffix(row.job_id, row.chunk_id)
        unit_chunk_schedules.setdefault((row.arm_id, logical_id), set()).add(
          (row.chunk_id, row.sample_start),
        )
        chunk_to_starts.setdefault(row.chunk_id, set()).add(row.sample_start)

      chunk_start_conflict = any(len(starts) > 1 for starts in chunk_to_starts.values())
      unit_schedules = {frozenset(sched) for sched in unit_chunk_schedules.values()}
      if chunk_start_conflict or (len(unit_chunk_schedules) > 1 and len(unit_schedules) > 1):
        findings.append(
          AminxC3AuditFinding(
            code="poe_sample_start_mismatch",
            severity="error",
            message=(
              f"Multistate PoE rows sharing seed_scope_key={scope_key!r} disagree on "
              f"sample_start alignment across partner units/chunks: "
              f"{sorted(sorted(s) for s in unit_schedules)}."
            ),
            seed_scope_key=scope_key,
            job_ids=group_job_ids,
          ),
        )

      # Verify positional noise_idx alignment (backbone_noise tuple equality).
      noise_schedules = {_poe_noise_schedule(spec) for _, spec in group}
      if len(noise_schedules) > 1:
        findings.append(
          AminxC3AuditFinding(
            code="poe_noise_idx_mismatch",
            severity="error",
            message=(
              f"Multistate PoE rows sharing seed_scope_key={scope_key!r} disagree on positional "
              f"noise_idx schedule (backbone_noise): {sorted(noise_schedules)}."
            ),
            seed_scope_key=scope_key,
            job_ids=group_job_ids,
          ),
        )

      # Verify positional temp_idx alignment (temperature tuple equality).
      temp_schedules = {_poe_temperature_schedule(spec) for _, spec in group}
      if len(temp_schedules) > 1:
        findings.append(
          AminxC3AuditFinding(
            code="poe_temp_idx_mismatch",
            severity="error",
            message=(
              f"Multistate PoE rows sharing seed_scope_key={scope_key!r} disagree on positional "
              f"temp_idx schedule (temperature): "
              f"{sorted(temp_schedules, key=lambda seq: tuple(-1.0 if x is None else x for x in seq))}."
            ),
            seed_scope_key=scope_key,
            job_ids=group_job_ids,
          ),
        )

  return AminxC3AuditReport(
    ok=not any(f.severity == "error" for f in findings),
    findings=tuple(findings),
    rows_audited=len(source_rows),
    scoped_groups_audited=len(scoped_groups),
  )


__all__ = [
  "AminxC3AuditFinding",
  "AminxC3AuditReport",
  "AminxCampaignUnitFn",
  "attach_client_input_hashes",
  "audit_aminx_campaign_seed_policy",
  "compute_xtrax_row_input_hash",
  "make_aminx_unit_fn",
  "rows_from_xtrax",
  "sampling_spec_from_payload",
  "sampling_spec_payload_from_xtrax_row",
  "spec_from_xtrax_row",
  "strip_xtrax_chunk_suffix",
]
