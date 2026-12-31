"""Which design options a family driver applies, and the refusal for the ones it does not.

A family driver builds its own inputs and never sees the stock MPNN path, so a specification
field it does not read has no effect on the result. This module stops that from happening
without a message.

* :data:`OPTIONS` is the catalogue of design options: things a caller sets to change which
  designs or scores come back.
* :data:`NOT_DESIGN_FIELDS` lists every other specification field with the reason it is not one.
* Each driver declares a :class:`DesignSupport` with a decision for **every** catalogued option.
* :func:`refuse_unhonoured_options` is the one check. It runs before a driver loads weights.

An option left at its default never triggers a refusal. A field that is in neither table, or an
option a driver has no decision for, is refused when set to a non-default value.

This module does not import :mod:`aminx.run.specs` (which imports ``host.family_driver``).
"""

from __future__ import annotations

import dataclasses
import numbers
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

ALL = "*"


class Option(NamedTuple):
  """One design option: the specification fields behind it, a set-test and what to do instead."""

  fields: tuple[str, ...]
  is_set: Callable[[Any], bool]
  advice: str


class Partial(NamedTuple):
  """Honoured only in part. ``note`` says which part; the driver's own checks still apply."""

  purposes: tuple[str, ...]
  note: str


class DesignSupport(NamedTuple):
  """A driver's decision for every design option.

  ``honoured`` and ``partial`` name the purposes in which the option is applied (``"*"`` for
  all, ``"score:*"`` for every score purpose); any other purpose refuses it. ``refused`` options
  are refused in every purpose. ``not_relevant`` options cannot change the driver's result, with
  the reason. ``advice`` overrides the catalogue's "what to do instead" text.
  """

  honoured: Mapping[str, tuple[str, ...]]
  partial: Mapping[str, Partial]
  not_relevant: Mapping[str, str]
  refused: tuple[str, ...]
  advice: Mapping[str, str] = {}

  def names(self) -> list[str]:
    """Every option named in any of the four groups (with repeats, so tests can find them)."""
    return [*self.honoured, *self.partial, *self.not_relevant, *self.refused]


_MISSING = object()


def _default_of(spec: Any, name: str) -> Any:  # noqa: ANN401
  for item in dataclasses.fields(spec):
    if item.name != name:
      continue
    if item.default is not dataclasses.MISSING:
      return item.default
    if item.default_factory is not dataclasses.MISSING:
      return item.default_factory()
  return _MISSING


def _not_default(name: str) -> Callable[[Any], bool]:
  """Set when the field exists on the specification and differs from its class default."""

  def is_set(spec: Any) -> bool:  # noqa: ANN401
    value = getattr(spec, name, _MISSING)
    if value is _MISSING:
      return False
    default = _default_of(spec, name)
    if value is default:
      return False
    if default is None or default is _MISSING:
      return value is not None
    return bool(np.any(value != default)) if isinstance(value, np.ndarray) else value != default

  return is_set


def _present(name: str) -> Callable[[Any], bool]:
  """Set when not ``None`` and not an empty collection."""

  def is_set(spec: Any) -> bool:  # noqa: ANN401
    value = getattr(spec, name, None)
    if value is None:
      return False
    if isinstance(value, (str, list, tuple, Mapping, set, frozenset)):
      return len(value) > 0
    size = getattr(value, "size", None)
    return not (isinstance(size, numbers.Integral) and size == 0)

  return is_set


def _nonzero(name: str) -> Callable[[Any], bool]:
  """Like :func:`_present`, but an all-zero array or mask is a no-op and counts as unset."""
  present = _present(name)

  def is_set(spec: Any) -> bool:  # noqa: ANN401
    if not present(spec):
      return False
    try:
      array = np.asarray(getattr(spec, name))
    except (TypeError, ValueError):
      return True
    if array.dtype == object or array.ndim == 0:
      return True
    return bool(np.any(array != 0))

  return is_set


def _omit_aa(spec: Any) -> bool:  # noqa: ANN401
  value = getattr(spec, "omit_aa", None)
  if value is None:
    return False
  tokens = (value,) if isinstance(value, str) else tuple(value)
  return any(tokens)


def _temperature(spec: Any) -> bool:  # noqa: ANN401
  value = getattr(spec, "temperature", _MISSING)
  if value is _MISSING:
    return False
  if hasattr(spec, "output_kind"):
    return value != _default_of(spec, "temperature")
  from aminx.run.spec import UNSET, _as_temperature_tuple, _DefaultTemperature  # noqa: PLC0415

  if isinstance(value, _DefaultTemperature):
    return False
  if spec.model_family == "caliby":
    from aminx.run.options import CalibyOptions  # noqa: PLC0415

    options = getattr(spec, "caliby", None) or CalibyOptions()
    return tuple(value) != (float(options.potts_temperature),)
  if spec.model_family == "protonpottsmpnn":
    from aminx.run.options import ProtonPottsOptions  # noqa: PLC0415

    proton = getattr(spec, "protonpotts", None) or ProtonPottsOptions()
    return tuple(value) != (float(proton.temperature),)
  return tuple(value) != _as_temperature_tuple(UNSET, spec.model_family)


def _ligand_required(spec: Any) -> bool:  # noqa: ANN401
  return getattr(spec, "ligand_conditioning", None) is True


def _ligand_ablation(spec: Any) -> bool:  # noqa: ANN401
  """An explicit ``False`` that the run would not act on.

  LASErMPNN reads the structure's ligand unless ``laser.ignore_ligand`` is set, so ``False`` needs
  that switch there, in a campaign row too. The other driver families read no ligand: campaign
  planners write ``False`` on their rows themselves, so it is not the caller's request there.
  """
  if getattr(spec, "ligand_conditioning", _MISSING) is not False:
    return False
  if getattr(spec, "model_family", None) == "lasermpnn":
    return not getattr(getattr(spec, "laser", None), "ignore_ligand", False)
  if hasattr(spec, "output_kind"):  # nothing is read, so there is nothing to leave out
    return False
  return not getattr(spec, "campaign_mode", False)


def _noise_bundles(spec: Any, feature: str | None = None) -> list[Any]:  # noqa: ANN401
  return [
    bundle
    for bundle in getattr(spec, "noise", ()) or ()
    if bundle.enabled and (feature is None or bundle.feature_type == feature)
  ]


def _backbone_noise(spec: Any) -> bool:  # noqa: ANN401
  return any(
    tuple(float(level) for level in bundle.noise_levels) not in ((), (0.0,))
    for bundle in _noise_bundles(spec, "backbone")
  )


def _noise_mode(spec: Any) -> bool:  # noqa: ANN401
  return any(bundle.mode != "direct" for bundle in _noise_bundles(spec))


def _electrostatic_noise(spec: Any) -> bool:  # noqa: ANN401
  return bool(_noise_bundles(spec, "electrostatic"))


def _vdw_noise(spec: Any) -> bool:  # noqa: ANN401
  return bool(_noise_bundles(spec, "vdw"))


def _sample_start(spec: Any) -> bool:  # noqa: ANN401
  return bool(getattr(spec, "sample_start", None))


def _sample_count(spec: Any) -> bool:  # noqa: ANN401
  count = getattr(spec, "sample_count", None)
  return count is not None and count != getattr(spec, "num_samples", None)


def _options_block(name: str) -> Callable[[Any], bool]:
  """A family options block that is neither ``None`` nor its class's defaults."""

  def is_set(spec: Any) -> bool:  # noqa: ANN401
    value = getattr(spec, name, None)
    return value is not None and value != type(value)()

  return is_set


def _field(name: str, advice: str, test: Callable[[str], Callable[[Any], bool]] = _not_default) -> Option:
  return Option((name,), test(name), advice)


_UNSET_IT = "Leave it at its default."
_STOCK_ONLY = "Leave it at its default, or use a ProteinMPNN or LigandMPNN checkpoint."


def _family_block(name: str, family: str) -> Option:
  advice = f"Remove it: these options only apply with model_family={family!r}."
  return Option((name,), _options_block(name), advice)


_NOISE_FIELDS = ("noise", "backbone_noise", "backbone_noise_mode")

OPTIONS: dict[str, Option] = {
  # How many designs, and how they are drawn.
  "num_samples": _field("num_samples", "Set num_samples=1."),
  "num_samples_per_pdb": _field("num_samples_per_pdb", _UNSET_IT),
  "sample_start": Option(
    ("sample_start",),
    _sample_start,
    "This driver makes one design call per structure and numbers no designs after it, so a later "
    "chunk would repeat the first one. Make all designs in one call, or use another random_seed.",
  ),
  "sample_count": Option(
    ("sample_count",),
    _sample_count,
    "Family drivers draw num_samples designs; set num_samples equal to sample_count, or plan "
    "a campaign manifest again.",
  ),
  "temperature": Option(("temperature",), _temperature, _UNSET_IT),
  "sampling_strategy": _field("sampling_strategy", "Use sampling_strategy='temperature'."),
  "iterations": _field("iterations", _STOCK_ONLY),
  "learning_rate": _field("learning_rate", _STOCK_ONLY),
  "use_concrete": _field("use_concrete", _STOCK_ONLY),
  "concrete_tau_start": _field("concrete_tau_start", _STOCK_ONLY),
  "concrete_tau_end": _field("concrete_tau_end", _STOCK_ONLY),
  # Constraints and biases.
  "bias": _field("bias", _STOCK_ONLY, _nonzero),
  "fixed_positions": _field("fixed_positions", _STOCK_ONLY, _present),
  "fixed_mask": _field("fixed_mask", _STOCK_ONLY, _nonzero),
  "fixed_tokens": _field("fixed_tokens", _STOCK_ONLY, _present),
  "omit_aa": Option(("omit_aa",), _omit_aa, _STOCK_ONLY),
  "omit_aa_per_position": _field("omit_aa_per_position", _STOCK_ONLY, _present),
  "pssm_jsonl": _field("pssm_jsonl", _STOCK_ONLY),
  "pssm_multi": _field("pssm_multi", _STOCK_ONLY),
  "pssm_threshold": _field("pssm_threshold", _STOCK_ONLY),
  "pssm_log_odds_flag": _field("pssm_log_odds_flag", _STOCK_ONLY),
  "pssm_bias_flag": _field("pssm_bias_flag", _STOCK_ONLY),
  # How input files are read.
  "residue_numbering": _field("residue_numbering", _UNSET_IT),
  # Ties and several states.
  "tied_positions": _field("tied_positions", _STOCK_ONLY, _present),
  "tie_group_map": _field("tie_group_map", _STOCK_ONLY, _present),
  "tie_combination": _field("tie_combination", _STOCK_ONLY),
  "tie_weights": _field("tie_weights", _STOCK_ONLY, _present),
  "pass_mode": _field("pass_mode", _STOCK_ONLY),
  "state_weights": _field("state_weights", _STOCK_ONLY, _present),
  "state_position_map": _field("state_position_map", _STOCK_ONLY, _present),
  "gap_averaging": _field("gap_averaging", _STOCK_ONLY),
  "structure_mapping": _field("structure_mapping", _STOCK_ONLY, _present),
  "multi_state_strategy": _field("multi_state_strategy", _STOCK_ONLY),
  "multi_state_temperature": _field("multi_state_temperature", _STOCK_ONLY),
  "multi_state_sharpness": _field("multi_state_sharpness", _STOCK_ONLY),
  "conformational_states": _field("conformational_states", _STOCK_ONLY),
  "average_node_features": _field("average_node_features", _STOCK_ONLY),
  # Decoding order and custom hooks.
  "decoding_order_fn": _field("decoding_order_fn", _STOCK_ONLY),
  "decoding_order_seed": _field("decoding_order_seed", _STOCK_ONLY),
  "fixed_position_context": _field("fixed_position_context", _STOCK_ONLY),
  "wave": _field("wave", _STOCK_ONLY),
  "carry_specs": _field("carry_specs", _STOCK_ONLY, _present),
  "dedup_specs": _field("dedup_specs", _STOCK_ONLY, _present),
  "encoding_fusion": _field("encoding_fusion", _STOCK_ONLY),
  "decoding_fusion": _field("decoding_fusion", _STOCK_ONLY),
  # What is read from the input, and what the model is shown of it.
  "chain_id": _field("chain_id", "Pass a structure file that holds only the chains you want."),
  "model": _field("model", "Pass a structure file that holds only the model you want."),
  "altloc": _field("altloc", "Resolve alternate locations in the structure file first."),
  "topology": _field("topology", "Pass structure files."),
  "foldcomp_database": _field("foldcomp_database", "Pass structure files."),
  "use_preprocessed": _field("use_preprocessed", "Pass structure files."),
  "ligand_conditioning": Option(
    ("ligand_conditioning",),
    _ligand_required,
    "Leave ligand_conditioning unset; a driver does not require or check ligand atoms.",
  ),
  "ligand_ablation": Option(("ligand_conditioning",), _ligand_ablation, _UNSET_IT),
  "ligand_context_path": _field("ligand_context_path", "Put the ligand atoms in the input file."),
  "sidechain_conditioning": _field("sidechain_conditioning", _STOCK_ONLY),
  "ligand_mpnn_use_side_chain_context": Option(
    ("ligand_mpnn_use_side_chain_context",),
    lambda spec: bool(getattr(spec, "ligand_mpnn_use_side_chain_context", None)),
    "Leave it unset; it is a LigandMPNN switch.",
  ),
  "backbone_noise": Option(_NOISE_FIELDS, _backbone_noise, "Use backbone_noise=0.0."),
  "backbone_noise_mode": Option(_NOISE_FIELDS, _noise_mode, "Use the 'direct' noise mode."),
  "electrostatic_noise": Option(
    ("noise", "estat_noise", "estat_noise_mode", "use_electrostatics"),
    _electrostatic_noise,
    _STOCK_ONLY,
  ),
  "vdw_noise": Option(
    ("noise", "vdw_noise", "vdw_noise_mode", "use_vdw"),
    _vdw_noise,
    _STOCK_ONLY,
  ),
  # Weights selected by name rather than by checkpoint.
  "model_weights": _field("model_weights", "Choose the weights with checkpoint_id."),
  "model_version": _field("model_version", "Choose the weights with checkpoint_id."),
  # Scoring.
  "sequences_to_score": _field("sequences_to_score", "Unset sequences_to_score.", _present),
  "ar_mask": _field("ar_mask", _STOCK_ONLY, _present),
  # A field inside a family block that no code reads.
  "emit_dense_hJ": Option(
    ("potts_mpnn",),
    lambda spec: bool(getattr(getattr(spec, "potts_mpnn", None), "emit_dense_hJ", False)),
    "potts_mpnn.emit_dense_hJ is not implemented; leave it False (emit_etab writes the tables).",
  ),
  # Family options blocks.
  "potts_mpnn": _family_block("potts_mpnn", "pottsmpnn"),
  "protonpotts": _family_block("protonpotts", "protonpottsmpnn"),
  "laser": _family_block("laser", "lasermpnn"),
  "caliby": _family_block("caliby", "caliby"),
  "fampnn": _family_block("fampnn", "fampnn"),
  "thermompnn": _family_block("thermompnn", "thermompnn"),
  "frustrampnn": _family_block("frustrampnn", "frustrampnn"),
}

_SELECT = "selects the model or weights; the driver's load applies it"
_OUTPUT = "chooses what is returned or where it is written, not the designs or scores themselves"
_RESOURCE = "batching, memory, device or caching setting"
_LABEL = "provenance or bookkeeping label"
_PADDING = "padding of the stock data loader; family drivers featurize every residue of the file"
_LOADER = "setting of the stock data loader; family drivers read the files in inputs themselves"
_JACOBIAN = "Jacobian specification only; no family driver handles that purpose"
_INSPECT = "inspection specification only; no family driver handles that purpose"
_REFUSED_BY_RUNNER = "the score runner refuses it for a driver-handled purpose before the driver runs"

NOT_DESIGN_FIELDS: dict[str, str] = {
  "inputs": "what is designed or scored; every driver reads it",
  "model_family": _SELECT,
  "checkpoint_id": _SELECT,
  "model_local_path": _SELECT,
  "checkpoint_registry_path": _SELECT,
  "output_kind": "selects the purpose, which the driver accepts or refuses",
  "random_seed": "every driver that draws random numbers keys them from it",
  "seed_scope_key": "refused for driver families by the specification and the family runner",
  "residue_reading": "refused for every family but proteinmpnn by the specification",
  "batch_size": _RESOURCE,
  "noise_batch_size": _RESOURCE,
  "samples_batch_size": _RESOURCE,
  "samples_chunk_size": _RESOURCE,
  "temperature_batch_size": _RESOURCE,
  "logits_memory_budget_mb": _RESOURCE,
  "host_resource_allocation_strategy": _RESOURCE,
  "ram_budget_mb": _RESOURCE,
  "max_workers": _RESOURCE,
  "n_devices": _RESOURCE,
  "cache_path": _RESOURCE,
  "max_buffer_size": _RESOURCE,
  "overwrite_cache": _RESOURCE,
  "use_unified_driver": "switch between stock sampling implementations",
  "max_length": _PADDING,
  "length_bucketing": _PADDING,
  "truncation_strategy": _PADDING,
  "preprocessed_index_path": _LOADER,
  "split": _LOADER,
  "output_dir": _OUTPUT,
  "output_path": _OUTPUT,
  "output_zarr_path": _OUTPUT,
  "output_h5_path": _OUTPUT,
  "return_logits": _OUTPUT,
  "return_logit_fingerprint": _OUTPUT,
  "return_decoding_orders": _OUTPUT,
  "return_all_scores": _OUTPUT,
  "compute_pseudo_perplexity": _OUTPUT,
  "campaign_mode": "campaign output policy",
  "allow_logits_in_campaign": "campaign output policy",
  "run_id": _LABEL,
  "job_id": _LABEL,
  "chunk_id": _LABEL,
  "weight_profile": _LABEL,
  "fixed_group": _LABEL,
  "grid_mode": "campaign lineage flag; its sample_start and sample_count are options above",
  "designable_mask": "only validates scoring masks; it changes no score",
  "ar_masks": _REFUSED_BY_RUNNER,
  "multi_order_num_orders": _REFUSED_BY_RUNNER,
  "return_loss_xy": _REFUSED_BY_RUNNER,
  "ligand_cutoff_for_score": "read only when return_loss_xy is set, which the runner refuses",
  "run_spec": "derived from the other fields",
  "_run_spec_synced": "internal flag",
  "jacobian_batch_size": _JACOBIAN,
  "average_encodings": _JACOBIAN,
  "combine": _JACOBIAN,
  "combine_batch_size": _JACOBIAN,
  "combine_weights": _JACOBIAN,
  "combine_fn": _JACOBIAN,
  "combine_fn_kwargs": _JACOBIAN,
  "compute_apc": _JACOBIAN,
  "apc_batch_size": _JACOBIAN,
  "apc_residue_batch_size": _JACOBIAN,
  "jacobian_mode": _JACOBIAN,
  "inspection_features": _INSPECT,
  "distance_matrix": _INSPECT,
  "distance_matrix_method": _INSPECT,
  "cross_input_similarity": _INSPECT,
  "similarity_metric": _INSPECT,
  "candidate_sequences": _INSPECT,
  "n_replicates": _INSPECT,
  "replicate_batch_size": _INSPECT,
  "candidate_batch_size": _INSPECT,
}

# Groups of options that several drivers refuse. Adding an option to a group is the decision for
# every driver that uses the group; an option in no group needs a decision in each declaration.
GRADIENT_DESIGN = (
  "sampling_strategy",
  "iterations",
  "learning_rate",
  "use_concrete",
  "concrete_tau_start",
  "concrete_tau_end",
)
PSSM = (
  "pssm_jsonl",
  "pssm_multi",
  "pssm_threshold",
  "pssm_log_odds_flag",
  "pssm_bias_flag",
)
STATES = (
  "tie_group_map",
  "tie_combination",
  "tie_weights",
  "pass_mode",
  "state_weights",
  "state_position_map",
  "gap_averaging",
  "structure_mapping",
  "multi_state_strategy",
  "multi_state_temperature",
  "multi_state_sharpness",
  "conformational_states",
  "average_node_features",
)
HOOKS = (
  "decoding_order_fn",
  "decoding_order_seed",
  "fixed_position_context",
  "wave",
  "carry_specs",
  "dedup_specs",
  "encoding_fusion",
  "decoding_fusion",
)
INPUT_SELECTION = (
  "chain_id",
  "model",
  "altloc",
  "topology",
  "foldcomp_database",
  "use_preprocessed",
)
REFUSED_BY_EVERY_DRIVER = (
  *GRADIENT_DESIGN,
  *PSSM,
  *STATES,
  *HOOKS,
  *INPUT_SELECTION,
  "sample_count",
  "ligand_context_path",
  "sidechain_conditioning",
  "ligand_mpnn_use_side_chain_context",
  "backbone_noise_mode",
  "electrostatic_noise",
  "vdw_noise",
  "model_weights",
  "model_version",
  "ar_mask",
  "emit_dense_hJ",
)
FAMILY_BLOCKS = (
  "potts_mpnn",
  "protonpotts",
  "laser",
  "caliby",
  "fampnn",
  "thermompnn",
  "frustrampnn",
)


def other_family_blocks(own: str) -> tuple[str, ...]:
  """The family options blocks that belong to some other family than ``own``."""
  return tuple(name for name in FAMILY_BLOCKS if name != own)


_NO_SUPPORT = DesignSupport(honoured={}, partial={}, not_relevant={}, refused=())


def catalogued_fields() -> set[str]:
  """Every specification field that has a place in one of the two tables."""
  return set(NOT_DESIGN_FIELDS).union(*(option.fields for option in OPTIONS.values()))


def _applies(purposes: Sequence[str], purpose: str) -> bool:
  return any(
    item in (ALL, purpose) or (item.endswith(":*") and purpose.startswith(item[:-1]))
    for item in purposes
  )


def numbering_of_parsed_inputs(spec: Any) -> dict[str, str]:  # noqa: ANN401
  """Refuse ``residue_numbering`` when an input is not a file: it carries its own numbers."""
  inputs = getattr(spec, "inputs", ())
  items = [inputs] if isinstance(inputs, (str, Path, Mapping)) else inputs
  if all(isinstance(item, (str, Path)) for item in items):
    return {}
  advice = (
    "An input that is parsed already keeps its own residue_index; unset residue_numbering, "
    "or pass the structure file."
  )
  return {"residue_numbering": advice}


def unhonoured_options(driver: Any, spec: Any, purpose: str) -> list[tuple[str, str]]:  # noqa: ANN401
  """``(name, what to do instead)`` for each set option that ``driver`` would not apply.

  A driver may define ``refused_design_options(spec, purpose)`` returning a mapping of further
  refusals that depend on the specification (for example on the checkpoint it names).
  """
  support: DesignSupport = getattr(driver, "design_support", None) or _NO_SUPPORT
  extra_hook = getattr(driver, "refused_design_options", None)
  extra: Mapping[str, str] = extra_hook(spec, purpose) if extra_hook is not None else {}
  found: list[tuple[str, str]] = []
  for name, option in OPTIONS.items():
    if not option.is_set(spec):
      continue
    if name in extra:
      found.append((name, extra[name]))
      continue
    if name in support.not_relevant:
      continue
    if name in support.honoured and _applies(support.honoured[name], purpose):
      continue
    if name in support.partial and _applies(support.partial[name].purposes, purpose):
      continue
    found.append((name, support.advice.get(name, option.advice)))
  if dataclasses.is_dataclass(spec):
    known = catalogued_fields()
    found.extend(
      (item.name, "No decision is recorded for this field. " + _UNSET_IT)
      for item in dataclasses.fields(spec)
      if item.name not in known and _not_default(item.name)(spec)
    )
  return found


def refuse_unhonoured_options(driver: Any, spec: Any, purpose: str) -> None:  # noqa: ANN401
  """Raise when ``spec`` sets a design option that ``driver`` would silently ignore."""
  found = unhonoured_options(driver, spec, purpose)
  if not found:
    return
  names = ", ".join(name for name, _ in found)
  advice = " ".join(f"{name}: {text}" for name, text in found)
  msg = (
    f"{driver.name} does not apply {names} (purpose {purpose!r}); the run would ignore it and "
    f"return results as if it were unset. {advice}"
  )
  raise ValueError(msg)


def refuse_block_on_shared_path(driver: Any, spec: Any, purpose: str) -> None:  # noqa: ANN401
  """A fallback purpose runs the shared MPNN path, which never reads the family's options block."""
  block = getattr(getattr(driver, "options_type", None), "__name__", None)
  for name in FAMILY_BLOCKS:
    value = getattr(spec, name, None)
    if value is not None and type(value).__name__ == block and value != type(value)():
      msg = (
        f"{driver.name} does not apply {name} (purpose {purpose!r}): this purpose runs the "
        "shared MPNN scoring path, which never reads these options. Remove the block."
      )
      raise ValueError(msg)


def check_positions(raw: Any, length: int, name: str, driver: str) -> list[int]:  # noqa: ANN401
  """Return ``raw`` as 0-based residue indices, refusing any that would not be applied."""
  array = np.asarray(raw).reshape(-1)
  if array.size == 0:
    return []
  if array.dtype == bool or not np.issubdtype(array.dtype, np.number):
    msg = f"{driver}: {name} takes 0-based integer residue indices, got dtype {array.dtype}"
    raise ValueError(msg)
  if np.any(array != np.floor(array)):
    msg = f"{driver}: {name} takes 0-based integer residue indices, got non-integer values"
    raise ValueError(msg)
  indices = [int(value) for value in array]
  outside = [value for value in indices if not 0 <= value < length]
  if outside:
    msg = f"{driver}: {name} index(es) {outside} outside 0..{length - 1}"
    raise ValueError(msg)
  return indices
