"""Core user interface for the Aminx package."""

from __future__ import annotations

import logging
import numbers
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TextIO, cast

import numpy as np

from aminx.host.family_driver import DRIVER_MODEL_FAMILIES, ModelFamily, validate_model_family
from aminx.io.altloc import check_altloc
from aminx.io.proxide_fetch import InputResolutionError
from aminx.io.residue_numbering import ResidueNumbering, check_residue_numbering
from aminx.io.residue_reading import ResidueReading, check_residue_reading
from aminx.io.weights import family_checkpoints, get_topology_for_checkpoint
from aminx.model.versions import MODEL_VERSION, MODEL_WEIGHTS

from .spec import (
  UNSET,
  RunSpec,
  Unset,
  _as_temperature_tuple,
  _DefaultTemperature,
  _FamilyDefaultTemperature,
  build_run_spec,
)

if TYPE_CHECKING:
  from jaxtyping import ArrayLike
  from proxide.io.parsing.foldcomp import FoldCompDatabase
  from xtrax.tiling import CarrySpec
  from xtrax.tiling.dedup import (  # noqa: TID251 -- DedupSpec is submodule-only, not re-exported from xtrax.tiling's public __init__ (see using-xtrax skill)
    DedupSpec,
  )

  from aminx.types.protocols import ConformationalStates
  from aminx.types.stages import DecodingFusionFn, EncodingFusionFn  # noqa: TID251
  from aminx.utils.catjac import CombineCatJacPairFn
  from aminx.utils.decoding_order import DecodingOrderFn

  from .batch_mapping import MappedBy
  from .options import (
    CalibyOptions,
    FAMPNNOptions,
    FrustraMPNNOptions,
    LaserOptions,
    PottsMPNNOptions,
    ProtonPottsOptions,
    ThermoMPNNOptions,
  )


# Type aliases for convenience
ModelWeights = MODEL_WEIGHTS
ModelVersion = MODEL_VERSION


AlignmentStrategy = Literal["sequence", "structure"]

# Type aliases for tied-position logit fusion configuration
TiedPositionMode = Literal["auto", "direct"] | None

logger = logging.getLogger(__name__)


def _pinned_driver_family(checkpoint_id: str) -> str | None:
  """Driver-backed family that a pinned checkpoint id belongs to, else ``None``.

  The pinned family table (``family_weights.json``) is the source of the ids. Only families with
  a driver count, so a ThermoMPNN id (family de-registered) stays unrouted, and an id that is not
  in the table never routes by prefix alone.
  """
  pinned = family_checkpoints().get(checkpoint_id)
  if pinned is None or pinned.family not in DRIVER_MODEL_FAMILIES:
    return None
  return pinned.family


@dataclass(frozen=True)
class FeatureNoiseBundle:
  """Encapsulates noise schedule and mode for a single feature type (backbone/electrostatic/vdw)."""

  feature_type: Literal["backbone", "electrostatic", "vdw"]
  noise_levels: tuple[float, ...]
  mode: Literal["direct", "thermal"] = "direct"
  enabled: bool = True


def _loader_inputs(inputs: Sequence[str | TextIO] | str | TextIO) -> Sequence[str | TextIO]:
  """Normalize inputs to a sequence; guard against unresolved URIs.

  Raises InputResolutionError if any string input token matches the URI scheme
  grammar (^[a-z][a-z0-9+.-]*://), indicating it bypassed CLI-time resolution.
  TextIO handles are passed through unchecked (they are already file handles).

  Args:
    inputs: Single or sequence of file paths/URIs or TextIO handles.

  Returns:
    Normalized sequence of the same inputs.

  Raises:
    InputResolutionError: If any string token carries an unresolved :// scheme.
  """
  # Scheme grammar from §3 of spec (input_uri.py source of truth)
  # Pattern: ^[a-z][a-z0-9+.-]*://
  uri_scheme_pattern = re.compile(r"^[a-z][a-z0-9+.-]*://")

  # Special handling for string inputs: they're Sequences in Python,
  # but we need to check the whole string, not iterate through characters.
  if isinstance(inputs, str):
    if uri_scheme_pattern.match(inputs):
      raise InputResolutionError(
        f"inputs must be resolved to local paths before the runner; "
        f"unresolved token: {inputs!r}. "
        f"re-run input resolution on a connected host.",
      )
    return inputs

  # TextIO is not a Sequence, so wrap it
  out = (inputs,) if not isinstance(inputs, Sequence) else inputs
  normalized = cast("Sequence[str | TextIO]", out)

  # Guard: scan for unresolved URIs (string tokens only, skip TextIO handles)
  for token in normalized:
    if isinstance(token, str) and uri_scheme_pattern.match(token):
      raise InputResolutionError(
        f"inputs must be resolved to local paths before the runner; "
        f"unresolved token: {token!r}. "
        f"re-run input resolution on a connected host.",
      )

  return normalized


def _extract_noise_levels(bundles: list[FeatureNoiseBundle], ftype: str) -> tuple[float, ...]:
  """Extract noise_levels from a bundle matching the given feature_type."""
  for b in bundles:
    if b.feature_type == ftype and b.enabled:
      return b.noise_levels
  # Return default (no noise) if bundle not found or not enabled
  return (0.0,) if ftype == "backbone" else ()


def _has_enabled(bundles: list[FeatureNoiseBundle], ftype: str) -> bool:
  """Check if any enabled bundle exists for the given feature_type."""
  return any(b.feature_type == ftype and b.enabled for b in bundles)


_WRAPPED_DEPRECATED_INIT: set[type] = set()


def register_spec(cls: type) -> type:
  """Drop the non-init ``run_spec`` kwarg before the dataclass constructor.

  Removed specification keys are not stripped here. A Python caller that passes
  one gets the normal ``TypeError``. Legacy JSON is migrated in
  :mod:`aminx.run.spec_json`. Safe to apply multiple times; idempotent via
  ``_WRAPPED_DEPRECATED_INIT``.
  """
  if cls in _WRAPPED_DEPRECATED_INIT:
    return cls
  _WRAPPED_DEPRECATED_INIT.add(cls)
  original_init = cls.__init__

  def patched_init(self: object, *args: object, **kwargs: object) -> None:
    kwargs.pop("run_spec", None)
    original_init(self, *args, **kwargs)

  setattr(cls, "__init__", patched_init)  # noqa: B010
  return cls


@register_spec
@dataclass
class RunSpecification:
  """Configuration for running the model.

  Attributes:
      inputs: A sequence of input file paths or text streams, or a single input.
      model_weights: The model weights to use (default is "original").
      model_version: The model version to use (default is "v_48_020").
      batch_size: The batch size to use (default is 32).
      backbone_noise: The backbone noise levels to use (default is (0.0,)).
                      Can be a single float or a sequence of floats.
      foldcomp_database: An optional path to a FoldComp database (default is None).
      random_seed: The random seed to use (default is 42).
      chain_id: An optional chain ID to use (default is None).
      model: An optional model ID to use (default is None).
      residue_reading: Which records become residues. ``"unknown"`` (default) keeps HETATM
        residues and reads modified ones as ``X``. ``"proteinmpnn"`` reads a PDB file as the
        original ProteinMPNN does (``HETATM`` ``MSE`` is ``M``, other ``HETATM`` records are
        skipped, an incomplete backbone is masked); see :mod:`aminx.io.residue_reading`.
      residue_numbering: The position each residue gets in the model's relative-position
        features. ``None`` (default) is the rule of the model family's original;
        ``"proteinmpnn"``, ``"ligandmpnn"``, or ``"pdb_number"`` (the printed number, so
        residues with insertion codes share one). See :mod:`aminx.io.residue_numbering`.
      altloc: Which position to read for an atom listed at several alternate locations.
        ``"first"`` (default): the first line in the file, per atom, as the reference
        ProteinMPNN does, so the atoms of one residue can come from different conformers.
        ``"occupancy"``: the highest occupancy (ties: lower B-factor, then earlier line).
        ``"all"``: leave the file alone; atom37 has one slot per protein atom, so protein
        atoms keep the last position (logged once when a file has alternates for them).
        ``"last"``: the same result, without the warning. :mod:`aminx.io.altloc` states what
        happens when the alternates are different amino acids. Any other value raises
        ``ValueError``.
      decoding_order_fn: An optional function to generate the decoding order (default is None).
      decoding_order_seed: If set, every sample decodes in the order drawn from this seed alone
        (independent of the row hash and the sample key), so rows with the same seed share one
        decoding order. ``None`` (default) keeps the per-sample random order. Like
        ``random_seed``, it is not part of ``manifest_row_hash`` (campaign rows that differ only
        in this seed need distinct output roots, and a resumed store is not checked against it),
        but it is recorded in the store's root attrs when set. Honoured only by the
        autoregressive runner path and ``sample_multistate_poe_bead``; it is ignored by
        ``model_family`` drivers (laser/fampnn/caliby/potts), ``sampling_strategy=
        "straight_through"``, scoring, and when ``wave`` is supplied. Range ``[0, 2**32)``.
      fixed_position_context: How fixed positions are conditioned on each other when sampling.
        ``"random_order"`` (default) is the reference ProteinMPNN/LigandMPNN behaviour: the
        fixed block decodes in a random order. ``"canonical_order"`` decodes it in position
        order (causal, in-distribution, deterministic given the fixed set). ``"mutual_context"``
        lets every fixed position see every other fixed position (non-causal, out of
        distribution) and removes the order dependence. Same support limits as
        ``decoding_order_seed``; not part of ``manifest_row_hash``, but always recorded in the
        store's root attrs (``fixed_position_context``) so a non-default mode is visible.
      conformational_states: Optional conformational states representation to use for coarse graining the inference.
      max_length: Maximum sequence length for padding/truncation (default is 512).
                  Set to None to disable padding. Controls memory usage - smaller values
                  reduce memory but may cause recompilation for different sequence lengths.
      truncation_strategy: Strategy for handling sequences longer than max_length.
                          Options: "none" (default, no truncation), "random_crop", "center_crop".
      host_resource_allocation_strategy: Strategy for host resource allocation (default is "auto").
      ram_budget_mb: Optional RAM budget for data loading in megabytes.
      max_workers: Optional maximum number of data loading workers.

  Note:
      Use ``output_path`` (or ``output_zarr_path``; ``output_h5_path`` is kept as a deprecated alias)
      on task-specific subclasses for streaming output (Zarr store for sampling/jacobian;
      not yet implemented for score/inspect).
      ``output_dir`` (when set) overrides inferred output roots from ``cache_path`` / streaming
      output parents in :func:`~aminx.run.spec.build_run_spec`.

  """

  inputs: Sequence[str | TextIO] | str | TextIO
  topology: str | Path | None = None
  model_weights: ModelWeights = "original"
  model_version: ModelVersion = "v_48_020"
  # None means "not explicitly set by the caller" -- __post_init__ resolves this to a real
  # Literal value (derived from checkpoint_id when possible, else "proteinmpnn") before
  # __init__ returns, so every RunSpecification/SamplingSpecification instance always has a
  # concrete model_family by the time any caller reads it. An explicit family from the
  # caller is never overridden -- only the None (unset) case gets auto-derived.
  # ``pottsmpnn_`` / ``lasermpnn_`` checkpoint prefixes resolve before the ligand
  # ``model_type`` derivation. See __post_init__ for why this matters: model_family
  # gates real ligand/
  # sidechain context injection (host/_sampling_helper.py::_prepare_ligand_context)
  # independent of checkpoint_id, and a caller who forgot to set it got a silent no-op
  # (found live 2026-07-14).
  model_family: ModelFamily | None = None
  checkpoint_id: str | None = None
  model_local_path: str | Path | None = None
  checkpoint_registry_path: str | Path | None = None
  ligand_mpnn_use_side_chain_context: bool | None = None
  batch_size: int = 32
  noise: list[FeatureNoiseBundle] = field(default_factory=list)
  encoding_fusion: EncodingFusionFn | None = None
  decoding_fusion: DecodingFusionFn | None = None
  # Deprecated old noise fields (will be removed in next major version)
  # These are kept for backward compatibility; prefer using 'noise' list
  backbone_noise: Sequence[float] | float | None = None
  backbone_noise_mode: Literal["direct", "thermal"] | None = None
  estat_noise: Sequence[float] | float | None = None
  estat_noise_mode: Literal["direct", "thermal"] | None = None
  vdw_noise: Sequence[float] | float | None = None
  vdw_noise_mode: Literal["direct", "thermal"] | None = None
  use_electrostatics: bool | None = None
  use_vdw: bool | None = None
  foldcomp_database: FoldCompDatabase | None = None
  random_seed: int = 42
  chain_id: Sequence[str] | str | None = None
  model: int | None = None
  altloc: Literal["first", "occupancy", "all", "last"] = "first"
  residue_reading: ResidueReading = "unknown"
  residue_numbering: ResidueNumbering | None = None
  decoding_order_fn: DecodingOrderFn | None = None
  decoding_order_seed: int | None = None
  fixed_position_context: str = "random_order"
  conformational_states: ConformationalStates | None = None
  cache_path: str | Path | None = None
  output_dir: str | Path | None = None
  """Explicit host output root; preferred over ``cache_path`` / ``output_path`` inference."""
  run_id: str | None = None
  """Optional explicit run ID for provenance; if unset, derived deterministically."""
  max_buffer_size: int | None = None
  """Optional dataset buffer cap (bytes); forwarded to proxide-style loaders when set."""
  overwrite_cache: bool = False
  max_length: int | None = 512
  length_bucketing: bool = True
  """Trim each batch to the smallest xtrax BUCKET_LADDER rung covering its residue span (outputs re-padded to the padded length). False restores fixed max_length padding."""
  truncation_strategy: Literal["none", "random_crop", "center_crop"] = "random_crop"

  # Host Resource Allocation
  host_resource_allocation_strategy: Literal["auto", "full"] = "auto"
  """Strategy for host resource allocation.

  - "auto": Use defaults based on context (90% RAM for training, 50% for inference)
  - "full": Use maximum available resources as detected by automatic inspection

  When manually specified values are provided (ram_budget_mb, max_workers),
  they take precedence over inferred defaults.
  """

  ram_budget_mb: int | None = None
  """RAM budget for data loading in megabytes.

  Priority order:
  1. If "full" strategy: Use maximum available RAM
  2. If explicitly set: Use this value
  3. If None with "auto": 90% of host RAM for training, 50% for inference
  """

  max_workers: int | None = None
  """Maximum number of data loading workers.

  Priority order:
  1. If "full" strategy: Use all CPU cores
  2. If explicitly set: Use this value
  3. If None with "auto": All cores for training, 50% for inference
  """

  n_devices: int | None = None
  """Optional JAX device count override for :class:`~aminx.run.spec.ResourceConfig`.

  When ``None``, :func:`build_run_spec` uses ``jax.local_device_count()`` when JAX is importable.
  """

  # Data/Sharding
  use_preprocessed: bool = False
  preprocessed_index_path: str | Path | None = None
  split: str = "inference"

  # Tied-position logit averaging fields
  tied_positions: Sequence[tuple[int, int]] | TiedPositionMode = None
  pass_mode: Literal["inter", "intra"] = "intra"  # noqa: S105
  tie_group_map: ArrayLike | None = None
  # How tied positions combine. None (= "product_of_experts") sums their log-probabilities.
  # "weighted_mean" is sum(w_i * logits_i) / group size, as the original ProteinMPNN
  # tied_sample does with tied_beta; the bias of the highest-index member is added after it.
  # This covers tied POSITIONS only. Several states are fused first, by multi_state_strategy:
  # "geometric_mean" is the weighted mean of their logits, divided by sum(state_weights);
  # "arithmetic_mean" (the default) is a log-mean-exp, not a mean of logits. tie_weights are
  # per position, not per state.
  tie_combination: Literal["product_of_experts", "weighted_mean"] | None = None
  # (L,) per-position weights for "weighted_mean" (default 1; negative allowed).
  tie_weights: ArrayLike | None = None
  # Cross-state residue alignment for multistate PoE fusion (debt #572). Per-state
  # gather index into a shared reference frame, shape (S, L); -1 marks an indel.
  # See ConditioningBundle.state_position_map and utils.align.build_state_position_map.
  state_position_map: ArrayLike | None = None
  # What a mean over states or tied positions does where a state lacks a position (-1 in
  # state_position_map). None (= "present_states") averages over the states that have it, with
  # their state_weights renormalised. "all_states" counts an absent state as zero logits, the
  # earlier behaviour. "product" and product-of-experts ties are sums and are not affected.
  gap_averaging: Literal["present_states", "all_states"] | None = None
  structure_mapping: ArrayLike | None = None
  multi_state_temperature: float = 1.0
  fixed_mask: ArrayLike | MappedBy[ArrayLike] | None = None
  sidechain_conditioning: bool = False
  potts_mpnn: PottsMPNNOptions | None = None
  """PottsMPNN knobs. ``None`` means the family defaults; set only for ``pottsmpnn``."""
  protonpotts: ProtonPottsOptions | None = None
  """ProtonPottsMPNN knobs. ``None`` means the family defaults; set only for ``protonpottsmpnn``."""
  laser: LaserOptions | None = None
  """LASErMPNN knobs. ``None`` means the family defaults; set only for ``lasermpnn``."""
  caliby: CalibyOptions | None = None
  """Caliby knobs. ``None`` means the family defaults; set only for ``caliby``."""
  fampnn: FAMPNNOptions | None = None
  """FAMPNN knobs. ``None`` means the family defaults; set only for ``fampnn``."""
  thermompnn: ThermoMPNNOptions | None = None
  """ThermoMPNN knobs. ``None`` means the family defaults; set only for ``thermompnn``."""
  frustrampnn: FrustraMPNNOptions | None = None
  """FrustraMPNN knobs. ``None`` means the family defaults; set only for ``frustrampnn``."""

  run_spec: RunSpec = field(init=False, repr=False)
  _run_spec_synced: bool = field(init=False, default=False)

  def _sync_run_spec(self) -> None:
    if self._run_spec_synced:
      return
    object.__setattr__(self, "_run_spec_synced", True)
    object.__setattr__(self, "run_spec", build_run_spec(self))

  def _resolve_family_defaults(self) -> None:
    """Family-specific field defaults. Sampling overrides this; the base is a no-op."""
    return

  def _validate_gap_averaging(self) -> None:
    """Normalise ``gap_averaging`` and refuse the legacy value where nothing would read it."""
    mode = self.gap_averaging
    if mode not in (None, "present_states", "all_states"):
      msg = f"gap_averaging must be 'present_states' or 'all_states', got {mode!r}."
      raise ValueError(msg)
    if mode != "all_states":
      # The explicit default is stored as None, so it keeps the identity of an unset one.
      object.__setattr__(self, "gap_averaging", None)
    elif self.model_family in DRIVER_MODEL_FAMILIES:
      msg = f"gap_averaging='all_states' is not supported for model_family={self.model_family!r}."
      raise ValueError(msg)

  def _reads_files_with_residue_numbering(self) -> bool:
    """Whether this family and purpose load structures through a loader that has the setting."""
    family = self.model_family
    if family not in DRIVER_MODEL_FAMILIES or family in ("thermompnn", "frustrampnn"):
      return True
    if family not in ("pottsmpnn", "protonpottsmpnn"):
      return False
    # These two run their embedded ProteinMPNN through the stock loader for some purposes.
    return isinstance(self, (JacobianSpecification, InspectionSpecification)) or getattr(
      self, "output_kind", None,
    ) in ("nll", "logits")

  def _validate_tie_combination(self) -> None:
    """Normalise ``tie_combination`` / ``tie_weights`` and refuse routes that would ignore them."""
    mode = self.tie_combination
    if mode not in (None, "product_of_experts", "weighted_mean"):
      msg = f"tie_combination must be 'product_of_experts' or 'weighted_mean', got {mode!r}."
      raise ValueError(msg)
    if mode != "weighted_mean":
      # The explicit default is stored as None, so it keeps the identity of an unset one.
      object.__setattr__(self, "tie_combination", None)
      if self.tie_weights is not None:
        msg = "tie_weights requires tie_combination='weighted_mean'."
        raise ValueError(msg)
      return
    unsupported = None
    if type(self).__name__ not in ("SamplingSpecification", "ScoringSpecification"):
      unsupported = type(self).__name__
    elif self.model_family in DRIVER_MODEL_FAMILIES:
      unsupported = f"model_family={self.model_family!r}"
    elif getattr(self, "sampling_strategy", "temperature") == "straight_through":
      unsupported = "sampling_strategy='straight_through'"
    elif getattr(self, "average_node_features", False):
      unsupported = "average_node_features=True"
    elif type(self).__name__ == "ScoringSpecification" and self.multi_order_num_orders is None:
      unsupported = "scoring without multi_order_num_orders"
    if unsupported is not None:
      msg = f"tie_combination='weighted_mean' is not supported for {unsupported}."
      raise ValueError(msg)
    if self.tie_weights is not None:
      weights = np.asarray(self.tie_weights, dtype=np.float32)
      if weights.ndim != 1 or not np.isfinite(weights).all():
        msg = "tie_weights must be a 1-D array of finite numbers, one per position."
        raise ValueError(msg)
      object.__setattr__(self, "tie_weights", weights)

  def __post_init__(self) -> None:
    """Post-initialization processing and validation for tied-position logit averaging."""
    # Ensure guard flag is initialized for first-time use
    if not hasattr(self, "_run_spec_synced"):
      object.__setattr__(self, "_run_spec_synced", False)

    # An unknown family must fail here, not fall through to the stock MPNN path (#2484).
    if self.model_family is not None:
      validate_model_family(self.model_family)

    if self.altloc is None:
      object.__setattr__(self, "altloc", "first")
    check_altloc(self.altloc)

    if self.residue_reading is None:
      object.__setattr__(self, "residue_reading", "unknown")
    check_residue_reading(self.residue_reading)

    # Default once, here. ``None`` is the unset sentinel; 0 is a real seed. Every later
    # reader uses ``run_spec.sampling.random_seed`` with no ``or`` fallback.
    seed = self.random_seed
    if seed is None:
      object.__setattr__(self, "random_seed", 42)
    elif isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
      msg = f"random_seed must be an int, got {type(seed).__name__}"
      raise TypeError(msg)
    elif not isinstance(seed, int):
      # numpy integers (e.g. a derived np.int64 seed) are accepted and normalised.
      object.__setattr__(self, "random_seed", int(seed))

    # ``None`` means "per-sample random order"; 0 is a real order seed.
    order_seed = self.decoding_order_seed
    if order_seed is not None:
      if isinstance(order_seed, bool) or not isinstance(order_seed, numbers.Integral):
        msg = f"decoding_order_seed must be an int or None, got {type(order_seed).__name__}"
        raise TypeError(msg)
      if not 0 <= order_seed < 2**32:
        # jax.random.PRNGKey takes a 32-bit seed; larger values overflow or wrap depending on jax_enable_x64.
        msg = f"decoding_order_seed must be in [0, 2**32), got {order_seed}"
        raise ValueError(msg)
      if not isinstance(order_seed, int):
        object.__setattr__(self, "decoding_order_seed", int(order_seed))

    if self.fixed_position_context not in ("random_order", "canonical_order", "mutual_context"):
      msg = (
        "fixed_position_context must be 'random_order', 'canonical_order' or 'mutual_context', "
        f"got {self.fixed_position_context!r}"
      )
      raise ValueError(msg)

    # A non-default mode on a path that cannot honour it would be recorded in the store while
    # having no effect: refuse instead of silently ignoring it.
    # decoding_order_fn is the exception for the seed: the seeded key IS forwarded to the custom
    # function, so a seed is live there; only the mode is ignored.
    if self.fixed_position_context != "random_order" or self.decoding_order_seed is not None:
      bypass = []
      fused_input = isinstance(self.inputs, (list, tuple)) and len(self.inputs) > 1
      # A seed beside a custom function stays refused for multi-input specifications; on the
      # single-input path the seed is live.
      if self.decoding_order_fn is not None and (
        self.fixed_position_context != "random_order"
        or (self.decoding_order_seed is not None and fused_input)
      ):
        bypass.append("decoding_order_fn")
      if getattr(self, "wave", None) is not None:
        bypass.append("a supplied wave")
      if getattr(self, "sampling_strategy", "temperature") == "straight_through":
        bypass.append("sampling_strategy='straight_through'")
      if bypass:
        msg = (
          f"fixed_position_context={self.fixed_position_context!r} / "
          f"decoding_order_seed={self.decoding_order_seed!r} have no effect together with {', '.join(bypass)}."
        )
        raise ValueError(msg)

    # Handle backward compatibility: convert old-style noise params to noise list
    bundles = list(self.noise)  # Start with provided bundles

    # Backbone noise (always convert to bundle for consistency)
    if (
      self.backbone_noise is not None
      or not bundles
      or all(b.feature_type != "backbone" for b in bundles)
    ):
      bb_noise: tuple[float, ...] = (0.0,)
      if self.backbone_noise is not None:
        if isinstance(self.backbone_noise, float):
          bb_noise = (self.backbone_noise,)
        elif isinstance(self.backbone_noise, Sequence):
          bb_noise = tuple(self.backbone_noise)  # type: ignore[arg-type]

      bb_mode: Literal["direct", "thermal"] = self.backbone_noise_mode or "direct"
      bundles = [b for b in bundles if b.feature_type != "backbone"]
      if bb_noise != (0.0,) or bb_mode != "direct":
        bundles.append(
          FeatureNoiseBundle(
            feature_type="backbone",
            noise_levels=bb_noise,
            mode=bb_mode,
            enabled=True,
          ),
        )

    # Electrostatic noise
    if self.estat_noise is not None or self.use_electrostatics:
      bundles = [b for b in bundles if b.feature_type != "electrostatic"]
      if self.estat_noise is not None:
        estat_levels: tuple[float, ...] = (0.0,)
        if isinstance(self.estat_noise, float):
          estat_levels = (self.estat_noise,)
        elif isinstance(self.estat_noise, Sequence):
          estat_levels = tuple(self.estat_noise)  # type: ignore[arg-type]
        bundles.append(
          FeatureNoiseBundle(
            feature_type="electrostatic",
            noise_levels=estat_levels,
            mode=self.estat_noise_mode or "direct",
            enabled=True,
          ),
        )
      elif self.use_electrostatics:
        bundles.append(
          FeatureNoiseBundle(
            feature_type="electrostatic",
            noise_levels=(0.0,),
            mode=self.estat_noise_mode or "direct",
            enabled=True,
          ),
        )

    # VDW noise
    if self.vdw_noise is not None or self.use_vdw:
      bundles = [b for b in bundles if b.feature_type != "vdw"]
      if self.vdw_noise is not None:
        vdw_levels: tuple[float, ...] = (0.0,)
        if isinstance(self.vdw_noise, float):
          vdw_levels = (self.vdw_noise,)
        elif isinstance(self.vdw_noise, Sequence):
          vdw_levels = tuple(self.vdw_noise)  # type: ignore[arg-type]
        bundles.append(
          FeatureNoiseBundle(
            feature_type="vdw",
            noise_levels=vdw_levels,
            mode=self.vdw_noise_mode or "direct",
            enabled=True,
          ),
        )
      elif self.use_vdw:
        bundles.append(
          FeatureNoiseBundle(
            feature_type="vdw",
            noise_levels=(0.0,),
            mode=self.vdw_noise_mode or "direct",
            enabled=True,
          ),
        )

    # Update self.noise with merged bundles
    object.__setattr__(self, "noise", bundles)

    # Set backward-compat attributes from noise list
    object.__setattr__(self, "backbone_noise", _extract_noise_levels(bundles, "backbone"))
    object.__setattr__(self, "use_electrostatics", _has_enabled(bundles, "electrostatic"))
    object.__setattr__(self, "use_vdw", _has_enabled(bundles, "vdw"))

    # Also convert deprecated field attributes to tuples for backward compat
    if isinstance(self.backbone_noise, float):
      object.__setattr__(self, "backbone_noise", (self.backbone_noise,))
    if self.estat_noise is not None:
      if isinstance(self.estat_noise, float):
        object.__setattr__(self, "estat_noise", (self.estat_noise,))
      elif not isinstance(self.estat_noise, tuple) and isinstance(self.estat_noise, Sequence):
        object.__setattr__(self, "estat_noise", tuple(self.estat_noise))
    if self.vdw_noise is not None:
      if isinstance(self.vdw_noise, float):
        object.__setattr__(self, "vdw_noise", (self.vdw_noise,))
      elif not isinstance(self.vdw_noise, tuple) and isinstance(self.vdw_noise, Sequence):
        object.__setattr__(self, "vdw_noise", tuple(self.vdw_noise))

    if self.cache_path and isinstance(self.cache_path, str):
      object.__setattr__(self, "cache_path", Path(self.cache_path))
    if self.output_dir and isinstance(self.output_dir, str):
      object.__setattr__(self, "output_dir", Path(self.output_dir))
    if self.model_local_path and isinstance(self.model_local_path, str):
      object.__setattr__(self, "model_local_path", Path(self.model_local_path))
    if self.checkpoint_registry_path and isinstance(self.checkpoint_registry_path, str):
      object.__setattr__(self, "checkpoint_registry_path", Path(self.checkpoint_registry_path))
    # Validation for tied-position logit averaging
    if (
      isinstance(self.tied_positions, Sequence)
      and not isinstance(self.tied_positions, (str, bytes))
      and len(self.tied_positions) == 0
    ):
      object.__setattr__(self, "tied_positions", None)
    if self.tied_positions is not None and self.tie_group_map is not None:
      msg = "Specify either tied_positions or tie_group_map, not both."
      raise ValueError(msg)
    self._validate_gap_averaging()
    self._validate_tie_combination()
    if self.tied_positions in ("auto", "direct") and self.pass_mode != "inter":  # noqa: S105
      msg = (
        f"If tied_positions is '{self.tied_positions}', pass_mode must be 'inter'. "
        f"Got pass_mode='{self.pass_mode}'."
      )
      raise ValueError(msg)

    # model_family gates real ligand-atom AND sidechain-atom injection
    # (host/_sampling_helper.py::_prepare_ligand_context), completely independent of
    # checkpoint_id -- the two fields must stay in sync but nothing enforced that, so a
    # caller who set checkpoint_id="ligandmpnn_v_32_020_25" but never touched model_family
    # got a LigandMPNN checkpoint's weights loaded correctly (get_topology_for_checkpoint
    # already derives architecture from checkpoint_id for weight selection) while real
    # ligand/sidechain context was silently never passed to it -- a clean, no-crash no-op
    # (found live 2026-07-14, tev_design necklace P2 campaign: every ligand- and
    # sidechain-conditioned row sampled through `aminx campaign plan/run` ran with zero real
    # ligand/sidechain atoms).
    #
    # model_family defaults to None (not a Literal) specifically so this resolution can tell
    # "caller never set it" apart from "caller explicitly set it to 'proteinmpnn'" -- an
    # earlier version of this fix used the string default "proteinmpnn" as the trigger
    # condition and, caught by its own test, silently overrode a genuinely explicit
    # model_family="proteinmpnn" the same as an unset one. Only the None (truly unset) case
    # is auto-derived here; an explicit value is never touched.
    # Prefixes are decided before model_type is consulted, so a potts/laser id
    # cannot fall through to proteinmpnn (get_topology reports model_type protein).
    checkpoint_name = self.checkpoint_id if isinstance(self.checkpoint_id, str) else ""
    pinned_family = _pinned_driver_family(checkpoint_name) if self.model_family is None else None
    if self.model_family is None and checkpoint_name.startswith("pottsmpnn_"):
      object.__setattr__(self, "model_family", "pottsmpnn")
    elif self.model_family is None and checkpoint_name.startswith("protonpottsmpnn_"):
      object.__setattr__(self, "model_family", "protonpottsmpnn")
    elif self.model_family is None and checkpoint_name.startswith("lasermpnn_"):
      object.__setattr__(self, "model_family", "lasermpnn")
    elif pinned_family is not None:
      # caliby and fampnn ids (caliby, soluble_caliby*, caliby_packer_*, fampnn_*) are matched
      # through the pinned family table, so an unpinned "caliby_..." id does not route anywhere.
      object.__setattr__(self, "model_family", pinned_family)

    # Driver-backed families decode through run_family_driver and never reach with_decoding_order,
    # so the order controls would be recorded without effect. Checked here because the family is
    # only final (derived from checkpoint_id) at this point.
    if self.model_family in DRIVER_MODEL_FAMILIES and (
      self.fixed_position_context != "random_order" or self.decoding_order_seed is not None
    ):
      msg = (
        f"fixed_position_context={self.fixed_position_context!r} / decoding_order_seed="
        f"{self.decoding_order_seed!r} have no effect with model_family={self.model_family!r} "
        "(driver-backed families do not use the shared decoding-order path)."
      )
      raise ValueError(msg)

    derived_topology = (
      get_topology_for_checkpoint(self.checkpoint_id) if self.checkpoint_id is not None else None
    )
    is_ligand_checkpoint = derived_topology is not None and derived_topology["model_type"] in (
      "ligand",
      "packer",
    )
    if self.model_family is None:
      resolved = "ligandmpnn" if is_ligand_checkpoint else "proteinmpnn"
      if is_ligand_checkpoint:
        logger.info(
          "model_family not set; derived 'ligandmpnn' from checkpoint_id=%r.",
          self.checkpoint_id,
        )
      object.__setattr__(self, "model_family", resolved)
    elif self.model_family == "proteinmpnn" and is_ligand_checkpoint:
      # Explicit value respected, but flagged loudly -- this combination is either a
      # deliberate ablation (LigandMPNN weights, intentionally no real ligand/sidechain
      # context) or a real caller mistake; either way it should never be silent.
      logger.warning(
        "model_family explicitly set to 'proteinmpnn' but checkpoint_id=%r indicates a "
        "LigandMPNN-family checkpoint -- real ligand/sidechain context will NOT reach the "
        "model. If this is intentional (an ablation), ignore this warning; if not, remove "
        "the explicit model_family='proteinmpnn' and let it auto-derive.",
        self.checkpoint_id,
      )
    elif (
      self.model_family == "ligandmpnn"
      and derived_topology is not None
      and not is_ligand_checkpoint
    ):
      # Symmetric case: explicit "ligandmpnn" but checkpoint_id clearly indicates a
      # non-ligand (protein/membrane) checkpoint -- flagged for the same reason as the
      # branch above (equally suspicious caller/checkpoint disagreement), even though
      # get_topology_for_checkpoint's real architecture selection (used by load_model for
      # weight loading, independent of this field) will likely surface this as a loud
      # shape/kwarg mismatch downstream rather than a silent no-op.
      logger.warning(
        "model_family explicitly set to 'ligandmpnn' but checkpoint_id=%r does not indicate "
        "a LigandMPNN-family checkpoint -- this combination is unusual; verify checkpoint_id "
        "is correct.",
        self.checkpoint_id,
      )

    # Checked once the family is final. Another family's reference reads files differently, and
    # for LigandMPNN skipping HETATM records would delete the ligand context.
    if self.residue_reading != "unknown":
      if self.model_family != "proteinmpnn":
        msg = (
          f"residue_reading={self.residue_reading!r} is the original ProteinMPNN's reading; "
          f"it cannot be used with model_family={self.model_family!r}."
        )
        raise ValueError(msg)
      # The original masks a CA-only input on CA alone and reads only CA; this reading does not.
      weights = str(getattr(self, "model_weights", "") or "").lower()
      ca_topology = derived_topology is not None and derived_topology["model_type"] == "ca"
      if ca_topology or weights in ("ca", "campnn"):
        msg = f"residue_reading={self.residue_reading!r} does not cover CA-only checkpoints."
        raise ValueError(msg)
      if getattr(self, "use_preprocessed", False):
        msg = "residue_reading applies to structure files, not to preprocessed records."
        raise ValueError(msg)

    if self.residue_numbering is not None:
      check_residue_numbering(self.residue_numbering)
      if not self._reads_files_with_residue_numbering():
        msg = (
          f"residue_numbering is not a setting of model_family={self.model_family!r} here: "
          "this route reads its files with the family's own parser."
        )
        raise ValueError(msg)
      if getattr(self, "use_preprocessed", False):
        msg = "residue_numbering applies to structure files, not to preprocessed records."
        raise ValueError(msg)

    self._resolve_family_defaults()
    if type(self).__post_init__ is RunSpecification.__post_init__:
      self._sync_run_spec()


_SEQUENCE_OUTPUT_KINDS = frozenset({"nll", "logits", "conditional_probs"})
_ALL_OUTPUT_KINDS = frozenset(
  {
    "nll",
    "logits",
    "conditional_probs",
    "conditional_probs_backbone",
    "unconditional_probs",
    "energy",
    "ddg",
    "selectivity",
    "proofread_unconditional",
    "proofread_conditional",
    "frustration",
    "all_muts",
    "multi",
  },
)
_OUTPUT_KINDS_BY_FAMILY: dict[str, frozenset[str]] = {
  "proteinmpnn": frozenset({"nll", "conditional_probs", "conditional_probs_backbone", "unconditional_probs"}),
  "ligandmpnn": frozenset({"nll", "conditional_probs", "conditional_probs_backbone", "unconditional_probs"}),
  "membrane": frozenset({"nll", "conditional_probs", "conditional_probs_backbone", "unconditional_probs"}),
  "pottsmpnn": frozenset({"nll", "logits", "energy", "ddg"}),
  "protonpottsmpnn": frozenset({"energy", "ddg", "selectivity"}),
  "lasermpnn": frozenset(
    {"nll", "logits", "proofread_unconditional", "proofread_conditional"},
  ),
  "caliby": frozenset({"nll", "logits", "energy"}),
  "fampnn": frozenset({"nll", "logits", "all_muts", "multi"}),
  "thermompnn": frozenset({"ddg"}),
  "frustrampnn": frozenset({"frustration"}),
}


def _validate_output_kind(output_kind: str, model_family: str | None) -> None:
  """Reject unknown kinds, and non-nll kinds on MPNN families."""
  if output_kind not in _ALL_OUTPUT_KINDS:
    msg = f"Unknown output_kind {output_kind!r}"
    raise ValueError(msg)
  family = model_family if isinstance(model_family, str) else "proteinmpnn"
  allowed = _OUTPUT_KINDS_BY_FAMILY.get(family, frozenset({"nll"}))
  if output_kind not in allowed:
    msg = (
      f"output_kind {output_kind!r} is not supported for model_family {family!r}; "
      f"allowed: {sorted(allowed)}"
    )
    raise ValueError(msg)


def _validated_scoring_ar_mask(ar_mask: ArrayLike) -> Any:
  """Check a user-supplied scoring ``ar_mask`` and return it as an int8 ``(L, L)`` array.

  Refuses what has silently produced wrong numbers before: a non-square or non-2D mask, a
  non-binary one, and a nonzero diagonal. A residue that sees its own token is handed the
  answer it is being scored on (measured at +0.036 nats on 1LVB, see ``scoring/score.py``), so
  the diagonal is checked here rather than trusted.
  """
  import numpy as np  # noqa: PLC0415

  # Validated on the caller's own dtype: a float32 round trip would misjudge large integers.
  mask = np.asarray(ar_mask)
  if mask.ndim != 2 or mask.shape[0] != mask.shape[1]:
    msg = f"ScoringSpecification.ar_mask must be a square (L, L) array, got shape {mask.shape}."
    raise ValueError(msg)
  if not np.all((mask == 0) | (mask == 1)):
    msg = "ScoringSpecification.ar_mask must be binary (0/1): ar_mask[i, j] == 1 iff i sees j."
    raise ValueError(msg)
  if np.any(np.diagonal(mask) != 0):
    msg = (
      "ScoringSpecification.ar_mask must have a zero diagonal: a position that sees its own "
      "token is scored on the answer it was given. Use a self-excluding mask "
      "(e.g. aminx.utils.autoregression.ar_mask_from_decoding_order)."
    )
    raise ValueError(msg)
  return mask.astype(np.int8)


def _validated_scoring_ar_masks(ar_masks: ArrayLike) -> Any:
  """Check a ``(K, L, L)`` stack of scoring masks; return it as int8.

  Each mask gets :func:`_validated_scoring_ar_mask`'s checks. A mask with NO visible entry at all
  is refused as well: it scores every position with no sequence context, which is what a zeroed
  mask silently did in a consumer before (tev_design).
  """
  import numpy as np  # noqa: PLC0415

  masks = np.asarray(ar_masks)
  if masks.ndim != 3 or masks.shape[1] != masks.shape[2] or masks.shape[0] == 0:
    msg = f"ScoringSpecification.ar_masks must be a non-empty (K, L, L) stack, got shape {masks.shape}."
    raise ValueError(msg)
  out = np.stack([_validated_scoring_ar_mask(m) for m in masks])
  empty = [k for k in range(out.shape[0]) if not out[k].any()]
  if empty:
    msg = (
      f"ScoringSpecification.ar_masks: mask(s) {empty} are all zero, which scores every "
      "position with no sequence context. Build the masks with the context you mean."
    )
    raise ValueError(msg)
  return out


def _validated_designable_mask(designable_mask: ArrayLike, masks: Any) -> Any:
  """Check a ``(L,)`` 0/1 designable vector, and that no designable row of any mask is empty."""
  import numpy as np  # noqa: PLC0415

  design = np.asarray(designable_mask)
  if design.ndim != 1 or not np.all((design == 0) | (design == 1)):
    msg = f"ScoringSpecification.designable_mask must be a 1-D 0/1 vector, got shape {design.shape}."
    raise ValueError(msg)
  if masks is not None:
    if masks.shape[-1] != design.shape[0]:
      msg = (
        f"ScoringSpecification.designable_mask has {design.shape[0]} positions but the "
        f"ar_mask(s) cover {masks.shape[-1]}."
      )
      raise ValueError(msg)
    empty_rows = (masks.sum(-1) == 0) & (design[None, :] == 1)
    if empty_rows.any():
      k, i = (int(v) for v in np.argwhere(empty_rows)[0])
      msg = (
        f"ScoringSpecification: designable position {i} has an all-zero row in mask {k} "
        f"({int(empty_rows.sum())} such (mask, position) pairs): it would be scored with no "
        "sequence context. Each designable row must see at least one position."
      )
      raise ValueError(msg)
  return design.astype(np.int8)


def _resolve_output_paths(spec: RunSpecification) -> None:
  """Normalize and synchronize output_path, output_zarr_path, and output_h5_path."""

  def _norm(val: Any) -> Any:
    return Path(val) if isinstance(val, (str, Path)) else val

  p_out = _norm(getattr(spec, "output_path", None))
  p_zarr = _norm(getattr(spec, "output_zarr_path", None))
  p_h5 = _norm(getattr(spec, "output_h5_path", None))
  present = [p for p in (p_out, p_zarr, p_h5) if p is not None]
  if not present:
    return
  unique = set(present)
  if len(unique) == 1:
    resolved_out = present[0]
  elif len(present) == 3 and len(unique) == 2:
    # dataclasses.replace(spec, output_*_path=new_path) on an already-synced spec:
    # two fields still hold the old synced path; the singleton holds the replacement.
    counts = {p: present.count(p) for p in unique}
    resolved_out = next(p for p, c in counts.items() if c == 1)
  else:
    msg = (
      "Conflicting output paths specified: "
      f"output_path={getattr(spec, 'output_path', None)!r}, "
      f"output_zarr_path={getattr(spec, 'output_zarr_path', None)!r}, "
      f"output_h5_path={getattr(spec, 'output_h5_path', None)!r}"
    )
    raise ValueError(msg)
  object.__setattr__(spec, "output_path", resolved_out)
  object.__setattr__(spec, "output_zarr_path", resolved_out)
  object.__setattr__(spec, "output_h5_path", resolved_out)


@register_spec
@dataclass
class ScoringSpecification(RunSpecification):
  """Configuration for scoring sequences.

  Attributes:
      sequences_to_score: A sequence of amino acid sequences to score.
      temperature: The temperature for scoring (default is 1.0).
      return_logits: Whether to return the raw logits (default is False).
      return_decoding_orders: Whether to return decoding orders (default is False).
      return_all_scores: Whether to return scores for all sequences (default is False).
      output_h5_path: Optional path to an HDF5 file for streaming output.
      average_node_features: Whether to average node features (default is False).
      average_encoding_mode: Mode for averaging encodings (default is "inputs_and_noise").
      noise_batch_size: The batch size for noise levels (default is 4).
      ligand_conditioning: Score under the structure's ligand context. Requires a LigandMPNN
          checkpoint and ligand tensors on the batch or via ``ligand_context_path``; with
          neither, ``score()`` raises rather than scoring ligand-free.
      ligand_context_path: Ligand context file (same format as sampling's).
      multi_state_temperature: N/A for scoring; score() returns negative log-likelihood of a fixed sequence, invariant to temperature. Accepted for API symmetry but does not affect output.
      ar_mask: Optional ``(L, L)`` visibility mask, ``ar_mask[i, j] == 1`` iff position ``i``
          SEES the sequence token at ``j`` (the same convention the sampler uses). ``None``
          (the default) uses :func:`~aminx.utils.autoregression.full_context_ar_mask`
          (``1 - I``): single-pass, order-free teacher-forced scoring with direct self-edges
          masked (``ar_mask[i, i] == 0``), deterministic in the PRNG key at
          ``backbone_noise=0``. **Note:** ``1 - I`` is cyclic (``ar_mask[j, i] == 1`` for all
          ``j != i``), so neighbour ``j``'s hidden state incorporates ``s_i`` in decoder
          layer 0 and passes it back to position ``i`` in subsequent decoder layers
          (``i -> j -> i``). Row ``i`` of the resulting logits therefore still depends on
          ``s_i``, so ``ar_mask=None`` is **not** ``p(s_i | s_{-i}, X)`` and **not** upstream
          ProteinMPNN's ``--conditional_probs_only`` (``ProteinMPNN.conditional_probs``).
          To compute true per-position conditionals ``log p(s_i | s_{-i}, X)`` whose row ``i``
          is strictly independent of ``s_i``, decode position ``i`` last so column ``i`` is
          all zero (``ar_mask[:, i] == 0`` and ``ar_mask[i, j] == 1`` for ``j != i``) via
          :func:`~aminx.scoring.score.decoded_last_ar_mask` (or pass a stack of per-position
          decoded-last masks via ``ar_masks`` to score multiple probed positions in one
          encode-once call). Set ``ar_mask`` to a strictly causal mask
          (:func:`~aminx.utils.autoregression.ar_mask_from_decoding_order`) to score an
          autoregressive factorisation: per-position logits are ``p(s_i | s_{earlier}, X)``
          and their summed log-probs give the normalised joint ``log p_order(s | X)``. Pass an
          all-zero ``(L, L)`` mask for backbone-only conditionals ``p(s_i | X)`` (upstream
          ``--conditional_probs_only_backbone``). Must be binary with a zero diagonal. Every
          sequence scored must have exactly ``L`` residues. Supported on the plain
          per-structure MPNN path only; ``average_node_features`` and ``state_position_map``
          raise.
      ar_masks: Optional ``(K, L, L)`` stack of visibility masks, each with ``ar_mask``'s
          semantics, scored in ONE call (#3485): every sequence is scored under every mask,
          against one encoding, with the K x C (mask, sequence) pairs mapped by the planned
          candidate dispatch (vmap, or chunked ``lax.map`` when memory needs it) -- never a
          Python loop. ``score()`` then returns ``scores`` of shape ``(S, K, C)`` and ``logits``
          of shape ``(S, K, C, L, 21)``. Useful both for multi-order causal scoring and for
          batched decoded-last ``conditional_probs`` (stacking
          :func:`~aminx.scoring.score.decoded_last_ar_mask` across probed positions). Mutually
          exclusive with ``ar_mask``. A mask whose every row is zero is refused (it silently
          removes all sequence context).
      designable_mask: Optional ``(L,)`` 0/1 vector naming the positions being designed.
          With ``ar_mask`` / ``ar_masks``, a designable position whose mask row is all zero is
          refused: it would be scored with no sequence context at all, which is never what a
          design screen means and has happened by accident before.
      multi_order_num_orders: Optional positive integer ``M``. When ``None`` (default),
          ``runner.score`` keeps its standard single-pass full-context behavior and all
          existing campaign/spec hashes are unchanged. When set (``>= 1``), opts into
          multi-order causal probability-averaged scoring
          (:func:`~aminx.scoring.multi_order.score_multi_order_average`), averaging predicted
          probabilities across ``M`` random causal decoding orders (honouring ``fixed_mask``
          fixed-first ordering and ``tie_group_map`` / ``tied_positions`` when provided).
          Mutually exclusive with ``ar_mask`` / ``ar_masks`` and requires ``output_kind='nll'``.

  """

  sequences_to_score: Sequence[str] = ()
  output_kind: Literal[
    "nll",
    "logits",
    "conditional_probs",
    "conditional_probs_backbone",
    "unconditional_probs",
    "energy",
    "ddg",
    "selectivity",
    "proofread_unconditional",
    "proofread_conditional",
    "frustration",
    "all_muts",
    "multi",
  ] = "nll"
  temperature: float = 1.0
  return_logits: bool = False
  return_decoding_orders: bool = False
  return_all_scores: bool = False
  output_path: str | Path | None = None
  output_zarr_path: str | Path | None = None
  output_h5_path: str | Path | None = None
  average_node_features: bool = False
  noise_batch_size: int = 4
  multi_state_strategy: Literal["arithmetic_mean", "geometric_mean", "product"] = "arithmetic_mean"
  # Ligand channel, mirroring SamplingSpecification so a scoring spec built from a sampling
  # row keeps the ligand it was sampled under. Without these a LigandMPNN checkpoint was
  # scored with NO ligand and nothing said so (#167).
  # None = not said. Kept apart from False so that a LigandMPNN run on a file with a ligand and no
  # ligand_context_path can ask which was meant (host/ligand_context_check.py).
  ligand_conditioning: bool | None = None
  ligand_context_path: str | Path | None = None
  ar_mask: ArrayLike | None = None
  ar_masks: ArrayLike | None = None
  designable_mask: ArrayLike | None = None
  return_loss_xy: bool = False
  ligand_cutoff_for_score: float = 8.0
  multi_order_num_orders: int | None = None

  def __post_init__(self) -> None:
    """Post-initialization processing."""
    object.__setattr__(self, "_run_spec_synced", False)
    super().__post_init__()
    _validate_output_kind(self.output_kind, self.model_family)
    if self.output_kind in _SEQUENCE_OUTPUT_KINDS and not self.sequences_to_score:
      msg = (
        "No sequences provided for scoring."
        "`sequences_to_score` must be a non-empty list of strings."
      )
      raise ValueError(msg)
    _resolve_output_paths(self)
    if self.ligand_context_path and isinstance(self.ligand_context_path, str):
      object.__setattr__(self, "ligand_context_path", Path(self.ligand_context_path))
    if self.ar_mask is not None and self.ar_masks is not None:
      msg = "ScoringSpecification: set ar_mask (one (L, L) mask) or ar_masks (a (K, L, L) stack), not both."
      raise ValueError(msg)
    if self.multi_order_num_orders is not None:
      if isinstance(self.multi_order_num_orders, bool) or not isinstance(
        self.multi_order_num_orders,
        numbers.Integral,
      ):
        msg = (
          "ScoringSpecification.multi_order_num_orders must be an int or None, "
          f"got {type(self.multi_order_num_orders).__name__}."
        )
        raise TypeError(msg)
      n_orders = int(self.multi_order_num_orders)
      if n_orders < 1:
        msg = f"ScoringSpecification.multi_order_num_orders must be >= 1, got {n_orders}."
        raise ValueError(msg)
      object.__setattr__(self, "multi_order_num_orders", n_orders)
      if self.ar_mask is not None or self.ar_masks is not None:
        msg = (
          "ScoringSpecification: multi_order_num_orders generates its own causal decoding orders "
          "and cannot be combined with ar_mask or ar_masks."
        )
        raise ValueError(msg)
      if self.output_kind != "nll":
        msg = (
          "ScoringSpecification: multi_order_num_orders is only supported with output_kind='nll', "
          f"got output_kind={self.output_kind!r}."
        )
        raise ValueError(msg)
    if self.output_kind in ("conditional_probs", "conditional_probs_backbone", "unconditional_probs") and (
      self.ar_mask is not None or self.ar_masks is not None
    ):
      msg = (
        f"ScoringSpecification: output_kind={self.output_kind!r} defines its own visibility "
        "pattern and cannot be combined with ar_mask or ar_masks."
      )
      raise ValueError(msg)
    if self.ar_mask is not None:
      object.__setattr__(self, "ar_mask", _validated_scoring_ar_mask(self.ar_mask))
    if self.ar_masks is not None:
      object.__setattr__(self, "ar_masks", _validated_scoring_ar_masks(self.ar_masks))
    if self.designable_mask is not None:
      object.__setattr__(
        self,
        "designable_mask",
        _validated_designable_mask(
          self.designable_mask,
          self.ar_masks if self.ar_masks is not None else (
            None if self.ar_mask is None else self.ar_mask[None]
          ),
        ),
      )
    self._sync_run_spec()


@register_spec
@dataclass
class SamplingSpecification(RunSpecification):
  """Configuration for sampling sequences."""

  num_samples: int = 1
  sampling_strategy: Literal["temperature", "straight_through"] = "temperature"
  temperature: Sequence[float | None] | float | None | Unset = UNSET
  use_unified_driver: bool = True
  bias: ArrayLike | None = None
  fixed_positions: ArrayLike | None = None
  fixed_tokens: ArrayLike | MappedBy[ArrayLike] | None = None
  iterations: int | None = None
  learning_rate: float | None = None
  use_concrete: bool = False
  concrete_tau_start: float = 1.0
  concrete_tau_end: float = 0.1
  output_path: str | Path | None = None
  output_zarr_path: str | Path | None = None
  output_h5_path: str | Path | None = None
  return_logits: bool = True
  return_decoding_orders: bool = False
  return_logit_fingerprint: bool = False
  samples_batch_size: int = 16
  samples_chunk_size: int | None = None
  noise_batch_size: int = 1
  temperature_batch_size: int = 1
  average_node_features: bool = False
  multi_state_strategy: Literal["arithmetic_mean", "geometric_mean", "product"] = "arithmetic_mean"
  compute_pseudo_perplexity: bool = False
  state_weights: ArrayLike | None = None
  # Logit scale for multi_state_strategy="product". Deliberately separate from
  # state_weights: weights are MIXING PROPORTIONS (which states matter), sharpness
  # is CONCENTRATION (how peaked the fused distribution is). Normalised weights
  # (sum(w)=1) with sharpness=1.0 give a weighted geometric mean -- a logarithmic
  # opinion pool -- NOT a product of experts, even though the strategy is named
  # "product". Pass sharpness=None for "match a plain product of S experts", which
  # keeps sum(w)=1 as a genuine simplex while preserving product semantics.
  # Default 1.0 preserves pre-existing behaviour. See ProductOfProbabilities.
  multi_state_sharpness: float | None = 1.0
  # Provenance-only labels for anti-mislabel validation against a manifest-building
  # caller's own intent (e.g. tev_design's necklace campaign, which weight profile /
  # fixed-position group a row was PLANNED as) -- never read by any sampling/decode
  # logic, just carried through so the executed row's stored spec can be checked
  # against what the manifest claimed it was. Added because run_manifest_row's
  # SamplingSpecification(**worker_payload) construction is deliberately strict
  # about unknown keys (host/campaign.py's own comment: an audit safety mechanism,
  # not weakened for these) -- a caller writing such labels into a row's nested
  # sampling_spec without these fields existing here hard-crashes real sampling.
  weight_profile: str | None = None
  fixed_group: str | None = None
  # Tri-state, because "False" used to be indistinguishable from "unset" and gated nothing:
  #   None  -- legacy: use whatever ligand context is present (batch Y/Y_t/Y_m or
  #            ``ligand_context_path``), else a zero placeholder. The default.
  #   True  -- require: real ligand tensors must be present, else raise.
  #   False -- ablate: IGNORE any ligand tensors (batch or file) and feed the zero placeholder,
  #            i.e. a genuine no-ligand arm even when tensors are available (#114).
  # See host/_sampling_helper.py::_prepare_ligand_context.
  ligand_conditioning: bool | None = None
  campaign_mode: bool = False
  allow_logits_in_campaign: bool = False
  logits_memory_budget_mb: int | None = None
  ligand_context_path: str | Path | None = None
  grid_mode: bool = False
  job_id: str | None = None
  chunk_id: int | None = None
  sample_start: int | None = None
  sample_count: int | None = None
  seed_scope_key: str | None = None
  omit_aa: Sequence[str] = ()
  omit_aa_per_position: Mapping[int, str] | None = None
  carry_specs: list[CarrySpec] | None = None
  dedup_specs: list[DedupSpec] | None = None
  wave: Any | None = None
  pssm_jsonl: str | Path | None = None
  pssm_multi: float = 0.0
  pssm_threshold: float = 0.0
  pssm_log_odds_flag: bool = False
  pssm_bias_flag: bool = False

  def _resolve_temperature(self) -> Sequence[float | None]:
    """Resolve ``temperature``, keeping "not set" distinguishable from a given value.

    Unset on Caliby is ``caliby.potts_temperature`` and on ProtonPottsMPNN is
    ``protonpotts.temperature``, not the ProteinMPNN default, also when the family changed through
    ``replace``.
    """
    value = self.temperature
    if value is not UNSET and not isinstance(value, _DefaultTemperature):
      return _as_temperature_tuple(value, self.model_family)
    if self.model_family == "caliby":
      from .options import CalibyOptions  # noqa: PLC0415

      options = self.caliby if self.caliby is not None else CalibyOptions()
      return _FamilyDefaultTemperature((float(options.potts_temperature),))
    if self.model_family == "protonpottsmpnn":
      from .options import ProtonPottsOptions  # noqa: PLC0415

      proton = self.protonpotts if self.protonpotts is not None else ProtonPottsOptions()
      return _FamilyDefaultTemperature((float(proton.temperature),))
    if value is UNSET:
      return _DefaultTemperature(_as_temperature_tuple(UNSET, self.model_family))
    if isinstance(value, _FamilyDefaultTemperature):
      # LASErMPNN included: an arm moved onto it keeps the usual number, not argmax.
      return _DefaultTemperature(_as_temperature_tuple(UNSET, "proteinmpnn"))
    return value

  def _resolve_family_defaults(self) -> None:
    object.__setattr__(self, "temperature", self._resolve_temperature())
    object.__setattr__(self, "omit_aa", tuple(str(token) for token in self.omit_aa))
    per_position = self.omit_aa_per_position
    if per_position is not None:
      object.__setattr__(
        self,
        "omit_aa_per_position",
        {int(pos): str(letters) for pos, letters in per_position.items()},
      )

  def __post_init__(self) -> None:
    """Post-initialization processing."""
    object.__setattr__(self, "_run_spec_synced", False)
    super().__post_init__()
    if self.sampling_strategy == "straight_through" and (
      self.iterations is None or self.learning_rate is None
    ):
      msg = "For 'straight_through' sampling, 'iterations' and 'learning_rate' must be provided."
      raise ValueError(msg)
    if self.grid_mode and self.sampling_strategy != "temperature":
      msg = "Grid mode only supports 'temperature' sampling."
      raise ValueError(msg)
    if self.grid_mode and self.average_node_features:
      msg = "Grid mode does not support average_node_features=True."
      raise ValueError(msg)
    if not self.return_logits and self.compute_pseudo_perplexity:
      msg = "compute_pseudo_perplexity requires return_logits=True."
      raise ValueError(msg)
    if self.logits_memory_budget_mb is not None:
      logits_budget = int(self.logits_memory_budget_mb)
      if logits_budget <= 0:
        msg = "logits_memory_budget_mb must be positive when provided."
        raise ValueError(msg)
      object.__setattr__(self, "logits_memory_budget_mb", logits_budget)
    if self.campaign_mode and self.return_logits:
      if not self.allow_logits_in_campaign:
        msg = "campaign_mode requires return_logits=False unless allow_logits_in_campaign=True."
        raise ValueError(msg)
      if self.logits_memory_budget_mb is None:
        msg = (
          "campaign_mode with return_logits=True requires logits_memory_budget_mb "
          "to be explicitly set."
        )
        raise ValueError(msg)
    if self.job_id is not None:
      normalized_job_id = str(self.job_id).strip()
      if self.grid_mode and not normalized_job_id:
        msg = "job_id cannot be empty when grid_mode=True."
        raise ValueError(msg)
      object.__setattr__(self, "job_id", normalized_job_id or None)
    if self.chunk_id is not None:
      chunk_id = int(self.chunk_id)
      if self.grid_mode and chunk_id < 0:
        msg = "chunk_id must be non-negative when grid_mode=True."
        raise ValueError(msg)
      object.__setattr__(self, "chunk_id", chunk_id)
    if self.sample_start is not None:
      sample_start = int(self.sample_start)
      if self.grid_mode and sample_start < 0:
        msg = "sample_start must be non-negative when grid_mode=True."
        raise ValueError(msg)
      object.__setattr__(self, "sample_start", sample_start)
    if self.sample_count is not None:
      sample_count = int(self.sample_count)
      if self.grid_mode and sample_count <= 0:
        msg = "sample_count must be positive when grid_mode=True."
        raise ValueError(msg)
      object.__setattr__(self, "sample_count", sample_count)
    if self.seed_scope_key is not None:
      if not isinstance(self.seed_scope_key, str):
        msg = (
          f"seed_scope_key must be a str or None, got {type(self.seed_scope_key).__name__}"
        )
        raise TypeError(msg)
      if not self.seed_scope_key.strip() or self.seed_scope_key != self.seed_scope_key.strip():
        msg = (
          "seed_scope_key must be a non-empty string with no leading or trailing whitespace, "
          f"got {self.seed_scope_key!r}."
        )
        raise ValueError(msg)
      if self.model_family in DRIVER_MODEL_FAMILIES:
        msg = (
          f"seed_scope_key={self.seed_scope_key!r} is not supported with "
          f"model_family={self.model_family!r} (driver-backed families do not use "
          "grid lineage key derivation)."
        )
        raise ValueError(msg)
      if self.sampling_strategy != "temperature":
        msg = (
          f"seed_scope_key={self.seed_scope_key!r} is only supported with "
          f"sampling_strategy='temperature', got {self.sampling_strategy!r}."
        )
        raise ValueError(msg)
    _resolve_output_paths(self)
    if self.ligand_context_path and isinstance(self.ligand_context_path, str):
      object.__setattr__(self, "ligand_context_path", Path(self.ligand_context_path))
    if self.pssm_jsonl and isinstance(self.pssm_jsonl, str):
      object.__setattr__(self, "pssm_jsonl", Path(self.pssm_jsonl))
    pssm_multi = float(self.pssm_multi)
    if not (0.0 <= pssm_multi <= 1.0):
      msg = f"pssm_multi must be in [0.0, 1.0]; got {self.pssm_multi}"
      raise ValueError(msg)
    object.__setattr__(self, "pssm_multi", pssm_multi)
    pssm_threshold = float(self.pssm_threshold)
    if not (float("-inf") < pssm_threshold < float("inf")):
      msg = f"pssm_threshold must be finite; got {self.pssm_threshold}"
      raise ValueError(msg)
    object.__setattr__(self, "pssm_threshold", pssm_threshold)
    object.__setattr__(self, "pssm_log_odds_flag", bool(self.pssm_log_odds_flag))
    object.__setattr__(self, "pssm_bias_flag", bool(self.pssm_bias_flag))
    self._sync_run_spec()


@register_spec
@dataclass
class JacobianSpecification(RunSpecification):
  """Configuration for computing categorical Jacobians."""

  noise_batch_size: int = 1
  jacobian_batch_size: int = 16
  average_encodings: bool = True
  combine: bool = False
  combine_batch_size: int = 8
  combine_weights: ArrayLike | None = None
  combine_fn: CombineCatJacPairFn | None = None
  combine_fn_kwargs: dict[str, Any] | None = None
  output_path: str | Path | None = None
  output_zarr_path: str | Path | None = None
  output_h5_path: str | Path | None = None
  compute_apc: bool = True
  apc_batch_size: int = 8
  apc_residue_batch_size: int = 1000
  jacobian_mode: Literal["categorical", "reverse"] = "categorical"
  ligand_conditioning: bool | None = None
  ligand_context_path: str | Path | None = None

  def __post_init__(self) -> None:
    """Post-initialization processing."""
    object.__setattr__(self, "_run_spec_synced", False)
    super().__post_init__()
    _resolve_output_paths(self)
    if self.ligand_context_path and isinstance(self.ligand_context_path, str):
      object.__setattr__(self, "ligand_context_path", Path(self.ligand_context_path))
    self._sync_run_spec()


MIN_PAIR = 2


@register_spec
@dataclass
class InspectionSpecification(RunSpecification):
  """Configuration for inspecting model encodings and features."""

  output_path: str | Path | None = None
  output_zarr_path: str | Path | None = None
  output_h5_path: str | Path | None = None
  inspection_features: Sequence[
    Literal[
      "unconditional_logits",
      "encoded_node_features",
      "edge_features",
      "decoded_node_features",
      "conditional_logits",
      "batched_conditional_logits",
    ]
  ] = ("unconditional_logits",)
  distance_matrix: bool = False
  distance_matrix_method: Literal["ca", "cb", "backbone_average", "closest_atom"] = "ca"
  cross_input_similarity: bool = False
  similarity_metric: Literal[
    "rmsd",
    "tm-score",
    "gdt_ts",
    "gdt_ha",
    "cosine",
  ] = "rmsd"
  sidechain_conditioning: bool = False
  fixed_mask: ArrayLike | None = None
  ligand_conditioning: bool | None = None
  ligand_context_path: str | Path | None = None
  candidate_sequences: Sequence[str] = ()
  n_replicates: int = 1
  replicate_batch_size: int | None = None
  candidate_batch_size: int | None = None

  def __post_init__(self) -> None:
    """Post-initialization processing."""
    object.__setattr__(self, "_run_spec_synced", False)
    super().__post_init__()
    _resolve_output_paths(self)
    if self.ligand_context_path and isinstance(self.ligand_context_path, str):
      object.__setattr__(self, "ligand_context_path", Path(self.ligand_context_path))
    if self.cross_input_similarity and len(_loader_inputs(self.inputs)) < MIN_PAIR:
      msg = f"Cross-input similarity requires at least {MIN_PAIR} input structures."
      raise ValueError(msg)
    if "batched_conditional_logits" in self.inspection_features:
      if not self.candidate_sequences:
        msg = (
          "candidate_sequences must be non-empty when 'batched_conditional_logits' is requested."
        )
        raise ValueError(msg)
      if self.n_replicates < 1:
        msg = "n_replicates must be >= 1."
        raise ValueError(msg)
      if self.n_replicates > 1:
        bb = self.backbone_noise
        if bb is None:
          bb_levels: tuple[float, ...] = (0.0,)
        elif isinstance(bb, (int, float)):
          bb_levels = (float(bb),)
        else:
          bb_levels = tuple(float(x) for x in bb)
        if max(bb_levels) <= 0.0:
          msg = (
            "n_replicates > 1 requires backbone_noise > 0 — replicate draws are "
            "key-invariant at backbone_noise=0 (see conditional_logits.py docstring)."
          )
          raise ValueError(msg)
    self._sync_run_spec()


@register_spec
@dataclass
class SidechainPackSpecification(RunSpecification):
  """Configuration for sidechain packing onto input structures."""

  num_samples: int = 1
  num_samples_per_pdb: int | None = None
  output_path: str | Path | None = None
  output_zarr_path: str | Path | None = None
  output_h5_path: str | Path | None = None

  def __post_init__(self) -> None:
    """Validate sample counts, synchronize output paths, and build ``RunSpec``."""
    object.__setattr__(self, "_run_spec_synced", False)
    super().__post_init__()
    if self.num_samples_per_pdb is not None:
      if isinstance(self.num_samples_per_pdb, bool) or not isinstance(
        self.num_samples_per_pdb,
        numbers.Integral,
      ):
        msg = (
          "num_samples_per_pdb must be an int or None, "
          f"got {type(self.num_samples_per_pdb).__name__}"
        )
        raise TypeError(msg)
      n_pdb = int(self.num_samples_per_pdb)
      if n_pdb < 1:
        msg = f"num_samples_per_pdb must be >= 1, got {n_pdb}"
        raise ValueError(msg)
      if isinstance(self.num_samples, bool) or not isinstance(self.num_samples, numbers.Integral):
        msg = f"num_samples must be an int, got {type(self.num_samples).__name__}"
        raise TypeError(msg)
      if int(self.num_samples) != 1 and int(self.num_samples) != n_pdb:
        msg = (
          f"Conflicting num_samples={self.num_samples} and "
          f"num_samples_per_pdb={n_pdb}; set one or make them equal."
        )
        raise ValueError(msg)
      object.__setattr__(self, "num_samples_per_pdb", n_pdb)
      object.__setattr__(self, "num_samples", n_pdb)
    if isinstance(self.num_samples, bool) or not isinstance(self.num_samples, numbers.Integral):
      msg = f"num_samples must be an int, got {type(self.num_samples).__name__}"
      raise TypeError(msg)
    if int(self.num_samples) < 1:
      msg = f"num_samples must be >= 1, got {self.num_samples}"
      raise ValueError(msg)
    object.__setattr__(self, "num_samples", int(self.num_samples))
    _resolve_output_paths(self)
    self._sync_run_spec()


Specs = (
  RunSpecification
  | ScoringSpecification
  | SamplingSpecification
  | SidechainPackSpecification
  | JacobianSpecification
  | InspectionSpecification
)


def apply_deprecated_spec_init_warnings(cls: type) -> None:
  """Wrap ``cls.__init__`` like task specs (drop non-init ``run_spec`` only).

  Call once per extra subclass (e.g. :class:`~aminx.training.specs.TrainingSpecification`)
  defined outside this module. Removed keys are not accepted; pass them and the
  constructor raises ``TypeError``.
  """
  register_spec(cls)
