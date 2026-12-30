"""Kernel dispatch for sampling batch execution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.experimental
import jax.numpy as jnp
from xtrax.transforms import chunked_map

from aminx.host._sampling_grid_lineage import _base_sampling_key, _resolve_grid_lineage
from aminx.host._sampling_helper import (
  _broadcast_per_structure,
  _dispatch_sampling_tensor_batch_io,
  _noop_sampling_structure_batch_io,
  _prepare_fixed_controls,
  _prepare_ligand_context,
  _prepare_pssm_controls,
)
from aminx.host.bucketing import (
  repad_residue_axis,
  residue_axis,
  sample_rung,
  trim_residue_axis,
)
from aminx.host.logit_aggregation import compute_pseudo_perplexity
from aminx.host.omit_aa_bias import compile_omit_aa_bias, omit_aa_is_active
from aminx.host.plan import (
  AxisNames,
  compute_sample_keys,
  decision_for,
  extract_batch_sizes,
  make_sampling_planner,
  resolve_target_samples,
)
from aminx.inference.bundle_builder import (
  build_inference_bundle,
  decoding_order_key,
  with_decoding_order,
)
from aminx.run.spec import mpnn_temperatures
from aminx.run.specs import SamplingSpecification
from aminx.tiling.strategy import ChunkedMap, DedupGather, Scan, Vmap
from aminx.utils.aa_convert import MPNN_ALPHABET
from aminx.utils.autoregression import resolve_tie_groups_batch, spec_tie_weights

if TYPE_CHECKING:
  from collections.abc import Sequence

  from aminx.host.plan import InferencePlan
  from aminx.types.arrays import (
    Logits,
    ProteinSequence,
  )
  from aminx.utils.data_structures import Protein


# Sampled-token fill past the rung: X, so the re-padded tail is not read as Alanine (0).
_SEQUENCE_PAD_TOKEN = MPNN_ALPHABET.index("X")


def _trimmed_pdb_numbers(protein: Protein, rung: int | None) -> object:
  """``protein``'s printed residue numbers cut to ``rung``, or ``None`` if not renumbered."""
  numbers = getattr(protein, "pdb_residue_index", None)
  if numbers is None or rung is None:
    return numbers
  return trim_residue_axis(numbers, rung, residue_axis("residue_index"))


def _spec_sample_rung(
  spec: SamplingSpecification,
  batched_ensemble: Protein,
  plan: InferencePlan | None = None,
  *,
  quiet: bool = False,
) -> int | None:
  """Return the rung :func:`_sample_batch` trims this batch to, or ``None``.

  The one place the sample-side decision is made from a spec. ``_sample_batch``
  trims with it and the runner's padding warning compares against it.

  Parameters
  ----------
  spec : SamplingSpecification
    Sampling spec. Duck-typed specs (tests, older callers) may lack
    ``max_length``/``length_bucketing``; missing means no trim.
  batched_ensemble : Protein
    The loader batch.
  plan : InferencePlan or None, optional
    Plan whose ``stage_set`` sinks block the trim. ``None`` means no sinks.
  quiet : bool, optional
    Suppress skip-guard INFO lines.

  Returns
  -------
  int or None
    The rung, or ``None`` to keep the padded length.

  """
  if (
    getattr(spec, "wave", None) is not None
    or getattr(getattr(getattr(spec, "run_spec", None), "sampling", None), "wave", None) is not None
  ):
    return None
  # getattr: test doubles and older plans may omit either sink field (or set it to None).
  stage_set = getattr(plan, "stage_set", None)
  has_sinks = bool(
    getattr(stage_set, "encoder_sink", None) or getattr(stage_set, "decoder_sink", None),
  )
  return sample_rung(
    batched_ensemble.mask,
    batched_ensemble.coordinates.shape[1],
    max_length=getattr(spec, "max_length", None),
    enabled=getattr(spec, "length_bucketing", False),
    pass_mode=getattr(spec, "pass_mode", "intra"),
    bias=getattr(spec.run_spec.sampling, "bias", None),
    tie_group_map=spec.tie_group_map,
    tied_positions=getattr(spec, "tied_positions", None),
    state_position_map=spec.state_position_map,
    structure_mapping=spec.structure_mapping,
    has_stage_sinks=has_sinks,
    quiet=quiet,
  )


@eqx.filter_jit
def _chunked_sample_decode(decode, enc, bundle, config, sample_keys, order_cfg, *, batch_size: int):
  """Decode every sample key in chunks of ``batch_size`` under ONE cached jit executable (aminx #282).

  The sample axis used to run as an eager ``lax.map`` over a closure rebuilt for every row, so jax
  compiled a fresh ``jit(scan)`` per row (~6 s each at 128 samples). Here the per-row data -- the
  decode module, encoding, bundle, config and keys -- are arguments, and only ``batch_size`` and the
  decoding-order settings are static, so rows of one shape reuse the same executable.

  ``order_cfg`` is ``(skip_order, seed, order_fn, num_groups, fixed_context)``. The non-array leaves
  (``skip_order``, ``order_fn``, ``num_groups``, ``fixed_context``) are static under ``filter_jit``.
  ``seed`` must be ``None`` or a JAX array, so that rows with different decoding-order seeds share
  one executable instead of compiling one per seed (see ``_order_seed_leaf``).
  """
  skip_order, seed, order_fn, num_groups, fixed_context = order_cfg

  def _one(k):
    b = (
      bundle
      if skip_order
      else with_decoding_order(
        bundle, decoding_order_key(k, seed), order_fn, num_groups, fixed_context=fixed_context,
      )
    )
    res = decode(enc, b, k, config)
    return res.sequence, res.logits

  return chunked_map(_one, sample_keys, batch_size=batch_size)


def _order_seed_leaf(seed):
  """Make a decoding-order seed a traced leaf: ``None`` stays ``None``, an int becomes an int32 array.

  A Python int is a static ``filter_jit`` argument, so each distinct seed would compile its own
  executable. ``jax.random.PRNGKey`` accepts a traced integer and yields the same key as for the
  equal Python int, so the tokens are unchanged. Seeds outside the int32 range stay static.
  """
  if seed is None or not (0 <= int(seed) < 2**31):
    return seed
  return jnp.asarray(seed, dtype=jnp.int32)


def _chunk_batch_size(strategy: Any) -> int | None:
  """The chunk size of a ChunkedMap strategy, or None for any other strategy (or batch_size=0)."""
  if isinstance(strategy, ChunkedMap):
    return strategy.batch_size or None
  return None


def _dispatch_axis(strategy, body, xs, *, batch_size_fallback: int | None = None):
  """Dispatch iteration over an axis using the declared AxisStrategy.

  Args:
      strategy: AxisStrategy from BatchPlanner — Vmap, ChunkedMap, Scan, or DedupGather.
      body: Function to apply at each element. For Vmap/ChunkedMap: body(x) -> y.
            For Scan: called as body(x) -> y; carry is threaded around it.
            For DedupGather: body(x) -> y; run on K unique elements then scatter to N.
      xs: Input array or pytree to map over (leading axis = the mapped axis).
      batch_size_fallback: Used only if strategy is not a recognized strategy
          type (backward compat with callers that don't have the strategy
          field yet).

  Returns:
      Stacked results, same leading shape as xs.

  """
  if isinstance(strategy, Vmap):
    return chunked_map(body, xs, batch_size=None)
  if isinstance(strategy, ChunkedMap):
    return chunked_map(body, xs, batch_size=strategy.batch_size or None)
  if isinstance(strategy, Scan):
    # Wrap body to be scan-compatible: body is (x -> y), transition threads carry.
    # For default case (init=None, no real carry), this is a carry-passthrough.
    init = strategy.init if strategy.init is not None else jnp.array(0)

    def scan_body(carry: Any, x: Any) -> tuple[Any, Any]:
      """Scan iteration step wrapping the mapping body.

      Parameters
      ----------
      carry : Any
        Loop carry state.
      x : Any
        Current slice input.

      Returns
      -------
      tuple[Any, Any]
        Pair of updated carry and output value.
      """
      y = body(x)
      return carry, y  # carry-passthrough: carry is not updated

    _, ys = jax.lax.scan(scan_body, init, xs)
    return ys
  if isinstance(strategy, DedupGather):
    unique_idx = jnp.asarray(strategy.unique_indices, dtype=jnp.int32)  # (K_bucket,)
    index_map = jnp.asarray(strategy.index_map, dtype=jnp.int32)  # (N,)
    xs_unique = strategy.dedup_fn(xs, unique_idx)  # in-trace gather
    ys_unique = chunked_map(body, xs_unique, batch_size=None)  # K_bucket runs
    return strategy.gather_fn(ys_unique, index_map)  # in-trace scatter
  # Fallback: treat as chunked_map with batch_size_fallback
  return chunked_map(body, xs, batch_size=batch_size_fallback or None)


# (build_inference_bundle kwarg, key in the _prepare_ligand_context dict). The context
# uses the reference implementation's capitalised names; a lowercase lookup here was the
# KeyError #111 had to fix in every inline copy of this mapping.
_LIGAND_BUNDLE_KEYS = (
  ("ligand_coords", "Y"),
  ("ligand_atom_types", "Y_t"),
  ("ligand_mask", "Y_m"),
  ("atom_37", "atom_37"),
  ("atom_37_mask", "atom_37_mask"),
  ("chain_mask", "chain_mask"),
)


def _take(arr: Any, structure_idx: Any) -> Any:  # noqa: ANN401
  """Row ``structure_idx`` of a per-structure array, or None.

  ``jnp.asarray`` first: ``structure_idx`` is traced under vmap, and indexing a NumPy array
  with a tracer calls ``__array__`` on it (TracerArrayConversionError, #111). As a JAX
  array the same indexing lowers to a gather.
  """
  return None if arr is None else jnp.asarray(arr)[structure_idx]


def _structure_bundle_kwargs(
  structure_idx: Any,  # noqa: ANN401
  *,
  per_structure: dict[str, Any],
  ligand_context: dict[str, Any],
  shared: dict[str, Any],
) -> dict[str, Any]:
  """Every ``build_inference_bundle`` argument that depends on which structure is decoded.

  The single source for all dispatch paths in :func:`_sample_batch` (debt #122): those
  closures used to repeat this indexing inline, so a fix to one copy (e.g. #111) had to
  be repeated in each. ``per_structure`` maps bundle kwarg names to per-structure arrays
  (or None); ``ligand_context`` is ``_prepare_ligand_context``'s dict; ``shared`` holds
  structure-independent kwargs passed through unchanged.
  """
  kwargs = {name: _take(arr, structure_idx) for name, arr in per_structure.items()}
  for bundle_name, context_key in _LIGAND_BUNDLE_KEYS:
    kwargs[bundle_name] = _take(ligand_context[context_key], structure_idx)
  kwargs.update(shared)
  return kwargs


def _sample_batch(  # noqa: PLR0915
  spec: SamplingSpecification,
  batched_ensemble: Protein,
  plan: InferencePlan,
  *,
  canonical_structure_ids: Sequence[str] | None = None,
  batch_structure_ids: Sequence[str] | None = None,
  chunk_sample_start: int | None = None,
  chunk_sample_count: int | None = None,
  batch_idx: int = 0,
  structure_batch_count: int = -1,
  emit_structure_batch_io: bool = True,
) -> tuple[ProteinSequence, Logits, jax.Array | None]:
  # 1. Resolve Grids and the real per-call sample count first -- the planner
  # needs this to verify its Vmap/SafeMap decision against the array size
  # that's actually dispatched, not spec.samples_batch_size (a separate,
  # disconnected config default). See make_sampling_planner's
  # n_samples_override docstring.
  grid_lineage = _resolve_grid_lineage(spec)
  base_key = _base_sampling_key(spec, grid_lineage=grid_lineage)
  target_num_samples = resolve_target_samples(spec, chunk_sample_count, grid_lineage)

  # seq_len is resolved here (moved ahead of its other former use below) so the
  # planner's joint-budget memory estimate can be computed against the real
  # per-structure residue count -- see make_sampling_planner's seq_len docstring.
  seq_len = batched_ensemble.coordinates.shape[1]
  batch_size = batched_ensemble.coordinates.shape[0]

  # Rung is a Python int or None. None means the rest of this function is the
  # pre-bucketing path: nothing is sliced, re-padded, or re-read.
  rung = _spec_sample_rung(spec, batched_ensemble, plan)

  # 2. Plan batching. With rung None this receives the padded seq_len, as before.
  batch_plan = make_sampling_planner(
    spec,
    n_samples_override=target_num_samples,
    seq_len=rung if rung is not None else seq_len,
  )

  structures_bs, samples_bs, temps_bs, noises_bs = extract_batch_sizes(batch_plan)

  noises = jnp.asarray(spec.run_spec.sampling.backbone_noise)
  temperatures = jnp.asarray(mpnn_temperatures(spec.run_spec))

  # The unified driver indexes these per-structure arrays by a (possibly traced)
  # structure index under vmap. Convert to JAX arrays so traced indexing lowers to a
  # gather instead of triggering numpy's __array__ on a tracer (TracerArrayConversionError).
  coords_for_vmap = jnp.asarray(batched_ensemble.coordinates)
  mask_for_vmap = jnp.asarray(batched_ensemble.mask)
  residue_index_for_vmap = jnp.asarray(batched_ensemble.residue_index)
  chain_index_for_vmap = jnp.asarray(batched_ensemble.chain_index)

  # Ensure tie_group_map and mapping have batch dimensions for vmap.
  tie_map_for_vmap = None
  if spec.tie_group_map is not None:
    tie_map_for_vmap = jnp.broadcast_to(
      jnp.atleast_2d(spec.tie_group_map),
      (batch_size, spec.tie_group_map.shape[0]),
    )

  tie_weights_for_vmap = spec_tie_weights(spec, seq_len)
  if tie_weights_for_vmap is not None:
    tie_weights_for_vmap = jnp.broadcast_to(tie_weights_for_vmap, (batch_size, seq_len))

  # Ensure state_position_map (cross-state alignment, debt #572) has a batch
  # dimension for vmap. Shape (S, L) — shared across the batch — or already
  # (batch_size, S, L) if the caller supplies one map per structure.
  state_position_map_for_vmap = None
  if spec.state_position_map is not None:
    _spm = jnp.asarray(spec.state_position_map)
    if _spm.ndim == 2:
      _spm = _spm[None, ...]
    state_position_map_for_vmap = jnp.broadcast_to(_spm, (batch_size, *_spm.shape[1:]))

  mapping_for_vmap = (
    jnp.asarray(spec.structure_mapping, dtype=jnp.int32)
    if spec.structure_mapping is not None
    else batched_ensemble.mapping
  )
  if mapping_for_vmap is not None:
    mapping_for_vmap = _broadcast_per_structure(
      mapping_for_vmap,
      batch_size=batch_size,
      expected_len=seq_len,
      dtype=jnp.int32,
      name="structure_mapping",
    )

  fixed_mask_for_vmap, fixed_tokens_for_vmap = _prepare_fixed_controls(
    spec,
    batched_ensemble=batched_ensemble,
    batch_structure_ids=batch_structure_ids,
  )
  pssm_coef_for_vmap, pssm_bias_for_vmap, pssm_log_odds_mask_for_vmap = _prepare_pssm_controls(
    spec,
    batched_ensemble=batched_ensemble,
    batch_structure_ids=batch_structure_ids,
  )
  ligand_context = _prepare_ligand_context(
    spec,
    batched_ensemble=batched_ensemble,
    batch_size=batch_size,
    seq_len=seq_len,
    canonical_structure_ids=canonical_structure_ids,
    batch_structure_ids=batch_structure_ids,
  )
  # Validation above uses the padded length. Trim only after that, and only when
  # a rung was selected. Axes live in SAMPLE_RESIDUE_AXES.
  if rung is not None:
    coords_for_vmap = trim_residue_axis(coords_for_vmap, rung, residue_axis("coords"))
    mask_for_vmap = trim_residue_axis(mask_for_vmap, rung, residue_axis("mask"))
    residue_index_for_vmap = trim_residue_axis(
      residue_index_for_vmap, rung, residue_axis("residue_index"),
    )
    chain_index_for_vmap = trim_residue_axis(
      chain_index_for_vmap, rung, residue_axis("chain_index"),
    )
    tie_map_for_vmap = trim_residue_axis(tie_map_for_vmap, rung, residue_axis("tie_group_map"))
    tie_weights_for_vmap = trim_residue_axis(
      tie_weights_for_vmap, rung, residue_axis("tie_weights"),
    )
    state_position_map_for_vmap = trim_residue_axis(
      state_position_map_for_vmap, rung, residue_axis("state_position_map"),
    )
    mapping_for_vmap = trim_residue_axis(
      mapping_for_vmap, rung, residue_axis("structure_mapping"),
    )
    fixed_mask_for_vmap = trim_residue_axis(fixed_mask_for_vmap, rung, residue_axis("fixed_mask"))
    fixed_tokens_for_vmap = trim_residue_axis(
      fixed_tokens_for_vmap, rung, residue_axis("fixed_tokens"),
    )
    if pssm_coef_for_vmap is not None:
      pssm_coef_for_vmap = trim_residue_axis(pssm_coef_for_vmap, rung, residue_axis("pssm_coef"))
    if pssm_bias_for_vmap is not None:
      pssm_bias_for_vmap = trim_residue_axis(pssm_bias_for_vmap, rung, residue_axis("pssm_bias"))
    if pssm_log_odds_mask_for_vmap is not None:
      pssm_log_odds_mask_for_vmap = trim_residue_axis(
        pssm_log_odds_mask_for_vmap, rung, residue_axis("pssm_log_odds_mask"),
      )
    ligand_context = {
      key: trim_residue_axis(value, rung, residue_axis(key))
      for key, value in ligand_context.items()
    }
    trimmed_bias = trim_residue_axis(spec.run_spec.sampling.bias, rung, residue_axis("bias"))
  if tie_map_for_vmap is None and getattr(spec, "tied_positions", None) is not None:
    from types import SimpleNamespace  # noqa: PLC0415

    tie_map_for_vmap = resolve_tie_groups_batch(
      spec,
      SimpleNamespace(
        chain_index=chain_index_for_vmap,
        residue_index=residue_index_for_vmap,
        # Residue labels name these; trimmed like residue_index, which may hold positions.
        pdb_residue_index=_trimmed_pdb_numbers(batched_ensemble, rung),
        mask=mask_for_vmap,
        mapping=mapping_for_vmap,
      ),
    )
  state_weights = (
    jnp.asarray(spec.state_weights, dtype=jnp.float32) if spec.state_weights is not None else None
  )
  per_structure = {
    "coords": coords_for_vmap,
    "mask": mask_for_vmap,
    "residue_index": residue_index_for_vmap,
    "chain_index": chain_index_for_vmap,
    "fixed_mask": fixed_mask_for_vmap,
    "fixed_tokens": fixed_tokens_for_vmap,
    "pssm_coef": pssm_coef_for_vmap,
    "pssm_bias": pssm_bias_for_vmap,
    "pssm_log_odds_mask": pssm_log_odds_mask_for_vmap,
    "tie_group_map": tie_map_for_vmap,
    "tie_weights": tie_weights_for_vmap,
    "state_position_map": state_position_map_for_vmap,
    "structure_mapping": mapping_for_vmap,
  }
  # Every sample decodes in its own random order (fixed positions first, uniform over tie
  # groups) unless the spec supplies a decoding_order_fn. The order key is DERIVED from the
  # sample key (fold_in), so the decode's own key stream is untouched. Without this, a
  # sample_ar bundle decodes in the fixed N->C order of schedule="fixed_n_to_c".
  custom_order_fn = getattr(spec.run_spec.sampling, "decoding_order_fn", None)
  order_num_groups = (
    int(jnp.max(tie_map_for_vmap)) + 1
    if custom_order_fn is not None and tie_map_for_vmap is not None
    else None
  )

  custom_wave = (
    getattr(spec, "wave", None)
    if getattr(spec, "wave", None) is not None
    else getattr(spec.run_spec.sampling, "wave", None)
  )

  def _with_sample_order(bundle: Any, sample_key: Any) -> Any:  # noqa: ANN401
    if custom_wave is not None:
      return bundle
    return with_decoding_order(
      bundle,
      decoding_order_key(sample_key, spec.run_spec.sampling.decoding_order_seed),
      custom_order_fn,
      order_num_groups,
      fixed_context=spec.run_spec.sampling.fixed_position_context,
    )

  def _bundle_kwargs(structure_idx: Any) -> dict[str, Any]:  # noqa: ANN401
    # `bias` is read here, inside the traced closure, exactly where each inline copy read
    # it before this helper existed -- so the refactor does not move the spec access.
    # rung is a Python value, so the spec attribute is read only when rung is None.
    bias = trimmed_bias if rung is not None else spec.run_spec.sampling.bias
    if omit_aa_is_active(
      spec.run_spec.sampling.omit_aa,
      spec.run_spec.sampling.omit_aa_per_position,
    ):
      fixed_mask = per_structure["fixed_mask"]
      if fixed_mask is None:
        msg = "omit_aa requires fixed_mask"
        raise ValueError(msg)
      # With a rung selected, `bias` and `per_structure["fixed_mask"]` were both trimmed to
      # it above, so the penalty has to be built at the rung length -- the padded `seq_len`
      # would not broadcast against the trimmed mask row.
      bias = compile_omit_aa_bias(
        bias,
        fixed_mask_row=fixed_mask[structure_idx],
        omit_aa=spec.run_spec.sampling.omit_aa,
        omit_aa_per_position=spec.run_spec.sampling.omit_aa_per_position,
        seq_len=rung if rung is not None else seq_len,
      )
    wave = getattr(spec, "wave", None) or getattr(spec.run_spec.sampling, "wave", None)
    pssm_multi = float(
      getattr(spec, "pssm_multi", None)
      if getattr(spec, "pssm_multi", None) is not None
      else getattr(spec.run_spec.sampling, "pssm_multi", 0.0),
    )
    pssm_bias_flag = bool(
      getattr(spec, "pssm_bias_flag", False)
      or getattr(spec.run_spec.sampling, "pssm_bias_flag", False),
    )
    pssm_log_odds_flag = bool(
      getattr(spec, "pssm_log_odds_flag", False)
      or getattr(spec.run_spec.sampling, "pssm_log_odds_flag", False),
    )
    return _structure_bundle_kwargs(
      structure_idx,
      per_structure=per_structure,
      ligand_context=ligand_context,
      shared={
        "bias": jnp.asarray(bias, dtype=jnp.float32) if bias is not None else None,
        "state_weights": state_weights,
        "mode": "sample_ar",
        "inference": True,
        "wave": wave,
        "pssm_multi": pssm_multi,
        "pssm_bias_flag": pssm_bias_flag,
        "pssm_log_odds_flag": pssm_log_odds_flag,
      },
    )

  # 3. Compute deterministic sample keys
  sample_keys = compute_sample_keys(
    base_key,
    target_num_samples,
    chunk_sample_start=chunk_sample_start,
    grid_lineage_sample_start=grid_lineage["sample_start"] if grid_lineage is not None else None,
  )

  # 4. Dispatch — two paths based on whether encoding_fusion is wired (Python-level static check)
  # Check spec for unified driver flag (defaults to True since S5-D10; legacy path kept as fallback)
  _use_unified = spec.run_spec.plan.use_unified_driver

  if _use_unified and plan.stage_set.encoding_fusion is None:
    # -------------------------------------------------------------------------
    # Unified Path A: strategy-dispatched axis iteration using AxisDecision.strategy
    # Reads strategy from batch_plan.decision_for(axis_name) instead of batch_size ints.
    # -------------------------------------------------------------------------
    struct_decision = decision_for(batch_plan, AxisNames.N_STRUCTURES)
    noise_decision = decision_for(batch_plan, AxisNames.N_NOISES)
    temp_decision = decision_for(batch_plan, AxisNames.N_TEMPERATURES)
    sample_decision = decision_for(batch_plan, AxisNames.N_SAMPLES)

    def _unified_call_kernel(key_samples, structure_idx, noise_val, temp_val):
      bundle, config = build_inference_bundle(
        **_bundle_kwargs(structure_idx),
        backbone_noise=noise_val,
        temperature=temp_val,
      )

      encode_key = jax.random.fold_in(base_key, structure_idx)
      enc = plan.encode(bundle, encode_key, config)

      for _sink in plan.stage_set.encoder_sink:
        _sink(enc, jnp.int32(batch_idx), structure_idx, jnp.int32(0))

      def _run_one_sample(k):
        res = plan.decode(enc, _with_sample_order(bundle, k), k, config)
        return res.sequence, res.logits

      chunk_bs = _chunk_batch_size(sample_decision.strategy)
      if chunk_bs is not None:
        # Chunked sample axis: one cached executable across rows (aminx #282), not an eager
        # lax.map over a per-row closure.
        order_cfg = (
          custom_wave is not None,
          _order_seed_leaf(spec.run_spec.sampling.decoding_order_seed),
          custom_order_fn,
          order_num_groups,
          spec.run_spec.sampling.fixed_position_context,
        )
        return _chunked_sample_decode(
          plan.decode, enc, bundle, config, key_samples, order_cfg, batch_size=chunk_bs,
        )
      return _dispatch_axis(sample_decision.strategy, _run_one_sample, key_samples)

    def _unified_dispatch_structure(s_idx):
      def _dispatch_noise(n_val):
        def _dispatch_temp(t_val):
          return _unified_call_kernel(sample_keys, s_idx, n_val, t_val)

        return _dispatch_axis(temp_decision.strategy, _dispatch_temp, temperatures)

      return _dispatch_axis(noise_decision.strategy, _dispatch_noise, noises)

    sampled_sequences, sampled_logits = _dispatch_axis(
      struct_decision.strategy,
      _unified_dispatch_structure,
      jnp.arange(batch_size),
    )

  elif _use_unified and plan.stage_set.encoding_fusion is not None:
    # -------------------------------------------------------------------------
    # Unified Path B: strategy-dispatched encoding fusion + decoding
    # -------------------------------------------------------------------------
    struct_decision = decision_for(batch_plan, AxisNames.N_STRUCTURES)
    noise_decision = decision_for(batch_plan, AxisNames.N_NOISES)
    temp_decision = decision_for(batch_plan, AxisNames.N_TEMPERATURES)
    sample_decision = decision_for(batch_plan, AxisNames.N_SAMPLES)

    def _unified_call_structure_fused(structure_idx):
      structure_kwargs = _bundle_kwargs(structure_idx)

      def _build_bundle(noise_val, temperature_val=jnp.float32(1.0)):
        return build_inference_bundle(
          **structure_kwargs,
          backbone_noise=noise_val,
          temperature=temperature_val,
        )

      # Step 1: encode at each noise level using the noise axis strategy
      noise_indices = jnp.arange(len(spec.run_spec.sampling.backbone_noise), dtype=jnp.int32)

      def _encode_at_noise(noise_and_idx):
        noise_val, noise_idx = noise_and_idx
        bundle, config = _build_bundle(noise_val)
        encode_key = jax.random.fold_in(base_key, structure_idx)
        enc = plan.encode(bundle, encode_key, config)
        for _sink in plan.stage_set.encoder_sink:
          _sink(enc, jnp.int32(batch_idx), structure_idx, noise_idx)
        return enc

      stacked_enc = _dispatch_axis(
        noise_decision.strategy,
        _encode_at_noise,
        (noises, noise_indices),
      )

      # Step 2: fuse D encoded outputs → K
      fused_enc = plan.stage_set.encoding_fusion(stacked_enc)

      # Build decode bundle at noise=0 (fusion already handled noise variation)
      decode_bundle, _ = _build_bundle(jnp.float32(0.0))

      # Step 3: decode K times × temperatures × samples
      def _call_decode_one_enc(enc_k):
        def _dispatch_temp(temp_val):
          _, t_config = _build_bundle(jnp.float32(0.0), temperature_val=temp_val)

          def _run_one_sample(k):
            res = plan.decode(enc_k, _with_sample_order(decode_bundle, k), k, t_config)
            return res.sequence, res.logits

          return _dispatch_axis(sample_decision.strategy, _run_one_sample, sample_keys)

        return _dispatch_axis(temp_decision.strategy, _dispatch_temp, temperatures)

      # Map decode over K fused encodings (use chunked_map for this axis as it has no AxisDecision)
      stacked_sequences, stacked_logits = chunked_map(
        _call_decode_one_enc,
        fused_enc,
        batch_size=None,
      )

      # Apply decode fusion if specified (e.g. logit ensembling, best-of-K)
      if plan.stage_set.decoding_fusion is not None:
        from aminx.types.bundles import DecodeOutput

        stacked_out = DecodeOutput(sequences=stacked_sequences, logits=stacked_logits)
        fused_out = plan.stage_set.decoding_fusion(stacked_out)
        stacked_sequences, stacked_logits = fused_out.sequences, fused_out.logits

      return stacked_sequences, stacked_logits

    sampled_sequences, sampled_logits = _dispatch_axis(
      struct_decision.strategy,
      _unified_call_structure_fused,
      jnp.arange(batch_size),
    )

  elif plan.stage_set.encoding_fusion is None:
    # -------------------------------------------------------------------------
    # Path A: no fusion — standard encode-per-(structure, noise, temp) topology
    # -------------------------------------------------------------------------
    def _call_kernel(key_samples, structure_idx, noise_val, temp_val):
      bundle, config = build_inference_bundle(
        **_bundle_kwargs(structure_idx),
        backbone_noise=noise_val,
        temperature=temp_val,
      )

      encode_key = jax.random.fold_in(base_key, structure_idx)
      enc = plan.encode(bundle, encode_key, config)

      for _sink in plan.stage_set.encoder_sink:
        _sink(enc, jnp.int32(batch_idx), structure_idx, jnp.int32(0))

      def _run_one_sample(k):
        res = plan.decode(enc, _with_sample_order(bundle, k), k, config)
        return res.sequence, res.logits

      return chunked_map(_run_one_sample, key_samples, batch_size=samples_bs)

    def _dispatch_structure(s_idx):
      def _dispatch_noise(n_val):
        def _dispatch_temp(t_val):
          return _call_kernel(sample_keys, s_idx, n_val, t_val)

        return chunked_map(_dispatch_temp, temperatures, batch_size=temps_bs)

      return chunked_map(_dispatch_noise, noises, batch_size=noises_bs)

    # shape: (B, D, T, N, L) and (B, D, T, N, L, 21)
    sampled_sequences, sampled_logits = chunked_map(
      _dispatch_structure,
      jnp.arange(batch_size),
      batch_size=structures_bs,
    )

  else:
    # -------------------------------------------------------------------------
    # Path B: with fusion — encode D times per structure, fuse → K, decode K×T×N
    # -------------------------------------------------------------------------
    def _call_structure_fused(structure_idx):
      structure_kwargs = _bundle_kwargs(structure_idx)

      def _build_bundle(noise_val, temperature_val=jnp.float32(1.0)):
        return build_inference_bundle(
          **structure_kwargs,
          backbone_noise=noise_val,
          temperature=temperature_val,
        )

      # Step 1: encode at each noise level
      noise_indices = jnp.arange(len(spec.run_spec.sampling.backbone_noise), dtype=jnp.int32)

      def encode_at_noise(noise_and_idx: tuple[Any, Any]) -> Any:
        """Encode structure at specified backbone noise level.

        Parameters
        ----------
        noise_and_idx : tuple[Any, Any]
          Pair of (noise_value, noise_index).

        Returns
        -------
        Any
          Encoded latent features.
        """
        noise_val, noise_idx = noise_and_idx
        bundle, config = _build_bundle(noise_val)
        encode_key = jax.random.fold_in(base_key, structure_idx)
        enc = plan.encode(bundle, encode_key, config)
        for _sink in plan.stage_set.encoder_sink:
          _sink(enc, jnp.int32(batch_idx), structure_idx, noise_idx)
        return enc

      stacked_enc = chunked_map(encode_at_noise, (noises, noise_indices), batch_size=noises_bs)

      # Step 2: fuse D encoded outputs → K
      fused_enc = plan.stage_set.encoding_fusion(stacked_enc)

      # Build decode bundle at noise=0 (fusion already handled noise variation)
      decode_bundle, _ = _build_bundle(jnp.float32(0.0))

      # Step 3: decode K times, then over temps, then over samples
      def _call_decode_one_enc(enc_k):
        def _dispatch_temp(temp_val):
          _, t_config = _build_bundle(jnp.float32(0.0), temperature_val=temp_val)

          def _run_one_sample(k):
            res = plan.decode(enc_k, _with_sample_order(decode_bundle, k), k, t_config)
            return res.sequence, res.logits

          return chunked_map(_run_one_sample, sample_keys, batch_size=samples_bs)

        return chunked_map(_dispatch_temp, temperatures, batch_size=temps_bs)

      # Map decode over K fused encodings
      stacked_sequences, stacked_logits = chunked_map(
        _call_decode_one_enc,
        fused_enc,
        batch_size=None,
      )

      # Apply decode fusion if specified (e.g. logit ensembling, best-of-K)
      if plan.stage_set.decoding_fusion is not None:
        from aminx.types.bundles import DecodeOutput

        stacked_out = DecodeOutput(sequences=stacked_sequences, logits=stacked_logits)
        fused_out = plan.stage_set.decoding_fusion(stacked_out)
        stacked_sequences, stacked_logits = fused_out.sequences, fused_out.logits

      return stacked_sequences, stacked_logits

    # shape: (B, K, T, N, L) and (B, K, T, N, L, 21) [before decoding_fusion]
    sampled_sequences, sampled_logits = chunked_map(
      _call_structure_fused,
      jnp.arange(batch_size),
      batch_size=structures_bs,
    )

  # 6. Post-process (transpose to expected output shape: [batch, samples, noise, temp, seq_len])
  # current: [B, D, T, N, L] -> desired: [B, N, D, T, L]
  sampled_sequences = jnp.transpose(sampled_sequences, (0, 3, 1, 2, 4))
  sampled_logits = jnp.transpose(sampled_logits, (0, 3, 1, 2, 4, 5))

  pseudo_perplexity = None
  if rung is not None:
    # PPL on the trimmed arrays, then re-pad so every consumer sees the padded shape.
    if spec.run_spec.sampling.compute_pseudo_perplexity:
      pseudo_perplexity = compute_pseudo_perplexity(
        sampled_logits, sampled_sequences, mask_for_vmap,
      )
    sampled_sequences = repad_residue_axis(
      sampled_sequences, seq_len, -1, fill=_SEQUENCE_PAD_TOKEN,
    )
    sampled_logits = repad_residue_axis(sampled_logits, seq_len, -2)

  # 7. io_callback emission — stage tensors to active sink (if any)
  _effective_chunk_start = chunk_sample_start if chunk_sample_start is not None else 0

  jax.experimental.io_callback(
    _dispatch_sampling_tensor_batch_io,
    None,
    jnp.int32(batch_idx),
    jnp.int32(structure_batch_count),
    jnp.int32(_effective_chunk_start),
    jnp.int32(target_num_samples),
    sampled_sequences,
    sampled_logits,
    ordered=False,
  )

  if emit_structure_batch_io:
    jax.experimental.io_callback(
      _noop_sampling_structure_batch_io,
      None,
      jnp.int32(batch_idx),
      jnp.int32(structure_batch_count),
      ordered=False,
    )

  # 8. IO & Metadata. Unbucketed runs compute PPL here, on the padded arrays, as before.
  if rung is None and spec.run_spec.sampling.compute_pseudo_perplexity:
    mask = batched_ensemble.mask
    if mask is None:
      mask = jnp.ones(batched_ensemble.coordinates.shape[:2], dtype=jnp.float32)
    pseudo_perplexity = compute_pseudo_perplexity(sampled_logits, sampled_sequences, mask)

  return sampled_sequences, sampled_logits, pseudo_perplexity
