"""Host-side factory for constructing InferenceBundle and associated configs."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from aminx.inference.schedule_selector import (
  DecodingSchedule,
  build_wave_schedule,
  schedule_consumes_key,
  schedule_key_policy,
  wave_schedule_from_neighbors,
)
from aminx.tiling.bucketing import BucketingConfig, select_bucket
from aminx.tiling.pad import pad_bundle
from aminx.types.bundles import (
  ConditioningBundle,
  GeometryBundle,
  InferenceBundle,
  LigandBundle,
  PackerBundle,
  WaveScheduleBundle,
)
from aminx.types.configs import InferenceConfig
from aminx.utils.autoregression import (
  full_context_ar_mask,
  generate_ar_mask,
  generate_wave_ar_mask,
)
from aminx.utils.decoding_order import DecodingOrderFn, random_design_order

if TYPE_CHECKING:
  from jax.typing import DTypeLike


class ConditioningLengthError(ValueError):
  """Base: user-supplied conditioning array length disagrees with chain geometry.

  F004 (task_id `260826_aminx-invariant-audit`): conditioning tensors are
  consumed jointly with the padded-chain geometry; mismatches raise here at
  the bundle boundary naming both lengths -- never broadcast or truncated.
  """


class BiasLengthError(ConditioningLengthError):
  """Raised when a user-supplied per-position bias length disagrees with the chain geometry."""


class StatePositionMapLengthError(ConditioningLengthError):
  """Raised when a user-supplied state_position_map width disagrees with the chain geometry.

  ``_realign_states_to_reference`` documents its map as shape ``(S, L)`` -- the
  same L axis as the logits it gathers. A map whose reference-frame width
  differs from the bundle's padded chain length silently desynchronizes every
  jointly-consumed tensor downstream (bias, tie_group_map, fixed_mask); it
  raises here instead.
  """


def _scale_packer_bundle(packer: PackerBundle, num_states: int) -> PackerBundle:
  """Scale packer bundle to S-state conformation dimension by prepending and broadcasting S axis.

  If packer.sequence.ndim == 1 and num_states > 1, prepend and broadcast an S axis to all its JAX arrays
  to scale them to the conformation state dimension.
  """
  if packer.sequence.ndim == 1 and num_states > 1:
    def _broadcast(x: object) -> object:
      if isinstance(x, jax.Array) and x.ndim > 0:
        return jnp.broadcast_to(x[None, ...], (num_states, *x.shape))
      return x
    return jax.tree.map(_broadcast, packer)
  return packer


def with_neighbor_coloring(
  bundle: InferenceBundle,
  neighbor_indices: jax.Array,
) -> InferenceBundle:
  """Return ``bundle`` with a chromatic schedule over the encoder's neighbours (host-side).

  Use it when the neighbours cannot be known from the coordinates, as under backbone noise:
  encode, call this with ``enc.neighbor_indices``, then decode that same encoding.
  """
  cond = bundle.conditioning
  tie = cond.tie_group_map[0]
  wave = wave_schedule_from_neighbors(neighbor_indices, tie, bundle.geometry.mask)
  mask = generate_wave_ar_mask(wave, tie, dtype=cond.ar_mask.dtype)
  mask = jnp.broadcast_to(mask[None, ...], cond.ar_mask.shape)
  return eqx.tree_at(lambda b: (b.wave, b.conditioning.ar_mask), bundle, (wave, mask))


def build_inference_bundle(
  coords: jax.Array,  # (L, 4, 3) or (S, L, 4, 3)
  mask: jax.Array,  # (L,) or (S, L)
  residue_index: jax.Array,
  chain_index: jax.Array,
  *,
  backbone_noise: float | jax.Array = 0.0,
  backbone_noise_mode: str = "direct",
  sequence: jax.Array | None = None,
  ar_mask: jax.Array | None = None,
  bias: jax.Array | None = None,
  fixed_mask: jax.Array | None = None,
  fixed_tokens: jax.Array | None = None,
  tie_group_map: jax.Array | None = None,
  tie_weights: jax.Array | None = None,
  state_position_map: jax.Array | None = None,
  state_weights: jax.Array | None = None,
  state_lengths: jax.Array | None = None,
  ligand_coords: jax.Array | None = None,
  ligand_atom_types: jax.Array | None = None,
  ligand_mask: jax.Array | None = None,
  structure_mapping: jax.Array | None = None,
  physics_features: jax.Array | None = None,
  atom_37: jax.Array | None = None,
  atom_37_mask: jax.Array | None = None,
  chain_mask: jax.Array | None = None,
  packer: PackerBundle | None = None,
  temperature: float = 1.0,
  mode: str = "score_conditional",
  inference: bool = True,
  bucket_config: BucketingConfig | None = None,
  schedule: DecodingSchedule = "fixed_n_to_c",
  schedule_key: jax.Array | None = None,
  schedule_k_neighbors: int = 48,
  wave: WaveScheduleBundle | None = None,
  ar_mask_dtype: DTypeLike = jnp.int8,
  pssm_coef: jax.Array | None = None,
  pssm_bias: jax.Array | None = None,
  pssm_log_odds_mask: jax.Array | None = None,
  pssm_multi: float = 0.0,
  pssm_bias_flag: bool = False,
  pssm_log_odds_flag: bool = False,
) -> tuple[InferenceBundle, InferenceConfig]:
  """Single entry point for bundle construction from raw arrays.

  `schedule` selects the decoding-wave schedule (W0.3; see
  `aminx.inference.schedule_selector`): `fixed_n_to_c` (default, matches the
  prior hardcoded sequential behavior byte-for-byte), `random_ar`,
  `frozen_random_sigma`, `chromatic`, or `improper_coloring`. The resulting
  `WaveScheduleBundle` is always built from the *same* resolved `tie_group_map`
  used for `ConditioningBundle`, so the two are never inconsistent. When
  `ar_mask` is not explicitly supplied and `mode != "score_conditional"`, the
  autoregressive visibility mask is derived from this schedule via
  `generate_wave_ar_mask` (positions in earlier waves are visible; positions in
  the same wave but different tie groups are not).

  `ar_mask_dtype` is the dtype of the returned ``ConditioningBundle.ar_mask`` (default
  ``int8``). Only the export wrappers override it (``float32``, so the exported graph carries
  no integer mask ops). A caller-supplied `ar_mask` is read as "nonzero == visible".

  `wave` overrides `schedule` entirely with a caller-supplied `WaveScheduleBundle`
  (e.g. a custom decoding order built via `WaveScheduleBundle.from_tie_groups`
  for an experiment-specific counterfactual schedule). Like the four non-default
  `schedule` arms, this is HOST-SIDE ONLY if `wave` itself was built with
  host-only constructors -- jit/vmap-safety depends on how `wave` was built, not
  on this parameter. Its `group_ids` must live in `tie_group_map`'s id space
  (true for `from_tie_groups`/`from_colors`-built bundles; NOT true for
  `WaveScheduleBundle.empty()`, which ignores ties by design).
  """
  # 1. Resolve shapes
  if coords.ndim == 3:
    coords = coords[None, ...]
    mask = mask[None, ...]
    residue_index = residue_index[None, ...]
    chain_index = chain_index[None, ...]
    if structure_mapping is not None:
      structure_mapping = structure_mapping[None, ...]
    if ligand_coords is not None:
      ligand_coords = ligand_coords[None, ...]
      ligand_atom_types = ligand_atom_types[None, ...]
      ligand_mask = ligand_mask[None, ...]
    if physics_features is not None and physics_features.ndim == 2:
      physics_features = physics_features[None, ...]
    if atom_37 is not None and atom_37.ndim == 3:
      atom_37 = atom_37[None, ...]
    if atom_37_mask is not None and atom_37_mask.ndim == 2:
      atom_37_mask = atom_37_mask[None, ...]
    if chain_mask is not None and chain_mask.ndim == 1:
      chain_mask = chain_mask[None, ...]

  # After normalization, all arrays must be 4D (or 2D for mask/indices when already batched)
  # Coords: always (S, L, 4, 3)
  # Mask/residue_index/chain_index: always (S, L) after normalization
  # chain_mask: always (S, L) after normalization if provided
  assert coords.ndim == 4, f"Expected coords.ndim == 4 after normalization, got {coords.ndim}"
  assert mask.ndim == 2, f"Expected mask.ndim == 2 after normalization, got {mask.ndim}"
  assert residue_index.ndim == 2, (
    f"Expected residue_index.ndim == 2 after normalization, got {residue_index.ndim}"
  )
  assert chain_index.ndim == 2, (
    f"Expected chain_index.ndim == 2 after normalization, got {chain_index.ndim}"
  )

  if coords.shape[2] < 4:
    # Refuse at the boundary rather than let the featuriser's indexing clamp silently (aminx #2152).
    msg = (
      f"coords must have at least 4 atoms per residue (N, CA, C, O); got atom axis of size "
      f"{coords.shape[2]} in shape {coords.shape}"
    )
    raise ValueError(msg)

  num_states, seq_len = coords.shape[0], coords.shape[1]

  # 2. Geometry
  geo = GeometryBundle(
    coords=coords,
    mask=mask,
    residue_index=residue_index,
    chain_index=chain_index,
    n_states=num_states,
    n_canonical=seq_len,
    n_flat=seq_len,
    structure_mapping=structure_mapping,
    physics_features=physics_features,
    atom_37=atom_37,
    atom_37_mask=atom_37_mask,
    chain_mask=chain_mask,
  )

  # 3. Conditioning
  if state_weights is None:
    state_weights = jnp.ones(num_states) / num_states

  if tie_group_map is None:
    tie_group_map = jnp.broadcast_to(jnp.arange(seq_len)[None, :], (num_states, seq_len))
  elif tie_group_map.ndim == 1:
    tie_group_map = jnp.broadcast_to(tie_group_map[None, :], (num_states, seq_len))

  if state_position_map is None:
    # Identity: reference position i == state s's own native index i (today's
    # naive, pre-fix behavior). Populate via
    # aminx.utils.align.build_state_position_map when states have genuinely
    # different native lengths/numbering.
    state_position_map = jnp.broadcast_to(jnp.arange(seq_len)[None, :], (num_states, seq_len))
  elif state_position_map is not None:
    if state_position_map.ndim == 1:
      state_position_map = jnp.broadcast_to(state_position_map[None, :], (num_states, seq_len))
    if state_position_map.shape[-1] != seq_len:
      # F004: a reference-frame width different from the padded chain length
      # would desynchronize every tensor consumed jointly with the realigned
      # logits (bias, tie groups, fixed masks). Loud at the boundary instead.
      raise StatePositionMapLengthError(
        f"user-supplied state_position_map has reference-frame width "
        f"{state_position_map.shape[-1]} but the chain geometry has length "
        f"{seq_len}. The map is documented as shape (S, L) against the same L "
        f"axis as the bundle; recompute it for max_length={seq_len}.",
      )

  # 2b. Wave schedule (W0.3).
  #
  # IMPORTANT (jit/vmap safety): `schedule="fixed_n_to_c"` (the default) stays
  # on `WaveScheduleBundle.empty(seq_len)` -- a pure, shape-only construction
  # with no data-dependent Python control flow -- because `build_inference_bundle`
  # is called from inside jit/vmap-traced contexts today (host/kernel_dispatch.py's
  # unified driver, sampling/sample.py's make_sample_sequences). The other four
  # arms (`build_wave_schedule` / `WaveScheduleBundle.from_tie_groups` /
  # `.from_colors` / the coloring adjacency builder) use `.tolist()`/Python
  # loops/sets and are HOST-SIDE ONLY -- only request them when calling
  # `build_inference_bundle` outside any jax.jit/vmap trace.
  wave_explicitly_supplied = wave is not None
  if wave is not None:
    pass
  elif schedule == "fixed_n_to_c":
    wave = WaveScheduleBundle.empty(seq_len)
  else:
    # A missing key for a key-consuming arm is an ERROR, not a default.
    #
    # This used to be `schedule_key if schedule_key is not None else jax.random.PRNGKey(0)`.
    # Since no caller ever passed `schedule_key`, every randomized schedule in the package
    # was built from that one constant -- which made `random_ar` and `frozen_random_sigma`
    # produce byte-identical schedules, silently collapsing the two arms whose difference is
    # the entire measurement. Inventing a key is exactly the kind of helpful default that
    # turns a wiring bug into a research null, so it now fails loudly instead. See
    # `SCHEDULE_KEY_POLICY` in aminx.inference.schedule_selector for the per-arm discipline.
    if schedule_key is None and schedule_consumes_key(schedule):
      policy = schedule_key_policy(schedule)
      msg = (
        f"schedule={schedule!r} consumes a PRNG key (policy={policy!r}) but schedule_key is "
        f"None. Refusing to substitute a constant key: that would make this arm "
        f"indistinguishable from 'frozen_random_sigma' and silently invalidate any "
        f"schedule-variance comparison. Pass schedule_key explicitly. For policy="
        f"'per_sample' arms, prefer building the sample-axis-stacked schedule host-side "
        f"with aminx.inference.schedule_selector.build_wave_schedule_per_sample and "
        f"passing it as `wave`, since this builder cannot vary the key under vmap."
      )
      raise ValueError(msg)
    resolved_schedule_key = schedule_key
    if schedule in ("chromatic", "improper_coloring"):
      if not np.array_equal(
        np.asarray(state_position_map),
        np.broadcast_to(np.arange(coords.shape[1]), coords.shape[:2]),
      ):
        msg = (
          f"schedule={schedule!r} needs every state in one numbering: a non-identity "
          "state_position_map is not supported by the coloring schedules."
        )
        raise ValueError(msg)
      lig_coords_flat = (
        ligand_coords.reshape(num_states, -1, 3) if ligand_coords is not None else None
      )
      lig_mask_flat = ligand_mask.reshape(num_states, -1) if ligand_mask is not None else None
      wave = build_wave_schedule(
        schedule,
        key=resolved_schedule_key,
        tie_group_map=tie_group_map[0],
        coords=coords,
        mask=mask,
        k_neighbors=schedule_k_neighbors,
        structure_mapping=structure_mapping,
        ligand_coords=lig_coords_flat,
        ligand_mask=lig_mask_flat,
      )
    else:
      wave = build_wave_schedule(schedule, key=resolved_schedule_key, tie_group_map=tie_group_map[0])

  if ar_mask is None:
    if mode == "score_conditional":
      # Default to full context minus self. Use the shared builder rather than an inline
      # `1.0 - jnp.eye`: this construct is the one the codebase has repeatedly got wrong
      # (see full_context_ar_mask's docstring for the running list), and a second inline
      # copy is how the definitions drift apart.
      ar_mask = full_context_ar_mask(seq_len, dtype=ar_mask_dtype)
      ar_mask = jnp.broadcast_to(ar_mask[None, ...], (num_states, seq_len, seq_len))
    elif schedule == "fixed_n_to_c" and not wave_explicitly_supplied:
      # generate_ar_mask is pure-jnp (jit/vmap-safe) and tie-group-aware via
      # tie_group_map directly -- unlike `wave` (which stays untied/empty()
      # for jit-safety above), this is correct for tied positions: positions
      # sharing a tie group always see each other regardless of order.
      ar_mask_2d = generate_ar_mask(
        order=jnp.arange(seq_len, dtype=jnp.int32), tie_group_map=tie_group_map[0], dtype=ar_mask_dtype,
      )
      ar_mask = jnp.broadcast_to(ar_mask_2d[None, ...], (num_states, seq_len, seq_len))
    else:
      # wave was either built host-side above (from_tie_groups/from_colors) or
      # explicitly supplied by the caller -- both live in tie_group_map's id
      # space, so generate_wave_ar_mask is correct here (unlike for the
      # empty()-schedule branch above).
      ar_mask_2d = generate_wave_ar_mask(wave, tie_group_map[0], dtype=ar_mask_dtype)
      ar_mask = jnp.broadcast_to(ar_mask_2d[None, ...], (num_states, seq_len, seq_len))
  elif ar_mask.ndim == 2:
    ar_mask = jnp.broadcast_to(ar_mask[None, ...], (num_states, seq_len, seq_len))
  if ar_mask.dtype != ar_mask_dtype:
    # Normalise so every bundle this builder returns carries ``ar_mask_dtype`` (int8 by default,
    # the ConditioningBundle contract). A caller-supplied mask is read as "nonzero == visible",
    # so a soft or out-of-range value is never silently truncated or wrapped to 0.
    ar_mask = (ar_mask != 0).astype(ar_mask_dtype)

  # Handle sequence: can be token indices or already one-hot
  if sequence is not None:
    if sequence.ndim == 1:
      # Token indices: convert to one-hot
      sequence_oh = jax.nn.one_hot(sequence, 21)
    elif sequence.ndim == 2 and sequence.shape[1] == 21:
      # Already one-hot
      sequence_oh = sequence
    else:
      raise ValueError(
        f"sequence must be shape (L,) for tokens or (L, 21) for one-hot, got {sequence.shape}",
      )
  else:
    sequence_oh = jnp.zeros((seq_len, 21))

  # F004 (task_id `260826_aminx-invariant-audit`): a USER-supplied bias carries the
  # user's contract and must match the chain geometry (``sequence_oh`` /
  # ``fixed_mask`` source, length ``seq_len``) exactly. Mismatches raise here,
  # naming both lengths -- never broadcast, never truncated. The synthesized
  # default below carries the library's contract and is keyed to the same
  # ``seq_len`` geometry source.
  if bias is not None:
    bias_len = bias.shape[0]
    if bias_len != seq_len:
      raise BiasLengthError(
        f"user-supplied bias has length {bias_len} along its leading axis but the "
        f"chain geometry (sequence_oh/fixed_mask source) has length {seq_len}. "
        f"Bias is consumed jointly with that geometry; supply a bias of shape "
        f"({seq_len},) or ({seq_len}, 21). No broadcast or truncation is applied.",
      )

  if pssm_coef is not None and pssm_coef.shape[0] != seq_len:
    raise ValueError(f"pssm_coef length {pssm_coef.shape[0]} != seq_len {seq_len}")
  if pssm_bias is not None and pssm_bias.shape[0] != seq_len:
    raise ValueError(f"pssm_bias length {pssm_bias.shape[0]} != seq_len {seq_len}")
  if pssm_log_odds_mask is not None and pssm_log_odds_mask.shape[0] != seq_len:
    raise ValueError(f"pssm_log_odds_mask length {pssm_log_odds_mask.shape[0]} != seq_len {seq_len}")
  if pssm_bias_flag:
    if pssm_coef is None:
      pssm_coef = jnp.zeros(seq_len)
    if pssm_bias is None:
      pssm_bias = jnp.zeros((seq_len, 21))
  if pssm_log_odds_flag and pssm_log_odds_mask is None:
    pssm_log_odds_mask = jnp.ones((seq_len, 21))

  if tie_weights is not None:
    tie_weights = jnp.asarray(tie_weights, dtype=jnp.float32)
    if tie_weights.shape != (seq_len,):
      msg = f"tie_weights has shape {tie_weights.shape}; expected ({seq_len},)"
      raise ValueError(msg)

  if state_lengths is not None:
    state_lengths = jnp.asarray(state_lengths, dtype=jnp.int32)
    if state_lengths.shape != (num_states,):
      msg = f"state_lengths has shape {state_lengths.shape}; expected ({num_states},)"
      raise ValueError(msg)

  cond = ConditioningBundle(
    state_lengths=state_lengths,
    tie_weights=tie_weights,
    fixed_mask=fixed_mask if fixed_mask is not None else jnp.zeros(seq_len),
    fixed_tokens=fixed_tokens if fixed_tokens is not None else jnp.zeros(seq_len, dtype=jnp.int32),
    bias=bias if bias is not None else jnp.zeros((seq_len, 21)),
    tie_group_map=tie_group_map,
    state_position_map=state_position_map,
    state_weights=state_weights,
    sequence_oh=sequence_oh,
    ar_mask=ar_mask,
    temperature=jnp.array(temperature),
    pssm_coef=pssm_coef,
    pssm_bias=pssm_bias,
    pssm_log_odds_mask=pssm_log_odds_mask,
    pssm_multi=jnp.array(pssm_multi),
    pssm_bias_flag=bool(pssm_bias_flag),
    pssm_log_odds_flag=bool(pssm_log_odds_flag),
  )

  # 4. Ligand
  lig = LigandBundle(
    ligand_coords=ligand_coords if ligand_coords is not None else jnp.zeros((num_states, 0, 4, 3)),
    ligand_atom_types=ligand_atom_types
    if ligand_atom_types is not None
    else jnp.zeros((num_states, 0, 4), dtype=jnp.int32),
    ligand_mask=ligand_mask if ligand_mask is not None else jnp.zeros((num_states, 0, 4)),
  )

  # 5. Assemble Bundle
  if packer is not None:
    packer = _scale_packer_bundle(packer, num_states)

  bundle = InferenceBundle(
    geometry=geo,
    conditioning=cond,
    ligand=lig,
    wave=wave,
    packer=packer,
    backbone_noise=jnp.array(backbone_noise),
  )

  # 5b. Pad to bucket ceiling if requested (fixes per-seq-len XLA recompilation)
  if bucket_config is not None:
    target_length = select_bucket(seq_len, bucket_config)
    bundle = pad_bundle(bundle, target_length)

  # 6. Config
  config = InferenceConfig(
    mode=mode,
    backbone_noise_mode=backbone_noise_mode,
    inference=inference,
  )

  return bundle, config


#: Folded into a per-sample decode key to derive that sample's decoding-order key, so the
#: order draw never consumes the key stream the decode itself uses.
DECODING_ORDER_KEY_SALT = 0x0DEC0DE


FIXED_CONTEXT_MODES = ("random_order", "canonical_order", "mutual_context")


def decoding_order_key(sample_key: jax.Array, order_seed: int | None = None) -> jax.Array:
  """The key a sample's random decoding order is drawn from (derived, not split).

  By default the order key is derived from the sample key, so it differs between rows (in grid
  mode the base sample key folds in ``_grid_job_seed_hash`` — keyed on ``grid_v1`` job/strategy
  lineage or ``seed_scope_v1`` ``seed_scope_key`` when set — rather than the row's manifest hash)
  and between samples. That makes the order a
  nuisance variable that two rows can never share: the logits of an autoregressive MPNN at a
  position depend on the order of the *other* positions even when all of them are fixed,
  because each neighbour's hidden state is conditioned on its own predecessors only.

  When ``order_seed`` is given the key is drawn from that seed alone, ignoring ``sample_key``:
  every sample of every row carrying the same ``order_seed`` decodes in the same order. That is
  the pairing control for comparing arms (single vs fused, or fused at different ``k``): run
  the arms at the same ``order_seed``, and K different seeds give K matched replicates.

  Cost: with a seed all samples of a row share ONE order, so draws are conditional on that
  order instead of marginalised over orders. Use it for paired comparisons, not as a
  production default.

  Args:
    sample_key: The per-sample decode key.
    order_seed: ``None`` (default) keeps the key derived from ``sample_key``. An int draws the
      key from the seed only.
  """
  if order_seed is None:
    return jax.random.fold_in(sample_key, DECODING_ORDER_KEY_SALT)
  return jax.random.fold_in(jax.random.PRNGKey(order_seed), DECODING_ORDER_KEY_SALT)


def with_decoding_order(
  bundle: InferenceBundle,
  key: jax.Array,
  decoding_order_fn: DecodingOrderFn | None = None,
  num_groups: int | None = None,
  fixed_context: str = "random_order",
) -> InferenceBundle:
  """Set a bundle's wave schedule AND ar_mask from one freshly drawn decoding order.

  This is the default for every sampling path: without it a ``sample_ar`` bundle decodes in
  the fixed N->C order of ``schedule="fixed_n_to_c"``. The wave and the mask are both
  derived from the same order, so they cannot disagree (debt #1982). jit/vmap-safe.

  Args:
    bundle: A ``sample_ar`` bundle (its tie map, fixed mask and mask shape are used).
    key: Key for the order draw -- see :func:`decoding_order_key`.
    decoding_order_fn: ``None`` draws :func:`aminx.utils.decoding_order.random_design_order`
      (fixed positions first, then a uniform random order of tie groups). A callable with
      the ``DecodingOrderFn`` signature overrides it; it receives the tie map only when
      ``num_groups`` is given, as ``random_decoding_order`` requires.
    num_groups: Number of tie groups, forwarded to ``decoding_order_fn``.
    fixed_context: How positions whose token is fixed are conditioned on EACH OTHER. In an
      autoregressive MPNN a position's logits depend on the order of the other positions even
      when every one of them is fixed, because each neighbour's hidden state is conditioned on
      its own predecessors only. ``"random_order"`` (default; the reference ProteinMPNN /
      LigandMPNN behaviour) decodes the fixed block in a random order, so that order is a
      nuisance variable. ``"canonical_order"`` decodes it in position order: a valid causal
      order, in-distribution, deterministic given the fixed set. ``"mutual_context"`` makes
      every fixed position see every other fixed position (a non-causal block that no
      training mask produced, so it is out of distribution) and removes the order dependence
      entirely. Only ``decoding_order_fn=None`` is supported for the last two. Because the mask
      then disagrees with the sequential wave schedule, the incremental decoder's exactness
      check fails and ``incremental="auto"`` silently falls back to full recompute (correct,
      slower); ``incremental="force"`` is NOT supported with ``mutual_context``.

  Returns:
    The bundle with ``wave`` and ``conditioning.ar_mask`` replaced.
  """
  if fixed_context not in FIXED_CONTEXT_MODES:
    msg = f"fixed_context must be one of {FIXED_CONTEXT_MODES}, got {fixed_context!r}"
    raise ValueError(msg)
  if fixed_context != "random_order" and decoding_order_fn is not None:
    msg = f"fixed_context={fixed_context!r} requires the default decoding order (decoding_order_fn=None)"
    raise ValueError(msg)
  cond = bundle.conditioning
  tie = cond.tie_group_map[0]
  seq_len = tie.shape[0]
  if decoding_order_fn is None:
    fixed = cond.fixed_mask[0] if cond.fixed_mask.ndim == 2 else cond.fixed_mask
    order = random_design_order(key, tie, fixed, "index" if fixed_context == "canonical_order" else "random")
  else:
    order, _ = decoding_order_fn(key, seq_len, tie if num_groups is not None else None, num_groups)
  wave = WaveScheduleBundle.from_decoding_order(jnp.asarray(order), tie)
  mask = generate_wave_ar_mask(wave, tie, dtype=cond.ar_mask.dtype)
  if fixed_context != "mutual_context":
    # The mask is this wave's own mask, so the incremental decoder's wave/mask consistency
    # precondition holds by construction. Recording it statically keeps `incremental="auto"`
    # from recomputing it from per-sample (batched) arrays, which turned its `lax.cond` into a
    # select that ran the full recompute too (aminx #272). mutual_context edits the mask below.
    wave = dataclasses.replace(wave, mask_consistent=True)
  if fixed_context == "mutual_context":
    # Position-level, not group-level: a fixed position's token is pre-written into the decode
    # carry, whereas a non-fixed member of a partly fixed tie group is undrawn until its wave runs.
    fixed_pos = (cond.fixed_mask[0] if cond.fixed_mask.ndim == 2 else cond.fixed_mask) > 0.5
    fixed_block = fixed_pos[:, None] & fixed_pos[None, :] & ~jnp.eye(seq_len, dtype=bool)
    mask = jnp.maximum(mask, fixed_block.astype(mask.dtype))
  mask = jnp.broadcast_to(mask[None, ...], cond.ar_mask.shape)
  return eqx.tree_at(lambda b: (b.wave, b.conditioning.ar_mask), bundle, (wave, mask))
