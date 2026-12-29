"""AutoregressiveDecode mode class (Task 9).

Autoregressive sampling kernel that iterates through a wave schedule (sequence of
tied position groups), carrying the evolving sequence through the waves via a
ScanIterator. The wave-axis carry is reified as a CarryShape metadata struct
(Risk D-10 mitigation).

After the wave scan completes, a post-hoc scatter scan maps per-wave logits back
to per-position logits (Risk D-11 mitigation) — this stays outside the iterator.

Key invariants:
- The wave_iterator field is always xtrax.tiling.JaxScanIterator (structural
  invariant; no user-facing W-axis strategy knob per Risk D-3).
- The state_iterator is injected at factory time, controlling S-axis parallelism.
- CarryShape is metadata-only; the actual init-array is materialized inside
  __call__ from the metadata.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import equinox as eqx
import jax
import jax.lax
import jax.numpy as jnp
import numpy as np
from jaxtyping import PRNGKeyArray
from xtrax.tiling import CarryShape, MapIterator, ScanIterator

from aminx.inference.decode._kernel import (
  _ar_mask_to_states,
  _decode_one_step,
  _fuse_states,
  _present_states,
  _project_logits,
  _realign_states_to_reference,
  _sequence_to_states,
)
from aminx.inference.sample_autoregressive import SampleResult
from aminx.types.bundles import EncoderOutput, InferenceBundle
from aminx.types.configs import InferenceConfig
from aminx.types.stages import StageSet
from aminx.utils.sampling_support import exclude_x_logits
from aminx.utils.ties import last_member, tie_weighted_mean

if TYPE_CHECKING:
  from aminx.types.bundles import ConditioningBundle, WaveScheduleBundle

logger = logging.getLogger(__name__)

try:  # xtrax.intent is experimental and absent from xtrax <= 0.4.1b3.
  from xtrax.intent import loop as _intent_loop
except ImportError:
  _intent_loop = None

#: Sentinel token for a position that has not been drawn yet.
#:
#: Deliberately NOT 0. ``MPNN_ALPHABET`` is ``"ACDEFGHIKLMNPQRSTVWYX"``, so index 0 is
#: alanine and index 20 is the unknown token X -- neither expresses "no draw yet".
#: ``jax.nn.one_hot(-1, 21)`` is the all-zero vector, so a -1 slot contributes no sequence
#: signal to the decoder, exactly as the reference does with ``h_S = torch.zeros_like(h_V)``.
#: jax2onnx's OneHot does not: index -1 lands on class 20. ``_one_hot_tokens`` keeps the
#: zero vector for every out-of-range index so the exported graph matches JAX.
#: Using a distinct negative value also makes "undrawn" recoverable from a stored
#: mid-decode sequence, which index 0 could not express.
#:
#: Any position still holding this value after a completed decode was never scheduled.
UNDRAWN_TOKEN = -1
#: Token written over the whole result when a check fails under
#: ``failed_check="mark_output_caller_must_check"``. Fits in int8, and is neither a residue nor
#: ``UNDRAWN_TOKEN``.
INVALID_TOKEN = -128
_FailedCheck = Literal["raise", "mark_output_caller_must_check"]
_WAVE_REFUSAL = (
  "A wave of this schedule holds model neighbours, or state_position_map renumbers or drops a "
  "residue. Build the schedule with at least the model's k_neighbors, or "
  "decode one tie group per wave."
)
_FORCE_REFUSAL = (
  'incremental="force" needs a state_position_map that neither renumbers nor drops a '
  'residue; use incremental="auto" or "off".'
)

_N_TOKENS = 21


def _max_tie_group_size(tie_group_map: object) -> int | None:
  """Compute the concrete maximum tie-group size on host, or ``None`` if unavailable.

  Safe to call on host arrays, Python sequences, ``None``, mocks, or JAX tracers
  (returns ``None`` for tracers without converting or branching on traced values).
  Uses the state-0 convention for 2D ``(S, L)`` maps and filters negative entries before
  calling ``np.bincount`` (avoiding ``ValueError``), while ``AutoregressiveDecode`` itself
  requires ``0 <= tie_group_map < L`` for incremental decoding and falls back to
  ``run_full()`` otherwise.
  """
  if tie_group_map is None or isinstance(tie_group_map, jax.core.Tracer):
    return None
  arr = np.asarray(tie_group_map)
  if arr.ndim == 0 or arr.size == 0 or not np.issubdtype(arr.dtype, np.integer):
    return None
  tie = (arr[0] if arr.ndim >= 2 else arr).reshape(-1)
  nonneg = tie[tie >= 0]
  if nonneg.size == 0:
    return None
  return int(np.max(np.bincount(nonneg)))


def _is_identity_state_position_map(state_position_map: object) -> bool | None:
  """Return whether a concrete host ``state_position_map`` is the identity frame.

  Returns ``None`` when ``state_position_map`` is ``None``, a JAX tracer, or not a
  non-empty integer array (so callers never branch on a tracer inside JIT).
  """
  if state_position_map is None or isinstance(state_position_map, jax.core.Tracer):
    return None
  arr = np.asarray(state_position_map)
  if arr.ndim == 0 or arr.size == 0 or not np.issubdtype(arr.dtype, np.integer):
    return None
  if arr.ndim == 1:
    return bool(np.array_equal(arr, np.arange(arr.shape[0], dtype=arr.dtype)))
  if arr.ndim == 2:
    expected = np.arange(arr.shape[1], dtype=arr.dtype)[None, :]
    return bool(np.all(arr == expected))
  return False


def _keeps_every_residue_in_place(
  state_position_map: jnp.ndarray,
  mask: jnp.ndarray,
) -> jnp.ndarray:
  """Whether no state is renumbered: each ``(S, L)`` entry is its own index, or -1 on padding.

  ``-1`` is accepted only where the state's own slot of that index holds no residue
  (``mask`` 0), so every residue a state has keeps its index.
  """
  index = jnp.arange(state_position_map.shape[-1])[None, :]
  padding = (state_position_map == -1) & (mask <= 0.5)
  return jnp.all((state_position_map == index) | padding)


def _log_incremental_fallback_hints(
  *,
  state_position_map: object = None,
  max_tie_group_size: int | None = None,
  max_positions_per_wave: int | None = None,
  slab_capacity: int | None = None,
  caller: str = "AutoregressiveDecode",
) -> None:
  """Emit host-only debug logs when incremental AR decode will fall back to ``run_full()``.

  Never branches on or converts JAX tracers; safe to invoke from both pure host wiring
  (``make_inference_plan``, ``sample_multistate_poe_bead``) and eager decode calls.
  """
  if not logger.isEnabledFor(logging.DEBUG):
    return
  is_identity = _is_identity_state_position_map(state_position_map)
  if is_identity is False:
    logger.debug(
      "%s: non-identity/gapped state_position_map detected; incremental AR decode "
      "requires an identity reference frame (Option A) and will fall back to O(L^2) "
      "full recompute (run_full).",
      caller,
    )
  effective_slab = slab_capacity if slab_capacity is not None else max_positions_per_wave
  if (
    max_tie_group_size is not None
    and max_tie_group_size > 1
    and (effective_slab is None or effective_slab < max_tie_group_size)
  ):
    logger.debug(
      "%s: tie_group_map max group size (%d) exceeds incremental slab capacity (%s); "
      "incremental AR decode will fall back to O(L^2) full recompute (run_full). "
      "Set max_positions_per_wave>=%d to stay on the incremental path.",
      caller,
      max_tie_group_size,
      effective_slab,
      max_tie_group_size,
    )


def _one_hot_tokens(tokens: jnp.ndarray) -> jnp.ndarray:
  """One-hot with a zero vector for out-of-range indices, including ``UNDRAWN_TOKEN``.

  ``jax.nn.one_hot`` already does this. jax2onnx lowers OneHot so index -1 becomes
  the last class, which would feed token X into every tied partner that is still
  undrawn. Masking after a clipped one-hot matches JAX on CPU and in ORT.
  """
  in_range = (tokens >= 0) & (tokens < _N_TOKENS)
  safe = jnp.where(in_range, tokens, jnp.int32(0))
  one_hot = jax.nn.one_hot(safe, _N_TOKENS)
  return jnp.where(in_range[..., None], one_hot, jnp.float32(0.0))


#: Wave-loop carry: the sequence (full recompute) or (sequence, layer cache) (incremental).
CarryT = TypeVar("CarryT")


def _fuse_one_group(
  logits: jnp.ndarray,
  mask_group: jnp.ndarray,
  tie_group_fuse: Callable | None,
  tie_weights: jnp.ndarray | None = None,
  held: jnp.ndarray | None = None,
) -> jnp.ndarray:
  """Average per-position `logits` (L, 21) over one group's boolean mask (L,).

  Returns zeros (not -inf/nan) for an all-False mask (inactive/padded group
  slot), so callers can safely combine results across the G axis (e.g. via
  einsum) without NaN propagation from 0 * (-inf).
  """
  # A mean leaves out positions no state has (``held`` False); a product is left as it is.
  if held is not None and (
    tie_weights is not None or getattr(tie_group_fuse, "averages_members", False)
  ):
    mask_group = mask_group & held

  if tie_weights is not None:
    return tie_weighted_mean(logits, mask_group, tie_weights)

  if tie_group_fuse is not None:
    fused = tie_group_fuse(logits, mask_group).reshape((21,))
    return jnp.where(jnp.any(mask_group), fused, 0.0)

  masked = jnp.where(mask_group[:, None], logits, -jnp.inf)
  n_tied = jnp.sum(mask_group)
  avg = jax.scipy.special.logsumexp(masked, axis=0) - jnp.log(jnp.maximum(n_tied, 1))
  return jnp.where(n_tied > 0, avg, 0.0)


def _group_mean(arr: jnp.ndarray, mask_group: jnp.ndarray) -> jnp.ndarray:
  """Average per-position array ``(N, ...)`` over each tie-group boolean mask ``(G, N)``."""
  counts = jnp.maximum(jnp.sum(mask_group, axis=1), 1.0)
  summed = jnp.einsum("gn,n...->g...", mask_group.astype(jnp.float32), arr.astype(jnp.float32))
  return summed / counts.reshape((-1,) + (1,) * (arr.ndim - 1))


def _align_pos_array(arr: jnp.ndarray, spm_row: jnp.ndarray, target_len: int) -> jnp.ndarray:
  """Gather position-indexed array into reference frame when lengths differ."""
  if arr.shape[0] == target_len:
    return arr
  is_valid = spm_row != -1
  safe_indices = jnp.where(is_valid, spm_row, 0)
  gathered = arr[safe_indices]
  valid_mask = is_valid if arr.ndim == 1 else is_valid.reshape((-1,) + (1,) * (arr.ndim - 1))
  return jnp.where(valid_mask, gathered, 0.0)


def _apply_pssm_to_sampling_scores(
  avg_sampling: jnp.ndarray,
  temperature: jnp.ndarray,
  mask_group: jnp.ndarray,
  *,
  pssm_coef: jnp.ndarray | None,
  pssm_bias: jnp.ndarray | None,
  pssm_log_odds_mask: jnp.ndarray | None,
  pssm_multi: jnp.ndarray | float,
  pssm_bias_flag: bool,
  pssm_log_odds_flag: bool,
) -> jnp.ndarray:
  """Apply upstream AntiBMPNN/ProteinMPNN PSSM bias and log-odds masking."""
  if not pssm_bias_flag and not pssm_log_odds_flag:
    return avg_sampling / temperature
  probs = jax.nn.softmax(avg_sampling / temperature, axis=-1)
  if pssm_bias_flag and pssm_coef is not None and pssm_bias is not None:
    group_coef = _group_mean(pssm_coef, mask_group)[:, None]
    group_pssm_bias = _group_mean(pssm_bias, mask_group)
    probs = (1.0 - pssm_multi * group_coef) * probs + pssm_multi * group_coef * group_pssm_bias
  if pssm_log_odds_flag and pssm_log_odds_mask is not None:
    group_mask = _group_mean(pssm_log_odds_mask, mask_group)
    probs_masked = probs * group_mask + probs * 0.001
    probs = probs_masked / jnp.maximum(jnp.sum(probs_masked, axis=-1, keepdims=True), 1e-12)
  log_probs = jnp.where(probs > 0.0, jnp.log(jnp.maximum(probs, 1e-30)), -1e9)
  return exclude_x_logits(log_probs)


def _fuse_and_sample(
  logits: jnp.ndarray,
  cond_bias: jnp.ndarray,
  mask_group: jnp.ndarray,
  fixed_mask: jnp.ndarray,
  fixed_tokens: jnp.ndarray,
  group_id: jnp.ndarray,
  key: PRNGKeyArray | None,
  stage_set: StageSet,
  temperature: jnp.ndarray,
  gumbel_noise: jnp.ndarray | None = None,
  *,
  pssm_coef: jnp.ndarray | None = None,
  pssm_bias: jnp.ndarray | None = None,
  pssm_log_odds_mask: jnp.ndarray | None = None,
  pssm_multi: jnp.ndarray | float = 0.0,
  pssm_bias_flag: bool = False,
  pssm_log_odds_flag: bool = False,
  tie_weights: jnp.ndarray | None = None,
  present: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Fuse states, average tied positions, sample one token per group slot.

  Shared by the full-recompute and incremental waves so both run the same ops. The
  position axis N is either all L positions (full recompute) or the wave's position slab
  (incremental); nothing here depends on which.

  Parameters
  ----------
  logits : (S, N, 21)
      Per-state logits, already realigned to the reference frame.
  cond_bias : (N, 21)
      Additive logit bias for the same N positions.
  mask_group : (G, N)
      Position membership of each group slot's first occurrence (all-False = inactive).
  fixed_mask, fixed_tokens : (N,)
      Fixed-position override for the same N positions.
  group_id : (G,)
      Tie-group id per slot (seeds each slot's sampling key).
  tie_weights : (N,), optional
      When given, a group combines by ``tie_weighted_mean`` and the bias of its highest-index
      member is added after the mean, so a negative weight never flips the sign of a bias.
  present : (S, N), optional
      Which states have each position; state and tie means leave the others out.

  Returns
  -------
  (final_token, avg_stored) : ((G,), (G, 21))
      Token per group slot (fixed tokens override samples) and bias-free fused logits.

  """
  zeros_bias = jnp.zeros_like(cond_bias)
  if stage_set.ar_logit_transform is not None:
    transform = stage_set.ar_logit_transform
    if present is None or not getattr(transform, "accepts_present", False):

      def fuse(bias: jnp.ndarray) -> jnp.ndarray:
        return jax.vmap(transform, in_axes=(1, 0), out_axes=0)(logits, bias)
    else:

      def fuse(bias: jnp.ndarray) -> jnp.ndarray:
        return jax.vmap(
          lambda states, row, here: transform(states, row, present=here),
          in_axes=(1, 0, 1),
          out_axes=0,
        )(logits, bias, present)

    stored_logits = fuse(zeros_bias)  # (N, 21)
    sampling_logits = fuse(cond_bias)  # (N, 21)
  else:
    stored_logits = _fuse_states(stage_set.logit_transform, logits, zeros_bias, present)
    sampling_logits = _fuse_states(stage_set.logit_transform, logits, cond_bias, present)
  held = None if present is None else jnp.any(present, axis=0)

  # Per-group logit averaging (tied positions within each group slot).
  avg_stored = jax.vmap(
    lambda mg: _fuse_one_group(stored_logits, mg, stage_set.tie_group_fuse, tie_weights, held),
  )(mask_group)  # (G, 21)
  if tie_weights is None:
    avg_sampling = jax.vmap(
      lambda mg: _fuse_one_group(sampling_logits, mg, stage_set.tie_group_fuse, held=held),
    )(mask_group)  # (G, 21)
  else:
    avg_sampling = avg_stored + cond_bias[jax.vmap(last_member)(mask_group)]
  # Support rule (debt #2660): upstream LigandMPNN samples 20 columns, so X is never drawn.
  # The stored logits above stay unmasked; only the draw below uses the masked copy.
  avg_sampling = exclude_x_logits(avg_sampling)
  sampling_scores = _apply_pssm_to_sampling_scores(
    avg_sampling,
    temperature,
    mask_group,
    pssm_coef=pssm_coef,
    pssm_bias=pssm_bias,
    pssm_log_odds_mask=pssm_log_odds_mask,
    pssm_multi=pssm_multi,
    pssm_bias_flag=pssm_bias_flag,
    pssm_log_odds_flag=pssm_log_odds_flag,
  )

  # Sample each group from its own bias-applied logits, independently.
  # ``gumbel_noise[g]`` is the vector ``categorical`` would draw for tie-group id ``g``
  # (see ``sample_autoregressive.gumbel_noise_for_key``). argmax(logits + gumbel) is that
  # draw, so the explicit-noise path matches the key path and puts no RNG in the graph.
  if gumbel_noise is None:
    if key is None:
      msg = "key is required when gumbel_noise is not provided"
      raise ValueError(msg)
    subkeys = jax.vmap(lambda gid: jax.random.fold_in(key, gid))(group_id)  # (G, 2)
    sampled = jax.vmap(jax.random.categorical)(subkeys, sampling_scores)  # (G,)
  else:
    sampled = jnp.argmax(sampling_scores + gumbel_noise[group_id], axis=-1)

  # Fixed positions override the sample.
  fixed_mask_bool = fixed_mask.astype(jnp.bool_)
  is_group_fixed = jnp.any(fixed_mask_bool[None, :] & mask_group, axis=1)  # (G,)
  group_fixed_token = jnp.max(
    jnp.where(fixed_mask_bool[None, :] & mask_group, fixed_tokens[None, :], 0),
    axis=1,
  )  # (G,)
  final_token = jnp.where(is_group_fixed, group_fixed_token, sampled).astype(jnp.int32)  # (G,)
  return final_token, avg_stored


def _decode_positions(
  layers: tuple[Any, ...],
  w_s: jnp.ndarray,
  node_features: jnp.ndarray,
  edge_features: jnp.ndarray,
  neighbor_indices: jnp.ndarray,
  mask: jnp.ndarray,
  ar_neighbors: jnp.ndarray,
  cache: jnp.ndarray,
  sequence: jnp.ndarray,
  positions: jnp.ndarray,
  position_valid: jnp.ndarray,
  key: PRNGKeyArray | None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Conditional decoder over a slab of B positions, reading everyone else from `cache`.

  Reproduces ``Decoder.call_conditional`` row-for-row for the rows in ``positions``. At
  layer l a row reads its K neighbours' layer-l features: from this pass if the neighbour
  is in the slab (same-wave positions update together, as in full recompute), otherwise
  from ``cache[l - 1]`` (layer 0 is the encoder output). The edge context is the same
  ``mask_bw * [e, emb(seq_j), h_j] + mask_fw * [e, 0, h_enc_j]`` as
  ``pack_conditional_decoder_static_edges`` + ``conditional_decoder_layer_edge_features``.

  Parameters
  ----------
  node_features : (L, H) encoder node features.  edge_features : (L, K, E).
  neighbor_indices : (L, K).  mask : (L,).
  ar_neighbors : (L, K) ar_mask gathered at each row's neighbours.
  cache : (max(n_layers - 1, 1), L, H) layer-1..n-1 features of already-decoded positions.
  sequence : (L,) current tokens (UNDRAWN_TOKEN = -1 embeds to zero).
  positions : (B,) slab rows (padding rows point at 0).  position_valid : (B,).

  Returns
  -------
  (h_final, layer_outputs) : ((B, H), (n_layers - 1, B, H))
      Final decoder features for the slab, and its layer-1..n-1 features for the cache.

  """
  nbr = neighbor_indices[positions]  # (B, K)
  e = edge_features[positions]  # (B, K, E)
  row_mask = mask[positions]  # (B,)
  ar_rows = ar_neighbors[positions]  # (B, K)
  mask_bw = row_mask[:, None] * ar_rows
  mask_fw = row_mask[:, None] * (1 - ar_rows)
  emb_nbr = _one_hot_tokens(sequence[nbr]) @ w_s  # (B, K, H)
  h_enc_nbr = node_features[nbr]  # (B, K, H)
  fw_context = mask_fw[..., None] * jnp.concatenate(
    [e, jnp.zeros_like(h_enc_nbr), h_enc_nbr],
    axis=-1,
  )
  # (B, K, B): neighbour k of row b is slab row c (padding rows never match).
  in_slab = (nbr[:, :, None] == positions[None, None, :]) & position_valid[None, None, :]
  in_slab_any = jnp.any(in_slab, axis=-1, keepdims=True)

  keys = jax.random.split(key, len(layers)) if key is not None else (None,) * len(layers)
  h = node_features[positions]  # (B, H)
  outputs = []
  for i, layer in enumerate(layers):
    if i == 0:
      h_nbr = h_enc_nbr
    else:
      from_pass = jnp.einsum("bkc,ch->bkh", in_slab.astype(h.dtype), h)
      h_nbr = jnp.where(in_slab_any, from_pass, cache[i - 1][nbr])
    context = mask_bw[..., None] * jnp.concatenate([e, emb_nbr, h_nbr], axis=-1) + fw_context
    h = layer(h, context, row_mask, inference=True, key=keys[i])
    if i < len(layers) - 1:
      outputs.append(h)
  # A 1-layer decoder has no cached layers; return one inert row so the cache never has a
  # zero-size axis (SafeMap/lax.map batching reshapes every input and divides by its size).
  layer_outputs = jnp.stack(outputs) if outputs else jnp.zeros((1, *h.shape), h.dtype)
  return h, layer_outputs


def _wave_holds_neighbors(
  *,
  enc: Any,  # noqa: ANN401
  cond: ConditioningBundle,
  group_first_rank: jnp.ndarray,
  max_groups_per_wave: int,
  unscheduled_rank: int,
) -> jnp.ndarray:
  """Whether any wave holds two groups that are model neighbours in some state.

  Uses the neighbours the encoder chose, so noise, masking and structure isolation are
  accounted for. A ``state_position_map`` that renumbers a residue counts as a violation:
  neighbour indices are in each state's own numbering while the schedule is in the reference
  one. A map that only marks padding with -1 is accepted.
  """
  neighbors = enc.neighbor_indices  # (S, L, K)
  num_states, length = neighbors.shape[0], neighbors.shape[1]
  if cond.state_position_map.shape != (num_states, length):
    return jnp.ones((), dtype=bool)
  framed = _keeps_every_residue_in_place(cond.state_position_map, enc.mask)
  tie = cond.tie_group_map[0]
  rank = group_first_rank[tie]
  scheduled = rank < unscheduled_rank
  wave_of = rank // max_groups_per_wave
  reads = (
    (enc.mask[:, :, None] > 0.5)
    & scheduled[None, :, None]
    & scheduled[neighbors]
    & (tie[None, :, None] != tie[neighbors])
    & (wave_of[None, :, None] == wave_of[neighbors])
  )
  return jnp.any(reads) | ~framed


class AutoregressiveDecode(eqx.Module):
  """Autoregressive decode mode: carry-bearing wave iteration with post-hoc scatter.

  Combines a MapIterator (for state-axis stateless iteration) and a ScanIterator
  (for wave-axis carry-bearing iteration). The wave carry is the evolving sequence,
  reified as a CarryShape metadata struct to defer materialization to __call__.

  After the main wave scan, a post-hoc scatter scan (outside the iterator) maps
  per-wave logits back to per-position logits, preserving the two-scan structure
  from driver.py:decode_ar (Risk D-11).

  **The decoding order is not chosen here.** It is whatever ``bundle.wave`` and
  ``bundle.conditioning.ar_mask`` already encode, and those are set upstream -- by
  :func:`aminx.inference.bundle_builder.with_decoding_order`, which is where a caller's
  ``decoding_order_fn`` is applied. This class used to carry a ``decoding_order_fn`` field
  that was documented as choosing the order and never read (#166), so passing one to
  ``make_decode_fn`` was a silent no-op; the field is gone rather than kept as a trap.

  Parameters
  ----------
  model : Any
      Model instance with decoder and w_out attributes.
  state_iterator : MapIterator
      Iterator for the S axis (VmapIterator, SafeMapIterator, etc.).
      Injected at factory time; determines parallelism strategy.
  wave_iterator : ScanIterator
      Iterator for the W axis (always JaxScanIterator; field exists for
      type-symmetry only; structural invariant per Risk D-3).
  wave_carry : CarryShape
      Metadata for the wave-axis carry (name="sequence", shape=(L,),
      dtype=jnp.int32). The actual init-array is materialized inside __call__.

  Attributes
  ----------
  model : Any
      The MPNN model. A dynamic field: its weight arrays are traced JAX
      leaves so filter_jit partitions them as runtime inputs (not hashed
      static constants).
  state_iterator : MapIterator
      State axis iterator (injected at factory time).
  wave_iterator : ScanIterator
      Wave axis iterator (JaxScanIterator). Used when use_while_loop=False.
  wave_carry : CarryShape = eqx.field(static=True)
      Metadata for carry shape (name, shape, dtype; no value).
  use_while_loop : bool = eqx.field(static=True)
      When True, wave axis uses ``jax.lax.while_loop`` instead of
      ``jax.lax.scan``.  Lowers to a single XLA WhileOp — faster to compile
      than a Scan op, especially for large n_waves.
      **Not reverse-mode differentiable.** Set via
      ``make_decode_fn(..., autoregressive_config=AutoregressiveConfig(inference_only=True))``
      (see ``aminx.inference.decode.factory.make_decode_fn`` and
      ``aminx.inference.decode.mode.AutoregressiveConfig``); never set True in
      training code paths.
  incremental : str = eqx.field(static=True, default="auto")
      Decoder work per wave: ``"auto"``, ``"off"``, or ``"force"``. The incremental
      path decodes only the current wave's positions against a per-layer cache of
      already-decoded positions (O(L k) per sequence instead of O(L^2 k)).
      Incremental decoding is exact iff:

      1. Every position's visible neighbours in ``cond.ar_mask`` were decoded in an
         earlier wave or the current wave (schedule/mask consistency).
      2. ``cond.state_position_map`` is the **identity frame** (``state_position_map[s, i] == i``
         for every state ``s`` and position ``i``). Non-identity or gapped multistate
         alignments (e.g., indels encoded as ``-1`` or shifted/permuted state frames)
         violate the per-state cache's reference-frame indexing and fall back to
         ``run_full()`` under ``incremental="auto"`` (Option A).
      3. Every wave's covered position count fits within the static slab capacity
         ``min(max(G * P, max_positions_per_wave or 0), L)``.

      ``incremental="force"`` skips the runtime ``can_increment`` check and therefore
      **requires** a map that keeps every residue at its own index, with -1 only on padding (as
      well as consistent ``ar_mask`` and sufficient ``max_positions_per_wave``); a map that
      renumbers or drops a residue is refused: ``ValueError`` when the map and mask are
      concrete, otherwise as ``failed_check`` says. A traced map therefore needs a check in the
      graph, which under ``failed_check="raise"`` is a host callback, even for an identity map.
  max_positions_per_wave : int | None = eqx.field(static=True, default=None)
      Static capacity floor for the incremental path's per-wave position slab.
      Schedules produced by ``WaveScheduleBundle.from_decoding_order`` (via
      ``with_decoding_order``) and ``WaveScheduleBundle.empty()`` have shape
      ``G = 1, P = 1``, so when ``cond.tie_group_map`` contains tied groups of size
      >= 2, callers must set ``max_positions_per_wave >= max_tie_group_size`` (wired
      on host by ``make_inference_plan`` and ``sample_multistate_poe_bead``);
      otherwise ``incremental="auto"`` falls back to ``run_full()``.
  failed_check : str = eqx.field(static=True, default="raise")
      What happens when a check that depends on traced data fails (a multi-group wave holding
      model neighbours; ``incremental="force"`` with a map that renumbers or drops a residue). ``"raise"`` raises at
      run time through a host callback, which ``jax.export`` cannot serialise.
      ``"mark_output_caller_must_check"`` adds no callback, for export: **nothing is raised**;
      every token becomes ``INVALID_TOKEN`` (-128) and every logit NaN, and the caller must
      check for them before using the result.
  intent_loop : bool = eqx.field(static=True)
      When True, the wave axis is ``xtrax.intent.loop``: a single ``while_loop``
      undifferentiated and ``lax.scan`` under differentiation, so it is safe on
      gradient paths. Overrides ``use_while_loop``. Experimental; requires xtrax with
      ``xtrax.intent``.

  Notes
  -----
  This class implements Pattern 5 (injection): both state_iterator and
  wave_iterator are injected dependencies. Different combinations allow
  flexible composition of S-axis and W-axis iteration strategies without
  code duplication.

  The post-hoc scatter scan is performed inside __call__, not inside the
  wave_iterator. This preserves the two-scan structure from driver.py:decode_ar:
  1. Wave scan (inside iterator): carries sequence, outputs per-wave logits.
  2. Scatter scan (post-hoc, outside iterator): maps per-wave to per-position logits.

  When use_while_loop=True the wave scan uses lax.while_loop; carry bundles
  (step, sequence, logits_stack) so no external output stacking is needed.
  wave_iterator is retained in the pytree but unused on this path.

  """

  model: Any
  state_iterator: MapIterator
  wave_iterator: ScanIterator
  wave_carry: CarryShape = eqx.field(static=True)
  use_while_loop: bool = eqx.field(static=True, default=False)
  incremental: str = eqx.field(static=True, default="auto")
  max_positions_per_wave: int | None = eqx.field(static=True, default=None)
  intent_loop: bool = eqx.field(static=True, default=False)
  failed_check: _FailedCheck = eqx.field(static=True, default="raise")

  def __check_init__(self) -> None:
    """Refuse ``intent_loop=True`` when the installed xtrax has no ``xtrax.intent``.

    Raises
    ------
    ImportError
        ``intent_loop`` is True and ``xtrax.intent`` could not be imported.
    ValueError
        ``failed_check`` is not one of its two values.

    """
    if self.failed_check not in ("raise", "mark_output_caller_must_check"):
      msg = (
        'failed_check must be "raise" or "mark_output_caller_must_check", '
        f"got {self.failed_check!r}"
      )
      raise ValueError(msg)
    if self.intent_loop and _intent_loop is None:
      msg = (
        "intent_loop=True needs xtrax.intent (xtrax after 0.4.1b3); the installed xtrax "
        "does not provide it."
      )
      raise ImportError(msg)

  def __call__(
    self,
    key: PRNGKeyArray,
    enc: EncoderOutput,
    bundle: InferenceBundle,
    config: InferenceConfig,
    stage_set: StageSet,
    gumbel_noise: jnp.ndarray | None = None,
  ) -> SampleResult:
    """Autoregressive decode: carry sequence through wave scan, then scatter logits.

    Parameters
    ----------
    key : PRNGKeyArray
        PRNG key for sampling randomness.
    enc : EncoderOutput
        Encoder output. Shape: node (S, L, H_n), edge (S, L, K, H_e).
    bundle : InferenceBundle
        Inference bundle with conditioning (ar_mask, tie_group_map, fixed_mask,
        fixed_tokens, temperature, bias) and wave schedule.
    config : InferenceConfig
        Inference configuration.
    stage_set : StageSet
        Pipeline stages with ar_logit_transform, decode_step,
        logit_transform, tie_group_fuse.

    Returns
    -------
    SampleResult
        Result with sequence (L,) and logits (L, 21).

    Notes
    -----
    Workflow:
    1. Materialize init sequence from wave_carry metadata.
    2. Build scan_body that:
       a. For each state, call _decode_one_step via state_iterator.
       b. Project to logits.
       c. Fuse per-position logits via ar_logit_transform.
       d. Average across tied positions via tie_group_fuse.
       e. Sample from averaged logits.
       f. Update sequence for sampled positions.
       g. Return (new_sequence, per_wave_logits).
    3. Call wave_iterator(scan_body, init, jnp.arange(n_waves)) over ``bundle.wave``;
       each position sees ``bundle.conditioning.ar_mask`` (the order lives there).
    4. Post-hoc scatter: map (n_waves, V) logits to (L, V) via second scan.
    5. Return SampleResult(final_sequence, logits).

    """
    L = enc.node_features.shape[1]
    S = enc.node_features.shape[0]
    # Static: the export path always passes noise (and no key); the key path never does.
    step_key = key if gumbel_noise is None else None
    cond = bundle.conditioning
    wave = bundle.wave
    n_waves, max_groups_per_wave = wave.group_ids.shape

    # 1. Materialize init sequence from metadata with actual length L
    # UNDRAWN SENTINEL. Not 0: `MPNN_ALPHABET` is "ACDEFGHIKLMNPQRSTVWYX", so index 0 is
    # ALANINE (the unknown token X is index 20), and `model/decoder.py:124` embeds it as
    # `one_hot_sequence @ w_s_weight` -- a real, nonzero row of a pretrained matrix. A
    # zero-initialized slot therefore asserted "alanine here", not "nothing here".
    #
    # `jax.nn.one_hot(-1, 21)` is the all-zero vector, so -1 reproduces the reference's
    # construction exactly (`h_S = torch.zeros_like(h_V)`, LigandMPNN model_utils.py:252):
    # an undrawn position contributes no sequence signal at all.
    #
    # This is defence in depth rather than the primary fix. A self-excluding causal
    # ar_mask already makes undrawn slots unreachable -- a position cannot see itself, and
    # every position that decodes later is masked out for everyone earlier. The sentinel
    # additionally makes "not yet drawn" distinguishable from "alanine" in any sequence
    # that is stored or inspected mid-decode, which index 0 could not express.
    # UNDRAWN_TOKEN is negative, so the carry dtype must be signed. `CarryShape.dtype` is
    # typed `Any` and enforces nothing; every construction site passes jnp.int32 today
    # (`decode/factory.py`), so this asserts an invariant that currently holds by caller
    # convention rather than by type. Under an unsigned dtype -1 would wrap to a large
    # positive value -- `jax.nn.one_hot` would still yield the zero vector (it zeroes ANY
    # out-of-range index), so the embedding stays correct, but every `seq < 0` check
    # downstream would silently stop detecting undecided positions.
    if not jnp.issubdtype(self.wave_carry.dtype, jnp.signedinteger):
      msg = (
        f"wave_carry dtype {self.wave_carry.dtype} is not a signed integer type, so "
        f"UNDRAWN_TOKEN ({UNDRAWN_TOKEN}) cannot be represented. Undecided positions would "
        "wrap to a large positive value and stop being detectable by a negativity check."
      )
      raise TypeError(msg)
    init_sequence = jnp.full((L,), UNDRAWN_TOKEN, dtype=self.wave_carry.dtype)

    # Initialize with fixed positions
    init_sequence = jnp.where(
      cond.fixed_mask > 0.5,
      cond.fixed_tokens,
      init_sequence,
    ).astype(jnp.int32)

    # 1b. Precompute, once, the first (wave, slot) occurrence of every REAL tie
    # group (looked up via cond.tie_group_map, not wave.group_ids -- those only
    # coincide for from_tie_groups/from_colors-built schedules; WaveScheduleBundle.
    # empty() assigns one group per position regardless of ties, so a tie group
    # with >1 member position appears at >1 (wave, slot) under empty() and must
    # only be sampled once). For from_tie_groups/from_colors schedules every
    # real group already appears exactly once, so this is a no-op there.
    pos0_grid = wave.group_positions[:, :, 0]  # (W, G)
    real_group_id_grid = cond.tie_group_map[0, pos0_grid]  # (W, G)
    wave_index_grid = jnp.broadcast_to(
      jnp.arange(n_waves, dtype=jnp.int32)[:, None],
      (n_waves, max_groups_per_wave),
    )
    slot_grid = jnp.broadcast_to(
      jnp.arange(max_groups_per_wave, dtype=jnp.int32)[None, :],
      (n_waves, max_groups_per_wave),
    )
    combined_rank_grid = wave_index_grid * max_groups_per_wave + slot_grid
    no_occurrence_sentinel = n_waves * max_groups_per_wave
    flat_group_id = jnp.where(wave.group_valid, real_group_id_grid, 0).reshape(-1)
    flat_rank = jnp.where(wave.group_valid, combined_rank_grid, no_occurrence_sentinel).reshape(-1)
    group_first_rank = (
      jnp.full((L,), no_occurrence_sentinel, dtype=jnp.int32).at[flat_group_id].min(flat_rank)
    )

    # The sequence and ar_mask are in reference order; each state's encoder output is in its
    # own. A map of another shape is left to _realign_states_to_reference to reject.
    mapped = cond.state_position_map.shape == (S, L)
    state_ar_mask = (
      _ar_mask_to_states(cond.ar_mask, cond.state_position_map) if mapped else cond.ar_mask
    )

    # 2. Build step function that processes one wave at a time. A wave may pack
    # multiple (conditionally independent, for a proper coloring) tie groups
    # into its G group slots -- all groups in an active wave are decoded from
    # the SAME shared forward pass (computed once below) and sampled/updated
    # in parallel (Jacobi-within-a-color), not sequentially.
    def step_fn(sequence: jnp.ndarray, wave_idx: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
      """Process one wave: decode, fuse, sample, update sequence for all its groups.

      Parameters
      ----------
      sequence : array (L,)
          Current sequence (evolving carry).
      wave_idx : scalar int
          Index into the wave schedule.

      Returns
      -------
      (new_sequence, step_logits) : (array (L,), array (G, 21))
          Updated sequence and per-group-slot logits for this wave (zeros for
          inactive/padded group slots).

      """
      # Group identities for every slot in this wave (garbage/0 where inactive).
      pos0 = wave.group_positions[wave_idx, :, 0]  # (G,)
      group_id = cond.tie_group_map[0, pos0]  # (G,)
      is_active = wave.group_valid[wave_idx].astype(jnp.bool_)  # (G,)
      this_rank = wave_idx * max_groups_per_wave + jnp.arange(
        max_groups_per_wave,
        dtype=jnp.int32,
      )  # (G,)
      is_first_occurrence = is_active & (group_first_rank[group_id] == this_rank)  # (G,)
      mask_group = (cond.tie_group_map[0][None, :] == group_id[:, None]) & is_first_occurrence[
        :,
        None,
      ]  # (G, L)
      wave_has_active_group = jnp.any(is_first_occurrence)

      def do_sample(seq: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Decode (once, shared across groups), fuse/sample/update per group."""
        # One-hot encode sequence for all S states
        seq_oh = _one_hot_tokens(seq)  # (L, 21)
        seq_oh_stack = (
          _sequence_to_states(seq_oh, cond.state_position_map)
          if mapped
          else jnp.broadcast_to(seq_oh[None, ...], (S, L, 21))
        )  # (S, L, 21), each state in its own residue order

        # Per-state inputs
        per_state_inputs = (
          enc.node_features,
          enc.edge_features,
          enc.neighbor_indices,
          enc.mask,
          state_ar_mask,
          seq_oh_stack,
        )

        # Per-state decode closure
        def per_state_fn(inputs):
          node_features, edge_features, neighbor_indices, mask, ar_mask, seq_oh = inputs
          return _decode_one_step(
            model=self.model,
            node_features=node_features,
            edge_features=edge_features,
            neighbor_indices=neighbor_indices,
            mask=mask,
            ar_mask=ar_mask,
            sequence_oh=seq_oh,
            key=step_key,
            inference=config.inference,
            decode_step=stage_set.decode_step,
          )

        # Apply state_iterator to iterate over S axis
        decoded = self.state_iterator(per_state_fn, per_state_inputs, in_axes=0)

        # Project to logits: (S, L, H) -> (S, L, 21)
        logits = _project_logits(self.model, decoded)

        # Realign states to the shared reference frame before cross-state fusion
        # (identity state_position_map is a no-op -- pre-fix behavior). See
        # ConditioningBundle.state_position_map / _kernel._realign_states_to_reference.
        logits = _realign_states_to_reference(logits, cond.state_position_map)

        # Fuse per-position logits across states with and without bias
        # For stored logits: bias-free.
        # F004 (task_id `260826_aminx-invariant-audit`): bias is consumed JOINTLY
        # with the logits here, so its length must come from the SAME geometry
        # source as the logits -- the post-realign reference frame, which can be
        # narrower than ``cond.bias``'s padded-chain length whenever
        # state_position_map is narrower than seq_len. Keying these defaults to
        # ``cond.bias`` verbatim crashed with a vmap size mismatch whenever the
        # two disagreed (bundle_builder keyed the synthesized default to padded
        # geometry while this site consumed realigned geometry). When the
        # lengths already agree (max_length == chain length) nothing below moves
        # a byte: both branches reduce to the pre-fix arrays exactly.
        cond_bias = cond.bias
        ref_len = logits.shape[-2]
        spm_row = cond.state_position_map[0]
        cond_bias = _align_pos_array(cond_bias, spm_row, ref_len)
        pssm_coef = (
          _align_pos_array(cond.pssm_coef, spm_row, ref_len)
          if cond.pssm_coef is not None
          else None
        )
        pssm_bias = (
          _align_pos_array(cond.pssm_bias, spm_row, ref_len)
          if cond.pssm_bias is not None
          else None
        )
        pssm_log_odds_mask = (
          _align_pos_array(cond.pssm_log_odds_mask, spm_row, ref_len)
          if cond.pssm_log_odds_mask is not None
          else None
        )
        final_token, avg_stored = _fuse_and_sample(
          logits,
          cond_bias,
          mask_group,
          cond.fixed_mask,
          cond.fixed_tokens,
          group_id,
          step_key,
          stage_set,
          cond.temperature,
          gumbel_noise,
          pssm_coef=pssm_coef,
          pssm_bias=pssm_bias,
          pssm_log_odds_mask=pssm_log_odds_mask,
          pssm_multi=cond.pssm_multi,
          pssm_bias_flag=cond.pssm_bias_flag,
          pssm_log_odds_flag=cond.pssm_log_odds_flag,
          tie_weights=(
            _align_pos_array(cond.tie_weights, spm_row, ref_len)
            if cond.tie_weights is not None
            else None
          ),
          present=(
            _present_states(cond.state_position_map, stage_set, cond.state_lengths)
            if mapped
            else None
          ),
        )

        # Groups within a wave are disjoint (by construction of a valid
        # coloring), so summing each group's masked contribution is safe.
        token_grid = jnp.where(mask_group, final_token[:, None], 0)  # (G, L)
        any_group_covers_position = jnp.any(mask_group, axis=0)  # (L,)
        new_seq = jnp.where(any_group_covers_position, jnp.sum(token_grid, axis=0), seq)

        return new_seq, avg_stored

      def no_sample(seq: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Skip update: no active group slots in this (padded) wave."""
        return seq, jnp.zeros((max_groups_per_wave, 21))

      return jax.lax.cond(wave_has_active_group, do_sample, no_sample, sequence)

    # A wave with several groups draws them from one forward pass, which is only the same model
    # as one-at-a-time decoding if no two of them are neighbours in any state.
    bad_wave = None
    if max_groups_per_wave > 1 and not wave.dependent_groups:
      bad_wave = _wave_holds_neighbors(
        enc=enc,
        cond=cond,
        group_first_rank=group_first_rank,
        max_groups_per_wave=max_groups_per_wave,
        unscheduled_rank=no_occurrence_sentinel,
      )

    # 3. Run wave iteration: full recompute, or the incremental cache when it is exact.
    def iterate(
      step: Callable[[CarryT, jnp.ndarray], tuple[CarryT, jnp.ndarray]],
      init_carry: CarryT,
    ) -> tuple[CarryT, jnp.ndarray]:
      if self.intent_loop:
        # xtrax.intent.loop: one while_loop when undifferentiated, lax.scan when JAX
        # differentiates it, so use_while_loop is not consulted on this path.
        return _intent_loop(step, init_carry, xs=jnp.arange(n_waves), name="ar_wave")
      if self.use_while_loop:
        # lax.while_loop: not reverse-mode differentiable.
        # Lowers to a single XLA WhileOp — significantly faster to compile
        # than lax.scan for large n_waves. Inference-only path.
        def _while_body(
          carry: tuple[jnp.ndarray, Any, jnp.ndarray],
        ) -> tuple[jnp.ndarray, Any, jnp.ndarray]:
          step_idx, inner, logits_stack = carry
          new_inner, step_logits = step(inner, step_idx)
          return (step_idx + 1, new_inner, logits_stack.at[step_idx].set(step_logits))

        _, final_carry, logits_stack = jax.lax.while_loop(
          lambda c: c[0] < n_waves,
          _while_body,
          (jnp.int32(0), init_carry, jnp.zeros((n_waves, max_groups_per_wave, 21))),
        )
        return final_carry, logits_stack
      return self.wave_iterator(step, init_carry, jnp.arange(n_waves))

    def run_full() -> tuple[jnp.ndarray, jnp.ndarray]:
      return iterate(step_fn, init_sequence)

    # Incremental decoding is exact when (a) every position's already-decoded neighbours
    # were decoded in an earlier wave or this one (the ar_mask agrees with the wave
    # schedule), (b) states share the reference frame (identity state_position_map), and
    # (c) no wave covers more positions than the slab. Static conditions pick the path at
    # trace time; the data-dependent ones are checked on device (see `can_increment`).
    static_ok = (
      self.incremental != "off"
      and stage_set.decode_step is None
      and config.inference
      and cond.bias.shape[-2] == L
      and cond.state_position_map.shape == (S, L)
    )
    # (flag, message) for every check that can only be evaluated with the data.
    refusals: list[tuple[jnp.ndarray, str]] = []
    if bad_wave is not None:
      refusals.append((bad_wave, _WAVE_REFUSAL))
    if static_ok and self.incremental == "force":
      position_map = cond.state_position_map
      traced = isinstance(position_map, jax.core.Tracer)
      # A concrete identity map needs no look at the mask, so it adds nothing to the graph.
      if traced or np.any(np.asarray(position_map) != np.arange(L)):
        if not traced and not isinstance(enc.mask, jax.core.Tracer):
          if not _keeps_every_residue_in_place(position_map, enc.mask):
            raise ValueError(_FORCE_REFUSAL)
        else:
          renumbered = ~_keeps_every_residue_in_place(position_map, enc.mask)
          refusals.append((renumbered, _FORCE_REFUSAL))
    if not static_ok:
      if self.incremental != "off" and logger.isEnabledFor(logging.DEBUG):
        logger.debug(
          "AutoregressiveDecode: falling back to run_full() due to static preconditions "
          "(decode_step=%s, inference=%s, bias_len=%d, L=%d, state_position_map_shape=%s, S=%d).",
          stage_set.decode_step is not None,
          config.inference,
          cond.bias.shape[-2],
          L,
          cond.state_position_map.shape,
          S,
        )
      final_seq, logits_stack = run_full()
    else:
      layers = self.model.decoder.layers
      n_cache = max(len(layers) - 1, 1)  # >= 1: see _decode_positions
      hidden = enc.node_features.shape[-1]
      slab = self._incremental_slab(wave, L)
      w_s = self.model.w_s_embed.weight
      if self.incremental != "force":
        _log_incremental_fallback_hints(
          state_position_map=cond.state_position_map,
          max_tie_group_size=_max_tie_group_size(cond.tie_group_map),
          slab_capacity=slab,
          caller="AutoregressiveDecode",
        )

      # Wave in which each position is sampled (its tie group's first occurrence).
      pos_rank = group_first_rank[cond.tie_group_map[0]]  # (L,)
      decode_wave = jnp.where(
        pos_rank < no_occurrence_sentinel,
        pos_rank // max_groups_per_wave,
        n_waves,
      ).astype(jnp.int32)
      # IREE does not honour JAX's stable-sort tie order (xtrax export safety rule
      # `sort-stability`), so ties are broken with a tie-free key instead of
      # `argsort(..., stable=True)`: folding the position index into the key makes
      # every key unique while producing the identical permutation a stable sort on
      # `decode_wave` alone would (original index order preserved among equal
      # `decode_wave` values). Bound: decode_wave <= n_waves <= L, so
      # key < (L + 1) * L; int32 is safe up to L ~= 46_000 (sqrt(2**31)). L is a
      # static shape, so guard it here rather than risk a silent wraparound if a
      # future bucket grows past that.
      if L > 46_000:
        msg = f"L={L} exceeds the int32-safe tie-free sort key bound (~46_000)."
        raise ValueError(msg)
      sort_key = decode_wave * L + jnp.arange(L, dtype=jnp.int32)
      # `stable=False` explicitly: the export-safety check flags a sort purely by
      # its `is_stable` param, regardless of whether the key can actually tie, so
      # a tie-free key sorted with the default `stable=True` would still trip the
      # blocker above.
      order_pos = jnp.argsort(sort_key, stable=False)
      wave_start = jnp.searchsorted(
        decode_wave[order_pos],
        jnp.arange(n_waves + 1, dtype=jnp.int32),
        side="left",
      ).astype(jnp.int32)

      # Which (row, neighbour) pairs read the neighbour's decoder features.
      nbr_all = enc.neighbor_indices  # (S, L, K)
      ar_neighbors = jnp.take_along_axis(cond.ar_mask, nbr_all, axis=2)  # (S, L, K)
      valid_row = enc.mask > 0.5
      valid_nbr = (
        jnp.take_along_axis(enc.mask, nbr_all.reshape(S, -1), axis=1).reshape(nbr_all.shape) > 0.5
      )
      reads = valid_row[..., None] & valid_nbr & (ar_neighbors != 0)
      wave_row = decode_wave[None, :, None]
      wave_nbr = decode_wave[nbr_all]
      # Same-wave visibility (tie groups): the wave's cache rows must be recomputed after
      # its tokens are drawn, because later readers see them with those tokens.
      same_wave = reads & (wave_nbr == wave_row) & (nbr_all != jnp.arange(L)[None, :, None])
      needs_refresh = (
        jnp.zeros((n_waves + 1,), jnp.int32)
        .at[decode_wave]
        .max(jnp.any(same_wave, axis=(0, 2)).astype(jnp.int32))[:n_waves]
        > 0
      )

      per_state_static = (
        enc.node_features,
        enc.edge_features,
        enc.neighbor_indices,
        enc.mask,
        ar_neighbors,
      )

      def decode_slab(
        seq: jnp.ndarray,
        cache: jnp.ndarray,
        positions: jnp.ndarray,
        pvalid: jnp.ndarray,
      ) -> tuple[jnp.ndarray, jnp.ndarray]:
        def per_state_fn(inputs: tuple[jnp.ndarray, ...]) -> tuple[jnp.ndarray, jnp.ndarray]:
          node_features, edge_features, neighbor_indices, mask, ar_nb, cache_s = inputs
          return _decode_positions(
            layers,
            w_s,
            node_features,
            edge_features,
            neighbor_indices,
            mask,
            ar_nb,
            cache_s,
            seq,
            positions,
            pvalid,
            step_key,
          )

        return self.state_iterator(per_state_fn, (*per_state_static, cache), in_axes=0)

      def inc_step(
        carry: tuple[jnp.ndarray, jnp.ndarray],
        wave_idx: jnp.ndarray,
      ) -> tuple[tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
        pos0 = wave.group_positions[wave_idx, :, 0]
        group_id = cond.tie_group_map[0, pos0]
        is_active = wave.group_valid[wave_idx].astype(jnp.bool_)
        this_rank = wave_idx * max_groups_per_wave + jnp.arange(
          max_groups_per_wave,
          dtype=jnp.int32,
        )
        is_first_occurrence = is_active & (group_first_rank[group_id] == this_rank)
        base = wave_start[wave_idx]
        slot_idx = jnp.arange(slab, dtype=jnp.int32)
        pvalid = slot_idx < (wave_start[wave_idx + 1] - base)
        positions = jnp.where(pvalid, order_pos[jnp.clip(base + slot_idx, 0, L - 1)], 0)
        write_idx = jnp.where(pvalid, positions, L)  # L = dropped by mode="drop"
        mask_group = (
          (cond.tie_group_map[0][positions][None, :] == group_id[:, None])
          & is_first_occurrence[:, None]
          & pvalid[None, :]
        )  # (G, B)

        def do_sample(
          c: tuple[jnp.ndarray, jnp.ndarray],
        ) -> tuple[tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
          seq, cache = c
          h_final, layer_out = decode_slab(seq, cache, positions, pvalid)
          logits = _project_logits(self.model, h_final)  # (S, B, 21)
          # As _realign_states_to_reference does: a state padded at a position adds no logits.
          logits = jnp.where(
            (cond.state_position_map[:, positions] >= 0)[..., None], logits, 0.0,
          )
          final_token, avg_stored = _fuse_and_sample(
            logits,
            cond.bias[positions],
            mask_group,
            cond.fixed_mask[positions],
            cond.fixed_tokens[positions],
            group_id,
            step_key,
            stage_set,
            cond.temperature,
            gumbel_noise,
            pssm_coef=cond.pssm_coef[positions] if cond.pssm_coef is not None else None,
            pssm_bias=cond.pssm_bias[positions] if cond.pssm_bias is not None else None,
            pssm_log_odds_mask=(
              cond.pssm_log_odds_mask[positions] if cond.pssm_log_odds_mask is not None else None
            ),
            pssm_multi=cond.pssm_multi,
            pssm_bias_flag=cond.pssm_bias_flag,
            pssm_log_odds_flag=cond.pssm_log_odds_flag,
            tie_weights=cond.tie_weights[positions] if cond.tie_weights is not None else None,
            present=_present_states(
              cond.state_position_map[:, positions], stage_set, cond.state_lengths,
            ),
          )
          token_grid = jnp.where(mask_group, final_token[:, None], 0)  # (G, B)
          covered = jnp.any(mask_group, axis=0)
          new_seq = seq.at[write_idx].set(
            jnp.where(covered, jnp.sum(token_grid, axis=0), seq[positions]),
            mode="drop",
          )
          layer_out = jax.lax.cond(
            needs_refresh[wave_idx],
            lambda: decode_slab(new_seq, cache, positions, pvalid)[1],
            lambda: layer_out,
          )
          new_cache = cache.at[:, :, write_idx].set(layer_out, mode="drop")
          return (new_seq, new_cache), avg_stored

        def no_sample(
          c: tuple[jnp.ndarray, jnp.ndarray],
        ) -> tuple[tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
          return c, jnp.zeros((max_groups_per_wave, 21))

        return jax.lax.cond(jnp.any(is_first_occurrence), do_sample, no_sample, carry)

      def run_incremental() -> tuple[jnp.ndarray, jnp.ndarray]:
        init_cache = jnp.zeros((S, n_cache, L, hidden), enc.node_features.dtype)
        (seq, _), logits_stack = iterate(inc_step, (init_sequence, init_cache))
        return seq, logits_stack

      if self.incremental == "force":
        final_seq, logits_stack = run_incremental()
      else:
        can_increment = self._can_increment_from_prepared(
          cond=cond,
          wave=wave,
          length=L,
          slab=slab,
          reads=reads,
          wave_row=wave_row,
          wave_nbr=wave_nbr,
          wave_start=wave_start,
        )
        final_seq, logits_stack = jax.lax.cond(can_increment, run_incremental, run_full)

    if self.failed_check == "raise":
      for flag, message in refusals:
        final_seq, logits_stack = eqx.error_if((final_seq, logits_stack), flag, message)

    # 4. Per-position logits: each position takes its group's slot at the group's first
    # occurrence (O(L) gather; replaces a per-wave (L, G) scatter scan that was O(L^2)).
    pos_first_rank = group_first_rank[cond.tie_group_map[0]]  # (L,)
    scheduled = pos_first_rank < no_occurrence_sentinel
    safe_rank = jnp.where(scheduled, pos_first_rank, 0)
    logits_final = jnp.where(
      scheduled[:, None],
      logits_stack[safe_rank // max_groups_per_wave, safe_rank % max_groups_per_wave],
      0.0,
    )

    if self.failed_check == "mark_output_caller_must_check" and refusals:
      failed = jnp.any(jnp.stack([flag for flag, _ in refusals]))
      final_seq = jnp.where(failed, INVALID_TOKEN, final_seq)
      logits_final = jnp.where(failed, jnp.nan, logits_final)

    # 5. Return SampleResult
    return SampleResult(
      sequence=final_seq,
      logits=logits_final,
    )

  def _incremental_slab(self, wave: WaveScheduleBundle, length: int) -> int:
    """Static per-wave slab capacity for the incremental decoder."""
    max_groups_per_wave = wave.group_ids.shape[1]
    slab = max_groups_per_wave * wave.group_positions.shape[2]
    if self.max_positions_per_wave is not None:
      slab = max(slab, self.max_positions_per_wave)
    return min(slab, length)

  @staticmethod
  def _can_increment_from_prepared(
    *,
    cond: ConditioningBundle,
    wave: WaveScheduleBundle,
    length: int,
    slab: int,
    reads: jnp.ndarray,
    wave_row: jnp.ndarray,
    wave_nbr: jnp.ndarray,
    wave_start: jnp.ndarray,
  ) -> jnp.ndarray:
    """Runtime incremental-exactness predicate shared by ``__call__`` and ``_can_increment``."""
    identity_frame = jnp.all(
      cond.state_position_map == jnp.arange(length, dtype=cond.state_position_map.dtype)[None, :],
    )
    tie0 = cond.tie_group_map[0]
    valid_tie_ids = jnp.all((tie0 >= 0) & (tie0 < length))
    if wave.mask_consistent:
      # The ar_mask was generated from this wave (`with_decoding_order`), so consistency
      # holds by construction, and each wave covers exactly one tie group (G = P = 1), so the
      # slab fits iff the largest tie group does. Both now read only the tie map and the
      # state_position_map, which do not depend on the per-sample decoding order: under the
      # sampling vmap over keys the predicate stays unbatched and `lax.cond` stays a real
      # branch. Computing them from the per-sample wave and mask (below) batched the
      # predicate, which lowers the cond to a select that runs BOTH bodies (aminx #272).
      group_sizes = jnp.zeros((length,), jnp.int32).at[tie0].add(1, mode="drop")
      return identity_frame & valid_tie_ids & (jnp.max(group_sizes) <= slab)
    consistent = ~jnp.any(reads & (wave_nbr > wave_row))
    fits_slab = jnp.all((wave_start[1:] - wave_start[:-1]) <= slab)
    return consistent & identity_frame & valid_tie_ids & fits_slab

  def _can_increment(
    self,
    enc: EncoderOutput,
    bundle: InferenceBundle,
    config: InferenceConfig,
    stage_set: StageSet,
  ) -> jnp.ndarray:
    """Evaluate whether ``incremental="auto"`` takes the incremental path for these inputs."""
    length = enc.node_features.shape[1]
    n_states = enc.node_features.shape[0]
    cond = bundle.conditioning
    wave = bundle.wave
    static_ok = (
      self.incremental != "off"
      and stage_set.decode_step is None
      and config.inference
      and cond.bias.shape[-2] == length
      and cond.state_position_map.shape == (n_states, length)
    )
    if not static_ok:
      return jnp.zeros((), dtype=jnp.bool_)
    if self.incremental == "force":
      return jnp.ones((), dtype=jnp.bool_)
    n_waves, max_groups_per_wave = wave.group_ids.shape
    slab = self._incremental_slab(wave, length)
    pos0_grid = wave.group_positions[:, :, 0]
    real_group_id_grid = cond.tie_group_map[0, pos0_grid]
    wave_index_grid = jnp.broadcast_to(
      jnp.arange(n_waves, dtype=jnp.int32)[:, None],
      (n_waves, max_groups_per_wave),
    )
    slot_grid = jnp.broadcast_to(
      jnp.arange(max_groups_per_wave, dtype=jnp.int32)[None, :],
      (n_waves, max_groups_per_wave),
    )
    combined_rank_grid = wave_index_grid * max_groups_per_wave + slot_grid
    no_occurrence_sentinel = n_waves * max_groups_per_wave
    flat_group_id = jnp.where(wave.group_valid, real_group_id_grid, 0).reshape(-1)
    flat_rank = jnp.where(wave.group_valid, combined_rank_grid, no_occurrence_sentinel).reshape(-1)
    group_first_rank = (
      jnp.full((length,), no_occurrence_sentinel, dtype=jnp.int32).at[flat_group_id].min(flat_rank)
    )
    pos_rank = group_first_rank[cond.tie_group_map[0]]
    decode_wave = jnp.where(
      pos_rank < no_occurrence_sentinel,
      pos_rank // max_groups_per_wave,
      n_waves,
    ).astype(jnp.int32)
    sort_key = decode_wave * length + jnp.arange(length, dtype=jnp.int32)
    order_pos = jnp.argsort(sort_key, stable=False)
    wave_start = jnp.searchsorted(
      decode_wave[order_pos],
      jnp.arange(n_waves + 1, dtype=jnp.int32),
      side="left",
    ).astype(jnp.int32)
    nbr_all = enc.neighbor_indices
    ar_neighbors = jnp.take_along_axis(cond.ar_mask, nbr_all, axis=2)
    valid_row = enc.mask > 0.5
    valid_nbr = (
      jnp.take_along_axis(enc.mask, nbr_all.reshape(n_states, -1), axis=1).reshape(nbr_all.shape)
      > 0.5
    )
    reads = valid_row[..., None] & valid_nbr & (ar_neighbors != 0)
    wave_row = decode_wave[None, :, None]
    wave_nbr = decode_wave[nbr_all]
    return self._can_increment_from_prepared(
      cond=cond,
      wave=wave,
      length=length,
      slab=slab,
      reads=reads,
      wave_row=wave_row,
      wave_nbr=wave_nbr,
      wave_start=wave_start,
    )


__all__ = ["AutoregressiveDecode"]
