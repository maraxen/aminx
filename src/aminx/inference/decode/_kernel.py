"""Pure kernel helpers for decode paths.

Extracted from driver.py and optimize_ste.py for reusability and testing.
These functions contain zero side-effects and are suitable for JAX transforms
(jit, vmap, scan).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray


def _decode_one_step(
  model: Any,
  node_features: jnp.ndarray,
  edge_features: jnp.ndarray,
  neighbor_indices: jnp.ndarray,
  mask: jnp.ndarray,
  ar_mask: jnp.ndarray,
  sequence_oh: jnp.ndarray,
  key: PRNGKeyArray,
  inference: bool = True,
  decode_step: Callable | None = None,
) -> jnp.ndarray:
  """Decode inner body: conditional decoding of a single state (or batch).

  Pure helper extracted from driver.py:_decode_conditional inner body
  (lines 170-176). Can be vmapped over states.

  Parameters
  ----------
  model : Any
      Model instance with decoder and w_s_embed attributes.
  node_features : ndarray
      Shape (L, H) for single state, or (S, L, H) if vmapped.
  edge_features : ndarray
      Shape (L, K, H) for single state, or (S, L, K, H) if vmapped.
  neighbor_indices : ndarray
      Shape (L, K) for single state, or (S, L, K) if vmapped.
  mask : ndarray
      Shape (L,) for single state, or (S, L) if vmapped.
  ar_mask : ndarray
      Shape (L,) for single state, or (S, L) if vmapped.
  sequence_oh : ndarray
      Shape (L, 21) one-hot encoded sequence.
  key : PRNGKeyArray
      PRNG key for dropout (if used).
  inference : bool, default True
      Inference mode (disables dropout).
  decode_step : Callable | None, default None
      Optional override decode function. If None, uses model.decoder.call_conditional.

  Returns
  -------
  ndarray
      Decoded hidden features. Shape (L, H) per state.

  """
  if decode_step is not None:
    return decode_step(
      node_features,
      edge_features,
      neighbor_indices,
      mask,
      ar_mask,
      sequence_oh,
      key=key,
      inference=inference,
    )
  return model.decoder.call_conditional(
    node_features,
    edge_features,
    neighbor_indices,
    mask,
    ar_mask,
    sequence_oh,
    model.w_s_embed.weight,
    inference=inference,
    key=key,
  )


def _project_logits(
  model: Any,
  decoded: jnp.ndarray,
) -> jnp.ndarray:
  """Project decoder hidden features to logits.

  Pure helper for logit projection: applies model.w_out projection.
  Extracted from driver.py:_decode_conditional line 187.

  Parameters
  ----------
  model : Any
      Model instance with w_out projection matrix/function.
  decoded : ndarray
      Decoded hidden features. Shape (S, L, H) or (L, H) for single state.

  Returns
  -------
  ndarray
      Logits. Shape (S, L, V) or (L, V) matching input batch structure.
      V = 21 (vocabulary size).

  """
  # Double vmap over (S, L) to apply w_out (which expects H -> V)
  return jax.vmap(jax.vmap(model.w_out, in_axes=0), in_axes=0)(decoded)


def _present_states(
  state_position_map: jnp.ndarray | None,
  stage_set: Any,  # noqa: ANN401
  state_lengths: jnp.ndarray | None = None,
) -> jnp.ndarray | None:
  """``(S, L)`` which states have each reference position, or ``None`` if that is not used.

  A state lacks a position where its map says -1 or, given ``state_lengths``, where the map
  points into its padding. A position that is padding in every state is left as it is.
  """
  if state_position_map is None or stage_set.gap_averaging == "all_states":
    return None
  mapped = state_position_map >= 0
  if state_lengths is None:
    return mapped
  inside = mapped & (state_position_map < state_lengths[:, None])
  return inside | jnp.all(mapped & ~inside, axis=0, keepdims=True)


def _fuse_states(
  transform: Any,  # noqa: ANN401
  logits: jnp.ndarray,
  bias: jnp.ndarray | None,
  present: jnp.ndarray | None,
) -> jnp.ndarray:
  """Call ``transform``, telling it which states are present if it can use that."""
  if present is None or not getattr(transform, "accepts_present", False):
    return transform(logits, bias=bias)
  return transform(logits, bias=bias, present=present)


def _tied_group_einsum_average(
  logits: jnp.ndarray,
  tie_group_map: jnp.ndarray,
  num_groups: int,
  held: jnp.ndarray | None = None,
) -> jnp.ndarray:
  """Average logits over tied positions (Risk D-2).

  Reproduces the einsum block from optimize_ste.py:197-207 character-for-character.
  Groups positions by tie_group_map and averages logits within each group.

  Parameters
  ----------
  logits : ndarray
      Shape (S, L, V) logits where L is position axis.
  tie_group_map : ndarray
      Shape (L,) group index for each position. Values in [0, num_groups).
  num_groups : int
      Total number of groups.
  held : ndarray, optional
      Shape (L,). False where no state has the position; the average leaves it out, and the
      position still receives its group's average.

  Returns
  -------
  ndarray
      Averaged logits. Shape (S, L, V). Positions in the same group
      will have identical values.

  Notes
  -----
  The einsum block is:
  1. One-hot encode each position's group membership: (L, num_groups)
  2. Sum logits per group: einsum("ng,na->ga") -> (num_groups, V)
  3. Count positions per group and average
  4. Broadcast group averages back to positions: einsum("ng,ga->na")

  This operation is applied per-state (along S axis), preserving shape.

  """
  S = logits.shape[0]
  L = logits.shape[1]
  V = logits.shape[2]

  def average_one_state(state_logits: jnp.ndarray) -> jnp.ndarray:
    """Average a single state's logits (S, L, V) -> (L, V)."""
    # Character-for-character from optimize_ste.py:197-207
    group_one_hot = jax.nn.one_hot(
      tie_group_map,
      num_groups,
      dtype=jnp.float32,
    )

    counted = group_one_hot if held is None else group_one_hot * held[:, None]
    group_logit_sums = jnp.einsum("ng,na->ga", counted, state_logits)
    group_counts = counted.sum(axis=0)
    group_avg_logits = group_logit_sums / (group_counts[:, None] + 1e-8)
    averaged = jnp.einsum("ng,ga->na", group_one_hot, group_avg_logits)

    return averaged

  # Vmap over S axis
  return jax.vmap(average_one_state, in_axes=0)(logits)


def _source_of_native(row: Int[Array, " L"]) -> tuple[Int[Array, " L"], Bool[Array, " L"]]:
  """For each native residue of one state, the reference position that names it, if any.

  Used to move reference-order arrays into a state's order by gathering. The ONNX export of the
  sampler cannot express the scatter.
  """
  length = row.shape[0]
  names = row[None, :] == jnp.arange(length)[:, None]  # [native, reference]; -1 names none
  return length - 1 - jnp.argmax(names[:, ::-1], axis=1), jnp.any(names, axis=1)


def _sequence_to_states(
  sequence_oh: Float[Array, "L V"],
  state_position_map: Int[Array, "S L"],
) -> Float[Array, "S L V"]:
  """Carry a reference-order one-hot sequence into each state's own residue order.

  The inverse direction of :func:`_realign_states_to_reference`: native index
  ``state_position_map[s, i]`` receives reference row ``i``. A native residue that no
  reference position refers to receives the all-zero row, i.e. no token. It still
  contributes its backbone (see ``ConditioningBundle.state_position_map``).
  """
  length = sequence_oh.shape[0]

  def one_state(row: Int[Array, " L"]) -> Float[Array, "L V"]:
    source, named = _source_of_native(row)
    return sequence_oh[source] * named[:, None].astype(sequence_oh.dtype)

  # An identity map takes the plain broadcast. The values are the same, but the gradient of the
  # scatter sums in another order, which moves straight-through optimisation in the last bit.
  dtype = sequence_oh.dtype  # the two branches must agree, also with 64-bit floats enabled
  states = (state_position_map.shape[0], *sequence_oh.shape)
  return jax.lax.cond(
    jnp.all(state_position_map == jnp.arange(length)),
    lambda: jnp.broadcast_to(sequence_oh, states).astype(dtype),
    lambda: jax.vmap(one_state)(state_position_map).astype(dtype),
  )


def _ar_mask_to_states(
  ar_mask: Int[Array, "S L L"],
  state_position_map: Int[Array, "S L"],
) -> Int[Array, "S L L"]:
  """Carry reference-order visibility masks into each state's own residue order.

  A native residue with no reference position sees no token and no other position sees one
  there.
  """

  def one_state(mask: Int[Array, "L L"], row: Int[Array, " L"]) -> Int[Array, "L L"]:
    source, named = _source_of_native(row)
    seen = mask[source][:, source]
    return seen * (named[:, None] & named[None, :]).astype(mask.dtype)

  return jax.vmap(one_state)(ar_mask, state_position_map)


def _realign_states_to_reference(
  logits: Float[Array, "S L V"],
  state_position_map: Int[Array, "S L"],
) -> Float[Array, "S L V"]:
  """Gather per-state logits into a shared reference frame before cross-state fusion.

  Reorders each state's own (S, L, V) logits along the L axis via
  ``state_position_map`` (see ``ConditioningBundle.state_position_map`` and
  ``aminx.utils.align.build_state_position_map``) so that per-position fusion
  (``LOGIT_STRATEGIES``'s arithmetic_mean/geometric_mean/product, called
  immediately after this) combines logits for the same physical residue across
  states, not the same raw array index. With the default identity
  ``state_position_map``, this is a no-op (every state's own index i gathers
  from itself), reproducing pre-fix behavior exactly.

  Gap positions (``state_position_map == -1``, i.e. an indel relative to the
  reference) are filled with zero logits. That is neutral for the ``product`` sum. The mean
  strategies are told which states are present (``_present_states``) and average over those,
  unless ``gap_averaging="all_states"``, where the zero logits count.

  Parameters
  ----------
  logits : ndarray
      Per-state logits before cross-state fusion. Shape (S, L, V).
  state_position_map : ndarray
      Per-state gather index into the reference frame. Shape (S, L). Entry
      [s, i] is the index in state s's own native numbering corresponding to
      reference position i, or -1 for no correspondence (indel).

  Returns
  -------
  ndarray
      Realigned logits, shape (S, L, V), ready for cross-state fusion.

  Raises
  ------
  ValueError
      If ``state_position_map``'s declared state cardinality doesn't match
      ``logits``'s actual one. Without this check, ``jnp.take_along_axis``
      silently broadcasts a smaller ``logits`` (e.g. a real ``num_states=1``
      bundle fed a caller-supplied ``(S=4, L)`` map) across the mismatched
      axis, gathering the SAME single state's logits through several
      different (and, past state 0, wrong) permutation rows before summing
      them under ``product`` fusion -- fabricating a fake multi-state result
      out of one real state rather than either fusing correctly or passing
      the single state through unchanged. Confirmed root cause of a real
      necklace-campaign data-corruption bug (praxia debt #572 follow-up,
      2026-07-13): every call site that builds a bundle with fewer states
      than the ``state_position_map`` it's paired with must either slice the
      map down to that call's real cardinality first, or not pass a
      multi-state map into a single-state bundle at all -- both are bugs in
      the *caller*, and this function must not paper over them by broadcasting.

  """
  if state_position_map.shape[0] != logits.shape[0]:
    msg = (
      f"state_position_map declares {state_position_map.shape[0]} states but "
      f"logits has {logits.shape[0]} -- refusing to broadcast-fuse a "
      "mismatched cardinality (this previously fabricated fake multi-state "
      "logits from a single real state; see this function's Raises docstring). "
      "The caller must construct a bundle whose real num_states matches "
      "state_position_map's declared S, or slice state_position_map down to "
      "match the bundle it's actually paired with."
    )
    raise ValueError(msg)
  is_valid = state_position_map != -1
  safe_indices = jnp.where(is_valid, state_position_map, 0)
  gathered = jnp.take_along_axis(logits, safe_indices[..., None], axis=1)
  return jnp.where(is_valid[..., None], gathered, 0.0)
