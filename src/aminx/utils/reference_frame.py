"""Which reference positions hold a residue, when states are stored in other numberings."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
  from jaxtyping import Array, Float, Int


def reference_residue_mask(
  mask: Float[Array, "states positions"],
  state_position_map: Int[Array, "states positions"] | None,
  state_lengths: Int[Array, " states"] | None = None,
) -> Float[Array, " positions"]:
  """``(L,)`` residue mask in reference order.

  Sequences and fused logits are in reference order, while ``mask[s]`` is in state ``s``'s own.
  A position takes the mask of the first state's residue there; where the first state has none
  (``-1``), it counts if any state has a residue there. A first state that is in reference order
  therefore gives its own mask. With neither a map nor lengths, or with a map of another width,
  the first state's mask is returned (``realign`` rejects the latter itself).

  Given ``state_lengths``, a map entry that points into a state's padding counts as ``-1``.
  Pass them only for a mean over the states that have a position (:func:`mean_state_lengths`).
  """
  if mask.ndim == 1:
    return mask
  if state_position_map is None and state_lengths is not None:
    state_position_map = jnp.broadcast_to(jnp.arange(mask.shape[-1]), mask.shape)
  if state_position_map is None or state_position_map.shape != mask.shape:
    return mask[0]
  mapped = state_position_map >= 0
  if state_lengths is not None:
    mapped = mapped & (state_position_map < state_lengths[:, None])
  here = jnp.where(
    mapped,
    jnp.take_along_axis(mask, jnp.clip(state_position_map, 0), axis=1),
    0,
  )
  return jnp.where(mapped[0], here[0], jnp.max(here, axis=0)).astype(mask.dtype)


def takes_presence(stage_set: object) -> bool:
  """Whether the fusion over states is a mean that can be told which states have a position."""
  return bool(getattr(getattr(stage_set, "logit_transform", None), "accepts_present", False))


def mean_state_lengths(
  state_lengths: Int[Array, " states"] | None,
  *,
  strategy_takes_presence: bool,
  gap_averaging: str | None,
) -> Int[Array, " states"] | None:
  """``state_lengths`` if padding is to count as absent, else ``None``.

  It does for a mean over the states that have a position. A product over states and
  ``gap_averaging="all_states"`` keep the first state's mask.
  """
  if gap_averaging == "all_states" or not strategy_takes_presence:
    return None
  return state_lengths


def unpadded_lengths(atom_mask: object) -> np.ndarray | None:
  """``(S,)`` length of each structure in a padded batch, from its atom mask.

  Padding and an unresolved residue both have ``mask == 0``. A parsed residue has at least one
  atom, and a padded row has none, so a structure ends at its last residue with an atom.
  ``None`` if there is no atom mask to read.

  Parameters
  ----------
  atom_mask : array, shape (S, L, A) or (S, L), or None
      Per-atom presence, padded to a common length.
  """
  if atom_mask is None:
    return None
  atoms = np.asarray(atom_mask)
  held = atoms.reshape(atoms.shape[0], atoms.shape[1], -1).any(axis=2)
  return np.where(held.any(axis=1), held.shape[1] - np.argmax(held[:, ::-1], axis=1), 0).astype(
    np.int32,
  )
