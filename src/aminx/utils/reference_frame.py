"""Which reference positions hold a residue, when states are stored in other numberings."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp

if TYPE_CHECKING:
  from jaxtyping import Array, Float, Int


def reference_residue_mask(
  mask: Float[Array, "states positions"],
  state_position_map: Int[Array, "states positions"] | None,
) -> Float[Array, " positions"]:
  """``(L,)`` residue mask in reference order.

  Sequences and fused logits are in reference order, while ``mask[s]`` is in state ``s``'s own.
  A position takes the mask of the first state's residue there; where the first state has none
  (``-1``), it counts if any state has a residue there. A first state that is in reference order
  therefore gives its own mask. Without a map, or with one of another width, the first state's
  mask is returned (``realign`` rejects the latter itself).
  """
  if mask.ndim == 1:
    return mask
  if state_position_map is None or state_position_map.shape != mask.shape:
    return mask[0]
  here = jnp.where(
    state_position_map >= 0,
    jnp.take_along_axis(mask, jnp.clip(state_position_map, 0), axis=1),
    0,
  )
  return jnp.where(state_position_map[0] >= 0, here[0], jnp.max(here, axis=0)).astype(mask.dtype)
