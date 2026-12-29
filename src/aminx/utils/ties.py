"""Weighted-mean combination of the logits of tied positions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
  from jaxtyping import Array, Bool, Float


def tie_weighted_mean(
  logits: Float[Array, "positions aa"],
  members: Bool[Array, " positions"],
  weights: Float[Array, " positions"],
) -> Float[Array, " aa"]:
  """Weighted mean of the logits of one tie group: ``sum(w_i * l_i) / n``.

  The divisor is the group size ``n``, not ``sum(w)``, so weights may be negative (design
  against a position) or sum to zero. This is how ``tied_sample`` of the original
  ProteinMPNN code combines tied positions, with ``tied_beta`` as ``w``. Pass logits without
  bias; the caller adds the bias of one position (the highest index) to the result.
  """
  scale = jnp.where(members, weights, 0.0)[:, None]
  return jnp.sum(scale * logits, axis=0) / jnp.maximum(jnp.sum(members), 1)


def last_member(members: Bool[Array, " positions"]) -> jax.Array:
  """Highest index at which ``members`` is true (the last index if none is)."""
  return members.shape[0] - 1 - jnp.argmax(members[::-1])
