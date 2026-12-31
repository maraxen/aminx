"""Find the parameters a weight file did not supply.

A converter builds a randomly initialised model and overwrites what the file holds. A tensor the
file lacks would keep its random value and load without error. Fill the model with NaN before
loading: whatever is still all NaN afterwards was not supplied.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


def mark_unsupplied[ModelT](model: ModelT) -> ModelT:
  """``model`` with every floating-point array leaf filled with NaN."""
  return jax.tree_util.tree_map(
    lambda leaf: jnp.full_like(leaf, jnp.nan) if eqx.is_inexact_array(leaf) else leaf,
    model,
  )


def unsupplied_leaves(model: object) -> list[str]:
  """Names of the floating-point leaves of ``model`` that are still entirely NaN."""
  flat, _ = jax.tree_util.tree_flatten_with_path(model)
  return [
    jax.tree_util.keystr(path)
    for path, leaf in flat
    if eqx.is_inexact_array(leaf) and leaf.size and np.isnan(np.asarray(leaf)).all()
  ]


def non_finite_leaves(model: object) -> list[str]:
  """Names of the floating-point leaves of ``model`` that hold NaN or infinity."""
  flat, _ = jax.tree_util.tree_flatten_with_path(model)
  return [
    jax.tree_util.keystr(path)
    for path, leaf in flat
    if eqx.is_inexact_array(leaf) and not np.isfinite(np.asarray(leaf)).all()
  ]


def restore_leaves[ModelT](model: ModelT, initial: ModelT, names: list[str]) -> ModelT:
  """``model`` with the named leaves taken from ``initial``; a bias becomes zeros."""
  wanted = set(names)
  flat, treedef = jax.tree_util.tree_flatten_with_path(model)
  originals = jax.tree_util.tree_leaves(initial)
  leaves = []
  for (path, leaf), original in zip(flat, originals, strict=True):
    name = jax.tree_util.keystr(path)
    if name not in wanted:
      leaves.append(leaf)
    else:
      leaves.append(jnp.zeros_like(original) if name.endswith(".bias") else original)
  return jax.tree_util.tree_unflatten(treedef, leaves)


def require_finite(model: object, what: str) -> None:
  """Raise ``ValueError`` naming the leaves of ``model`` that are not finite."""
  bad = non_finite_leaves(model)
  if bad:
    msg = f"{what} holds non-finite values in {len(bad)} tensors: {', '.join(bad[:10])}"
    raise ValueError(msg)
