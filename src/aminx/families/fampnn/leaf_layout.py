"""Load serialised FAMPNN leaves by name, and check them against a stored value.

``eqx.tree_serialise_leaves`` writes arrays in tree order without names. A change to the
module tree therefore breaks old files, and a reorder of equally shaped leaves would load
them silently wrong. The published FAMPNN files were written while ``GVPGraphEmbedding``
still had the two LayerNorms ``W_v_norm0`` and ``W_e_norm0``, which upstream FAMPNN does
not apply and which were removed afterwards. Upstream has no weights for them, so in the
published files they hold their initial values (weight one, bias zero): skipping them drops
no trained data. ``published_layout.json`` records the leaf
order of those files, so they are read by name. A published file is recognised by its
sha256, never by its shapes.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Mapping, Sequence
from importlib.resources import files
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


class PublishedFile(NamedTuple):
  """Layout name and check value of one published artifact."""

  layout: str
  digest: str


# Keys are the sha256 of the published ``.eqx.zst`` and of the ``.eqx`` inside it. Each digest
# is :func:`leaf_digest` of the tree as the code that wrote the file read it, without the
# removed LayerNorm leaves.
PUBLISHED_FILES: dict[str, PublishedFile] = {
  sha: PublishedFile(layout, digest)
  for layout, zst_sha, raw_sha, digest in (
    # fampnn_0_0
    (
      "full",
      "c0cd51925311c6f6756d6253968d8f5117904372304956a494d796427fb69cc9",
      "d361633c520448c3d65e6b14a89eeba8e59284d4f436ff6ee80963cf34c8cd92",
      "28860472179dd23e6cf17d4cca9c67eda910e8ff16bd4389c42079ea8493a914",
    ),
    # fampnn_0_3
    (
      "full",
      "ae73b3fb10d206bdf863469f109162129e84447a83b6004deda7618624274565",
      "88390f3550dcfae0967e0f199fb73125f31cad6b0419fa35c80cb1f01460223b",
      "901bd481a4404efe8431937f1a13e2e1d47c622eea340d8113ade4e026433d63",
    ),
    # fampnn_0_3_cath
    (
      "cath",
      "baacd18f6d3f554bdba2044255688ef4ca42a0bab8a851d5ec09625b50fa9463",
      "43c83980d37ab1ad11dfa55295619d6760d578dec75a7ab2c1862d5ce0cab35c",
      "fd6877fc0f2d9ddaffa54d2935fbe871ce294daca5bb04d78cbc2581ab44e7ea",
    ),
  )
  for sha in (zst_sha, raw_sha)
}

_REMOVED_SUFFIXES: dict[str, float] = {
  f".embed_graph.{norm}.scalar_norm.{leaf}": value
  for norm in ("W_v_norm0", "W_e_norm0")
  for leaf, value in (("weight", 1.0), ("bias", 0.0))
}


def published_leaf_names(layout: str) -> list[str]:
  """Leaf names, in file order, of a published layout.

  Parameters
  ----------
  layout : str
    ``"full"`` or ``"cath"``.

  Returns
  -------
  list[str]
    One name per array in the file.
  """
  text = files("aminx.families.fampnn").joinpath("published_layout.json").read_text("utf-8")
  return json.loads(text)[layout]


def named_leaves(tree: object) -> dict[str, np.ndarray]:
  """Array leaves of ``tree`` keyed by their path, in tree order.

  Parameters
  ----------
  tree : object
    Any pytree.

  Returns
  -------
  dict[str, np.ndarray]
    Path to array.
  """
  flat, _ = jax.tree_util.tree_flatten_with_path(tree)
  return {
    jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf in flat if eqx.is_array(leaf)
  }


def leaf_digest(leaves: Mapping[str, np.ndarray]) -> str:
  """sha256 over name, dtype, shape and bytes of every leaf, in name order.

  Parameters
  ----------
  leaves : Mapping[str, np.ndarray]
    Name to array.

  Returns
  -------
  str
    Hex digest.
  """
  digest = hashlib.sha256()
  for name in sorted(leaves):
    array = np.asarray(leaves[name])
    digest.update(f"{name}\0{array.dtype.str}\0{array.shape}\0".encode())
    digest.update(array.tobytes())
  return digest.hexdigest()


def load_leaves_by_name[ModelT](
  data: bytes,
  skeleton: ModelT,
  names: Sequence[str],
  *,
  digest: str,
) -> ModelT:
  """Fill ``skeleton`` from serialised ``data`` whose arrays are called ``names``, in order.

  Refuses (``ValueError``) unless the file holds exactly ``len(names)`` arrays, the names are
  those of ``skeleton`` plus at most the removed LayerNorms (which must still hold their
  initial values, weight one and bias zero), every array is non-empty and finite with the skeleton's shape and dtype, and
  :func:`leaf_digest` of the result equals ``digest``.

  Parameters
  ----------
  data : bytes
    The uncompressed ``.eqx`` contents.
  skeleton : ModelT
    Model giving the names, shapes and dtypes wanted.
  names : Sequence[str]
    Name of each array in ``data``, in file order.
  digest : str
    Expected :func:`leaf_digest` of the model's leaves.

  Returns
  -------
  ModelT
    ``skeleton`` with every array leaf taken from ``data``.
  """
  flat, treedef = jax.tree_util.tree_flatten_with_path(skeleton)
  wanted = {jax.tree_util.keystr(path): leaf for path, leaf in flat if eqx.is_array(leaf)}
  if len(set(names)) != len(names):
    msg = "leaf names are not unique"
    raise ValueError(msg)

  stream = io.BytesIO(data)
  found: dict[str, np.ndarray] = {}
  for name in names:
    try:
      found[name] = np.load(stream, allow_pickle=False)
    except (EOFError, ValueError) as exc:
      msg = f"file ends or is damaged at leaf {name}: {exc}"
      raise ValueError(msg) from exc
  if stream.read(1):
    msg = f"file holds more than the {len(names)} leaves of its layout"
    raise ValueError(msg)

  missing = sorted(set(wanted) - set(found))
  if missing:
    msg = f"file lacks {len(missing)} leaves of the model, e.g. {missing[:3]}"
    raise ValueError(msg)
  for name in sorted(set(found) - set(wanted)):
    initial = next((v for s, v in _REMOVED_SUFFIXES.items() if name.endswith(s)), None)
    array = found.pop(name)
    if initial is None:
      msg = f"file holds a leaf the model has no place for: {name}"
      raise ValueError(msg)
    if array.size == 0 or not np.all(array == initial):
      msg = f"removed LayerNorm leaf {name} does not hold its initial value {initial}; skipping it would drop data"
      raise ValueError(msg)

  for name, like in wanted.items():
    array = found[name]
    if array.shape != like.shape or array.dtype != like.dtype:
      msg = f"{name}: file has {array.dtype}{array.shape}, model needs {like.dtype}{like.shape}"
      raise ValueError(msg)
    if array.size == 0 or not np.isfinite(array).all():
      msg = f"{name}: empty or non-finite"
      raise ValueError(msg)
  actual = leaf_digest(found)
  if actual != digest:
    msg = f"leaf check value is {actual}, expected {digest}: leaves are swapped or altered"
    raise ValueError(msg)

  leaves = [
    jnp.asarray(found[jax.tree_util.keystr(path)]) if eqx.is_array(leaf) else leaf
    for path, leaf in flat
  ]
  return jax.tree_util.tree_unflatten(treedef, leaves)
