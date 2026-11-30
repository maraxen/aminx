"""Load a pinned FrustraMPNN ``.eqx.zst`` archive.

The archive is the full Equinox tree, ProteinMPNN trunk included. The sibling
``<stem>.manifest.json`` records ``artifact_sha256`` of that archive. This is the
same check ``scripts/parity/frustrampnn_parity_v2.py`` performs before deserialising;
that script stays on its own copy so the merged Ring 0 record remains reproducible.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import zstandard as zstd

from aminx.families.frustra_mpnn.model import FrustraMPNN, cast_floating
from aminx.io.weights import verify_pinned_file


def _manifest_path(archive: Path) -> Path:
  """Sibling manifest the parity loader expects next to ``<id>.eqx.zst``."""
  return archive.with_name(archive.name.removesuffix(".eqx.zst") + ".manifest.json")


def _floating_dtype(dtype: str) -> jnp.dtype:
  """Map a FrustraMPNN dtype name to a JAX floating dtype."""
  if dtype == "float64":
    return jnp.float64
  if dtype == "float32":
    return jnp.float32
  msg = f"Unknown FrustraMPNN dtype: {dtype!r}"
  raise ValueError(msg)


def load_frustra_mpnn_eqx(
  path: str | Path,
  *,
  dtype: str,
  subtract_mut: bool = False,
  expected_artifact_sha: str | None = None,
) -> FrustraMPNN:
  """Deserialise ``path`` after checking its sibling manifest and archive sha256.

  Parameters
  ----------
  path : str | Path
    ``.eqx.zst`` archive. The manifest must sit beside it.
  dtype : str
    ``"float32"`` or ``"float64"``. Leaves are deserialised at float32, then cast.
  subtract_mut : bool, optional
    Static flag of the returned model. The archive holds leaves only, so static fields
    come from the skeleton built here (``eqx.tree_at`` cannot change a static field).
  expected_artifact_sha : str | None, optional
    When set, :func:`aminx.io.weights.verify_pinned_file` must accept the archive
    before the manifest check.

  Returns
  -------
  FrustraMPNN
    Loaded model at ``dtype``.

  Raises
  ------
  ValueError
    The manifest is missing or its ``artifact_sha256`` does not match the archive,
    or ``expected_artifact_sha`` does not match.
  """
  archive = Path(path)
  _floating_dtype(dtype)
  if not archive.is_file():
    msg = f"FrustraMPNN archive not found: {archive}"
    raise ValueError(msg)
  if expected_artifact_sha is not None:
    verify_pinned_file(archive, expected_artifact_sha, what="FrustraMPNN archive")

  manifest_path = _manifest_path(archive)
  if not manifest_path.is_file():
    msg = f"Manifest missing for {archive}: expected {manifest_path}"
    raise ValueError(msg)
  manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
  payload = archive.read_bytes()
  digest = hashlib.sha256(payload).hexdigest()
  recorded = manifest.get("artifact_sha256")
  if digest != recorded:
    msg = f"FrustraMPNN archive sha256 {digest} != manifest artifact_sha256 {recorded}"
    raise ValueError(msg)

  raw = zstd.ZstdDecompressor().decompress(payload)
  skeleton = cast_floating(
    FrustraMPNN(key=jax.random.PRNGKey(0), subtract_mut=subtract_mut),
    jnp.float32,
  )
  loaded = eqx.tree_deserialise_leaves(io.BytesIO(raw), skeleton)
  return cast_floating(loaded, _floating_dtype(dtype))
