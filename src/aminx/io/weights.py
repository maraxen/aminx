"""Unified loader for Aminx weights from Hugging Face Hub or local path."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.nn.initializers as init
import zstandard as zstd
from huggingface_hub import hf_hub_download

from aminx.model import Aminx, PrxteinLigandMPNN
from aminx.model.packer import Packer

HF_REPO_ID = "maraxen/aminx"

# Pinned so a code pin implies a WEIGHTS pin. The built wheel ships no
# ``model_params/*.eqx.zst``, so without this the checkpoint bytes are whatever the Hub's
# default branch happens to serve, and two machines can run different weights while reporting
# an identical aminx version. Bump deliberately, together with the consumer-side manifest.
# Override for a checkpoint newer than the pin via ``AMINX_WEIGHTS_REVISION``.
#
# aa80d0fd (2026-09-30) regenerated the ligand and membrane checkpoints with the reference bias
# layout (#162, #163). That LAYOUT CHANGED, so code from before that change cannot load these
# files; it stays correct only by pinning the previous revision, 25fb7f6e985724dee7471c3bc18522fe33b9228e.
#
# d9a84e79 (2026-10-14) only ADDED files: the 18 PottsMPNN / LASErMPNN / ProtonPottsMPNN family
# artifacts and manifests pinned by ``family_weights.json`` (#1 on the Hub repo), plus a notice, a
# model-card section and a ``.gitattributes`` rule. Verified against the Hub: all 15 weight files
# present at aa80d0fd are byte-identical here, so this pin loads the same MPNN weights as before
# and code on the aa80d0fd layout stays compatible with it.
#
# c47a40c4 (2026-10-26) only ADDED files: the 16 Tier 1/2/3 MPNN variant checkpoints
# (abmpnn_v_48_020, hypermpnn_v_48_{002,010,020,030}, cyclicmpnn_v_48_010, ca_v_48_{002,010,020},
# thermo_mpnn_v1_default, thermo_mpnn_v2_ens{1,2,3}, thermo_mpnn_d_ens{1,2,3}) plus updated
# NOTICE-weights.md and README.md. All prior MPNN and family weights remain byte-identical.
#
# 5ff5cf16 (2026-10-27) only ADDED files: the 4 AntiBMPNN checkpoints
# (antibmpnn_v_48_{000,010,020,030}.eqx.zst), 8 Caliby checkpoints + manifests,
# 3 FAMPNN checkpoints + manifests, and 7 ThermoMPNN manifests.
#
# DELIBERATELY NOT MOVED for 0.5.2 (2026-11-11): the Hub default branch has since gained
# ``megascale_default_la-true_esm-False_split1.eqx.zst``, which this pin omits. 0.5.2 is a bug-fix
# release and does not change which weights load; the file is listed in
# ``DELIBERATELY_NOT_PINNED`` in tests/io/test_pinned_revision_coverage.py. Re-pin when a release
# is meant to carry it.
HF_REVISION = "5ff5cf1643842ed8eb2d511d0281a5a0db14170e"

#: Env var naming a directory that is AUTHORITATIVE for weights when set. A missing file there
#: raises instead of silently falling through to the Hub -- the silent fallback is the defect
#: shape this exists to prevent.
WEIGHTS_DIR_ENV = "AMINX_WEIGHTS_DIR"
REVISION_ENV = "AMINX_WEIGHTS_REVISION"
#: Env var naming the hub-assets manifest that :func:`resolve_asset` reads.
HUB_ASSETS_MANIFEST_ENV = "AMINX_HUB_ASSETS_MANIFEST"
_MANIFEST_RELATIVE = Path("manifests") / "hub_assets.v1.json"
_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"
_LFS_POINTER_OID = re.compile(r"^oid sha256:([0-9a-f]{64})$", re.MULTILINE)
_WEIGHT_ASSET_PREFIX = "src/aminx/model_params/"

_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")

log = logging.getLogger(__name__)

NODE_FEATURES = 128
EDGE_FEATURES = 128
HIDDEN_FEATURES = 128
NUM_ENCODER_LAYERS = 3
NUM_DECODER_LAYERS = 3
VOCAB_SIZE = 21
LIGAND_DEFAULT_CHECKPOINT = "ligandmpnn_v_32_020_25"
# Dauparas reference LigandMPNN uses two alternating ligand-side / protein-side context blocks.
NUM_LIGAND_CONTEXT_LAYERS = 2
# Rebuild ``model_params/*.eqx.zst`` from ``.pt``: ``scripts/regenerate_packaged_eqx_zst.py``.

LEGACY_ALIAS_MAP = {
  ("original", "v_48_002"): "proteinmpnn_v_48_002.eqx.zst",
  ("original", "v_48_010"): "proteinmpnn_v_48_010.eqx.zst",
  ("original", "v_48_020"): "proteinmpnn_v_48_020.eqx.zst",
  ("original", "v_48_030"): "proteinmpnn_v_48_030.eqx.zst",
  ("soluble", "v_48_002"): "solublempnn_v_48_002.eqx.zst",
  ("soluble", "v_48_010"): "solublempnn_v_48_010.eqx.zst",
  ("soluble", "v_48_020"): "solublempnn_v_48_020.eqx.zst",
  ("soluble", "v_48_030"): "solublempnn_v_48_030.eqx.zst",
  ("abmpnn", "v_48_020"): "abmpnn_v_48_020.eqx.zst",
  ("antibmpnn", "v_48_000"): "antibmpnn_v_48_000.eqx.zst",
  ("antibmpnn", "v_48_010"): "antibmpnn_v_48_010.eqx.zst",
  ("antibmpnn", "v_48_020"): "antibmpnn_v_48_020.eqx.zst",
  ("antibmpnn", "v_48_030"): "antibmpnn_v_48_030.eqx.zst",
  ("hypermpnn", "v_48_002"): "hypermpnn_v_48_002.eqx.zst",
  ("hypermpnn", "v_48_010"): "hypermpnn_v_48_010.eqx.zst",
  ("hypermpnn", "v_48_020"): "hypermpnn_v_48_020.eqx.zst",
  ("hypermpnn", "v_48_030"): "hypermpnn_v_48_030.eqx.zst",
  ("cyclicmpnn", "v_48_010"): "cyclicmpnn_v_48_010.eqx.zst",
  ("ca", "v_48_002"): "ca_v_48_002.eqx.zst",
  ("ca", "v_48_010"): "ca_v_48_010.eqx.zst",
  ("ca", "v_48_020"): "ca_v_48_020.eqx.zst",
}

# (model_weights, model_version) pairs that are NOT published on the Hub. They are refused with a
# clear error instead of being aliased to another checkpoint, which would load different weights
# under the requested name.
UNPUBLISHED_CHECKPOINTS: dict[tuple[str, str], str] = {
  ("antibmpnn", "v_48_002"): (
    "antibmpnn v_48_002 is not published; the AntiBMPNN checkpoints are v_48_000, v_48_010, "
    "v_48_020 and v_48_030."
  ),
}

_BARE_VARIANT_DEFAULTS = {
  "abmpnn": "abmpnn_v_48_020.eqx.zst",
  "antibmpnn": "antibmpnn_v_48_000.eqx.zst",
  "hypermpnn": "hypermpnn_v_48_020.eqx.zst",
  "cyclicmpnn": "cyclicmpnn_v_48_010.eqx.zst",
  "ca": "ca_v_48_020.eqx.zst",
  "campnn": "ca_v_48_020.eqx.zst",
}

_IMPLICIT_DEFAULT_MODEL_VERSION = "v_48_020"


def _resolve_checkpoint_id(
  checkpoint_id: str | None = None,
  model_weights: str | None = "original",
  model_version: str | None = None,
) -> str:
  """Resolve ``(checkpoint_id, model_weights, model_version)`` to a checkpoint filename."""
  if checkpoint_id:
    bare = checkpoint_id.lower().removesuffix(".zst").removesuffix(".eqx")
    if bare in _BARE_VARIANT_DEFAULTS:
      checkpoint_id = _BARE_VARIANT_DEFAULTS[bare]

  version_was_positional = False
  # Support legacy API usage where checkpoint_id was named model_version
  if checkpoint_id and (
    "_v_" in checkpoint_id
    or "mpnn" in checkpoint_id
    or checkpoint_id.startswith(("ca_", "campnn_"))
  ):
    # Valid checkpoint id
    pass
  elif checkpoint_id and not model_version:
    # They passed 'v_48_020' into checkpoint_id
    model_version = checkpoint_id
    checkpoint_id = None
    version_was_positional = True

  if (
    model_weights
    and model_version
    and (model_weights, str(model_version)) in UNPUBLISHED_CHECKPOINTS
  ):
    raise ValueError(UNPUBLISHED_CHECKPOINTS[(model_weights, str(model_version))])

  if not checkpoint_id:
    weights_key = model_weights.lower() if isinstance(model_weights, str) else None
    if weights_key in _BARE_VARIANT_DEFAULTS:
      variant_key = "ca" if weights_key == "campnn" else weights_key
      version_str = str(model_version) if model_version is not None else None
      if version_str is None:
        checkpoint_id = _BARE_VARIANT_DEFAULTS[weights_key]
      else:
        filename = LEGACY_ALIAS_MAP.get((variant_key, version_str))
        if filename is not None:
          checkpoint_id = filename
        elif version_str == _IMPLICIT_DEFAULT_MODEL_VERSION and not version_was_positional:
          checkpoint_id = _BARE_VARIANT_DEFAULTS[weights_key]
        else:
          available = sorted(ver for (w, ver) in LEGACY_ALIAS_MAP if w == variant_key)
          msg = (
            f"Checkpoint version {version_str!r} is not available for "
            f"model_weights={model_weights!r}; available versions: {available}"
          )
          raise ValueError(msg)
    elif model_weights and model_version:
      filename = LEGACY_ALIAS_MAP.get((model_weights, str(model_version)))
      checkpoint_id = filename or f"{model_weights}_{model_version}.eqx.zst"
    else:
      checkpoint_id = "proteinmpnn_v_48_020.eqx.zst"

  return checkpoint_id


def get_topology_for_checkpoint(checkpoint_id: str) -> dict[str, int | bool | str]:
  """Infer model topology and type from the checkpoint filename/id."""
  topology = {
    "k_neighbors": 48,
    "num_positional_embeddings": 32,
    "atom_context_num": 16,
    "physics_feature_dim": 0,
    "model_type": "protein",
    "cyclic": False,
  }

  name = checkpoint_id.lower()

  # CyclicMPNN checkpoints wrap intra-chain sequence offsets (head-to-tail cyclic peptides).
  # The flag is a static field of the skeleton, so it must be set at construction time.
  if "cyclicmpnn" in name:
    topology["cyclic"] = True

  if "v_32" in name:
    topology["k_neighbors"] = 32
    topology["num_positional_embeddings"] = 16
  elif "v_30" in name:
    topology["k_neighbors"] = 30
    topology["num_positional_embeddings"] = 16
  elif "v_48" in name:
    topology["k_neighbors"] = 48
    topology["num_positional_embeddings"] = 32

  if "ligandmpnn_sc" in name or "_sc_" in name:
    topology["model_type"] = "packer"
    topology["num_positional_embeddings"] = 16
  elif "ligandmpnn" in name:
    topology["model_type"] = "ligand"
    topology["num_positional_embeddings"] = 32
  elif (
    name.startswith(("ca_", "campnn_"))
    or "_ca_" in name
    or name.removesuffix(".zst").removesuffix(".eqx") in ("ca", "campnn")
  ):
    topology["model_type"] = "ca"
  elif "membrane" in name:
    topology["physics_feature_dim"] = 3

  if topology["model_type"] in ("ligand", "packer"):
    parts = name.split("_")
    if len(parts) >= 2:
      try:
        last_part = parts[-1].replace(".eqx", "").replace(".zst", "")
        if last_part.isdigit() and int(last_part) not in [32, 48, 30]:
          topology["atom_context_num"] = int(last_part)
      except ValueError:
        pass

  return topology


@dataclass(frozen=True)
class WeightProvenance:
  """Which checkpoint bytes a process actually loads, and what they hash to.

  The built wheel carries no ``model_params/*.eqx.zst``, so the aminx version pin does NOT
  determine the weights. Record ``sha256`` alongside the version in any result whose numbers
  depend on them.
  """

  filename: str
  source: str
  """``"packaged"`` if read from ``aminx.model_params``, ``"hub"`` if downloaded, ``"tree"`` if a
  source-checkout file named in the hub-assets manifest (see :func:`resolve_asset`)."""
  path: str
  sha256: str
  hub_repo_id: str | None = None
  hub_revision: str | None = None
  """Resolved snapshot commit when ``source == "hub"``. ``None`` if it could not be read."""


def _env_or_none(name: str) -> str | None:
  """Read an env var, treating set-but-blank as a configuration ERROR rather than as unset.

  ``FOO=`` is almost always an unset variable interpolated into a shell, CI or Docker env.
  Silently ignoring it would reproduce exactly the failure these settings exist to prevent --
  a weight source that changes with no signal -- so it fails closed instead.
  """
  raw = os.environ.get(name)
  if raw is None:
    return None
  value = raw.strip()
  if not value:
    msg = (
      f"{name} is set but blank ({raw!r}). Refusing to guess: a blank value is almost always "
      f"an unset variable interpolated into an environment, and silently ignoring it would "
      f"change the weight source with no signal. Unset {name}, or give it a real value."
    )
    raise ValueError(msg)
  return value


def normalise_checkpoint_filename(name: str) -> str:
  """Return the on-disk filename for a checkpoint id.

  Callers hold the BARE id (``"proteinmpnn_v_48_020"``) -- it is what ``--checkpoint-id`` and
  every spec file carry. Normalising only inside :func:`load_weights` meant
  :func:`weight_provenance` received the bare id and 404'd for a file that was sitting on
  disk, so this lives where every entry point reaches it. Idempotent.
  """
  return name if name.endswith(".zst") else f"{name}.eqx.zst"


def _reject_unsafe_filename(filename: str) -> None:
  """Reject a checkpoint name that would escape whatever directory it is joined to.

  ``Path("/pinned") / "/etc/passwd"`` is ``/etc/passwd`` under pathlib join semantics, and
  ``checkpoint_id`` reaches here unmodified from the CLI and from shared spec files.
  """
  candidate = Path(filename)
  if candidate.is_absolute() or ".." in candidate.parts:
    msg = (
      f"checkpoint filename {filename!r} must be a plain name relative to the weights "
      f"directory; absolute paths and '..' are rejected because they escape it."
    )
    raise ValueError(msg)


def _lfs_pointer_oid(path: str | Path) -> str | None:
  """The ``oid sha256:`` digest an LFS pointer file names, or ``None`` if it has none."""
  match = _LFS_POINTER_OID.search(Path(path).read_text(encoding="ascii", errors="replace"))
  return match.group(1) if match else None


def _manifest_or_none() -> tuple[dict[str, Any], Path] | None:
  """The hub-assets manifest, or ``None`` when no layer supplies one (a built wheel).

  Only the *absence* of a manifest is tolerated. A manifest that exists but cannot be read, or
  has the wrong schema, raises: silently dropping to the unverified route would hide it.
  """
  try:
    return load_hub_assets_manifest()
  except FileNotFoundError:
    return None


def _resolve_via_manifest(
  filename: str,
  packaged_pointer: Path | None,
) -> tuple[str, str, str, str | None] | None:
  """Resolve ``filename`` through :func:`resolve_asset`, or ``None`` to use the legacy route.

  Returns ``None`` when there is no manifest, the checkpoint is not a manifest row, or the row
  has no complete Hub record, so a wheel install and an unlisted checkpoint behave as before.
  A row marked ``dest=drop`` is refused: it was removed on purpose, so the legacy Hub route must
  not quietly serve it.

  A packaged LFS pointer is checked against the manifest first: its ``oid`` names the content
  the checkout was made for, and a manifest that disagrees means the two drifted apart. Falling
  through to the Hub would then fetch a file nobody asked for.
  """
  loaded = _manifest_or_none()
  if loaded is None:
    return None
  doc, manifest_path = loaded
  repo_path = f"{_WEIGHT_ASSET_PREFIX}{filename}"
  entry = next((a for a in doc["assets"] if repo_path in a["paths"]), None)
  if entry is None:
    return None
  if entry["dest"] == "drop":
    msg = (
      f"{repo_path!r} is marked dest=drop ({entry['decision']}) in {manifest_path}: "
      f"{entry['rationale']} Refusing to resolve it."
    )
    raise ValueError(msg)
  if entry["dest"] != "hub":
    return None
  if not all(entry.get(k) for k in ("hf_repo", "hf_path", "hf_revision", "hf_sha256")):
    return None
  if packaged_pointer is not None:
    oid = _lfs_pointer_oid(packaged_pointer)
    if oid is None:
      msg = (
        f"{packaged_pointer} starts like a Git LFS pointer but has no valid 'oid sha256:' line, "
        "so it cannot be checked against the hub-assets manifest. Refusing to fall through to "
        "the Hub on a pointer that names no content; run `git lfs pull` or repair the file."
      )
      raise ValueError(msg)
    if oid != entry["lfs_sha256"]:
      msg = (
        f"{packaged_pointer} is an LFS pointer for sha256 {oid}, but the hub-assets manifest "
        f"{manifest_path} lists {repo_path} as {entry['lfs_sha256']}. The checkout and the "
        "manifest disagree about which file this is; regenerate the manifest or update the "
        "checkout rather than fetching either copy."
      )
      raise ValueError(msg)
  # tree=False: a real packaged file was already handled (and returned) by the caller, so the
  # tree copy has nothing to add here, and resolve_asset's default root (the manifest's
  # grandparent) is only the repo for a <repo>/manifests/ layout. With an
  # AMINX_HUB_ASSETS_MANIFEST elsewhere it would search an unrelated tree and could refuse a
  # colliding file instead of using the Hub copy.
  record = resolve_asset(repo_path, manifest_path=manifest_path, tree=False)
  return record.source, record.path, record.sha256, record.hub_repo_id


def _resolve_weight_path(
  filename: str,
  *,
  normalise: bool = True,
  revision: str | None = None,
) -> tuple[str, str]:
  """Return ``(source, path)`` for ``filename``; see :func:`_resolve_weight` for the rules."""
  source, path, _expected, _repo = _resolve_weight(filename, normalise=normalise, revision=revision)
  return source, path


def _resolve_weight(
  filename: str,
  *,
  normalise: bool = True,
  revision: str | None = None,
) -> tuple[str, str, str | None, str | None]:
  """Return ``(source, path, expected_sha256, hub_repo_id)`` for ``filename``.

  Packaged resource first, then the Hub. ``expected_sha256`` is the digest the manifest vouches
  for when resolution went through the hub-assets manifest (see :func:`_resolve_via_manifest`),
  else ``None``. A caller that reads the file should hash the bytes it deserialises against it,
  so the verified bytes and the loaded bytes are the same bytes. ``hub_repo_id`` is the
  repository the manifest says the file came from, else ``None`` (the legacy route's repo is
  :data:`HF_REPO_ID`).

  Single source of truth for the resolution ORDER. Both :func:`_load_weight_bytes` and
  :func:`weight_provenance` go through here, so a provenance record can never describe a
  different file from the one that was loaded.

  Order: an authoritative ``AMINX_WEIGHTS_DIR`` (fails closed), then packaged resources, then
  the hub-assets manifest when one is available and no revision override is in play, then the
  Hub at the global pin. Hub revision precedence is the per-row ``revision`` argument, then
  ``AMINX_WEIGHTS_REVISION``, then :data:`HF_REVISION`. A per-row revision that overrides a
  set ``AMINX_WEIGHTS_REVISION`` is logged. Callers other than family-checkpoint resolution
  pass ``revision=None`` and keep the env-or-global behaviour.

  SCOPE, and it is narrower than it looks. This governs resolution from a ``checkpoint_id``.
  It does NOT govern :func:`load_weights`/:func:`load_model`'s ``local_path`` argument --
  exposed as ``--model-local-path`` and as ``RunSpecification.model_local_path`` -- which
  opens the file it is given directly and by design. ``AMINX_WEIGHTS_DIR`` is therefore
  authoritative for checkpoint-id resolution, not for every route by which weights can enter
  the process; :func:`load_weights` warns when both are supplied so the override is never
  silent.
  """
  _reject_unsafe_filename(filename)
  # ``normalise=False`` is for family artifacts, whose filenames are exact (``<id>.eqx``) and
  # must not gain the MPNN ``.eqx.zst`` suffix.
  if normalise:
    filename = normalise_checkpoint_filename(filename)
  explicit_dir = _env_or_none(WEIGHTS_DIR_ENV)
  # Validated here rather than at the point of use: resolution short-circuits on the packaged
  # branch, so a blank AMINX_WEIGHTS_REVISION would otherwise go unchecked on exactly the path
  # most installs take, and only surface once something reached the Hub.
  # Precedence: per-row revision > REVISION_ENV > HF_REVISION.
  env_revision = _env_or_none(REVISION_ENV)
  hub_revision = revision if revision is not None else env_revision or HF_REVISION
  if explicit_dir:
    candidate = Path(explicit_dir) / filename
    if not candidate.is_file():
      msg = (
        f"{WEIGHTS_DIR_ENV}={explicit_dir!r} is set and is authoritative for checkpoint-id "
        f"resolution, but {filename!r} is not in it. Refusing to fall back to packaged "
        f"resources or the Hub: a silent change of weight source is the failure this setting "
        f"exists to prevent. Place the file there, or unset {WEIGHTS_DIR_ENV}."
      )
      raise FileNotFoundError(msg)
    if is_lfs_pointer(candidate):
      msg = (
        f"{WEIGHTS_DIR_ENV}={explicit_dir!r} holds {filename!r} as a Git LFS pointer, not "
        f"weights. The directory is authoritative, so aminx will not fall back to the Hub: run "
        f"`git lfs pull` there or point {WEIGHTS_DIR_ENV} at real files."
      )
      raise ValueError(msg)
    return "explicit_dir", str(candidate), None, None

  packaged_pointer: Path | None = None
  try:
    resource_path = files("aminx.model_params").joinpath(filename)
    # ``str()`` on a Traversable is only openable when it is backed by a real file. Check that
    # here rather than returning a path the caller cannot read: a zip/egg import yields a
    # Traversable whose ``is_file()`` is True but whose string form is not a filesystem path,
    # and falling through to the Hub is recoverable where an unhandled read error is not.
    if resource_path.is_file():
      packaged = Path(str(resource_path))
      if packaged.is_file():
        if is_lfs_pointer(packaged):
          packaged_pointer = packaged
          # An unsmudged checkout (git-lfs missing, GIT_LFS_SKIP_SMUDGE, or lfs: false in CI)
          # leaves a ~130-byte pointer here. Treating it as the weights is the 0.5.3 failure.
          log.warning(
            "packaged %s is an unsmudged Git LFS pointer, not weights; falling through to the Hub",
            filename,
          )
        else:
          return "packaged", str(packaged), None, None
  except (TypeError, ModuleNotFoundError, OSError) as exc:
    # Logged, not swallowed. Falling through to the Hub is the right recovery when the Hub is
    # reachable, but on an air-gapped compute node it turns a local, fixable PermissionError
    # into an opaque "Hub unreachable" failure with no breadcrumb back to the real cause.
    log.debug("packaged lookup failed for %s, falling through to the Hub: %r", filename, exc)

  if revision is not None and env_revision is not None:
    log.info(
      "per-row Hub revision %s overrides %s=%s for %s",
      revision,
      REVISION_ENV,
      env_revision,
      filename,
    )
  # The manifest pins each file at the commit it was uploaded in, which is not always the global
  # HF_REVISION. An explicit revision (per-row or AMINX_WEIGHTS_REVISION) is the caller choosing
  # a snapshot, so it keeps the legacy route; so do family artifacts (normalise=False).
  if normalise and revision is None and env_revision is None:
    via_manifest = _resolve_via_manifest(filename, packaged_pointer)
    if via_manifest is not None:
      return via_manifest
  log.info(
    "Resolving %s from %s at %s (cached after first use)",
    filename,
    HF_REPO_ID,
    hub_revision,
  )
  return (
    "hub",
    hf_hub_download(repo_id=HF_REPO_ID, filename=filename, revision=hub_revision),
    None,
    None,
  )


def _hub_revision_from_path(path: str) -> str | None:
  """Read the snapshot commit out of a Hub cache path, or ``None`` if absent.

  The cache layout is ``.../snapshots/<commit>/<filename>``. Returns ``None`` rather than
  raising when the layout differs, so provenance recording never breaks weight loading.
  """
  parts = Path(path).parts
  if "snapshots" not in parts:
    return None
  # Search from the RIGHT. `list.index` finds the first match, and a cache root that itself
  # contains a "snapshots" component (HF_HOME on shared scratch, say) would then yield the
  # wrong element -- a confidently-wrong revision is worse than None, because it looks real.
  index = len(parts) - 1 - parts[::-1].index("snapshots") + 1
  if index >= len(parts):
    return None
  candidate = parts[index]
  if not _COMMIT_SHA.fullmatch(candidate):
    log.warning(
      "cache path %r does not name a commit sha where one was expected (%r); recording the "
      "revision as unknown rather than guessing",
      path,
      candidate,
    )
    return None
  return candidate


def weight_provenance(filename: str) -> WeightProvenance:
  """Identify the checkpoint bytes this process would load for ``filename``.

  Resolves through the same path as :func:`_load_weight_bytes`, so the record describes the
  file that actually executes **for the checkpoint-id route**.

  It does NOT describe a run that supplied ``local_path`` / ``--model-local-path``, nor one
  that resolved through ``checkpoint_registry_path`` (which reaches the loader as a
  ``local_path``). Those routes bypass resolution by design; both log when taken.
  """
  source, path, _expected, repo_id = _resolve_weight(filename)
  digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
  return WeightProvenance(
    # The NORMALISED name, so the record is unambiguous whether the caller passed a bare
    # checkpoint id or a full filename.
    filename=normalise_checkpoint_filename(filename),
    source=source,
    path=str(path),
    sha256=digest,
    # The repo the manifest named when resolution went through it, else the legacy pin's repo.
    hub_repo_id=(repo_id or HF_REPO_ID) if source == "hub" else None,
    hub_revision=_hub_revision_from_path(path) if source == "hub" else None,
  )


def _load_weight_bytes(filename: str) -> bytes:
  """Return raw bytes for a weight file, trying local resources before HF Hub.

  When resolution went through the hub-assets manifest, the bytes returned are hashed against
  the digest it vouched for. They are read once and that same buffer is returned, so a file that
  changes between verification and loading cannot be deserialised unverified.
  """
  _, path, expected, _repo = _resolve_weight(filename)
  data = Path(path).read_bytes()
  if expected is not None:
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
      msg = (
        f"{filename!r} at {path} has sha256 {digest}, but the hub-assets manifest pins "
        f"{expected}. Refusing to load it: the file changed after it was resolved."
      )
      raise ValueError(msg)
  return data


def load_weights(
  checkpoint_id: str | None = None,
  skeleton: eqx.Module | None = None,
  key: jax.Array | None = None,
  local_path: str | None = None,
) -> eqx.Module:
  """Load weights into a skeleton from internal resources or local path."""
  if checkpoint_id is None and local_path is None:
    if skeleton is None:
      msg = "skeleton is required for reinitialization"
      raise ValueError(msg)
    if key is None:
      key = jax.random.PRNGKey(0)

    params, static = eqx.partition(skeleton, eqx.is_inexact_array)
    param_leaves = jax.tree_util.tree_leaves(params)
    keys = jax.random.split(key, len(param_leaves))

    def initialize_param(param: jax.Array, key: jax.Array) -> jax.Array:
      shape = param.shape
      if len(shape) >= 2:
        return init.glorot_normal()(key, shape, param.dtype)
      return init.normal(stddev=0.01)(key, shape, param.dtype)

    initialized_leaves = [initialize_param(p, k) for p, k in zip(param_leaves, keys, strict=True)]
    new_params = jax.tree_util.tree_unflatten(
      jax.tree_util.tree_structure(params),
      initialized_leaves,
    )
    return eqx.combine(new_params, static)

  if local_path:
    # ALWAYS announced, not only when AMINX_WEIGHTS_DIR is set. `checkpoint_registry_path`
    # (host/prep.py) also arrives here as local_path, typically with no env var in play, so
    # gating on the env var left the project's own registry route silent -- the exact failure
    # class this work exists to close.
    log.info(
      "weights loaded from an explicit local_path=%r; weight_provenance() does NOT describe "
      "this route, so recording which weights ran is the caller's responsibility here",
      local_path,
    )
    # Deliberately os.environ.get, not _env_or_none: this route does not USE the variable, so
    # a blank value has no wrong-weights consequence here and should not raise. It only means
    # there is no authoritative dir to warn about being overridden.
    if os.environ.get(WEIGHTS_DIR_ENV):
      log.warning(
        "local_path=%r overrides %s=%r. The env var is authoritative for CHECKPOINT-ID "
        "resolution only; an explicit local_path bypasses it by design. Recording which "
        "weights ran is the caller's responsibility on this route -- weight_provenance() "
        "does not describe it.",
        local_path,
        WEIGHTS_DIR_ENV,
        os.environ.get(WEIGHTS_DIR_ENV),
      )
    with Path(local_path).open("rb") as f:
      header = f.read(4)
      f.seek(0)
      if header == b"\x28\xb5\x2f\xfd":  # zstd magic number (little-endian)
        dctx = zstd.ZstdDecompressor()
        stream = io.BytesIO(dctx.decompress(f.read()))
        return eqx.tree_deserialise_leaves(stream, skeleton)
    return eqx.tree_deserialise_leaves(local_path, skeleton)
  filename = normalise_checkpoint_filename(checkpoint_id)

  data = _load_weight_bytes(filename)
  dctx = zstd.ZstdDecompressor()
  stream = io.BytesIO(dctx.decompress(data))
  return eqx.tree_deserialise_leaves(stream, skeleton)


def load_model(
  checkpoint_id: str | None = None,
  model_weights: str | None = "original",
  local_path: str | None = None,
  key: jax.Array | None = None,
  *,
  use_electrostatics: bool = False,
  use_vdw: bool = False,
  dropout_rate: float = 0.1,
  use_side_chain_context: bool = False,
  # legacy parameter for backwards compatibility
  model_version: str | None = None,
  ligand_l_chunk: int | None = None,
) -> eqx.Module:
  """Load a fully instantiated Aminx-family model with weights.

  Skeleton topology (ligand vs protein, ``k_neighbors``, etc.) is inferred from the
  logical **checkpoint_id** string after legacy normalization — not from the basename
  of ``local_path``. When using ``local_path`` for weight bytes, ``checkpoint_id``
  must still name the intended checkpoint family (for example ``ligandmpnn_v_32_020_25``)
  so the correct module class and hyperparameters are built before deserialization.

  **Keys:** ``key`` affects random initialization for skeleton creation.

  """
  if key is None:
    key = jax.random.PRNGKey(0)

  checkpoint_id = _resolve_checkpoint_id(
    checkpoint_id=checkpoint_id,
    model_weights=model_weights,
    model_version=model_version,
  )

  if not checkpoint_id.endswith(".zst") and not local_path:
    checkpoint_id = f"{checkpoint_id}.eqx.zst"

  # Topology always follows the logical checkpoint id (ligand vs protein, kNN, ...).
  # ``local_path`` may be a bare ``artifact.eqx`` filename with no family/version hints.
  topo = get_topology_for_checkpoint(checkpoint_id)

  physics_feature_dim = topo["physics_feature_dim"]
  if use_electrostatics or use_vdw:
    physics_feature_dim = (5 if use_electrostatics else 0) + (5 if use_vdw else 0)

  model_type = topo["model_type"]
  if model_type == "ligand":
    ligand_skeleton_kw: dict[str, int] = {}
    if ligand_l_chunk is not None:
      ligand_skeleton_kw["ligand_l_chunk"] = ligand_l_chunk
    skeleton = PrxteinLigandMPNN(
      node_features=NODE_FEATURES,
      edge_features=EDGE_FEATURES,
      hidden_features=HIDDEN_FEATURES,
      num_encoder_layers=NUM_ENCODER_LAYERS,
      num_decoder_layers=NUM_DECODER_LAYERS,
      k_neighbors=topo["k_neighbors"],
      atom_context_num=topo["atom_context_num"],
      num_positional_embeddings=topo["num_positional_embeddings"],
      num_context_layers=NUM_LIGAND_CONTEXT_LAYERS,
      ligand_mpnn_use_side_chain_context=use_side_chain_context,
      **ligand_skeleton_kw,
      key=key,
    )
  elif model_type == "packer":
    skeleton = Packer(
      node_features=NODE_FEATURES,
      edge_features=EDGE_FEATURES,
      hidden_dim=HIDDEN_FEATURES,
      num_encoder_layers=NUM_ENCODER_LAYERS,
      num_decoder_layers=NUM_DECODER_LAYERS,
      top_k=topo["k_neighbors"],
      atom_context_num=topo["atom_context_num"],
      num_positional_embeddings=topo["num_positional_embeddings"],
      key=key,
    )
  else:
    skeleton = Aminx(
      node_features=NODE_FEATURES,
      edge_features=EDGE_FEATURES,
      hidden_features=HIDDEN_FEATURES,
      physics_feature_dim=physics_feature_dim if physics_feature_dim > 0 else None,
      num_encoder_layers=NUM_ENCODER_LAYERS,
      num_decoder_layers=NUM_DECODER_LAYERS,
      vocab_size=VOCAB_SIZE,
      k_neighbors=topo["k_neighbors"],
      num_positional_embeddings=topo["num_positional_embeddings"],
      dropout_rate=dropout_rate,
      ca_only=(model_type == "ca"),
      cyclic=bool(topo["cyclic"]),
      key=key,
    )

  return load_weights(
    checkpoint_id=checkpoint_id,
    local_path=local_path,
    skeleton=skeleton,
  )


# --- Family checkpoints (PottsMPNN, ProtonPottsMPNN, LASErMPNN) --------------------------------
#
# These do not go through ``load_weights``: each family driver loads a raw ``.eqx`` artifact from
# ``model_local_path`` or a checkpoint registry. The table below lets a driver resolve one by
# ``checkpoint_id`` through the SAME order as the MPNN checkpoints (``AMINX_WEIGHTS_DIR``, then
# the Hub at :data:`HF_REVISION` or at the row's own revision), and it pins every artifact's
# sha256 so a changed or corrupted file is refused rather than loaded. The table is generated by
# ``scripts/weights/build_family_weights.py``; do not edit it by hand.

FAMILY_TABLE_RESOURCE = "family_weights.json"


# Per-row ``revision``: a global ``HF_REVISION`` bump rehashes every Hub-resolved campaign unit,
# because the unit input hash includes the checkpoint hub revision. A row that needs a newer Hub
# commit pins that commit here. The row's sha256 still decides whether the bytes are accepted.
@dataclass(frozen=True)
class FamilyCheckpoint:
  """One pinned family artifact: a raw ``.eqx``/``.eqx.zst`` plus optional JSON manifest, checksummed."""

  checkpoint_id: str
  family: str
  filename: str
  sha256: str
  manifest_filename: str | None = None
  manifest_sha256: str | None = None
  revision: str | None = None


def family_checkpoints() -> dict[str, FamilyCheckpoint]:
  """The pinned family checkpoint table, keyed by ``checkpoint_id``."""
  raw = json.loads(files("aminx.io").joinpath(FAMILY_TABLE_RESOURCE).read_text(encoding="utf-8"))
  return {
    entry["checkpoint_id"]: FamilyCheckpoint(
      checkpoint_id=entry["checkpoint_id"],
      family=entry["family"],
      filename=entry["filename"],
      sha256=entry["sha256"],
      manifest_filename=entry.get("manifest_filename"),
      manifest_sha256=entry.get("manifest_sha256"),
      revision=entry.get("revision"),
    )
    for entry in raw["checkpoints"]
  }


def verify_pinned_file(path: str | Path, expected_sha256: str, *, what: str = "checkpoint") -> Path:
  """Return ``path`` only if its sha256 equals ``expected_sha256``; refuse otherwise.

  Used for checkpoints that are loaded directly from a file (for example a torch
  ``.pt`` that a converter reads) rather than resolved through the family registry.
  The digest is computed over the whole file, so a truncated or edited copy fails.

  Parameters
  ----------
  path : str | Path
    File to verify.
  expected_sha256 : str
    Hex digest the file must have.
  what : str, default="checkpoint"
    Noun used in the refusal message.

  Returns
  -------
  Path
    ``path`` as a ``Path``, unchanged, when the digest matches.

  Raises
  ------
  ValueError
    If the file's sha256 differs from ``expected_sha256``.
  """
  file_path = Path(path)
  digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
  if digest != expected_sha256:
    msg = (
      f"{what} {file_path} has sha256 {digest}, but the pin is {expected_sha256}. "
      "Refusing to load it: the file was changed, truncated or is a different revision."
    )
    raise ValueError(msg)
  return file_path


def _verified_family_file(
  filename: str,
  expected_sha256: str,
  what: str,
  *,
  revision: str | None = None,
) -> tuple[str, Path]:
  source, path = _resolve_weight_path(filename, normalise=False, revision=revision)
  digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
  if digest != expected_sha256:
    msg = (
      f"{what} {filename!r} resolved from {source} at {path} has sha256 {digest}, but this aminx "
      f"pins {expected_sha256}. Refusing to load it: the file was changed, truncated or belongs "
      f"to a different weights revision."
    )
    raise ValueError(msg)
  return source, Path(path)


def resolve_family_checkpoint(checkpoint_id: str, *, family: str | None = None) -> WeightProvenance:
  """Resolve a family checkpoint to a verified local ``.eqx``/``.eqx.zst`` and describe it.

  Raises :class:`ValueError` for an unknown id, a family mismatch, or a checksum mismatch on the
  artifact or its manifest, and :class:`FileNotFoundError` when ``AMINX_WEIGHTS_DIR`` is
  authoritative and lacks the file. When ``manifest_filename`` is present on the entry, the
  manifest is resolved and verified next to the artifact because the drivers read it from there
  (it carries static fields the ``.eqx`` format drops).
  """
  table = family_checkpoints()
  entry = table.get(checkpoint_id)
  if entry is None:
    msg = f"unknown family checkpoint {checkpoint_id!r}; known ids: {sorted(table)}"
    raise ValueError(msg)
  if family is not None and entry.family != family:
    msg = f"checkpoint {checkpoint_id!r} belongs to family {entry.family!r}, not {family!r}"
    raise ValueError(msg)
  source, path = _verified_family_file(
    entry.filename,
    entry.sha256,
    "artifact",
    revision=entry.revision,
  )
  if entry.manifest_filename is not None or entry.manifest_sha256 is not None:
    if entry.manifest_filename is None or entry.manifest_sha256 is None:
      msg = (
        f"checkpoint {checkpoint_id!r} has incomplete manifest metadata in {FAMILY_TABLE_RESOURCE}"
      )
      raise ValueError(msg)
    _, manifest = _verified_family_file(
      entry.manifest_filename,
      entry.manifest_sha256,
      "manifest",
      revision=entry.revision,
    )
    if manifest.parent != path.parent:
      msg = f"manifest {manifest} is not next to artifact {path}; the drivers read it from there"
      raise ValueError(msg)
  return WeightProvenance(
    filename=entry.filename,
    source=source,
    path=str(path),
    sha256=entry.sha256,
    hub_repo_id=HF_REPO_ID if source == "hub" else None,
    hub_revision=_hub_revision_from_path(str(path)) if source == "hub" else None,
  )


def is_lfs_pointer(path: str | Path) -> bool:
  """True if ``path`` holds a Git LFS pointer (an unsmudged checkout) instead of file bytes."""
  with Path(path).open("rb") as handle:
    return handle.read(len(_LFS_POINTER_PREFIX)) == _LFS_POINTER_PREFIX


def _hub_assets_manifest_path(path: str | Path | None) -> tuple[Path, str]:
  """Locate the manifest and say which layer decided: argument > env var > source checkout."""
  if path is not None:
    return Path(path), "argument"
  from_env = _env_or_none(HUB_ASSETS_MANIFEST_ENV)
  if from_env is not None:
    return Path(from_env), f"env {HUB_ASSETS_MANIFEST_ENV}"
  for parent in Path(__file__).resolve().parents:
    candidate = parent / _MANIFEST_RELATIVE
    if candidate.is_file():
      return candidate, "source checkout"
  msg = (
    f"no hub-assets manifest: pass a path, set {HUB_ASSETS_MANIFEST_ENV}, or run from a source "
    f"checkout containing {_MANIFEST_RELATIVE}. The built wheel does not ship it."
  )
  raise FileNotFoundError(msg)


def load_hub_assets_manifest(path: str | Path | None = None) -> tuple[dict[str, Any], Path]:
  """Read and sanity-check the hub-assets manifest; return it with the path that was used."""
  manifest_path, layer = _hub_assets_manifest_path(path)
  try:
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
  except (OSError, json.JSONDecodeError) as exc:
    msg = f"cannot read hub-assets manifest {manifest_path} (chosen by {layer}): {exc}"
    raise ValueError(msg) from exc
  if doc.get("schema_version") != 1 or not isinstance(doc.get("assets"), list):
    msg = f"{manifest_path} is not a schema_version 1 hub-assets manifest"
    raise ValueError(msg)
  log.debug("hub-assets manifest %s chosen by %s", manifest_path, layer)
  return doc, manifest_path


def resolve_asset(
  repo_path: str,
  *,
  repo_root: str | Path | None = None,
  manifest_path: str | Path | None = None,
  tree: bool = True,
) -> WeightProvenance:
  """Resolve a repo-relative asset to verified local bytes and describe them.

  ``tree=False`` skips step 1 (the source-tree copy) and resolves from the Hub only; the weights
  loader uses it because it has already handled the packaged file itself.

  The manifest (``manifests/hub_assets.v1.json``) is authoritative; nothing here guesses.

  1. A real file in the source tree whose sha256 equals the manifest's ``lfs_sha256`` returns
     ``source="tree"``. A real file with a DIFFERENT digest raises: it was edited or is another
     version, and falling through to the Hub would hide that.
  2. An unsmudged LFS pointer, or a missing file, falls to the Hub. That needs ``hf_repo``,
     ``hf_path``, ``hf_revision`` and ``hf_sha256`` in the manifest; the download is pinned to
     ``hf_revision`` (no env override, since the manifest is the reproducibility record) and its
     digest must equal ``hf_sha256``. Anything missing raises with the fix, never a guess.
  3. A manifest entry with ``dest="drop"`` is refused.

  Raises :class:`ValueError` (unknown path, dropped asset, digest mismatch, bad manifest) and
  :class:`FileNotFoundError` (no verified bytes anywhere). Errors from ``hf_hub_download``,
  including ``HF_HUB_OFFLINE`` cache misses, propagate unchanged.
  """
  doc, used = load_hub_assets_manifest(manifest_path)
  entry = next((a for a in doc["assets"] if repo_path in a["paths"]), None)
  if entry is None:
    msg = f"{repo_path!r} is not in the hub-assets manifest {used}"
    raise ValueError(msg)
  if entry["dest"] == "drop":
    msg = (
      f"{repo_path!r} is marked dest=drop ({entry['decision']}): {entry['rationale']} "
      "Refusing to resolve it."
    )
    raise ValueError(msg)

  root = Path(repo_root) if repo_root is not None else used.parent.parent
  local = root / repo_path
  if tree and local.is_file():
    if not is_lfs_pointer(local):
      verify_pinned_file(local, entry["lfs_sha256"], what=f"asset {repo_path}")
      return WeightProvenance(
        filename=repo_path,
        source="tree",
        path=str(local),
        sha256=entry["lfs_sha256"],
      )
    log.info("%s is an unsmudged LFS pointer; trying the Hub copy", repo_path)

  missing = [k for k in ("hf_repo", "hf_path", "hf_revision", "hf_sha256") if not entry.get(k)]
  if entry["dest"] != "hub" or missing:
    why = (
      f"dest={entry['dest']}" if entry["dest"] != "hub" else f"manifest lacks {', '.join(missing)}"
    )
    msg = (
      f"no verified bytes for {repo_path!r}: the tree copy is absent or an LFS pointer and "
      f"there is no verified Hub copy ({why}). Run `git lfs pull`, or upload the file and "
      "record its hf_revision and hf_sha256 in the manifest."
    )
    raise FileNotFoundError(msg)

  if not re.fullmatch(r"[0-9a-f]{40}", entry["hf_revision"]):
    msg = (
      f"hf_revision for {repo_path!r} is {entry['hf_revision']!r}: the manifest must pin a "
      "40-character commit, since a branch or tag name can move."
    )
    raise ValueError(msg)
  if entry.get("hf_repo_type") not in ("model", "dataset"):
    msg = (
      f"hf_repo_type for {repo_path!r} is {entry.get('hf_repo_type')!r}; use 'model' or 'dataset'."
    )
    raise ValueError(msg)

  downloaded = hf_hub_download(
    repo_id=entry["hf_repo"],
    filename=entry["hf_path"],
    revision=entry["hf_revision"],
    repo_type=entry["hf_repo_type"],
  )
  verify_pinned_file(downloaded, entry["hf_sha256"], what=f"Hub copy of {repo_path}")
  return WeightProvenance(
    filename=repo_path,
    source="hub",
    path=str(downloaded),
    sha256=entry["hf_sha256"],
    hub_repo_id=entry["hf_repo"],
    hub_revision=_hub_revision_from_path(str(downloaded)) or entry["hf_revision"],
  )
