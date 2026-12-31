"""Family checkpoints (PottsMPNN, ProtonPottsMPNN, LASErMPNN) resolve by id, pinned and verified.

The drivers used to need ``model_local_path`` or a local registry. These tests hold the properties of
the hub route that replaced that for the published checkpoints: the lookup honours the same order as
the MPNN weights, an explicit weights directory fails closed, a changed byte in the artifact or its
manifest is refused (with a negative control). Those tests touch no network. The leaf guards at the
end of the file read the published checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

import equinox as eqx
import jax
import pytest
from helpers.published import resolve_published

from aminx.host.prep import _resolve_driver_checkpoint
from aminx.io import weights as weights_mod
from aminx.io.weights import (
  HF_REVISION,
  REVISION_ENV,
  WEIGHTS_DIR_ENV,
  FamilyCheckpoint,
  _resolve_weight_path,
  family_checkpoints,
  resolve_family_checkpoint,
)
import importlib
import numpy as np
from aminx.families.fampnn.leaf_layout import leaf_digest, named_leaves
from aminx.io import weights
from aminx.run.specs import SamplingSpecification

REPO = Path(__file__).resolve().parents[2]
ARTIFACT = b"pretend equinox leaves"
MANIFEST = json.dumps({"checkpoint_id": "pottsmpnn_unit", "build_hydrogens": True}).encode()


def _sha(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest()


def _entry(family: str = "pottsmpnn") -> FamilyCheckpoint:
  return FamilyCheckpoint(
    checkpoint_id="pottsmpnn_unit",
    family=family,
    filename="pottsmpnn_unit.eqx",
    sha256=_sha(ARTIFACT),
    manifest_filename="pottsmpnn_unit.json",
    manifest_sha256=_sha(MANIFEST),
  )


@pytest.fixture
def table(monkeypatch: pytest.MonkeyPatch) -> FamilyCheckpoint:
  entry = _entry()
  monkeypatch.setattr(weights_mod, "family_checkpoints", lambda: {entry.checkpoint_id: entry})
  monkeypatch.delenv(WEIGHTS_DIR_ENV, raising=False)
  monkeypatch.delenv(REVISION_ENV, raising=False)
  return entry


def _write(directory: Path, artifact: bytes = ARTIFACT, manifest: bytes = MANIFEST) -> None:
  directory.mkdir(parents=True, exist_ok=True)
  (directory / "pottsmpnn_unit.eqx").write_bytes(artifact)
  (directory / "pottsmpnn_unit.json").write_bytes(manifest)


def test_explicit_dir_resolves_and_verifies(
  table: FamilyCheckpoint,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  _write(tmp_path)
  monkeypatch.setenv(WEIGHTS_DIR_ENV, str(tmp_path))

  record = resolve_family_checkpoint(table.checkpoint_id, family="pottsmpnn")

  assert record.source == "explicit_dir"
  assert Path(record.path) == tmp_path / "pottsmpnn_unit.eqx"
  assert record.sha256 == _sha(ARTIFACT)
  assert record.hub_repo_id is None


def test_family_names_are_not_given_the_mpnn_suffix(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """``.eqx`` filenames must stay exact; the MPNN route would turn ``x.eqx`` into ``x.eqx.eqx.zst``."""
  assert weights_mod.normalise_checkpoint_filename("x.eqx") == "x.eqx.eqx.zst"
  (tmp_path / "x.eqx").write_bytes(b"exact")
  monkeypatch.setenv(WEIGHTS_DIR_ENV, str(tmp_path))

  source, path = _resolve_weight_path("x.eqx", normalise=False)

  assert (source, Path(path)) == ("explicit_dir", tmp_path / "x.eqx")


def test_explicit_dir_fails_closed(
  table: FamilyCheckpoint,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A file missing from an authoritative dir raises; it must not fall through to the Hub."""
  monkeypatch.setenv(WEIGHTS_DIR_ENV, str(tmp_path))
  called: list[str] = []
  monkeypatch.setattr(weights_mod, "hf_hub_download", lambda **kw: called.append(kw["filename"]))

  with pytest.raises(FileNotFoundError, match="authoritative"):
    resolve_family_checkpoint(table.checkpoint_id)

  assert called == []


def test_corrupted_artifact_is_refused(
  table: FamilyCheckpoint,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Negative control: one flipped byte must fail; the clean file in the sibling test must pass."""
  flipped = bytearray(ARTIFACT)
  flipped[3] ^= 0xFF
  _write(tmp_path, artifact=bytes(flipped))
  monkeypatch.setenv(WEIGHTS_DIR_ENV, str(tmp_path))

  with pytest.raises(ValueError, match="pins"):
    resolve_family_checkpoint(table.checkpoint_id)


def test_corrupted_manifest_is_refused(
  table: FamilyCheckpoint,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """The manifest carries static fields the artifact lacks, so it is pinned as well."""
  _write(tmp_path, manifest=MANIFEST.replace(b"true", b"false"))
  monkeypatch.setenv(WEIGHTS_DIR_ENV, str(tmp_path))

  with pytest.raises(ValueError, match="manifest"):
    resolve_family_checkpoint(table.checkpoint_id)


def test_unknown_id_and_family_mismatch_raise(
  table: FamilyCheckpoint,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  _write(tmp_path)
  monkeypatch.setenv(WEIGHTS_DIR_ENV, str(tmp_path))

  with pytest.raises(ValueError, match="unknown family checkpoint"):
    resolve_family_checkpoint("pottsmpnn_nope")
  with pytest.raises(ValueError, match="belongs to family"):
    resolve_family_checkpoint(table.checkpoint_id, family="lasermpnn")


def test_hub_route_is_pinned_and_describes_the_cache_path(
  table: FamilyCheckpoint,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """With no directory set, both files come from the Hub at ``HF_REVISION`` (download stubbed)."""
  snapshot = tmp_path / "hub" / "snapshots" / HF_REVISION
  _write(snapshot)
  requests: list[tuple[str, str]] = []

  def fake_download(**kw: str) -> str:
    assert kw["repo_id"] == weights_mod.HF_REPO_ID
    requests.append((kw["filename"], kw["revision"]))
    return str(snapshot / kw["filename"])

  monkeypatch.setattr(weights_mod, "hf_hub_download", fake_download)

  record = resolve_family_checkpoint(table.checkpoint_id)

  assert record.source == "hub"
  assert record.hub_revision == HF_REVISION
  assert record.hub_repo_id == weights_mod.HF_REPO_ID
  assert requests == [
    ("pottsmpnn_unit.eqx", HF_REVISION),
    ("pottsmpnn_unit.json", HF_REVISION),
  ]


def _pinned_entry(revision: str | None) -> FamilyCheckpoint:
  return FamilyCheckpoint(
    checkpoint_id="pottsmpnn_unit",
    family="pottsmpnn",
    filename="pottsmpnn_unit.eqx",
    sha256=_sha(ARTIFACT),
    manifest_filename="pottsmpnn_unit.json",
    manifest_sha256=_sha(MANIFEST),
    revision=revision,
  )


def _stub_hub(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  snapshot_revision: str,
) -> list[tuple[str, str]]:
  snapshot = tmp_path / "hub" / "snapshots" / snapshot_revision
  _write(snapshot)
  requests: list[tuple[str, str]] = []

  def fake_download(**kw: str) -> str:
    requests.append((kw["filename"], kw["revision"]))
    return str(snapshot / kw["filename"])

  monkeypatch.setattr(weights_mod, "hf_hub_download", fake_download)
  monkeypatch.delenv(WEIGHTS_DIR_ENV, raising=False)
  return requests


def test_row_revision_is_sent_to_the_hub(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A row with ``revision`` downloads the artifact and the manifest at that commit."""
  pinned = "3070f2dd4ec9e495ec225f09930996b7fef2f714"
  entry = _pinned_entry(pinned)
  monkeypatch.setattr(weights_mod, "family_checkpoints", lambda: {entry.checkpoint_id: entry})
  requests = _stub_hub(monkeypatch, tmp_path, pinned)

  record = resolve_family_checkpoint(entry.checkpoint_id)

  assert requests == [
    ("pottsmpnn_unit.eqx", pinned),
    ("pottsmpnn_unit.json", pinned),
  ]
  assert record.hub_revision == pinned


def test_row_without_revision_uses_hf_revision(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A row that omits ``revision`` is fetched at ``HF_REVISION``."""
  entry = _pinned_entry(None)
  monkeypatch.setattr(weights_mod, "family_checkpoints", lambda: {entry.checkpoint_id: entry})
  monkeypatch.delenv(REVISION_ENV, raising=False)
  requests = _stub_hub(monkeypatch, tmp_path, HF_REVISION)

  resolve_family_checkpoint(entry.checkpoint_id)

  assert requests == [
    ("pottsmpnn_unit.eqx", HF_REVISION),
    ("pottsmpnn_unit.json", HF_REVISION),
  ]


def test_revision_env_does_not_override_a_row_revision(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  caplog: pytest.LogCaptureFixture,
) -> None:
  """``AMINX_WEIGHTS_REVISION`` does not replace a row's pinned Hub revision."""
  pinned = "3070f2dd4ec9e495ec225f09930996b7fef2f714"
  entry = _pinned_entry(pinned)
  monkeypatch.setattr(weights_mod, "family_checkpoints", lambda: {entry.checkpoint_id: entry})
  monkeypatch.setenv(REVISION_ENV, HF_REVISION)
  requests = _stub_hub(monkeypatch, tmp_path, pinned)

  with caplog.at_level(logging.INFO):
    resolve_family_checkpoint(entry.checkpoint_id)

  assert requests == [
    ("pottsmpnn_unit.eqx", pinned),
    ("pottsmpnn_unit.json", pinned),
  ]
  assert HF_REVISION not in {revision for _filename, revision in requests}
  assert "overrides" in caplog.text
  assert REVISION_ENV in caplog.text


def test_driver_resolver_prefers_registry_then_table(
  table: FamilyCheckpoint,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  _write(tmp_path)
  monkeypatch.setenv(WEIGHTS_DIR_ENV, str(tmp_path))
  # prep imported the names at import time, so patch its references too
  from aminx.host import prep  # noqa: PLC0415

  monkeypatch.setattr(prep, "family_checkpoints", lambda: {table.checkpoint_id: table})
  hit = SimpleNamespace(checkpoint_registry_path=None, checkpoint_id=table.checkpoint_id)
  miss = SimpleNamespace(checkpoint_registry_path=None, checkpoint_id="proteinmpnn_v_48_020")

  assert _resolve_driver_checkpoint(hit, "pottsmpnn") == str(tmp_path / "pottsmpnn_unit.eqx")
  assert _resolve_driver_checkpoint(miss, "pottsmpnn") is None


def test_laser_artifact_keeps_build_hydrogens(
  tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
  """``build_hydrogens`` is static, so ``.eqx`` drops it; the manifest must restore it.

  Every upstream LASErMPNN checkpoint sets it True. Before this guard ``_load_eqx`` rebuilt a default
  skeleton and silently loaded such an artifact with it False.
  """
  from aminx.families.laser_mpnn.driver import LASErMPNN, _load_eqx  # noqa: PLC0415

  model = LASErMPNN(key=jax.random.PRNGKey(0), build_hydrogens=True)
  artifact = tmp_path / "lasermpnn_unit.eqx"
  eqx.tree_serialise_leaves(artifact, model)

  with caplog.at_level(logging.WARNING):
    without_manifest = _load_eqx(artifact)
  assert without_manifest.build_hydrogens is False
  assert "no manifest" in caplog.text

  (tmp_path / "lasermpnn_unit.json").write_text(
    json.dumps({"build_hydrogens": True}), encoding="utf-8"
  )
  assert _load_eqx(artifact).build_hydrogens is True


def test_shipped_table_is_well_formed_and_licensed() -> None:
  """Every published id is well-formed and named in the licence record and the notice file."""
  raw = json.loads(files("aminx.io").joinpath("family_weights.json").read_text(encoding="utf-8"))
  record = next(
    (REPO / ".praxia/docs/decisions").glob(
      "*redistribution-of-pottsmpnn-lasermpnn-and-protonpottsmpnn*.md"
    ),
  ).read_text(encoding="utf-8")
  variant_spec = next(
    (REPO / ".praxia/docs/specs").glob("*mpnn-variant-weights-scope-spec*.md"),
  ).read_text(encoding="utf-8")
  notice = (REPO / "NOTICE-weights.md").read_text(encoding="utf-8")
  loaded = family_checkpoints()
  prefixes: dict[str, tuple[str, ...]] = {
    "pottsmpnn": ("pottsmpnn_",),
    "lasermpnn": ("lasermpnn_",),
    "protonpottsmpnn": ("protonpottsmpnn_",),
    "caliby": ("caliby", "soluble_caliby"),
    "fampnn": ("fampnn_",),
    "thermompnn": ("thermo_mpnn_",),
    "frustrampnn": ("megascale_",),
  }
  for row in raw["checkpoints"]:
    cid = row["checkpoint_id"]
    assert row["family"] in prefixes
    assert cid.startswith(prefixes[row["family"]])
    assert re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
    if row["family"] in ("thermompnn", "caliby", "fampnn", "frustrampnn"):
      # Compressed artifacts shipped with a ``<id>.manifest.json``.
      assert row["filename"] == f"{cid}.eqx.zst"
      assert row["manifest_filename"] == f"{cid}.manifest.json"
    else:
      assert row["filename"] == f"{cid}.eqx"
      assert row["manifest_filename"] == f"{cid}.json"
    assert re.fullmatch(r"[0-9a-f]{64}", row["manifest_sha256"])
    revision = row.get("revision")
    if revision is not None:
      assert re.fullmatch(r"[0-9a-f]{40}", revision)
    assert loaded[cid].revision == revision
    if row["family"] == "frustrampnn":
      # Pinned by scripts/weights/register_frustrampnn_weights.py on the row, not the
      # Potts / LASEr / ProtonPotts licence record, and not the global HF_REVISION.
      assert revision == "3070f2dd4ec9e495ec225f09930996b7fef2f714"
    else:
      # The LASErMPNN files gained their chi-offset heads at one later Hub commit.
      laser = "f11fa31e0d1c6af4d2abc99c28841c8a310c1f79"
      assert revision == (laser if row["family"] == "lasermpnn" else None)
      if row["family"] == "thermompnn":
        assert cid in variant_spec, f"{cid} has no entry in the variant weights scope spec"
      else:
        assert cid in record, f"{cid} has no entry in the licence decision record"
    if row["family"] != "frustrampnn":
      assert cid in notice, f"{cid} is not named in NOTICE-weights.md"
  assert set(loaded) == {row["checkpoint_id"] for row in raw["checkpoints"]}


# --- leaf guards on every published checkpoint (these read published files) --------------------
# Guards on the leaves of every published checkpoint.
#
# ``test_published_checkpoint_leaves``: a ``.eqx`` file stores arrays by position, so swapping
# two module fields of equal shape would load it without any error and put each array in the
# other's place. The digest covers leaf name, dtype, shape and bytes of the loaded model.
#
# A digest says a load is **unchanged since it was recorded**. It does not say the values equal
# the original model's. For that, compared by value with the original checkpoints in December
# 2026 (floating-point arrays; names read for one file per architecture): equal for
# proteinmpnn, ligandmpnn (incl. the side-chain packer), solublempnn, both membrane, abmpnn,
# cyclicmpnn, hypermpnn, antibmpnn, the CA models, pottsmpnn, thermompnn, caliby (``W_s``
# transposed), and for protonpottsmpnn after the converter's token permutations. LASErMPNN:
# encoder and decoder equal. The LASErMPNN digest covers the model only. The chi-offset heads are
# loaded apart from it and are not in the digest; the files published for 0.6.2 and earlier did not
# hold them, and the pinned files do (``families/laser_mpnn/test_driver.py``).
# FrustraMPNN megascale: equal to the converted
# ``.ckpt`` and trunk whose sha256 its manifest records. FAMPNN is guarded in ``families/fampnn`` at load time.
#
# ``test_no_leaf_keeps_its_initial_value``: a converter that lacks a tensor leaves the module's
# random initialisation in the file.
#
# A change that renames a module field also changes a digest. Update the entry only after
# checking that every array still lands where it did.

_DIGESTS: dict[str, str] = json.loads(
  (Path(__file__).resolve().parents[1] / "data" / "published_leaf_digests.json").read_text("utf-8")
)
_PDB = Path(__file__).resolve().parents[1] / "data" / "1ubq.pdb"
_MPNN = sorted(
  {name.removesuffix(".eqx.zst") for name in weights.LEGACY_ALIAS_MAP.values()}
  | {f"ligandmpnn_v_32_{noise}_25" for noise in ("005", "010", "020", "030")}
  | {
    "ligandmpnn_sc_v_32_002_16",
    "global_label_membrane_mpnn_v_48_020",
    "per_residue_label_membrane_mpnn_v_48_020",
  }
)
_FAMPNN = tuple(c for c, e in weights.family_checkpoints().items() if e.family == "fampnn")
_FAMILY = {
  cid: entry.family
  for cid, entry in weights.family_checkpoints().items()
  if entry.family != "fampnn"
}

# Leaves known to be at their initial value in a published file because the forward pass of
# that checkpoint never reads them. Each entry is a leaf-name prefix.
_UNREAD = {
  # Modules the upstream sidechain checkpoints do not have. Replacing all of them with noise
  # changes no sample or pack output.
  "fampnn": (
    ".fa_encoder.W_v.",
    ".mlp_seq_0.",
    ".mlp_seq_2.",
    ".scn_diffusion.mlp_s_c_lin.",
    ".scn_confidence.features.",
    ".scn_confidence.gvp_encoder.",
    ".scn_confidence.W_v.",
    ".scn_confidence.W_e.",
    ".scn_confidence.W_s.",
    ".scn_confidence.encoder_layers",
    ".scn_confidence.W_out_0.",
    ".scn_confidence.W_out_2.",
    ".scn_confidence.W_out_4.",
  ),
  # The "factor" Potts parameterisation reads W_h, W_J_left and W_J_right, none of these.
  "caliby": (
    ".potts_decoder.node_to_h.",
    ".potts_decoder.node_Wait_i.",
    ".potts_decoder.node_Wait_j.",
    ".potts_decoder.edge_Wait.",
  ),
}


def load_published(checkpoint_id: str) -> object:
  """Load a checkpoint the way a user's call does, skipping only if it cannot be obtained."""
  family = "fampnn" if checkpoint_id in _FAMPNN else _FAMILY.get(checkpoint_id)
  try:
    if family is None:
      weights._resolve_weight_path(f"{checkpoint_id}.eqx.zst", normalise=False)  # noqa: SLF001
    else:
      weights.resolve_family_checkpoint(checkpoint_id, family=family)
  except FileNotFoundError as exc:
    pytest.skip(f"published checkpoint {checkpoint_id!r} is not available: {exc}")

  # Outside the ``try``: a published file that does not load fails.
  if family is None:
    return weights.load_model(checkpoint_id=checkpoint_id)
  if family == "fampnn":
    from aminx.families.fampnn.driver import _load_fampnn_eqx

    provenance = weights.resolve_family_checkpoint(checkpoint_id, family=family)
    return _load_fampnn_eqx(Path(provenance.path), checkpoint_id)
  from aminx.host.family_driver import DRIVER_BACKED_FAMILY_MODULES, FAMILY_DRIVERS

  if family == "lasermpnn":
    pytest.importorskip("prody", reason="LASErMPNN needs the `laser` extra")
  importlib.import_module(DRIVER_BACKED_FAMILY_MODULES[family])
  spec = SamplingSpecification(
    inputs=[str(_PDB)], checkpoint_id=checkpoint_id, model_family=family, num_samples=1
  )
  driver = FAMILY_DRIVERS.get(family)
  if hasattr(driver, "_cache"):
    driver._cache = None  # noqa: SLF001 -- a cached model would hide the load from the tests
  return driver.load(spec)


def test_every_published_checkpoint_has_a_digest() -> None:
  """A new checkpoint needs an entry; a removed one leaves none behind."""
  assert set(_DIGESTS) == set(_MPNN) | set(_FAMILY)


@pytest.mark.parametrize("checkpoint_id", [*_MPNN, *_FAMILY])
def test_published_checkpoint_leaves(checkpoint_id: str) -> None:
  """Loaded leaves match the recorded name, dtype, shape and value digest."""
  leaves = named_leaves(load_published(checkpoint_id))
  assert leaves
  assert leaf_digest(leaves) == _DIGESTS[checkpoint_id]


_HEAD_DIGESTS: dict[str, str] = json.loads(
  (Path(__file__).resolve().parents[1] / "data" / "published_laser_head_digests.json").read_text(
    "utf-8"
  )
)


def test_every_laser_checkpoint_has_a_head_digest() -> None:
  """A new LASErMPNN checkpoint needs an entry."""
  assert set(_HEAD_DIGESTS) == {cid for cid, family in _FAMILY.items() if family == "lasermpnn"}


@pytest.mark.parametrize("checkpoint_id", sorted(_HEAD_DIGESTS))
def test_published_heads_are_those_of_the_original(checkpoint_id: str) -> None:
  """The heads' digest was computed from the original ``.pt``, not from the published file.

  The four heads have equal shapes, so a file with them in another order would load.
  """
  pytest.importorskip("prody", reason="LASErMPNN needs the `laser` extra")
  from aminx.families.laser_mpnn.driver import load_joint_decode

  resolve_published(checkpoint_id, "lasermpnn")
  spec = SamplingSpecification(
    inputs=str(_PDB), model_family="lasermpnn", checkpoint_id=checkpoint_id
  )
  assert leaf_digest(named_leaves(load_joint_decode(spec))) == _HEAD_DIGESTS[checkpoint_id]


@pytest.mark.parametrize("checkpoint_id", [*_MPNN, *_FAMILY, *_FAMPNN])
def test_no_leaf_keeps_its_initial_value(
  checkpoint_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
  """No array of a loaded model is bit-equal to the random array its skeleton started with."""
  from aminx.families.fampnn import driver as fampnn_driver

  seen: list[tuple[object, object]] = []

  def _recording(load):  # noqa: ANN001, ANN202
    def _load(source, skeleton, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
      loaded = load(source, skeleton, *args, **kwargs)
      seen.append((skeleton, loaded))
      return loaded

    return _load

  monkeypatch.setattr(eqx, "tree_deserialise_leaves", _recording(eqx.tree_deserialise_leaves))
  monkeypatch.setattr(
    fampnn_driver, "load_leaves_by_name", _recording(fampnn_driver.load_leaves_by_name)
  )
  load_published(checkpoint_id)
  assert seen, "no load was observed, so nothing was checked"

  family = "fampnn" if checkpoint_id in _FAMPNN else _FAMILY.get(checkpoint_id)
  initial = []
  for skeleton, loaded in seen:
    start = named_leaves(skeleton)
    for name, leaf in named_leaves(loaded).items():
      random_start = leaf.size > 1 and np.ptp(start[name].astype(float)) > 0
      if random_start and np.array_equal(start[name], leaf):
        initial.append(name)
  unread = _UNREAD.get(family, ())
  assert not [name for name in initial if not name.startswith(unread)]
