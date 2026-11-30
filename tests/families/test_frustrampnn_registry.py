"""FrustraMPNN loads a registry id or an explicit local path, and does not search the disk.

No network: registry misses are raised locally, and local-path loads are stubbed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
from pathlib import Path

import jax
import pytest

from aminx.families.frustra_mpnn.driver import FrustraMPNNDriver
from aminx.families.frustra_mpnn.model import FrustraMPNN
from aminx.families.frustra_mpnn.options import DEFAULT_CHECKPOINT_ID
from aminx.io.weights import FamilyCheckpoint, family_checkpoints

_REPO = Path(__file__).resolve().parents[2]
_REGISTER = _REPO / "scripts" / "weights" / "register_frustrampnn_weights.py"


def _register_module():
  spec = importlib.util.spec_from_file_location("register_frustrampnn_weights", _REGISTER)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def test_register_script_ids_match_the_driver() -> None:
  """The table row the register script writes uses the driver's family and default id."""
  module = _register_module()
  assert module.FAMILY == FrustraMPNNDriver.family
  assert module.CHECKPOINT_ID == DEFAULT_CHECKPOINT_ID
  # Same lookup as frustrampnn_parity_v2.py verify_anti_self_trust (registry artifact_path).
  assert (
    module.expected_ckpt_sha256()
    == "eb54019295c8000a1006d7955ab43100e67687daa4cef18e1b3541c5cb881cfa"
  )


def test_unknown_id_names_known_frustrampnn_ids(monkeypatch: pytest.MonkeyPatch) -> None:
  """An id outside the FrustraMPNN rows raises, listing those ids and the local override."""
  known = FamilyCheckpoint(
    checkpoint_id=DEFAULT_CHECKPOINT_ID,
    family="frustrampnn",
    filename=f"{DEFAULT_CHECKPOINT_ID}.eqx.zst",
    sha256="a" * 64,
    manifest_filename=f"{DEFAULT_CHECKPOINT_ID}.manifest.json",
    manifest_sha256="b" * 64,
  )
  other = FamilyCheckpoint(
    checkpoint_id="pottsmpnn_vanilla_20",
    family="pottsmpnn",
    filename="pottsmpnn_vanilla_20.eqx",
    sha256="c" * 64,
  )
  monkeypatch.setattr(
    "aminx.families.frustra_mpnn.driver.family_checkpoints",
    lambda: {known.checkpoint_id: known, other.checkpoint_id: other},
  )

  with pytest.raises(ValueError, match="model_local_path") as exc:
    FrustraMPNNDriver().load_model("not-a-real-frustrampnn")

  text = str(exc.value)
  assert DEFAULT_CHECKPOINT_ID in text
  assert "known ids:" in text
  assert "pottsmpnn_vanilla_20" not in text


def test_explicit_local_ckpt_is_honoured(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  caplog: pytest.LogCaptureFixture,
) -> None:
  """``local_path`` is loaded as given, including an explicit trunk, and recorded unpinned."""
  ckpt = tmp_path / "custom.ckpt"
  ckpt.write_bytes(b"head")
  trunk = tmp_path / "v_48_020.pt"
  trunk.write_bytes(b"trunk")
  seen: dict[str, object] = {}

  def fake_ckpt(
    path: Path,
    *,
    trunk_checkpoint_path: Path | None = None,
    subtract_mut: bool = False,
    dtype: str = "float32",
  ) -> FrustraMPNN:
    seen["path"] = Path(path)
    seen["trunk"] = None if trunk_checkpoint_path is None else Path(trunk_checkpoint_path)
    seen["dtype"] = dtype
    return FrustraMPNN(key=jax.random.PRNGKey(0), subtract_mut=subtract_mut)

  monkeypatch.setattr(
    "aminx.families.frustra_mpnn.driver.load_frustra_mpnn_checkpoint",
    fake_ckpt,
  )
  monkeypatch.setattr(
    "aminx.families.frustra_mpnn.driver.resolve_family_checkpoint",
    lambda *_args, **_kwargs: (_ for _ in ()).throw(
      AssertionError("registry must not be consulted")
    ),
  )

  driver = FrustraMPNNDriver()
  with caplog.at_level(logging.WARNING):
    model = driver.load_model(
      "anything",
      local_path=ckpt,
      trunk_path=trunk,
      subtract_mut=True,
    )

  assert seen["path"] == ckpt
  assert seen["trunk"] == trunk
  assert seen["dtype"] == "float32"
  assert model.subtract_mut is True
  assert driver.weight_provenance is not None
  assert driver.weight_provenance.source == "unpinned"
  assert driver.weight_provenance.path == str(ckpt)
  assert driver.weight_provenance.sha256 == hashlib.sha256(b"head").hexdigest()
  assert "unpinned" in caplog.text
  assert str(ckpt) in caplog.text


def test_explicit_local_eqx_uses_the_shared_loader(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  """A local ``.eqx.zst`` goes through the shared loader and does not consult the registry."""
  archive = tmp_path / f"{DEFAULT_CHECKPOINT_ID}.eqx.zst"
  archive.write_bytes(b"not-zstd")
  seen: dict[str, object] = {}

  def fake_eqx(
    path: Path,
    *,
    dtype: str,
    subtract_mut: bool = False,
    expected_artifact_sha: str | None = None,
  ) -> FrustraMPNN:
    seen["path"] = Path(path)
    seen["dtype"] = dtype
    seen["subtract_mut"] = subtract_mut
    seen["sha"] = expected_artifact_sha
    return FrustraMPNN(key=jax.random.PRNGKey(1), subtract_mut=subtract_mut)

  monkeypatch.setattr("aminx.families.frustra_mpnn.driver.load_frustra_mpnn_eqx", fake_eqx)
  monkeypatch.setattr(
    "aminx.families.frustra_mpnn.driver.resolve_family_checkpoint",
    lambda *_args, **_kwargs: (_ for _ in ()).throw(
      AssertionError("registry must not be consulted")
    ),
  )

  driver = FrustraMPNNDriver()
  model = driver.load_model(local_path=archive, dtype="float32", subtract_mut=True)

  assert isinstance(model, FrustraMPNN)
  assert seen["path"] == archive
  assert seen["dtype"] == "float32"
  assert seen["subtract_mut"] is True
  assert model.subtract_mut is True
  assert seen["sha"] is None
  assert driver.weight_provenance is not None
  assert driver.weight_provenance.source == "unpinned"


def test_home_repos_checkpoint_is_not_used(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  """A decoy under ``~/repos/FrustraMPNN`` is ignored when the registry cannot serve the id."""
  fake_home = tmp_path / "home"
  decoy = fake_home / "repos" / "FrustraMPNN" / "model_weights" / f"{DEFAULT_CHECKPOINT_ID}.ckpt"
  decoy.parent.mkdir(parents=True)
  decoy.write_bytes(b"decoy-checkpoint")
  monkeypatch.setattr(Path, "home", lambda: fake_home)
  monkeypatch.setenv("AMINX_PARITY_REPOS", str(fake_home / "repos"))
  empty = tmp_path / "empty-weights"
  empty.mkdir()
  monkeypatch.setenv("AMINX_WEIGHTS_DIR", str(empty))

  def fail_load(*_args: object, **_kwargs: object) -> FrustraMPNN:
    msg = "driver loaded a filesystem checkpoint"
    raise AssertionError(msg)

  monkeypatch.setattr("aminx.families.frustra_mpnn.driver.load_frustra_mpnn_checkpoint", fail_load)
  monkeypatch.setattr("aminx.families.frustra_mpnn.driver.load_frustra_mpnn_eqx", fail_load)
  monkeypatch.setattr(
    "aminx.io.weights.hf_hub_download",
    lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("network")),
  )

  with pytest.raises((ValueError, FileNotFoundError)):
    FrustraMPNNDriver().load_model(DEFAULT_CHECKPOINT_ID)

  assert decoy.read_bytes() == b"decoy-checkpoint"


def test_frustrampnn_registry_row_when_table_is_written() -> None:
  """The shipped table names the frustrampnn pin once the register script has written it."""
  table = family_checkpoints()
  row = table.get(DEFAULT_CHECKPOINT_ID)
  if row is None:
    pytest.skip(
      "frustrampnn row absent from family_weights.json; "
      "scripts/weights/register_frustrampnn_weights.py --write-table has not been run",
    )
  module = _register_module()
  assert row.family == FrustraMPNNDriver.family
  assert row.filename == module.FILENAME
  assert row.manifest_filename == module.MANIFEST_FILENAME
  assert row.sha256 == module.PINNED_ARTIFACT_SHA256


def test_eqx_loader_sets_static_subtract_mut(tmp_path: Path) -> None:
  """``subtract_mut`` is a static field, so it must come from the skeleton, not ``tree_at``."""
  import hashlib
  import io
  import json

  import equinox as eqx
  import zstandard as zstd

  from aminx.families.frustra_mpnn.weights import load_frustra_mpnn_eqx

  buffer = io.BytesIO()
  eqx.tree_serialise_leaves(buffer, FrustraMPNN(key=jax.random.PRNGKey(3)))
  payload = zstd.ZstdCompressor().compress(buffer.getvalue())
  archive = tmp_path / "toy.eqx.zst"
  archive.write_bytes(payload)
  digest = hashlib.sha256(payload).hexdigest()
  (tmp_path / "toy.manifest.json").write_text(
    json.dumps({"artifact_sha256": digest}), encoding="utf-8"
  )

  plain = load_frustra_mpnn_eqx(archive, dtype="float32")
  subtracting = load_frustra_mpnn_eqx(
    archive, dtype="float32", subtract_mut=True, expected_artifact_sha=digest
  )

  assert plain.subtract_mut is False
  assert subtracting.subtract_mut is True
  plain_leaves = jax.tree_util.tree_leaves(eqx.filter(plain, eqx.is_array))
  sub_leaves = jax.tree_util.tree_leaves(eqx.filter(subtracting, eqx.is_array))
  assert len(plain_leaves) == len(sub_leaves) > 0
  assert all(bool((a == b).all()) for a, b in zip(plain_leaves, sub_leaves, strict=True))
