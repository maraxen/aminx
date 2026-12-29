"""A Git LFS pointer must never be returned as weights.

An unsmudged checkout leaves ~130-byte pointer files where the packaged weights should be. The
0.5.3 wheel shipped one for ``ideal_geometry.npz``. Here the packaged branch must treat a
pointer as absent and fall through to the pinned Hub revision, and an authoritative weights
directory must refuse one outright instead of falling through.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from aminx.io import weights as weights_mod
from aminx.io.weights import HF_REVISION, WEIGHTS_DIR_ENV, _resolve_weight_path

NAME = "proteinmpnn_v_48_020.eqx.zst"
POINTER = b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"0" * 64 + b"\nsize 7\n"


def _packaged_pointer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  pkg = tmp_path / "model_params"
  pkg.mkdir()
  (pkg / NAME).write_bytes(POINTER)
  monkeypatch.setattr(weights_mod, "files", lambda _name: pkg)
  monkeypatch.delenv(WEIGHTS_DIR_ENV, raising=False)
  monkeypatch.delenv(weights_mod.REVISION_ENV, raising=False)


def test_packaged_pointer_falls_through_to_the_pinned_hub_revision(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  _packaged_pointer(tmp_path, monkeypatch)
  real = tmp_path / "snapshots" / HF_REVISION / NAME
  real.parent.mkdir(parents=True)
  real.write_bytes(b"real weights")
  calls: list[dict[str, Any]] = []

  def fake_download(**kwargs: Any) -> str:
    calls.append(kwargs)
    return str(real)

  monkeypatch.setattr(weights_mod, "hf_hub_download", fake_download)

  source, path = _resolve_weight_path(NAME)

  assert source == "hub"
  assert Path(path).read_bytes() == b"real weights"
  assert calls[0]["revision"] == HF_REVISION


def test_packaged_pointer_with_unreachable_hub_raises_instead_of_returning_the_pointer(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  _packaged_pointer(tmp_path, monkeypatch)

  def offline(**_: Any) -> str:
    msg = "offline and not cached"
    raise OSError(msg)

  monkeypatch.setattr(weights_mod, "hf_hub_download", offline)
  with pytest.raises(OSError, match="offline and not cached"):
    _resolve_weight_path(NAME)


def test_explicit_weights_dir_with_a_pointer_fails_closed(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  authoritative = tmp_path / "weights"
  authoritative.mkdir()
  (authoritative / NAME).write_bytes(POINTER)
  monkeypatch.setenv(WEIGHTS_DIR_ENV, str(authoritative))

  def must_not_download(**_: Any) -> str:
    msg = "the Hub must not be consulted when the explicit directory is authoritative"
    raise AssertionError(msg)

  monkeypatch.setattr(weights_mod, "hf_hub_download", must_not_download)
  with pytest.raises(ValueError, match="Git LFS pointer"):
    _resolve_weight_path(NAME)


def test_real_packaged_file_is_still_returned_as_packaged(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  pkg = tmp_path / "model_params"
  pkg.mkdir()
  (pkg / NAME).write_bytes(b"real weights")
  monkeypatch.setattr(weights_mod, "files", lambda _name: pkg)
  monkeypatch.delenv(WEIGHTS_DIR_ENV, raising=False)

  source, path = _resolve_weight_path(NAME)

  assert (source, Path(path).read_bytes()) == ("packaged", b"real weights")
