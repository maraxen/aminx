"""Shared fixtures for the weight-resolution tests."""

from __future__ import annotations

import pytest

from aminx.io import weights as weights_mod


@pytest.fixture(autouse=True)
def _no_hub_manifest_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
  """Resolve weights the way a built wheel does: with no hub-assets manifest in reach.

  These tests were written against the legacy route (packaged resource, then the Hub at the
  global pin) and fake ``hf_hub_download`` with bytes the manifest would not vouch for. In a
  source checkout the real manifest is discoverable, so without this they would exercise the
  manifest route by accident. ``test_weight_manifest_route.py`` opts back in on purpose.
  """
  monkeypatch.setattr(weights_mod, "_manifest_or_none", lambda: None)
