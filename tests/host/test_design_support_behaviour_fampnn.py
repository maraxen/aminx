# ruff: noqa: S101
"""FAMPNN: its cases of ``tests.host.design_support_cases``."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.host.design_support_cases import cases, check_declarations


@pytest.mark.parametrize(("family", "purpose"), cases("fampnn"))
def test_declarations_match_what_the_driver_does(
  family: str,
  purpose: str,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  check_declarations(family, purpose, tmp_path, monkeypatch)
