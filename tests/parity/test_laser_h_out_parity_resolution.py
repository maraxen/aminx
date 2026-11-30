# ruff: noqa: S101, SLF001
"""CPU checks for laser_h_out parity resolution. No oracle."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("prody", reason="needs the laser extra")

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "scripts" / "parity" / "laser_h_out_parity.py"
_SIDECAR = _REPO / "scripts" / "parity" / "laser_h_out_parity.bth.toml"


def _load():  # noqa: ANN202
  spec = importlib.util.spec_from_file_location("laser_h_out_parity_resolution", _SCRIPT)
  assert spec is not None
  assert spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


_MOD = _load()


def test_worst_exact_match() -> None:
  got = np.array([[1.0, 2.0], [np.nan, 4.0]], dtype=np.float64)
  ref = got.copy()
  ok, err, worst = _MOD._worst(got, ref, atol=0.0, rtol=0.0)
  assert ok is True
  assert err == 0.0
  assert worst == ""


def test_worst_nan_mask_mismatch() -> None:
  got = np.array([[1.0, 0.0], [0.0, np.nan], [0.0, 0.0]], dtype=np.float64)
  ref = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
  ok, err, worst = _MOD._worst(got, ref, atol=5e-5, rtol=0.0)
  assert ok is False
  assert math.isinf(err)
  assert worst == "1"


def test_worst_reports_row_of_max_abs_err() -> None:
  got = np.zeros((4, 2, 3), dtype=np.float64)
  ref = np.zeros((4, 2, 3), dtype=np.float64)
  got[3, 1, 2] = 0.5
  got[1, 0, 0] = 0.04
  ok, err, worst = _MOD._worst(got, ref, atol=1e-4, rtol=0.0)
  assert ok is False
  assert err == pytest.approx(0.5)
  assert worst == "3"

  inside = np.zeros_like(ref)
  inside[3, 1, 2] = 4e-5
  ok_inside, err_inside, worst_inside = _MOD._worst(inside, ref, atol=5e-5, rtol=0.0)
  assert ok_inside is True
  assert err_inside == pytest.approx(4e-5)
  assert worst_inside == "3"


def test_fail_payload_emits_every_schema_field(tmp_path: Path) -> None:
  schema = tomllib.loads(_SIDECAR.read_text(encoding="utf-8"))["result_schema"]
  payload = _MOD._fail_payload()
  assert set(payload) == set(schema)
  out = tmp_path / "nested" / "payload.json"
  _MOD._write_payload(out, payload)
  written = json.loads(out.read_text(encoding="utf-8"))
  assert list(written) == sorted(written)
  ready = _MOD._json_ready({"err": float("inf")})
  encoded = json.dumps(ready, allow_nan=False)
  assert encoded == '{"err": "inf"}'
