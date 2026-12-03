"""CPU tests for the FrustraMPNN api-parity band check and perturbed archive.

No network and no sealed oracle. The archive under test is a randomly
initialised FrustraMPNN written in the test's temporary directory.
"""

# ruff: noqa: S101

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import jax
import numpy as np
import pytest

from aminx.families.frustra_mpnn.model import FrustraMPNN
from aminx.families.frustra_mpnn.weights import load_frustra_mpnn_eqx

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "parity" / "frustrampnn_api_parity.py"


def _load_api_module() -> ModuleType:
  spec = importlib.util.spec_from_file_location("_frustrampnn_api_parity_test", SCRIPT_PATH)
  if spec is None or spec.loader is None:
    msg = f"cannot load {SCRIPT_PATH}"
    raise RuntimeError(msg)
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


def test_within_owner_band_uses_atol_and_rtol() -> None:
  """A difference inside atol+rtol*|ref| is in band; one past it is not.

  The in/out cases sit at 0.5x and 1.5x the limit, not on it: at float32, ``1 + 2e-4``
  rounds to ``1.00020003`` and an on-the-boundary case would test rounding, not the band.
  """
  module = _load_api_module()
  reference = np.array([0.0, 1.0], dtype=np.float32)
  atol = 1e-4
  rtol = 1e-4
  limit = atol + rtol * np.abs(reference)
  assert module.within_owner_band(reference, reference, atol=atol, rtol=rtol)
  assert module.within_owner_band(reference + 0.5 * limit, reference, atol=atol, rtol=rtol)
  assert not module.within_owner_band(reference + 1.5 * limit, reference, atol=atol, rtol=rtol)
  # rtol does not widen the band at zero, so 1.5e-4 is out at 0 and in at 1.
  mixed = np.array([1.5e-4, 1.0 + 1.5e-4], dtype=np.float64)
  assert not module.within_owner_band(mixed, reference, atol=atol, rtol=rtol)
  assert module.max_abs_diff(reference + 0.5 * limit, reference) == pytest.approx(
    float(np.max(0.5 * limit)), rel=1e-3
  )


def test_build_perturbed_archive_scales_output_weight(tmp_path: Path) -> None:
  """The rebuilt archive hashes to its manifest and scales one output weight by 1.01."""
  prev_x64 = bool(getattr(jax.config, "jax_enable_x64", False))
  jax.config.update("jax_enable_x64", val=False)
  try:
    module = _load_api_module()
    model = FrustraMPNN(key=jax.random.PRNGKey(0))
    archive = tmp_path / "toy.eqx.zst"
    module.write_eqx_zst(model, archive, {"source_sha256": "ab" * 32})
    perturbed = module.build_perturbed_archive(archive, tmp_path / "out")

    manifest = json.loads(
      perturbed.with_name(perturbed.name.removesuffix(".eqx.zst") + ".manifest.json").read_text(
        encoding="utf-8",
      ),
    )
    digest = hashlib.sha256(perturbed.read_bytes()).hexdigest()
    assert manifest["artifact_sha256"] == digest

    loaded = load_frustra_mpnn_eqx(perturbed, dtype="float32")
    original = np.asarray(model.both_out.layers[2].weight)
    scaled = np.asarray(loaded.both_out.layers[2].weight)
    assert np.allclose(scaled, original * module.OUTPUT_WEIGHT_SCALE)
    assert module.max_abs_diff(scaled, original) > module.ATOL
  finally:
    jax.config.update("jax_enable_x64", val=prev_x64)
