"""Fixtures specific to host coverage tests."""

import contextlib
import inspect
from collections.abc import Iterator

import jax
import pytest
from jax import random

from aminx.model.ligand_mpnn import PrxteinLigandMPNN


def _session_x64_baseline(config: pytest.Config, *, fallback: bool) -> bool:
  """Return the session-start ``jax_enable_x64`` baseline recorded by ``tests/conftest.py``."""
  for plugin in config.pluginmanager.get_plugins():
    baseline = getattr(plugin, "_X64_BASELINE", None)
    if isinstance(baseline, list) and baseline:
      return bool(baseline[0])
  return fallback


@contextlib.contextmanager
def _scoped_host_f32(config: pytest.Config) -> Iterator[None]:
  """Temporarily force float32 mode and restore the session x64 baseline on exit."""
  previous = bool(getattr(jax.config, "jax_enable_x64", False))
  baseline = _session_x64_baseline(config, fallback=previous)
  if previous:
    jax.config.update("jax_enable_x64", val=False)
  try:
    yield
  finally:
    # Only restore a True baseline when the flag is still at our forced False;
    # if a test in a False-baseline session leaked True, leave it so
    # tests/conftest.py:pytest_runtest_logfinish records the leak and restores it.
    if baseline and not bool(getattr(jax.config, "jax_enable_x64", False)):
      jax.config.update("jax_enable_x64", val=True)


def pytest_collection_finish(session: pytest.Session) -> None:
  """Undo collection-time ``jax_enable_x64`` leaks before the first test runs (#3519).

  Modules imported during collection (e.g. parity vehicles) can enable ``jax_enable_x64``
  after ``tests/conftest.py`` recorded ``_X64_BASELINE`` in ``pytest_sessionstart``.
  Restoring the baseline here prevents the first selected host test from building float64
  skeletons against float32 checkpoints.
  """
  baseline = _session_x64_baseline(session.config, fallback=False)
  if bool(getattr(jax.config, "jax_enable_x64", False)) != baseline:
    jax.config.update("jax_enable_x64", val=baseline)


@pytest.fixture(scope="module", autouse=True)
def _host_f32_module(request: pytest.FixtureRequest) -> Iterator[None]:
  """Ensure module-scoped host fixtures run in float32 mode even if x64 is enabled (#3519)."""
  with _scoped_host_f32(request.config):
    yield


@pytest.fixture(autouse=True)
def _host_f32_function(request: pytest.FixtureRequest) -> Iterator[None]:
  """Run each host test in float32 mode and restore the session baseline on exit (#3519)."""
  with _scoped_host_f32(request.config):
    yield


@pytest.fixture(scope="module")
def minimal_model() -> PrxteinLigandMPNN:
    """Create a minimal PrxteinLigandMPNN for testing.

    Uses tiny dimensions (1 encoder layer, 1 decoder layer, 16 hidden dims)
    for fast instantiation and testing.
    """
    key = jax.random.key(42)
    model = PrxteinLigandMPNN(
        node_features=16,
        edge_features=16,
        hidden_features=16,
        num_encoder_layers=1,
        num_decoder_layers=1,
        k_neighbors=3,
        num_context_layers=1,
        num_positional_embeddings=8,
        num_amino_acids=21,
        vocab_size=21,
        dropout_rate=0.0,  # Disable dropout for determinism
        ligand_l_chunk=16,
        ligand_mpnn_use_side_chain_context=False,
        key=key,
    )
    return model
