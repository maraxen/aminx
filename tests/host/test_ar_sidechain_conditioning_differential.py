"""Unmocked end-to-end AR-decode side-chain conditioning differential tests (#2131).

Mirrors #3534's `test_fixed_mask_sidechain_conditioning_differential` for the AR sampling
surfaces (`runner.sample` with `length_bucketing=True` and `length_bucketing=False`, plus
`sample_multistate_poe_bead`), using a real `PrxteinLigandMPNN` serialized to a local
checkpoint file and loaded through the unmocked `prep_protein_stream_and_model` ->
`load_model` pipeline (NO mocking of `load_model`).

Pins:
1. Positive control: `sidechain_conditioning=True` (with `ligand_mpnn_use_side_chain_context`
   left unset/None so `prep.py` implies it) + non-zero `fixed_mask` perturbs AR logits > 1e-3
   relative to `sidechain_conditioning=False` under identical `fixed_mask`/`fixed_tokens`/seed,
   and matches explicit `ligand_mpnn_use_side_chain_context=True` bit-for-bit.
2. Negative control: `sidechain_conditioning=True` + all-zero (or unset) `fixed_mask` matches
   `sidechain_conditioning=False` within 1e-6 (confirming SC is strictly gated by `fixed_mask`)
   and emits no `UserWarning`.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import equinox as eqx
import jax
import numpy as np
import pytest

from aminx.host.runner import sample
from aminx.io.weights import (
  EDGE_FEATURES,
  HIDDEN_FEATURES,
  NODE_FEATURES,
  NUM_DECODER_LAYERS,
  NUM_ENCODER_LAYERS,
  NUM_LIGAND_CONTEXT_LAYERS,
  get_topology_for_checkpoint,
)
from aminx.model.ligand_mpnn import PrxteinLigandMPNN
from aminx.run.specs import SamplingSpecification
from aminx.sampling.multistate_poe import sample_multistate_poe_bead

_CHECKPOINT_ID = "ligandmpnn_v_32_020_25"
_REPO_DATA = Path(__file__).resolve().parents[1] / "data"
_CHIGNOLIN_PDB = str(_REPO_DATA / "5awl.pdb")
_UBIQUITIN_PDB = str(_REPO_DATA / "1ubq.pdb")
_CHIGNOLIN_LEN = 10
_RUNNER_MAX_LENGTH = 72  # > 64 so length_bucketing=True trims 72 -> 64
_POE_MAX_LENGTH = 80  # >= 76 so both 5awl (10) and 1ubq (76) fit
_MOVED = 1e-3
_NEG_ATOL = 1e-6


@pytest.fixture(scope="module")
def _local_ligandmpnn_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
  """Serialize a real synthetic PrxteinLigandMPNN matching ligandmpnn_v_32_020_25 topology.

  `ligand_mpnn_use_side_chain_context` is a static field, so one weight file deserializes
  identically into both `use_side_chain_context=False` and `use_side_chain_context=True`
  skeletons inside the real `load_model`.
  """
  topo = get_topology_for_checkpoint(_CHECKPOINT_ID)
  model = PrxteinLigandMPNN(
    node_features=NODE_FEATURES,
    edge_features=EDGE_FEATURES,
    hidden_features=HIDDEN_FEATURES,
    num_encoder_layers=NUM_ENCODER_LAYERS,
    num_decoder_layers=NUM_DECODER_LAYERS,
    k_neighbors=int(topo["k_neighbors"]),
    atom_context_num=int(topo["atom_context_num"]),
    num_positional_embeddings=int(topo["num_positional_embeddings"]),
    num_context_layers=NUM_LIGAND_CONTEXT_LAYERS,
    dropout_rate=0.0,
    ligand_mpnn_use_side_chain_context=False,
    key=jax.random.PRNGKey(2131),
  )
  ckpt_path = tmp_path_factory.mktemp("ligandmpnn_sc_ckpt") / f"{_CHECKPOINT_ID}.eqx"
  eqx.tree_serialise_leaves(ckpt_path, model)
  return ckpt_path


def _fixed_arrays(seq_len: int, n_fixed: int) -> tuple[np.ndarray, np.ndarray]:
  fixed_mask = np.zeros((seq_len,), dtype=np.float32)
  fixed_mask[:n_fixed] = 1.0
  fixed_tokens = np.arange(seq_len, dtype=np.int32) % 20
  return fixed_mask, fixed_tokens


@pytest.mark.knob_differential
@pytest.mark.parametrize("length_bucketing", [False, True])
def test_runner_sample_ar_sidechain_conditioning_differential(
  _local_ligandmpnn_checkpoint: Path,
  length_bucketing: bool,
) -> None:
  """runner.sample unmocked positive + negative controls for both length_bucketing modes."""
  fixed_mask, fixed_tokens = _fixed_arrays(_RUNNER_MAX_LENGTH, n_fixed=5)
  fixed_zeros = np.zeros((_RUNNER_MAX_LENGTH,), dtype=np.float32)

  def _run(
    *,
    sidechain_conditioning: bool,
    fixed_mask_arg: np.ndarray | None,
    fixed_tokens_arg: np.ndarray | None,
    use_sc_ctx: bool | None = None,
  ) -> np.ndarray:
    spec = SamplingSpecification(
      inputs=[_CHIGNOLIN_PDB],
      checkpoint_id=_CHECKPOINT_ID,
      model_local_path=str(_local_ligandmpnn_checkpoint),
      model_family="ligandmpnn",
      max_length=_RUNNER_MAX_LENGTH,
      length_bucketing=length_bucketing,
      num_samples=2,
      temperature=0.1,
      backbone_noise=0.0,
      random_seed=42,
      return_logits=True,
      sidechain_conditioning=sidechain_conditioning,
      ligand_mpnn_use_side_chain_context=use_sc_ctx,
      fixed_mask=fixed_mask_arg,
      fixed_tokens=fixed_tokens_arg,
    )
    out = sample(spec)
    return np.asarray(out["logits"])[..., :_CHIGNOLIN_LEN, :]

  logits_off = _run(
    sidechain_conditioning=False,
    fixed_mask_arg=fixed_mask,
    fixed_tokens_arg=fixed_tokens,
  )
  logits_on_implied = _run(
    sidechain_conditioning=True,
    fixed_mask_arg=fixed_mask,
    fixed_tokens_arg=fixed_tokens,
    use_sc_ctx=None,
  )
  logits_on_explicit = _run(
    sidechain_conditioning=True,
    fixed_mask_arg=fixed_mask,
    fixed_tokens_arg=fixed_tokens,
    use_sc_ctx=True,
  )

  # Positive control: revealed side chains perturb AR logits > 1e-3 (including designable residues).
  delta_pos = float(np.abs(logits_on_implied - logits_off).max())
  assert delta_pos > _MOVED, (
    f"length_bucketing={length_bucketing}: expected SC+fixed_mask delta > {_MOVED}, got {delta_pos}"
  )
  designable = fixed_mask[:_CHIGNOLIN_LEN] == 0
  delta_designable = float(np.abs(logits_on_implied[..., designable, :] - logits_off[..., designable, :]).max())
  assert delta_designable > _MOVED, (
    f"length_bucketing={length_bucketing}: expected designable SC delta > {_MOVED}, got {delta_designable}"
  )

  # Parity with explicit ligand_mpnn_use_side_chain_context=True: implied path is bit-for-bit equal.
  np.testing.assert_array_equal(logits_on_implied, logits_on_explicit)

  # Negative control 1: all-zero fixed_mask strictly gates off SC (< 1e-6 vs SC-off).
  logits_zero_off = _run(
    sidechain_conditioning=False,
    fixed_mask_arg=fixed_zeros,
    fixed_tokens_arg=None,
  )
  with warnings.catch_warnings(record=True) as caught_zero:
    warnings.simplefilter("always", UserWarning)
    logits_zero_on = _run(
      sidechain_conditioning=True,
      fixed_mask_arg=fixed_zeros,
      fixed_tokens_arg=None,
    )
  delta_zero = float(np.abs(logits_zero_on - logits_zero_off).max())
  assert delta_zero < _NEG_ATOL, (
    f"length_bucketing={length_bucketing}: expected SC+zero fixed_mask delta < {_NEG_ATOL}, got {delta_zero}"
  )
  assert not [w for w in caught_zero if "structures are padded to max_length=" not in str(w.message)]

  # Negative control 2: unset fixed_mask=None also matches SC-off (< 1e-6) with no UserWarning.
  logits_none_off = _run(
    sidechain_conditioning=False,
    fixed_mask_arg=None,
    fixed_tokens_arg=None,
  )
  with warnings.catch_warnings(record=True) as caught_none:
    warnings.simplefilter("always", UserWarning)
    logits_none_on = _run(
      sidechain_conditioning=True,
      fixed_mask_arg=None,
      fixed_tokens_arg=None,
    )
  delta_none = float(np.abs(logits_none_on - logits_none_off).max())
  assert delta_none < _NEG_ATOL, (
    f"length_bucketing={length_bucketing}: expected SC+unset fixed_mask delta < {_NEG_ATOL}, got {delta_none}"
  )
  assert not [w for w in caught_none if "structures are padded to max_length=" not in str(w.message)]


@pytest.mark.knob_differential
def test_multistate_poe_bead_ar_sidechain_conditioning_differential(
  _local_ligandmpnn_checkpoint: Path,
) -> None:
  """sample_multistate_poe_bead unmocked positive + negative controls."""
  fixed_mask, fixed_tokens = _fixed_arrays(_POE_MAX_LENGTH, n_fixed=5)
  fixed_zeros = np.zeros((_POE_MAX_LENGTH,), dtype=np.float32)
  inputs = [_CHIGNOLIN_PDB, _UBIQUITIN_PDB]
  key = jax.random.PRNGKey(2131)

  def _run(
    *,
    sidechain_conditioning: bool,
    fixed_mask_arg: np.ndarray | None,
    fixed_tokens_arg: np.ndarray | None,
    use_sc_ctx: bool | None = None,
  ) -> np.ndarray:
    spec = SamplingSpecification(
      inputs=inputs,
      batch_size=len(inputs),
      checkpoint_id=_CHECKPOINT_ID,
      model_local_path=str(_local_ligandmpnn_checkpoint),
      model_family="ligandmpnn",
      multi_state_strategy="product",
      max_length=_POE_MAX_LENGTH,
      temperature=0.1,
      backbone_noise=0.0,
      random_seed=42,
      return_logits=True,
      sidechain_conditioning=sidechain_conditioning,
      ligand_mpnn_use_side_chain_context=use_sc_ctx,
      fixed_mask=fixed_mask_arg,
      fixed_tokens=fixed_tokens_arg,
    )
    _, logits = sample_multistate_poe_bead(spec, key, n_samples=2)
    return np.asarray(logits)[..., :_CHIGNOLIN_LEN, :]

  logits_off = _run(
    sidechain_conditioning=False,
    fixed_mask_arg=fixed_mask,
    fixed_tokens_arg=fixed_tokens,
  )
  logits_on_implied = _run(
    sidechain_conditioning=True,
    fixed_mask_arg=fixed_mask,
    fixed_tokens_arg=fixed_tokens,
    use_sc_ctx=None,
  )
  logits_on_explicit = _run(
    sidechain_conditioning=True,
    fixed_mask_arg=fixed_mask,
    fixed_tokens_arg=fixed_tokens,
    use_sc_ctx=True,
  )

  delta_pos = float(np.abs(logits_on_implied - logits_off).max())
  assert delta_pos > _MOVED, f"PoE bead: expected SC+fixed_mask delta > {_MOVED}, got {delta_pos}"
  designable = fixed_mask[:_CHIGNOLIN_LEN] == 0
  delta_designable = float(
    np.abs(logits_on_implied[..., designable, :] - logits_off[..., designable, :]).max(),
  )
  assert delta_designable > _MOVED, (
    f"PoE bead: expected designable SC delta > {_MOVED}, got {delta_designable}"
  )
  np.testing.assert_array_equal(logits_on_implied, logits_on_explicit)

  # Negative controls: all-zero and unset fixed_mask strictly gate off SC (< 1e-6 vs SC-off) without UserWarning.
  logits_zero_off = _run(
    sidechain_conditioning=False,
    fixed_mask_arg=fixed_zeros,
    fixed_tokens_arg=None,
  )
  with warnings.catch_warnings(record=True) as caught_zero:
    warnings.simplefilter("always", UserWarning)
    logits_zero_on = _run(
      sidechain_conditioning=True,
      fixed_mask_arg=fixed_zeros,
      fixed_tokens_arg=None,
    )
  delta_zero = float(np.abs(logits_zero_on - logits_zero_off).max())
  assert delta_zero < _NEG_ATOL, (
    f"PoE bead: expected SC+zero fixed_mask delta < {_NEG_ATOL}, got {delta_zero}"
  )
  assert not caught_zero

  logits_none_off = _run(
    sidechain_conditioning=False,
    fixed_mask_arg=None,
    fixed_tokens_arg=None,
  )
  with warnings.catch_warnings(record=True) as caught_none:
    warnings.simplefilter("always", UserWarning)
    logits_none_on = _run(
      sidechain_conditioning=True,
      fixed_mask_arg=None,
      fixed_tokens_arg=None,
    )
  delta_none = float(np.abs(logits_none_on - logits_none_off).max())
  assert delta_none < _NEG_ATOL, (
    f"PoE bead: expected SC+unset fixed_mask delta < {_NEG_ATOL}, got {delta_none}"
  )
  assert not caught_none
