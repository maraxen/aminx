"""Side-chain conditioning differential & failure tests for make_sample_sequences (#2131).

Pins the direct sampling factory (`make_sample_sequences`) with a real
`PrxteinLigandMPNN(ligand_mpnn_use_side_chain_context=True)`:
- Passing `atom_37` and `atom_37_mask` with a non-zero `fixed_mask` perturbs logits
  > 1e-3 relative to the same weights with `ligand_mpnn_use_side_chain_context=False`.
- Negative control: an all-zero `fixed_mask` leaves logits identical (< 1e-6) to SC-off,
  confirming side-chain context is strictly gated by `fixed_mask`.
- Omitting `atom_37` (or `atom_37_mask`) raises loudly at `ligand_features.py` instead of
  silently dropping side-chain conditioning.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.model.ligand_mpnn import PrxteinLigandMPNN
from aminx.sampling.sample import make_sample_sequences

_MOVED = 1e-3
_NEG_ATOL = 1e-6


def _small_ligand_model(*, use_sc: bool, seed: int = 11) -> PrxteinLigandMPNN:
  """Construct a small real PrxteinLigandMPNN in inference mode (identical weights per seed)."""
  model = PrxteinLigandMPNN(
    node_features=32,
    edge_features=32,
    hidden_features=32,
    num_encoder_layers=2,
    num_decoder_layers=2,
    k_neighbors=6,
    num_context_layers=2,
    dropout_rate=0.0,
    ligand_mpnn_use_side_chain_context=use_sc,
    key=jax.random.PRNGKey(seed),
  )
  return eqx.nn.inference_mode(model, value=True)


def _synthetic_structure(*, seq_len: int = 10) -> dict[str, jax.Array]:
  rng = np.random.default_rng(2131)
  coords = rng.normal(scale=4.0, size=(seq_len, 4, 3)).astype(np.float32)
  atom_37 = rng.normal(scale=4.0, size=(seq_len, 37, 3)).astype(np.float32)
  atom_37[:, :4, :] = coords
  atom_37_mask = np.ones((seq_len, 37), dtype=np.float32)
  return {
    "coords": jnp.asarray(coords),
    "mask": jnp.ones((seq_len,), dtype=jnp.float32),
    "residue_index": jnp.arange(seq_len, dtype=jnp.int32),
    "chain_index": jnp.zeros((seq_len,), dtype=jnp.int32),
    "atom_37": jnp.asarray(atom_37),
    "atom_37_mask": jnp.asarray(atom_37_mask),
    "fixed_nonzero": jnp.zeros((seq_len,), dtype=jnp.float32).at[: seq_len // 2].set(1.0),
    "fixed_zeros": jnp.zeros((seq_len,), dtype=jnp.float32),
    "fixed_tokens": jnp.arange(seq_len, dtype=jnp.int32) % 20,
  }


def test_make_sample_sequences_temperature_sc_differential_and_negative_control() -> None:
  """Temperature AR sampler: SC+fixed_mask moves logits > 1e-3; all-zero fixed_mask matches SC-off."""
  inp = _synthetic_structure(seq_len=10)
  key = jax.random.PRNGKey(7)

  model_sc_on = _small_ligand_model(use_sc=True, seed=11)
  model_sc_off = _small_ligand_model(use_sc=False, seed=11)

  sample_sc_on = make_sample_sequences(model_sc_on, sampling_strategy="temperature")
  sample_sc_off = make_sample_sequences(model_sc_off, sampling_strategy="temperature")

  _, logits_on_fixed, _ = sample_sc_on(
    key,
    inp["coords"],
    inp["mask"],
    inp["residue_index"],
    inp["chain_index"],
    fixed_mask=inp["fixed_nonzero"],
    fixed_tokens=inp["fixed_tokens"],
    atom_37=inp["atom_37"],
    atom_37_mask=inp["atom_37_mask"],
  )
  _, logits_off_fixed, _ = sample_sc_off(
    key,
    inp["coords"],
    inp["mask"],
    inp["residue_index"],
    inp["chain_index"],
    fixed_mask=inp["fixed_nonzero"],
    fixed_tokens=inp["fixed_tokens"],
  )

  delta_pos = float(np.abs(np.asarray(logits_on_fixed) - np.asarray(logits_off_fixed)).max())
  assert delta_pos > _MOVED, f"Expected SC+fixed_mask to move logits > {_MOVED}, got {delta_pos}"

  # Designable positions specifically must feel the revealed fixed-position side chains.
  designable = np.asarray(inp["fixed_nonzero"]) == 0
  delta_designable = float(
    np.abs(np.asarray(logits_on_fixed)[designable] - np.asarray(logits_off_fixed)[designable]).max(),
  )
  assert delta_designable > _MOVED, (
    f"Expected SC+fixed_mask to move designable logits > {_MOVED}, got {delta_designable}"
  )

  # Negative control: all-zero fixed_mask -> chain_mask=1 everywhere -> SC masked out completely.
  _, logits_on_zero, _ = sample_sc_on(
    key,
    inp["coords"],
    inp["mask"],
    inp["residue_index"],
    inp["chain_index"],
    fixed_mask=inp["fixed_zeros"],
    fixed_tokens=inp["fixed_tokens"],
    atom_37=inp["atom_37"],
    atom_37_mask=inp["atom_37_mask"],
  )
  _, logits_off_zero, _ = sample_sc_off(
    key,
    inp["coords"],
    inp["mask"],
    inp["residue_index"],
    inp["chain_index"],
    fixed_mask=inp["fixed_zeros"],
    fixed_tokens=inp["fixed_tokens"],
  )
  delta_neg = float(np.abs(np.asarray(logits_on_zero) - np.asarray(logits_off_zero)).max())
  assert delta_neg < _NEG_ATOL, (
    f"Expected SC with all-zero fixed_mask to match SC-off (< {_NEG_ATOL}), got {delta_neg}"
  )


def test_make_sample_sequences_temperature_raises_when_atom37_omitted() -> None:
  """Omitting atom_37 (or atom_37_mask) with use_side_chain_context=True must raise loudly."""
  inp = _synthetic_structure(seq_len=8)
  model_sc_on = _small_ligand_model(use_sc=True, seed=13)
  sample_sc_on = make_sample_sequences(model_sc_on, sampling_strategy="temperature")

  with pytest.raises(ValueError, match="atom_37 and atom_37_mask must be provided"):
    sample_sc_on(
      jax.random.PRNGKey(0),
      inp["coords"],
      inp["mask"],
      inp["residue_index"],
      inp["chain_index"],
      fixed_mask=inp["fixed_nonzero"],
      fixed_tokens=inp["fixed_tokens"],
    )

  with pytest.raises(ValueError, match="atom_37 and atom_37_mask must be provided"):
    sample_sc_on(
      jax.random.PRNGKey(0),
      inp["coords"],
      inp["mask"],
      inp["residue_index"],
      inp["chain_index"],
      fixed_mask=inp["fixed_nonzero"],
      fixed_tokens=inp["fixed_tokens"],
      atom_37=inp["atom_37"],
    )


def test_make_sample_sequences_straight_through_sc_differential_and_omission() -> None:
  """Straight-through sampler forwards atom_37/atom_37_mask and raises when omitted."""
  inp = _synthetic_structure(seq_len=8)
  key = jax.random.PRNGKey(19)

  model_sc_on = _small_ligand_model(use_sc=True, seed=17)
  model_sc_off = _small_ligand_model(use_sc=False, seed=17)

  ste_on = make_sample_sequences(model_sc_on, sampling_strategy="straight_through")
  ste_off = make_sample_sequences(model_sc_off, sampling_strategy="straight_through")

  _, logits_on, _ = ste_on(
    key,
    inp["coords"],
    inp["mask"],
    inp["residue_index"],
    inp["chain_index"],
    fixed_mask=inp["fixed_nonzero"],
    fixed_tokens=inp["fixed_tokens"],
    iterations=2,
    atom_37=inp["atom_37"],
    atom_37_mask=inp["atom_37_mask"],
  )
  _, logits_off, _ = ste_off(
    key,
    inp["coords"],
    inp["mask"],
    inp["residue_index"],
    inp["chain_index"],
    fixed_mask=inp["fixed_nonzero"],
    fixed_tokens=inp["fixed_tokens"],
    iterations=2,
  )
  delta_pos = float(np.abs(np.asarray(logits_on) - np.asarray(logits_off)).max())
  assert delta_pos > _MOVED, f"Expected STE SC+fixed_mask to move logits > {_MOVED}, got {delta_pos}"

  # Negative control: all-zero fixed_mask strictly gates off SC (< 1e-6 vs SC-off).
  _, logits_on_zeros, _ = ste_on(
    key,
    inp["coords"],
    inp["mask"],
    inp["residue_index"],
    inp["chain_index"],
    fixed_mask=inp["fixed_zeros"],
    fixed_tokens=None,
    iterations=2,
    atom_37=inp["atom_37"],
    atom_37_mask=inp["atom_37_mask"],
  )
  _, logits_off_zeros, _ = ste_off(
    key,
    inp["coords"],
    inp["mask"],
    inp["residue_index"],
    inp["chain_index"],
    fixed_mask=inp["fixed_zeros"],
    fixed_tokens=None,
    iterations=2,
  )
  delta_neg = float(np.abs(np.asarray(logits_on_zeros) - np.asarray(logits_off_zeros)).max())
  assert delta_neg < _NEG_ATOL, f"Expected STE SC+zero fixed_mask delta < {_NEG_ATOL}, got {delta_neg}"

  with pytest.raises(ValueError, match="atom_37 and atom_37_mask must be provided"):
    ste_on(
      key,
      inp["coords"],
      inp["mask"],
      inp["residue_index"],
      inp["chain_index"],
      fixed_mask=inp["fixed_nonzero"],
      fixed_tokens=inp["fixed_tokens"],
      iterations=2,
    )
