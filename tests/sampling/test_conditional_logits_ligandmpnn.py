"""LigandMPNN coverage for split/batched conditional logits and Jacobian factories (#2096)."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.inference import score_conditional
from aminx.inference.bundle_builder import build_inference_bundle
from aminx.inference.logits import make_stage_set
from aminx.model.ligand_mpnn import PrxteinLigandMPNN
from aminx.sampling.conditional_logits import (
  make_batched_conditional_logits_fn,
  make_batched_conditional_logits_split_fn,
  make_conditional_logits_fn,
  make_encoding_conditional_logits_split_fn,
)
from aminx.utils.autoregression import full_context_ar_mask
from aminx.utils.forward_jac import (
  NUM_TOKENS,
  make_categorical_jacobian_fn,
  make_reference_categorical_jacobian_fn,
)
from aminx.utils.reverse_jac import make_reverse_jacobian_score_fn

_SEQ_LEN = 8
_ATOM_CTX = 6
_LIG_ATOMS = 4


def _make_ligand_model(
  *,
  seed: int = 0,
  use_side_chain_context: bool = False,
) -> PrxteinLigandMPNN:
  model = PrxteinLigandMPNN(
    node_features=32,
    edge_features=32,
    hidden_features=32,
    num_encoder_layers=1,
    num_decoder_layers=2,
    k_neighbors=6,
    num_context_layers=1,
    dropout_rate=0.0,
    ligand_l_chunk=0,
    atom_context_num=_ATOM_CTX,
    ligand_mpnn_use_side_chain_context=use_side_chain_context,
    key=jax.random.PRNGKey(seed),
  )
  # Scale w_out/w_s_embed so the random-init decoder Jacobian (suppressed by 1/30 neighbor
  # averaging) has O(0.1) trained-checkpoint scale rather than O(1e-3).
  model = eqx.tree_at(
    lambda m: (m.w_out.weight, m.w_s_embed.weight),
    model,
    (model.w_out.weight * 8.0, model.w_s_embed.weight * 8.0),
  )
  return eqx.tree_inference(model, value=True)


def _synthetic_protein_and_ligand(seed: int = 1) -> dict[str, jax.Array]:
  rng = np.random.default_rng(seed)
  coords = jnp.asarray(rng.normal(scale=4.0, size=(_SEQ_LEN, 37, 3)).astype(np.float32))
  mask = jnp.ones((_SEQ_LEN,), dtype=jnp.float32)
  residue_index = jnp.arange(_SEQ_LEN, dtype=jnp.int32)
  chain_index = jnp.zeros((_SEQ_LEN,), dtype=jnp.int32)
  sequence = jnp.asarray(rng.integers(0, 20, size=(_SEQ_LEN,), dtype=np.int32))
  atom_37_mask = jnp.ones((_SEQ_LEN, 37), dtype=jnp.float32)

  # Place ligand atoms close to residue CA atoms so radial basis features are strongly active.
  ca = np.asarray(coords[:, 1, :])
  lig_offset = rng.normal(scale=2.5, size=(_SEQ_LEN, _LIG_ATOMS, 3)).astype(np.float32)
  ligand_coords = jnp.asarray(ca[:, None, :] + lig_offset)
  ligand_atom_types = jnp.asarray(
    rng.choice([6, 7, 8, 16], size=(_SEQ_LEN, _LIG_ATOMS)).astype(np.int32),
  )
  ligand_mask = jnp.ones((_SEQ_LEN, _LIG_ATOMS), dtype=jnp.float32)

  return {
    "coords": coords,
    "mask": mask,
    "residue_index": residue_index,
    "chain_index": chain_index,
    "sequence": sequence,
    "atom_37": coords,
    "atom_37_mask": atom_37_mask,
    "ligand_coords": ligand_coords,
    "ligand_atom_types": ligand_atom_types,
    "ligand_mask": ligand_mask,
  }


@pytest.mark.parametrize("backbone_noise", [0.0, 0.2])
def test_split_fn_ligand_free_matches_conditional_and_kernel(backbone_noise: float) -> None:
  """(a) Ligand-free split fn matches make_conditional_logits_fn and score_conditional.kernel."""
  model = _make_ligand_model(seed=10)
  data = _synthetic_protein_and_ligand(seed=11)
  key = jax.random.PRNGKey(2)

  encode_fn, decode_fn = make_encoding_conditional_logits_split_fn(model)
  encoding = encode_fn(
    data["coords"],
    data["mask"],
    data["residue_index"],
    data["chain_index"],
    backbone_noise=backbone_noise,
    prng_key=key,
  )
  split_logits = decode_fn(encoding, data["sequence"])

  cond_fn = make_conditional_logits_fn(model)
  cond_logits = cond_fn(
    key,
    data["coords"],
    data["mask"],
    data["residue_index"],
    data["chain_index"],
    data["sequence"],
    backbone_noise=backbone_noise,
  )

  bundle, config = build_inference_bundle(
    coords=data["coords"],
    mask=data["mask"],
    residue_index=data["residue_index"],
    chain_index=data["chain_index"],
    sequence=data["sequence"],
    backbone_noise=backbone_noise,
    mode="score_conditional",
    inference=True,
  )
  kernel_logits = score_conditional.kernel(model, key, bundle, config, make_stage_set())

  assert np.all(np.isfinite(np.asarray(split_logits)))
  assert float(np.max(np.abs(np.asarray(split_logits)))) > 0.0
  np.testing.assert_allclose(
    np.asarray(split_logits), np.asarray(cond_logits), rtol=1e-5, atol=1e-5,
  )
  np.testing.assert_allclose(
    np.asarray(split_logits), np.asarray(kernel_logits), rtol=1e-5, atol=1e-5,
  )


@pytest.mark.parametrize("backbone_noise", [0.0, 0.2])
def test_batched_split_fn_ligand_free_matches_conditional_and_kernel(backbone_noise: float) -> None:
  """(a) Batched split and monolithic fns on LigandMPNN match make_conditional_logits_fn."""
  model = _make_ligand_model(seed=12)
  data = _synthetic_protein_and_ligand(seed=13)
  rng = np.random.default_rng(14)
  candidates = jnp.asarray(rng.integers(0, 20, size=(3, _SEQ_LEN), dtype=np.int32))
  replicate_keys = jax.random.split(jax.random.PRNGKey(5), 2)

  batched_encode_fn, batched_decode_fn = make_batched_conditional_logits_split_fn(model)
  encodings = batched_encode_fn(
    data["coords"],
    data["mask"],
    data["residue_index"],
    data["chain_index"],
    replicate_keys,
    backbone_noise=backbone_noise,
  )
  batched_logits = batched_decode_fn(encodings, candidates)
  assert batched_logits.shape == (2, 3, _SEQ_LEN, NUM_TOKENS)

  monolithic_logits = make_batched_conditional_logits_fn(model)(
    data["coords"],
    data["mask"],
    data["residue_index"],
    data["chain_index"],
    replicate_keys,
    candidates,
    backbone_noise=backbone_noise,
  )
  np.testing.assert_allclose(
    np.asarray(batched_logits), np.asarray(monolithic_logits), rtol=1e-5, atol=1e-5,
  )

  cond_fn = make_conditional_logits_fn(model)
  for r, rkey in enumerate(replicate_keys):
    for c in range(candidates.shape[0]):
      expected = cond_fn(
        rkey,
        data["coords"],
        data["mask"],
        data["residue_index"],
        data["chain_index"],
        candidates[c],
        backbone_noise=backbone_noise,
      )
      np.testing.assert_allclose(
        np.asarray(batched_logits[r, c]), np.asarray(expected), rtol=1e-5, atol=1e-5,
      )


def test_ligand_present_moves_logits_split_and_batched() -> None:
  """(b) Ligand-present moves logits > 1e-3 vs ligand-free and matches conditional_logits_fn."""
  model = _make_ligand_model(seed=20)
  data = _synthetic_protein_and_ligand(seed=21)
  key = jax.random.PRNGKey(7)
  ligand_kwargs = {
    "ligand_coords": data["ligand_coords"],
    "ligand_atom_types": data["ligand_atom_types"],
    "ligand_mask": data["ligand_mask"],
  }

  encode_fn, decode_fn = make_encoding_conditional_logits_split_fn(model)
  enc_free = encode_fn(
    data["coords"], data["mask"], data["residue_index"], data["chain_index"], prng_key=key,
  )
  enc_lig = encode_fn(
    data["coords"],
    data["mask"],
    data["residue_index"],
    data["chain_index"],
    prng_key=key,
    **ligand_kwargs,
  )
  logits_free = np.asarray(decode_fn(enc_free, data["sequence"]))
  logits_lig = np.asarray(decode_fn(enc_lig, data["sequence"]))
  assert float(np.max(np.abs(logits_lig - logits_free))) > 1e-3

  # Ligand-present split fn must still match make_conditional_logits_fn within 1e-5.
  cond_lig = np.asarray(
    make_conditional_logits_fn(model)(
      key,
      data["coords"],
      data["mask"],
      data["residue_index"],
      data["chain_index"],
      data["sequence"],
      **ligand_kwargs,
    ),
  )
  np.testing.assert_allclose(logits_lig, cond_lig, rtol=1e-5, atol=1e-5)

  # Batched split fn moves > 1e-3 with ligand.
  candidates = jnp.stack([data["sequence"], jnp.roll(data["sequence"], 1)])
  replicate_keys = jax.random.split(key, 2)
  batched_enc_fn, batched_dec_fn = make_batched_conditional_logits_split_fn(model)
  b_free = np.asarray(
    batched_dec_fn(
      batched_enc_fn(
        data["coords"], data["mask"], data["residue_index"], data["chain_index"], replicate_keys,
      ),
      candidates,
    ),
  )
  b_lig = np.asarray(
    batched_dec_fn(
      batched_enc_fn(
        data["coords"],
        data["mask"],
        data["residue_index"],
        data["chain_index"],
        replicate_keys,
        **ligand_kwargs,
      ),
      candidates,
    ),
  )
  assert float(np.max(np.abs(b_lig - b_free))) > 1e-3


def test_sidechain_conditioning_fixed_mask_moves_logits() -> None:
  """(c) SC-on + fixed_mask moves logits > 1e-3 vs fixed_mask=0 on split & batched fns."""
  model = _make_ligand_model(seed=30, use_side_chain_context=True)
  data = _synthetic_protein_and_ligand(seed=31)
  key = jax.random.PRNGKey(9)
  fixed_zeros = jnp.zeros((_SEQ_LEN,), dtype=jnp.float32)
  fixed_ones = jnp.ones((_SEQ_LEN,), dtype=jnp.float32)

  encode_fn, decode_fn = make_encoding_conditional_logits_split_fn(model)
  enc_0 = encode_fn(
    data["coords"],
    data["mask"],
    data["residue_index"],
    data["chain_index"],
    prng_key=key,
    atom_37=data["atom_37"],
    atom_37_mask=data["atom_37_mask"],
    fixed_mask=fixed_zeros,
  )
  enc_1 = encode_fn(
    data["coords"],
    data["mask"],
    data["residue_index"],
    data["chain_index"],
    prng_key=key,
    atom_37=data["atom_37"],
    atom_37_mask=data["atom_37_mask"],
    fixed_mask=fixed_ones,
  )
  logits_0 = np.asarray(decode_fn(enc_0, data["sequence"]))
  logits_1 = np.asarray(decode_fn(enc_1, data["sequence"]))
  assert float(np.max(np.abs(logits_1 - logits_0))) > 1e-3

  # Also verify batched split fn threads SC + fixed_mask cleanly.
  candidates = data["sequence"][None, :]
  replicate_keys = jax.random.split(key, 2)
  b_enc_fn, b_dec_fn = make_batched_conditional_logits_split_fn(model)
  b_0 = np.asarray(
    b_dec_fn(
      b_enc_fn(
        data["coords"],
        data["mask"],
        data["residue_index"],
        data["chain_index"],
        replicate_keys,
        atom_37=data["atom_37"],
        atom_37_mask=data["atom_37_mask"],
        fixed_mask=fixed_zeros,
      ),
      candidates,
    ),
  )
  b_1 = np.asarray(
    b_dec_fn(
      b_enc_fn(
        data["coords"],
        data["mask"],
        data["residue_index"],
        data["chain_index"],
        replicate_keys,
        atom_37=data["atom_37"],
        atom_37_mask=data["atom_37_mask"],
        fixed_mask=fixed_ones,
      ),
      candidates,
    ),
  )
  assert float(np.max(np.abs(b_1 - b_0))) > 1e-3


_PARTIAL_LIGAND_CASES: list[tuple[bool, bool, bool]] = [
  (True, False, False),
  (False, True, False),
  (False, False, True),
  (True, True, False),
  (True, False, True),
  (False, True, True),
]


@pytest.mark.parametrize("has_y,has_yt,has_ym", _PARTIAL_LIGAND_CASES)
def test_partial_ligand_kwargs_raise_value_error(
  has_y: bool, has_yt: bool, has_ym: bool,
) -> None:
  """(d) Partial ligand triples must raise ValueError across all conditional-logits/Jacobian fns."""
  model = _make_ligand_model(seed=40)
  data = _synthetic_protein_and_ligand(seed=41)
  key = jax.random.PRNGKey(11)
  partial_kwargs: dict[str, Any] = {
    "ligand_coords": data["ligand_coords"] if has_y else None,
    "ligand_atom_types": data["ligand_atom_types"] if has_yt else None,
    "ligand_mask": data["ligand_mask"] if has_ym else None,
  }

  encode_fn, _ = make_encoding_conditional_logits_split_fn(model)
  with pytest.raises(ValueError, match="Ligand context must provide all three"):
    encode_fn(
      data["coords"],
      data["mask"],
      data["residue_index"],
      data["chain_index"],
      prng_key=key,
      **partial_kwargs,
    )

  batched_encode_fn, _ = make_batched_conditional_logits_split_fn(model)
  replicate_keys = jax.random.split(key, 2)
  with pytest.raises(ValueError, match="Ligand context must provide all three"):
    batched_encode_fn(
      data["coords"],
      data["mask"],
      data["residue_index"],
      data["chain_index"],
      replicate_keys,
      **partial_kwargs,
    )

  cond_fn = make_conditional_logits_fn(model)
  with pytest.raises(ValueError, match="Ligand context must provide all three"):
    cond_fn(
      key,
      data["coords"],
      data["mask"],
      data["residue_index"],
      data["chain_index"],
      data["sequence"],
      **partial_kwargs,
    )

  cat_jac_fn = make_categorical_jacobian_fn(model)
  with pytest.raises(ValueError, match="Ligand context must provide all three"):
    cat_jac_fn(
      key,
      data["coords"],
      data["mask"],
      data["residue_index"],
      data["chain_index"],
      data["sequence"],
      **partial_kwargs,
    )

  ref_jac_fn = make_reference_categorical_jacobian_fn(model)
  with pytest.raises(ValueError, match="Ligand context must provide all three"):
    ref_jac_fn(
      key,
      data["coords"],
      data["mask"],
      data["residue_index"],
      data["chain_index"],
      data["sequence"],
      **partial_kwargs,
    )


def test_forward_and_reverse_jacobian_factories_on_ligandmpnn() -> None:
  """Forward tiled/reference and reverse Jacobian factories support LigandMPNN + ligand context."""
  model = _make_ligand_model(seed=50)
  data = _synthetic_protein_and_ligand(seed=51)
  key = jax.random.PRNGKey(13)
  ligand_kwargs = {
    "ligand_coords": data["ligand_coords"],
    "ligand_atom_types": data["ligand_atom_types"],
    "ligand_mask": data["ligand_mask"],
  }

  tiled_fn = make_categorical_jacobian_fn(model, tangent_batch_size=16)
  ref_fn = make_reference_categorical_jacobian_fn(model)

  jac_free = np.asarray(
    tiled_fn(
      key,
      data["coords"],
      data["mask"],
      data["residue_index"],
      data["chain_index"],
      data["sequence"],
    ),
  )
  jac_lig = np.asarray(
    tiled_fn(
      key,
      data["coords"],
      data["mask"],
      data["residue_index"],
      data["chain_index"],
      data["sequence"],
      **ligand_kwargs,
    ),
  )
  ref_lig = np.asarray(
    ref_fn(
      key,
      data["coords"],
      data["mask"],
      data["residue_index"],
      data["chain_index"],
      data["sequence"],
      **ligand_kwargs,
    ),
  )

  assert jac_free.shape == (_SEQ_LEN, NUM_TOKENS, _SEQ_LEN, NUM_TOKENS)
  assert np.all(np.isfinite(jac_free)) and float(np.max(np.abs(jac_free))) > 0.0
  assert np.all(np.isfinite(jac_lig)) and float(np.max(np.abs(jac_lig))) > 0.0
  np.testing.assert_allclose(jac_lig, ref_lig, rtol=1e-5, atol=1e-5)
  assert float(np.max(np.abs(jac_lig - jac_free))) > 1e-3

  # Reverse Jacobian
  rev_encode, rev_grad = make_reverse_jacobian_score_fn(model)
  one_hot = jax.nn.one_hot(data["sequence"], NUM_TOKENS)
  ar_mask = full_context_ar_mask(_SEQ_LEN)

  enc_free = rev_encode(
    data["coords"], data["mask"], data["residue_index"], data["chain_index"], prng_key=key,
  )
  enc_lig = rev_encode(
    data["coords"],
    data["mask"],
    data["residue_index"],
    data["chain_index"],
    prng_key=key,
    **ligand_kwargs,
  )
  grad_free = np.asarray(rev_grad(enc_free, one_hot, ar_mask))
  grad_lig = np.asarray(rev_grad(enc_lig, one_hot, ar_mask))
  assert grad_free.shape == (_SEQ_LEN, NUM_TOKENS)
  assert np.all(np.isfinite(grad_free)) and float(np.max(np.abs(grad_free))) > 0.0
  assert np.all(np.isfinite(grad_lig)) and float(np.max(np.abs(grad_lig))) > 0.0
  assert float(np.max(np.abs(grad_lig - grad_free))) > 1e-3
