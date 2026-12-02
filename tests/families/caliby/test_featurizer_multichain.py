"""Tests for Caliby multi-chain positional encoding parity (#3124)."""

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp

from aminx.families.caliby.driver import _prepare_structure
from aminx.families.caliby.features import (
  _RESIDUE_INDEX_GAP,
  CalibyPositionalEncodings,
  CalibyTokenFeatures,
)


def _upstream_positional_reference(
  pos_enc: CalibyPositionalEncodings,
  residue_idx: jax.Array,
  asym_id: jax.Array,
  e_idx: jax.Array,
  *,
  use_multichain_encoding: bool,
) -> jax.Array:
  """Direct port of upstream ``atom_mpnn.py:218-233,326-332`` for verification."""
  res_idx = residue_idx
  if not use_multichain_encoding:
    span = jnp.max(res_idx) + _RESIDUE_INDEX_GAP + 1
    res_idx = res_idx + asym_id * span
  offset = res_idx[:, None] - res_idx[e_idx]

  chain_labels = asym_id if use_multichain_encoding else jnp.zeros_like(asym_id)
  mask = (chain_labels[:, None] == chain_labels[e_idx]).astype(jnp.int32)

  max_rel = pos_enc.max_relative_feature
  d = (
    jnp.clip(offset + max_rel, 0, 2 * max_rel) * mask
    + (1 - mask) * (2 * max_rel + 1)
  )
  oh = jax.nn.one_hot(d, 2 * max_rel + 2, dtype=pos_enc.linear.weight.dtype)
  return oh @ pos_enc.linear.weight.T + pos_enc.linear.bias


def test_multichain_default_false_matches_upstream_shifted_index_and_never_uses_bucket_65() -> None:
  """Multi-chain (asym_id 0, 1, 2) with ``use_multichain_encoding=False`` matches upstream."""
  key = jax.random.PRNGKey(3124)
  pos_default = CalibyPositionalEncodings(num_embeddings=16, max_relative_feature=32, key=key)
  assert pos_default.use_multichain_encoding is False

  # Three chains (asym_id = 0, 1, 2) with overlapping per-chain residue_idx 1..4
  res_idx = jnp.array([1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4], dtype=jnp.int32)
  tok_idx = jnp.arange(12, dtype=jnp.int32)
  asym_id = jnp.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=jnp.int32)
  zeros = jnp.zeros((12,), dtype=jnp.int32)
  # Full pairwise neighbor table so every intra-chain and cross-chain pair is covered
  e_idx = jnp.broadcast_to(jnp.arange(12, dtype=jnp.int32)[None, :], (12, 12))

  out_false = pos_default(res_idx, tok_idx, asym_id, zeros, zeros, e_idx)
  ref_false = _upstream_positional_reference(
    pos_default,
    res_idx,
    asym_id,
    e_idx,
    use_multichain_encoding=False,
  )
  assert jnp.allclose(out_false, ref_false, atol=1e-6)

  # Check explicit shifted buckets for cross-chain edges:
  # span = max(res_idx) + 101 = 105; chain 0 -> chain 1 has offset 1 - 106 = -105 -> clipped bucket 0;
  # chain 2 -> chain 0 has offset 211 - 1 = +210 -> clipped bucket 64.
  col_0 = pos_default.linear.weight[:, 0] + pos_default.linear.bias
  col_64 = pos_default.linear.weight[:, 64] + pos_default.linear.bias
  col_65 = pos_default.linear.weight[:, 65] + pos_default.linear.bias
  assert jnp.allclose(out_false[0, 4], col_0, atol=1e-6)
  assert jnp.allclose(out_false[8, 0], col_64, atol=1e-6)
  assert not jnp.allclose(out_false[0, 4], col_65, atol=1e-3)
  assert not jnp.allclose(out_false[8, 0], col_65, atol=1e-3)

  # Perturbing ONLY na_bucket=65 column must have ZERO effect when use_multichain_encoding=False
  w_perturbed = pos_default.linear.weight.at[:, 65].set(999.0)
  pos_false_pert = eqx.tree_at(lambda m: m.linear.weight, pos_default, w_perturbed)
  out_false_pert = pos_false_pert(res_idx, tok_idx, asym_id, zeros, zeros, e_idx)
  assert jnp.array_equal(out_false, out_false_pert)

  # Negative control: use_multichain_encoding=True hits bucket 65 on cross-chain edges and differs
  pos_true = CalibyPositionalEncodings(
    num_embeddings=16,
    max_relative_feature=32,
    use_multichain_encoding=True,
    key=key,
  )
  out_true = pos_true(res_idx, tok_idx, asym_id, zeros, zeros, e_idx)
  ref_true = _upstream_positional_reference(
    pos_true,
    res_idx,
    asym_id,
    e_idx,
    use_multichain_encoding=True,
  )
  assert jnp.allclose(out_true, ref_true, atol=1e-6)
  assert jnp.allclose(out_true[0, 4], col_65, atol=1e-6)
  assert jnp.allclose(out_true[8, 0], col_65, atol=1e-6)
  # Intra-chain edges match identically between False and True
  assert jnp.allclose(out_false[:4, :4], out_true[:4, :4], atol=1e-6)
  # Cross-chain edges differ strongly between False and True
  assert float(jnp.max(jnp.abs(out_false[0, 4] - out_true[0, 4]))) > 1e-2

  # Perturbing bucket 65 DOES change use_multichain_encoding=True
  pos_true_pert = eqx.tree_at(lambda m: m.linear.weight, pos_true, w_perturbed)
  out_true_pert = pos_true_pert(res_idx, tok_idx, asym_id, zeros, zeros, e_idx)
  assert float(jnp.max(jnp.abs(out_true - out_true_pert))) > 10.0


def test_single_chain_bit_identical_between_modes_including_1ubq() -> None:
  """Single-chain structures (including ``1ubq.pdb``) stay bit-identical across both modes."""
  ubq_pdb = Path(__file__).resolve().parents[2] / "data" / "1ubq.pdb"
  prep = _prepare_structure(ubq_pdb, None)

  xyz = jnp.asarray(prep.atom23_xyz, dtype=jnp.float32)
  mask23 = jnp.asarray(prep.atom23_mask, dtype=jnp.float32)
  res_idx = jnp.asarray(prep.residue_idx, dtype=jnp.int32)
  tok_idx = jnp.asarray(prep.token_idx, dtype=jnp.int32)
  asym_id = jnp.asarray(prep.asym_id, dtype=jnp.int32)
  ent_id = jnp.asarray(prep.entity_id, dtype=jnp.int32)
  sym_id = jnp.asarray(prep.sym_id, dtype=jnp.int32)

  for model_version in (0, 1):
    key = jax.random.PRNGKey(500 + model_version)
    feat_false = CalibyTokenFeatures(
      top_k=16,
      model_version=model_version,
      use_multichain_encoding=False,
      key=key,
    )
    feat_true = CalibyTokenFeatures(
      top_k=16,
      model_version=model_version,
      use_multichain_encoding=True,
      key=key,
    )
    v_f, e_f, idx_f = feat_false(xyz, mask23, res_idx, tok_idx, asym_id, ent_id, sym_id)
    v_t, e_t, idx_t = feat_true(xyz, mask23, res_idx, tok_idx, asym_id, ent_id, sym_id)
    assert jnp.array_equal(v_f, v_t)
    assert jnp.array_equal(e_f, e_t)
    assert jnp.array_equal(idx_f, idx_t)

    # Constant nonzero asym_id on a single chain is also shift-invariant
    asym_shifted = asym_id + 3
    _, e_f_shift, _ = feat_false(xyz, mask23, res_idx, tok_idx, asym_shifted, ent_id, sym_id)
    assert jnp.array_equal(e_f, e_f_shift)


def test_token_features_multichain_differs_between_false_and_true() -> None:
  """Full ``CalibyTokenFeatures`` reflects ``use_multichain_encoding`` on a 3-chain complex."""
  key = jax.random.PRNGKey(777)
  num_l = 12
  xyz = jax.random.normal(key, (num_l, 23, 3)) * 2.0
  mask23 = jnp.ones((num_l, 23), dtype=jnp.float32)
  res_idx = jnp.array([1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4], dtype=jnp.int32)
  tok_idx = jnp.arange(num_l, dtype=jnp.int32)
  asym_id = jnp.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=jnp.int32)
  zeros = jnp.zeros((num_l,), dtype=jnp.int32)

  for model_version in (0, 1):
    m_key = jax.random.PRNGKey(800 + model_version)
    feat_f = CalibyTokenFeatures(
      top_k=8,
      model_version=model_version,
      use_multichain_encoding=False,
      key=m_key,
    )
    feat_t = CalibyTokenFeatures(
      top_k=8,
      model_version=model_version,
      use_multichain_encoding=True,
      key=m_key,
    )
    _, e_f, idx_f = feat_f(xyz, mask23, res_idx, tok_idx, asym_id, zeros, zeros)
    _, e_t, idx_t = feat_t(xyz, mask23, res_idx, tok_idx, asym_id, zeros, zeros)
    assert jnp.array_equal(idx_f, idx_t)
    assert float(jnp.max(jnp.abs(e_f - e_t))) > 1e-3
