"""Tests for LigandMPNN relative positional encodings across chain boundaries."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from aminx.model import features, ligand_features, packer


def test_ligand_positional_encodings_match_reference_two_chain() -> None:
  """PositionalEncodings must match Dauparas reference across intra/cross-chain offsets."""
  enc = ligand_features.PositionalEncodings(num_embeddings=32, key=jax.random.PRNGKey(0))

  # Cover unclipped intra-chain, clipped intra-chain, and cross-chain offsets (including -100, 0, +100).
  offset = jnp.array(
    [
      [-100, -33, -32, -5, 0, 5, 32, 33, 100],
      [-100, 0, 100, -33, 33, -10, 10, -1, 1],
    ],
    dtype=jnp.int32,
  )
  same_chain = jnp.array(
    [
      [1, 1, 1, 1, 1, 1, 1, 1, 1],
      [0, 0, 0, 0, 0, 0, 0, 0, 0],
    ],
    dtype=jnp.int32,
  )

  same_i32 = same_chain.astype(jnp.int32)
  d = jnp.clip(offset + 32, 0, 64) * same_i32 + (1 - same_i32) * 65
  ref = jax.nn.one_hot(d, 66) @ enc.w_pos.weight.T + enc.w_pos.bias

  got_int = enc(offset, same_chain)
  got_bool = enc(offset, same_chain.astype(jnp.bool_))

  np.testing.assert_allclose(np.asarray(got_int), np.asarray(ref), rtol=0, atol=1e-6)
  np.testing.assert_allclose(np.asarray(got_bool), np.asarray(ref), rtol=0, atol=1e-6)

  # Cross-chain encoding must be invariant to residue offset (-100, 0, +100).
  cross_row = np.asarray(got_int[1])
  np.testing.assert_allclose(cross_row[0], cross_row[1], rtol=0, atol=1e-6)
  np.testing.assert_allclose(cross_row[2], cross_row[1], rtol=0, atol=1e-6)


def test_ligand_and_protein_paths_identical_relative_position_features() -> None:
  """Protein, ligand, and packer PositionalEncodings must agree given shared w_pos."""
  num_residues = 16
  k_neighbors = 8
  residue_index = jnp.array(
    [0, 1, 2, 10, 50, 51, 100, 101, 0, 1, 2, 10, 50, 51, 100, 101],
    dtype=jnp.int32,
  )
  chain_index = jnp.array([0] * 8 + [1] * 8, dtype=jnp.int32)

  # Mix intra-chain (unclipped & clipped) and cross-chain neighbors per residue.
  base_neighbors = jnp.array([0, 1, 3, 5, 7, 8, 11, 15], dtype=jnp.int32)
  neighbor_indices = jnp.broadcast_to(base_neighbors[None, :], (num_residues, k_neighbors))

  w_pos = eqx.nn.Linear(66, 16, use_bias=True, key=jax.random.PRNGKey(7))
  w_e = eqx.nn.Linear(16, 16, use_bias=False, key=jax.random.PRNGKey(8))
  norm_edges = eqx.nn.LayerNorm(16)
  w_e_proj = eqx.nn.Linear(16, 16, use_bias=True, key=jax.random.PRNGKey(9))

  prot_pos = features._encode_and_project_edges(  # noqa: SLF001
    w_pos,
    w_e,
    norm_edges,
    w_e_proj,
    residue_index,
    chain_index,
    neighbor_indices,
  )[0]

  lig_enc = eqx.tree_at(
    lambda m: m.w_pos,
    ligand_features.PositionalEncodings(num_embeddings=32, key=jax.random.PRNGKey(1)),
    w_pos,
  )
  pack_enc = eqx.tree_at(
    lambda m: m.linear,
    packer.PositionalEncodings(16, max_relative_feature=32, key=jax.random.PRNGKey(2)),
    w_pos,
  )

  offset = residue_index[:, None] - residue_index[None, :]
  e_offset = jnp.take_along_axis(offset, neighbor_indices, axis=1)
  same_chain = jnp.take_along_axis(
    chain_index[:, None] == chain_index[None, :],
    neighbor_indices,
    axis=1,
  )

  lig_pos = lig_enc(e_offset, same_chain)
  pack_pos = pack_enc(e_offset, same_chain.astype(jnp.int32))

  np.testing.assert_allclose(np.asarray(lig_pos), np.asarray(prot_pos), rtol=0, atol=1e-6)
  np.testing.assert_allclose(np.asarray(pack_pos), np.asarray(prot_pos), rtol=0, atol=1e-6)


def test_protein_features_ligand_cross_chain_edges_invariant_to_other_chain_resnum() -> None:
  """ProteinFeaturesLigand edge tensor E must be invariant to shifting the other chain's resnums."""
  feat = ligand_features.ProteinFeaturesLigand(
    node_features=128,
    edge_features=128,
    k_neighbors=8,
    atom_context_num=4,
    num_positional_embeddings=32,
    key=jax.random.PRNGKey(11),
  )

  # 12-residue two-chain spatially close backbone (N, CA, C, O).
  rng = np.random.default_rng(42)
  ca_a = np.stack([np.linspace(0.0, 10.5, 8), np.zeros(8), np.zeros(8)], axis=-1)
  ca_b = np.stack([np.linspace(1.0, 6.0, 4), np.full(4, 4.0), np.zeros(4)], axis=-1)
  ca = np.concatenate([ca_a, ca_b], axis=0).astype(np.float32)

  coords = np.zeros((12, 4, 3), dtype=np.float32)
  coords[:, 0] = ca + rng.normal(0.0, 0.5, (12, 3)).astype(np.float32)
  coords[:, 1] = ca
  coords[:, 2] = ca + rng.normal(0.0, 0.5, (12, 3)).astype(np.float32)
  coords[:, 3] = ca + rng.normal(0.0, 0.5, (12, 3)).astype(np.float32)

  mask = jnp.ones(12, dtype=jnp.float32)
  chain_index = jnp.array([0] * 8 + [1] * 4, dtype=jnp.int32)
  res_a = jnp.array([0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3], dtype=jnp.int32)
  res_b = jnp.array([0, 1, 2, 3, 4, 5, 6, 7, 500, 501, 502, 503], dtype=jnp.int32)

  ligand_coords = jnp.zeros((12, 4, 3), dtype=jnp.float32)
  ligand_atom_types = jnp.ones((12, 4), dtype=jnp.int32) * 6
  ligand_mask = jnp.ones((12, 4), dtype=jnp.float32)

  _, e_a, e_idx_a, *_ = feat(
    jax.random.PRNGKey(0),
    jnp.asarray(coords),
    mask,
    res_a,
    chain_index,
    ligand_coords,
    ligand_atom_types,
    ligand_mask,
    backbone_noise=0.0,
  )
  _, e_b, e_idx_b, *_ = feat(
    jax.random.PRNGKey(0),
    jnp.asarray(coords),
    mask,
    res_b,
    chain_index,
    ligand_coords,
    ligand_atom_types,
    ligand_mask,
    backbone_noise=0.0,
  )

  # Confirm neighbor graph includes cross-chain edges and matches identically.
  np.testing.assert_array_equal(np.asarray(e_idx_a), np.asarray(e_idx_b))
  assert bool(jnp.any(chain_index[e_idx_a] != chain_index[:, None]))
  np.testing.assert_allclose(np.asarray(e_a), np.asarray(e_b), rtol=0, atol=1e-6)
