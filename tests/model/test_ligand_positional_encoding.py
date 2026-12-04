"""Tests for LigandMPNN cross-chain positional encodings."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from aminx.model import features, ligand_features, packer


def test_ligand_positional_encodings_match_reference_two_chain() -> None:
  """PositionalEncodings must match Dauparas's combined 66-class one-hot encoding."""
  max_rel = 32
  enc = ligand_features.PositionalEncodings(num_embeddings=max_rel, key=jax.random.PRNGKey(0))

  # (L=4, K=6): covers <-32, -32..32, 0, >32 for both same_chain=True and same_chain=False.
  offset = jnp.array(
    [
      [-100, -32, -1, 0, 15, 100],
      [-45, -10, 0, 32, 50, -5],
      [-100, 0, 100, -33, 33, 0],
      [-100, 0, 100, -10, 10, 42],
    ],
    dtype=jnp.int32,
  )
  same_chain = jnp.array(
    [
      [True, True, True, True, True, True],
      [False, True, False, True, False, True],
      [False, False, False, True, True, False],
      [False, False, False, False, False, False],
    ],
    dtype=jnp.bool_,
  )

  actual = enc(offset, same_chain)

  same_i32 = same_chain.astype(jnp.int32)
  d_ref = jnp.clip(offset + max_rel, 0, 2 * max_rel) * same_i32 + (1 - same_i32) * (2 * max_rel + 1)
  oh_ref = jax.nn.one_hot(d_ref, 2 * max_rel + 2)
  expected = jax.vmap(jax.vmap(enc.w_pos))(oh_ref)

  np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=1e-6, rtol=0.0)

  # Cross-chain edges must depend ONLY on class 65: w_pos.weight[:, 65] + w_pos.bias.
  cross_expected = enc.w_pos.weight[:, 65] + enc.w_pos.bias
  cross_offsets = jnp.array([[-100, 0, 100]], dtype=jnp.int32)
  cross_same = jnp.array([[False, False, False]], dtype=jnp.bool_)
  cross_out = enc(cross_offsets, cross_same)
  np.testing.assert_allclose(
    np.asarray(cross_out[0, 0]),
    np.asarray(cross_out[0, 1]),
    atol=1e-6,
    rtol=0.0,
  )
  np.testing.assert_allclose(
    np.asarray(cross_out[0, 0]),
    np.asarray(cross_out[0, 2]),
    atol=1e-6,
    rtol=0.0,
  )
  np.testing.assert_allclose(
    np.asarray(cross_out[0, 0]),
    np.asarray(cross_expected),
    atol=1e-6,
    rtol=0.0,
  )


def test_ligand_and_protein_paths_identical_relative_position_features() -> None:
  """Protein, ligand, and packer positional encoding paths must produce identical embeddings."""
  length = 16
  k_neighbors = 8
  max_rel = 32
  pos_dim = 16
  rbf_dim = 24
  edge_dim = 32

  key = jax.random.PRNGKey(7)
  k_pos, k_we, k_proj, k_nbr, k_rbf = jax.random.split(key, 5)

  w_pos = eqx.nn.Linear(2 * max_rel + 2, pos_dim, use_bias=True, key=k_pos)
  w_e = eqx.nn.Linear(pos_dim + rbf_dim, edge_dim, use_bias=False, key=k_we)
  norm_edges = eqx.nn.LayerNorm(edge_dim)
  w_e_proj = eqx.nn.Linear(edge_dim, edge_dim, use_bias=True, key=k_proj)

  # Two chains with wide residue numbering gap and mixed neighbors across both chains.
  residue_index = jnp.concatenate(
    [jnp.arange(8, dtype=jnp.int32), jnp.arange(100, 108, dtype=jnp.int32)],
  )
  chain_index = jnp.concatenate([jnp.zeros(8, dtype=jnp.int32), jnp.ones(8, dtype=jnp.int32)])
  neighbor_indices = jax.random.randint(k_nbr, (length, k_neighbors), 0, length, dtype=jnp.int32)
  rbf = jax.random.normal(k_rbf, (length, k_neighbors, rbf_dim), dtype=jnp.float32)

  protein_pos = features._encode_and_project_edges(
    w_pos,
    w_e,
    norm_edges,
    w_e_proj,
    residue_index,
    chain_index,
    neighbor_indices,
    rbf,
  )[0]

  offset = jnp.take_along_axis(
    residue_index[:, None] - residue_index[None, :],
    neighbor_indices,
    axis=1,
  )
  same_chain = jnp.take_along_axis(
    chain_index[:, None] == chain_index[None, :],
    neighbor_indices,
    axis=1,
  )

  ligand_enc = eqx.tree_at(
    lambda m: m.w_pos,
    ligand_features.PositionalEncodings(num_embeddings=max_rel, key=jax.random.PRNGKey(0)),
    w_pos,
  )
  ligand_pos = ligand_enc(offset, same_chain)

  packer_enc = eqx.tree_at(
    lambda m: m.linear,
    packer.PositionalEncodings(
      num_embeddings=pos_dim,
      max_relative_feature=max_rel,
      key=jax.random.PRNGKey(0),
    ),
    w_pos,
  )
  packer_pos = packer_enc(offset, same_chain.astype(jnp.int32))

  np.testing.assert_allclose(np.asarray(ligand_pos), np.asarray(protein_pos), atol=1e-6, rtol=0.0)
  np.testing.assert_allclose(np.asarray(packer_pos), np.asarray(protein_pos), atol=1e-6, rtol=0.0)


def test_protein_features_ligand_cross_chain_edges_invariant_to_other_chain_resnum() -> None:
  """Changing chain 1 residue numbers must not alter ProteinFeaturesLigand edge features E."""
  length = 12
  atom_ctx = 4
  feat = ligand_features.ProteinFeaturesLigand(
    node_features=128,
    edge_features=128,
    k_neighbors=8,
    atom_context_num=atom_ctx,
    num_positional_embeddings=32,
    key=jax.random.PRNGKey(11),
  )

  # Spatially close two-chain backbone (L=12, atom37 layout): chain 0 = 0..7, chain 1 = 8..11.
  rng = np.random.default_rng(42)
  ca = rng.normal(0.0, 2.0, (length, 3)).astype(np.float32)
  coords = np.zeros((length, 37, 3), dtype=np.float32)
  coords[:, 0] = ca + np.array([1.4, 0.0, 0.0], dtype=np.float32)
  coords[:, 1] = ca
  coords[:, 2] = ca + np.array([0.0, 1.5, 0.0], dtype=np.float32)
  coords[:, 4] = ca + np.array([0.0, 0.0, 1.2], dtype=np.float32)

  mask = jnp.ones((length,), dtype=jnp.float32)
  chain_index = jnp.array([0] * 8 + [1] * 4, dtype=jnp.int32)
  residue_index_a = jnp.array(list(range(8)) + list(range(4)), dtype=jnp.int32)
  residue_index_b = jnp.array(list(range(8)) + list(range(500, 504)), dtype=jnp.int32)

  ligand_coords = jnp.asarray(rng.normal(0.0, 2.0, (length, atom_ctx, 3)).astype(np.float32))
  ligand_atom_types = jnp.full((length, atom_ctx), 6, dtype=jnp.int32)
  ligand_mask = jnp.ones((length, atom_ctx), dtype=jnp.float32)

  _, edges_a, idx_a, *_ = feat(
    jax.random.PRNGKey(0),
    jnp.asarray(coords),
    mask,
    residue_index_a,
    chain_index,
    ligand_coords,
    ligand_atom_types,
    ligand_mask,
  )
  _, edges_b, idx_b, *_ = feat(
    jax.random.PRNGKey(0),
    jnp.asarray(coords),
    mask,
    residue_index_b,
    chain_index,
    ligand_coords,
    ligand_atom_types,
    ligand_mask,
  )

  np.testing.assert_array_equal(np.asarray(idx_a), np.asarray(idx_b))
  np.testing.assert_allclose(np.asarray(edges_a), np.asarray(edges_b), atol=1e-6, rtol=0.0)
