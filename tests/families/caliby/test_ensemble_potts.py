# ruff: noqa: S101
"""Tests for Caliby Gaussian ensemble perturbation (#3242) and Potts aggregation masks (#3239).

Validates against upstream ``ProteinDesignLab/caliby`` (``41d3156``):
- ``caliby/model/seq_denoiser/denoisers/atom_mpnn_denoiser.py:554-575``
- ``caliby/model/seq_denoiser/denoisers/atom_mpnn_denoiser.py:451-516``
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.families.caliby.potts import (
  aggregate_ensemble_potts_params,
  generate_gaussian_ensemble,
)


def _upstream_aggregate_potts_reference(
  h: np.ndarray,
  j_knn: np.ndarray,
  edge_idx: np.ndarray,
  mask_i: np.ndarray,
  mask_ij: np.ndarray,
  *,
  use_mean: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """NumPy transcription of upstream ``_aggregate_potts_params`` (atom_mpnn_denoiser.py:451-516)
  followed by upstream energy/sampling node & edge masking (potts.py:521-524).
  """
  n_conf, n_nodes, n_k = edge_idx.shape
  n_states = j_knn.shape[-1]

  h_new = np.sum(h, axis=0)
  node_counts = np.sum(mask_i, axis=0)
  mask_i_new = (node_counts == n_conf).astype(np.float32)

  edge_counts = np.zeros((n_nodes, n_nodes), dtype=np.float32)
  j_new = np.zeros((n_nodes, n_nodes, n_states, n_states), dtype=np.float32)
  for c in range(n_conf):
    for i in range(n_nodes):
      for k in range(n_k):
        j_idx = int(edge_idx[c, i, k])
        if j_idx == i:
          continue
        edge_counts[i, j_idx] += mask_ij[c, i, k]
        j_new[i, j_idx] += j_knn[c, i, k] * mask_ij[c, i, k]

  mask_ij_new = (edge_counts > 0).astype(np.float32) * (mask_i_new[:, None] * mask_i_new[None, :])
  if use_mean:
    h_new = h_new / n_conf
    j_new = j_new / n_conf

  h_new = h_new * mask_i_new[:, None]
  j_new = j_new * mask_ij_new[..., None, None]
  return h_new, j_new, mask_i_new, mask_ij_new


def test_generate_gaussian_ensemble_noises_conformer_zero() -> None:
  """#3242 positive control: noise_std > 0 perturbs conformer 0 identically to 1..C-1."""
  xyz = jnp.arange(6 * 23 * 3, dtype=jnp.float32).reshape(6, 23, 3) * 0.1
  mask = jnp.zeros((6, 23), dtype=jnp.float32).at[:, :4].set(1.0)

  ens = generate_gaussian_ensemble(
    xyz,
    mask,
    num_conformers=4,
    noise_std=0.25,
    key=jax.random.PRNGKey(123),
  )
  assert ens.shape == (4, 6, 23, 3)

  # Conformer 0 must be perturbed (> 1e-3) on resolved atoms, not left clean.
  diff_c0 = float(jnp.max(jnp.abs(ens[0, :, :4, :] - xyz[:, :4, :])))
  assert diff_c0 > 1e-3, f"Conformer 0 was not perturbed (max diff={diff_c0})"

  # All conformers must be perturbed and mutually distinct.
  for c in range(4):
    diff_c = float(jnp.max(jnp.abs(ens[c, :, :4, :] - xyz[:, :4, :])))
    assert diff_c > 1e-3, f"Conformer {c} was not perturbed (max diff={diff_c})"
  for c in range(1, 4):
    assert float(jnp.max(jnp.abs(ens[c] - ens[0]))) > 1e-3

  # Masked-out atoms remain unperturbed across all conformers (including conformer 0).
  np.testing.assert_array_equal(
    np.asarray(ens[:, :, 4:, :]), np.broadcast_to(np.asarray(xyz[:, 4:, :]), (4, 6, 19, 3))
  )

  # Single-conformer call with noise_std > 0 also noises conformer 0.
  ens_single = generate_gaussian_ensemble(
    xyz,
    mask,
    num_conformers=1,
    noise_std=0.25,
    key=jax.random.PRNGKey(123),
  )
  assert ens_single.shape == (1, 6, 23, 3)
  assert float(jnp.max(jnp.abs(ens_single[0, :, :4, :] - xyz[:, :4, :]))) > 1e-3


def test_generate_gaussian_ensemble_zero_noise_std_matches_bit_for_bit() -> None:
  """#3242 negative control: noise_std == 0.0 leaves conformer 0 (and all conformers) exact."""
  xyz = jnp.arange(5 * 23 * 3, dtype=jnp.float32).reshape(5, 23, 3) * 0.25
  mask = jnp.ones((5, 23), dtype=jnp.float32)

  ens = generate_gaussian_ensemble(
    xyz,
    mask,
    num_conformers=4,
    noise_std=0.0,
    key=jax.random.PRNGKey(7),
  )
  assert ens.shape == (4, 5, 23, 3)
  for c in range(4):
    np.testing.assert_array_equal(np.asarray(ens[c]), np.asarray(xyz))

  # Even with an explicit noise tensor, noise_std == 0.0 produces bit-for-bit raw coords.
  injected = jnp.ones((4, 5, 23, 3), dtype=jnp.float32) * 5.0
  ens_zero = generate_gaussian_ensemble(
    xyz,
    mask,
    num_conformers=4,
    noise_std=0.0,
    noise=injected,
  )
  np.testing.assert_array_equal(np.asarray(ens_zero[0]), np.asarray(xyz))


def test_generate_gaussian_ensemble_explicit_noise_injection() -> None:
  """#3242: explicit noise kwarg reproduces exact perturbed conformers and validates shape."""
  xyz = jax.random.normal(jax.random.PRNGKey(0), (5, 23, 3), dtype=jnp.float32)
  mask = jnp.zeros((5, 23), dtype=jnp.float32).at[:, :6].set(1.0)
  injected = jax.random.normal(jax.random.PRNGKey(99), (3, 5, 23, 3), dtype=jnp.float32)
  noise_std = 0.4

  ens = generate_gaussian_ensemble(
    xyz,
    mask,
    num_conformers=3,
    noise_std=noise_std,
    noise=injected,
  )
  expected = xyz[None, ...] + injected * noise_std * mask[None, ..., None]
  np.testing.assert_allclose(np.asarray(ens), np.asarray(expected), rtol=0.0, atol=1e-6)

  # Explicit noise must override key deterministically.
  ens_other_key = generate_gaussian_ensemble(
    xyz,
    mask,
    num_conformers=3,
    noise_std=noise_std,
    key=jax.random.PRNGKey(999),
    noise=injected,
  )
  np.testing.assert_array_equal(np.asarray(ens), np.asarray(ens_other_key))

  # Wrong shape raises ValueError.
  with pytest.raises(ValueError, match="Expected noise shape"):
    generate_gaussian_ensemble(
      xyz,
      mask,
      num_conformers=3,
      noise_std=noise_std,
      noise=injected[:2],
    )


def test_aggregate_ensemble_intersection_node_mask() -> None:
  """#3239: partially masked residue is masked OUT under intersection semantics."""
  num_c, num_l, num_s = 2, 4, 5
  h_stack = jax.random.normal(jax.random.PRNGKey(10), (num_c, num_l, num_s))
  j_dense = jax.random.normal(jax.random.PRNGKey(11), (num_c, num_l, num_l, num_s, num_s))
  # Residue 1 is valid in conformer 0, invalid in conformer 1 -> must be masked OUT.
  # Residue 2 is invalid in both conformers -> masked OUT.
  # Residues 0 and 3 are valid in both conformers -> remain active.
  mask_i = jnp.array(
    [
      [1.0, 1.0, 0.0, 1.0],
      [1.0, 0.0, 0.0, 1.0],
    ],
    dtype=jnp.float32,
  )

  h_agg, j_agg, mask_i_new, mask_ij_new = aggregate_ensemble_potts_params(
    h_stack,
    j_dense,
    mask_i=mask_i,
    return_masks=True,
  )

  np.testing.assert_array_equal(
    np.asarray(mask_i_new), np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
  )
  # Partially masked residue 1 has zeroed site field and zeroed incident couplings.
  np.testing.assert_array_equal(np.asarray(h_agg[1]), np.zeros((num_s,), dtype=np.float32))
  np.testing.assert_array_equal(np.asarray(h_agg[2]), np.zeros((num_s,), dtype=np.float32))
  np.testing.assert_array_equal(np.asarray(mask_ij_new[1, :]), np.zeros((num_l,), dtype=np.float32))
  np.testing.assert_array_equal(np.asarray(mask_ij_new[:, 1]), np.zeros((num_l,), dtype=np.float32))
  np.testing.assert_array_equal(
    np.asarray(j_agg[1, :, :, :]), np.zeros((num_l, num_s, num_s), dtype=np.float32)
  )
  np.testing.assert_array_equal(
    np.asarray(j_agg[:, 1, :, :]), np.zeros((num_l, num_s, num_s), dtype=np.float32)
  )

  # Active residues 0 and 3 receive exact arithmetic mean across conformers.
  np.testing.assert_allclose(
    np.asarray(h_agg[0]), np.asarray(jnp.mean(h_stack[:, 0, :], axis=0)), atol=1e-6
  )
  np.testing.assert_allclose(
    np.asarray(h_agg[3]), np.asarray(jnp.mean(h_stack[:, 3, :], axis=0)), atol=1e-6
  )
  np.testing.assert_allclose(
    np.asarray(j_agg[0, 3]), np.asarray(jnp.mean(j_dense[:, 0, 3], axis=0)), atol=1e-6
  )

  # Default return_masks=False preserves 2-tuple backward-compatible return.
  h_2, j_2 = aggregate_ensemble_potts_params(h_stack, j_dense, mask_i=mask_i)
  np.testing.assert_array_equal(np.asarray(h_2), np.asarray(h_agg))
  np.testing.assert_array_equal(np.asarray(j_2), np.asarray(j_agg))


@pytest.mark.parametrize("use_mean", [True, False])
@pytest.mark.parametrize("symmetric", [True, False])
def test_aggregate_ensemble_union_edge_mask_matches_upstream_sparse(
  use_mean: bool,
  symmetric: bool,
) -> None:
  """#3239: sparse kNN union edge mask and n_conf denominator match atom_mpnn_denoiser.py:475-507."""
  rng = np.random.default_rng(42)
  num_c, num_l, num_k, num_s = 2, 5, 2, 4

  # Active nodes in both conformers: {0, 1, 2, 3}; node 4 valid in conf 0 only (masked OUT).
  mask_i = np.array(
    [
      [1.0, 1.0, 1.0, 1.0, 1.0],
      [1.0, 1.0, 1.0, 1.0, 0.0],
    ],
    dtype=np.float32,
  )
  h_np = rng.normal(size=(num_c, num_l, num_s)).astype(np.float32) * mask_i[..., None]

  # Construct symmetric per-conformer neighbor graphs so symmetric=True/False agree identically:
  # - Edge (0, 1) present in BOTH conformers 0 and 1.
  # - Edge (0, 2) present in conformer 0 ONLY (union keeps it, J divided by n_conf=2).
  # - Edge (1, 3) present in conformer 1 ONLY (union keeps it, J divided by n_conf=2).
  # - Edge (2, 4) present in conformer 0 ONLY, but node 4 is missing in conf 1 -> masked OUT.
  # - Edge (2, 3) absent in BOTH conformers -> masked OUT.
  e_idx_np = np.array(
    [
      # Conformer 0: edges (0,1), (0,2), (2,4)
      [[1, 2], [0, 0], [0, 4], [3, 3], [2, 2]],
      # Conformer 1: edges (0,1), (1,3)
      [[1, 0], [0, 3], [2, 2], [1, 3], [4, 4]],
    ],
    dtype=np.int32,
  )
  valid_edge_np = np.array(
    [
      [[1.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]],
      [[1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0]],
    ],
    dtype=np.float32,
  )

  # Build symmetric per-conformer couplings J_c[i, j] = J_c[j, i]^T.
  j_01_c0 = rng.normal(size=(num_s, num_s)).astype(np.float32)
  j_02_c0 = rng.normal(size=(num_s, num_s)).astype(np.float32)
  j_24_c0 = rng.normal(size=(num_s, num_s)).astype(np.float32)
  j_01_c1 = rng.normal(size=(num_s, num_s)).astype(np.float32)
  j_13_c1 = rng.normal(size=(num_s, num_s)).astype(np.float32)

  j_knn_np = np.zeros((num_c, num_l, num_k, num_s, num_s), dtype=np.float32)
  # Conformer 0
  j_knn_np[0, 0, 0] = j_01_c0
  j_knn_np[0, 1, 0] = j_01_c0.T
  j_knn_np[0, 0, 1] = j_02_c0
  j_knn_np[0, 2, 0] = j_02_c0.T
  j_knn_np[0, 2, 1] = j_24_c0
  j_knn_np[0, 4, 0] = j_24_c0.T
  # Conformer 1
  j_knn_np[1, 0, 0] = j_01_c1
  j_knn_np[1, 1, 0] = j_01_c1.T
  j_knn_np[1, 1, 1] = j_13_c1
  j_knn_np[1, 3, 0] = j_13_c1.T

  ref_h, ref_j, ref_mask_i, ref_mask_ij = _upstream_aggregate_potts_reference(
    h_np,
    j_knn_np,
    e_idx_np,
    mask_i,
    valid_edge_np,
    use_mean=use_mean,
  )

  h_agg, j_agg, mask_i_new, mask_ij_new = aggregate_ensemble_potts_params(
    jnp.asarray(h_np),
    jnp.asarray(j_knn_np),
    e_idx=jnp.asarray(e_idx_np),
    mask_i=jnp.asarray(mask_i),
    valid_edge=jnp.asarray(valid_edge_np),
    symmetric=symmetric,
    use_mean=use_mean,
    return_masks=True,
  )

  np.testing.assert_allclose(np.asarray(mask_i_new), ref_mask_i, atol=1e-6)
  np.testing.assert_allclose(np.asarray(mask_ij_new), ref_mask_ij, atol=1e-6)
  np.testing.assert_allclose(np.asarray(h_agg), ref_h, atol=1e-6)
  np.testing.assert_allclose(np.asarray(j_agg), ref_j, atol=1e-6)

  # Explicitly verify union edge mask entries and n_conf denominator semantics:
  denom = float(num_c) if use_mean else 1.0
  # Edge (0, 1) present in BOTH conformers:
  assert float(mask_ij_new[0, 1]) == 1.0
  np.testing.assert_allclose(np.asarray(j_agg[0, 1]), (j_01_c0 + j_01_c1) / denom, atol=1e-6)
  # Edge (0, 2) present in conformer 0 ONLY: union keeps it, denominator is n_conf (NOT 1).
  assert float(mask_ij_new[0, 2]) == 1.0
  np.testing.assert_allclose(np.asarray(j_agg[0, 2]), j_02_c0 / denom, atol=1e-6)
  # Edge (1, 3) present in conformer 1 ONLY:
  assert float(mask_ij_new[1, 3]) == 1.0
  np.testing.assert_allclose(np.asarray(j_agg[1, 3]), j_13_c1 / denom, atol=1e-6)
  # Edge (2, 4) incident to partially masked node 4 -> masked OUT.
  assert float(mask_i_new[4]) == 0.0
  assert float(mask_ij_new[2, 4]) == 0.0
  assert float(mask_ij_new[4, 2]) == 0.0
  np.testing.assert_array_equal(np.asarray(j_agg[2, 4]), np.zeros((num_s, num_s), dtype=np.float32))
  # Edge (2, 3) absent in both conformers -> masked OUT.
  assert float(mask_ij_new[2, 3]) == 0.0
  np.testing.assert_array_equal(np.asarray(j_agg[2, 3]), np.zeros((num_s, num_s), dtype=np.float32))


def test_aggregate_ensemble_union_edge_mask_dense_with_valid_edge() -> None:
  """#3239: dense J path honors union edge mask and intersection node mask with n_conf scaling."""
  num_c, num_l, num_s = 3, 4, 3
  h_stack = jax.random.normal(jax.random.PRNGKey(20), (num_c, num_l, num_s))
  j_stack = jax.random.normal(jax.random.PRNGKey(21), (num_c, num_l, num_l, num_s, num_s))

  # Node 3 missing in conformer 2 -> masked out globally.
  mask_i = jnp.array(
    [
      [1.0, 1.0, 1.0, 1.0],
      [1.0, 1.0, 1.0, 1.0],
      [1.0, 1.0, 1.0, 0.0],
    ],
    dtype=jnp.float32,
  )
  # Edge (0, 1) present in conf 0 only; edge (0, 2) present in conf 0 & 2; edge (1, 2) absent in all.
  valid_edge = jnp.zeros((num_c, num_l, num_l), dtype=jnp.float32)
  valid_edge = valid_edge.at[0, 0, 1].set(1.0).at[0, 1, 0].set(1.0)
  valid_edge = valid_edge.at[0, 0, 2].set(1.0).at[0, 2, 0].set(1.0)
  valid_edge = valid_edge.at[2, 0, 2].set(1.0).at[2, 2, 0].set(1.0)
  valid_edge = valid_edge.at[0, 0, 3].set(1.0).at[0, 3, 0].set(1.0)

  h_agg, j_agg, mask_i_new, mask_ij_new = aggregate_ensemble_potts_params(
    h_stack,
    j_stack,
    mask_i=mask_i,
    valid_edge=valid_edge,
    return_masks=True,
  )

  np.testing.assert_array_equal(
    np.asarray(mask_i_new), np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32)
  )
  assert float(mask_ij_new[0, 1]) == 1.0
  assert float(mask_ij_new[0, 2]) == 1.0
  assert float(mask_ij_new[1, 2]) == 0.0
  assert float(mask_ij_new[0, 3]) == 0.0

  # Conformer-0-only edge divided by n_conf=3.
  np.testing.assert_allclose(np.asarray(j_agg[0, 1]), np.asarray(j_stack[0, 0, 1] / 3.0), atol=1e-6)
  # Conformer-0-and-2 edge summed and divided by n_conf=3.
  np.testing.assert_allclose(
    np.asarray(j_agg[0, 2]),
    np.asarray((j_stack[0, 0, 2] + j_stack[2, 0, 2]) / 3.0),
    atol=1e-6,
  )
  # Absent edge and masked-node edge are zero.
  np.testing.assert_array_equal(np.asarray(j_agg[1, 2]), np.zeros((num_s, num_s), dtype=np.float32))
  np.testing.assert_array_equal(np.asarray(j_agg[0, 3]), np.zeros((num_s, num_s), dtype=np.float32))
  np.testing.assert_array_equal(np.asarray(h_agg[3]), np.zeros((num_s,), dtype=np.float32))
