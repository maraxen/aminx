# ruff: noqa: S101
"""Unit and numerical-contract tests for pure-JAX Caliby Potts sampler."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.families.caliby.potts import AMINX21_ALPHABET
from aminx.families.caliby.potts_sampler import (
  PottsSamplerNoise,
  build_temperature_schedule,
  color_graph,
  complexity_lcp,
  compute_lcp_chain_ids,
  compute_potts_energy,
  dense_to_sparse_potts_couplings,
  estimate_entropy,
  init_sampling_masks,
  potts_proposal_dlmc,
  potts_proposal_gibbs,
  sample_potts,
)


def _make_synthetic_potts(
  num_l: int = 16,
  num_k: int = 6,
  num_states: int = 21,
  *,
  seed: int = 0,
  coupling_scale: float = 0.4,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  """Build a symmetric sparse-kNN Potts model ``(h, J, edge_idx, mask_i, mask_ij)``."""
  rng = np.random.default_rng(seed)
  h = rng.normal(0.0, 0.8, size=(num_l, num_states)).astype(np.float32)

  # Build a symmetric ring-like kNN graph so reciprocal edges exist cleanly
  offsets = [d for d in range(1, num_k // 2 + 1)] + [-d for d in range(1, num_k - num_k // 2 + 1)]
  edge_idx_np = np.zeros((num_l, num_k), dtype=np.int32)
  for i in range(num_l):
    for k, off in enumerate(offsets):
      edge_idx_np[i, k] = (i + off) % num_l

  # Symmetrize dense J then gather onto sparse kNN edges so J_ij(a, b) == J_ji(b, a)
  j_raw = rng.normal(0.0, coupling_scale, size=(num_l, num_l, num_states, num_states)).astype(
    np.float32,
  )
  j_sym = 0.5 * (j_raw + np.transpose(j_raw, (1, 0, 3, 2)))
  for i in range(num_l):
    j_sym[i, i] = 0.0

  edge_idx = jnp.asarray(edge_idx_np, dtype=jnp.int32)
  j_knn = dense_to_sparse_potts_couplings(jnp.asarray(j_sym), edge_idx)
  mask_i = jnp.ones((num_l,), dtype=jnp.float32)
  mask_ij = jnp.ones((num_l, num_k), dtype=jnp.float32)
  return jnp.asarray(h), j_knn, edge_idx, mask_i, mask_ij


def test_dlmc_and_chromatic_energy_descent() -> None:
  """Both DLMC and Chromatic Gibbs descend Potts energy ``U(S_final) < U(S_init)``."""
  h, j_knn, edge_idx, mask_i, mask_ij = _make_synthetic_potts(num_l=18, num_k=6, seed=11)
  batch_size = 8
  rng = np.random.default_rng(3)
  s_bad = jnp.asarray(rng.integers(0, 20, size=(batch_size, 18)), dtype=jnp.int32)
  u_init, _ = compute_potts_energy(
    s_bad,
    jnp.broadcast_to(h[None], (batch_size, *h.shape)),
    jnp.broadcast_to(j_knn[None], (batch_size, *j_knn.shape)),
    jnp.broadcast_to(edge_idx[None], (batch_size, *edge_idx.shape)),
    jnp.broadcast_to(mask_i[None], (batch_size, *mask_i.shape)),
    jnp.broadcast_to(mask_ij[None], (batch_size, *mask_ij.shape)),
  )

  for proposal in ("dlmc", "chromatic"):
    s_final, u_final = sample_potts(
      h,
      j_knn,
      edge_idx,
      mask_i,
      mask_ij,
      num_samples=batch_size,
      num_sweeps=80 if proposal == "dlmc" else 20,
      temperature=0.01,
      temperature_init=1.0,
      annealing_fraction=0.8,
      proposal=proposal,
      regularization=None,
      key=jax.random.PRNGKey(42),
    )
    assert s_final.shape == (batch_size, 18)
    assert u_final.shape == (batch_size,)
    assert np.all(np.isfinite(np.asarray(u_final)))
    assert float(jnp.mean(u_final)) < float(jnp.mean(u_init)) - 5.0
    assert bool(jnp.all(u_final < u_init))
    # X (index 20) is never sampled
    assert bool(jnp.all(s_final < 20))


def test_dlmc_sqrt_balancing_and_dense_j_input() -> None:
  """DLMC supports ``balancing_func='sqrt'`` and dense ``(L, L, C, C)`` couplings."""
  h, j_knn, edge_idx, mask_i, mask_ij = _make_synthetic_potts(num_l=10, num_k=4, seed=5)
  # Scatter into dense (L, L, C, C)
  num_l, num_states = h.shape
  row_idx = jnp.arange(num_l, dtype=jnp.int32)[:, None]
  j_dense = (
    jnp.zeros((num_l, num_l, num_states, num_states), dtype=jnp.float32)
    .at[row_idx, edge_idx]
    .set(j_knn)
  )

  s_sparse, u_sparse = sample_potts(
    h,
    j_knn,
    edge_idx,
    mask_i,
    mask_ij,
    num_sweeps=40,
    proposal="dlmc",
    balancing_func="sqrt",
    key=jax.random.PRNGKey(9),
  )
  s_dense, u_dense = sample_potts(
    h,
    j_dense,
    edge_idx=None,
    mask_i=mask_i,
    num_sweeps=40,
    proposal="dlmc",
    balancing_func="sqrt",
    key=jax.random.PRNGKey(9),
  )
  assert s_sparse.shape == (num_l,)
  assert s_dense.shape == (num_l,)
  assert np.isfinite(float(u_sparse))
  assert np.isfinite(float(u_dense))
  # Same Potts Hamiltonian + same key -> exact match between sparse and dense representations
  np.testing.assert_array_equal(np.asarray(s_sparse), np.asarray(s_dense))
  np.testing.assert_allclose(float(u_sparse), float(u_dense), rtol=1e-5, atol=1e-5)


def test_color_graph_produces_valid_proper_coloring() -> None:
  """Stochastic graph coloring produces zero adjacent color clashes on non-self edges."""
  _, _, edge_idx, _, mask_ij = _make_synthetic_potts(num_l=24, num_k=6, seed=19)
  colors = color_graph(edge_idx, mask_ij, key=jax.random.PRNGKey(123), max_iter=100)
  assert colors.shape == (24,)
  assert int(jnp.min(colors)) >= 0
  assert int(jnp.max(colors)) < 6 + 2

  colors_np = np.asarray(colors)
  e_np = np.asarray(edge_idx)
  m_np = np.asarray(mask_ij)
  for i in range(24):
    for k in range(6):
      j = int(e_np[i, k])
      if m_np[i, k] > 0 and j != i:
        assert colors_np[i] != colors_np[j], f"color clash on edge ({i}, {j})"


@pytest.mark.parametrize("proposal", ["dlmc", "chromatic"])
def test_exact_neg_inf_omit_aa_x_exclusion_and_singleton_clamping(proposal: str) -> None:
  """Banned tokens (``X``, ``omit_aa``, ``omit_aa_per_position``) have exact ``-inf`` logits and 0 prob at high ``T``."""
  num_l = 12
  h, j_knn, edge_idx, mask_i, mask_ij = _make_synthetic_potts(num_l=num_l, num_k=4, seed=21)
  # Strongly favor banned tokens in h to stress-test exact -inf masking at high T=10.0
  idx_c = AMINX21_ALPHABET.index("C")
  idx_g = AMINX21_ALPHABET.index("G")
  idx_a = AMINX21_ALPHABET.index("A")
  idx_w = AMINX21_ALPHABET.index("W")
  idx_x = AMINX21_ALPHABET.index("X")
  h = h.at[:, idx_x].set(-500.0)
  h = h.at[:, idx_c].set(-500.0)
  h = h.at[2, idx_g].set(-500.0)

  # Position 5: omit all standard AAs except 'W' -> singleton clamping to 'W'
  singleton_omit = "".join(ch for ch in AMINX21_ALPHABET[:20] if ch != "W")
  omit_per_pos = {2: "G", 5: singleton_omit}

  # Position 0 fixed to 'C' (a globally omitted AA!) and position 1 fixed to 'X' via mask_sample
  s_init_in = jnp.full((num_l,), idx_a, dtype=jnp.int32).at[0].set(idx_c).at[1].set(idx_x)
  mask_sample = jnp.ones((num_l,), dtype=jnp.float32).at[0].set(0.0).at[1].set(0.0)

  # 1. Verify proposal logits have exact -inf on banned tokens at T=10.0
  mask_s, mask_mut, s_masked = init_sampling_masks(
    -h[None],
    mask_sample=mask_sample[None],
    S=s_init_in[None],
    omit_mask=jnp.zeros((1, num_l, 21), dtype=jnp.bool_)
    .at[:, :, idx_c]
    .set(True)
    .at[:, 2, idx_g]
    .set(True),
    ban_unknown=True,
    key=jax.random.PRNGKey(0),
  )
  has_allowed = jnp.any(mask_s, axis=-1, keepdims=True)
  safe_mask = jnp.where(has_allowed, mask_s, jax.nn.one_hot(s_masked, 21, dtype=jnp.bool_))

  for prop_fn in (potts_proposal_dlmc, potts_proposal_gibbs):
    u_val, logp = prop_fn(
      s_masked,
      h[None],
      j_knn[None],
      edge_idx[None],
      mask_i[None],
      mask_ij[None],
      safe_mask,
      temperature=10.0,
    )
    assert np.all(np.isfinite(np.asarray(u_val)))
    assert not np.any(np.isnan(np.asarray(logp)))
    # On mutable sites (>= 2), X and C have exact -inf logp (0.0 prob)
    assert bool(jnp.all(jnp.isneginf(logp[0, 2:, idx_x])))
    assert bool(jnp.all(jnp.isneginf(logp[0, 2:, idx_c])))
    assert bool(jnp.isneginf(logp[0, 2, idx_g]))
    assert float(jnp.max(jnp.exp(logp[0, 2:, idx_x]))) == 0.0
    assert float(jnp.max(jnp.exp(logp[0, 2:, idx_c]))) == 0.0
    assert float(jnp.exp(logp[0, 2, idx_g])) == 0.0
  assert not bool(mask_mut[0, 0])
  assert not bool(mask_mut[0, 1])

  # 2. Sample B=64 sequences at T=10.0 and verify zero banned tokens + singleton clamping + fixed sites
  s_out, u_out = sample_potts(
    h,
    j_knn,
    edge_idx,
    mask_i,
    mask_ij,
    S=s_init_in,
    mask_sample=mask_sample,
    omit_aa="C",
    omit_aa_per_position=omit_per_pos,
    num_samples=64,
    num_sweeps=20 if proposal == "dlmc" else 5,
    temperature=10.0,
    temperature_init=10.0,
    proposal=proposal,
    rejection_step=True,
    key=jax.random.PRNGKey(77),
  )
  assert np.all(np.isfinite(np.asarray(u_out)))
  s_np = np.asarray(s_out)
  # Fixed positions preserved exactly
  assert np.all(s_np[:, 0] == idx_c)
  assert np.all(s_np[:, 1] == idx_x)
  # Singleton position 5 clamped to 'W'
  assert np.all(s_np[:, 5] == idx_w)
  # All mutable positions exclude 'X' and 'C'
  assert np.all(s_np[:, 2:] != idx_x)
  assert np.all(s_np[:, 2:] != idx_c)
  # Position 2 also excludes 'G'
  assert np.all(s_np[:, 2] != idx_g)


def test_lcp_homopolymer_activation_and_finite_difference_gradient() -> None:
  """LCP activates on homopolymers, vanishes on diverse sequences, and closed-form ``U_ij`` matches FD `< 1e-5`."""
  num_l = 40
  mask_i = jnp.ones((num_l,), dtype=jnp.float32)
  asym_single = jnp.zeros((num_l,), dtype=jnp.int32)
  c_chain = compute_lcp_chain_ids(asym_single, mask_i)
  assert bool(jnp.all(c_chain == 1))

  s_homo = jnp.zeros((num_l,), dtype=jnp.int32)
  s_diverse = jnp.arange(num_l, dtype=jnp.int32) % 20
  u_homo = complexity_lcp(s_homo, c_chain, w=30, entropy_min=2.32, min_coverage=0.9)
  u_diverse = complexity_lcp(s_diverse, c_chain, w=30, entropy_min=2.32, min_coverage=0.9)
  assert float(u_homo) > 100.0
  assert float(u_diverse) == pytest.approx(0.0, abs=1e-6)

  # Multi-chain boundary check: two short chains of length 15 with w=30 do not mix across chains
  asym_two = jnp.concatenate([jnp.zeros((20,), dtype=jnp.int32), jnp.ones((20,), dtype=jnp.int32)])
  c_two = compute_lcp_chain_ids(asym_two, mask_i)
  # With w=30 and min_coverage=0.9, min_N=27, so chains of length 20 never satisfy coverage > 27
  u_two_chains = complexity_lcp(s_homo, c_two, w=30, entropy_min=2.32, min_coverage=0.9)
  assert float(u_two_chains) == pytest.approx(0.0, abs=1e-6)

  # Closed-form single-mutation gradient U_ij vs exact finite difference U(S') - U(S) < 1e-5:
  # 1) Float64 exact check (< 1e-11) across all positions i >= 1 for symmetric odd windows
  #    w=15 (L=15 and L=25), where forward and reverse neighborhood windows coincide identically.
  with jax.enable_x64():
    for seq_len, win in ((15, 15), (25, 15)):
      rng = np.random.default_rng(seq_len)
      s_low64 = jnp.asarray(rng.integers(0, 4, size=(1, seq_len)), dtype=jnp.int32)
      c64 = jnp.ones((1, seq_len), dtype=jnp.int32)
      u0_64, grad64 = complexity_lcp(
        s_low64,
        c64,
        w=win,
        entropy_min=2.32,
        min_coverage=0.9,
        num_states=21,
        dtype=jnp.float64,
        return_grad=True,
      )
      assert float(u0_64[0]) > 10.0
      max_err64 = 0.0
      for pos in (1, seq_len // 2, seq_len - 1):
        cur_tok = int(s_low64[0, pos])
        for cand_tok in (0, 5, 12, 19):
          s_mut64 = s_low64.at[0, pos].set(cand_tok)
          u1_64 = complexity_lcp(
            s_mut64,
            c64,
            w=win,
            entropy_min=2.32,
            min_coverage=0.9,
            num_states=21,
            dtype=jnp.float64,
            return_grad=False,
          )
          fd64 = float(u1_64[0] - u0_64[0])
          closed64 = float(grad64[0, pos, cand_tok] - grad64[0, pos, cur_tok])
          max_err64 = max(max_err64, abs(fd64 - closed64))
      assert max_err64 < 1e-11, f"f64 FD mismatch for L={seq_len}, w={win}: {max_err64}"

  # 2) Float32 check (< 1e-5) on active moderate-energy LCP (10 unique AAs -> U ~ 5-15)
  s_mod32 = jnp.asarray([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4]], dtype=jnp.int32)
  c32 = jnp.ones((1, 15), dtype=jnp.int32)
  u0_32, grad32 = complexity_lcp(
    s_mod32,
    c32,
    w=15,
    entropy_min=2.32,
    min_coverage=0.9,
    num_states=21,
    return_grad=True,
  )
  assert float(u0_32[0]) > 0.5
  max_err32 = 0.0
  for pos in (1, 5, 10, 14):
    cur_tok = int(s_mod32[0, pos])
    for cand_tok in (0, 5, 12, 19):
      u1_32 = complexity_lcp(
        s_mod32.at[0, pos].set(cand_tok),
        c32,
        w=15,
        entropy_min=2.32,
        min_coverage=0.9,
        num_states=21,
        return_grad=False,
      )
      fd32 = float(u1_32[0] - u0_32[0])
      closed32 = float(grad32[0, pos, cand_tok] - grad32[0, pos, cur_tok])
      max_err32 = max(max_err32, abs(fd32 - closed32))
  assert max_err32 < 1e-5, f"f32 FD mismatch: max_err32={max_err32}"

  # Verify all estimate_entropy methods produce finite non-negative entropies
  counts = jnp.asarray([[10.0, 10.0, 5.0, 5.0, 0.0]], dtype=jnp.float32)
  for method in ("naive", "chao-shen", "miller-maddow", "laplace"):
    h_est = estimate_entropy(counts, method=method)
    assert np.isfinite(float(h_est[0])) and float(h_est[0]) > 0.0


def test_lcp_regularization_reduces_low_complexity_runs_during_sampling() -> None:
  """Sampling with ``regularization='LCP'`` suppresses homopolymers vs ``regularization=None``."""
  num_l = 36
  num_k = 4
  num_states = 21
  # Mildly favor alanine (index 0) everywhere so unregularized Potts collapses to poly-A
  h = jnp.zeros((num_l, num_states), dtype=jnp.float32).at[:, 0].set(-1.5)
  j_knn = jnp.zeros((num_l, num_k, num_states, num_states), dtype=jnp.float32)
  offsets = [1, 2, -1, -2]
  edge_idx = jnp.asarray([[(i + off) % num_l for off in offsets] for i in range(num_l)], dtype=jnp.int32)
  mask_i = jnp.ones((num_l,), dtype=jnp.float32)
  mask_ij = jnp.ones((num_l, num_k), dtype=jnp.float32)
  asym_id = jnp.zeros((num_l,), dtype=jnp.int32)

  s_no_reg, _ = sample_potts(
    h,
    j_knn,
    edge_idx,
    mask_i,
    mask_ij,
    num_samples=8,
    num_sweeps=100,
    temperature=0.2,
    temperature_init=1.0,
    proposal="dlmc",
    regularization=None,
    key=jax.random.PRNGKey(31),
  )
  s_lcp, _ = sample_potts(
    h,
    j_knn,
    edge_idx,
    mask_i,
    mask_ij,
    num_samples=8,
    num_sweeps=100,
    temperature=0.2,
    temperature_init=1.0,
    proposal="dlmc",
    regularization="LCP",
    asym_id=asym_id,
    key=jax.random.PRNGKey(31),
  )

  c_batch = compute_lcp_chain_ids(jnp.zeros((8, num_l), dtype=jnp.int32), jnp.ones((8, num_l)))
  lcp_no_reg = float(jnp.mean(complexity_lcp(s_no_reg, c_batch)))
  lcp_with_reg = float(jnp.mean(complexity_lcp(s_lcp, c_batch)))
  # LCP regularization dramatically lowers LCP penalty and increases unique-AA diversity
  assert lcp_with_reg < 0.1 * lcp_no_reg
  uniq_no_reg = np.mean([len(set(row.tolist())) for row in np.asarray(s_no_reg)])
  uniq_with_reg = np.mean([len(set(row.tolist())) for row in np.asarray(s_lcp)])
  assert uniq_with_reg > uniq_no_reg + 5.0


def test_temperature_annealing_schedule_shape_and_endpoints() -> None:
  """Temperature schedule matches linear annealing over ``int(annealing_fraction * N)`` then constant."""
  sched = build_temperature_schedule(
    500,
    temperature=0.01,
    temperature_init=1.0,
    annealing_fraction=0.8,
  )
  assert sched.shape == (500,)
  assert float(sched[0]) == pytest.approx(1.0, abs=1e-6)
  assert float(sched[399]) == pytest.approx(0.01, abs=1e-6)
  assert float(sched[400]) == pytest.approx(0.01, abs=1e-6)
  assert float(sched[-1]) == pytest.approx(0.01, abs=1e-6)
  # Monotonically non-increasing
  assert bool(jnp.all(jnp.diff(sched) <= 1e-6))

  # Edge cases
  assert build_temperature_schedule(0).shape == (0,)
  const_sched = build_temperature_schedule(10, temperature=0.5, temperature_init=2.0, annealing_fraction=0.0)
  np.testing.assert_allclose(np.asarray(const_sched), 0.5)


@pytest.mark.parametrize("proposal", ["dlmc", "chromatic"])
def test_mh_rejection_step_detailed_balance_and_no_nans(proposal: str) -> None:
  """MH ``rejection_step=True`` preserves exact Boltzmann stationary distribution with zero NaNs."""
  # 2-site, 3-state exact Potts model (9 total states) so we can compute exact Z analytically
  num_states = 3
  h = jnp.asarray([[0.2, -0.5, 0.7], [-0.3, 0.4, -0.1]], dtype=jnp.float32)
  j_01 = jnp.asarray(
    [
      [0.4, -0.3, 0.1],
      [-0.2, 0.5, -0.4],
      [0.3, -0.1, 0.2],
    ],
    dtype=jnp.float32,
  )
  j_knn = jnp.stack([j_01[None, :, :], j_01.T[None, :, :]], axis=0)  # (2, 1, 3, 3)
  edge_idx = jnp.asarray([[1], [0]], dtype=jnp.int32)
  mask_i = jnp.ones((2,), dtype=jnp.float32)
  mask_ij = jnp.ones((2, 1), dtype=jnp.float32)
  temp = 1.0

  # Exact Boltzmann probabilities over all 9 pairs (s0, s1)
  exact_probs = np.zeros((num_states, num_states), dtype=np.float64)
  for s0 in range(num_states):
    for s1 in range(num_states):
      u_pair = float(h[0, s0] + h[1, s1] + j_01[s0, s1])
      exact_probs[s0, s1] = math.exp(-u_pair / temp)
  exact_probs /= exact_probs.sum()

  num_chains = 512
  s_samples, u_samples = sample_potts(
    h,
    j_knn,
    edge_idx,
    mask_i,
    mask_ij,
    num_samples=num_chains,
    num_sweeps=50 if proposal == "dlmc" else 25,
    temperature=temp,
    temperature_init=temp,
    annealing_fraction=0.0,
    proposal=proposal,
    dt=0.25,
    rejection_step=True,
    ban_unknown=False,
    key=jax.random.PRNGKey(2026),
  )
  assert np.all(np.isfinite(np.asarray(u_samples)))

  s_np = np.asarray(s_samples)
  emp_probs = np.zeros((num_states, num_states), dtype=np.float64)
  for s0, s1 in s_np:
    emp_probs[int(s0), int(s1)] += 1.0
  emp_probs /= num_chains

  max_tv = float(np.max(np.abs(emp_probs - exact_probs)))
  assert max_tv < 0.05, f"Stationary distribution mismatch ({proposal}+MH): max_tv={max_tv:.4f}"


@pytest.mark.parametrize(
  ("proposal", "rejection_step", "regularization"),
  [
    ("dlmc", False, None),
    ("dlmc", True, "LCP"),
    ("chromatic", False, None),
    ("chromatic", True, "LCP"),
  ],
)
def test_native_batching_b4_matches_b1_bit_for_bit(
  proposal: str,
  rejection_step: bool,
  regularization: str | None,
) -> None:
  """Batched ``B=4`` with per-sample keys matches individual ``B=1`` runs bit-for-bit."""
  num_l = 16
  h, j_knn, edge_idx, mask_i, mask_ij = _make_synthetic_potts(num_l=num_l, num_k=4, seed=41)
  asym_id = jnp.zeros((num_l,), dtype=jnp.int32)
  batch_keys = jax.random.split(jax.random.PRNGKey(99), 4)
  sweeps = 15 if proposal == "dlmc" else 4

  s_batched, u_batched = sample_potts(
    h,
    j_knn,
    edge_idx,
    mask_i,
    mask_ij,
    num_samples=4,
    num_sweeps=sweeps,
    temperature=0.05,
    temperature_init=1.0,
    proposal=proposal,
    rejection_step=rejection_step,
    regularization=regularization,
    asym_id=asym_id,
    omit_aa="C",
    key=batch_keys,
  )

  for b in range(4):
    s_one, u_one = sample_potts(
      h,
      j_knn,
      edge_idx,
      mask_i,
      mask_ij,
      num_samples=1,
      num_sweeps=sweeps,
      temperature=0.05,
      temperature_init=1.0,
      proposal=proposal,
      rejection_step=rejection_step,
      regularization=regularization,
      asym_id=asym_id,
      omit_aa="C",
      key=batch_keys[b : b + 1],
    )
    np.testing.assert_array_equal(np.asarray(s_batched[b]), np.asarray(s_one[0]))
    np.testing.assert_array_equal(np.asarray(u_batched[b]), np.asarray(u_one[0]))


def test_potts_sampler_noise_injection_determinism_and_jit() -> None:
  """``PottsSamplerNoise`` makes sampling bit-deterministic independent of ``key`` and works under ``jax.jit``."""
  num_l = 12
  num_k = 4
  h, j_knn, edge_idx, mask_i, mask_ij = _make_synthetic_potts(num_l=num_l, num_k=num_k, seed=55)

  # Chromatic with injected color_schedule, u_init, u_prop, u_mh
  num_colors = 3
  sweeps = 5
  num_iters = num_colors * sweeps
  rng = np.random.default_rng(101)
  noise = PottsSamplerNoise(
    u_init=jnp.asarray(rng.uniform(0.0, 1.0, size=(2, num_l)), dtype=jnp.float32),
    u_prop=jnp.asarray(rng.uniform(0.0, 1.0, size=(num_iters, 2, num_l)), dtype=jnp.float32),
    u_mh=jnp.asarray(rng.uniform(0.0, 1.0, size=(num_iters, 2)), dtype=jnp.float32),
    color_schedule=jnp.asarray(np.tile(np.arange(num_l) % num_colors, (2, 1)), dtype=jnp.int32),
  )

  s1, u1, traj_s1, traj_u1 = sample_potts(
    h,
    j_knn,
    edge_idx,
    mask_i,
    mask_ij,
    num_samples=2,
    num_sweeps=sweeps,
    proposal="chromatic",
    num_colors=num_colors,
    rejection_step=True,
    return_trajectory=True,
    thin_sweeps=1,
    key=jax.random.PRNGKey(1),
    noise=noise,
  )
  # Completely different PRNG key produces bit-identical trajectory when PottsSamplerNoise is supplied
  s2, u2, traj_s2, traj_u2 = sample_potts(
    h,
    j_knn,
    edge_idx,
    mask_i,
    mask_ij,
    num_samples=2,
    num_sweeps=sweeps,
    proposal="chromatic",
    num_colors=num_colors,
    rejection_step=True,
    return_trajectory=True,
    thin_sweeps=1,
    key=jax.random.PRNGKey(9999),
    noise=noise,
  )
  assert traj_s1.shape == (num_iters, 2, num_l)
  assert traj_u1.shape == (num_iters, 2)
  np.testing.assert_array_equal(np.asarray(s1), np.asarray(s2))
  np.testing.assert_array_equal(np.asarray(u1), np.asarray(u2))
  np.testing.assert_array_equal(np.asarray(traj_s1), np.asarray(traj_s2))
  np.testing.assert_array_equal(np.asarray(traj_u1), np.asarray(traj_u2))

  # Verify jax.jit compilation succeeds cleanly
  jitted_dlmc = jax.jit(
    lambda hh, jj, ee, mi, mij, kk: sample_potts(
      hh,
      jj,
      ee,
      mi,
      mij,
      num_samples=2,
      num_sweeps=10,
      proposal="dlmc",
      rejection_step=True,
      regularization="LCP",
      key=kk,
    ),
  )
  s_jit, u_jit = jitted_dlmc(h, j_knn, edge_idx, mask_i, mask_ij, jax.random.PRNGKey(7))
  assert s_jit.shape == (2, num_l)
  assert u_jit.shape == (2,)
  assert np.all(np.isfinite(np.asarray(u_jit)))

  # Chromatic Gibbs with an explicit small num_colors colors with that palette size (all sites updated)
  c_small = color_graph(edge_idx, mask_ij, key=jax.random.PRNGKey(5), num_colors=3)
  assert int(jnp.max(c_small)) < 3
  s_chr, u_chr, traj_s_chr, _ = sample_potts(
    h,
    j_knn,
    edge_idx,
    mask_i,
    mask_ij,
    num_samples=2,
    num_sweeps=3,
    proposal="chromatic",
    num_colors=3,
    regularization=None,
    return_trajectory=True,
    thin_sweeps=1,
    key=jax.random.PRNGKey(5),
  )
  assert s_chr.shape == (2, num_l)
  assert traj_s_chr.shape == (9, 2, num_l)
  assert np.all(np.isfinite(np.asarray(u_chr)))
