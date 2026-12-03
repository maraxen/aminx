"""Unit tests for multi-order causal permutation score averaging (Clause 4: score_only_multi_order_average)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.model.mpnn import Aminx
from aminx.scoring.multi_order import MultiOrderScoreResult, score_multi_order_average
from aminx.utils.autoregression import ar_mask_from_decoding_order


@pytest.fixture
def small_model() -> Aminx:
  """Create lightweight Aminx model for fast scoring tests."""
  return Aminx(
    node_features=64,
    edge_features=64,
    hidden_features=64,
    num_encoder_layers=1,
    num_decoder_layers=1,
    k_neighbors=8,
    key=jax.random.PRNGKey(42),
  )


def test_score_multi_order_average_shapes_and_prob_normalization(
  small_model: Aminx,
) -> None:
  """Test that multi-order score averaging produces valid normalized distributions."""
  seq_len = 10
  num_orders = 4
  key = jax.random.PRNGKey(101)

  coords = jnp.zeros((seq_len, 4, 3))
  coords = coords.at[:, 1, 0].set(jnp.arange(seq_len) * 3.8)  # Extended CA trace
  mask = jnp.ones((seq_len,))
  residue_index = jnp.arange(seq_len)
  chain_index = jnp.zeros((seq_len,), dtype=jnp.int32)
  sequence = jnp.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

  result = score_multi_order_average(
    model=small_model,
    prng_key=key,
    sequence=sequence,
    structure_coordinates=coords,
    mask=mask,
    residue_index=residue_index,
    chain_index=chain_index,
    num_orders=num_orders,
  )

  assert isinstance(result, MultiOrderScoreResult)
  assert result.mean_probs.shape == (seq_len, 21)
  assert result.std_probs.shape == (seq_len, 21)
  assert result.sample_nlls.shape == (num_orders,)
  assert result.decoding_orders.shape == (num_orders, seq_len)

  # Check that mean probabilities sum to 1.0 along the vocab axis
  prob_sums = jnp.sum(result.mean_probs, axis=-1)
  assert np.asarray(prob_sums) == pytest.approx(np.ones(seq_len), abs=1e-5)

  # Check that std probabilities are non-negative
  assert jnp.all(result.std_probs >= 0.0)


def test_jensens_inequality_for_multi_order_nll(small_model: Aminx) -> None:
  """Test that ensemble NLL <= mean of individual order NLLs (Jensen's inequality).

  By the concavity of log (or convexity of -log),
      -log((1/M) * sum P^(m)) <= (1/M) * sum (-log P^(m))
  with strict inequality whenever the orders produce non-identical predictions.
  """
  seq_len = 8
  num_orders = 6
  key = jax.random.PRNGKey(202)

  # Non-trivial geometry to generate distinct attention visibility per order
  coords = jax.random.normal(jax.random.PRNGKey(303), (seq_len, 4, 3))
  mask = jnp.ones((seq_len,))
  residue_index = jnp.arange(seq_len)
  chain_index = jnp.zeros((seq_len,), dtype=jnp.int32)
  sequence = jnp.arange(seq_len) % 20

  result = score_multi_order_average(
    model=small_model,
    prng_key=key,
    sequence=sequence,
    structure_coordinates=coords,
    mask=mask,
    residue_index=residue_index,
    chain_index=chain_index,
    num_orders=num_orders,
  )

  # Jensen's inequality: ensemble NLL <= mean(sample_nlls) + numerical epsilon
  assert float(result.ensemble_nll) <= float(result.mean_sample_nll) + 1e-6


def test_multi_order_determinism(small_model: Aminx) -> None:
  """Test that identical PRNG key produces bitwise identical results."""
  seq_len = 6
  key = jax.random.PRNGKey(777)

  coords = jnp.zeros((seq_len, 4, 3))
  mask = jnp.ones((seq_len,))
  residue_index = jnp.arange(seq_len)
  chain_index = jnp.zeros((seq_len,), dtype=jnp.int32)
  sequence = jnp.array([1, 2, 3, 4, 5, 6])

  res1 = score_multi_order_average(
    model=small_model,
    prng_key=key,
    sequence=sequence,
    structure_coordinates=coords,
    mask=mask,
    residue_index=residue_index,
    chain_index=chain_index,
    num_orders=3,
  )

  res2 = score_multi_order_average(
    model=small_model,
    prng_key=key,
    sequence=sequence,
    structure_coordinates=coords,
    mask=mask,
    residue_index=residue_index,
    chain_index=chain_index,
    num_orders=3,
  )

  # Bitwise identical for an identical key: exact equality, not a tolerance.
  assert float(res1.ensemble_nll) == float(res2.ensemble_nll)
  assert np.array_equal(np.asarray(res1.decoding_orders), np.asarray(res2.decoding_orders))


def test_tied_residues_decode_as_a_unit_in_every_order(small_model: Aminx) -> None:
  """Each tie group occupies consecutive steps, and its members see each other in the mask."""
  seq_len = 6
  tie = np.array([0, 1, 0, 2, 1, 3], dtype=np.int32)  # groups {0: [0,2], 1: [1,4], 2: [3], 3: [5]}
  coords = jnp.zeros((seq_len, 4, 3))
  coords = coords.at[:, 1, 0].set(jnp.arange(seq_len) * 3.8)

  result = score_multi_order_average(
    model=small_model,
    prng_key=jax.random.PRNGKey(55),
    sequence=jnp.arange(seq_len) % 20,
    structure_coordinates=coords,
    mask=jnp.ones((seq_len,)),
    residue_index=jnp.arange(seq_len),
    chain_index=jnp.zeros((seq_len,), dtype=jnp.int32),
    num_orders=16,
    tie_group_map=jnp.asarray(tie),
  )

  for order in np.asarray(result.decoding_orders):
    assert sorted(order.tolist()) == list(range(seq_len))
    step_of = {int(pos): t for t, pos in enumerate(order)}
    for group in (0, 1):
      members = [i for i in range(seq_len) if tie[i] == group]
      steps = sorted(step_of[i] for i in members)
      assert steps[-1] - steps[0] == len(members) - 1, f"group {group} not contiguous: {steps}"

    mask = np.asarray(ar_mask_from_decoding_order(jnp.asarray(order), jnp.asarray(tie)))
    for group in (0, 1):
      members = [i for i in range(seq_len) if tie[i] == group]
      for i in members:
        for j in members:
          if i != j:
            assert mask[i, j] == 1.0 and mask[j, i] == 1.0


def test_traced_tie_map_without_num_groups_is_refused(small_model: Aminx) -> None:
  """A traced tie map needs a static num_groups; the refusal is raised before any model work."""
  seq_len = 4
  coords = jnp.zeros((seq_len, 4, 3))

  def _run(tie: jax.Array) -> jax.Array:
    return score_multi_order_average(
      model=small_model,
      prng_key=jax.random.PRNGKey(0),
      sequence=jnp.arange(seq_len) % 20,
      structure_coordinates=coords,
      mask=jnp.ones((seq_len,)),
      residue_index=jnp.arange(seq_len),
      chain_index=jnp.zeros((seq_len,), dtype=jnp.int32),
      num_orders=2,
      tie_group_map=tie,
    ).ensemble_nll

  with pytest.raises(ValueError, match="num_groups"):
    jax.jit(_run)(jnp.array([0, 0, 1, 1], dtype=jnp.int32))


def test_traced_tie_map_with_explicit_num_groups_runs_under_jit(small_model: Aminx) -> None:
  """With num_groups static, the tie map may be traced. Not executed locally (tests run on titanix)."""
  seq_len = 4
  coords = jnp.zeros((seq_len, 4, 3))

  def _run(tie: jax.Array) -> jax.Array:
    return score_multi_order_average(
      model=small_model,
      prng_key=jax.random.PRNGKey(0),
      sequence=jnp.arange(seq_len) % 20,
      structure_coordinates=coords,
      mask=jnp.ones((seq_len,)),
      residue_index=jnp.arange(seq_len),
      chain_index=jnp.zeros((seq_len,), dtype=jnp.int32),
      num_orders=2,
      tie_group_map=tie,
      num_groups=2,
    ).ensemble_nll

  eager = score_multi_order_average(
    model=small_model,
    prng_key=jax.random.PRNGKey(0),
    sequence=jnp.arange(seq_len) % 20,
    structure_coordinates=coords,
    mask=jnp.ones((seq_len,)),
    residue_index=jnp.arange(seq_len),
    chain_index=jnp.zeros((seq_len,), dtype=jnp.int32),
    num_orders=2,
    tie_group_map=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
    num_groups=2,
  ).ensemble_nll
  traced = jax.jit(_run)(jnp.array([0, 0, 1, 1], dtype=jnp.int32))
  assert float(traced) == pytest.approx(float(eager), rel=1e-5)


def test_fixed_mask_all_zero_matches_none_bit_for_bit(small_model: Aminx) -> None:
  """All-zero fixed_mask preserves the legacy fixed_mask=None draw bit for bit."""
  seq_len = 8
  coords = jax.random.normal(jax.random.PRNGKey(11), (seq_len, 4, 3))
  mask = jnp.ones((seq_len,))
  residue_index = jnp.arange(seq_len)
  chain_index = jnp.zeros((seq_len,), dtype=jnp.int32)
  sequence = jnp.arange(seq_len) % 20
  key = jax.random.PRNGKey(22)

  res_none = score_multi_order_average(
    model=small_model,
    prng_key=key,
    sequence=sequence,
    structure_coordinates=coords,
    mask=mask,
    residue_index=residue_index,
    chain_index=chain_index,
    num_orders=6,
    fixed_mask=None,
  )
  res_zero = score_multi_order_average(
    model=small_model,
    prng_key=key,
    sequence=sequence,
    structure_coordinates=coords,
    mask=mask,
    residue_index=residue_index,
    chain_index=chain_index,
    num_orders=6,
    fixed_mask=jnp.zeros((seq_len,), dtype=jnp.float32),
  )

  assert np.array_equal(np.asarray(res_none.decoding_orders), np.asarray(res_zero.decoding_orders))
  assert float(res_none.ensemble_nll) == float(res_zero.ensemble_nll)
  assert np.array_equal(np.asarray(res_none.mean_probs), np.asarray(res_zero.mean_probs))


def test_fixed_first_order_untied_and_causal_mask_invariants(small_model: Aminx) -> None:
  """Untied fixed_mask places all fixed positions strictly before designable ones in every draw."""
  seq_len = 10
  fixed_indices = {1, 4, 7}
  design_indices = set(range(seq_len)) - fixed_indices
  fixed_mask = jnp.array([1.0 if i in fixed_indices else 0.0 for i in range(seq_len)])
  coords = jax.random.normal(jax.random.PRNGKey(31), (seq_len, 4, 3))

  result = score_multi_order_average(
    model=small_model,
    prng_key=jax.random.PRNGKey(32),
    sequence=jnp.arange(seq_len) % 20,
    structure_coordinates=coords,
    mask=jnp.ones((seq_len,)),
    residue_index=jnp.arange(seq_len),
    chain_index=jnp.zeros((seq_len,), dtype=jnp.int32),
    num_orders=16,
    fixed_mask=fixed_mask,
  )

  orders = np.asarray(result.decoding_orders)
  assert orders.shape == (16, seq_len)

  # Both the fixed block and the designable block should vary in order across draws.
  fixed_prefixes = {tuple(int(x) for x in order[: len(fixed_indices)]) for order in orders}
  design_suffixes = {tuple(int(x) for x in order[len(fixed_indices) :]) for order in orders}
  assert len(fixed_prefixes) > 1
  assert len(design_suffixes) > 1

  for order in orders:
    assert sorted(int(v) for v in order.tolist()) == list(range(seq_len))
    assert set(int(v) for v in order[: len(fixed_indices)]) == fixed_indices
    assert set(int(v) for v in order[len(fixed_indices) :]) == design_indices

    ar_mask = np.asarray(ar_mask_from_decoding_order(jnp.asarray(order)))
    assert np.all(np.diag(ar_mask) == 0), "diagonal must be strictly self-excluding"
    assert not np.any(ar_mask & ar_mask.T), "untied causal mask must be strictly acyclic"
    for d in design_indices:
      for f in fixed_indices:
        assert ar_mask[d, f] == 1, f"designable {d} must see fixed {f}"
        assert ar_mask[f, d] == 0, f"fixed {f} must never see designable {d}"


def test_fixed_first_order_tied_group_invariant(small_model: Aminx) -> None:
  """Tied fixed_mask promotes any tie group containing a fixed member to the fixed-first prefix."""
  seq_len = 8
  # Groups: 0 -> {0, 3}, 1 -> {1, 5}, 2 -> {2}, 3 -> {4, 6}, 4 -> {7}
  tie = np.array([0, 1, 2, 0, 3, 1, 3, 4], dtype=np.int32)
  # Mark position 0 (member of group 0 -> {0, 3}) and position 2 (group 2 -> {2}) fixed.
  # Position 3 must be promoted to fixed-first along with position 0.
  fixed_mask = np.array([1, 0, 1, 0, 0, 0, 0, 0], dtype=np.float32)
  expected_fixed_positions = {0, 2, 3}
  expected_design_positions = {1, 4, 5, 6, 7}
  coords = jax.random.normal(jax.random.PRNGKey(41), (seq_len, 4, 3))

  result = score_multi_order_average(
    model=small_model,
    prng_key=jax.random.PRNGKey(42),
    sequence=jnp.arange(seq_len) % 20,
    structure_coordinates=coords,
    mask=jnp.ones((seq_len,)),
    residue_index=jnp.arange(seq_len),
    chain_index=jnp.zeros((seq_len,), dtype=jnp.int32),
    num_orders=16,
    tie_group_map=jnp.asarray(tie),
    fixed_mask=jnp.asarray(fixed_mask),
  )

  for order in np.asarray(result.decoding_orders):
    assert sorted(int(v) for v in order.tolist()) == list(range(seq_len))
    assert set(int(v) for v in order[: len(expected_fixed_positions)]) == expected_fixed_positions
    assert set(int(v) for v in order[len(expected_fixed_positions) :]) == expected_design_positions

    step_of = {int(pos): t for t, pos in enumerate(order)}
    for group in (0, 1, 3):
      members = [i for i in range(seq_len) if tie[i] == group]
      steps = [step_of[i] for i in members]
      assert steps == list(range(steps[0], steps[0] + len(members))), (
        f"tied group {group} not contiguous in ascending position order: {steps}"
      )

    ar_mask = np.asarray(ar_mask_from_decoding_order(jnp.asarray(order), jnp.asarray(tie)))
    assert np.all(np.diag(ar_mask) == 0)
    for d in expected_design_positions:
      for f in expected_fixed_positions:
        assert ar_mask[d, f] == 1
        assert ar_mask[f, d] == 0
    for group in (0, 1, 3):
      members = [i for i in range(seq_len) if tie[i] == group]
      for i in members:
        for j in members:
          if i != j:
            assert ar_mask[i, j] == 1


def test_fixed_first_sensitivity_and_non_leakage_control() -> None:
  """Multi-layer causal isolation: designable edits never leak to fixed rows; fixed edits do reach designable rows."""
  model = Aminx(
    node_features=64,
    edge_features=64,
    hidden_features=64,
    num_encoder_layers=2,
    num_decoder_layers=2,
    k_neighbors=8,
    key=jax.random.PRNGKey(99),
  )
  seq_len = 8
  coords = jax.random.normal(jax.random.PRNGKey(51), (seq_len, 4, 3)) * 2.0
  mask = jnp.ones((seq_len,))
  residue_index = jnp.arange(seq_len)
  chain_index = jnp.zeros((seq_len,), dtype=jnp.int32)
  seq = jnp.arange(seq_len, dtype=jnp.int32) % 20
  fixed_mask = jnp.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
  fixed_idx = np.array([0, 1, 2])
  design_idx = np.array([3, 4, 5, 6, 7])
  key = jax.random.PRNGKey(52)

  seq_mut_design = seq.at[5].set((seq[5] + 7) % 20)
  seq_mut_fixed = seq.at[1].set((seq[1] + 7) % 20)

  base = score_multi_order_average(
    model=model,
    prng_key=key,
    sequence=seq,
    structure_coordinates=coords,
    mask=mask,
    residue_index=residue_index,
    chain_index=chain_index,
    num_orders=12,
    fixed_mask=fixed_mask,
  )
  mut_design = score_multi_order_average(
    model=model,
    prng_key=key,
    sequence=seq_mut_design,
    structure_coordinates=coords,
    mask=mask,
    residue_index=residue_index,
    chain_index=chain_index,
    num_orders=12,
    fixed_mask=fixed_mask,
  )
  mut_fixed = score_multi_order_average(
    model=model,
    prng_key=key,
    sequence=seq_mut_fixed,
    structure_coordinates=coords,
    mask=mask,
    residue_index=residue_index,
    chain_index=chain_index,
    num_orders=12,
    fixed_mask=fixed_mask,
  )

  # Non-leakage: mutating a designable position never alters any fixed position's mean_probs.
  fixed_delta_on_design_mut = float(
    np.max(np.abs(np.asarray(mut_design.mean_probs)[fixed_idx] - np.asarray(base.mean_probs)[fixed_idx])),
  )
  assert fixed_delta_on_design_mut <= 1e-6

  # Positive sensitivity: mutating a fixed position moves designable positions' mean_probs
  # (and log-probs) well above float noise, even on an untrained random-init model.
  base_p = np.asarray(base.mean_probs)
  mut_fixed_p = np.asarray(mut_fixed.mean_probs)
  design_delta_on_fixed_mut = float(np.max(np.abs(mut_fixed_p[design_idx] - base_p[design_idx])))
  design_logp_delta = float(
    np.max(
      np.abs(
        np.log(np.maximum(mut_fixed_p[design_idx], 1e-12))
        - np.log(np.maximum(base_p[design_idx], 1e-12)),
      ),
    ),
  )
  assert design_delta_on_fixed_mut > 5e-5
  assert design_logp_delta > 1e-3

  # Negative control: without fixed_mask, the same designable edit DOES move the fixed positions.
  unconstrained_base = score_multi_order_average(
    model=model,
    prng_key=key,
    sequence=seq,
    structure_coordinates=coords,
    mask=mask,
    residue_index=residue_index,
    chain_index=chain_index,
    num_orders=12,
    fixed_mask=None,
  )
  unconstrained_mut = score_multi_order_average(
    model=model,
    prng_key=key,
    sequence=seq_mut_design,
    structure_coordinates=coords,
    mask=mask,
    residue_index=residue_index,
    chain_index=chain_index,
    num_orders=12,
    fixed_mask=None,
  )
  unc_base_p = np.asarray(unconstrained_base.mean_probs)
  unc_mut_p = np.asarray(unconstrained_mut.mean_probs)
  unconstrained_delta = float(np.max(np.abs(unc_mut_p[fixed_idx] - unc_base_p[fixed_idx])))
  unconstrained_logp_delta = float(
    np.max(
      np.abs(
        np.log(np.maximum(unc_mut_p[fixed_idx], 1e-12))
        - np.log(np.maximum(unc_base_p[fixed_idx], 1e-12)),
      ),
    ),
  )
  assert unconstrained_delta > 2e-5
  assert unconstrained_logp_delta > 5e-4


def test_traced_fixed_mask_and_tie_map_run_under_jit(small_model: Aminx) -> None:
  """Traced fixed_mask and traced tie_group_map run under jax.jit when num_groups is static."""
  seq_len = 6
  coords = jax.random.normal(jax.random.PRNGKey(61), (seq_len, 4, 3))
  tie = jnp.array([0, 0, 1, 1, 2, 3], dtype=jnp.int32)
  fixed = jnp.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=jnp.float32)

  def _run(tie_arg: jax.Array, fixed_arg: jax.Array) -> jax.Array:
    return score_multi_order_average(
      model=small_model,
      prng_key=jax.random.PRNGKey(62),
      sequence=jnp.arange(seq_len) % 20,
      structure_coordinates=coords,
      mask=jnp.ones((seq_len,)),
      residue_index=jnp.arange(seq_len),
      chain_index=jnp.zeros((seq_len,), dtype=jnp.int32),
      num_orders=4,
      tie_group_map=tie_arg,
      num_groups=4,
      fixed_mask=fixed_arg,
    ).ensemble_nll

  eager = _run(tie, fixed)
  traced = jax.jit(_run)(tie, fixed)
  assert float(traced) == pytest.approx(float(eager), rel=1e-5)


def test_multi_order_input_validation(small_model: Aminx) -> None:
  """Invalid num_orders and mismatched fixed_mask shapes fail loudly."""
  seq_len = 4
  coords = jnp.zeros((seq_len, 4, 3))
  common = {
    "model": small_model,
    "prng_key": jax.random.PRNGKey(0),
    "sequence": jnp.arange(seq_len),
    "structure_coordinates": coords,
    "mask": jnp.ones((seq_len,)),
    "residue_index": jnp.arange(seq_len),
    "chain_index": jnp.zeros((seq_len,), dtype=jnp.int32),
  }
  with pytest.raises(ValueError, match="num_orders"):
    score_multi_order_average(**common, num_orders=0)
  with pytest.raises(TypeError, match="num_orders"):
    score_multi_order_average(**common, num_orders=True)  # type: ignore[arg-type]
  with pytest.raises(ValueError, match="fixed_mask"):
    score_multi_order_average(**common, num_orders=2, fixed_mask=jnp.zeros((seq_len + 1,)))
  with pytest.raises(ValueError, match="fixed_mask"):
    score_multi_order_average(**common, num_orders=2, fixed_mask=jnp.zeros((1, 1, seq_len)))
