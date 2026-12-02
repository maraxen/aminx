"""Potts sampling and TRW loop complexity guards (debt #3620).

Guards the loops in ``aminx.potts.sampling``, ``aminx.potts._trw``, and
``aminx.potts._trw_flashmd`` using ``tests.helpers.loop_scaling``. Work is a
deterministic jaxpr proxy, not wall time.

Dense pairwise Potts couplings ``J (n, n, q, q)`` are intrinsically O(n) per
site (O(n^2) per full sweep), so loops whose swept axis is ``n`` have linear
per-iteration work (ratio ~2 < ``B_THRESHOLD``) even while their trip count
grows with ``n``; whole-body fold mutants push those ratios above ``B_MUTANT_MIN``
(> 3.5). Loops whose swept axis is ``n_steps`` / ``n_sweeps`` / ``trw_iters``
or ``k_rep`` (replica exchanges) must have extent-independent per-iteration
work (criterion A, < ``A_THRESHOLD``), with whole-body fold mutants clearing
``A_MUTANT_MIN`` (>= 1.7).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import pytest

import aminx.potts._trw as trw_mod
import aminx.potts._trw_flashmd as flashmd_mod
import aminx.potts.sampling as potts_sampling
from aminx.potts._trw import DifferentiableTRW
from aminx.potts._trw_flashmd import prod_pow_messages_axis0_tiled
from aminx.potts._trw_spec import PottsTRWRunSpec
from aminx.potts.sampling import (
  _parallel_tempering_exchange,
  dlmc_sweep,
  gibbs_empirical_marginals,
  gibbs_sweep,
  parallel_tempering,
)
from tests.helpers.loop_scaling import (
  A_MUTANT_MIN,
  A_THRESHOLD,
  B_MUTANT_MIN,
  B_THRESHOLD,
  LoopRow,
  assert_work_at_most_linear,
  assert_work_independent,
  fold_over,
  measure_rows,
  pick_fixed_scan_largest,
  pick_outermost_while,
  pick_trips_scaling,
  work_ratios,
)

_SENTINEL = {
  "gibbs_n": 0,
  "dlmc_steps": 0,
  "dlmc_n": 0,
  "pt_sweeps": 0,
  "pt_exchange_k": 0,
  "emp_sweeps": 0,
  "emp_chains": 0,
  "trw_iters": 0,
  "flashmd_n": 0,
}

_Q = 21
_TRW_Q = 8


def _potts_inputs(
  n: int, q: int = _Q
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  key = jax.random.PRNGKey(0)
  seq = jnp.zeros((n,), dtype=jnp.int32)
  h = jnp.zeros((n, q), dtype=jnp.float32)
  j = jnp.zeros((n, n, q, q), dtype=jnp.float32)
  w = jnp.ones((n, n), dtype=jnp.float32)
  mask = jnp.ones((n,), dtype=jnp.float32)
  return key, seq, h, j, w, mask


def _trace_gibbs_n(n: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
  args = _potts_inputs(n)

  def fn(
    key: jax.Array,
    seq: jax.Array,
    h: jax.Array,
    j: jax.Array,
    w: jax.Array,
    mask: jax.Array,
  ) -> Any:
    return gibbs_sweep(key, seq, h, j, w, mask)

  return fn, args


def _trace_dlmc(n: int, n_steps: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
  args = _potts_inputs(n)

  def fn(
    key: jax.Array,
    seq: jax.Array,
    h: jax.Array,
    j: jax.Array,
    w: jax.Array,
    mask: jax.Array,
  ) -> Any:
    return dlmc_sweep(key, seq, h, j, w, mask, n_steps=n_steps)

  return fn, args


def _trace_pt_sweeps(
  n_sweeps: int, n_replicas: int = 4, n: int = 16
) -> tuple[Callable[..., Any], tuple[Any, ...]]:
  args = _potts_inputs(n)

  def fn(
    key: jax.Array,
    seq: jax.Array,
    h: jax.Array,
    j: jax.Array,
    w: jax.Array,
    mask: jax.Array,
  ) -> Any:
    return parallel_tempering(key, seq, h, j, w, mask, n_replicas=n_replicas, n_sweeps=n_sweeps)

  return fn, args


def _trace_pt_exchange(k_rep: int, n: int = 16) -> tuple[Callable[..., Any], tuple[Any, ...]]:
  key, _seq, h, j, w, mask = _potts_inputs(n)
  seqs = jnp.zeros((k_rep, n), dtype=jnp.int32)
  betas = jnp.linspace(0.5, 2.0, k_rep, dtype=jnp.float32)

  def fn(
    key_arr: jax.Array,
    seqs_arr: jax.Array,
    betas_arr: jax.Array,
    h_arr: jax.Array,
    j_arr: jax.Array,
    w_arr: jax.Array,
    mask_arr: jax.Array,
  ) -> Any:
    return _parallel_tempering_exchange(key_arr, seqs_arr, betas_arr, h_arr, j_arr, w_arr, mask_arr)

  return fn, (key, seqs, betas, h, j, w, mask)


def _trace_emp(
  num_sweeps: int, num_chains: int, n: int = 16
) -> tuple[Callable[..., Any], tuple[Any, ...]]:
  key, _seq, h, j, w, mask = _potts_inputs(n)

  def fn(
    key_arr: jax.Array,
    h_arr: jax.Array,
    j_arr: jax.Array,
    w_arr: jax.Array,
    mask_arr: jax.Array,
  ) -> Any:
    return gibbs_empirical_marginals(
      key_arr,
      h_arr,
      j_arr,
      w_arr,
      mask_arr,
      num_chains=num_chains,
      num_sweeps=num_sweeps,
      num_aa=_Q,
    )

  return fn, (key, h, j, w, mask)


def _trace_trw_iters(trw_iters: int, n: int = 16) -> tuple[Callable[..., Any], tuple[Any, ...]]:
  spec = PottsTRWRunSpec(
    rho_backend="uniform", message_backend="tiled_scan", tile_size=4, trw_loop="scan"
  )
  trw = DifferentiableTRW(q=_TRW_Q, trw_iters=trw_iters, spec=spec)
  w = jnp.ones((n, n), dtype=jnp.float32) - jnp.eye(n, dtype=jnp.float32)
  j = jnp.zeros((n, n, _TRW_Q, _TRW_Q), dtype=jnp.float32)
  h = jnp.zeros((n, _TRW_Q), dtype=jnp.float32)

  def fn(w_arr: jax.Array, j_arr: jax.Array, h_arr: jax.Array) -> Any:
    return trw(w_arr, j_arr, h_arr)

  return fn, (w, j, h)


def _trace_flashmd(n: int, tile_size: int = 4) -> tuple[Callable[..., Any], tuple[Any, ...]]:
  m = jnp.ones((n, n, _TRW_Q), dtype=jnp.float32)
  rho = jnp.ones((n, n), dtype=jnp.float32)

  def fn(m_arr: jax.Array, rho_arr: jax.Array) -> Any:
    return prod_pow_messages_axis0_tiled(m_arr, rho_arr, tile_size=tile_size, rematerialize=False)

  return fn, (m, rho)


def _assert_clean_a(rows: list[LoopRow], expected_trips: tuple[int, ...]) -> LoopRow:
  row = pick_trips_scaling(rows, expected_trips=expected_trips)
  assert row.trips == list(expected_trips)
  assert_work_independent([row])
  assert max(work_ratios(row)) < A_THRESHOLD
  return row


def _assert_mutant_a(
  clean_row: LoopRow,
  mutant_row: LoopRow,
  sentinel_key: str,
) -> None:
  assert _SENTINEL[sentinel_key] > 0
  clean_ratios = work_ratios(clean_row)
  mutant_ratios = work_ratios(mutant_row)
  assert max(clean_ratios) < A_THRESHOLD
  assert min(mutant_ratios) >= A_MUTANT_MIN
  assert min(mutant_ratios) > max(clean_ratios)
  with pytest.raises(AssertionError, match="work ratio"):
    assert_work_independent([mutant_row])


def _assert_clean_linear_scaling(row: LoopRow, expected_trips: tuple[int, ...]) -> None:
  assert row.trips == list(expected_trips)
  assert max(work_ratios(row)) < B_THRESHOLD


def _assert_mutant_linear_scaling(
  clean_row: LoopRow,
  mutant_row: LoopRow,
  sentinel_key: str,
) -> None:
  assert _SENTINEL[sentinel_key] > 0
  clean_ratios = work_ratios(clean_row)
  mutant_ratios = work_ratios(mutant_row)
  assert max(clean_ratios) < B_THRESHOLD
  assert min(mutant_ratios) > B_MUTANT_MIN
  assert min(mutant_ratios) > max(clean_ratios)


def _fold_cond_logits(
  real: Callable[..., Any],
  n_fold_ref: dict[str, int],
  sentinel_key: str,
) -> Callable[..., Any]:
  def bad(
    h: jax.Array,
    j: jax.Array,
    w: jax.Array,
    seq: jax.Array,
    mask: jax.Array,
    i: jax.Array,
    **kwargs: Any,
  ) -> jax.Array:
    _SENTINEL[sentinel_key] += 1
    folded = fold_over(
      lambda h_, j_, w_, s_, m_, idx_: real(h_, j_, w_, s_, m_, idx_, **kwargs),
      n_fold_ref["n"],
      arg_index=0,
    )
    return folded(h, j, w, seq, mask, i)

  return bad


def _fold_fori_body(
  real_fori: Callable[..., Any],
  n_fold_ref: dict[str, int],
  sentinel_key: str,
) -> Callable[..., Any]:
  """Wrap ``jax.lax.fori_loop`` so each iteration recomputes its body ``n_fold`` times."""

  def bad(
    lower: Any,
    upper: Any,
    body_fun: Callable[..., Any],
    init_val: Any,
    *args: Any,
    **kwargs: Any,
  ) -> Any:
    _SENTINEL[sentinel_key] += 1
    folded_body = fold_over(body_fun, n_fold_ref["n"], arg_index=1)
    return real_fori(lower, upper, folded_body, init_val, *args, **kwargs)

  return bad


def _fold_scan_body(
  real_scan: Callable[..., Any],
  n_fold_ref: dict[str, int],
  sentinel_key: str,
  *,
  only_when_length: Callable[[int], bool] | None = None,
) -> Callable[..., Any]:
  """Wrap ``jax.lax.scan`` so each step recomputes its body ``n_fold`` times."""

  def bad(
    f: Callable[..., Any], init: Any, xs: Any, length: int | None = None, **kwargs: Any
  ) -> Any:
    trip = length if length is not None else int(jax.tree_util.tree_leaves(xs)[0].shape[0])
    if only_when_length is not None and not only_when_length(trip):
      return real_scan(f, init, xs, length=length, **kwargs)
    _SENTINEL[sentinel_key] += 1
    folded_f = fold_over(f, n_fold_ref["n"], arg_index=0)
    return real_scan(folded_f, init, xs, length=length, **kwargs)

  return bad


# --------------------------------------------------------------------------------------
# gibbs_sweep
# --------------------------------------------------------------------------------------


def test_gibbs_sweep_per_site_work_is_at_most_linear_in_n() -> None:
  extents = (32, 64, 128)
  rows = measure_rows(_trace_gibbs_n, extents)
  row = pick_trips_scaling(rows, expected_trips=extents)
  assert row.primitive == "scan"
  _assert_clean_linear_scaling(row, extents)


def test_gibbs_sweep_n_fold_must_fire(monkeypatch: pytest.MonkeyPatch) -> None:
  extents = (32, 64, 128)
  clean_row = pick_trips_scaling(measure_rows(_trace_gibbs_n, extents), expected_trips=extents)
  fold_box = {"n": 0}
  _SENTINEL["gibbs_n"] = 0
  monkeypatch.setattr(
    potts_sampling.jax.lax,
    "scan",
    _fold_scan_body(potts_sampling.jax.lax.scan, fold_box, "gibbs_n"),
  )

  def trace(n: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = n
    return _trace_gibbs_n(n)

  mutant_row = pick_trips_scaling(measure_rows(trace, extents), expected_trips=extents)
  _assert_mutant_linear_scaling(clean_row, mutant_row, "gibbs_n")


# --------------------------------------------------------------------------------------
# dlmc_sweep
# --------------------------------------------------------------------------------------


def test_dlmc_sweep_outer_work_is_independent_of_n_steps() -> None:
  extents = (2, 4, 8)
  rows = measure_rows(lambda s: _trace_dlmc(16, s), extents)
  row = _assert_clean_a(rows, extents)
  assert row.primitive == "while"


def test_dlmc_sweep_n_steps_fold_must_fire(monkeypatch: pytest.MonkeyPatch) -> None:
  extents = (2, 4, 8)
  clean_row = pick_trips_scaling(
    measure_rows(lambda s: _trace_dlmc(16, s), extents), expected_trips=extents
  )
  fold_box = {"n": 0}
  _SENTINEL["dlmc_steps"] = 0
  monkeypatch.setattr(
    potts_sampling.jax.lax,
    "fori_loop",
    _fold_fori_body(potts_sampling.jax.lax.fori_loop, fold_box, "dlmc_steps"),
  )

  def trace(n_steps: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = n_steps
    return _trace_dlmc(16, n_steps)

  mutant_row = pick_trips_scaling(measure_rows(trace, extents), expected_trips=extents)
  _assert_mutant_a(clean_row, mutant_row, "dlmc_steps")


def test_dlmc_sweep_inner_site_work_is_at_most_linear_in_n() -> None:
  extents = (32, 64, 128)
  rows = measure_rows(lambda n: _trace_dlmc(n, 2), extents)
  inner_scan = next(row for row in rows if row.primitive == "scan")
  _assert_clean_linear_scaling(inner_scan, extents)


def test_dlmc_sweep_inner_n_fold_must_fire(monkeypatch: pytest.MonkeyPatch) -> None:
  extents = (32, 64, 128)
  clean_rows = measure_rows(lambda n: _trace_dlmc(n, 2), extents)
  clean_scan = next(row for row in clean_rows if row.primitive == "scan")
  fold_box = {"n": 0}
  _SENTINEL["dlmc_n"] = 0
  monkeypatch.setattr(
    potts_sampling.jax.lax,
    "scan",
    _fold_scan_body(potts_sampling.jax.lax.scan, fold_box, "dlmc_n"),
  )

  def trace(n: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = n
    return _trace_dlmc(n, 2)

  mutant_rows = measure_rows(trace, extents)
  mutant_scan = next(row for row in mutant_rows if row.primitive == "scan")
  _assert_mutant_linear_scaling(clean_scan, mutant_scan, "dlmc_n")


# --------------------------------------------------------------------------------------
# parallel_tempering & _parallel_tempering_exchange
# --------------------------------------------------------------------------------------


def test_parallel_tempering_work_is_independent_of_n_sweeps() -> None:
  extents = (2, 4, 8)
  rows = measure_rows(lambda s: _trace_pt_sweeps(s), extents)
  row = _assert_clean_a(rows, extents)
  assert row.primitive == "while"


def test_parallel_tempering_n_sweeps_fold_must_fire(monkeypatch: pytest.MonkeyPatch) -> None:
  extents = (2, 4, 8)
  clean_row = pick_trips_scaling(
    measure_rows(lambda s: _trace_pt_sweeps(s), extents), expected_trips=extents
  )
  fold_box = {"n": 0}
  _SENTINEL["pt_sweeps"] = 0
  real = potts_sampling.parallel_tempering_round

  def bad(*args: Any, **kwargs: Any) -> Any:
    _SENTINEL["pt_sweeps"] += 1
    folded = fold_over(lambda *a: real(*a, **kwargs), fold_box["n"], arg_index=1)
    return folded(*args)

  monkeypatch.setattr(potts_sampling, "parallel_tempering_round", bad)

  def trace(n_sweeps: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = n_sweeps
    return _trace_pt_sweeps(n_sweeps)

  mutant_row = pick_trips_scaling(measure_rows(trace, extents), expected_trips=extents)
  _assert_mutant_a(clean_row, mutant_row, "pt_sweeps")


def test_parallel_tempering_exchange_work_is_at_most_linear_in_n() -> None:
  extents = (16, 32, 64)
  rows = measure_rows(lambda n: _trace_pt_exchange(k_rep=4, n=n), extents)
  row = pick_fixed_scan_largest(rows, expected_trips=(2, 2, 2))
  assert_work_at_most_linear([row])
  assert max(work_ratios(row)) < B_THRESHOLD


def test_parallel_tempering_exchange_n_fold_must_fire(monkeypatch: pytest.MonkeyPatch) -> None:
  extents = (16, 32, 64)
  clean_row = pick_fixed_scan_largest(
    measure_rows(lambda n: _trace_pt_exchange(k_rep=4, n=n), extents),
    expected_trips=(2, 2, 2),
  )
  fold_box = {"n": 0}
  _SENTINEL["pt_exchange_k"] = 0
  monkeypatch.setattr(
    potts_sampling.jax.lax,
    "scan",
    _fold_scan_body(
      potts_sampling.jax.lax.scan, fold_box, "pt_exchange_k", only_when_length=lambda t: t == 2
    ),
  )

  def trace(n: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = n
    return _trace_pt_exchange(k_rep=4, n=n)

  mutant_row = pick_fixed_scan_largest(measure_rows(trace, extents), expected_trips=(2, 2, 2))
  _assert_mutant_linear_scaling(clean_row, mutant_row, "pt_exchange_k")
  with pytest.raises(AssertionError, match="work ratio"):
    assert_work_at_most_linear([mutant_row])


# --------------------------------------------------------------------------------------
# gibbs_empirical_marginals
# --------------------------------------------------------------------------------------


def test_gibbs_empirical_marginals_work_is_independent_of_num_sweeps() -> None:
  extents = (2, 4, 8)
  rows = measure_rows(lambda s: _trace_emp(s, num_chains=4), extents)
  row = _assert_clean_a(rows, extents)
  assert row.primitive == "while"


def test_gibbs_empirical_marginals_sweeps_fold_must_fire(monkeypatch: pytest.MonkeyPatch) -> None:
  extents = (2, 4, 8)
  clean_row = pick_trips_scaling(
    measure_rows(lambda s: _trace_emp(s, num_chains=4), extents),
    expected_trips=extents,
  )
  fold_box = {"n": 0}
  _SENTINEL["emp_sweeps"] = 0
  real = potts_sampling._gibbs_one_round_chains

  def bad(*args: Any, **kwargs: Any) -> Any:
    _SENTINEL["emp_sweeps"] += 1
    folded = fold_over(lambda *a: real(*a, **kwargs), fold_box["n"], arg_index=2)
    return folded(*args)

  monkeypatch.setattr(potts_sampling, "_gibbs_one_round_chains", bad)

  def trace(sweeps: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = sweeps
    return _trace_emp(sweeps, num_chains=4)

  mutant_row = pick_trips_scaling(measure_rows(trace, extents), expected_trips=extents)
  _assert_mutant_a(clean_row, mutant_row, "emp_sweeps")


def test_gibbs_empirical_marginals_work_is_at_most_linear_in_num_chains() -> None:
  extents = (2, 4, 8)
  rows = measure_rows(lambda c: _trace_emp(num_sweeps=2, num_chains=c), extents)
  outer = pick_outermost_while(rows)
  assert outer.trips == [2, 2, 2]
  assert_work_at_most_linear([outer])
  assert max(work_ratios(outer)) < B_THRESHOLD


def test_gibbs_empirical_marginals_chains_fold_must_fire(monkeypatch: pytest.MonkeyPatch) -> None:
  extents = (2, 4, 8)
  clean_outer = pick_outermost_while(
    measure_rows(lambda c: _trace_emp(num_sweeps=2, num_chains=c), extents)
  )
  fold_box = {"n": 0}
  _SENTINEL["emp_chains"] = 0
  real = potts_sampling._gibbs_one_round_chains

  def bad(*args: Any, **kwargs: Any) -> Any:
    _SENTINEL["emp_chains"] += 1
    folded = fold_over(lambda *a: real(*a, **kwargs), fold_box["n"], arg_index=2)
    return folded(*args)

  monkeypatch.setattr(potts_sampling, "_gibbs_one_round_chains", bad)

  def trace(chains: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = chains
    return _trace_emp(num_sweeps=2, num_chains=chains)

  mutant_outer = pick_outermost_while(measure_rows(trace, extents))
  _assert_mutant_linear_scaling(clean_outer, mutant_outer, "emp_chains")
  with pytest.raises(AssertionError, match="work ratio"):
    assert_work_at_most_linear([mutant_outer])


# --------------------------------------------------------------------------------------
# DifferentiableTRW & prod_pow_messages_axis0_tiled
# --------------------------------------------------------------------------------------


def test_trw_scan_work_is_independent_of_trw_iters() -> None:
  extents = (5, 10, 20)
  rows = measure_rows(_trace_trw_iters, extents)
  row = _assert_clean_a(rows, extents)
  assert row.primitive == "scan"


def test_trw_scan_iters_fold_must_fire(monkeypatch: pytest.MonkeyPatch) -> None:
  extents = (5, 10, 20)
  clean_row = pick_trips_scaling(measure_rows(_trace_trw_iters, extents), expected_trips=extents)
  fold_box = {"n": 0}
  _SENTINEL["trw_iters"] = 0
  monkeypatch.setattr(
    trw_mod.jax.lax,
    "scan",
    _fold_scan_body(
      trw_mod.jax.lax.scan,
      fold_box,
      "trw_iters",
      only_when_length=lambda t: t in extents,
    ),
  )

  def trace(iters: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = iters
    return _trace_trw_iters(iters)

  mutant_row = pick_trips_scaling(measure_rows(trace, extents), expected_trips=extents)
  _assert_mutant_a(clean_row, mutant_row, "trw_iters")


def test_trw_flashmd_tiled_scan_work_is_at_most_linear_in_n() -> None:
  extents = (16, 32, 64)
  expected_trips = (4, 8, 16)
  rows = measure_rows(_trace_flashmd, extents)
  row = pick_trips_scaling(rows, expected_trips=expected_trips)
  assert row.primitive == "scan"
  _assert_clean_linear_scaling(row, expected_trips)


def test_trw_flashmd_n_fold_must_fire(monkeypatch: pytest.MonkeyPatch) -> None:
  extents = (16, 32, 64)
  expected_trips = (4, 8, 16)
  clean_row = pick_trips_scaling(
    measure_rows(_trace_flashmd, extents), expected_trips=expected_trips
  )
  fold_box = {"n": 0}
  _SENTINEL["flashmd_n"] = 0
  real_slice = flashmd_mod.jax.lax.dynamic_slice_in_dim

  def bad(operand: jax.Array, start_index: Any, slice_size: int, axis: int = 0) -> jax.Array:
    _SENTINEL["flashmd_n"] += 1
    folded = fold_over(
      lambda op, idx: real_slice(op, idx, slice_size, axis=axis),
      fold_box["n"],
      arg_index=0,
    )
    return folded(operand, start_index)

  monkeypatch.setattr(flashmd_mod.jax.lax, "dynamic_slice_in_dim", bad)

  def trace(n: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = n
    return _trace_flashmd(n)

  mutant_row = pick_trips_scaling(measure_rows(trace, extents), expected_trips=expected_trips)
  _assert_mutant_linear_scaling(clean_row, mutant_row, "flashmd_n")
