"""ProtonPottsMPNN loop complexity guards (debt #3621).

Guards the four loop hot paths in ``aminx.families.protonpotts_mpnn`` using
``tests.helpers.loop_scaling``. Work is a deterministic jaxpr proxy, not wall
time.

1. ``ProtonPottsARDecode`` (``decode.py``): incremental AR ``scan`` over ``L``
   positions. Per-iteration work is independent of ``L`` (criterion A); folding
   ``update_row`` over ``L`` clears ``A_MUTANT_MIN`` (>= 1.7).
2. ``ph_methods._gibbs_sweep`` (``ph_methods.py``): ``scan`` over ``N_free``
   free positions. Over ``N_free`` (with ``L`` fixed), per-iteration work is
   independent of ``N_free`` (criterion A). Over ``L`` (with ``N_free`` fixed),
   ``candidate_energies_at``'s incoming-edge matmul makes per-iteration work at
   most linear in ``L`` (criterion B, < 3.0). Mutants swap ``_GIBBS_ROWS`` to
   fold over the swept axis.
3. ``ph_descent.block_descent`` (``ph_descent.py``): outer ``while_loop`` +
   inner ``scan`` over ``N_design`` blocks. Over ``N_design`` (with ``L``
   fixed), inner ``scan`` per-iteration work is independent of ``N_design``
   (criterion A). Over ``L`` (with ``N_design`` fixed), ``block_objective``
   contracts over ``E = L*(K-1)`` so inner ``scan`` and outer ``while`` stay
   at most linear (criterion B, < ``B_THRESHOLD``); folding ``block_objective``
   over the swept axis clears ``B_MUTANT_MIN``.
4. ``ph_greedy.greedy_energy_block`` (``ph_greedy.py``): ``while_loop`` whose
   body evaluates ``candidate_energies_at`` across ``N_design`` positions. With
   either ``L`` fixed and ``N_design`` swept, or ``N_design`` fixed and ``L``
   swept, per-iteration work is at most linear (criterion B, < 3.0); folding
   ``_greedy_step`` clears ``B_MUTANT_MIN`` (> 3.5).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aminx.families.protonpotts_mpnn.decode as pp_decode
import aminx.families.protonpotts_mpnn.ph_descent as ph_descent
import aminx.families.protonpotts_mpnn.ph_greedy as ph_greedy
import aminx.families.protonpotts_mpnn.ph_methods as ph_methods
from aminx.families.potts_mpnn.model import PottsMPNN
from aminx.families.protonpotts_mpnn.decode import ProtonPottsARDecode
from aminx.families.protonpotts_mpnn.ph_config import PHDesignConfig
from aminx.families.protonpotts_mpnn.ph_descent import block_descent, rep_class_mask
from aminx.families.protonpotts_mpnn.ph_greedy import greedy_energy_block
from aminx.families.protonpotts_mpnn.ph_plan import block_table, valid_token_mask
from aminx.families.protonpotts_mpnn.vocab import PROTONPOTTS_V6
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

_V = PROTONPOTTS_V6.size
_K = 5

_MPNN = PottsMPNN(key=jax.random.PRNGKey(0), alphabet=PROTONPOTTS_V6)
_DECODER = ProtonPottsARDecode(
  layers=_MPNN.mpnn.decoder.layers,
  w_s_embed=_MPNN.mpnn.w_s_embed,
  w_out=_MPNN.mpnn.w_out,
)
_H = _MPNN.mpnn.w_out.in_features

_SENTINEL = {
  "ar_decode": 0,
  "gibbs_nfree": 0,
  "gibbs_l": 0,
  "descent_ndesign": 0,
  "descent_l": 0,
  "greedy_l": 0,
  "greedy_ndesign": 0,
}


def _cyclic_e_idx(length: int, k_slots: int = _K) -> np.ndarray:
  e_idx = np.zeros((length, k_slots), dtype=np.int32)
  for i in range(length):
    e_idx[i] = [(i + k) % length for k in range(k_slots)]
  return e_idx


def _trace_ar_decode(length: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
  h_v = jnp.zeros((length, _H), dtype=jnp.float32)
  h_e = jnp.zeros((length, 8, _H), dtype=jnp.float32)
  e_idx = jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32), (length, 8))
  present = jnp.ones((length,), dtype=jnp.float32)
  pad_valid = jnp.ones((length,), dtype=jnp.bool_)
  s_true = jnp.zeros((length,), dtype=jnp.int32)
  designed = jnp.ones((length,), dtype=jnp.bool_)
  temp = jnp.ones((length,), dtype=jnp.float32)
  bias = jnp.zeros((length, _V), dtype=jnp.float32)
  uniforms = jnp.full((length,), 0.5, dtype=jnp.float32)
  order = jnp.arange(length, dtype=jnp.int32)

  def fn(
    hv: jax.Array,
    he: jax.Array,
    ei: jax.Array,
    p: jax.Array,
    pv: jax.Array,
    st: jax.Array,
    d: jax.Array,
    t: jax.Array,
    b: jax.Array,
    u: jax.Array,
    o: jax.Array,
  ) -> Any:
    return _DECODER(hv, he, ei, p, pv, st, d, t, b, u, decoding_order=o)

  return fn, (h_v, h_e, e_idx, present, pad_valid, s_true, designed, temp, bias, uniforms, order)


def _trace_gibbs(length: int, n_free: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
  table = jnp.zeros((length, _K, _V, _V), dtype=jnp.float32)
  e_idx = jnp.asarray(_cyclic_e_idx(length), dtype=jnp.int32)
  seq = jnp.zeros((length,), dtype=jnp.int32)
  positions = jnp.arange(n_free, dtype=jnp.int32)
  valid = jnp.ones((_V,), dtype=jnp.bool_)
  uniforms = jnp.full((n_free,), 0.5, dtype=jnp.float32)
  forced = jnp.zeros((n_free,), dtype=jnp.int32)
  cdf_order = jnp.arange(_V, dtype=jnp.int32)
  rows_fn = ph_methods._GIBBS_ROWS

  def fn(
    t: jax.Array,
    ei: jax.Array,
    s: jax.Array,
    p: jax.Array,
    v: jax.Array,
    u: jax.Array,
    f: jax.Array,
    c: jax.Array,
  ) -> Any:
    return ph_methods._gibbs_sweep(t, ei, s, p, v, 1.0, u, f, c, False, rows_fn)

  return fn, (table, e_idx, seq, positions, valid, uniforms, forced, cdf_order)


def _trace_descent(length: int, n_design: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
  table = jnp.zeros((length, _K, _V, _V), dtype=jnp.float32)
  e_idx_np = _cyclic_e_idx(length)
  designable = np.arange(n_design, dtype=np.int64)
  cfg = PHDesignConfig(binder_chain="A", block_size=2, temperature=0.0, block_max_rounds=5)
  blocks, block_valid = block_table(e_idx_np, designable, 2)
  valid = jnp.asarray(valid_token_mask(cfg.forbidden_tokens))
  rep_mask = jnp.asarray(rep_class_mask(cfg.repetitive_window_parents))
  seq = jnp.zeros((length,), dtype=jnp.int32)
  pin_pos = jnp.array([0], dtype=jnp.int32)
  pin_prot = jnp.array([0], dtype=jnp.int32)
  pin_dep = jnp.array([[1]], dtype=jnp.int32)
  pin_dep_valid = jnp.array([[True]], dtype=jnp.bool_)
  residue = jnp.arange(length, dtype=jnp.int32) + 1
  uniforms = jnp.zeros((1,), dtype=jnp.float32)

  def fn(
    t: jax.Array,
    ei: jax.Array,
    s: jax.Array,
    pd_arr: jax.Array,
    b: jax.Array,
    bv: jax.Array,
    pp: jax.Array,
    ppr: jax.Array,
    pd: jax.Array,
    pdv: jax.Array,
    v: jax.Array,
    rm: jax.Array,
    res: jax.Array,
    u: jax.Array,
  ) -> Any:
    return block_descent(
      t, ei, s, pd_arr, b, bv, pp, ppr, pd, pdv, v, rm, res, config=cfg, uniforms=u
    )

  return fn, (
    table,
    jnp.asarray(e_idx_np, dtype=jnp.int32),
    seq,
    jnp.asarray(designable, dtype=jnp.int32),
    jnp.asarray(blocks),
    jnp.asarray(block_valid),
    pin_pos,
    pin_prot,
    pin_dep,
    pin_dep_valid,
    valid,
    rep_mask,
    residue,
    uniforms,
  )


def _trace_greedy(length: int, n_design: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
  table = jnp.zeros((length, _K, _V, _V), dtype=jnp.float32)
  e_idx = jnp.asarray(_cyclic_e_idx(length), dtype=jnp.int32)
  seq = jnp.zeros((length,), dtype=jnp.int32)
  designable = jnp.arange(n_design, dtype=jnp.int32)
  cfg = PHDesignConfig(binder_chain="A", block_size=2, temperature=0.0, cv_max=5)
  valid = jnp.asarray(valid_token_mask(cfg.forbidden_tokens))
  rep_mask = jnp.asarray(rep_class_mask(cfg.repetitive_window_parents))
  residue = jnp.arange(length, dtype=jnp.int32) + 1
  uniforms = jnp.zeros((1,), dtype=jnp.float32)

  def fn(
    t: jax.Array,
    ei: jax.Array,
    s: jax.Array,
    d: jax.Array,
    v: jax.Array,
    rm: jax.Array,
    res: jax.Array,
    u: jax.Array,
  ) -> Any:
    return greedy_energy_block(t, ei, s, d, v, rm, res, config=cfg, uniforms=u)

  return fn, (table, e_idx, seq, designable, valid, rep_mask, residue, uniforms)


def _assert_mutant_a(
  clean_row: LoopRow,
  mutant_row: LoopRow,
  mutant_rows: list[LoopRow],
  sentinel_key: str,
) -> None:
  assert _SENTINEL[sentinel_key] > 0
  clean_ratios = work_ratios(clean_row)
  mutant_ratios = work_ratios(mutant_row)
  assert max(clean_ratios) < A_THRESHOLD
  assert min(mutant_ratios) >= A_MUTANT_MIN
  assert min(mutant_ratios) > max(clean_ratios)
  with pytest.raises(AssertionError, match="work ratio"):
    assert_work_independent(mutant_rows)


def _assert_mutant_b(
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
  with pytest.raises(AssertionError, match="work ratio"):
    assert_work_at_most_linear([mutant_row])


# --------------------------------------------------------------------------------------
# ProtonPottsARDecode
# --------------------------------------------------------------------------------------


def test_protonpotts_ar_decode_work_is_independent_of_length() -> None:
  extents = (16, 32, 64)
  rows = measure_rows(_trace_ar_decode, extents)
  row = pick_trips_scaling(rows, expected_trips=extents)
  assert row.primitive == "scan"
  assert_work_independent(rows)
  assert max(work_ratios(row)) < A_THRESHOLD


def test_protonpotts_ar_decode_length_fold_must_fire(monkeypatch: pytest.MonkeyPatch) -> None:
  extents = (16, 32, 64)
  clean = measure_rows(_trace_ar_decode, extents)
  fold_box = {"n": 0}
  _SENTINEL["ar_decode"] = 0
  real = pp_decode.update_row

  def bad(*args: Any, **kwargs: Any) -> Any:
    _SENTINEL["ar_decode"] += 1
    folded = fold_over(lambda *a: real(*a, **kwargs), fold_box["n"], arg_index=1)
    return folded(*args)

  monkeypatch.setattr(pp_decode, "update_row", bad)

  def trace(length: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = length
    return _trace_ar_decode(length)

  mutant = measure_rows(trace, extents)
  _assert_mutant_a(
    pick_trips_scaling(clean, expected_trips=extents),
    pick_trips_scaling(mutant, expected_trips=extents),
    mutant,
    "ar_decode",
  )


# --------------------------------------------------------------------------------------
# ph_methods._gibbs_sweep
# --------------------------------------------------------------------------------------


def test_protonpotts_gibbs_sweep_work_is_independent_of_n_free() -> None:
  extents = (16, 32, 64)
  rows = measure_rows(lambda n_free: _trace_gibbs(64, n_free), extents)
  row = pick_trips_scaling(rows, expected_trips=extents)
  assert row.primitive == "scan"
  assert_work_independent(rows)
  assert max(work_ratios(row)) < A_THRESHOLD


def test_protonpotts_gibbs_sweep_n_free_fold_must_fire(monkeypatch: pytest.MonkeyPatch) -> None:
  extents = (16, 32, 64)
  clean = measure_rows(lambda n_free: _trace_gibbs(64, n_free), extents)
  fold_box = {"n": 0}
  _SENTINEL["gibbs_nfree"] = 0
  real = ph_methods._GIBBS_ROWS

  def bad(*args: Any, **kwargs: Any) -> Any:
    _SENTINEL["gibbs_nfree"] += 1
    folded = fold_over(lambda *a: real(*a, **kwargs), fold_box["n"], arg_index=2)
    return folded(*args)

  monkeypatch.setattr(ph_methods, "_GIBBS_ROWS", bad)

  def trace(n_free: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = n_free
    return _trace_gibbs(64, n_free)

  mutant = measure_rows(trace, extents)
  _assert_mutant_a(
    pick_trips_scaling(clean, expected_trips=extents),
    pick_trips_scaling(mutant, expected_trips=extents),
    mutant,
    "gibbs_nfree",
  )


def test_protonpotts_gibbs_sweep_work_is_at_most_linear_in_length() -> None:
  extents = (32, 64, 128)
  rows = measure_rows(lambda length: _trace_gibbs(length, 8), extents)
  row = pick_fixed_scan_largest(rows, expected_trips=(8, 8, 8))
  assert_work_at_most_linear([row])
  assert max(work_ratios(row)) < B_THRESHOLD


def test_protonpotts_gibbs_sweep_length_fold_must_fire(monkeypatch: pytest.MonkeyPatch) -> None:
  extents = (32, 64, 128)
  clean = measure_rows(lambda length: _trace_gibbs(length, 8), extents)
  fold_box = {"n": 0}
  _SENTINEL["gibbs_l"] = 0
  real = ph_methods._GIBBS_ROWS

  def bad(*args: Any, **kwargs: Any) -> Any:
    _SENTINEL["gibbs_l"] += 1
    folded = fold_over(lambda *a: real(*a, **kwargs), fold_box["n"], arg_index=2)
    return folded(*args)

  monkeypatch.setattr(ph_methods, "_GIBBS_ROWS", bad)

  def trace(length: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = length
    return _trace_gibbs(length, 8)

  mutant = measure_rows(trace, extents)
  _assert_mutant_b(
    pick_fixed_scan_largest(clean, expected_trips=(8, 8, 8)),
    pick_fixed_scan_largest(mutant, expected_trips=(8, 8, 8)),
    "gibbs_l",
  )


# --------------------------------------------------------------------------------------
# ph_descent.block_descent
# --------------------------------------------------------------------------------------


def _pick_inner_scan(rows: list[LoopRow], expected_trips: tuple[int, ...]) -> LoopRow:
  for row in rows:
    if row.primitive == "scan" and row.trips == list(expected_trips):
      return row
  msg = f"no scan with trips {list(expected_trips)} among {rows}"
  raise LookupError(msg)


def test_protonpotts_block_descent_inner_scan_work_is_independent_of_n_design() -> None:
  extents = (16, 32, 64)
  rows = measure_rows(lambda nd: _trace_descent(64, nd), extents)
  inner = _pick_inner_scan(rows, extents)
  assert_work_independent([inner])
  assert max(work_ratios(inner)) < A_THRESHOLD


def test_protonpotts_block_descent_n_design_fold_must_fire(monkeypatch: pytest.MonkeyPatch) -> None:
  extents = (16, 32, 64)
  clean = measure_rows(lambda nd: _trace_descent(64, nd), extents)
  fold_box = {"n": 0}
  _SENTINEL["descent_ndesign"] = 0
  real_scan = ph_descent.lax.scan

  def bad(
    f: Callable[..., Any], init: Any, xs: Any, length: int | None = None, **kwargs: Any
  ) -> Any:
    _SENTINEL["descent_ndesign"] += 1
    folded_f = fold_over(f, fold_box["n"], arg_index=0)
    return real_scan(folded_f, init, xs, length=length, **kwargs)

  monkeypatch.setattr(ph_descent.lax, "scan", bad)

  def trace(nd: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = nd
    return _trace_descent(64, nd)

  mutant = measure_rows(trace, extents)
  clean_inner = _pick_inner_scan(clean, extents)
  mutant_inner = _pick_inner_scan(mutant, extents)
  _assert_mutant_a(clean_inner, mutant_inner, [mutant_inner], "descent_ndesign")


def test_protonpotts_block_descent_scales_within_bounds_over_length() -> None:
  extents = (16, 32, 64)
  rows = measure_rows(lambda length: _trace_descent(length, 8), extents)
  outer = pick_outermost_while(rows)
  inner = _pick_inner_scan(rows, (8, 8, 8))
  assert_work_at_most_linear([inner])
  assert max(work_ratios(inner)) < B_THRESHOLD
  assert_work_at_most_linear([outer])
  assert max(work_ratios(outer)) < B_THRESHOLD


def test_protonpotts_block_descent_length_fold_must_fire(monkeypatch: pytest.MonkeyPatch) -> None:
  extents = (64, 128, 256)
  clean = measure_rows(lambda length: _trace_descent(length, 8), extents)
  fold_box = {"n": 0}
  _SENTINEL["descent_l"] = 0
  real = ph_descent.block_objective

  def bad(*args: Any, **kwargs: Any) -> Any:
    _SENTINEL["descent_l"] += 1
    folded = fold_over(lambda *a: real(*a, **kwargs), fold_box["n"], arg_index=2)
    return folded(*args)

  monkeypatch.setattr(ph_descent, "block_objective", bad)

  def trace(length: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = length
    return _trace_descent(length, 8)

  mutant = measure_rows(trace, extents)
  _assert_mutant_b(
    _pick_inner_scan(clean, (8, 8, 8)),
    _pick_inner_scan(mutant, (8, 8, 8)),
    "descent_l",
  )


# --------------------------------------------------------------------------------------
# ph_greedy.greedy_energy_block
# --------------------------------------------------------------------------------------


def test_protonpotts_greedy_work_is_at_most_linear_over_length() -> None:
  extents = (16, 32, 64)
  rows = measure_rows(lambda length: _trace_greedy(length, 8), extents)
  row = pick_outermost_while(rows)
  assert_work_at_most_linear([row])
  assert max(work_ratios(row)) < B_THRESHOLD


def test_protonpotts_greedy_length_fold_must_fire(monkeypatch: pytest.MonkeyPatch) -> None:
  extents = (256, 512, 1024)
  clean = measure_rows(lambda length: _trace_greedy(length, 8), extents)
  fold_box = {"n": 0}
  _SENTINEL["greedy_l"] = 0
  real = ph_greedy._greedy_step

  def bad(*args: Any, **kwargs: Any) -> Any:
    _SENTINEL["greedy_l"] += 1
    folded = fold_over(lambda *a: real(*a, **kwargs), fold_box["n"], arg_index=0)
    return folded(*args)

  monkeypatch.setattr(ph_greedy, "_greedy_step", bad)

  def trace(length: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = length
    return _trace_greedy(length, 8)

  mutant = measure_rows(trace, extents)
  _assert_mutant_b(
    pick_outermost_while(clean),
    pick_outermost_while(mutant),
    "greedy_l",
  )


def test_protonpotts_greedy_work_is_at_most_linear_over_n_design() -> None:
  extents = (4, 8, 16)
  rows = measure_rows(lambda nd: _trace_greedy(16, nd), extents)
  row = pick_outermost_while(rows)
  assert_work_at_most_linear([row])
  assert max(work_ratios(row)) < B_THRESHOLD


def test_protonpotts_greedy_n_design_fold_must_fire(monkeypatch: pytest.MonkeyPatch) -> None:
  extents = (128, 256, 512)
  clean = measure_rows(lambda nd: _trace_greedy(512, nd), extents)
  fold_box = {"n": 0}
  _SENTINEL["greedy_ndesign"] = 0
  real = ph_greedy._greedy_step

  def bad(*args: Any, **kwargs: Any) -> Any:
    _SENTINEL["greedy_ndesign"] += 1
    folded = fold_over(lambda *a: real(*a, **kwargs), fold_box["n"], arg_index=0)
    return folded(*args)

  monkeypatch.setattr(ph_greedy, "_greedy_step", bad)

  def trace(nd: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = nd
    return _trace_greedy(512, nd)

  mutant = measure_rows(trace, extents)
  _assert_mutant_b(
    pick_outermost_while(clean),
    pick_outermost_while(mutant),
    "greedy_ndesign",
  )
