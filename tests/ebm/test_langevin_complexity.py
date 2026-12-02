"""Langevin equilibration and annealing schedule loop complexity guards (debt #3622).

Guards ``run_langevin_equilibration`` (``aminx.ebm.langevin``) and
``run_annealing_schedule`` (``aminx.ebm.langevin_schedule``) using
``tests.helpers.loop_scaling``. Work is a deterministic jaxpr proxy, not wall
time.

1. Step-count scaling (``n_steps`` in ``run_langevin_equilibration`` and
   ``n_steps_per_level`` in ``run_annealing_schedule``, both plain and
   Metropolis-Hastings): per-iteration work must be independent of step count
   (criterion A, < ``A_THRESHOLD`` = 1.5). Whole-body fold mutants re-run the
   step over ``n_steps`` perturbed copies and clear ``A_MUTANT_MIN`` (>= 1.7).
2. Schedule-level scaling (``n_levels`` in ``run_annealing_schedule`` for 1, 2,
   and 3 pre-loaded checkpoints via ``cond``/``switch``): outer ``scan`` trips
   scale as ``n_levels`` with extent-independent body work (criterion A), and
   a fold mutant over ``n_levels`` clears ``A_MUTANT_MIN``.
3. Residue-length scaling (``N`` in ``run_langevin_equilibration``): on a
   linear-in-``N`` model, per-iteration work stays under ``B_THRESHOLD`` (3.0)
   with fold mutant > ``B_MUTANT_MIN`` (3.5). On ``ProteinEBMModel`` (whose
   all-to-all pairformer is intrinsically O(N^2)), per-iteration work stays
   below 4.5 vs > 6.0 under a whole-body fold over ``N``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aminx.ebm.langevin as langevin_mod
import aminx.ebm.langevin_schedule as schedule_mod
from aminx.ebm.langevin import run_langevin_equilibration
from aminx.ebm.langevin_schedule import run_annealing_schedule
from aminx.ebm.model import ProteinEBMModel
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
  "langevin_plain_steps": 0,
  "langevin_mh_steps": 0,
  "langevin_linear_n": 0,
  "langevin_ebm_n": 0,
  "schedule_levels": 0,
  "schedule_inner_steps": 0,
}

_EXTENTS_STEPS = (4, 8, 16)
_EXTENTS_N = (16, 32, 64)
_FIXED_N = 16
_DT = 1e-3


def _make_small_ebm(seed: int) -> ProteinEBMModel:
  return ProteinEBMModel(
    token_s=16,
    token_z=8,
    dim_fourier=12,
    conditioning_transition_layers=1,
    transformer_depth=2,
    transformer_heads=2,
    key=jax.random.PRNGKey(seed),
  )


_MODELS = (
  _make_small_ebm(0),
  _make_small_ebm(1),
  _make_small_ebm(2),
)


class _ToyLinearModel(eqx.Module):
  """Linear-in-N toy scoring model for testing Criterion B without O(N^2) pairformer."""

  scale: jax.Array

  def energy(
    self, coords: jax.Array, aatype: jax.Array, t: jax.Array, mask: jax.Array
  ) -> jax.Array:
    del aatype, t
    return self.scale * jnp.sum((coords * mask[:, None]) ** 2)

  def aux_score(
    self, coords: jax.Array, aatype: jax.Array, t: jax.Array, mask: jax.Array
  ) -> jax.Array:
    del aatype, t
    return -self.scale * coords * mask[:, None]


def _ebm_inputs(length: int) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  coords = jnp.zeros((length, 3), dtype=jnp.float32)
  aatype = jnp.zeros((length,), dtype=jnp.int32)
  t = jnp.asarray(0.2, dtype=jnp.float32)
  mask = jnp.ones((length,), dtype=jnp.bool_)
  key = jax.random.PRNGKey(7)
  return coords, aatype, t, mask, key


def _trace_equilibration(
  *,
  length: int,
  n_steps: int,
  use_metropolis: bool,
  model: Any | None = None,
) -> tuple[Callable[..., Any], tuple[Any, ...]]:
  target_model = _MODELS[0] if model is None else model
  coords, aatype, t, mask, key = _ebm_inputs(length)

  def fn(
    coords_arr: jax.Array,
    aatype_arr: jax.Array,
    t_arr: jax.Array,
    mask_arr: jax.Array,
    key_arr: jax.Array,
  ) -> jax.Array:
    return run_langevin_equilibration(
      target_model,
      coords_arr,
      aatype_arr,
      t_arr,
      mask_arr,
      n_steps,
      _DT,
      key_arr,
      use_metropolis=use_metropolis,
    )

  return fn, (coords, aatype, t, mask, key)


def _trace_schedule(
  *,
  n_models: int,
  n_levels: int,
  n_steps_per_level: int | jax.Array,
  length: int = _FIXED_N,
) -> tuple[Callable[..., Any], tuple[Any, ...]]:
  models = _MODELS[:n_models]
  thresholds = tuple(0.1 * (i + 1) for i in range(n_models - 1))
  coords, aatype, _t, mask, key = _ebm_inputs(length)
  noise_schedule = jnp.linspace(0.5, 0.05, n_levels, dtype=jnp.float32)

  def fn(
    coords_arr: jax.Array,
    aatype_arr: jax.Array,
    mask_arr: jax.Array,
    sched_arr: jax.Array,
    steps_arg: Any,
    key_arr: jax.Array,
  ) -> jax.Array:
    return run_annealing_schedule(
      models,
      thresholds,
      coords_arr,
      aatype_arr,
      mask_arr,
      sched_arr,
      steps_arg if isinstance(n_steps_per_level, jax.Array) else int(n_steps_per_level),
      _DT,
      key_arr,
    )

  steps_input = (
    n_steps_per_level
    if isinstance(n_steps_per_level, jax.Array)
    else jnp.asarray(n_steps_per_level, dtype=jnp.int32)
  )
  return fn, (coords, aatype, mask, noise_schedule, steps_input, key)


def _while_bound_atom(while_eqn: Any) -> Any:
  """Return the ``while`` invar compared against ``step`` in ``cond_jaxpr`` (``step < bound``)."""
  cond_jaxpr = while_eqn.params["cond_jaxpr"]
  for eqn in cond_jaxpr.jaxpr.eqns:
    if eqn.primitive.name == "lt":
      bound_var = eqn.invars[1]
      cond_idx = cond_jaxpr.jaxpr.invars.index(bound_var)
      return while_eqn.invars[cond_idx]
  msg = f"while cond_jaxpr has no lt bound equation: {cond_jaxpr.jaxpr.eqns}"
  raise LookupError(msg)


def _trace_scalar_source(closed: Any, target: Any, runtime_args: tuple[Any, ...]) -> list[int]:
  """Resolve a top-level jaxpr Var/Literal back to concrete integer step counts."""
  if hasattr(target, "val"):
    return [int(target.val)]
  env: dict[Any, Any] = {v: arg for v, arg in zip(closed.jaxpr.invars, runtime_args, strict=True)}
  for v, const in zip(closed.jaxpr.constvars, closed.consts, strict=True):
    env[v] = const
  for eqn in closed.jaxpr.eqns:
    if len(eqn.outvars) == 1 and eqn.outvars[0] == target:
      invar = eqn.invars[0]
      if hasattr(invar, "val"):
        return [int(invar.val)]
      if invar in env:
        return [int(x) for x in np.asarray(env[invar]).reshape(-1)]
      return _trace_scalar_source(closed, invar, runtime_args)
  if target in env:
    return [int(x) for x in np.asarray(env[target]).reshape(-1)]
  msg = f"could not resolve while bound {target!r} from top-level jaxpr"
  raise LookupError(msg)


def _recover_equilibration_steps(fn: Callable[..., Any], args: tuple[Any, ...]) -> int:
  """Recover the ``while_loop`` upper bound from ``run_langevin_equilibration``'s jaxpr."""
  closed = jax.make_jaxpr(fn)(*args)
  for eqn in closed.jaxpr.eqns:
    if eqn.primitive.name == "while":
      bound = _while_bound_atom(eqn)
      vals = _trace_scalar_source(closed, bound, args)
      assert len(vals) == 1
      return vals[0]
  msg = "no while_loop found in run_langevin_equilibration jaxpr"
  raise LookupError(msg)


def _collect_while_equations(jaxpr: Any) -> list[Any]:
  found: list[Any] = []
  for eqn in jaxpr.eqns:
    if eqn.primitive.name == "while":
      found.append(eqn)
    if eqn.primitive.name == "cond":
      for br in eqn.params["branches"]:
        found.extend(_collect_while_equations(br.jaxpr))
  return found


def _recover_schedule_inner_steps(fn: Callable[..., Any], args: tuple[Any, ...]) -> list[int]:
  """Recover per-level inner ``while_loop`` step bounds carried into outer ``scan``."""
  closed = jax.make_jaxpr(fn)(*args)
  for eqn in closed.jaxpr.eqns:
    if eqn.primitive.name == "scan":
      scan_jaxpr = eqn.params["jaxpr"].jaxpr
      scan_invar_to_top = dict(
        zip(scan_jaxpr.constvars + scan_jaxpr.invars, eqn.invars, strict=True)
      )
      whiles = _collect_while_equations(scan_jaxpr)
      assert whiles, "expected at least one inner while_loop inside annealing scan"
      bounds = {_while_bound_atom(w) for w in whiles}
      assert len(bounds) == 1, f"inner while bounds diverged across branches: {bounds}"
      scan_bound = next(iter(bounds))
      if scan_bound in scan_invar_to_top:
        vals = _trace_scalar_source(closed, scan_invar_to_top[scan_bound], args)
        if len(vals) == 1:
          return vals * int(eqn.params["length"])
        return vals
  msg = "no annealing scan with inner while_loop step bound found"
  raise LookupError(msg)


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


# --------------------------------------------------------------------------------------
# run_langevin_equilibration: step-count scaling (Criterion A) & length scaling
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("use_metropolis", [False, True])
def test_langevin_equilibration_work_is_independent_of_n_steps(use_metropolis: bool) -> None:
  recovered_steps = [
    _recover_equilibration_steps(
      *_trace_equilibration(length=_FIXED_N, n_steps=s, use_metropolis=use_metropolis)
    )
    for s in _EXTENTS_STEPS
  ]
  assert recovered_steps == list(_EXTENTS_STEPS)
  rows = measure_rows(
    lambda s: _trace_equilibration(length=_FIXED_N, n_steps=s, use_metropolis=use_metropolis),
    _EXTENTS_STEPS,
  )
  row = pick_outermost_while(rows)
  assert row.primitive == "while"
  assert_work_independent(rows)
  assert max(work_ratios(row)) < A_THRESHOLD


@pytest.mark.parametrize("use_metropolis", [False, True])
def test_langevin_equilibration_n_steps_fold_must_fire(
  monkeypatch: pytest.MonkeyPatch,
  use_metropolis: bool,
) -> None:
  sentinel_key = "langevin_mh_steps" if use_metropolis else "langevin_plain_steps"
  attr_name = "metropolis_hastings_step" if use_metropolis else "langevin_step"
  clean = measure_rows(
    lambda s: _trace_equilibration(length=_FIXED_N, n_steps=s, use_metropolis=use_metropolis),
    _EXTENTS_STEPS,
  )
  recovered_steps: dict[int, int] = {}
  for s in _EXTENTS_STEPS:
    recovered = _recover_equilibration_steps(
      *_trace_equilibration(length=_FIXED_N, n_steps=s, use_metropolis=use_metropolis)
    )
    assert recovered == s
    recovered_steps[s] = recovered
  fold_box = {"n": 0}
  _SENTINEL[sentinel_key] = 0
  real = getattr(langevin_mod, attr_name)

  def bad(*args: Any, **kwargs: Any) -> Any:
    _SENTINEL[sentinel_key] += 1
    folded = fold_over(lambda *a: real(*a, **kwargs), fold_box["n"], arg_index=1)
    return folded(*args)

  monkeypatch.setattr(langevin_mod, attr_name, bad)

  def trace(n_steps: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = recovered_steps[n_steps]
    return _trace_equilibration(length=_FIXED_N, n_steps=n_steps, use_metropolis=use_metropolis)

  mutant = measure_rows(trace, _EXTENTS_STEPS)
  _assert_mutant_a(
    pick_outermost_while(clean),
    pick_outermost_while(mutant),
    mutant,
    sentinel_key,
  )


def test_langevin_equilibration_linear_model_work_is_at_most_linear_in_n() -> None:
  toy = _ToyLinearModel(scale=jnp.asarray(1.0, dtype=jnp.float32))
  rows = measure_rows(
    lambda n: _trace_equilibration(length=n, n_steps=4, use_metropolis=False, model=toy),
    _EXTENTS_N,
  )
  row = pick_outermost_while(rows)
  assert_work_at_most_linear([row])
  assert max(work_ratios(row)) < B_THRESHOLD


def test_langevin_equilibration_linear_model_n_fold_must_fire(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  toy = _ToyLinearModel(scale=jnp.asarray(1.0, dtype=jnp.float32))
  clean = measure_rows(
    lambda n: _trace_equilibration(length=n, n_steps=4, use_metropolis=False, model=toy),
    _EXTENTS_N,
  )
  fold_box = {"n": 0}
  _SENTINEL["langevin_linear_n"] = 0
  real = langevin_mod.langevin_step

  def bad(*args: Any, **kwargs: Any) -> Any:
    _SENTINEL["langevin_linear_n"] += 1
    folded = fold_over(lambda *a: real(*a, **kwargs), fold_box["n"], arg_index=1)
    return folded(*args)

  monkeypatch.setattr(langevin_mod, "langevin_step", bad)

  def trace(n: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = n
    return _trace_equilibration(length=n, n_steps=4, use_metropolis=False, model=toy)

  mutant = measure_rows(trace, _EXTENTS_N)
  assert _SENTINEL["langevin_linear_n"] > 0
  clean_row = pick_outermost_while(clean)
  mutant_row = pick_outermost_while(mutant)
  assert max(work_ratios(clean_row)) < B_THRESHOLD
  assert min(work_ratios(mutant_row)) > B_MUTANT_MIN
  with pytest.raises(AssertionError, match="work ratio"):
    assert_work_at_most_linear([mutant_row])


def test_langevin_equilibration_ebm_pairformer_scales_subcubic_in_n(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """ProteinEBMModel pairformer is O(N^2) per step (< 4.5); whole-body N-fold jumps > 5.0."""
  clean = measure_rows(
    lambda n: _trace_equilibration(length=n, n_steps=4, use_metropolis=False),
    _EXTENTS_N,
  )
  clean_row = pick_outermost_while(clean)
  assert max(work_ratios(clean_row)) < 4.5

  fold_box = {"n": 0}
  _SENTINEL["langevin_ebm_n"] = 0
  real = langevin_mod.langevin_step

  def bad(*args: Any, **kwargs: Any) -> Any:
    _SENTINEL["langevin_ebm_n"] += 1
    folded = fold_over(lambda *a: real(*a, **kwargs), fold_box["n"], arg_index=1)
    return folded(*args)

  monkeypatch.setattr(langevin_mod, "langevin_step", bad)

  def trace(n: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = n
    return _trace_equilibration(length=n, n_steps=4, use_metropolis=False)

  mutant = measure_rows(trace, _EXTENTS_N)
  assert _SENTINEL["langevin_ebm_n"] > 0
  mutant_row = pick_outermost_while(mutant)
  assert min(work_ratios(mutant_row)) > 5.0
  assert min(work_ratios(mutant_row)) > max(work_ratios(clean_row))


# --------------------------------------------------------------------------------------
# run_annealing_schedule: outer n_levels & inner n_steps_per_level (Criterion A)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("n_models", [1, 2, 3])
def test_annealing_schedule_work_is_independent_of_n_levels(n_models: int) -> None:
  rows = measure_rows(
    lambda lvl: _trace_schedule(n_models=n_models, n_levels=lvl, n_steps_per_level=4),
    _EXTENTS_STEPS,
  )
  outer = pick_trips_scaling(rows, expected_trips=_EXTENTS_STEPS)
  assert outer.primitive == "scan"
  assert outer.trips == list(_EXTENTS_STEPS)
  assert_work_independent(rows)
  assert max(work_ratios(outer)) < A_THRESHOLD


def test_annealing_schedule_n_levels_fold_must_fire(monkeypatch: pytest.MonkeyPatch) -> None:
  clean = measure_rows(
    lambda lvl: _trace_schedule(n_models=2, n_levels=lvl, n_steps_per_level=4),
    _EXTENTS_STEPS,
  )
  fold_box = {"n": 0}
  _SENTINEL["schedule_levels"] = 0
  real = schedule_mod.run_langevin_equilibration

  def bad(*args: Any, **kwargs: Any) -> Any:
    _SENTINEL["schedule_levels"] += 1
    folded = fold_over(lambda *a: real(*a, **kwargs), fold_box["n"], arg_index=1)
    return folded(*args)

  monkeypatch.setattr(schedule_mod, "run_langevin_equilibration", bad)

  def trace(lvl: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = lvl
    return _trace_schedule(n_models=2, n_levels=lvl, n_steps_per_level=4)

  mutant = measure_rows(trace, _EXTENTS_STEPS)
  _assert_mutant_a(
    pick_trips_scaling(clean, expected_trips=_EXTENTS_STEPS),
    pick_trips_scaling(mutant, expected_trips=_EXTENTS_STEPS),
    mutant,
    "schedule_levels",
  )


@pytest.mark.parametrize("ramped", [False, True])
def test_annealing_schedule_work_is_independent_of_n_steps_per_level(ramped: bool) -> None:
  def trace(steps: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    arg: int | jax.Array = (
      jnp.array([steps, steps + 1, max(1, steps - 1)], dtype=jnp.int32) if ramped else steps
    )
    fn, args = _trace_schedule(n_models=2, n_levels=3, n_steps_per_level=arg)
    expected = [steps, steps + 1, max(1, steps - 1)] if ramped else [steps, steps, steps]
    assert _recover_schedule_inner_steps(fn, args) == expected
    return fn, args

  rows = measure_rows(trace, _EXTENTS_STEPS)
  outer = pick_fixed_scan_largest(rows, expected_trips=(3, 3, 3))
  assert outer.primitive == "scan"
  assert max(work_ratios(outer)) < A_THRESHOLD
  assert_work_independent(rows, only_trips_scaling=False)


def test_annealing_schedule_inner_n_steps_fold_must_fire(monkeypatch: pytest.MonkeyPatch) -> None:
  clean = measure_rows(
    lambda s: _trace_schedule(n_models=2, n_levels=3, n_steps_per_level=s),
    _EXTENTS_STEPS,
  )
  recovered_steps: dict[int, int] = {}
  for s in _EXTENTS_STEPS:
    recovered = _recover_schedule_inner_steps(
      *_trace_schedule(n_models=2, n_levels=3, n_steps_per_level=s)
    )
    assert recovered == [s, s, s]
    recovered_steps[s] = recovered[0]
  fold_box = {"n": 0}
  _SENTINEL["schedule_inner_steps"] = 0
  real = langevin_mod.langevin_step

  def bad(*args: Any, **kwargs: Any) -> Any:
    _SENTINEL["schedule_inner_steps"] += 1
    folded = fold_over(lambda *a: real(*a, **kwargs), fold_box["n"], arg_index=1)
    return folded(*args)

  monkeypatch.setattr(langevin_mod, "langevin_step", bad)

  def trace(steps: int) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    fold_box["n"] = recovered_steps[steps]
    return _trace_schedule(n_models=2, n_levels=3, n_steps_per_level=steps)

  mutant = measure_rows(trace, _EXTENTS_STEPS)
  assert _SENTINEL["schedule_inner_steps"] > 0
  clean_outer = pick_fixed_scan_largest(clean, expected_trips=(3, 3, 3))
  mutant_outer = pick_fixed_scan_largest(mutant, expected_trips=(3, 3, 3))
  assert max(work_ratios(clean_outer)) < A_THRESHOLD
  assert min(work_ratios(mutant_outer)) >= A_MUTANT_MIN
  with pytest.raises(AssertionError, match="work ratio"):
    assert_work_independent(mutant, only_trips_scaling=False)
