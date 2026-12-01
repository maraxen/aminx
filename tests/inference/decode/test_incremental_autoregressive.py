"""Incremental AR decode is exactly the full-recompute decode, at O(1) decoder work per wave.

`AutoregressiveDecode(incremental="off")` runs the decoder over all L positions at every wave
and keeps the wave's rows (O(L^2 k) per sequence). The incremental path decodes only the wave's
positions against a per-layer cache (O(L k) per sequence, like the reference's `h_V_stack`).
These tests pin the two to the same tokens and logits on every schedule shape the sampler
supports, check that `"auto"` falls back when the incremental preconditions fail (with a
negative control showing the fallback is load-bearing), and guard the complexity itself: no
matmul inside the wave loop may grow with L.
"""

# ruff: noqa: S101, PLR2004

from __future__ import annotations

import logging
from unittest.mock import patch

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from xtrax.profiling.loop_scaling import extent_scaling_report, loop_bodies
from xtrax.tiling import ChunkedMap, Vmap

from aminx.host.plan import make_inference_plan
from aminx.inference.bundle_builder import build_inference_bundle, with_decoding_order
from aminx.inference.decode.autoregressive import (
  AutoregressiveDecode,
  _is_identity_state_position_map,
  _max_tie_group_size,
)
from aminx.inference.decode.factory import make_decode_fn
from aminx.inference.decode.mode import AutoregressiveConfig, AutoregressiveMode
from aminx.inference.encode import make_encode_fn
from aminx.inference.logits import make_stage_set
from aminx.inference.sample_autoregressive import decode_sampling, kernel as sample_ar_kernel
from aminx.model.mpnn import Aminx
from aminx.run.specs import SamplingSpecification
from aminx.sampling.multistate_poe import sample_multistate_poe_bead, sample_states_fused
from aminx.types.bundles import WaveScheduleBundle
from aminx.utils.autoregression import generate_ar_mask

L_DEFAULT = 24
LOGIT_ATOL = 1e-5


@pytest.fixture(scope="module")
def model() -> Aminx:
  m = Aminx(
    node_features=64,
    edge_features=64,
    hidden_features=64,
    num_encoder_layers=2,
    num_decoder_layers=3,
    k_neighbors=8,
    key=jax.random.PRNGKey(0),
  )
  # Amplify the sequence embedding. At random init one neighbour's token moves a row's
  # hidden features by ~4e-3 (the /30 message scale plus LayerNorm), and a second hop --
  # a later row reading a tied row's CACHED layer-1 features -- by ~4e-6, below any sane
  # logit tolerance. Measured: dropping the post-draw cache refresh moved logits by
  # 2.9e-6 at 1x (invisible) but 2.6e-4 at 30x; with the refresh the gap stays 9.5e-7
  # (float noise) at every scale. 30x makes sequence-channel bugs visible at 1e-5.
  m = eqx.tree_at(lambda mm: mm.w_s_embed.weight, m, m.w_s_embed.weight * 30.0)
  return eqx.tree_inference(m, value=True)


def _structure(length: int, n_states: int = 1, seed: int = 1) -> dict[str, jax.Array]:
  """A random-walk backbone (distinct neighbours, no degenerate ties)."""
  key = jax.random.PRNGKey(seed)
  steps = jax.random.normal(key, (n_states, length, 1, 3)) * 2.0
  ca = jnp.cumsum(steps, axis=1)
  offsets = jax.random.normal(jax.random.fold_in(key, 1), (1, 1, 4, 3)) * 0.8
  coords = ca + offsets
  return {
    "coords": coords if n_states > 1 else coords[0],
    "mask": jnp.ones((n_states, length)) if n_states > 1 else jnp.ones((length,)),
    "residue_index": jnp.broadcast_to(jnp.arange(length), (n_states, length))
    if n_states > 1
    else jnp.arange(length),
    "chain_index": jnp.zeros((n_states, length) if n_states > 1 else (length,), dtype=jnp.int32),
  }


def _decode(
  model,
  bundle,
  config,
  *,
  incremental: str,
  inference_only: bool = False,
  max_positions_per_wave: int | None = None,
  seed: int = 3,
  strategy=None,
):
  key = jax.random.PRNGKey(seed)
  k_enc, k_dec = jax.random.split(key)
  enc = make_encode_fn(model, use_rolling_state=False)(bundle, k_enc, config)
  decode_fn = make_decode_fn(
    model=model,
    mode=AutoregressiveMode(),
    strategy=strategy if strategy is not None else Vmap(),
    autoregressive_config=AutoregressiveConfig(
      inference_only=inference_only,
      incremental=incremental,
      max_positions_per_wave=max_positions_per_wave,
    ),
  )
  return eqx.filter_jit(decode_fn)(k_dec, enc, bundle, config, make_stage_set())


def _assert_same(a, b) -> None:
  np.testing.assert_array_equal(np.asarray(a.sequence), np.asarray(b.sequence))
  np.testing.assert_allclose(np.asarray(a.logits), np.asarray(b.logits), atol=LOGIT_ATOL, rtol=0)


def _bundle(length: int = L_DEFAULT, **kw):
  s = _structure(length, n_states=kw.pop("n_states", 1))
  return build_inference_bundle(
    s["coords"], s["mask"], s["residue_index"], s["chain_index"], mode="sample_autoregressive", **kw
  )


def _random_wave(length: int, tie_group_map: jax.Array | None = None, seed: int = 11):
  order = jax.random.permutation(jax.random.PRNGKey(seed), length)
  tie = tie_group_map if tie_group_map is not None else jnp.arange(length)
  return WaveScheduleBundle.from_tie_groups(tie, order)


def _tie_map(length: int) -> jax.Array:
  tie = np.arange(length)
  for a, b in ((0, 5), (5, 9), (2, 17), (11, 12)):  # {0,5,9}, {2,17}, {11,12}
    tie[b] = tie[a]
  return jnp.asarray(tie, dtype=jnp.int32)


@pytest.mark.parametrize("incremental", ["force", "auto"])
def test_default_schedule_matches_full_recompute(model, incremental) -> None:
  bundle, config = _bundle(temperature=0.7)
  _assert_same(
    _decode(model, bundle, config, incremental="off"),
    _decode(model, bundle, config, incremental=incremental),
  )


def test_random_order_matches_full_recompute(model) -> None:
  bundle, config = _bundle(wave=_random_wave(L_DEFAULT), temperature=1.0)
  _assert_same(
    _decode(model, bundle, config, incremental="off"),
    _decode(model, bundle, config, incremental="force"),
  )


def test_tied_groups_match_full_recompute(model) -> None:
  """Same-wave visibility exercises the post-draw cache refresh."""
  tie = _tie_map(L_DEFAULT)
  bundle, config = _bundle(tie_group_map=tie, wave=_random_wave(L_DEFAULT, tie), temperature=1.0)
  full = _decode(model, bundle, config, incremental="off")
  inc = _decode(model, bundle, config, incremental="force")
  _assert_same(full, inc)
  seq = np.asarray(inc.sequence)
  assert seq[0] == seq[5] == seq[9] and seq[2] == seq[17] and seq[11] == seq[12]


def test_fixed_positions_and_bias_match_full_recompute(model) -> None:
  fixed_mask = jnp.zeros((L_DEFAULT,)).at[jnp.array([1, 7, 13])].set(1.0)
  fixed_tokens = (
    jnp.zeros((L_DEFAULT,), dtype=jnp.int32).at[jnp.array([1, 7, 13])].set(jnp.array([4, 9, 15]))
  )
  bias = jax.random.normal(jax.random.PRNGKey(5), (L_DEFAULT, 21))
  bundle, config = _bundle(
    wave=_random_wave(L_DEFAULT),
    fixed_mask=fixed_mask,
    fixed_tokens=fixed_tokens,
    bias=bias,
    temperature=0.5,
  )
  full = _decode(model, bundle, config, incremental="off")
  inc = _decode(model, bundle, config, incremental="force")
  _assert_same(full, inc)
  assert [int(inc.sequence[i]) for i in (1, 7, 13)] == [4, 9, 15]


def test_while_loop_matches_full_recompute(model) -> None:
  bundle, config = _bundle(wave=_random_wave(L_DEFAULT), temperature=1.0)
  _assert_same(
    _decode(model, bundle, config, incremental="off", inference_only=True),
    _decode(model, bundle, config, incremental="force", inference_only=True),
  )


def test_multistate_identity_map_matches_full_recompute(model) -> None:
  bundle, config = _bundle(n_states=2, wave=_random_wave(L_DEFAULT), temperature=1.0)
  _assert_same(
    _decode(model, bundle, config, incremental="off"),
    _decode(model, bundle, config, incremental="auto"),
  )


def test_single_decoder_layer_under_safemap_matches_full_recompute() -> None:
  """A 1-layer decoder has no cached layers; SafeMap (lax.map) must not see a zero-size cache."""
  m = Aminx(
    node_features=32,
    edge_features=32,
    hidden_features=32,
    num_encoder_layers=1,
    num_decoder_layers=1,
    k_neighbors=8,
    key=jax.random.PRNGKey(4),
  )
  m = eqx.tree_inference(
    eqx.tree_at(lambda mm: mm.w_s_embed.weight, m, m.w_s_embed.weight * 30.0), value=True
  )
  bundle, config = _bundle(n_states=2, wave=_random_wave(L_DEFAULT), temperature=1.0)
  _assert_same(
    _decode(m, bundle, config, incremental="off", strategy=ChunkedMap(batch_size=1)),
    _decode(m, bundle, config, incremental="force", strategy=ChunkedMap(batch_size=1)),
  )


def test_auto_falls_back_on_inconsistent_ar_mask(model) -> None:
  """An ar_mask from a different order than the wave breaks the cache's premise.

  `auto` must detect it and reproduce full recompute. The negative control -- `force` on the
  same input differs -- proves the precondition is load-bearing, not vacuous.
  """
  other = jax.random.permutation(jax.random.PRNGKey(99), L_DEFAULT)
  inconsistent = generate_ar_mask(order=other)
  bundle, config = _bundle(wave=_random_wave(L_DEFAULT), ar_mask=inconsistent, temperature=1.0)
  full = _decode(model, bundle, config, incremental="off")
  _assert_same(full, _decode(model, bundle, config, incremental="auto"))
  forced = _decode(model, bundle, config, incremental="force")
  assert not np.allclose(np.asarray(forced.logits), np.asarray(full.logits), atol=LOGIT_ATOL)


# --------------------------------------------------------------------------------------
# Complexity guard: per-wave decoder work must not grow with L
# --------------------------------------------------------------------------------------


GUARD_EXTENT = 32
# A loop whose trip count grows less than this between L and 2L is not a per-position loop.
# jnp.searchsorted's binary-search scan runs about log2 L trips (one more at 2L) and its body
# carries O(L) work, so xtrax flags its per-iteration ratio (~1.97); it is O(L log L) in
# total, not the O(L^2) this guard looks for (xtrax debt #2505).
TRIP_SCALING_RATIO = 1.5


def _decode_scaling(model, incremental: str) -> tuple[list[tuple[object, int | None, int | None]], int]:
  """Per-loop scaling of the decode between L=GUARD_EXTENT and 2L, with trip counts.

  Returns ``(rows, n_length_loops)``: one ``(finding, trips_at_L, trips_at_2L)`` per loop
  body, and how many loops have a trip count that scales with L (a ``while`` has no static
  trip count and counts as scaling).
  """
  decode_fn = make_decode_fn(
    model=model,
    mode=AutoregressiveMode(),
    strategy=Vmap(),
    autoregressive_config=AutoregressiveConfig(incremental=incremental),
  )

  def make_args(length: int):
    bundle, config = _bundle(length=length, wave=_random_wave(length), temperature=1.0)
    enc = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(0), config)
    return (jax.random.PRNGKey(1), enc, bundle, config)

  def fn(key, enc, bundle, config):
    return decode_fn(key, enc, bundle, config, make_stage_set())

  report = extent_scaling_report(fn, make_args, GUARD_EXTENT)
  # The report pairs bodies by structural path but drops trip counts; recover them from
  # the same two traces (findings follow loop_bodies order, outermost first).
  small = loop_bodies(fn, *make_args(GUARD_EXTENT))
  large = loop_bodies(fn, *make_args(2 * GUARD_EXTENT))
  assert [b.path for b in small] == [f.path for f in report.findings]
  rows = [
    (finding, s.trip_count, g.trip_count)
    for finding, s, g in zip(report.findings, small, large, strict=True)
  ]
  n_length_loops = sum(1 for _, s, g in rows if _trips_scale(s, g))
  return rows, n_length_loops


def _trips_scale(small: int | None, large: int | None) -> bool:
  if small is None or large is None:
    return True
  return small > 0 and large / small >= TRIP_SCALING_RATIO


def _quadratic_loops(rows) -> list[str]:
  """Loops whose trip count AND per-iteration work both grow with L (O(L^2) total)."""
  return [
    f"{f.path or '<root>'} {f.primitive} work {f.work_at_extent}->{f.work_at_double_extent} "
    f"(x{f.ratio:.2f}), trips {s}->{g}"
    for f, s, g in rows
    if f.flagged and _trips_scale(s, g)
  ]


def test_incremental_wave_body_work_is_independent_of_length(model) -> None:
  rows, n_length_loops = _decode_scaling(model, "force")
  assert n_length_loops, "no loop whose trip count scales with L -- the guard would be vacuous"
  assert not _quadratic_loops(rows), _quadratic_loops(rows)


def test_full_recompute_wave_body_work_grows_with_length(model) -> None:
  """Negative control: the guard above must be able to see O(L) per-wave work."""
  rows, _ = _decode_scaling(model, "off")
  assert _quadratic_loops(rows), "full recompute was not flagged; the guard cannot fail"


# --------------------------------------------------------------------------------------
# Sampling path: one decoding order per sample, vmapped over sample keys (aminx #272)
# --------------------------------------------------------------------------------------
#
# Production sampling draws a fresh order per sample (`kernel_dispatch._with_sample_order` ->
# `with_decoding_order`) and maps the decode over sample keys. The bundle's wave and ar_mask
# are then batched over samples. Before #272 the `auto` exactness predicate was computed from
# them, so it was batched too; `lax.cond` with a batched predicate lowers to a select that runs
# BOTH bodies, i.e. `auto` always paid the O(L^2 k) full recompute even when the cached path
# was exact. These tests pin the sampling-path shape: `auto` under the sample vmap must keep
# only the incremental body, stay exact, and still fall back when the frame is not the identity.

N_SAMPLE_KEYS = 3


def _sample_vmapped_fn(
  model,
  incremental: str,
  fixed_context: str = "random_order",
  max_positions_per_wave: int | None = None,
):
  """fn(keys, enc, bundle, config): decode once per key, each with its own drawn order."""
  decode_fn = make_decode_fn(
    model=model,
    mode=AutoregressiveMode(),
    strategy=Vmap(),
    autoregressive_config=AutoregressiveConfig(
      incremental=incremental,
      max_positions_per_wave=max_positions_per_wave,
    ),
  )

  def fn(keys, enc, bundle, config):
    def one(k):
      b = with_decoding_order(bundle, k, fixed_context=fixed_context)
      return decode_fn(k, enc, b, config, make_stage_set())

    return jax.vmap(one)(keys)

  return fn


def _sample_vmapped_args(model, length: int, bundle_kw: dict | None = None):
  bundle, config = _bundle(length=length, temperature=1.0, **(bundle_kw or {}))
  enc = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(0), config)
  keys = jax.random.split(jax.random.PRNGKey(7), N_SAMPLE_KEYS)
  return keys, enc, bundle, config


def _run_sample_vmapped(model, incremental: str, fixed_context: str = "random_order", bundle_kw=None):
  fn = _sample_vmapped_fn(model, incremental, fixed_context)
  return eqx.filter_jit(fn)(*_sample_vmapped_args(model, L_DEFAULT, bundle_kw))


def _unconditional_quadratic_loops(rows) -> list[str]:
  """O(L^2) loops that are NOT inside a `lax.cond` branch, i.e. that always execute.

  `auto` keeps the full recompute as a fallback branch, so the O(L^2) body is always present in
  the program; what #272 broke is that it ran unconditionally: a batched predicate lowers the
  cond to a select, which inlines both bodies at the cond's parent. Inside a real cond the
  fallback body sits under a `cond[i]` path component and runs only when the predicate is false.
  """
  return [s for s in _quadratic_loops(rows) if "cond[" not in s.split(" ", 1)[0]]


@pytest.mark.parametrize("fixed_context", ["random_order", "canonical_order"])
def test_auto_under_sample_vmap_keeps_only_the_incremental_body(model, fixed_context) -> None:
  """Regression for #272: under the per-sample order vmap the full recompute must be a real
  fallback branch, never an unconditional (select-inlined) body."""
  fn = _sample_vmapped_fn(model, "auto", fixed_context)
  fixed_mask = jnp.zeros((2 * GUARD_EXTENT,)).at[jnp.array([1, 4])].set(1.0)

  def make_args(length: int):
    kw = {"fixed_mask": fixed_mask[:length], "fixed_tokens": jnp.zeros((length,), dtype=jnp.int32)}
    return _sample_vmapped_args(model, length, kw)

  report = extent_scaling_report(fn, make_args, GUARD_EXTENT)
  small = loop_bodies(fn, *make_args(GUARD_EXTENT))
  large = loop_bodies(fn, *make_args(2 * GUARD_EXTENT))
  rows = [(f, s.trip_count, g.trip_count) for f, s, g in zip(report.findings, small, large, strict=True)]
  assert any(_trips_scale(s, g) for _, s, g in rows), "no length-scaling loop -- guard vacuous"
  assert not _unconditional_quadratic_loops(rows), _unconditional_quadratic_loops(rows)
  assert _quadratic_loops(rows), "the full-recompute fallback branch disappeared"


def test_off_under_sample_vmap_is_flagged(model) -> None:
  """Negative control for the test above: the same harness must see full recompute."""
  fn = _sample_vmapped_fn(model, "off")

  def make_args(length: int):
    return _sample_vmapped_args(model, length)

  report = extent_scaling_report(fn, make_args, GUARD_EXTENT)
  small = loop_bodies(fn, *make_args(GUARD_EXTENT))
  large = loop_bodies(fn, *make_args(2 * GUARD_EXTENT))
  rows = [(f, s.trip_count, g.trip_count) for f, s, g in zip(report.findings, small, large, strict=True)]
  assert _unconditional_quadratic_loops(rows), "unconditional full recompute was not flagged"


@pytest.mark.parametrize("fixed_context", ["random_order", "canonical_order"])
def test_auto_under_sample_vmap_matches_full_recompute(model, fixed_context) -> None:
  fixed_mask = jnp.zeros((L_DEFAULT,)).at[jnp.array([2, 9, 15])].set(1.0)
  fixed_tokens = jnp.zeros((L_DEFAULT,), dtype=jnp.int32).at[jnp.array([2, 9, 15])].set(jnp.array([3, 8, 12]))
  kw = {"fixed_mask": fixed_mask, "fixed_tokens": fixed_tokens}
  _assert_same(
    _run_sample_vmapped(model, "off", fixed_context, kw),
    _run_sample_vmapped(model, "auto", fixed_context, kw),
  )


def test_tied_groups_under_sample_vmap_match_full_recompute(model) -> None:
  """Tie groups larger than the slab must still fall back (or decode exactly) under the vmap."""
  kw = {"tie_group_map": _tie_map(L_DEFAULT)}
  _assert_same(_run_sample_vmapped(model, "off", bundle_kw=kw), _run_sample_vmapped(model, "auto", bundle_kw=kw))


def test_mutual_context_under_sample_vmap_matches_full_recompute(model) -> None:
  """mutual_context's mask is not the wave's: `auto` must keep the full recompute (exact)."""
  fixed_mask = jnp.zeros((L_DEFAULT,)).at[jnp.array([2, 9, 15])].set(1.0)
  kw = {"fixed_mask": fixed_mask, "fixed_tokens": jnp.zeros((L_DEFAULT,), dtype=jnp.int32)}
  full = _run_sample_vmapped(model, "off", "mutual_context", kw)
  _assert_same(full, _run_sample_vmapped(model, "auto", "mutual_context", kw))
  # Negative control: the cached path is NOT exact here, so the fallback is load-bearing.
  forced = _run_sample_vmapped(model, "force", "mutual_context", kw)
  assert not np.allclose(np.asarray(forced.logits), np.asarray(full.logits), atol=LOGIT_ATOL)


def test_non_identity_frame_under_sample_vmap_falls_back(model) -> None:
  """A non-identity state_position_map breaks the cache's premise: `auto` == `off`.

  Negative control: `force` on the same input differs, so the fallback is load-bearing.
  """
  bundle, config = _bundle(n_states=2, temperature=1.0)
  spm = bundle.conditioning.state_position_map
  spm = spm.at[1, L_DEFAULT - 3 :].set(-1)  # state 1 has a gap at the tail (as a mismatched substrate residue)
  bundle = eqx.tree_at(lambda b: b.conditioning.state_position_map, bundle, spm)
  enc = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(0), config)
  keys = jax.random.split(jax.random.PRNGKey(7), N_SAMPLE_KEYS)
  run = lambda inc: eqx.filter_jit(_sample_vmapped_fn(model, inc))(keys, enc, bundle, config)  # noqa: E731
  full = run("off")
  _assert_same(full, run("auto"))
  forced = run("force")
  assert not np.allclose(np.asarray(forced.logits), np.asarray(full.logits), atol=LOGIT_ATOL)


# --------------------------------------------------------------------------------------
# #1982: Tied groups host wiring (max_positions_per_wave) + Option A observability
# --------------------------------------------------------------------------------------

REPO_TESTS_DATA = __file__.rsplit("/tests/", 1)[0] + "/tests/data"


def _scaling_rows(fn, make_args):
  report = extent_scaling_report(fn, make_args, GUARD_EXTENT)
  small = loop_bodies(fn, *make_args(GUARD_EXTENT))
  large = loop_bodies(fn, *make_args(2 * GUARD_EXTENT))
  assert [b.path for b in small] == [f.path for f in report.findings]
  return [
    (f, s.trip_count, g.trip_count)
    for f, s, g in zip(report.findings, small, large, strict=True)
  ]


def test_max_tie_group_size_helper_handles_edge_cases_and_tracers() -> None:
  assert _max_tie_group_size(None) is None
  assert _max_tie_group_size(np.array([], dtype=np.int32)) is None
  assert _max_tie_group_size(np.array([-1, -2], dtype=np.int32)) is None
  assert _max_tie_group_size(np.array([-1, 0, 0, 1, 0], dtype=np.int32)) == 3
  assert _max_tie_group_size(np.arange(12, dtype=np.int32)) == 1
  tie = np.asarray(_tie_map(L_DEFAULT))
  assert _max_tie_group_size(tie) == 3
  # 2D (S, L) follows the state-0 convention rather than multiplying counts by S.
  assert _max_tie_group_size(np.broadcast_to(tie[None, :], (4, L_DEFAULT))) == 3

  # Must never convert or branch on a JAX tracer inside jit.
  seen: list[int | None] = []

  @jax.jit
  def _traced(x):
    seen.append(_max_tie_group_size(x))
    return x

  _traced(jnp.asarray(tie))
  assert seen == [None]


def test_is_identity_state_position_map_helper_handles_tracers() -> None:
  assert _is_identity_state_position_map(None) is None
  ident = jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32)[None, :], (2, 8))
  assert _is_identity_state_position_map(ident) is True
  gapped = ident.at[1, 6:].set(-1)
  assert _is_identity_state_position_map(gapped) is False

  seen: list[bool | None] = []

  @jax.jit
  def _traced(x):
    seen.append(_is_identity_state_position_map(x))
    return x

  _traced(gapped)
  assert seen == [None]


def test_tied_groups_with_decoding_order_and_slab_stay_incremental(model) -> None:
  """Tied groups (sizes 2-3) via with_decoding_order + max_positions_per_wave=3 stay incremental."""
  fn = _sample_vmapped_fn(model, "auto", max_positions_per_wave=3)

  def make_args(length: int):
    return _sample_vmapped_args(model, length, {"tie_group_map": _tie_map(length)})

  rows = _scaling_rows(fn, make_args)
  assert any(_trips_scale(s, g) for _, s, g in rows), "no length-scaling loop -- guard vacuous"
  assert _unconditional_quadratic_loops(rows) == []
  assert _quadratic_loops(rows), "the full-recompute fallback branch disappeared"

  # Predicate + exact parity auto == off.
  keys, enc, bundle, config = _sample_vmapped_args(model, L_DEFAULT, {"tie_group_map": _tie_map(L_DEFAULT)})
  ordered_bundle = with_decoding_order(bundle, keys[0])
  decode_fn = make_decode_fn(
    model=model,
    mode=AutoregressiveMode(),
    strategy=Vmap(),
    autoregressive_config=AutoregressiveConfig(incremental="auto", max_positions_per_wave=3),
  )
  assert isinstance(decode_fn, AutoregressiveDecode)
  assert bool(decode_fn._can_increment(enc, ordered_bundle, config, make_stage_set())) is True

  full = eqx.filter_jit(_sample_vmapped_fn(model, "off"))(keys, enc, bundle, config)
  inc = eqx.filter_jit(fn)(keys, enc, bundle, config)
  _assert_same(full, inc)
  seq = np.asarray(inc.sequence)
  assert np.all(seq[:, 0] == seq[:, 5]) and np.all(seq[:, 5] == seq[:, 9])
  assert np.all(seq[:, 2] == seq[:, 17]) and np.all(seq[:, 11] == seq[:, 12])


def test_tied_groups_with_empty_wave_and_slab_stay_incremental(model) -> None:
  """Tied groups (sizes 2-3) via WaveScheduleBundle.empty() + max_positions_per_wave=3 stay incremental."""
  decode_fn = make_decode_fn(
    model=model,
    mode=AutoregressiveMode(),
    strategy=Vmap(),
    autoregressive_config=AutoregressiveConfig(incremental="auto", max_positions_per_wave=3),
  )
  assert isinstance(decode_fn, AutoregressiveDecode)

  def make_args(length: int):
    tie = _tie_map(length)
    bundle, config = _bundle(length=length, tie_group_map=tie, temperature=1.0)
    assert not bundle.wave.mask_consistent
    assert bundle.wave.group_positions.shape == (length, 1, 1)
    enc = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(0), config)
    return (jax.random.PRNGKey(1), enc, bundle, config)

  def fn(key, enc, bundle, config):
    return decode_fn(key, enc, bundle, config, make_stage_set())

  rows = _scaling_rows(fn, make_args)
  assert any(_trips_scale(s, g) for _, s, g in rows), "no length-scaling loop -- guard vacuous"
  assert _unconditional_quadratic_loops(rows) == []
  assert _quadratic_loops(rows), "the full-recompute fallback branch disappeared"

  bundle, config = _bundle(length=L_DEFAULT, tie_group_map=_tie_map(L_DEFAULT), temperature=1.0)
  enc = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(0), config)
  assert bool(decode_fn._can_increment(enc, bundle, config, make_stage_set())) is True

  full = _decode(model, bundle, config, incremental="off")
  inc = _decode(model, bundle, config, incremental="auto", max_positions_per_wave=3)
  _assert_same(full, inc)
  seq = np.asarray(inc.sequence)
  assert seq[0] == seq[5] == seq[9] and seq[2] == seq[17] and seq[11] == seq[12]


@pytest.mark.parametrize("use_with_decoding_order", [True, False])
def test_tied_groups_without_max_positions_per_wave_trigger_fallback(
  model,
  use_with_decoding_order: bool,
) -> None:
  """Negative control: max_positions_per_wave=None with tie group size >= 2 sets can_increment=False."""
  tie = _tie_map(L_DEFAULT)
  bundle, config = _bundle(length=L_DEFAULT, tie_group_map=tie, temperature=1.0)
  if use_with_decoding_order:
    bundle = with_decoding_order(bundle, jax.random.PRNGKey(17))
  enc = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(0), config)

  decode_unset = make_decode_fn(
    model=model,
    mode=AutoregressiveMode(),
    strategy=Vmap(),
    autoregressive_config=AutoregressiveConfig(incremental="auto", max_positions_per_wave=None),
  )
  decode_too_small = make_decode_fn(
    model=model,
    mode=AutoregressiveMode(),
    strategy=Vmap(),
    autoregressive_config=AutoregressiveConfig(incremental="auto", max_positions_per_wave=2),
  )
  assert isinstance(decode_unset, AutoregressiveDecode)
  assert isinstance(decode_too_small, AutoregressiveDecode)
  assert bool(decode_unset._can_increment(enc, bundle, config, make_stage_set())) is False
  assert bool(decode_too_small._can_increment(enc, bundle, config, make_stage_set())) is False

  # auto falls back and matches off; force with undersized slab truncates ties (proving fallback is load-bearing).
  full = _decode(model, bundle, config, incremental="off")
  for bad_slab in (None, 2):
    auto = _decode(model, bundle, config, incremental="auto", max_positions_per_wave=bad_slab)
    forced = _decode(model, bundle, config, incremental="force", max_positions_per_wave=bad_slab)
    _assert_same(full, auto)
    assert not np.array_equal(np.asarray(forced.sequence), np.asarray(full.sequence))


def test_make_inference_plan_wires_max_positions_per_wave_for_ties(model) -> None:
  """make_inference_plan computes max_tie_group_size on host and keeps tied AR decode incremental."""
  tie_default = np.asarray(_tie_map(L_DEFAULT))
  spec_tied = SamplingSpecification(inputs=["dummy.pdb"], tie_group_map=tie_default)
  plan = make_inference_plan(model, spec_tied, purpose="sample")
  assert isinstance(plan.decode_fn, AutoregressiveDecode)
  assert plan.decode_fn.max_positions_per_wave == 3

  spec_untied = SamplingSpecification(inputs=["dummy.pdb"])
  plan_untied = make_inference_plan(model, spec_untied, purpose="sample")
  assert isinstance(plan_untied.decode_fn, AutoregressiveDecode)
  assert plan_untied.decode_fn.max_positions_per_wave is None

  # Complexity guard through plan.decode_fn under sample vmap with ties (sizes 2-3).
  def fn(keys, enc, bundle, config):
    def one(k):
      b = with_decoding_order(bundle, k)
      return plan.decode_fn(k, enc, b, config, plan.stage_set)

    return jax.vmap(one)(keys)

  def make_args(length: int):
    return _sample_vmapped_args(model, length, {"tie_group_map": _tie_map(length)})

  rows = _scaling_rows(fn, make_args)
  assert any(_trips_scale(s, g) for _, s, g in rows), "no length-scaling loop -- guard vacuous"
  assert _unconditional_quadratic_loops(rows) == []
  assert _quadratic_loops(rows), "the full-recompute fallback branch disappeared"

  # can_increment == True on both with_decoding_order and WaveScheduleBundle.empty() + parity.
  keys, enc, bundle, config = _sample_vmapped_args(model, L_DEFAULT, {"tie_group_map": _tie_map(L_DEFAULT)})
  assert bool(plan.decode_fn._can_increment(enc, bundle, config, plan.stage_set)) is True
  assert (
    bool(plan.decode_fn._can_increment(enc, with_decoding_order(bundle, keys[0]), config, plan.stage_set))
    is True
  )
  full = eqx.filter_jit(_sample_vmapped_fn(model, "off"))(keys, enc, bundle, config)
  planned = eqx.filter_jit(fn)(keys, enc, bundle, config)
  _assert_same(full, planned)


def test_sample_autoregressive_and_sample_states_fused_wire_max_positions_per_wave(model) -> None:
  """sample_autoregressive.{kernel,decode_sampling} and sample_states_fused stay incremental with ties."""
  tie = _tie_map(L_DEFAULT)
  bundle, config = _bundle(length=L_DEFAULT, n_states=1, tie_group_map=tie, temperature=1.0)
  stage_set = make_stage_set()
  key = jax.random.PRNGKey(13)

  # Direct decode_sampling / kernel parity with max_positions_per_wave=3.
  k_enc, k_dec = jax.random.split(key)
  enc = make_encode_fn(model, use_rolling_state=False)(bundle, k_enc, config)
  full_single = make_decode_fn(
    model=model,
    mode=AutoregressiveMode(),
    strategy=Vmap(),
    autoregressive_config=AutoregressiveConfig(incremental="off"),
  )(k_dec, enc, bundle, config, stage_set)
  res_decode = decode_sampling(
    model, k_dec, enc, bundle, config, stage_set, max_positions_per_wave=3
  )
  res_kernel = sample_ar_kernel(
    model, key, bundle, config, stage_set, max_positions_per_wave=3
  )
  _assert_same(full_single, res_decode)
  _assert_same(full_single, res_kernel)

  # Complexity guard via sample_autoregressive.decode_sampling with ties under sample vmap.
  def fn_decode_sampling(keys, enc_in, bundle_in, config_in):
    def one(k):
      b = with_decoding_order(bundle_in, k)
      return decode_sampling(model, k, enc_in, b, config_in, stage_set, max_positions_per_wave=3)

    return jax.vmap(one)(keys)

  rows = _scaling_rows(
    fn_decode_sampling,
    lambda length: _sample_vmapped_args(model, length, {"tie_group_map": _tie_map(length)}),
  )
  assert any(_trips_scale(s, g) for _, s, g in rows), "no length-scaling loop -- guard vacuous"
  assert _unconditional_quadratic_loops(rows) == []
  assert _quadratic_loops(rows), "the full-recompute fallback branch disappeared"

  # Complexity guard & parity through sample_states_fused (max_positions_per_wave=3).
  def fn_fused(prng_key, bundle_in, config_in):
    return sample_states_fused(
      model,
      bundle_in,
      config_in,
      stage_set,
      prng_key,
      n_samples=N_SAMPLE_KEYS,
      sample_batch_size=N_SAMPLE_KEYS,
      randomize_decoding_order=True,
      max_positions_per_wave=3,
    )

  def make_fused_args(length: int):
    b, c = _bundle(length=length, n_states=1, tie_group_map=_tie_map(length), temperature=1.0)
    return (jax.random.PRNGKey(21), b, c)

  fused_rows = _scaling_rows(fn_fused, make_fused_args)
  assert any(_trips_scale(s, g) for _, s, g in fused_rows), "no length-scaling loop -- guard vacuous"
  assert _unconditional_quadratic_loops(fused_rows) == []
  assert _quadratic_loops(fused_rows), "the full-recompute fallback branch disappeared"

  # Parity: sample_states_fused with max_positions_per_wave=3 matches incremental="off".
  for randomize in (True, False):
    seqs_inc, logits_inc = sample_states_fused(
      model,
      bundle,
      config,
      stage_set,
      jax.random.PRNGKey(23),
      n_samples=2,
      sample_batch_size=2,
      randomize_decoding_order=randomize,
      max_positions_per_wave=3,
    )
    seqs_off, logits_off = sample_states_fused(
      model,
      bundle,
      config,
      stage_set,
      jax.random.PRNGKey(23),
      n_samples=2,
      sample_batch_size=2,
      randomize_decoding_order=randomize,
      max_positions_per_wave=None,
    )
    np.testing.assert_array_equal(np.asarray(seqs_inc), np.asarray(seqs_off))
    np.testing.assert_allclose(np.asarray(logits_inc), np.asarray(logits_off), atol=LOGIT_ATOL, rtol=0)


def test_sample_multistate_poe_bead_forwards_max_positions_per_wave(model) -> None:
  """sample_multistate_poe_bead computes max_tie_group_size from spec.tie_group_map and forwards it."""
  inputs = [f"{REPO_TESTS_DATA}/1ubq.pdb", f"{REPO_TESTS_DATA}/1mbn.pdb"]
  max_length = 200
  tie = np.arange(max_length, dtype=np.int32)
  tie[5] = 0
  tie[9] = 0  # group size 3
  tie[12] = 11  # group size 2

  seen: dict[str, object] = {}

  def _spy(*args, **kwargs):
    seen["max_positions_per_wave"] = kwargs.get("max_positions_per_wave", "ABSENT")
    return jnp.zeros((1, max_length), jnp.int32), jnp.zeros((1, max_length, 21), jnp.float32)

  for tie_arg, expected in ((tie, 3), (None, None)):
    spec = SamplingSpecification(
      inputs=inputs,
      batch_size=len(inputs),
      max_length=max_length,
      multi_state_strategy="product",
      tie_group_map=tie_arg,
    )
    seen.clear()
    with (
      patch("aminx.host.prep.load_model", return_value=model),
      patch("aminx.sampling.multistate_poe.sample_states_fused", _spy),
    ):
      sample_multistate_poe_bead(spec, jax.random.PRNGKey(0), n_samples=1)
    assert seen["max_positions_per_wave"] == expected


def test_option_a_fallback_debug_observability_and_jit_safety(model, caplog) -> None:
  """Host debug logs explain run_full() fallback for gapped maps / undersized slab without tracer errors."""
  ar_logger = "aminx.inference.decode.autoregressive"

  # 1. make_inference_plan with non-identity/gapped state_position_map logs Option A fallback.
  gapped_spm = np.stack([np.arange(L_DEFAULT, dtype=np.int32), np.arange(L_DEFAULT, dtype=np.int32)])
  gapped_spm[1, -3:] = -1
  spec_gapped = SamplingSpecification(inputs=["dummy.pdb"], state_position_map=gapped_spm)
  with caplog.at_level(logging.DEBUG, logger=ar_logger):
    caplog.clear()
    make_inference_plan(model, spec_gapped, purpose="sample")
  assert any("state_position_map" in r.message and "run_full" in r.message for r in caplog.records)

  # 2. Eager AutoregressiveDecode with unset max_positions_per_wave + ties logs slab fallback.
  bundle, config = _bundle(length=L_DEFAULT, tie_group_map=_tie_map(L_DEFAULT), temperature=1.0)
  enc = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(0), config)
  decode_unset = make_decode_fn(
    model=model,
    mode=AutoregressiveMode(),
    strategy=Vmap(),
    autoregressive_config=AutoregressiveConfig(incremental="auto", max_positions_per_wave=None),
  )
  with caplog.at_level(logging.DEBUG, logger=ar_logger):
    caplog.clear()
    decode_unset(jax.random.PRNGKey(1), enc, bundle, config, make_stage_set())
  assert any("max_positions_per_wave" in r.message and "run_full" in r.message for r in caplog.records)

  # 3. Inside eqx.filter_jit + jax.vmap with DEBUG logging enabled, no tracer errors occur.
  with caplog.at_level(logging.DEBUG, logger=ar_logger):
    caplog.clear()
    res = _run_sample_vmapped(model, "auto", bundle_kw={"tie_group_map": _tie_map(L_DEFAULT)})
  assert res.logits.shape == (N_SAMPLE_KEYS, L_DEFAULT, 21)


def test_out_of_range_tie_group_ids_fall_back_to_full_recompute(model) -> None:
  """Out-of-range (<0) tie_group_map IDs must fall back cleanly (`auto == off`, `force` diverges)."""
  tie = np.arange(L_DEFAULT, dtype=np.int32)
  tie[0:2] = 0  # real tie group size == 2
  tie[2:8] = -1  # 6 negative entries (> 2)
  assert _max_tie_group_size(tie) == 2

  bundle, config = _bundle(length=L_DEFAULT, tie_group_map=jnp.asarray(tie), temperature=1.0)
  bundle = with_decoding_order(bundle, jax.random.PRNGKey(31))
  assert bundle.wave.mask_consistent
  enc = make_encode_fn(model, use_rolling_state=False)(bundle, jax.random.PRNGKey(0), config)

  decode_auto = make_decode_fn(
    model=model,
    mode=AutoregressiveMode(),
    strategy=Vmap(),
    autoregressive_config=AutoregressiveConfig(incremental="auto", max_positions_per_wave=2),
  )
  assert isinstance(decode_auto, AutoregressiveDecode)
  assert bool(decode_auto._can_increment(enc, bundle, config, make_stage_set())) is False

  full = _decode(model, bundle, config, incremental="off")
  auto = _decode(model, bundle, config, incremental="auto", max_positions_per_wave=2)
  forced = _decode(model, bundle, config, incremental="force", max_positions_per_wave=2)
  _assert_same(full, auto)
  assert not np.array_equal(np.asarray(forced.sequence), np.asarray(full.sequence))
