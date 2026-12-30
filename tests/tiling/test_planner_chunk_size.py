"""``plan_axis_strategy`` must never return a 0-size ChunkedMap tile by default (debt #3501).

xtrax's BatchPlanner falls back to ChunkedMap with the axis template's ``default_batch_size``,
which is 0 for unsized axes (``N_CANDIDATES``, ``N_REPLICATES``, ``N_RESIDUES``,
``N_LIGAND_ATOMS``, ``_PH_BLOCKS``, ``_SAMPLE_ROWS``). A 0-size tile estimates to 0 bytes, so it
always "fits", and then the dispatcher runs the whole axis at once: 448 (mask, sequence) pairs at
~165 MB each asked a 24 GiB GPU for 21 GiB (bathos run 78f04b0b).

``size_unsized_tiles`` defaults to ``True`` so every caller gets a budget-bounded tile
(``batch_size >= 1``) when an unsized axis exceeds the memory budget. Explicit
``size_unsized_tiles=False`` remains available for backward-compatibility tests.

task_id: 261118_aminx-campaign-teacher-forced-scoring
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from xtrax.tiling import AxisSpec, BudgetInfeasibleError, ChunkedMap, Vmap

import aminx.tiling.planner as planner_mod
from aminx.model import Aminx
from aminx.tiling.axes import N_CANDIDATES, N_LIGAND_ATOMS, N_REPLICATES, N_RESIDUES
from aminx.tiling.memory_budget import MEMORY_BUDGET_ENV, resolve_memory_budget_bytes
from aminx.tiling.planner import plan_axis_strategy

_BUDGET = 4 * 1024**3
_PER_PAIR = 164_539_236  # the measured per-pair activation estimate at L=512
_F32_REASSOC_ATOL = 1e-5


@pytest.fixture(autouse=True)
def _budget(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv(MEMORY_BUDGET_ENV, str(_BUDGET))


@pytest.mark.parametrize(
  "axis_template",
  [N_CANDIDATES, N_REPLICATES, N_RESIDUES, N_LIGAND_ATOMS],
  ids=lambda spec: spec.name,
)
@pytest.mark.parametrize("cardinality", [30, 64, 448])
def test_over_budget_axis_gets_a_real_tile_by_default(
  axis_template: AxisSpec,
  cardinality: int,
) -> None:
  strategy = plan_axis_strategy(
    axis_template,
    cardinality,
    None,
    activation_bytes_per_element=_PER_PAIR,
  )
  assert isinstance(strategy, ChunkedMap)
  assert strategy.batch_size >= 1
  assert strategy.batch_size < cardinality
  # The same budget the planner resolves (an explicit env budget is used as given).
  budget_bytes = resolve_memory_budget_bytes(headroom=0.8)
  assert strategy.batch_size * _PER_PAIR <= budget_bytes
  # xtrax >= 0.4.1b12 (#6941) aligns tiles to axis_template.tile_granularity (flooring at 1 when
  # raw_tile < tile_granularity, e.g. N_RESIDUES with tile_granularity=128).
  next_aligned_tile = (
    strategy.batch_size + 1
    if axis_template.tile_granularity <= 1
    else max(axis_template.tile_granularity, strategy.batch_size + axis_template.tile_granularity)
  )
  assert next_aligned_tile * _PER_PAIR > budget_bytes


def test_single_element_over_budget_raises_infeasible() -> None:
  """xtrax >= 0.4.1b12 (#6941) fails closed with BudgetInfeasibleError when even 1 element exceeds budget."""
  with pytest.raises(BudgetInfeasibleError):
    plan_axis_strategy(
      N_CANDIDATES,
      8,
      None,
      activation_bytes_per_element=_BUDGET * 2,
    )


def test_explicit_size_unsized_tiles_false_still_gets_xtrax_positive_tile() -> None:
  """xtrax >= 0.4.1b12 (#6941) sizes unsized axes natively, never returning batch_size=0."""
  strategy = plan_axis_strategy(
    N_CANDIDATES,
    448,
    None,
    activation_bytes_per_element=_PER_PAIR,
    size_unsized_tiles=False,
  )
  assert isinstance(strategy, ChunkedMap)
  assert 1 <= strategy.batch_size < 448
  assert strategy.batch_size * _PER_PAIR <= _BUDGET


def test_axis_that_fits_stays_vmapped() -> None:
  assert isinstance(
    plan_axis_strategy(N_CANDIDATES, 7, None, activation_bytes_per_element=_PER_PAIR),
    Vmap,
  )


def test_override_still_wins() -> None:
  strategy = plan_axis_strategy(N_CANDIDATES, 448, 5, activation_bytes_per_element=_PER_PAIR)
  assert strategy == ChunkedMap(batch_size=5)


def test_pair_tile_is_capped() -> None:
  """The score_pairs tile never exceeds _MAX_PAIR_TILE, whatever the planner allows (#3485)."""
  from aminx.host.runner import _MAX_PAIR_TILE, _pair_tile  # noqa: PLC0415

  assert _pair_tile(Vmap(), 7) is None
  assert _pair_tile(Vmap(), 448) == _MAX_PAIR_TILE
  assert _pair_tile(ChunkedMap(batch_size=186), 448) == _MAX_PAIR_TILE
  assert _pair_tile(ChunkedMap(batch_size=6), 448) == 6
  assert _pair_tile(ChunkedMap(batch_size=40), 20) is None


# ---------------------------------------------------------------------------
# End-to-end legacy caller regression tests under tight memory budgets.
# Each test spies on plan_axis_strategy (never mocking out the decision) to
# prove the tight budget produces a real ChunkedMap(batch_size=k) with
# 1 <= k < cardinality, and checks numerical parity (<= 1e-5) vs untiled Vmap.
# ---------------------------------------------------------------------------


def _tiny_aminx(seed: int = 0) -> Aminx:
  model = Aminx(
    node_features=32,
    edge_features=32,
    hidden_features=32,
    num_encoder_layers=1,
    num_decoder_layers=1,
    k_neighbors=5,
    dropout_rate=0.0,
    key=jax.random.PRNGKey(seed),
  )
  return eqx.tree_inference(model, value=True)


def _spy_planner(
  monkeypatch: pytest.MonkeyPatch,
  module: Any,
  recorded: list[Any],
) -> None:
  """Wrap ``module.plan_axis_strategy`` so every real decision is recorded."""

  def _wrapped(*args: Any, **kwargs: Any) -> Any:
    decision = plan_axis_strategy(*args, **kwargs)
    recorded.append(decision)
    return decision

  monkeypatch.setattr(module, "plan_axis_strategy", _wrapped)


def test_conditional_logits_legacy_callers_handle_tight_budget_tiles(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """``batched_encode_fn`` (N_REPLICATES) and ``batched_decode_fn`` (N_CANDIDATES) tile cleanly.

  Uses cardinality=5 with a budget forcing 1 <= tile < 5 (including ragged tail) and nonzero
  backbone_noise to verify PRNG key alignment, ordering, shape, and <= 1e-5 parity vs untiled.
  """
  from aminx.sampling import conditional_logits  # noqa: PLC0415

  model = _tiny_aminx(seed=3)
  seq_len = 8
  n_replicates = 5
  n_candidates = 5
  rng = np.random.default_rng(11)
  coords = jnp.asarray(rng.normal(size=(seq_len, 37, 3)).astype(np.float32))
  mask = jnp.ones((seq_len,), dtype=jnp.float32)
  res_idx = jnp.arange(seq_len, dtype=jnp.int32)
  chain_idx = jnp.zeros((seq_len,), dtype=jnp.int32)
  replicate_keys = jax.random.split(jax.random.PRNGKey(19), n_replicates)
  candidates = jnp.asarray(rng.integers(0, 20, size=(n_candidates, seq_len), dtype=np.int32))
  ar_mask = 1 - jnp.eye(seq_len, dtype=jnp.int32)

  enc_fn, dec_fn = conditional_logits.make_batched_conditional_logits_split_fn(model)

  # Untiled reference (generous budget -> Vmap on both axes).
  untiled_decisions: list[Any] = []
  _spy_planner(monkeypatch, conditional_logits, untiled_decisions)
  monkeypatch.setenv(MEMORY_BUDGET_ENV, str(1024**3))
  ref_enc = enc_fn(
    coords,
    mask,
    res_idx,
    chain_idx,
    replicate_keys,
    backbone_noise=jnp.float32(0.1),
  )
  ref_logits = dec_fn(ref_enc, candidates, ar_mask=ar_mask)
  assert untiled_decisions == [Vmap(), Vmap()]

  # Tight feasible budgets: encode activation_bytes = 53248 -> budget=60000 gives tile=1;
  # decode activation_bytes = 8 * 21 * 4 = 672 -> budget=1500 gives tile=2 (5 % 2 == 1 ragged tail!).
  tiled_decisions: list[Any] = []
  _spy_planner(monkeypatch, conditional_logits, tiled_decisions)
  monkeypatch.setenv(MEMORY_BUDGET_ENV, "60000")
  tiled_enc = enc_fn(
    coords,
    mask,
    res_idx,
    chain_idx,
    replicate_keys,
    backbone_noise=jnp.float32(0.1),
  )
  monkeypatch.setenv(MEMORY_BUDGET_ENV, "1500")
  tiled_logits = dec_fn(tiled_enc, candidates, ar_mask=ar_mask)

  assert len(tiled_decisions) == 2
  for decision, card in zip(tiled_decisions, (n_replicates, n_candidates), strict=True):
    assert isinstance(decision, ChunkedMap)
    assert 1 <= decision.batch_size < card
  assert tiled_decisions[0] == ChunkedMap(batch_size=1)
  assert tiled_decisions[1] == ChunkedMap(batch_size=2)

  assert tiled_logits.shape == (n_replicates, n_candidates, seq_len, 21)
  np.testing.assert_allclose(
    np.asarray(tiled_logits),
    np.asarray(ref_logits),
    rtol=0.0,
    atol=_F32_REASSOC_ATOL,
  )
  # Negative controls: replicates (distinct noise keys) and candidates must actually differ.
  assert float(np.abs(np.asarray(tiled_logits[0, 0] - tiled_logits[1, 0])).max()) > 1e-3
  assert float(np.abs(np.asarray(tiled_logits[0, 0] - tiled_logits[0, 1])).max()) > 1e-3


def test_mbr_rerank_handles_tight_budget_tiles(monkeypatch: pytest.MonkeyPatch) -> None:
  """``mbr_rerank`` (N_CANDIDATES) tiles cleanly under a tight budget and matches untiled."""
  from aminx.inference.bundle_builder import build_inference_bundle  # noqa: PLC0415
  from aminx.sampling import mbr_consensus  # noqa: PLC0415

  model = _tiny_aminx(seed=7)
  num_states, seq_len, n_candidates = 2, 8, 5
  rng = np.random.default_rng(23)
  coords = jnp.asarray(rng.normal(size=(num_states, seq_len, 4, 3)).astype(np.float32))
  mask = jnp.ones((num_states, seq_len), dtype=jnp.float32)
  res_idx = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (num_states, seq_len))
  chain_idx = jnp.zeros((num_states, seq_len), dtype=jnp.int32)
  seq_oh = jax.nn.one_hot(jnp.zeros((seq_len,), dtype=jnp.int32), 21)
  bundle, config = build_inference_bundle(
    coords=coords,
    mask=mask,
    residue_index=res_idx,
    chain_index=chain_idx,
    sequence=seq_oh,
    state_weights=jnp.ones(num_states) / num_states,
    mode="score_conditional",
  )
  candidates = jnp.asarray(rng.integers(0, 20, size=(n_candidates, seq_len), dtype=np.int32))
  key = jax.random.PRNGKey(5)

  untiled_decisions: list[Any] = []
  _spy_planner(monkeypatch, mbr_consensus, untiled_decisions)
  monkeypatch.setenv(MEMORY_BUDGET_ENV, str(1024**3))
  ref_idx, ref_seqs = mbr_consensus.mbr_rerank(
    model,
    bundle,
    candidates,
    top_k=3,
    prng_key=key,
    config=config,
  )
  assert untiled_decisions == [Vmap()]

  # activation_bytes = 8 * 21 * 4 = 672 -> budget=1500 gives ChunkedMap(batch_size=2).
  tiled_decisions: list[Any] = []
  _spy_planner(monkeypatch, mbr_consensus, tiled_decisions)
  monkeypatch.setenv(MEMORY_BUDGET_ENV, "1500")
  tiled_idx, tiled_seqs = mbr_consensus.mbr_rerank(
    model,
    bundle,
    candidates,
    top_k=3,
    prng_key=key,
    config=config,
  )
  assert tiled_decisions == [ChunkedMap(batch_size=2)]
  np.testing.assert_array_equal(np.asarray(tiled_idx), np.asarray(ref_idx))
  np.testing.assert_array_equal(np.asarray(tiled_seqs), np.asarray(ref_seqs))


def _synthetic_runner_inputs(
  *,
  num_structures: int = 1,
  seq_len: int = 8,
  n_candidates: int = 5,
  seed: int = 29,
) -> tuple[SimpleNamespace, list[str]]:
  rng = np.random.default_rng(seed)
  coords = jnp.asarray(rng.normal(size=(num_structures, seq_len, 4, 3)).astype(np.float32))
  mask = jnp.ones((num_structures, seq_len), dtype=jnp.float32)
  res_idx = jnp.broadcast_to(
    jnp.arange(seq_len, dtype=jnp.int32)[None, :],
    (num_structures, seq_len),
  )
  chain_idx = jnp.zeros((num_structures, seq_len), dtype=jnp.int32)
  alphabet = list("ACDEFGHIKLMNPQRSTVWY")
  candidates = ["".join(rng.choice(alphabet, size=seq_len)) for _ in range(n_candidates)]
  batch = SimpleNamespace(
    coordinates=coords,
    mask=mask,
    residue_index=res_idx,
    chain_index=chain_idx,
    atom_mask=jnp.ones((num_structures, seq_len, 37), dtype=jnp.float32),
  )
  return batch, candidates


def test_runner_score_legacy_path_tiles_under_tight_budget(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """``runner.score`` with ``ar_masks=None`` tiles cleanly under tight budget and matches untiled."""
  from aminx.host import runner  # noqa: PLC0415
  from aminx.run.specs import ScoringSpecification  # noqa: PLC0415

  model = _tiny_aminx(seed=13)
  seq_len = 8
  batch, candidates = _synthetic_runner_inputs(num_structures=1, seq_len=seq_len, n_candidates=5)
  monkeypatch.setattr(runner, "prep_protein_stream_and_model", lambda _spec: ([batch], model))
  runner._ACTIVATION_ESTIMATE_CACHE.clear()  # noqa: SLF001

  spec = ScoringSpecification(
    inputs=["fake.pdb"],
    sequences_to_score=candidates,
    max_length=seq_len,
    length_bucketing=False,
    return_logits=True,
    backbone_noise=0.0,
  )
  untiled_decisions: list[Any] = []
  _spy_planner(monkeypatch, planner_mod, untiled_decisions)
  monkeypatch.setenv(MEMORY_BUDGET_ENV, str(1024**3))
  ref_out = runner.score(spec)
  assert untiled_decisions == [Vmap()]

  per_cand_bytes = next(iter(runner._ACTIVATION_ESTIMATE_CACHE.values()))  # noqa: SLF001
  tiled_decisions: list[Any] = []
  _spy_planner(monkeypatch, planner_mod, tiled_decisions)
  monkeypatch.setenv(MEMORY_BUDGET_ENV, str(int(per_cand_bytes * 2.5)))
  tiled_out = runner.score(spec)

  assert tiled_decisions == [ChunkedMap(batch_size=2)]
  assert np.asarray(tiled_out["scores"]).shape == (1, 5)
  assert np.asarray(tiled_out["logits"]).shape == (1, 5, seq_len, 21)
  np.testing.assert_allclose(
    np.asarray(tiled_out["scores"]),
    np.asarray(ref_out["scores"]),
    rtol=0.0,
    atol=_F32_REASSOC_ATOL,
  )
  np.testing.assert_allclose(
    np.asarray(tiled_out["logits"]),
    np.asarray(ref_out["logits"]),
    rtol=0.0,
    atol=_F32_REASSOC_ATOL,
  )
  # Negative control: distinct candidates produce distinct scores.
  assert len({round(float(v), 4) for v in np.asarray(tiled_out["scores"])[0]}) == 5


@pytest.mark.parametrize("second_length", [8, 6])
def test_runner_score_fused_multistate_tiles_under_tight_budget(
  monkeypatch: pytest.MonkeyPatch,
  second_length: int,
) -> None:
  """``runner._score_fused_multistate`` (N_CANDIDATES) tiles cleanly under tight budget."""
  from aminx.host import runner  # noqa: PLC0415
  from aminx.run.specs import ScoringSpecification  # noqa: PLC0415

  model = _tiny_aminx(seed=13)
  seq_len = 8
  batch, candidates = _synthetic_runner_inputs(num_structures=2, seq_len=seq_len, n_candidates=5)
  # The second state is padded from ``second_length`` on.
  batch.mask = batch.mask.at[1, second_length:].set(0.0)
  batch.atom_mask = batch.atom_mask.at[1, second_length:].set(0.0)
  monkeypatch.setattr(runner, "prep_protein_stream_and_model", lambda _spec: ([batch], model))

  fused_spec = ScoringSpecification(
    inputs=["fake_a.pdb", "fake_b.pdb"],
    state_position_map=np.tile(np.arange(seq_len), (2, 1)),
    sequences_to_score=candidates,
    max_length=seq_len,
    length_bucketing=False,
    return_logits=True,
    backbone_noise=0.0,
  )
  untiled_fused: list[Any] = []
  _spy_planner(monkeypatch, planner_mod, untiled_fused)
  monkeypatch.setenv(MEMORY_BUDGET_ENV, str(1024**3))
  ref_fused = runner.score(fused_spec)
  assert untiled_fused == [Vmap()]

  # activation_bytes = 8 * 21 * 4 = 672 -> budget=1500 gives ChunkedMap(batch_size=2).
  tiled_fused: list[Any] = []
  _spy_planner(monkeypatch, planner_mod, tiled_fused)
  monkeypatch.setenv(MEMORY_BUDGET_ENV, "1500")
  got_fused = runner.score(fused_spec)

  assert tiled_fused == [ChunkedMap(batch_size=2)]
  assert np.asarray(got_fused["scores"]).shape == (1, 5)
  assert np.asarray(got_fused["logits"]).shape == (1, 5, seq_len, 21)
  np.testing.assert_allclose(
    np.asarray(got_fused["scores"]),
    np.asarray(ref_fused["scores"]),
    rtol=0.0,
    atol=_F32_REASSOC_ATOL,
  )
  np.testing.assert_allclose(
    np.asarray(got_fused["logits"]),
    np.asarray(ref_fused["logits"]),
    rtol=0.0,
    atol=_F32_REASSOC_ATOL,
  )
  # Negative control: distinct candidates produce distinct scores.
  assert len({round(float(v), 4) for v in np.asarray(got_fused["scores"])[0]}) == 5


def test_protonpotts_sample_rows_handles_tight_budget_tiles(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """``protonpotts_mpnn.decode.sample_rows`` (_SAMPLE_ROWS) tiles cleanly under tight budget."""
  from aminx.families.potts_mpnn.model import PottsMPNN, _encoder_states  # noqa: PLC0415
  from aminx.families.protonpotts_mpnn import decode as pp_decode  # noqa: PLC0415
  from aminx.families.protonpotts_mpnn.vocab import PROTONPOTTS_V6  # noqa: PLC0415

  model = PottsMPNN(key=jax.random.PRNGKey(0), alphabet=PROTONPOTTS_V6)
  decoder = pp_decode.ProtonPottsARDecode(
    layers=model.mpnn.decoder.layers,
    w_s_embed=model.mpnn.w_s_embed,
    w_out=model.mpnn.w_out,
  )
  seq_len, n_rows, vocab = 10, 5, PROTONPOTTS_V6.size
  rng = np.random.default_rng(31)
  coords = jnp.asarray(rng.normal(size=(seq_len, 4, 3)).astype(np.float32))
  present = jnp.ones((seq_len,), dtype=jnp.float32)
  res_idx = jnp.arange(seq_len, dtype=jnp.int32)
  chain_idx = jnp.zeros((seq_len,), dtype=jnp.int32)
  pad_valid = jnp.ones((seq_len,), dtype=bool)
  nodes, edges, e_idx = _encoder_states(
    model.mpnn,
    coords,
    present,
    res_idx,
    chain_idx,
    inference=True,
  )
  h_v, h_e = nodes[-1], edges[-1]
  s_true = jnp.asarray(rng.integers(0, 20, size=(seq_len,), dtype=np.int32))
  designed = jnp.ones((seq_len,), dtype=bool)
  temp = jnp.full((seq_len,), 0.5, dtype=jnp.float32)
  bias = jnp.zeros((seq_len, vocab), dtype=jnp.float32)
  uniforms = jnp.asarray(rng.uniform(size=(n_rows, seq_len)).astype(np.float32))
  noise = jnp.asarray(rng.standard_normal((n_rows, seq_len)).astype(np.float32))

  untiled_decisions: list[Any] = []
  _spy_planner(monkeypatch, pp_decode, untiled_decisions)
  monkeypatch.setenv(MEMORY_BUDGET_ENV, str(1024**3))
  ref = pp_decode.sample_rows(
    decoder,
    h_v,
    h_e,
    e_idx,
    present,
    pad_valid,
    s_true,
    designed,
    temp,
    bias,
    uniforms,
    noise=noise,
  )
  assert untiled_decisions == [Vmap()]

  row_bytes = pp_decode._row_activation_bytes(h_v, vocab, len(decoder.layers))  # noqa: SLF001
  tiled_decisions: list[Any] = []
  _spy_planner(monkeypatch, pp_decode, tiled_decisions)
  monkeypatch.setenv(MEMORY_BUDGET_ENV, str(int(row_bytes * 2.5)))
  got = pp_decode.sample_rows(
    decoder,
    h_v,
    h_e,
    e_idx,
    present,
    pad_valid,
    s_true,
    designed,
    temp,
    bias,
    uniforms,
    noise=noise,
  )
  assert tiled_decisions == [ChunkedMap(batch_size=2)]
  np.testing.assert_array_equal(np.asarray(got.sequence), np.asarray(ref.sequence))
  np.testing.assert_array_equal(np.asarray(got.decoding_order), np.asarray(ref.decoding_order))
  np.testing.assert_allclose(
    np.asarray(got.logits),
    np.asarray(ref.logits),
    rtol=0.0,
    atol=_F32_REASSOC_ATOL,
  )
  # Negative control: distinct row noises produce distinct decoding orders.
  assert not np.array_equal(np.asarray(got.decoding_order[0]), np.asarray(got.decoding_order[1]))


def test_protonpotts_block_zscales_handles_tight_budget_tiles(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """``protonpotts_mpnn.ph_descent.block_zscales`` (_PH_BLOCKS) tiles cleanly under tight budget."""
  from aminx.families.protonpotts_mpnn import ph_descent  # noqa: PLC0415
  from aminx.families.protonpotts_mpnn.vocab import PROTONPOTTS_V6, token_index  # noqa: PLC0415

  vocab = PROTONPOTTS_V6.size
  length, k_slots, block_size = 10, 4, 2
  rng = np.random.default_rng(37)
  table = (0.3 * rng.normal(size=(length, k_slots, vocab, vocab))).astype(np.float32)
  table[:, 0] = table[:, 0] * np.eye(vocab, dtype=np.float32)
  e_idx = np.zeros((length, k_slots), dtype=np.int32)
  for i in range(length):
    others = np.delete(np.arange(length), i)
    e_idx[i, 0] = i
    e_idx[i, 1:] = rng.choice(others, size=k_slots - 1, replace=False)

  pin_pos = np.array([0, 1], dtype=np.int32)
  pin_prot = np.array([token_index("HIS-P"), token_index("ASP-P")], dtype=np.int32)
  pin_dep = np.array(
    [[token_index("HIS-S"), token_index("HIS-A")], [token_index("ASP-D"), 0]],
    dtype=np.int32,
  )
  pin_dep_valid = np.array([[True, True], [True, False]])
  blocks = np.array([[2, 3], [4, 5], [6, 7], [8, 9], [2, 5]], dtype=np.int32)  # 5 blocks
  block_valid = np.ones_like(blocks, dtype=bool)
  seq = np.zeros(length, dtype=np.int32)
  seq[pin_pos] = pin_prot
  sub_valid = np.zeros(vocab, dtype=bool)
  sub_valid[[token_index(t) for t in ("K", "A", "HIS-P", "ASP-D", "G")]] = True

  args = (
    jnp.asarray(table),
    jnp.asarray(e_idx),
    jnp.asarray(seq),
    jnp.asarray(blocks),
    jnp.asarray(block_valid),
    jnp.asarray(pin_pos),
    jnp.asarray(pin_prot),
    jnp.asarray(pin_dep),
    jnp.asarray(pin_dep_valid),
    jnp.asarray(sub_valid),
  )

  untiled_decisions: list[Any] = []
  _spy_planner(monkeypatch, ph_descent, untiled_decisions)
  monkeypatch.setenv(MEMORY_BUDGET_ENV, str(1024**3))
  ref = np.asarray(ph_descent.block_zscales(*args))
  assert untiled_decisions == [Vmap()]

  block_bytes = ph_descent._block_activation_bytes(vocab, block_size, table.dtype)  # noqa: SLF001
  tiled_decisions: list[Any] = []
  _spy_planner(monkeypatch, ph_descent, tiled_decisions)
  monkeypatch.setenv(MEMORY_BUDGET_ENV, str(int(block_bytes * 2.5)))
  got = np.asarray(ph_descent.block_zscales(*args))

  assert tiled_decisions == [ChunkedMap(batch_size=2)]
  assert not np.allclose(ref[:2], 1.0), "degenerate fixture: z-scales would not discriminate"
  np.testing.assert_allclose(got, ref, rtol=0.0, atol=_F32_REASSOC_ATOL)
