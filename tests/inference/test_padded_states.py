"""A shorter state's padded positions are absent; an unresolved residue inside it is not.

Padding cannot be read from the mask, which is zero for both, so each state's length is
carried. Only the means over states and ties use it.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from xtrax.tiling import VmapIterator

from aminx.inference.bundle_builder import build_inference_bundle
from aminx.inference.decode.conditional import ConditionalDecode
from aminx.inference.decode.ste import STEDecode
from aminx.inference.logits import make_stage_set
from aminx.inference.optimize_ste import make_optimize_sequence_fn
from aminx.run.specs import SamplingSpecification, ScoringSpecification
from aminx.scoring.score import make_score_fn
from aminx.utils.autoregression import resolve_tie_groups
from aminx.utils.reference_frame import reference_residue_mask, unpadded_lengths
from tests.inference.test_gap_averaging import LENGTH, MEANS, ROUTES, _fused, model

__all__ = ["model"]  # the fixture

SHORT = 12
IDENTITY = np.tile(np.arange(LENGTH, dtype=np.int32), (2, 1))
LENGTHS = jnp.asarray([LENGTH, SHORT])
PDB = Path(__file__).resolve().parents[1] / "data" / "1ubq.pdb"


@pytest.mark.parametrize("strategy", MEANS)
@pytest.mark.parametrize("mode", ROUTES)
def test_a_padded_position_is_decided_by_the_longer_state(model, mode, strategy) -> None:  # noqa: ANN001
  alone = _fused(model, IDENTITY[:1], mode, strategy)
  got = _fused(model, IDENTITY, mode, strategy, state_lengths=LENGTHS)
  np.testing.assert_allclose(got[SHORT:], alone[SHORT:], rtol=0, atol=1e-5)
  assert not np.allclose(got[:SHORT], alone[:SHORT], rtol=0, atol=1e-4)
  assert not np.allclose(_fused(model, IDENTITY, mode, strategy)[SHORT:], alone[SHORT:], atol=1e-4)


@pytest.mark.parametrize("mode", ROUTES)
def test_product_all_states_and_equal_lengths_are_unchanged(model, mode) -> None:  # noqa: ANN001
  equal = jnp.asarray([SHORT, SHORT])
  for strategy, setting, lengths in (
    ("product", None, LENGTHS),
    ("geometric_mean", "all_states", LENGTHS),
    ("geometric_mean", None, equal),
    ("arithmetic_mean", None, equal),
  ):
    np.testing.assert_array_equal(
      _fused(model, IDENTITY, mode, strategy, setting, state_lengths=lengths),
      _fused(model, IDENTITY, mode, strategy, setting),
    )


def test_lengths_come_from_the_atoms_not_the_mask() -> None:
  atom_mask = np.zeros((2, 6, 37))
  atom_mask[0, :6, 0] = 1
  atom_mask[1, :4, 0] = 1
  atom_mask[1, 2] = 0
  atom_mask[1, 2, 3] = 1  # unresolved: no CA, but the residue has an atom
  np.testing.assert_array_equal(unpadded_lengths(atom_mask), [6, 4])
  assert unpadded_lengths(None) is None


def _short_pdb(tmp_path: Path) -> str:
  lines = [
    line for line in PDB.read_text().splitlines() if line.startswith("ATOM") and int(line[22:26]) <= 60
  ]
  path = tmp_path / "short.pdb"
  path.write_text("\n".join([*lines, "END", ""]))
  return str(path)


def test_score_treats_a_shorter_structures_padding_as_absent(tmp_path: Path) -> None:
  from aminx.host.runner import score  # noqa: PLC0415

  identity = np.tile(np.arange(100), (2, 1))
  explicit = identity.copy()
  explicit[1, 60:] = -1
  common = {
    "inputs": [str(PDB), _short_pdb(tmp_path)],
    "sequences_to_score": ["A" * 76],
    "checkpoint_id": "proteinmpnn_v_48_020",
    "max_length": 100,
    "batch_size": 2,
    "random_seed": 0,
    "multi_state_strategy": "arithmetic_mean",
    "return_logits": True,
  }
  got = {
    name: np.asarray(score(ScoringSpecification(state_position_map=spm, **common))["logits"])
    for name, spm in (("identity", identity), ("explicit", explicit))
  }
  # Past residue 76 both structures are padding, which is left as it is under the identity map.
  np.testing.assert_allclose(
    got["identity"][..., :76, :], got["explicit"][..., :76, :], rtol=0, atol=1e-4,
  )


class _Captured(Exception):
  pass


def test_fused_sampling_carries_the_state_lengths(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
  from aminx.sampling import multistate_poe  # noqa: PLC0415

  def _capture(**kwargs):  # noqa: ANN003, ANN202
    raise _Captured(kwargs["state_lengths"])

  monkeypatch.setattr(multistate_poe, "build_inference_bundle", _capture)
  spec = SamplingSpecification(
    inputs=[str(PDB), _short_pdb(tmp_path)],
    checkpoint_id="proteinmpnn_v_48_020",
    max_length=100,
    batch_size=2,
    multi_state_strategy="geometric_mean",
  )
  with pytest.raises(_Captured) as caught:
    multistate_poe.sample_multistate_poe_bead(spec, jax.random.PRNGKey(0), 1)
  np.testing.assert_array_equal(caught.value.args[0], [76, 60])


@pytest.mark.parametrize(
  ("strategy", "extra"),
  [
    ("arithmetic_mean", {}),
    ("geometric_mean", {}),
    ("arithmetic_mean", {"average_node_features": True, "backbone_noise": (0.0, 0.1)}),
  ],
)
def test_scores_with_the_shorter_structure_first(tmp_path: Path, strategy: str, extra: dict) -> None:
  from aminx.host.runner import score  # noqa: PLC0415

  identity = np.tile(np.arange(100), (2, 1))
  explicit = identity.copy()
  explicit[0, 60:] = -1
  common = {
    "inputs": [_short_pdb(tmp_path), str(PDB)],
    "sequences_to_score": ["A" * 76],
    "checkpoint_id": "proteinmpnn_v_48_020",
    "max_length": 100,
    "batch_size": 2,
    "random_seed": 0,
    "multi_state_strategy": strategy,
    "return_logits": True,
    **extra,
  }
  got = {
    name: score(ScoringSpecification(state_position_map=spm, **common))
    for name, spm in (("identity", identity), ("explicit", explicit))
  }
  np.testing.assert_allclose(
    np.asarray(got["identity"]["logits"])[..., :76, :],
    np.asarray(got["explicit"]["logits"])[..., :76, :],
    rtol=0, atol=1e-4,
  )
  np.testing.assert_allclose(
    np.asarray(got["identity"]["scores"]), np.asarray(got["explicit"]["scores"]), rtol=0, atol=1e-4,
  )


def _two_states_short_first() -> SimpleNamespace:
  atom_mask = np.zeros((2, LENGTH, 37))
  atom_mask[0, :SHORT, 0] = 1
  atom_mask[1, :, 0] = 1
  return SimpleNamespace(
    chain_index=np.zeros((2, LENGTH), dtype=np.int32),
    residue_index=np.tile(np.arange(LENGTH), (2, 1)),
    mask=atom_mask[:, :, 0],
    atom_mask=atom_mask,
    mapping=None,
  )


@pytest.mark.parametrize(
  ("strategy", "setting", "tied"),
  [
    ("arithmetic_mean", None, True),
    ("geometric_mean", None, True),
    ("arithmetic_mean", "all_states", False),
    ("product", None, False),
  ],
)
def test_integer_ties_past_a_short_first_state(strategy: str, setting: str | None, tied: bool) -> None:
  spec = SamplingSpecification(
    inputs=[str(PDB), str(PDB)],
    tied_positions=[[2, SHORT + 2]],
    multi_state_strategy=strategy,
    gap_averaging=setting,
  )
  groups = np.asarray(
    resolve_tie_groups(spec, _two_states_short_first(), state_position_map=IDENTITY),
  )
  assert bool(groups[2] == groups[SHORT + 2]) == tied


def test_the_reference_mask_with_lengths_matches_an_explicit_gap() -> None:
  mask = jnp.asarray(_two_states_short_first().mask, dtype=jnp.float32).at[1, 3].set(0.0)
  explicit = IDENTITY.copy()
  explicit[0, SHORT:] = -1
  lengths = jnp.asarray([SHORT, LENGTH])
  got = reference_residue_mask(mask, IDENTITY, lengths)
  np.testing.assert_array_equal(got, reference_residue_mask(mask, explicit))
  assert got[SHORT:].all()
  assert got[3] == mask[0, 3]  # unresolved in the second state only: the first decides


def _straight_through(model, entry: str, spm, lengths, gap_averaging=None) -> np.ndarray:  # noqa: ANN001
  """Optimised logits, the first state being the short one."""
  rng = np.random.default_rng(1)
  coords = jnp.asarray(rng.normal(scale=4.0, size=(2, LENGTH, 4, 3)).astype(np.float32))
  bundle, config = build_inference_bundle(
    coords=coords,
    mask=jnp.asarray(_two_states_short_first().mask, dtype=jnp.float32),
    residue_index=jnp.tile(jnp.arange(LENGTH), (2, 1)),
    chain_index=jnp.zeros((2, LENGTH), jnp.int32),
    state_weights=jnp.ones(2) / 2,
    state_position_map=jnp.asarray(spm),
    state_lengths=lengths,
    sequence=jnp.zeros(LENGTH, jnp.int32),
    mode="score_conditional",
  )
  stage_set = make_stage_set(
    "arithmetic_mean",
    state_weights=bundle.conditioning.state_weights,
    gap_averaging=gap_averaging,
  )
  if entry == "decode_step":
    ste = STEDecode(
      inner=ConditionalDecode(model=model, state_iterator=VmapIterator()),
      iterations=3,
      optimizer=optax.adam(1.0),
    )
    return np.asarray(ste(jax.random.PRNGKey(0), bundle, config, 1.0, stage_set)[2])
  optimize = make_optimize_sequence_fn(model, stage_set, batch_size=2)
  return np.asarray(optimize(jax.random.PRNGKey(0), bundle, config, 3, 1.0, 1.0)[2])


@pytest.mark.parametrize("entry", ["decode_step", "optimizer"])
def test_the_straight_through_loss_covers_positions_past_a_short_first_state(model, entry) -> None:  # noqa: ANN001
  explicit = IDENTITY.copy()
  explicit[0, SHORT:] = -1
  got = _straight_through(model, entry, IDENTITY, jnp.asarray([SHORT, LENGTH]))
  want = _straight_through(model, entry, explicit, None)
  np.testing.assert_allclose(got, want, rtol=0, atol=1e-4)


@pytest.mark.parametrize("short_first", [True, False])
def test_the_score_without_a_map_covers_positions_past_a_short_state(model, short_first: bool) -> None:  # noqa: ANN001
  lengths = [SHORT, LENGTH] if short_first else [LENGTH, SHORT]
  rng = np.random.default_rng(1)
  coords = jnp.asarray(rng.normal(scale=4.0, size=(2, LENGTH, 4, 3)).astype(np.float32))
  mask = jnp.asarray(np.stack([np.arange(LENGTH) < n for n in lengths]), dtype=jnp.float32)
  explicit = IDENTITY.copy()
  explicit[lengths.index(SHORT), SHORT:] = -1
  nll = {
    name: np.asarray(
      make_score_fn(model)(
        jax.random.PRNGKey(0),
        jnp.zeros(LENGTH, jnp.int32),
        coords,
        mask,
        jnp.tile(jnp.arange(LENGTH), (2, 1)),
        jnp.zeros((2, LENGTH), jnp.int32),
        multi_state_strategy="arithmetic_mean",
        state_weights=jnp.ones(2) / 2,
        **kwargs,
      )[0],
    )
    for name, kwargs in (
      ("lengths", {"state_lengths": jnp.asarray(lengths)}),
      ("explicit", {"state_position_map": jnp.asarray(explicit)}),
    )
  }
  np.testing.assert_allclose(nll["lengths"], nll["explicit"], rtol=0, atol=1e-5)


def test_integer_ties_without_a_map_reach_past_a_short_first_state() -> None:
  spec = SamplingSpecification(inputs=[str(PDB), str(PDB)], tied_positions=[[2, SHORT + 2]])
  groups = np.asarray(resolve_tie_groups(spec, _two_states_short_first()))
  assert groups[2] == groups[SHORT + 2]


@pytest.mark.parametrize("entry", ["decode_step", "optimizer"])
def test_all_states_keeps_the_first_states_mask_in_the_straight_through_loss(model, entry) -> None:  # noqa: ANN001
  lengths = jnp.asarray([SHORT, LENGTH])
  got = [
    _straight_through(model, entry, IDENTITY, state_lengths, gap_averaging="all_states")
    for state_lengths in (lengths, None)
  ]
  np.testing.assert_array_equal(got[0], got[1])


@pytest.mark.parametrize("route", ["score", "bead", "plan"])
def test_gap_averaging_is_passed_on(model, route: str, monkeypatch, tmp_path: Path) -> None:  # noqa: ANN001
  from aminx.host.plan import make_inference_plan  # noqa: PLC0415
  from aminx.host.runner import score  # noqa: PLC0415
  from aminx.sampling import multistate_poe  # noqa: PLC0415

  spm = np.tile(np.arange(100), (2, 1))
  spm[1, 10:20] = -1
  common = {
    "inputs": [str(PDB), str(PDB)],
    "checkpoint_id": "proteinmpnn_v_48_020",
    "max_length": 100,
    "batch_size": 2,
    "multi_state_strategy": "arithmetic_mean",
    "gap_averaging": "all_states",
    "state_position_map": spm,
  }
  if route == "score":
    spec = ScoringSpecification(sequences_to_score=["A" * 76], return_logits=True, **common)
    other = ScoringSpecification(
      sequences_to_score=["A" * 76], return_logits=True, **{**common, "gap_averaging": None},
    )
    all_states, present = (np.asarray(score(s)["logits"])[..., 10:20, :] for s in (spec, other))
    assert not np.allclose(all_states, present, rtol=0, atol=1e-3)
    return
  spec = SamplingSpecification(**common)
  if route == "plan":
    assert make_inference_plan(model, spec, purpose="sample").stage_set.gap_averaging == "all_states"
    return
  real = multistate_poe.make_stage_set

  def _capture(**kwargs):  # noqa: ANN003, ANN202
    raise _Captured(real(**kwargs).gap_averaging)

  monkeypatch.setattr(multistate_poe, "make_stage_set", _capture)
  with pytest.raises(_Captured) as caught:
    multistate_poe.sample_multistate_poe_bead(spec, jax.random.PRNGKey(0), 1)
  assert caught.value.args[0] == "all_states"
