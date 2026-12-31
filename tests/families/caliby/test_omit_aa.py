# ruff: noqa: S101
"""Knob-semantics and contract tests for ``omit_aa`` / ``omit_aa_per_position`` in ``CalibyDriver``."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.families.caliby.driver import (
  CalibyDriver,
  CalibyPrepared,
  _CalibyStages,
  _potts_21_in_aminx_order,
)
from aminx.families.caliby.model import CalibyModel
from aminx.families.caliby.potts import AMINX21_ALPHABET, compute_caliby_potts_energy
from aminx.families.caliby.sidechain_diffusion import CalibySidechainMLP
from aminx.host.family_driver import FamilyBatch
from aminx.run.options import CalibyOptions
from aminx.run.specs import SamplingSpecification

_ALL_20_AAS = AMINX21_ALPHABET[:20]


def _toy_caliby_fixture(num_l: int = 6) -> CalibyPrepared:
  """Construct a minimal synthetic CalibyPrepared backbone fixture."""
  atom23_xyz = np.zeros((num_l, 23, 3), dtype=np.float32)
  for i in range(num_l):
    x = 3.8 * i
    atom23_xyz[i, 0] = [x - 1.2, 0.0, 0.0]  # N
    atom23_xyz[i, 1] = [x, 0.0, 0.0]  # CA
    atom23_xyz[i, 2] = [x + 1.2, 0.0, 0.0]  # C
    atom23_xyz[i, 3] = [x + 1.2, 1.2, 0.0]  # O

  atom23_mask = np.zeros((num_l, 23), dtype=np.float32)
  atom23_mask[:, :4] = 1.0
  token_mask = np.ones((num_l,), dtype=np.float32)
  res_idx = np.arange(1, num_l + 1, dtype=np.int32)
  token_idx = np.arange(num_l, dtype=np.int32)
  asym_id = np.zeros((num_l,), dtype=np.int32)
  entity_id = np.zeros((num_l,), dtype=np.int32)
  sym_id = np.zeros((num_l,), dtype=np.int32)
  aatype_aminx = np.arange(num_l, dtype=np.int32) % 20
  aatype_caliby = np.zeros((num_l,), dtype=np.int32)
  return CalibyPrepared(
    atom23_xyz=atom23_xyz,
    atom23_mask=atom23_mask,
    token_mask=token_mask,
    residue_idx=res_idx,
    token_idx=token_idx,
    asym_id=asym_id,
    entity_id=entity_id,
    sym_id=sym_id,
    aatype_aminx=aatype_aminx,
    aatype_caliby=aatype_caliby,
    candidate_sequences_aminx=aatype_aminx[None, :],
  )


def _toy_potts_model() -> CalibyModel:
  return CalibyModel(
    num_encoder_layers=1,
    num_decoder_layers=1,
    key=jax.random.PRNGKey(42),
  )


def _toy_packer_model() -> CalibySidechainMLP:
  return CalibySidechainMLP(
    depth=1,
    num_encoder_layers=1,
    num_decoder_layers=1,
    key=jax.random.PRNGKey(42),
  )


def _run_stage(
  model: CalibyModel,
  prep: CalibyPrepared,
  purpose: str,
  *,
  options: CalibyOptions | None = None,
  num_samples: int = 32,
  temperature: float | tuple[float, ...] = 1.0,
  omit_aa: Any = (),  # noqa: ANN401
  omit_aa_per_position: Any = None,  # noqa: ANN401
  random_seed: int = 7,
) -> dict[str, np.ndarray]:
  spec = SimpleNamespace(
    caliby=options or CalibyOptions(potts_sweeps=8),
    random_seed=random_seed,
    num_samples=num_samples,
    temperature=temperature,
    sequences_to_score=None,
    omit_aa=omit_aa,
    omit_aa_per_position=omit_aa_per_position,
  )
  stages = _CalibyStages(model, spec, purpose)
  batch = FamilyBatch(
    input_indices=(0,),
    arrays={"prepared": (prep,)},
    skipped=(),
    lengths=(int(prep.atom23_xyz.shape[0]),),
  )
  out = stages(
    batch,
    chunk_start=0,
    chunk_count=num_samples,
    scalar_dropout=False,
    dropout_key=jax.random.PRNGKey(0),
  )
  return {k: np.asarray(v) for k, v in out.items()}


def test_knob_semantics_omit_aa() -> None:
  """Omitted AAs are never drawn across samples/temperatures and get -inf logits (0 probability)."""
  model = _toy_potts_model()
  prep = _toy_caliby_fixture(6)

  # First verify baseline draws multiple AAs including C, W, M (negative control that
  # the test fixture can actually reach omitted letters without omit_aa).
  base_sample = _run_stage(model, prep, "sample", num_samples=64, temperature=(0.5, 2.0))
  base_logits = _run_stage(model, prep, "score:logits")["logits"][0]
  assert base_sample["sequences"].shape == (1, 64, 2, 6)
  assert np.all(np.isfinite(base_logits))

  # Omit 10 AAs (half the standard alphabet) in packed-token and tuple-of-letters forms.
  omitted_letters = "ACDEFGHIKL"
  omitted_idxs = [AMINX21_ALPHABET.index(ch) for ch in omitted_letters]
  allowed_idxs = [i for i in range(21) if i not in omitted_idxs]

  assert any(idx in set(base_sample["sequences"].reshape(-1).tolist()) for idx in omitted_idxs), (
    "baseline must draw at least one of the target AAs so the omission test is non-tautological"
  )

  for omit_arg in (tuple(omitted_letters), (omitted_letters,), omitted_letters):
    res = _run_stage(
      model,
      prep,
      "sample",
      num_samples=48,
      temperature=(0.1, 1.0, 5.0),
      omit_aa=omit_arg,
    )
    drawn = set(res["sequences"].reshape(-1).tolist())
    assert drawn.isdisjoint(omitted_idxs), (
      f"omitted AAs leaked into samples: {drawn & set(omitted_idxs)}"
    )
    assert np.all(np.isfinite(res["energy"])), "energies must remain finite with omit_aa active"

    # Logits for omitted AAs are -inf (exact 0 softmax probability), allowed logits untouched.
    masked_logits = _run_stage(model, prep, "score:logits", omit_aa=omit_arg)["logits"][0]
    assert np.all(np.isneginf(masked_logits[:, omitted_idxs]))
    probs = np.asarray(jax.nn.softmax(jnp.asarray(masked_logits), axis=-1))
    assert np.all(probs[:, omitted_idxs] == 0.0)
    np.testing.assert_array_equal(masked_logits[:, allowed_idxs], base_logits[:, allowed_idxs])

  # Forcing a single AA by omitting 19 standard AAs forces that exact AA everywhere.
  keep_y = "".join(ch for ch in _ALL_20_AAS if ch != "Y")
  y_idx = AMINX21_ALPHABET.index("Y")
  forced = _run_stage(model, prep, "sample", num_samples=20, temperature=2.0, omit_aa=(keep_y,))
  assert np.all(forced["sequences"] == y_idx)

  # Returned Potts energy must match unmasked Hamiltonian energy of the drawn sequence.
  h_21, j_21 = _potts_21_in_aminx_order(model, prep, CalibyOptions(), seed=7)
  expected_e = float(
    compute_caliby_potts_energy(
      h_21,
      j_21,
      jnp.asarray(forced["sequences"][0, 0, 0], dtype=jnp.int32),
      jnp.asarray(prep.token_mask, dtype=jnp.float32),
    ),
  )
  assert float(forced["energy"][0, 0, 0]) == pytest.approx(expected_e, rel=1e-5, abs=1e-5)


def test_knob_semantics_omit_aa_per_position_and_union() -> None:
  """``omit_aa_per_position`` masks only targeted sites and unions cleanly with global ``omit_aa``."""
  model = _toy_potts_model()
  prep = _toy_caliby_fixture(6)

  keep_y = "".join(ch for ch in _ALL_20_AAS if ch != "Y")
  keep_k = "".join(ch for ch in _ALL_20_AAS if ch != "K")
  y_idx = AMINX21_ALPHABET.index("Y")
  k_idx = AMINX21_ALPHABET.index("K")

  per_pos = {1: keep_y, 4: keep_k}
  res = _run_stage(
    model,
    prep,
    "sample",
    num_samples=32,
    temperature=1.5,
    omit_aa_per_position=per_pos,
  )
  seqs = res["sequences"][0, :, 0, :]  # (N_samples, L)
  assert np.all(seqs[:, 1] == y_idx)
  assert np.all(seqs[:, 4] == k_idx)
  # Untargeted positions remain free to vary.
  assert len(set(seqs[:, 0].tolist())) > 1
  assert len(set(seqs[:, 2].tolist())) > 1

  # Logits at untargeted positions are bitwise identical to the unmasked baseline.
  base_logits = _run_stage(model, prep, "score:logits")["logits"][0]
  masked_logits = _run_stage(model, prep, "score:logits", omit_aa_per_position=per_pos)["logits"][0]
  for pos in (0, 2, 3, 5):
    np.testing.assert_array_equal(masked_logits[pos], base_logits[pos])
  assert np.isfinite(masked_logits[1, y_idx])
  assert np.all(np.isneginf(masked_logits[1, [i for i in range(20) if i != y_idx]]))
  assert np.isfinite(masked_logits[4, k_idx])
  assert np.all(np.isneginf(masked_logits[4, [i for i in range(20) if i != k_idx]]))

  # Union of global omit_aa and omit_aa_per_position omits both at targeted sites.
  c_idx = AMINX21_ALPHABET.index("C")
  w_idx = AMINX21_ALPHABET.index("W")
  union_logits = _run_stage(
    model,
    prep,
    "score:logits",
    omit_aa=("C",),
    omit_aa_per_position={2: "W"},
  )["logits"][0]
  assert np.all(np.isneginf(union_logits[:, c_idx]))
  assert np.isneginf(union_logits[2, w_idx])
  assert np.isfinite(union_logits[0, w_idx])


def test_omit_aa_empty_and_none_invariance() -> None:
  """Empty/None omit specs produce bitwise-identical samples, energies, logits, and NLL."""
  model = _toy_potts_model()
  prep = _toy_caliby_fixture(6)

  base_sample = _run_stage(model, prep, "sample", num_samples=16, temperature=(0.1, 1.0))
  base_logits = _run_stage(model, prep, "score:logits")["logits"]
  base_nll = _run_stage(model, prep, "score:nll")["nll"]

  empty_variants: list[tuple[Any, Any]] = [
    ((), None),
    (None, None),
    (("",), None),
    ("", {}),
    ((), {}),
    ((), {0: ""}),
  ]
  for omit_aa, per_pos in empty_variants:
    sample_out = _run_stage(
      model,
      prep,
      "sample",
      num_samples=16,
      temperature=(0.1, 1.0),
      omit_aa=omit_aa,
      omit_aa_per_position=per_pos,
    )
    np.testing.assert_array_equal(sample_out["sequences"], base_sample["sequences"])
    np.testing.assert_array_equal(sample_out["energy"], base_sample["energy"])

    logits_out = _run_stage(
      model,
      prep,
      "score:logits",
      omit_aa=omit_aa,
      omit_aa_per_position=per_pos,
    )["logits"]
    np.testing.assert_array_equal(logits_out, base_logits)

    nll_out = _run_stage(
      model,
      prep,
      "score:nll",
      omit_aa=omit_aa,
      omit_aa_per_position=per_pos,
    )["nll"]
    np.testing.assert_array_equal(nll_out, base_nll)


def test_omit_aa_x_always_masked_in_sampling_and_explicit_x_masks_logits() -> None:
  """Sampling always excludes ``'X'`` via exact ``-inf`` masking; ``omit_aa=('X',)`` also masks logits."""
  model = _toy_potts_model()
  prep = _toy_caliby_fixture(6)
  opts = CalibyOptions(potts_sweeps=4)

  unmasked = _run_stage(model, prep, "sample", options=opts, num_samples=40, temperature=1.0)
  assert (unmasked["sequences"] == 20).sum() == 0

  masked = _run_stage(
    model,
    prep,
    "sample",
    options=opts,
    num_samples=40,
    temperature=1.0,
    omit_aa=("X",),
  )
  assert (masked["sequences"] == 20).sum() == 0
  logits = _run_stage(model, prep, "score:logits", options=opts, omit_aa=("X",))["logits"][0]
  assert np.all(np.isneginf(logits[:, 20]))


@pytest.mark.parametrize("bad_aa", ["Z", "B", "U", "O", "c", "1", "AZ"])
def test_omit_aa_invalid_code_raises(bad_aa: str) -> None:
  """Unknown amino acid letters fail loudly at load and stage construction."""
  model = _toy_potts_model()
  with pytest.raises(ValueError, match="omit amino acid"):
    CalibyDriver().load(SimpleNamespace(checkpoint_id="caliby", omit_aa=(bad_aa,)))
  with pytest.raises(ValueError, match="omit amino acid"):
    _CalibyStages(model, SimpleNamespace(omit_aa=(bad_aa,)), "sample")
  with pytest.raises(ValueError, match="omit amino acid"):
    _CalibyStages(model, SimpleNamespace(omit_aa_per_position={0: bad_aa}), "sample")


@pytest.mark.parametrize(
  ("omit_aa", "per_pos"),
  [
    ((_ALL_20_AAS,), None),
    ((AMINX21_ALPHABET,), None),
    (tuple(_ALL_20_AAS), None),
    ((), {2: _ALL_20_AAS}),
    (("ACDEFGHIKL",), {2: "MNPQRSTVWY"}),
  ],
  ids=[
    "all_20_packed",
    "all_21_with_x",
    "all_20_tuple",
    "all_20_per_position",
    "all_20_union",
  ],
)
def test_omit_aa_all_standard_aas_raises(
  omit_aa: tuple[str, ...],
  per_pos: dict[int, str] | None,
) -> None:
  """Omitting all 20 standard amino acids (globally, per-position, or via union) fails loudly."""
  model = _toy_potts_model()
  spec = SimpleNamespace(
    checkpoint_id="caliby",
    omit_aa=omit_aa,
    omit_aa_per_position=per_pos,
  )
  with pytest.raises(ValueError, match="all 20 standard amino acids"):
    CalibyDriver().load(spec)
  with pytest.raises(ValueError, match="all 20 standard amino acids"):
    _CalibyStages(model, spec, "sample")


def test_omit_aa_duplicates_and_19_plus_x_are_allowed() -> None:
  """Duplicate letters and 19 standard AAs + X still leave 1 standard AA allowed."""
  model = _toy_potts_model()
  prep = _toy_caliby_fixture(6)

  # 20 copies of 'C' only omits C, not all 20 AAs.
  dup_out = _run_stage(model, prep, "sample", num_samples=8, temperature=1.0, omit_aa=("C" * 20,))
  assert AMINX21_ALPHABET.index("C") not in set(dup_out["sequences"].reshape(-1).tolist())

  # 19 standard AAs + X leaves only Y.
  omit_19_and_x = "".join(ch for ch in _ALL_20_AAS if ch != "Y") + "X"
  y_idx = AMINX21_ALPHABET.index("Y")
  out = _run_stage(
    model,
    prep,
    "sample",
    options=CalibyOptions(potts_sweeps=4),
    num_samples=16,
    temperature=5.0,
    omit_aa=(omit_19_and_x,),
  )
  assert np.all(out["sequences"] == y_idx)


def test_omit_aa_per_position_out_of_range_raises() -> None:
  """Negative or >= L keys in ``omit_aa_per_position`` raise ``ValueError``."""
  model = _toy_potts_model()
  prep = _toy_caliby_fixture(6)

  with pytest.raises(ValueError, match="non-negative"):
    CalibyDriver().load(SimpleNamespace(checkpoint_id="caliby", omit_aa_per_position={-1: "C"}))
  with pytest.raises(ValueError, match="non-negative"):
    _run_stage(model, prep, "sample", omit_aa_per_position={-1: "C"})
  with pytest.raises(ValueError, match=r"outside 0\.\.5"):
    _run_stage(model, prep, "sample", omit_aa_per_position={6: "C"})
  with pytest.raises(ValueError, match=r"outside 0\.\.5"):
    _run_stage(model, prep, "score:logits", omit_aa_per_position={6: ""})
  with pytest.raises(ValueError, match=r"outside 0\.\.5"):
    _run_stage(model, prep, "score:energy", omit_aa_per_position={6: ""})

  base_energy = _run_stage(model, prep, "score:energy")["energy"]
  valid_omit_energy = _run_stage(model, prep, "score:energy", omit_aa=("C",))["energy"]
  np.testing.assert_array_equal(valid_omit_energy, base_energy)


def test_omit_aa_rejected_for_packer_checkpoint() -> None:
  """Packer checkpoints keep WT sequence fixed and explicitly refuse omit constraints."""
  packer = _toy_packer_model()
  with pytest.raises(ValueError, match="omit_aa"):
    CalibyDriver().load(SimpleNamespace(checkpoint_id="caliby_packer_010", omit_aa=("C",)))
  with pytest.raises(ValueError, match="omit_aa_per_position"):
    CalibyDriver().load(
      SimpleNamespace(checkpoint_id="caliby_packer_010", omit_aa_per_position={0: "C"}),
    )
  with pytest.raises(ValueError, match="omit_aa"):
    _CalibyStages(packer, SimpleNamespace(omit_aa=("C",)), "sample")


def test_omit_aa_end_to_end_with_sampling_specification() -> None:
  """``CalibyDriver.stages`` applies ``SamplingSpecification.omit_aa`` and ``omit_aa_per_position``."""
  model = _toy_potts_model()
  prep = _toy_caliby_fixture(6)
  drv = CalibyDriver()

  keep_a = "".join(ch for ch in _ALL_20_AAS if ch != "A")
  spec = SamplingSpecification(
    inputs=(),
    model_family="caliby",
    caliby=CalibyOptions(checkpoint_id="caliby", potts_sweeps=8),
    num_samples=24,
    temperature=1.0,
    omit_aa=("C", "W"),
    omit_aa_per_position={0: keep_a},
  )
  batch = FamilyBatch(
    input_indices=(0,),
    arrays={"prepared": (prep,)},
    skipped=(),
    lengths=(6,),
  )
  sample_stage = drv.stages(spec, "sample", model)
  out = sample_stage(
    batch,
    chunk_start=0,
    chunk_count=spec.num_samples,
    scalar_dropout=False,
    dropout_key=jax.random.PRNGKey(1),
  )
  seqs = np.asarray(out["sequences"])[0, :, 0, :]
  assert np.all(seqs[:, 0] == AMINX21_ALPHABET.index("A"))
  assert AMINX21_ALPHABET.index("C") not in set(seqs.reshape(-1).tolist())
  assert AMINX21_ALPHABET.index("W") not in set(seqs.reshape(-1).tolist())

  logits_stage = drv.stages(spec, "score:logits", model)
  logits = np.asarray(
    logits_stage(
      batch,
      chunk_start=0,
      chunk_count=1,
      scalar_dropout=False,
      dropout_key=jax.random.PRNGKey(1),
    )["logits"],
  )[0]
  assert np.all(np.isneginf(logits[:, AMINX21_ALPHABET.index("C")]))
  assert np.all(np.isneginf(logits[:, AMINX21_ALPHABET.index("W")]))
  assert np.isfinite(logits[0, AMINX21_ALPHABET.index("A")])
  assert np.all(np.isneginf(logits[0, 1:20]))
