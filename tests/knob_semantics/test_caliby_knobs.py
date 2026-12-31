# ruff: noqa: S101
"""Unit tests for Caliby knob semantics (Wave 2, Owner Decisions A5 & A6).

Covers all live knobs on ``CalibyOptions`` plus ``num_samples``:
- checkpoint_id
- ensemble_conformers
- ensemble_noise_std
- use_primary_res_type
- ensemble_ignore_res_idx_mismatch
- potts_proposal
- potts_sweeps
- potts_temperature
- temperature_init
- annealing_fraction
- regularization
- rejection_step
- packer_num_steps
- packer_step_scale
"""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.families.caliby.driver import (
  CalibyPrepared,
  _align_conformer_ensemble,
  _CalibyStages,
  _checkpoint_id,
  _potts_21_in_aminx_order,
)
from aminx.families.caliby.model import CalibyModel
from aminx.families.caliby.potts import aggregate_ensemble_potts_params, generate_gaussian_ensemble
from aminx.families.caliby.sidechain_diffusion import (
  CalibySidechainMLP,
  sample_sidechains_atom37,
)
from aminx.run.options import CalibyOptions
from aminx.run.specs import SamplingSpecification


def _toy_caliby_fixture(
  num_l: int = 6,
  *,
  coord_offset: float = 0.0,
  aatype_fill: int = 0,
  residue_idx: np.ndarray | None = None,
  pdb_res_id: np.ndarray | None = None,
  asym_id: np.ndarray | None = None,
) -> CalibyPrepared:
  """Construct a minimal synthetic CalibyPrepared fixture."""
  atom23_xyz = np.zeros((num_l, 23, 3), dtype=np.float32)
  for i in range(num_l):
    x = 3.8 * i + coord_offset
    atom23_xyz[i, 0] = [x - 1.2, 0.2, 0.0]  # N
    atom23_xyz[i, 1] = [x, 0.0, 0.0]  # CA
    atom23_xyz[i, 2] = [x + 1.2, 0.3, 0.1]  # C
    atom23_xyz[i, 3] = [x + 1.2, 1.4, 0.1]  # O

  atom23_mask = np.zeros((num_l, 23), dtype=np.float32)
  atom23_mask[:, :4] = 1.0
  token_mask = np.ones((num_l,), dtype=np.float32)
  res_idx = np.arange(num_l, dtype=np.int32) if residue_idx is None else residue_idx
  res_id = np.arange(1, num_l + 1, dtype=np.int32) if pdb_res_id is None else pdb_res_id
  token_idx = np.arange(num_l, dtype=np.int32)
  asym = np.zeros((num_l,), dtype=np.int32) if asym_id is None else asym_id
  entity_id = asym.copy()
  sym_id = np.zeros((num_l,), dtype=np.int32)
  aatype_aminx = np.full((num_l,), aatype_fill, dtype=np.int32)
  aatype_caliby = np.full((num_l,), aatype_fill, dtype=np.int32)
  cands = aatype_aminx[None, :]

  return CalibyPrepared(
    atom23_xyz=atom23_xyz,
    atom23_mask=atom23_mask,
    token_mask=token_mask,
    residue_idx=res_idx,
    token_idx=token_idx,
    asym_id=asym,
    entity_id=entity_id,
    sym_id=sym_id,
    aatype_aminx=aatype_aminx,
    aatype_caliby=aatype_caliby,
    candidate_sequences_aminx=cands,
    pdb_res_id=res_id,
  )


def _toy_potts_model() -> CalibyModel:
  """Construct a minimal CalibyModel."""
  return CalibyModel(
    num_encoder_layers=1,
    num_decoder_layers=1,
    key=jax.random.PRNGKey(42),
  )


def _toy_packer_model() -> CalibySidechainMLP:
  """Construct a minimal CalibySidechainMLP."""
  return CalibySidechainMLP(
    depth=1,
    num_encoder_layers=1,
    num_decoder_layers=1,
    key=jax.random.PRNGKey(42),
  )


def _sample(
  options: CalibyOptions,
  num_samples: int,
  *,
  temperature: float | None = None,
  num_l: int = 6,
  seed: int = 3,
) -> dict[str, np.ndarray]:
  """Run the real ``_CalibyStages`` sample path on the toy model and return numpy outputs."""
  prep = _toy_caliby_fixture(num_l)
  spec = SimpleNamespace(
    caliby=options,
    random_seed=seed,
    num_samples=num_samples,
    temperature=temperature,
    sequences_to_score=None,
  )
  stages = _CalibyStages(_toy_potts_model(), spec, "sample")
  batch = SimpleNamespace(arrays={"prepared": (prep,)})
  out = stages(
    batch,
    chunk_start=0,
    chunk_count=num_samples,
    scalar_dropout=False,
    dropout_key=jax.random.PRNGKey(0),
  )
  return {k: np.asarray(v) for k, v in out.items()}


def test_knob_semantics_caliby_checkpoint_id() -> None:
  """Caliby checkpoint_id resolution and conflict checking."""
  spec_default = SamplingSpecification(inputs="test.pdb")
  assert _checkpoint_id(spec_default) == "caliby"

  spec_top = SamplingSpecification(inputs="test.pdb", checkpoint_id="soluble_caliby")
  assert _checkpoint_id(spec_top) == "soluble_caliby"

  opt = CalibyOptions(checkpoint_id="caliby_distill")
  spec_opt = SamplingSpecification(inputs="test.pdb", model_family="caliby", caliby=opt)
  assert _checkpoint_id(spec_opt) == "caliby_distill"

  spec_agree = SamplingSpecification(
    inputs="test.pdb",
    model_family="caliby",
    checkpoint_id="caliby",
    caliby=CalibyOptions(checkpoint_id="caliby"),
  )
  assert _checkpoint_id(spec_agree) == "caliby"

  spec_conflict = SamplingSpecification(
    inputs="test.pdb",
    model_family="caliby",
    checkpoint_id="caliby",
    caliby=CalibyOptions(checkpoint_id="caliby_packer_010"),
  )
  with pytest.raises(ValueError, match="conflicting Caliby checkpoint ids"):
    _checkpoint_id(spec_conflict)


def test_knob_semantics_num_samples() -> None:
  """Upstream num_seqs_per_pdb draws N sequences; aminx num_samples is the N_samples axis."""
  opts = CalibyOptions(potts_sweeps=4)
  for n in (1, 3, 7):
    seqs = _sample(opts, n)["sequences"]
    assert seqs.shape == (1, n, 1, 6), seqs.shape  # (structures, N_samples, D_temp, L)
    assert (seqs == 20).sum() == 0, "X must never be drawn"


def test_knob_semantics_ensemble_conformers() -> None:
  """ensemble_conformers noises EVERY conformer including conformer 0 (#3242) and averages Potts params."""
  xyz = jnp.asarray(_toy_caliby_fixture(6).atom23_xyz)
  mask = jnp.asarray(_toy_caliby_fixture(6).atom23_mask)
  for c in (2, 5):
    ens = generate_gaussian_ensemble(
      xyz,
      mask,
      num_conformers=c,
      noise_std=0.3,
      key=jax.random.PRNGKey(0),
    )
    assert ens.shape[0] == c
    # Upstream parity (#3242): EVERY conformer including conformer 0 is noised when noise_std > 0.
    assert float(jnp.max(jnp.abs(ens[0] - xyz))) > 0.0
    assert float(jnp.max(jnp.abs(ens[1:] - xyz[None]))) > 0.0
    # Conformer 0 and conformer 1 receive independent perturbations.
    assert float(jnp.max(jnp.abs(ens[0] - ens[1]))) > 0.0

  # Aggregation is the arithmetic mean over conformers, as upstream's use_mean=True.
  h = jax.random.normal(jax.random.PRNGKey(1), (4, 6, 21))
  j = jax.random.normal(jax.random.PRNGKey(2), (4, 6, 6, 21, 21))
  h_m, j_m = aggregate_ensemble_potts_params(h, j)
  np.testing.assert_allclose(np.asarray(h_m), np.asarray(h).mean(0), rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(np.asarray(j_m), np.asarray(j).mean(0), rtol=1e-6, atol=1e-6)

  # ensemble_conformers == 1 disables the Gaussian ensemble path in the driver (single model call).
  model, prep = _toy_potts_model(), _toy_caliby_fixture(6)
  a = _potts_21_in_aminx_order(
    model,
    prep,
    CalibyOptions(ensemble_conformers=1, ensemble_noise_std=0.5),
    seed=1,
  )
  b = _potts_21_in_aminx_order(model, prep, CalibyOptions(), seed=1)
  np.testing.assert_array_equal(np.asarray(a[0]), np.asarray(b[0]))


def test_knob_semantics_ensemble_noise_std() -> None:
  """ensemble_noise_std is the std (Angstrom) of coordinate noise on all conformers; 0 disables."""
  n = 300
  xyz = jnp.zeros((n, 23, 3), dtype=jnp.float32)
  mask = jnp.ones((n, 23), dtype=jnp.float32)
  for std in (0.1, 0.5, 2.0):
    ens = generate_gaussian_ensemble(
      xyz,
      mask,
      num_conformers=2,
      noise_std=std,
      key=jax.random.PRNGKey(7),
    )
    emp_0 = float(jnp.std(ens[0]))
    emp_1 = float(jnp.std(ens[1]))
    assert abs(emp_0 - std) < 0.05 * std, (std, emp_0)
    assert abs(emp_1 - std) < 0.05 * std, (std, emp_1)
  masked = generate_gaussian_ensemble(
    xyz,
    mask.at[:, 5:].set(0.0),
    num_conformers=2,
    noise_std=1.0,
    key=jax.random.PRNGKey(7),
  )
  assert float(jnp.max(jnp.abs(masked[:, :, 5:]))) == 0.0, "absent atoms must stay unperturbed"

  model, prep = _toy_potts_model(), _toy_caliby_fixture(6)
  off = _potts_21_in_aminx_order(
    model,
    prep,
    CalibyOptions(ensemble_conformers=3, ensemble_noise_std=0.0),
    seed=1,
  )
  base = _potts_21_in_aminx_order(model, prep, CalibyOptions(), seed=1)
  np.testing.assert_array_equal(np.asarray(off[0]), np.asarray(base[0]))


def test_knob_semantics_use_primary_res_type() -> None:
  """use_primary_res_type=True copies primary residue types onto all conformers; False preserves each."""
  primary = _toy_caliby_fixture(6, coord_offset=0.0, aatype_fill=0)
  decoy = _toy_caliby_fixture(6, coord_offset=0.5, aatype_fill=5)

  aligned_primary = _align_conformer_ensemble(
    (primary, decoy),
    CalibyOptions(use_primary_res_type=True),
  )
  np.testing.assert_array_equal(aligned_primary[1].aatype_aminx, primary.aatype_aminx)
  np.testing.assert_array_equal(aligned_primary[1].aatype_caliby, primary.aatype_caliby)

  aligned_keep = _align_conformer_ensemble(
    (primary, decoy),
    CalibyOptions(use_primary_res_type=False),
  )
  np.testing.assert_array_equal(aligned_keep[1].aatype_aminx, decoy.aatype_aminx)
  np.testing.assert_array_equal(aligned_keep[1].aatype_caliby, decoy.aatype_caliby)


def test_knob_semantics_ensemble_ignore_res_idx_mismatch() -> None:
  """ensemble_ignore_res_idx_mismatch=False rejects misaligned conformers; True allows them."""
  primary = _toy_caliby_fixture(6, pdb_res_id=np.array([1, 2, 3, 4, 5, 6], dtype=np.int32))
  bad_res = _toy_caliby_fixture(6, pdb_res_id=np.array([1, 2, 3, 4, 5, 9], dtype=np.int32))
  bad_chain = _toy_caliby_fixture(6, asym_id=np.array([0, 0, 0, 1, 1, 1], dtype=np.int32))

  with pytest.raises(ValueError, match="Residue index mismatch"):
    _align_conformer_ensemble(
      (primary, bad_res),
      CalibyOptions(ensemble_ignore_res_idx_mismatch=False),
    )
  with pytest.raises(ValueError, match="Chain ID mismatch"):
    _align_conformer_ensemble(
      (primary, bad_chain),
      CalibyOptions(ensemble_ignore_res_idx_mismatch=False),
    )

  ok_res = _align_conformer_ensemble(
    (primary, bad_res),
    CalibyOptions(ensemble_ignore_res_idx_mismatch=True),
  )
  ok_chain = _align_conformer_ensemble(
    (primary, bad_chain),
    CalibyOptions(ensemble_ignore_res_idx_mismatch=True),
  )
  assert len(ok_res) == 2
  assert len(ok_chain) == 2


def test_knob_semantics_potts_proposal() -> None:
  """potts_proposal selects between 'dlmc' (default) and 'chromatic' Gibbs kernels."""
  assert CalibyOptions().potts_proposal == "dlmc"
  out_dlmc = _sample(CalibyOptions(potts_proposal="dlmc", potts_sweeps=8), 8)
  out_chrom = _sample(CalibyOptions(potts_proposal="chromatic", potts_sweeps=2), 8)
  assert out_dlmc["sequences"].shape == (1, 8, 1, 6)
  assert out_chrom["sequences"].shape == (1, 8, 1, 6)
  assert not np.array_equal(out_dlmc["sequences"], out_chrom["sequences"])
  with pytest.raises(ValueError, match="Unknown potts_proposal"):
    CalibyOptions(potts_proposal="bogus")  # type: ignore[arg-type]


def test_knob_semantics_potts_sweeps() -> None:
  """potts_sweeps controls the number of MCMC sweeps (upstream default 500)."""
  assert CalibyOptions().potts_sweeps == 500
  out_0 = _sample(CalibyOptions(potts_sweeps=0), 12)
  out_20 = _sample(CalibyOptions(potts_sweeps=20), 12)
  assert not np.array_equal(out_0["sequences"], out_20["sequences"])


def test_knob_semantics_potts_temperature() -> None:
  """potts_temperature controls terminal Potts sampling temperature (default 0.01)."""
  assert CalibyOptions().potts_temperature == 0.01
  cold = _sample(
    CalibyOptions(
      potts_sweeps=15,
      potts_temperature=0.01,
      temperature_init=0.01,
      annealing_fraction=0.0,
      regularization=None,
    ),
    24,
  )
  hot = _sample(
    CalibyOptions(
      potts_sweeps=15,
      potts_temperature=5.0,
      temperature_init=5.0,
      annealing_fraction=0.0,
      regularization=None,
    ),
    24,
  )
  assert float(np.mean(cold["energy"])) < float(np.mean(hot["energy"]))


def test_knob_semantics_temperature_init() -> None:
  """temperature_init sets the starting temperature of the linear annealing schedule."""
  assert CalibyOptions().temperature_init == 1.0
  low_init = _sample(
    CalibyOptions(potts_sweeps=10, potts_temperature=0.05, temperature_init=0.05),
    16,
  )
  high_init = _sample(
    CalibyOptions(potts_sweeps=10, potts_temperature=0.05, temperature_init=10.0),
    16,
  )
  assert not np.array_equal(low_init["sequences"], high_init["sequences"])


def test_knob_semantics_annealing_fraction() -> None:
  """annealing_fraction sets the fraction of MCMC steps spent annealing from T_init to T_final."""
  assert CalibyOptions().annealing_fraction == 0.8
  no_anneal = _sample(
    CalibyOptions(
      potts_sweeps=10,
      potts_temperature=0.01,
      temperature_init=5.0,
      annealing_fraction=0.0,
    ),
    16,
  )
  full_anneal = _sample(
    CalibyOptions(
      potts_sweeps=10,
      potts_temperature=0.01,
      temperature_init=5.0,
      annealing_fraction=1.0,
    ),
    16,
  )
  assert not np.array_equal(no_anneal["sequences"], full_anneal["sequences"])


def test_knob_semantics_regularization() -> None:
  """regularization='LCP' (default) vs None toggles Chroma LCP complexity penalty."""
  assert CalibyOptions().regularization == "LCP"
  # Use length 34 (> default LCP window w=30) so LCP coverage mask is active.
  out_lcp = _sample(
    CalibyOptions(potts_sweeps=10, regularization="LCP", potts_temperature=0.5),
    4,
    num_l=34,
  )
  out_none = _sample(
    CalibyOptions(potts_sweeps=10, regularization=None, potts_temperature=0.5),
    4,
    num_l=34,
  )
  assert not np.array_equal(out_lcp["sequences"], out_none["sequences"])
  with pytest.raises(ValueError, match="Unknown regularization"):
    CalibyOptions(regularization="invalid")  # type: ignore[arg-type]


def test_knob_semantics_rejection_step() -> None:
  """rejection_step toggles Metropolis-Hastings accept/reject during Potts MCMC (default False)."""
  assert CalibyOptions().rejection_step is False
  out_no_mh = _sample(
    CalibyOptions(
      potts_sweeps=15,
      potts_temperature=0.05,
      temperature_init=0.05,
      rejection_step=False,
    ),
    16,
  )
  out_mh = _sample(
    CalibyOptions(
      potts_sweeps=15,
      potts_temperature=0.05,
      temperature_init=0.05,
      rejection_step=True,
    ),
    16,
  )
  assert not np.array_equal(out_no_mh["sequences"], out_mh["sequences"])


def test_knob_semantics_packer_num_steps() -> None:
  """packer_num_steps controls deterministic Euler EDM ODE step count (upstream default 50)."""
  assert CalibyOptions().packer_num_steps == 50
  packer = _toy_packer_model()
  prep = _toy_caliby_fixture(6)
  key = jax.random.PRNGKey(303)

  xyz_2 = sample_sidechains_atom37(
    packer,
    jnp.asarray(prep.atom23_xyz),
    jnp.asarray(prep.atom23_mask),
    jnp.asarray(prep.token_mask),
    jnp.asarray(prep.residue_idx),
    jnp.asarray(prep.token_idx),
    jnp.asarray(prep.asym_id),
    jnp.asarray(prep.entity_id),
    jnp.asarray(prep.sym_id),
    jnp.asarray(prep.aatype_caliby),
    num_steps=2,
    key=key,
  )
  xyz_6 = sample_sidechains_atom37(
    packer,
    jnp.asarray(prep.atom23_xyz),
    jnp.asarray(prep.atom23_mask),
    jnp.asarray(prep.token_mask),
    jnp.asarray(prep.residue_idx),
    jnp.asarray(prep.token_idx),
    jnp.asarray(prep.asym_id),
    jnp.asarray(prep.entity_id),
    jnp.asarray(prep.sym_id),
    jnp.asarray(prep.aatype_caliby),
    num_steps=6,
    key=key,
  )

  assert xyz_2.shape == (6, 37, 3)
  assert xyz_6.shape == (6, 37, 3)
  diff = jnp.max(jnp.abs(xyz_2 - xyz_6))
  assert diff > 1e-4, f"packer_num_steps failed to alter packed Atom37 coordinates (diff={diff})"


def test_knob_semantics_packer_step_scale() -> None:
  """packer_step_scale scales the Euler ODE score step (upstream default 1.5)."""
  assert CalibyOptions().packer_step_scale == 1.5
  packer = _toy_packer_model()
  prep = _toy_caliby_fixture(6)
  key = jax.random.PRNGKey(808)

  xyz_scale15 = sample_sidechains_atom37(
    packer,
    jnp.asarray(prep.atom23_xyz),
    jnp.asarray(prep.atom23_mask),
    jnp.asarray(prep.token_mask),
    jnp.asarray(prep.residue_idx),
    jnp.asarray(prep.token_idx),
    jnp.asarray(prep.asym_id),
    jnp.asarray(prep.entity_id),
    jnp.asarray(prep.sym_id),
    jnp.asarray(prep.aatype_caliby),
    num_steps=4,
    step_scale=1.5,
    key=key,
  )
  xyz_scale05 = sample_sidechains_atom37(
    packer,
    jnp.asarray(prep.atom23_xyz),
    jnp.asarray(prep.atom23_mask),
    jnp.asarray(prep.token_mask),
    jnp.asarray(prep.residue_idx),
    jnp.asarray(prep.token_idx),
    jnp.asarray(prep.asym_id),
    jnp.asarray(prep.entity_id),
    jnp.asarray(prep.sym_id),
    jnp.asarray(prep.aatype_caliby),
    num_steps=4,
    step_scale=0.5,
    key=key,
  )

  assert xyz_scale15.shape == (6, 37, 3)
  diff = jnp.max(jnp.abs(xyz_scale15 - xyz_scale05))
  assert diff > 1e-4, f"packer_step_scale failed to alter Euler ODE updates (diff={diff})"
