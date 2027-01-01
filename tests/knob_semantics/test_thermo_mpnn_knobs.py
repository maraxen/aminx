# ruff: noqa: S101, SLF001
"""ThermoMPNN and ThermoMPNN-D knob semantics tests.

Tests the semantic behavior and plumbing of all ThermoMPNNOptions knobs:
1. `mode`: "single" vs "double" output structure.
2. `distance_threshold`: CA-CA distance thresholding for epistatic candidate pairs.
3. `ensemble`: averaging predictions across ensemble members vs single model.
4. `dtype` / `allow_float16`: float32 default, float16 refusal and explicit bypass warning.
5. `batch_size`: chunking of double-mutant pairs produces identical predictions.
6. `checkpoint_id`: architecture routing and distinct outputs between v1 and v2 models.
7. `chains`: restricting loaded/scored structure to listed chain IDs in requested order.
8. `threshold`: masking ddG predictions strictly above cutoff to NaN.
9. `ss_penalty`: upstream disulfide-breakage penalty (+2.0 kcal/mol for SG-SG in (0, 3.0) A).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT / "tests" / "families") not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT / "tests" / "families"))

from test_thermo_mpnn_parity import (
  _UBQ_PDB,
  _build_synthetic_v1_state_dict,
  _build_synthetic_v2_double_state_dict,
  _build_synthetic_v2_single_state_dict,
  _parse_pdb_backbone,
)

from aminx.families.thermo_mpnn import (
  ThermoMPNNEnsemble,
  convert_thermo_mpnn_double_state_dict,
  convert_thermo_mpnn_state_dict,
)
from aminx.families.thermo_mpnn import driver as thermo_driver_module
from aminx.host.family_runner import _check_chunk
from aminx.families.thermo_mpnn.driver import ThermoMPNNDriver
from aminx.families.thermo_mpnn.model import ThermoMPNNDouble
from aminx.families.thermo_mpnn.stats import pearson_r
from aminx.run.options import ThermoMPNNOptions


def test_knob_semantics_mode() -> None:
  """Mode knob toggles between single-mutant table and double-mutant Siamese predictions."""
  driver = ThermoMPNNDriver()
  coords, mask, residue_index, chain_index, sequence = _parse_pdb_backbone(_UBQ_PDB)
  sd_double = _build_synthetic_v2_double_state_dict()
  model = convert_thermo_mpnn_double_state_dict(sd_double)

  res_single = driver.score(
    model,
    coords,
    mask,
    residue_index,
    chain_index,
    sequence,
    options=ThermoMPNNOptions(mode="single"),
  )
  assert "ddg" in res_single
  assert "ddg_double" not in res_single
  assert "pair_indices" not in res_single
  assert res_single["ddg"].shape == (len(sequence), 21)

  res_double = driver.score(
    model,
    coords,
    mask,
    residue_index,
    chain_index,
    sequence,
    options=ThermoMPNNOptions(mode="double", distance_threshold=6.0),
  )
  assert "ddg" in res_double
  assert "ddg_double" in res_double
  assert "pair_indices" in res_double
  num_pairs = res_double["pair_indices"].shape[0]
  assert num_pairs > 0
  assert res_double["ddg_double"].shape == (num_pairs, 21, 21)


def test_knob_semantics_distance_threshold() -> None:
  """Tighter distance threshold selects a strict subset of candidate residue pairs."""
  driver = ThermoMPNNDriver()
  coords, mask, residue_index, chain_index, sequence = _parse_pdb_backbone(_UBQ_PDB)
  sd_double = _build_synthetic_v2_double_state_dict()
  model = convert_thermo_mpnn_double_state_dict(sd_double)

  res_tight = driver.score(
    model,
    coords,
    mask,
    residue_index,
    chain_index,
    sequence,
    options=ThermoMPNNOptions(mode="double", distance_threshold=4.0),
  )
  res_loose = driver.score(
    model,
    coords,
    mask,
    residue_index,
    chain_index,
    sequence,
    options=ThermoMPNNOptions(mode="double", distance_threshold=8.0),
  )

  pairs_tight = set(map(tuple, np.asarray(res_tight["pair_indices"]).tolist()))
  pairs_loose = set(map(tuple, np.asarray(res_loose["pair_indices"]).tolist()))

  assert len(pairs_tight) > 0
  assert len(pairs_loose) > len(pairs_tight)
  assert pairs_tight.issubset(pairs_loose)

  ca_coords = np.asarray(coords)[:, 1, :]
  for i, j in pairs_tight:
    dist = float(np.linalg.norm(ca_coords[i] - ca_coords[j]))
    assert dist <= 4.0


def test_knob_semantics_ensemble() -> None:
  """Ensemble=True averages all member models; ensemble=False uses only member 0."""
  driver = ThermoMPNNDriver()
  coords, mask, residue_index, chain_index, sequence = _parse_pdb_backbone(_UBQ_PDB)

  sd1 = _build_synthetic_v1_state_dict()
  rng2 = np.random.default_rng(202)
  sd2 = _build_synthetic_v1_state_dict()
  for k in sd2:
    if "weight" in k:
      sd2[k] = sd2[k] + rng2.standard_normal(sd2[k].shape).astype(np.float32) * 0.1

  m1 = convert_thermo_mpnn_state_dict(sd1)
  m2 = convert_thermo_mpnn_state_dict(sd2)
  ensemble = ThermoMPNNEnsemble(models=(m1, m2))

  pred1 = driver.score(m1, coords, mask, residue_index, chain_index, sequence)["ddg"]
  pred2 = driver.score(m2, coords, mask, residue_index, chain_index, sequence)["ddg"]
  assert not np.allclose(pred1, pred2, atol=1e-3)

  res_ens_true = driver.score(
    ensemble,
    coords,
    mask,
    residue_index,
    chain_index,
    sequence,
    options=ThermoMPNNOptions(ensemble=True),
  )
  expected_ens = (np.asarray(pred1) + np.asarray(pred2)) / 2.0
  np.testing.assert_allclose(res_ens_true["ddg"], expected_ens, atol=1e-5)

  res_ens_false = driver.score(
    ensemble,
    coords,
    mask,
    residue_index,
    chain_index,
    sequence,
    options=ThermoMPNNOptions(ensemble=False),
  )
  np.testing.assert_allclose(res_ens_false["ddg"], pred1, atol=1e-5)
  assert not np.allclose(res_ens_true["ddg"], res_ens_false["ddg"], atol=1e-3)


@pytest.mark.xfail(
  strict=False,
  reason="float16 fails the ThermoMPNN parity band on real weights: v1 run f12f3209 missed 1.5e-2 "
  "with 0.048; v2 run 18c1d29c ho1 d_ddg max-abs 0.3995 vs tolerance 0.1499. This synthetic-weight "
  "check does not reproduce that failure, so it may XPASS; it is not parity evidence either way.",
)
def test_knob_semantics_dtype_float16_band() -> None:
  """Float16 execution matches float32 within the 1.5e-2 band (xfail: the band fails on real weights)."""
  driver = ThermoMPNNDriver()
  coords, mask, residue_index, chain_index, sequence = _parse_pdb_backbone(_UBQ_PDB)
  sd = _build_synthetic_v1_state_dict()
  model = convert_thermo_mpnn_state_dict(sd)

  res_f32 = driver.score(
    model,
    coords,
    mask,
    residue_index,
    chain_index,
    sequence,
    options=ThermoMPNNOptions(dtype="float32"),
  )
  with pytest.warns(UserWarning, match="float16 is not validated"):
    res_f16 = driver.score(
      model,
      coords,
      mask,
      residue_index,
      chain_index,
      sequence,
      options=ThermoMPNNOptions(dtype="float16", allow_float16=True),
    )

  f32_ddg = np.asarray(res_f32["ddg"])
  f16_ddg = np.asarray(res_f16["ddg"])

  max_abs_diff = float(np.max(np.abs(f32_ddg - f16_ddg)))
  assert max_abs_diff < 1.5e-2
  assert max_abs_diff > 0.0

  assert pearson_r(f32_ddg, f16_ddg) > 0.999


def test_knob_semantics_dtype() -> None:
  """float32 is the default and float16 is refused without the explicit allow_float16 bypass."""
  driver = ThermoMPNNDriver()
  coords, mask, residue_index, chain_index, sequence = _parse_pdb_backbone(_UBQ_PDB)
  model = convert_thermo_mpnn_state_dict(_build_synthetic_v1_state_dict())
  args = (model, coords, mask, residue_index, chain_index, sequence)

  assert ThermoMPNNOptions().dtype == "float32"
  assert ThermoMPNNOptions().allow_float16 is False
  res = driver.score(*args, options=ThermoMPNNOptions(dtype="float32"))
  assert res["ddg"].dtype == jnp.float32

  with pytest.raises(ValueError, match="allow_float16"):
    ThermoMPNNOptions(dtype="float16")
  with pytest.raises(ValueError, match="allow_float16"):
    driver.score(*args, dtype="float16")


def test_knob_semantics_allow_float16() -> None:
  """allow_float16=True lets float16 run (with a UserWarning); it is inert for float32."""
  driver = ThermoMPNNDriver()
  coords, mask, residue_index, chain_index, sequence = _parse_pdb_backbone(_UBQ_PDB)
  model = convert_thermo_mpnn_state_dict(_build_synthetic_v1_state_dict())
  args = (model, coords, mask, residue_index, chain_index, sequence)

  opts = ThermoMPNNOptions(dtype="float16", allow_float16=True)
  assert opts.allow_float16 is True
  with pytest.warns(UserWarning, match="float16 is not validated"):
    via_options = driver.score(*args, options=opts)
  with pytest.warns(UserWarning, match="float16 is not validated"):
    via_kwarg = driver.score(*args, dtype="float16", allow_float16=True)
  np.testing.assert_array_equal(np.asarray(via_options["ddg"]), np.asarray(via_kwarg["ddg"]))

  with warnings.catch_warnings():
    warnings.simplefilter("error")
    f32_plain = driver.score(*args, options=ThermoMPNNOptions(dtype="float32"))
    f32_flag = driver.score(*args, options=ThermoMPNNOptions(dtype="float32", allow_float16=True))
  np.testing.assert_array_equal(np.asarray(f32_plain["ddg"]), np.asarray(f32_flag["ddg"]))


def test_knob_semantics_batch_size() -> None:
  """Batch_size chunks candidate pairs without altering double-mutant predictions."""
  driver = ThermoMPNNDriver()
  coords, mask, residue_index, chain_index, sequence = _parse_pdb_backbone(_UBQ_PDB)
  sd_double = _build_synthetic_v2_double_state_dict()
  model = convert_thermo_mpnn_double_state_dict(sd_double)

  res_chunked = driver.score(
    model,
    coords,
    mask,
    residue_index,
    chain_index,
    sequence,
    options=ThermoMPNNOptions(mode="double", distance_threshold=6.0, batch_size=2),
  )
  res_unchunked = driver.score(
    model,
    coords,
    mask,
    residue_index,
    chain_index,
    sequence,
    options=ThermoMPNNOptions(mode="double", distance_threshold=6.0, batch_size=500),
  )

  num_pairs = res_chunked["pair_indices"].shape[0]
  assert num_pairs > 4
  np.testing.assert_array_equal(res_chunked["pair_indices"], res_unchunked["pair_indices"])
  np.testing.assert_allclose(res_chunked["ddg_double"], res_unchunked["ddg_double"], atol=1e-5)


@pytest.fixture
def routed_loaders(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
  """Swap the checkpoint loaders for synthetic-weight fakes that record ``(kind, id)`` per call."""
  calls: list[tuple[str, str]] = []

  def _single(checkpoint_id: str, *, local_path: object = None, key: object = None) -> eqx.Module:
    del local_path, key
    calls.append(("single", checkpoint_id))
    sd = (
      _build_synthetic_v1_state_dict()
      if "v1" in checkpoint_id
      else _build_synthetic_v2_single_state_dict()
    )
    return convert_thermo_mpnn_state_dict(sd)

  def _double(checkpoint_id: str, *, local_path: object = None, key: object = None) -> eqx.Module:
    del local_path, key
    calls.append(("double", checkpoint_id))
    return convert_thermo_mpnn_double_state_dict(_build_synthetic_v2_double_state_dict())

  monkeypatch.setattr(thermo_driver_module, "load_thermo_mpnn_checkpoint", _single)
  monkeypatch.setattr(thermo_driver_module, "load_thermo_mpnn_double_checkpoint", _double)
  return calls


def test_knob_semantics_checkpoint_id(routed_loaders: list[tuple[str, str]]) -> None:
  """checkpoint_id resolves option > spec.checkpoint_id > default and drives load, stages and schema."""
  driver = ThermoMPNNDriver()

  def _spec(spec_id: str | None, opts: ThermoMPNNOptions | None) -> SimpleNamespace:
    return SimpleNamespace(checkpoint_id=spec_id, thermompnn=opts, model_local_path=None)

  # Layer 3: nothing set anywhere -> v1 default, single-mutant outputs only.
  spec = _spec(None, None)
  model = driver.load(spec)
  assert routed_loaders[-1] == ("single", "thermo_mpnn_v1_default")
  assert not driver.stages(spec, "score:ddg", model)._double_mutant
  assert "ddg_double" not in driver.result_schema(spec, "score:ddg")

  # Layer 2: spec.checkpoint_id with a default-valued options block (used to be shadowed by v1).
  spec = _spec("thermo_mpnn_v2_ens1", ThermoMPNNOptions())
  model = driver.load(spec)
  assert routed_loaders[-1] == ("single", "thermo_mpnn_v2_ens1")
  assert not driver.stages(spec, "score:ddg", model)._double_mutant
  assert "ddg_double" not in driver.result_schema(spec, "score:ddg")

  # Layer 2 with a ThermoMPNN-D id: loads the double model and both stage and schema go double.
  spec = _spec("thermo_mpnn_d_ens1", None)
  model = driver.load(spec)
  assert routed_loaders[-1] == ("double", "thermo_mpnn_d_ens1")
  assert isinstance(model, ThermoMPNNDouble)
  assert driver.stages(spec, "score:ddg", model)._double_mutant
  schema = driver.result_schema(spec, "score:ddg")
  assert "ddg_double" in schema
  assert schema["ddg_double"].attrs["ddg_double_method"] == "epistatic"

  # Ensemble id routes to three double members.
  n_before = len(routed_loaders)
  spec = _spec("thermo_mpnn_d_ensemble", None)
  driver.load(spec)
  assert routed_loaders[n_before:] == [("double", cid) for cid in thermo_driver_module.V2_DOUBLE_ENSEMBLE_IDS]

  # Layer 1: explicit option beats spec.checkpoint_id in both directions.
  spec = _spec("thermo_mpnn_v2_ens1", ThermoMPNNOptions(checkpoint_id="thermo_mpnn_d_ens2"))
  driver.load(spec)
  assert routed_loaders[-1] == ("double", "thermo_mpnn_d_ens2")
  assert "ddg_double" in driver.result_schema(spec, "score:ddg")

  spec = _spec("thermo_mpnn_d_ens1", ThermoMPNNOptions(checkpoint_id="thermo_mpnn_v1_default"))
  model = driver.load(spec)
  assert routed_loaders[-1] == ("single", "thermo_mpnn_v1_default")
  assert not isinstance(model, ThermoMPNNDouble)
  assert "ddg_double" not in driver.result_schema(spec, "score:ddg")


def test_knob_semantics_mode_and_dtype_validation() -> None:
  """Unknown mode or dtype values are rejected instead of silently accepted."""
  driver = ThermoMPNNDriver()
  coords, mask, residue_index, chain_index, sequence = _parse_pdb_backbone(_UBQ_PDB)
  model = convert_thermo_mpnn_state_dict(_build_synthetic_v1_state_dict())

  with pytest.raises(ValueError, match="mode"):
    driver.score(model, coords, mask, residue_index, chain_index, sequence, mode="doubel")
  with pytest.raises(ValueError, match="dtype"):
    driver.score(model, coords, mask, residue_index, chain_index, sequence, dtype="fp16")
  with pytest.raises(ValueError, match="mode"):
    ThermoMPNNOptions(mode="doubel")  # type: ignore[arg-type]
  with pytest.raises(ValueError, match="dtype"):
    ThermoMPNNOptions(dtype="fp16")  # type: ignore[arg-type]


def test_knob_semantics_double_model_default_outputs() -> None:
  """A ThermoMPNNDouble model with default arguments returns ddg, ddg_double and pair_indices."""
  driver = ThermoMPNNDriver()
  coords, mask, residue_index, chain_index, sequence = _parse_pdb_backbone(_UBQ_PDB)
  model = convert_thermo_mpnn_double_state_dict(_build_synthetic_v2_double_state_dict())

  res = driver.score(model, coords, mask, residue_index, chain_index, sequence)
  assert "ddg" in res
  assert "ddg_double" in res
  assert "pair_indices" in res
  num_pairs = res["pair_indices"].shape[0]
  assert num_pairs > 0
  assert res["ddg_double"].shape == (num_pairs, 21, 21)


def test_knob_semantics_no_pairs_within_threshold() -> None:
  """No residue pair within distance_threshold gives zero epistatic pairs, not adjacent pairs."""
  driver = ThermoMPNNDriver()
  coords, mask, residue_index, chain_index, sequence = _parse_pdb_backbone(_UBQ_PDB)
  model = convert_thermo_mpnn_double_state_dict(_build_synthetic_v2_double_state_dict())

  res = driver.score(
    model,
    coords,
    mask,
    residue_index,
    chain_index,
    sequence,
    options=ThermoMPNNOptions(mode="double", distance_threshold=3.0),
  )
  assert np.asarray(res["pair_indices"]).shape == (0, 2)
  assert np.asarray(res["ddg_double"]).shape == (0, 21, 21)


def test_knob_semantics_additive_double_for_single_model() -> None:
  """Single-mutant model with mode='double' returns s_i + s_j and says so in the schema."""
  driver = ThermoMPNNDriver()
  coords, mask, residue_index, chain_index, sequence = _parse_pdb_backbone(_UBQ_PDB)
  model = convert_thermo_mpnn_state_dict(_build_synthetic_v2_single_state_dict())

  res = driver.score(
    model,
    coords,
    mask,
    residue_index,
    chain_index,
    sequence,
    options=ThermoMPNNOptions(mode="double", distance_threshold=6.0),
  )
  pairs = np.asarray(res["pair_indices"])
  ddg = np.asarray(res["ddg"])
  assert pairs.shape[0] > 0
  expected = ddg[pairs[:, 0], :, None] + ddg[pairs[:, 1], None, :]
  np.testing.assert_allclose(np.asarray(res["ddg_double"]), expected, atol=1e-5)

  spec = SimpleNamespace(
    checkpoint_id="thermo_mpnn_v2_ens1",
    thermompnn=ThermoMPNNOptions(mode="double"),
    model_local_path=None,
  )
  schema = driver.result_schema(spec, "score:ddg")
  assert schema["ddg_double"].attrs["ddg_double_method"] == "additive"


def test_knob_semantics_float16_passes_result_schema() -> None:
  """float16 stage output goes through the family_runner schema check (float32 declared)."""
  driver = ThermoMPNNDriver()
  spec = SimpleNamespace(
    checkpoint_id="thermo_mpnn_v1_default",
    thermompnn=ThermoMPNNOptions(dtype="float16", allow_float16=True),
    model_local_path=None,
  )
  model = convert_thermo_mpnn_state_dict(_build_synthetic_v1_state_dict())
  stages = driver.stages(spec, "score:ddg", model)
  batch = driver.collate_batch((driver.prepare_structure(_UBQ_PDB),), input_indices=(0,))
  with pytest.warns(UserWarning, match="float16 is not validated"):
    produced = dict(
      stages(
        batch,
        chunk_start=0,
        chunk_count=1,
        scalar_dropout=False,
        dropout_key=jax.random.PRNGKey(0),
      ),
    )
  schema = driver.result_schema(spec, "score:ddg")
  # Mirror family_runner._consume_batch: single-structure output gains the leading axis.
  leading = {
    name: np.asarray(value)[None, ...]
    if np.asarray(value).ndim == len(schema[name].dims)
    else np.asarray(value)
    for name, value in produced.items()
  }
  _check_chunk(leading, schema, n_structures=1)
  assert np.asarray(produced["ddg"]).dtype == np.float32


def test_pearson_r_zero_variance_is_nan() -> None:
  """A constant output has undefined correlation: NaN, never 1.0, so it cannot pass an r gate."""
  ramp = np.arange(12, dtype=np.float64)
  assert np.isnan(pearson_r(np.ones(12), ramp))
  assert np.isnan(pearson_r(ramp, np.full(12, 3.0)))
  assert pearson_r(ramp, 2.0 * ramp + 1.0) == pytest.approx(1.0)


def test_knob_semantics_double_model_forces_double_without_options() -> None:
  """Without options, a ThermoMPNNDouble model gives double output even when double_mutant=False."""
  driver = ThermoMPNNDriver()
  coords, mask, residue_index, chain_index, sequence = _parse_pdb_backbone(_UBQ_PDB)
  model = convert_thermo_mpnn_double_state_dict(_build_synthetic_v2_double_state_dict())

  res = driver.score(
    model,
    coords,
    mask,
    residue_index,
    chain_index,
    sequence,
    double_mutant=False,
  )
  assert "ddg_double" in res
  assert res["ddg_double"].shape[1:] == (21, 21)


def test_checkpoint_double_predicate_is_shared_by_load_and_schema(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A local .pt id containing 'double' routes to the double loader and the schema agrees."""
  driver = ThermoMPNNDriver()
  routed: list[str] = []
  monkeypatch.setattr(
    thermo_driver_module,
    "load_thermo_mpnn_double_pt",
    lambda path, *, key=None: routed.append(f"double:{path.name}") or "double-model",
  )
  monkeypatch.setattr(
    thermo_driver_module,
    "load_thermo_mpnn_pt",
    lambda path, *, key=None: routed.append(f"single:{path.name}") or "single-model",
  )
  assert thermo_driver_module._is_double_checkpoint("thermo_mpnn_double_custom")
  assert driver.load_model("thermo_mpnn_double_custom", local_path="w.pt") == "double-model"
  assert driver.load_model("thermo_mpnn_v1_default", local_path="w.pt") == "single-model"
  assert routed == ["double:w.pt", "single:w.pt"]

  spec = SimpleNamespace(
    checkpoint_id="thermo_mpnn_double_custom",
    thermompnn=None,
    model_local_path=None,
  )
  assert "ddg_double" in driver.result_schema(spec, "score:ddg")


def test_knob_semantics_mixed_pair_counts_in_one_batch() -> None:
  """A batch whose items have P>0 and P=0 pairs pads the pair axis instead of failing."""
  driver = ThermoMPNNDriver()
  spec = SimpleNamespace(
    checkpoint_id="thermo_mpnn_d_ens1",
    thermompnn=ThermoMPNNOptions(mode="double", distance_threshold=6.0),
    model_local_path=None,
  )
  model = convert_thermo_mpnn_double_state_dict(_build_synthetic_v2_double_state_dict())
  item_close = driver.prepare_structure(_UBQ_PDB)
  item_far = dict(item_close)
  item_far["coords"] = np.asarray(item_close["coords"]) * 10.0  # no CA-CA pair within 6 A
  batch = driver.collate_batch((item_close, item_far), input_indices=(0, 1))
  stages = driver.stages(spec, "score:ddg", model)
  produced = dict(
    stages(
      batch,
      chunk_start=0,
      chunk_count=2,
      scalar_dropout=False,
      dropout_key=jax.random.PRNGKey(0),
    ),
  )
  pairs = np.asarray(produced["pair_indices"])
  doubles = np.asarray(produced["ddg_double"])
  n_close = int(np.sum(pairs[0, :, 0] >= 0))
  assert n_close > 0
  assert pairs.shape == (2, n_close, 2)
  assert doubles.shape == (2, n_close, 21, 21)
  assert np.all(pairs[1] == -1)
  assert np.all(np.isnan(doubles[1]))
  assert np.all(np.isfinite(doubles[0]))


def test_knob_semantics_zero_pairs_through_write_outputs(tmp_path: Path) -> None:
  """P=0 outputs survive write_outputs with the declared (0, 21, 21) and (0, 2) shapes."""
  driver = ThermoMPNNDriver()
  results = {
    "ddg": np.zeros((5, 21), dtype=np.float32),
    "ddg_double": np.zeros((0, 21, 21), dtype=np.float32),
    "pair_indices": np.zeros((0, 2), dtype=np.int32),
  }
  out = driver.write_outputs(tmp_path / "zero_pairs", results)
  npy = out / "ddg_double.npy"
  if npy.exists():  # zarr absent: the documented .npy fallback
    assert np.load(npy).shape == (0, 21, 21)
    assert np.load(out / "pair_indices.npy").shape == (0, 2)
  else:
    zarr = pytest.importorskip("zarr")
    group = zarr.open_group(str(out), mode="r")
    assert group["ddg_double"].shape == (0, 21, 21)
    assert group["pair_indices"].shape == (0, 2)


def _float_warnings(record: list[warnings.WarningMessage]) -> list[str]:
  """Messages of the float16 'not validated' warning among ``record``."""
  return [str(w.message) for w in record if "float16 is not validated" in str(w.message)]


def test_knob_semantics_float16_warns_once_per_score_call() -> None:
  """Selecting float16 warns on each score() call, with the sidecar and run id cited."""
  driver = ThermoMPNNDriver()
  coords, mask, residue_index, chain_index, sequence = _parse_pdb_backbone(_UBQ_PDB)
  model = convert_thermo_mpnn_state_dict(_build_synthetic_v1_state_dict())
  with warnings.catch_warnings(record=True) as record:
    warnings.simplefilter("always")
    driver.score(
      model,
      coords,
      mask,
      residue_index,
      chain_index,
      sequence,
      options=ThermoMPNNOptions(dtype="float16", allow_float16=True),
    )
  messages = _float_warnings(record)
  assert len(messages) == 1
  assert "thermo_mpnn_driver_f16_v2.bth.toml" in messages[0]
  assert "18c1d29c" in messages[0]
  assert "grow with system size" in messages[0]


def test_knob_semantics_float32_and_float64_do_not_warn() -> None:
  """float32 (the default) and float64 selections emit no float16 warning."""
  driver = ThermoMPNNDriver()
  coords, mask, residue_index, chain_index, sequence = _parse_pdb_backbone(_UBQ_PDB)
  model = convert_thermo_mpnn_state_dict(_build_synthetic_v1_state_dict())
  with warnings.catch_warnings(record=True) as record:
    warnings.simplefilter("always")
    driver.score(model, coords, mask, residue_index, chain_index, sequence)
    driver.score(
      model,
      coords,
      mask,
      residue_index,
      chain_index,
      sequence,
      options=ThermoMPNNOptions(dtype="float32"),
    )
  assert _float_warnings(record) == []
  with pytest.raises(ValueError, match="dtype"):
    driver.score(model, coords, mask, residue_index, chain_index, sequence, dtype="float64")


def _write_two_chain_disulfide_pdb(path: Path) -> Path:
  """Write a compact two-chain PDB with one intra-chain disulfide (SG-SG = 2.05 A) and one free CYS."""
  lines: list[str] = []
  serial = 1

  def _add_atom(atom: str, resname: str, chain: str, resseq: int, xyz: tuple[float, float, float]) -> None:
    nonlocal serial
    x, y, z = xyz
    elem = atom[0]
    lines.append(
      f"ATOM  {serial:5d}  {atom:<3s} {resname:>3s} {chain:1s}{resseq:4d}    "
      f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           {elem:>1s}"
    )
    serial += 1

  # Chain A: 5 residues. Res 1 (CYS) and Res 2 (CYS) form a disulfide (SG-SG = 2.05 A).
  # Res 4 (CYS) is a free cysteine (SG > 10 A from any other SG).
  chain_a_spec = [
    ("CYS", 1, (0.0, 0.0, 0.0), (1.0, 2.0, 0.0)),
    ("CYS", 2, (3.8, 0.0, 0.0), (3.05, 2.0, 0.0)),
    ("ALA", 3, (7.6, 0.0, 0.0), None),
    ("CYS", 4, (11.4, 0.0, 0.0), (14.5, 4.0, 0.0)),
    ("GLY", 5, (15.2, 0.0, 0.0), None),
  ]
  for resname, resseq, (bx, by, bz), sg in chain_a_spec:
    _add_atom("N", resname, "A", resseq, (bx, by, bz))
    _add_atom("CA", resname, "A", resseq, (bx + 1.46, by, bz))
    _add_atom("C", resname, "A", resseq, (bx + 2.01, by + 1.42, bz))
    _add_atom("O", resname, "A", resseq, (bx + 1.25, by + 2.39, bz))
    if sg is not None:
      _add_atom("CB", resname, "A", resseq, (bx + 1.46, by + 1.2, bz + 0.8))
      _add_atom("SG", resname, "A", resseq, sg)
  lines.append("TER")

  # Chain B: 4 residues positioned close enough to interact with chain A in full-complex scoring.
  chain_b_spec = [
    ("VAL", 1, (0.0, 0.0, 5.0)),
    ("LEU", 2, (3.8, 0.0, 5.0)),
    ("ILE", 3, (7.6, 0.0, 5.0)),
    ("SER", 4, (11.4, 0.0, 5.0)),
  ]
  for resname, resseq, (bx, by, bz) in chain_b_spec:
    _add_atom("N", resname, "B", resseq, (bx, by, bz))
    _add_atom("CA", resname, "B", resseq, (bx + 1.46, by, bz))
    _add_atom("C", resname, "B", resseq, (bx + 2.01, by + 1.42, bz))
    _add_atom("O", resname, "B", resseq, (bx + 1.25, by + 2.39, bz))
  lines.append("TER")
  lines.append("END")
  path.write_text("\n".join(lines) + "\n", encoding="utf-8")
  return path


def test_knob_semantics_chains(tmp_path: Path) -> None:
  """chains restricts loaded/scored residues to the requested chains in order and rejects unknown chains."""
  pdb = _write_two_chain_disulfide_pdb(tmp_path / "two_chain.pdb")
  driver = ThermoMPNNDriver()
  model = convert_thermo_mpnn_state_dict(_build_synthetic_v1_state_dict())

  assert ThermoMPNNOptions().chains is None
  assert ThermoMPNNOptions(chains=["B", "A"]).chains == ("B", "A")
  with pytest.raises(TypeError, match="chains"):
    ThermoMPNNOptions(chains="A")  # type: ignore[arg-type]

  # Unset reads chain A for a v1 checkpoint (ThermoMPNN analysis/custom_inference.py --chain "A").
  assert driver.prepare_structure(pdb)["chain_ids"] == ("A",)

  full = driver.prepare_structure(pdb, chains=("A", "B"))
  assert full["length"] == 9
  assert full["chain_ids"] == ("A", "B")

  only_a = driver.prepare_structure(pdb, chains=("A",))
  assert only_a["length"] == 5
  assert only_a["chain_ids"] == ("A",)
  assert np.all(only_a["chain_index"] == 0)

  only_b = driver.prepare_structure(pdb, chains=("B",))
  assert only_b["length"] == 4
  assert only_b["chain_ids"] == ("B",)
  assert np.all(only_b["chain_index"] == 0)

  reordered = driver.prepare_structure(pdb, chains=("B", "A"))
  assert reordered["length"] == 9
  assert reordered["chain_ids"] == ("B", "A")
  np.testing.assert_array_equal(reordered["chain_index"][:4], 0)
  np.testing.assert_array_equal(reordered["chain_index"][4:], 1)

  with pytest.raises(ValueError, match=r"\['Z'\] absent"):
    driver.prepare_structure(pdb, chains=("Z",))

  # End-to-end batches() -> stages() with options.chains=("B",) matches direct score() chain filtering
  # and differs from slicing the full two-chain complex (because chain A is removed from the graph).
  spec_b = SimpleNamespace(
    inputs=str(pdb),
    checkpoint_id="thermo_mpnn_v1_default",
    thermompnn=ThermoMPNNOptions(chains=("B",)),
    model_local_path=None,
  )
  batch_b = next(driver.batches(spec_b))
  assert batch_b.lengths == (4,)
  stages_b = driver.stages(spec_b, "score:ddg", model)
  out_stages_b = stages_b(
    batch_b,
    chunk_start=0,
    chunk_count=1,
    scalar_dropout=False,
    dropout_key=jax.random.PRNGKey(0),
  )
  out_score_b = driver.score(
    model,
    full["coords"],
    full["mask"],
    full["residue_index"],
    full["chain_index"],
    full["sequence"],
    chain_ids=full["chain_ids"],
    options=ThermoMPNNOptions(chains=("B",)),
  )
  assert out_stages_b["ddg"].shape == (4, 21)
  np.testing.assert_allclose(out_stages_b["ddg"], out_score_b["ddg"], atol=1e-6)

  out_full = driver.score(
    model,
    full["coords"],
    full["mask"],
    full["residue_index"],
    full["chain_index"],
    full["sequence"],
  )
  assert out_full["ddg"].shape == (9, 21)
  assert not np.allclose(out_stages_b["ddg"], out_full["ddg"][5:], atol=1e-4)

  # Direct score() with chains but no chain_ids must fail loudly instead of silently ignoring chains.
  with pytest.raises(ValueError, match="chain_ids"):
    driver.score(
      model,
      full["coords"],
      full["mask"],
      full["residue_index"],
      full["chain_index"],
      full["sequence"],
      options=ThermoMPNNOptions(chains=("A",)),
    )


def test_knob_semantics_threshold() -> None:
  """threshold masks ddG entries strictly greater than the cutoff to NaN while preserving shapes."""
  driver = ThermoMPNNDriver()
  coords, mask, residue_index, chain_index, sequence = _parse_pdb_backbone(_UBQ_PDB)
  model_single = convert_thermo_mpnn_state_dict(_build_synthetic_v1_state_dict())
  model_double = convert_thermo_mpnn_double_state_dict(_build_synthetic_v2_double_state_dict())

  assert ThermoMPNNOptions().threshold is None
  with pytest.raises(ValueError, match="NaN"):
    ThermoMPNNOptions(threshold=float("nan"))

  raw_single = np.asarray(
    driver.score(
      model_single,
      coords,
      mask,
      residue_index,
      chain_index,
      sequence,
      options=ThermoMPNNOptions(threshold=None),
    )["ddg"]
  )
  assert np.all(np.isfinite(raw_single))

  cutoff = float(np.median(raw_single))
  filt_single = np.asarray(
    driver.score(
      model_single,
      coords,
      mask,
      residue_index,
      chain_index,
      sequence,
      options=ThermoMPNNOptions(threshold=cutoff),
    )["ddg"]
  )
  assert filt_single.shape == raw_single.shape
  assert filt_single.dtype == np.float32
  keep = raw_single <= cutoff
  drop = raw_single > cutoff
  assert int(np.sum(keep)) > 0
  assert int(np.sum(drop)) > 0
  np.testing.assert_allclose(filt_single[keep], raw_single[keep], atol=1e-6)
  assert np.all(np.isnan(filt_single[drop]))

  # Double mode: both ddg and ddg_double honor threshold.
  raw_double = driver.score(
    model_double,
    coords,
    mask,
    residue_index,
    chain_index,
    sequence,
    options=ThermoMPNNOptions(mode="double", distance_threshold=6.0, threshold=None),
  )
  raw_d = np.asarray(raw_double["ddg_double"])
  d_cutoff = float(np.median(raw_d))
  filt_double = driver.score(
    model_double,
    coords,
    mask,
    residue_index,
    chain_index,
    sequence,
    options=ThermoMPNNOptions(mode="double", distance_threshold=6.0, threshold=d_cutoff),
  )
  filt_d = np.asarray(filt_double["ddg_double"])
  assert filt_d.shape == raw_d.shape
  d_keep = raw_d <= d_cutoff
  d_drop = raw_d > d_cutoff
  assert int(np.sum(d_keep)) > 0
  assert int(np.sum(d_drop)) > 0
  np.testing.assert_allclose(filt_d[d_keep], raw_d[d_keep], atol=1e-6)
  assert np.all(np.isnan(filt_d[d_drop]))


def test_knob_semantics_ss_penalty(tmp_path: Path) -> None:
  """ss_penalty adds +2.0 kcal/mol to non-WT mutations at SG-SG < 3.0 A disulfide sites (OR in double mode)."""
  pdb = _write_two_chain_disulfide_pdb(tmp_path / "disulfide.pdb")
  driver = ThermoMPNNDriver()
  prepared = driver.prepare_structure(pdb, chains=("A",))
  model_single = convert_thermo_mpnn_state_dict(_build_synthetic_v1_state_dict())
  model_double = convert_thermo_mpnn_double_state_dict(_build_synthetic_v2_double_state_dict())

  assert ThermoMPNNOptions().ss_penalty is False
  with pytest.raises(TypeError, match="ss_penalty"):
    ThermoMPNNOptions(ss_penalty="yes")  # type: ignore[arg-type]

  # Residues 0 and 1 are disulfide CYS (SG-SG = 2.05 A); residue 3 is a free CYS (SG > 10 A away).
  detected = thermo_driver_module._detect_disulfide_mask(prepared["sg_coords"], prepared["mask"])
  np.testing.assert_array_equal(detected, np.array([True, True, False, False, False]))

  # Boundary check: SG-SG == 3.0 A is NOT strictly < 3.0 A (upstream: (dist < 3) & (dist > 0)).
  boundary_sg = np.full((3, 3), np.nan, dtype=np.float32)
  boundary_sg[0] = (0.0, 0.0, 0.0)
  boundary_sg[1] = (3.0, 0.0, 0.0)
  np.testing.assert_array_equal(
    thermo_driver_module._detect_disulfide_mask(boundary_sg, np.ones(3)),
    np.array([False, False, False]),
  )

  # Single mode: +2.0 for non-WT mutations at positions 0 and 1, 0.0 for WT self-mutation and non-SS sites.
  base_s = np.asarray(
    driver.score(
      model_single,
      prepared["coords"],
      prepared["mask"],
      prepared["residue_index"],
      prepared["chain_index"],
      prepared["sequence"],
      sg_coords=prepared["sg_coords"],
      options=ThermoMPNNOptions(ss_penalty=False),
    )["ddg"]
  )
  pen_s = np.asarray(
    driver.score(
      model_single,
      prepared["coords"],
      prepared["mask"],
      prepared["residue_index"],
      prepared["chain_index"],
      prepared["sequence"],
      sg_coords=prepared["sg_coords"],
      options=ThermoMPNNOptions(ss_penalty=True),
    )["ddg"]
  )
  diff_s = pen_s - base_s
  cys_idx = int(prepared["sequence"][0])
  for pos in (0, 1):
    assert pen_s[pos, cys_idx] == pytest.approx(0.0, abs=1e-6)
    for aa in range(21):
      expected = 0.0 if aa == cys_idx else 2.0
      assert diff_s[pos, aa] == pytest.approx(expected, abs=1e-5)
  for pos in (2, 3, 4):
    np.testing.assert_allclose(diff_s[pos], 0.0, atol=1e-6)

  # Double mode (both epistatic ThermoMPNNDouble and additive single model):
  # Logical OR across pos1 and pos2 -> mutating both disulfide cysteines adds +2.0 ONCE, not +4.0.
  explicit_pairs = jnp.asarray([[0, 1], [0, 2], [2, 3]], dtype=jnp.int32)
  for mdl in (model_double, model_single):
    base_d = np.asarray(
      driver.score(
        mdl,
        prepared["coords"],
        prepared["mask"],
        prepared["residue_index"],
        prepared["chain_index"],
        prepared["sequence"],
        pair_indices=explicit_pairs,
        sg_coords=prepared["sg_coords"],
        options=ThermoMPNNOptions(mode="double", ss_penalty=False),
      )["ddg_double"]
    )
    pen_d = np.asarray(
      driver.score(
        mdl,
        prepared["coords"],
        prepared["mask"],
        prepared["residue_index"],
        prepared["chain_index"],
        prepared["sequence"],
        pair_indices=explicit_pairs,
        sg_coords=prepared["sg_coords"],
        options=ThermoMPNNOptions(mode="double", ss_penalty=True),
      )["ddg_double"]
    )
    diff_d = pen_d - base_d
    non_cys_aa = (cys_idx + 1) % 20
    # Pair (0, 1): both disulfide CYS.
    assert diff_d[0, cys_idx, cys_idx] == pytest.approx(0.0, abs=1e-5)
    assert diff_d[0, non_cys_aa, cys_idx] == pytest.approx(2.0, abs=1e-5)
    assert diff_d[0, cys_idx, non_cys_aa] == pytest.approx(2.0, abs=1e-5)
    assert diff_d[0, non_cys_aa, non_cys_aa] == pytest.approx(2.0, abs=1e-5)
    # Pair (0, 2): pos 0 disulfide, pos 2 non-disulfide.
    assert diff_d[1, cys_idx, non_cys_aa] == pytest.approx(0.0, abs=1e-5)
    assert diff_d[1, non_cys_aa, non_cys_aa] == pytest.approx(2.0, abs=1e-5)
    # Pair (2, 3): non-disulfide + free CYS -> no penalty anywhere.
    np.testing.assert_allclose(diff_d[2], 0.0, atol=1e-6)

  # Passing ss_penalty=True with 4-atom coords and no sg_coords must fail loudly.
  with pytest.raises(ValueError, match="sg_coords"):
    driver.score(
      model_single,
      prepared["coords"],
      prepared["mask"],
      prepared["residue_index"],
      prepared["chain_index"],
      prepared["sequence"],
      options=ThermoMPNNOptions(ss_penalty=True),
    )

  # End-to-end batches() -> stages() threads sg_coords automatically.
  spec_ss = SimpleNamespace(
    inputs=str(pdb),
    checkpoint_id="thermo_mpnn_v1_default",
    thermompnn=ThermoMPNNOptions(chains=("A",), ss_penalty=True),
    model_local_path=None,
  )
  batch_ss = next(driver.batches(spec_ss))
  stages_ss = driver.stages(spec_ss, "score:ddg", model_single)
  out_stages_ss = stages_ss(
    batch_ss,
    chunk_start=0,
    chunk_count=1,
    scalar_dropout=False,
    dropout_key=jax.random.PRNGKey(0),
  )
  np.testing.assert_allclose(out_stages_ss["ddg"], pen_s, atol=1e-6)


def test_knob_semantics_ss_penalty_and_threshold_upstream_order(tmp_path: Path) -> None:
  """Combined ss_penalty + threshold applies threshold on raw ddG first, then adds +2.0 without re-thresholding."""
  pdb = _write_two_chain_disulfide_pdb(tmp_path / "disulfide_thresh.pdb")
  driver = ThermoMPNNDriver()
  prepared = driver.prepare_structure(pdb, chains=("A",))
  model_single = convert_thermo_mpnn_state_dict(_build_synthetic_v1_state_dict())
  model_double = convert_thermo_mpnn_double_state_dict(_build_synthetic_v2_double_state_dict())
  cys_idx = int(prepared["sequence"][0])

  # Single mode: pick a cutoff strictly between the min and max non-WT raw ddG at disulfide pos 0
  # such that raw_min <= cutoff < raw_min + 2.0 (so raw passes threshold, penalized exceeds threshold).
  raw_s = np.asarray(
    driver.score(
      model_single,
      prepared["coords"],
      prepared["mask"],
      prepared["residue_index"],
      prepared["chain_index"],
      prepared["sequence"],
      sg_coords=prepared["sg_coords"],
      options=ThermoMPNNOptions(ss_penalty=False, threshold=None),
    )["ddg"]
  )
  non_wt_aas = [aa for aa in range(20) if aa != cys_idx]
  pos0_raw = raw_s[0, non_wt_aas]
  min_aa = non_wt_aas[int(np.argmin(pos0_raw))]
  max_aa = non_wt_aas[int(np.argmax(pos0_raw))]
  assert raw_s[0, min_aa] < raw_s[0, max_aa]
  cutoff_s = float(0.5 * (raw_s[0, min_aa] + raw_s[0, max_aa]))
  assert raw_s[0, min_aa] <= cutoff_s < raw_s[0, max_aa]
  assert raw_s[0, min_aa] + 2.0 > cutoff_s

  comb_s = np.asarray(
    driver.score(
      model_single,
      prepared["coords"],
      prepared["mask"],
      prepared["residue_index"],
      prepared["chain_index"],
      prepared["sequence"],
      sg_coords=prepared["sg_coords"],
      options=ThermoMPNNOptions(ss_penalty=True, threshold=cutoff_s),
    )["ddg"]
  )
  # Surviving disulfide mutation stays finite at raw_ddg + 2.0 even though raw_ddg + 2.0 > cutoff.
  assert np.isfinite(comb_s[0, min_aa])
  assert comb_s[0, min_aa] == pytest.approx(raw_s[0, min_aa] + 2.0, abs=1e-5)
  assert comb_s[0, min_aa] > cutoff_s
  # Filtered disulfide mutation (raw_ddg > cutoff) stays NaN.
  assert np.isnan(comb_s[0, max_aa])

  # Double mode: same upstream raw-threshold-then-penalty order on ddg_double.
  explicit_pairs = jnp.asarray([[0, 1]], dtype=jnp.int32)
  raw_d = np.asarray(
    driver.score(
      model_double,
      prepared["coords"],
      prepared["mask"],
      prepared["residue_index"],
      prepared["chain_index"],
      prepared["sequence"],
      pair_indices=explicit_pairs,
      sg_coords=prepared["sg_coords"],
      options=ThermoMPNNOptions(mode="double", ss_penalty=False, threshold=None),
    )["ddg_double"]
  )
  grid = raw_d[0, non_wt_aas, :][:, non_wt_aas]
  flat_min = int(np.argmin(grid))
  flat_max = int(np.argmax(grid))
  min_a1, min_a2 = non_wt_aas[flat_min // len(non_wt_aas)], non_wt_aas[flat_min % len(non_wt_aas)]
  max_a1, max_a2 = non_wt_aas[flat_max // len(non_wt_aas)], non_wt_aas[flat_max % len(non_wt_aas)]
  assert raw_d[0, min_a1, min_a2] < raw_d[0, max_a1, max_a2]
  cutoff_d = float(0.5 * (raw_d[0, min_a1, min_a2] + raw_d[0, max_a1, max_a2]))
  assert raw_d[0, min_a1, min_a2] + 2.0 > cutoff_d

  comb_d = np.asarray(
    driver.score(
      model_double,
      prepared["coords"],
      prepared["mask"],
      prepared["residue_index"],
      prepared["chain_index"],
      prepared["sequence"],
      pair_indices=explicit_pairs,
      sg_coords=prepared["sg_coords"],
      options=ThermoMPNNOptions(mode="double", ss_penalty=True, threshold=cutoff_d),
    )["ddg_double"]
  )
  assert np.isfinite(comb_d[0, min_a1, min_a2])
  assert comb_d[0, min_a1, min_a2] == pytest.approx(raw_d[0, min_a1, min_a2] + 2.0, abs=1e-5)
  assert comb_d[0, min_a1, min_a2] > cutoff_d
  assert np.isnan(comb_d[0, max_a1, max_a2])


_INSERTION_CODED_PDB = Path(__file__).resolve().parents[1] / "data" / "insertion_numbering" / "nanobody_5fwo.pdb"


def test_the_line_reader_does_not_ignore_residue_numbering(monkeypatch: pytest.MonkeyPatch) -> None:
  from aminx.io import parsing

  def fail(*_a: object, **_k: object) -> None:
    msg = "parser failed"
    raise ValueError(msg)

  monkeypatch.setattr(parsing, "parse_structure", fail)
  prepare = ThermoMPNNDriver.prepare_structure
  for numbering in ("proteinmpnn", "ligandmpnn", "pdb_number"):
    with pytest.raises(ValueError, match="cannot be applied"):
      prepare(None, str(_INSERTION_CODED_PDB), residue_numbering=numbering, reading="aminx")
  with pytest.warns(UserWarning, match="merges residues"):
    merged = prepare(None, str(_INSERTION_CODED_PDB), reading="aminx")
  assert merged["length"] < 129
