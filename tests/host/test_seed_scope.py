"""Slice S1 tests for ``seed_scope_key`` and ``seed_scope_v1`` (#3983, #3985)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from typer.testing import CliRunner

from aminx.cli import app
from aminx.host import _sampling_grid_lineage as gl
from aminx.host.campaign import (
  build_manifest_row,
  compute_unit_input_hash,
  plan_campaign_manifest,
)
from aminx.host.family_driver import DRIVER_MODEL_FAMILIES
from aminx.host.family_runner import _refuse_driver_modes
from aminx.host.runner import sample
from aminx.host.spec_partition import CAMPAIGN_OWNED_KEYS, campaign_sampling_spec_payload
from aminx.host.streaming import _sample_streaming
from aminx.run.run_spec_portable_json import run_spec_portable_to_dict
from aminx.run.spec import GridLineageConfig
from aminx.run.spec_json import (
  _coerce_field_value,
  run_specification_from_json_dict,
  run_specification_to_json_dict,
)
from aminx.run.specs import SamplingSpecification, ScoringSpecification
from aminx.sampling import multistate_poe

if TYPE_CHECKING:
  from aminx.model.ligand_mpnn import PrxteinLigandMPNN

_PDB_1UBQ = str(Path(__file__).resolve().parents[1] / "data" / "1ubq.pdb")


def _grid_spec(
  *,
  job_id: str = "job_a",
  seed_scope_key: str | None = None,
  random_seed: int = 42,
  **extra: Any,  # noqa: ANN401
) -> SamplingSpecification:
  return SamplingSpecification(
    inputs=[_PDB_1UBQ],
    model_family=extra.pop("model_family", "proteinmpnn"),
    checkpoint_id=extra.pop("checkpoint_id", "proteinmpnn_v_48_020"),
    random_seed=random_seed,
    temperature=extra.pop("temperature", 0.5),
    backbone_noise=extra.pop("backbone_noise", 0.0),
    grid_mode=True,
    job_id=job_id,
    chunk_id=extra.pop("chunk_id", 0),
    sample_start=extra.pop("sample_start", 0),
    sample_count=extra.pop("sample_count", 4),
    num_samples=extra.pop("num_samples", 4),
    seed_scope_key=seed_scope_key,
    **extra,
  )


# ---------------------------------------------------------------------------
# Validation in SamplingSpecification.__post_init__ & RunSpec wiring
# ---------------------------------------------------------------------------


def test_seed_scope_key_none_and_valid_strings_accepted_and_wired_to_run_spec() -> None:
  default_spec = SamplingSpecification(inputs="a.pdb")
  assert default_spec.seed_scope_key is None
  assert default_spec.run_spec.grid.seed_scope_key is None

  explicit_none = SamplingSpecification(inputs="a.pdb", seed_scope_key=None)
  assert explicit_none.seed_scope_key is None
  assert explicit_none.run_spec.grid.seed_scope_key is None

  scoped = SamplingSpecification(inputs="a.pdb", seed_scope_key="contrast_1/rep:0")
  assert scoped.seed_scope_key == "contrast_1/rep:0"
  assert scoped.run_spec.grid.seed_scope_key == "contrast_1/rep:0"

  internal_space = SamplingSpecification(inputs="a.pdb", seed_scope_key="contrast 1")
  assert internal_space.seed_scope_key == "contrast 1"
  assert internal_space.run_spec.grid.seed_scope_key == "contrast 1"


@pytest.mark.parametrize("bad_value", [123, True, False, 1.5, ["scope"], b"scope"])
def test_seed_scope_key_rejects_non_string_types(bad_value: object) -> None:
  with pytest.raises(TypeError, match="seed_scope_key"):
    SamplingSpecification(inputs="a.pdb", seed_scope_key=bad_value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
  "bad_str",
  ["", " ", "   ", "\t\n", " leading", "trailing ", " both ", "\nfoo", "foo\t"],
)
def test_seed_scope_key_rejects_empty_whitespace_and_edge_whitespace(bad_str: str) -> None:
  with pytest.raises(ValueError, match="seed_scope_key"):
    SamplingSpecification(inputs="a.pdb", seed_scope_key=bad_str)


@pytest.mark.parametrize("family", sorted(DRIVER_MODEL_FAMILIES))
def test_seed_scope_key_refuses_driver_model_families_explicit(family: str) -> None:
  with pytest.raises(ValueError, match="seed_scope_key"):
    SamplingSpecification(
      inputs="a.pdb",
      model_family=family,  # type: ignore[arg-type]
      seed_scope_key="pair:rep0",
    )


@pytest.mark.parametrize("checkpoint_id", ["pottsmpnn_custom", "lasermpnn_custom"])
def test_seed_scope_key_refuses_driver_model_families_derived_from_checkpoint(
  checkpoint_id: str,
) -> None:
  with pytest.raises(ValueError, match="seed_scope_key"):
    SamplingSpecification(
      inputs="a.pdb",
      checkpoint_id=checkpoint_id,
      seed_scope_key="pair:rep0",
    )


def test_seed_scope_key_refuses_non_temperature_sampling_strategies() -> None:
  with pytest.raises(ValueError, match="seed_scope_key"):
    SamplingSpecification(
      inputs="a.pdb",
      sampling_strategy="straight_through",
      iterations=2,
      learning_rate=0.1,
      seed_scope_key="pair:rep0",
    )

  with pytest.raises(ValueError, match="seed_scope_key"):
    SamplingSpecification(
      inputs="a.pdb",
      sampling_strategy="bogus_strategy",  # type: ignore[arg-type]
      grid_mode=False,
      seed_scope_key="pair:rep0",
    )


def test_base_spec_with_grid_mode_false_and_seed_scope_key_constructs_and_plans(
  tmp_path: Path,
) -> None:
  """``plan_campaign_manifest`` constructs ``base_spec`` with ``grid_mode=False``."""
  base = SamplingSpecification(
    inputs=["ref.pdb"],
    checkpoint_id="ligandmpnn_v_32_020_25",
    grid_mode=False,
    seed_scope_key="pair:rep0",
  )
  assert base.grid_mode is False
  assert base.seed_scope_key == "pair:rep0"
  assert base.run_spec.grid.seed_scope_key == "pair:rep0"

  rows = plan_campaign_manifest(
    base_spec=base,
    campaign_id="s1-plan-test",
    output_root=str(tmp_path / "s1-plan-test"),
    designs_per_library_type=1,
    samples_chunk_size=1,
    fixed_arms=None,
  )
  assert rows
  assert all(row["sampling_spec"]["seed_scope_key"] == "pair:rep0" for row in rows)
  assert all(row["sampling_spec"]["grid_mode"] is True for row in rows)


def test_seed_scope_key_not_in_campaign_owned_keys() -> None:
  assert "seed_scope_key" not in CAMPAIGN_OWNED_KEYS


def test_grid_lineage_config_defaults_seed_scope_key_to_none() -> None:
  cfg = GridLineageConfig(
    grid_mode=False,
    campaign_mode=False,
    job_id=None,
    chunk_id=None,
    sample_start=None,
    sample_count=None,
  )
  assert cfg.seed_scope_key is None


# ---------------------------------------------------------------------------
# Execution-time non-grid refusal & defense-in-depth guards
# ---------------------------------------------------------------------------


def test_base_sampling_key_refuses_seed_scope_key_when_grid_lineage_is_none(
  tmp_path: Path,
) -> None:
  spec = SamplingSpecification(
    inputs="a.pdb",
    grid_mode=False,
    seed_scope_key="pair:rep0",
    output_h5_path=str(tmp_path / "out.zarr"),
  )
  assert gl._resolve_grid_lineage(spec) is None

  with pytest.raises(ValueError, match="seed_scope_key"):
    gl._base_sampling_key(spec, grid_lineage=None)

  with pytest.raises(ValueError, match="seed_scope_key"):
    _sample_streaming(spec, [], None, lambda *_a, **_kw: None)  # type: ignore[arg-type]
  assert not (tmp_path / "out.zarr").exists()

  poe_spec = SamplingSpecification(
    inputs=["state_a.pdb", "state_b.pdb"],
    batch_size=2,
    grid_mode=False,
    num_samples=2,
    samples_chunk_size=2,
    return_logits=False,
    multi_state_strategy="product",
    seed_scope_key="pair:rep0",
    output_h5_path=str(tmp_path / "poe_out.zarr"),
  )
  bead_called = False

  def _fail_bead(*_args: object, **_kwargs: object) -> tuple[jax.Array, jax.Array]:
    nonlocal bead_called
    bead_called = True
    raise AssertionError("bead must not be called")

  with (
    patch.object(multistate_poe, "sample_multistate_poe_bead", _fail_bead),
    pytest.raises(ValueError, match="seed_scope_key"),
  ):
    multistate_poe.sample_multistate_poe_campaign_row(poe_spec)
  assert not bead_called


def test_base_sampling_key_stays_safe_for_scoring_specification() -> None:
  """Mirrors ``host/runner.py:916`` calling ``_base_sampling_key(scoring_spec, grid_lineage=None)``."""
  scoring_spec = ScoringSpecification(
    inputs="a.pdb",
    sequences_to_score=["ACDEFG"],
    random_seed=7,
  )
  key = gl._base_sampling_key(scoring_spec, grid_lineage=None)  # type: ignore[arg-type]
  expected = jax.random.key(7)
  assert jax.random.key_data(key).tolist() == jax.random.key_data(expected).tolist()


def test_defense_in_depth_refuse_driver_modes_and_portable_json() -> None:
  _refuse_driver_modes(SimpleNamespace())
  _refuse_driver_modes(SimpleNamespace(seed_scope_key=None))
  with pytest.raises(ValueError, match="seed_scope_key"):
    _refuse_driver_modes(SimpleNamespace(seed_scope_key="pair:rep0"))

  plain_spec = SamplingSpecification(inputs="a.pdb", grid_mode=False)
  portable = run_spec_portable_to_dict(plain_spec.run_spec)
  assert portable["version"] == 2

  scoped_spec = SamplingSpecification(
    inputs="a.pdb",
    grid_mode=False,
    seed_scope_key="pair:rep0",
  )
  with pytest.raises(ValueError, match="seed_scope_key"):
    run_spec_portable_to_dict(scoped_spec.run_spec)


# ---------------------------------------------------------------------------
# seed_scope_v1 hash formula, job_id invariance, real draws, & grid_v1 control
# ---------------------------------------------------------------------------


def test_grid_job_seed_hash_uses_exact_seed_scope_v1_payload() -> None:
  spec = _grid_spec(job_id="job_alpha", seed_scope_key="contrast_x/rep_0")
  lineage = gl._resolve_grid_lineage(spec)
  assert lineage is not None
  expected_bytes = json.dumps(
    {"schema_version": "seed_scope_v1", "seed_scope_key": "contrast_x/rep_0"},
    sort_keys=True,
    separators=(",", ":"),
    ensure_ascii=False,
    allow_nan=False,
  ).encode("utf-8")
  expected_digest = hashlib.sha256(expected_bytes).hexdigest()
  assert gl._SEED_SCOPE_SCHEMA_PIN == "seed_scope_v1"
  assert gl._SEED_HASH_SCHEMA_PIN == "grid_v1"
  assert gl._grid_job_seed_hash(spec, lineage) == expected_digest


def test_seed_scope_v1_is_job_id_invariant_and_produces_identical_draws_with_grid_v1_control(
  minimal_model: PrxteinLigandMPNN,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """``seed_scope_v1`` pairs ``_base_sampling_key`` and real sampled draws across ``job_id``s;
  planted ``grid_v1`` control proves different ``job_id``s diverge without ``seed_scope_key``.
  """
  monkeypatch.setattr("aminx.host.prep.load_model", lambda **_kwargs: minimal_model)

  def _run_draws(*, job_id: str, seed_scope_key: str | None) -> tuple[list[int], np.ndarray]:
    spec = _grid_spec(
      job_id=job_id,
      seed_scope_key=seed_scope_key,
      random_seed=42,
      temperature=1.0,
      backbone_noise=0.0,
      sample_count=4,
      num_samples=4,
      samples_batch_size=4,
      return_logits=False,
      max_length=32,
      truncation_strategy="center_crop",
    )
    lineage = gl._resolve_grid_lineage(spec)
    assert lineage is not None
    key_words = jax.random.key_data(gl._base_sampling_key(spec, grid_lineage=lineage)).tolist()
    result = sample(spec)
    seqs = np.asarray(result["sequences"])
    return key_words, seqs

  # Scoped pair: different job_id, identical seed_scope_key -> identical key AND draws.
  scoped_key_a, scoped_seqs_a = _run_draws(
    job_id="arm_job_001",
    seed_scope_key="pair_contrast:rep0",
  )
  scoped_key_b, scoped_seqs_b = _run_draws(
    job_id="arm_job_999",
    seed_scope_key="pair_contrast:rep0",
  )
  assert scoped_key_a == scoped_key_b
  np.testing.assert_array_equal(scoped_seqs_a, scoped_seqs_b)

  # Planted grid_v1 control: same two job_ids with seed_scope_key=None -> keys AND draws diverge.
  grid_key_a, grid_seqs_a = _run_draws(job_id="arm_job_001", seed_scope_key=None)
  grid_key_b, grid_seqs_b = _run_draws(job_id="arm_job_999", seed_scope_key=None)
  assert grid_key_a != grid_key_b
  assert not np.array_equal(grid_seqs_a, grid_seqs_b)


# ---------------------------------------------------------------------------
# Replicate distinctness & non-collision across all hash surfaces
# ---------------------------------------------------------------------------


def _make_campaign_artifacts(
  *,
  job_id: str,
  seed_scope_key: str | None,
  **spec_overrides: Any,  # noqa: ANN401
) -> tuple[str, list[int], str, str, str, dict[str, Any]]:
  spec = _grid_spec(
    job_id=job_id,
    seed_scope_key=seed_scope_key,
    campaign_mode=True,
    return_logits=False,
    **spec_overrides,
  )
  lineage = gl._resolve_grid_lineage(spec)
  assert lineage is not None
  seed_hash = gl._grid_job_seed_hash(spec, lineage)
  base_key_words = jax.random.key_data(gl._base_sampling_key(spec, grid_lineage=lineage)).tolist()
  grid_row_hash = gl._grid_manifest_row_hash(spec, lineage)
  manifest_row = build_manifest_row(
    spec,
    campaign_id="s1_rep_check",
    job_index=0,
    chunk_id=0,
    sample_start=0,
    sample_count=4,
    fixed_policy="none",
    state_weight_profile="equal",
    planner_version="s1_test_v1",
    dataset_fingerprint="0" * 64,
    environment_image="aminx-s1-test",
    git_sha="0" * 40,
    config_hash="0" * 64,
    job_id=job_id,
    git_provenance_source="explicit",
  )
  payload = campaign_sampling_spec_payload(
    spec,
    campaign_owned={
      "grid_mode": True,
      "samples_chunk_size": 4,
      "job_id": job_id,
      "chunk_id": 0,
      "sample_start": 0,
      "sample_count": 4,
      "output_path": "/s1_test/out.zarr",
      "output_zarr_path": "/s1_test/out.zarr",
      "output_h5_path": "/s1_test/out.zarr",
    },
  )
  unit_hash, components = compute_unit_input_hash(payload)
  return (
    seed_hash,
    base_key_words,
    grid_row_hash,
    manifest_row["manifest_row_hash"],
    unit_hash,
    components,
  )


def test_replicate_distinctness_across_all_keys_and_hashes() -> None:
  rep0 = _make_campaign_artifacts(job_id="job_same", seed_scope_key="contrast_a:rep0")
  rep1 = _make_campaign_artifacts(job_id="job_same", seed_scope_key="contrast_a:rep1")
  unscoped = _make_campaign_artifacts(job_id="job_same", seed_scope_key=None)

  # Pairwise-distinct seed hashes, base keys, Zarr manifest row hashes, campaign manifest row hashes, and unit input hashes
  assert len({rep0[0], rep1[0], unscoped[0]}) == 3
  assert len({tuple(rep0[1]), tuple(rep1[1]), tuple(unscoped[1])}) == 3
  assert len({rep0[2], rep1[2], unscoped[2]}) == 3
  assert len({rep0[3], rep1[3], unscoped[3]}) == 3
  assert len({rep0[4], rep1[4], unscoped[4]}) == 3

  assert rep0[5]["versions"]["seed_hash_schema_pin"] == "seed_scope_v1"
  assert rep1[5]["versions"]["seed_hash_schema_pin"] == "seed_scope_v1"
  assert unscoped[5]["versions"]["seed_hash_schema_pin"] == "grid_v1"


def test_paired_arms_share_seed_key_across_job_id_and_conditioning_fields() -> None:
  arm_a = _make_campaign_artifacts(
    job_id="arm_a_job",
    seed_scope_key="contrast_a:rep0",
    model_family="ligandmpnn",
    checkpoint_id="ligandmpnn_v_32_020_25",
    ligand_conditioning=True,
    sidechain_conditioning=True,
    multi_state_strategy="arithmetic_mean",
    temperature=0.1,
    backbone_noise=0.0,
  )
  arm_b = _make_campaign_artifacts(
    job_id="arm_b_job",
    seed_scope_key="contrast_a:rep0",
    model_family="proteinmpnn",
    checkpoint_id="proteinmpnn_v_48_020",
    ligand_conditioning=False,
    sidechain_conditioning=False,
    multi_state_strategy="product",
    temperature=0.3,
    backbone_noise=0.2,
  )

  # Same PRNG seed hash and base key across job_id AND conditioning/strategy/temp/noise differences
  assert arm_a[0] == arm_b[0]
  assert arm_a[1] == arm_b[1]
  # Distinct manifest row hashes and unit input hashes so outputs & done markers never collide
  assert arm_a[2] != arm_b[2]
  assert arm_a[3] != arm_b[3]
  assert arm_a[4] != arm_b[4]

  # Planted grid_v1 control: same conditioning differences with seed_scope_key=None diverge in seed key
  grid_a = _make_campaign_artifacts(
    job_id="arm_a_job",
    seed_scope_key=None,
    ligand_conditioning=True,
    sidechain_conditioning=True,
    temperature=0.1,
    backbone_noise=0.0,
  )
  grid_b = _make_campaign_artifacts(
    job_id="arm_a_job",
    seed_scope_key=None,
    ligand_conditioning=False,
    sidechain_conditioning=False,
    temperature=0.3,
    backbone_noise=0.2,
  )
  assert grid_a[0] != grid_b[0]
  assert grid_a[1] != grid_b[1]


def test_poe_campaign_row_pairs_cell_keys_by_seed_scope_key_and_separates_sample_start(
  tmp_path: Path,
) -> None:
  """``sample_multistate_poe_campaign_row`` pairs ``cell_key`` across ``job_id`` under
  ``seed_scope_v1``, separates chunks by ``sample_start``, and diverges across ``job_id`` under ``grid_v1``.
  """
  seq_len = 6

  def _capture_keys(
    *,
    tag: str,
    job_id: str,
    sample_start: int,
    seed_scope_key: str | None,
  ) -> list[list[int]]:
    recorded: list[list[int]] = []

    def _recording_bead(
      _cell_spec: SamplingSpecification,
      cell_key: jax.Array,
      n_samples: int,
    ) -> tuple[jax.Array, jax.Array]:
      recorded.append(jax.random.key_data(cell_key).tolist())
      return (
        jnp.zeros((n_samples, seq_len), dtype=jnp.int32),
        jnp.zeros((n_samples, seq_len, 21), dtype=jnp.float32),
      )

    spec = SamplingSpecification(
      inputs=["state_a.pdb", "state_b.pdb"],
      batch_size=2,
      grid_mode=True,
      job_id=job_id,
      chunk_id=sample_start // 2,
      sample_start=sample_start,
      sample_count=2,
      num_samples=2,
      samples_chunk_size=2,
      temperature=(0.1, 0.2),
      backbone_noise=(0.0, 0.05),
      return_logits=False,
      multi_state_strategy="product",
      seed_scope_key=seed_scope_key,
      output_h5_path=str(tmp_path / f"{tag}.zarr"),
    )
    with patch.object(multistate_poe, "sample_multistate_poe_bead", _recording_bead):
      multistate_poe.sample_multistate_poe_campaign_row(spec)
    assert len(recorded) == 4  # 2 noise x 2 temperature cells
    return recorded

  scoped_a = _capture_keys(
    tag="scoped_a",
    job_id="poe_arm_a",
    sample_start=0,
    seed_scope_key="poe_contrast:rep0",
  )
  scoped_b = _capture_keys(
    tag="scoped_b",
    job_id="poe_arm_b",
    sample_start=0,
    seed_scope_key="poe_contrast:rep0",
  )
  scoped_next_chunk = _capture_keys(
    tag="scoped_chunk1",
    job_id="poe_arm_a",
    sample_start=2,
    seed_scope_key="poe_contrast:rep0",
  )
  assert scoped_a == scoped_b
  assert scoped_a != scoped_next_chunk

  # Planted grid_v1 control: different job_ids with seed_scope_key=None produce distinct cell_keys
  grid_a = _capture_keys(tag="grid_a", job_id="poe_arm_a", sample_start=0, seed_scope_key=None)
  grid_b = _capture_keys(tag="grid_b", job_id="poe_arm_b", sample_start=0, seed_scope_key=None)
  assert grid_a != grid_b


def test_runner_sample_refuses_nongrid_seed_scope_key_before_model_prep(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """``runner.sample`` fails fast before loading model/inputs for both streaming and non-streaming."""
  prep_called = False

  def _fail_prep(_spec: SamplingSpecification) -> tuple[object, object]:
    nonlocal prep_called
    prep_called = True
    raise AssertionError("prep_protein_stream_and_model must not be called")

  monkeypatch.setattr("aminx.host.runner.prep_protein_stream_and_model", _fail_prep)

  non_streaming_spec = SamplingSpecification(
    inputs="a.pdb",
    grid_mode=False,
    seed_scope_key="pair:rep0",
  )
  with pytest.raises(ValueError, match="seed_scope_key"):
    sample(non_streaming_spec)
  assert not prep_called

  streaming_spec = SamplingSpecification(
    inputs="a.pdb",
    grid_mode=False,
    seed_scope_key="pair:rep0",
    output_h5_path=str(tmp_path / "should_not_exist.zarr"),
  )
  with pytest.raises(ValueError, match="seed_scope_key"):
    sample(streaming_spec)
  assert not prep_called
  assert not (tmp_path / "should_not_exist.zarr").exists()


def test_spec_json_legacy_missing_seed_scope_key_and_non_str_coercion_refusal() -> None:
  spec = SamplingSpecification(inputs="a.pdb")
  encoded = run_specification_to_json_dict(spec)
  assert encoded["seed_scope_key"] is None

  # Legacy JSON lacking seed_scope_key decodes cleanly to None
  legacy = {k: v for k, v in encoded.items() if k != "seed_scope_key"}
  restored = run_specification_from_json_dict(legacy)
  assert isinstance(restored, SamplingSpecification)
  assert restored.seed_scope_key is None

  # Non-str values must NOT be coerced silently to str via _coerce_field_value or spec_json
  for bad_val in (123, True, ["scope"]):
    coerced = _coerce_field_value(SamplingSpecification, "seed_scope_key", bad_val)
    assert coerced is bad_val
    with pytest.raises(TypeError, match="seed_scope_key"):
      run_specification_from_json_dict({**encoded, "seed_scope_key": bad_val})


# ---------------------------------------------------------------------------
# CLI --seed-scope-key surface
# ---------------------------------------------------------------------------


def test_cli_seed_scope_key_emit_and_run_equivalence() -> None:
  cli_runner = CliRunner()

  emit_res = cli_runner.invoke(
    app,
    ["spec", "emit-sample", "--inputs", "a.pdb", "--seed-scope-key", "cli_pair:rep0"],
  )
  assert emit_res.exit_code == 0, emit_res.output
  emit_dict = json.loads(emit_res.output)
  assert emit_dict["seed_scope_key"] == "cli_pair:rep0"

  run_res = cli_runner.invoke(
    app,
    ["run", "sample", "--inputs", "a.pdb", "--seed-scope-key", "cli_pair:rep0", "--emit-json"],
  )
  assert run_res.exit_code == 0, run_res.output
  run_dict = json.loads(run_res.output)
  assert run_dict == emit_dict

  default_res = cli_runner.invoke(app, ["spec", "emit-sample", "--inputs", "a.pdb"])
  assert default_res.exit_code == 0, default_res.output
  assert json.loads(default_res.output)["seed_scope_key"] is None


@pytest.mark.parametrize("bad_key", ["", "   ", " bad", "bad "])
def test_cli_seed_scope_key_rejects_invalid_values(bad_key: str) -> None:
  cli_runner = CliRunner()

  emit_res = cli_runner.invoke(
    app,
    ["spec", "emit-sample", "--inputs", "a.pdb", "--seed-scope-key", bad_key],
  )
  assert emit_res.exit_code == 1

  run_res = cli_runner.invoke(
    app,
    ["run", "sample", "--inputs", "a.pdb", "--seed-scope-key", bad_key, "--emit-json"],
  )
  assert run_res.exit_code == 1


def test_cli_run_sample_without_grid_mode_rejects_seed_scope_key_cleanly() -> None:
  """Direct ``aminx run sample --seed-scope-key`` without ``--grid-mode`` exits 1 cleanly."""
  cli_runner = CliRunner()
  res = cli_runner.invoke(
    app,
    ["run", "sample", "--inputs", "a.pdb", "--seed-scope-key", "cli_pair:rep0"],
  )
  assert res.exit_code == 1
  assert "Invalid specification:" in res.output
  assert "--grid-mode" in res.output
