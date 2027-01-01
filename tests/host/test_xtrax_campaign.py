"""Slice S2b tests for ``aminx.host.xtrax_campaign`` (#3984)."""

from __future__ import annotations

import dataclasses
import json
import os
import pickle
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import numpy as np
import pytest
import zarr
from xtrax.campaign import (
  CAMPAIGN_DONE_MARKER_SCHEMA_VERSION,
  ArmSpec,
  CampaignManifest,
  CampaignSpec,
  LocalSequentialExecutor,
  ManifestRow,
  ParamGrid,
  SlurmArrayExecutor,
  audit_campaign_seed_policy,
  build_manifest_row,
  plan_campaign,
  validate_unit_done,
)
from xtrax.campaign.executors.local import _resolve_output_path

import aminx.host as aminx_host
from aminx.host import _sampling_grid_lineage as gl
from aminx.host import campaign as legacy_campaign
from aminx.host.campaign import (
  InputHashMismatchError,
  compute_unit_input_hash,
  plan_campaign_manifest,
  validate_manifest_rows,
)
from aminx.host.spec_partition import SpecPartitionError, campaign_sampling_spec_payload
from aminx.host.xtrax_campaign import (
  AminxCampaignUnitFn,
  attach_client_input_hashes,
  audit_aminx_campaign_seed_policy,
  compute_xtrax_row_input_hash,
  make_aminx_unit_fn,
  rows_from_xtrax,
  sampling_spec_from_payload,
  sampling_spec_payload_from_xtrax_row,
  spec_from_xtrax_row,
  strip_xtrax_chunk_suffix,
)
from aminx.families.thermo_mpnn.driver import ThermoMPNNDriver
from aminx.run.specs import SamplingSpecification

if TYPE_CHECKING:
  from aminx.model.ligand_mpnn import PrxteinLigandMPNN

_PDB_1UBQ = str(Path(__file__).resolve().parents[1] / "data" / "1ubq.pdb")


def _single_state_campaign_spec(
  *,
  campaign_id: str = "s2b_test",
  arms: list[ArmSpec] | None = None,
  axes: dict[str, list[Any]] | None = None,
  seed_policy: dict[str, Any] | None = None,
  samples_per_target: int = 4,
  chunk_size: int = 4,
  replicates: int = 1,
  parameters: dict[str, Any] | None = None,
  target_inputs: list[str] | None = None,
) -> CampaignSpec:
  return CampaignSpec(
    campaign_id=campaign_id,
    target_inputs=target_inputs or [_PDB_1UBQ],
    arms=arms
    or [
      ArmSpec(
        arm_id="arm_a",
        backend="proteinmpnn",
        parameters={"checkpoint_id": "proteinmpnn_v_48_020", "ligand_conditioning": False},
      ),
      ArmSpec(
        arm_id="arm_b",
        backend="ligandmpnn",
        parameters={"checkpoint_id": "ligandmpnn_v_32_020_25", "ligand_conditioning": True},
      ),
    ],
    grid=ParamGrid(axes=axes or {}, seed_policy=seed_policy or {}),
    samples_per_target=samples_per_target,
    chunk_size=chunk_size,
    seed=42,
    replicates=replicates,
    parameters=parameters or {"temperature": 0.2, "backbone_noise": 0.0, "max_length": 32},
  )


# ---------------------------------------------------------------------------
# T-rows-roundtrip
# ---------------------------------------------------------------------------


def test_t_rows_roundtrip_and_planted_control(tmp_path: Path) -> None:
  """xtrax manifest -> rows_from_xtrax -> SamplingSpecification -> compute_unit_input_hash matches client_input_hash."""
  fixed_arms = {"triad": "H2|D5|C8"}
  spec = _single_state_campaign_spec(
    campaign_id="roundtrip_camp",
    seed_policy={"arm": "shared"},
    parameters={
      "temperature": 0.2,
      "backbone_noise": 0.1,
      "max_length": 32,
      "decoding_order_seed": 77,
      "fixed_position_context": "canonical_order",
      "fixed_policy": "triad",
    },
  )
  manifest = plan_campaign(spec)
  annotated = attach_client_input_hashes(manifest, fixed_arms=fixed_arms)

  # xtrax's verify_manifest_row_hashes must remain 100% happy on JSON reload.
  reloaded = CampaignManifest.from_dict(json.loads(json.dumps(annotated.to_dict())))
  assert reloaded == annotated

  aminx_rows = rows_from_xtrax(reloaded, fixed_arms=fixed_arms)
  assert len(aminx_rows) == len(reloaded.rows) == 2
  validate_manifest_rows(aminx_rows)

  for xtrax_row, aminx_row in zip(reloaded.rows, aminx_rows, strict=True):
    assert xtrax_row.client_input_hash is not None
    assert aminx_row["client_input_hash"] == xtrax_row.client_input_hash
    assert aminx_row["fixed_policy"] == "triad"
    assert aminx_row["seed_scope_key"] == xtrax_row.seed_scope_key
    assert "backend_arm_id" not in aminx_row  # stock families, not driver-backed

    reconstructed_spec = sampling_spec_from_payload(aminx_row["sampling_spec"])
    direct_spec = spec_from_xtrax_row(xtrax_row, fixed_arms=fixed_arms)
    assert reconstructed_spec.inputs == direct_spec.inputs == [_PDB_1UBQ]
    assert reconstructed_spec.campaign_mode is True
    assert reconstructed_spec.grid_mode is True
    assert reconstructed_spec.random_seed == xtrax_row.seed
    assert reconstructed_spec.seed_scope_key == xtrax_row.seed_scope_key
    assert reconstructed_spec.fixed_group == "triad"
    assert reconstructed_spec.fixed_mask is not None
    assert np.asarray(reconstructed_spec.fixed_mask).sum() == pytest.approx(3.0)
    assert reconstructed_spec.fixed_tokens is not None

    # Re-serialize reconstructed SamplingSpecification through campaign_sampling_spec_payload.
    reserialized = campaign_sampling_spec_payload(
      reconstructed_spec,
      campaign_owned={
        "grid_mode": True,
        "samples_chunk_size": xtrax_row.sample_count,
        "job_id": aminx_row["job_id"],
        "chunk_id": xtrax_row.chunk_id,
        "sample_start": xtrax_row.sample_start,
        "sample_count": xtrax_row.sample_count,
        "output_path": str(reconstructed_spec.output_path),
        "output_zarr_path": str(reconstructed_spec.output_zarr_path),
        "output_h5_path": str(reconstructed_spec.output_h5_path),
      },
    )
    unit_hash, _ = compute_unit_input_hash(reserialized)
    assert unit_hash == xtrax_row.client_input_hash
    assert compute_unit_input_hash(aminx_row["sampling_spec"])[0] == xtrax_row.client_input_hash

    # Redirecting output_locator (as xtrax does for attempt_dir) must NOT change client_input_hash.
    redirected_row = dataclasses.replace(
      xtrax_row,
      output_locator=str(tmp_path / "attempt-99" / "unit.zarr"),
    )
    assert compute_xtrax_row_input_hash(redirected_row, fixed_arms=fixed_arms)[0] == (
      xtrax_row.client_input_hash
    )

    # Planted control: perturbing one parameter changes compute_unit_input_hash.
    perturbed_params = dict(xtrax_row.parameters)
    perturbed_params["temperature"] = 0.5
    perturbed_row = build_manifest_row(
      campaign_id=xtrax_row.campaign_id,
      job_id=xtrax_row.job_id,
      chunk_id=xtrax_row.chunk_id,
      sample_start=xtrax_row.sample_start,
      sample_count=xtrax_row.sample_count,
      target_input=xtrax_row.target_input,
      arm_id=xtrax_row.arm_id,
      arm_backend=xtrax_row.arm_backend,
      seed=xtrax_row.seed,
      parameters=perturbed_params,
      seed_scope_key=xtrax_row.seed_scope_key,
    )
    perturbed_hash, _ = compute_xtrax_row_input_hash(perturbed_row, fixed_arms=fixed_arms)
    assert perturbed_hash != xtrax_row.client_input_hash


# ---------------------------------------------------------------------------
# T-insert-arm-stable
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm_policy", ["shared", "per_arm"])
def test_t_insert_arm_stable_with_legacy_planted_control(
  arm_policy: str,
  tmp_path: Path,
) -> None:
  """Inserting an earlier ArmSpec leaves every other row's manifest_row_hash & seed_scope_key unchanged."""
  arm_a = ArmSpec(
    arm_id="arm_a",
    backend="proteinmpnn",
    parameters={"checkpoint_id": "proteinmpnn_v_48_020"},
  )
  arm_b = ArmSpec(
    arm_id="arm_b",
    backend="ligandmpnn",
    parameters={"checkpoint_id": "ligandmpnn_v_32_020_25"},
  )
  inserted_arm = ArmSpec(
    arm_id="arm_0_inserted",
    backend="proteinmpnn",
    parameters={"checkpoint_id": "solublempnn_v_48_020"},
  )

  m_before = attach_client_input_hashes(
    plan_campaign(
      _single_state_campaign_spec(
        arms=[arm_a, arm_b],
        seed_policy={"arm": arm_policy},
        axes={"temperature": [0.1, 0.2]},
      ),
    ),
  )
  m_after = attach_client_input_hashes(
    plan_campaign(
      _single_state_campaign_spec(
        arms=[inserted_arm, arm_a, arm_b],
        seed_policy={"arm": arm_policy},
        axes={"temperature": [0.1, 0.2]},
      ),
    ),
  )

  by_key_before = {
    (r.arm_id, r.parameters["temperature"]): (
      r.job_id,
      r.manifest_row_hash,
      r.input_hash,
      r.seed,
      r.seed_scope_key,
      r.client_input_hash,
    )
    for r in m_before.rows
  }
  by_key_after = {
    (r.arm_id, r.parameters["temperature"]): (
      r.job_id,
      r.manifest_row_hash,
      r.input_hash,
      r.seed,
      r.seed_scope_key,
      r.client_input_hash,
    )
    for r in m_after.rows
    if r.arm_id != "arm_0_inserted"
  }
  assert by_key_after == by_key_before

  # Planted control: legacy plan_campaign_manifest shifts positional job_id & manifest_row_hash.
  base = SamplingSpecification(inputs=[_PDB_1UBQ], temperature=0.1, backbone_noise=0.0)
  legacy_before = plan_campaign_manifest(
    base_spec=base,
    campaign_id="legacy_ctrl",
    designs_per_library_type=2,
    samples_chunk_size=2,
    output_root=tmp_path / "before",
    backends=["original", "soluble"],
  )
  legacy_after = plan_campaign_manifest(
    base_spec=base,
    campaign_id="legacy_ctrl",
    designs_per_library_type=2,
    samples_chunk_size=2,
    output_root=tmp_path / "after",
    backends=["abmpnn", "original", "soluble"],
  )
  orig_before = [r for r in legacy_before if r["backend_arm_id"] == "original"]
  orig_after = [r for r in legacy_after if r["backend_arm_id"] == "original"]
  assert orig_before[0]["job_id"] != orig_after[0]["job_id"]
  assert orig_before[0]["manifest_row_hash"] != orig_after[0]["manifest_row_hash"]


# ---------------------------------------------------------------------------
# T-chunk-job-id-strip
# ---------------------------------------------------------------------------


def test_t_chunk_job_id_strip_preserves_grid_v1_chunk_invariance() -> None:
  """Chunked xtrax rows strip _chunk_{chunk_id:03d} so grid_v1 _grid_job_seed_hash is chunk-invariant."""
  spec = _single_state_campaign_spec(
    campaign_id="chunk_camp",
    arms=[
      ArmSpec(
        arm_id="arm_a",
        backend="proteinmpnn",
        parameters={"checkpoint_id": "proteinmpnn_v_48_020"},
      ),
    ],
    samples_per_target=8,
    chunk_size=4,
    seed_policy={},  # legacy grid_v1: seed_scope_key is None
  )
  manifest = plan_campaign(spec)
  assert len(manifest.rows) == 2
  row0, row1 = manifest.rows
  assert row0.job_id.endswith("_chunk_000")
  assert row1.job_id.endswith("_chunk_001")
  assert row0.seed_scope_key is None
  assert row1.seed_scope_key is None

  spec0 = spec_from_xtrax_row(row0)
  spec1 = spec_from_xtrax_row(row1)
  assert spec0.job_id == spec1.job_id
  assert not spec0.job_id.endswith("_chunk_000")

  lineage0 = gl._resolve_grid_lineage(spec0)
  lineage1 = gl._resolve_grid_lineage(spec1)
  assert lineage0 is not None
  assert lineage1 is not None
  assert gl._grid_job_seed_hash(spec0, lineage0) == gl._grid_job_seed_hash(spec1, lineage1)
  assert (
    jax.random.key_data(gl._base_sampling_key(spec0, grid_lineage=lineage0)).tolist()
    == jax.random.key_data(gl._base_sampling_key(spec1, grid_lineage=lineage1)).tolist()
  )

  # Planted control: keeping raw _chunk_000 vs _chunk_001 diverges _grid_job_seed_hash under grid_v1.
  unstripped0 = dataclasses.replace(spec0, job_id=row0.job_id)
  unstripped1 = dataclasses.replace(spec1, job_id=row1.job_id)
  u_lin0 = gl._resolve_grid_lineage(unstripped0)
  u_lin1 = gl._resolve_grid_lineage(unstripped1)
  assert u_lin0 is not None
  assert u_lin1 is not None
  assert gl._grid_job_seed_hash(unstripped0, u_lin0) != gl._grid_job_seed_hash(unstripped1, u_lin1)

  # Replicates stay distinct after chunk stripping while chunks within each replicate match.
  assert strip_xtrax_chunk_suffix("1ubq_arm_a_p123_rep_000_chunk_000", 0) == (
    "1ubq_arm_a_p123_rep_000"
  )
  assert strip_xtrax_chunk_suffix("1ubq_arm_a_p123_rep_000_chunk_001", 1) == (
    "1ubq_arm_a_p123_rep_000"
  )
  assert strip_xtrax_chunk_suffix("1ubq_arm_a_p123_rep_001_chunk_000", 0) == (
    "1ubq_arm_a_p123_rep_001"
  )


# ---------------------------------------------------------------------------
# T-domain-c3-refusals
# ---------------------------------------------------------------------------


def _make_scoped_row(
  *,
  job_id: str,
  arm_id: str,
  seed: int = 12345,
  seed_scope_key: str | None = "v1:stage=main:att=1:rep=0:deadbeef0000000000000000",
  target_input: str = _PDB_1UBQ,
  chunk_id: int = 0,
  sample_start: int = 0,
  sample_count: int = 4,
  parameters: dict[str, Any] | None = None,
  arm_backend: str = "proteinmpnn",
) -> ManifestRow:
  params = {"checkpoint_id": "proteinmpnn_v_48_020", "temperature": 0.2, "backbone_noise": 0.0}
  if parameters:
    params.update(parameters)
  return build_manifest_row(
    campaign_id="c3_test",
    job_id=job_id,
    chunk_id=chunk_id,
    sample_start=sample_start,
    sample_count=sample_count,
    target_input=target_input,
    arm_id=arm_id,
    arm_backend=arm_backend,
    seed=seed,
    parameters=params,
    seed_scope_key=seed_scope_key,
  )


def test_t_domain_c3_pass_ar_and_poe() -> None:
  """Clean PASS cases for paired AR arms and paired chunked multistate PoE arms."""
  ar_spec = _single_state_campaign_spec(
    campaign_id="c3_pass_ar",
    seed_policy={"arm": "shared"},
    parameters={
      "temperature": 0.2,
      "backbone_noise": 0.0,
      "decoding_order_seed": 11,
      "fixed_position_context": "canonical_order",
    },
  )
  ar_manifest = plan_campaign(ar_spec)
  # Companion generic xtrax audit and domain aminx audit both pass.
  assert audit_campaign_seed_policy(ar_spec, ar_manifest).ok is True
  ar_report = audit_aminx_campaign_seed_policy(ar_manifest)
  assert ar_report.ok is True
  assert ar_report.findings == ()
  assert ar_report.rows_audited == 2
  assert ar_report.scoped_groups_audited == 1

  # Multistate PoE clean pass with 2 chunks per arm sharing a scope key.
  poe_spec = CampaignSpec(
    campaign_id="c3_pass_poe",
    target_inputs=["bead_01"],
    arms=[
      ArmSpec(
        arm_id="poe_equal",
        backend="ligandmpnn",
        parameters={
          "checkpoint_id": "ligandmpnn_v_32_020_25",
          "state_weight_profile": "equal",
        },
      ),
      ArmSpec(
        arm_id="poe_weighted",
        backend="ligandmpnn",
        parameters={
          "checkpoint_id": "ligandmpnn_v_32_020_25",
          "state_weight_profile": "0.7|0.3",
        },
      ),
    ],
    grid=ParamGrid(seed_policy={"arm": "shared"}),
    samples_per_target=8,
    chunk_size=4,
    seed=42,
    parameters={
      "inputs": ["state_a.pdb", "state_b.pdb"],
      "multi_state_strategy": "product",
      "temperature": [0.1, 0.2],
      "backbone_noise": [0.0, 0.2],
      "decoding_order_seed": 7,
      "fixed_position_context": "canonical_order",
    },
  )
  poe_manifest = plan_campaign(poe_spec)
  assert audit_campaign_seed_policy(poe_spec, poe_manifest).ok is True
  poe_report = audit_aminx_campaign_seed_policy(poe_manifest)
  assert poe_report.ok is True
  assert poe_report.findings == ()
  assert poe_report.rows_audited == 4
  assert poe_report.scoped_groups_audited == 1


def test_t_domain_c3_refusals() -> None:
  """Domain C3 refuses every incompatible pairing sharing a seed_scope_key."""
  # 1. Mismatched decoding_order_seed
  r_seed_a = _make_scoped_row(
    job_id="arm_a_chunk_000",
    arm_id="arm_a",
    parameters={"decoding_order_seed": 11},
  )
  r_seed_b = _make_scoped_row(
    job_id="arm_b_chunk_000",
    arm_id="arm_b",
    parameters={"decoding_order_seed": 99},
  )
  rep = audit_aminx_campaign_seed_policy([r_seed_a, r_seed_b])
  assert rep.ok is False
  assert {f.code for f in rep.findings} == {"decoding_order_seed_mismatch"}

  # 2. Mismatched fixed_position_context
  r_ctx_a = _make_scoped_row(
    job_id="arm_a_chunk_000",
    arm_id="arm_a",
    parameters={"fixed_position_context": "canonical_order"},
  )
  r_ctx_b = _make_scoped_row(
    job_id="arm_b_chunk_000",
    arm_id="arm_b",
    parameters={"fixed_position_context": "mutual_context"},
  )
  rep = audit_aminx_campaign_seed_policy([r_ctx_a, r_ctx_b])
  assert rep.ok is False
  assert {f.code for f in rep.findings} == {"fixed_position_context_mismatch"}

  # 3. Mismatched structure list AND reversed structure order
  r_struct_a = _make_scoped_row(
    job_id="arm_a_chunk_000",
    arm_id="arm_a",
    target_input="bead_01",
    parameters={"inputs": ["state_a.pdb", "state_b.pdb"], "multi_state_strategy": "product"},
  )
  r_struct_rev = _make_scoped_row(
    job_id="arm_b_chunk_000",
    arm_id="arm_b",
    target_input="bead_01",
    parameters={"inputs": ["state_b.pdb", "state_a.pdb"], "multi_state_strategy": "product"},
  )
  rep = audit_aminx_campaign_seed_policy([r_struct_a, r_struct_rev])
  assert rep.ok is False
  assert {f.code for f in rep.findings} == {"structure_list_mismatch"}

  # 4. AR-vs-PoE sharing a seed_scope_key
  r_ar = _make_scoped_row(
    job_id="ar_arm_chunk_000",
    arm_id="ar_arm",
    target_input="state_a.pdb",
  )
  r_poe = _make_scoped_row(
    job_id="poe_arm_chunk_000",
    arm_id="poe_arm",
    target_input="state_a.pdb",
    parameters={"inputs": ["state_a.pdb", "state_b.pdb"], "multi_state_strategy": "product"},
  )
  rep = audit_aminx_campaign_seed_policy([r_ar, r_poe])
  assert rep.ok is False
  assert "ar_vs_poe_scope_collision" in {f.code for f in rep.findings}

  # 5. PoE sample_start mismatch
  poe_base_params = {
    "inputs": ["state_a.pdb", "state_b.pdb"],
    "multi_state_strategy": "product",
    "temperature": [0.1, 0.2],
    "backbone_noise": [0.0, 0.2],
  }
  r_poe_s0 = _make_scoped_row(
    job_id="poe_a_chunk_000",
    arm_id="poe_a",
    sample_start=0,
    parameters=poe_base_params,
  )
  r_poe_s4 = _make_scoped_row(
    job_id="poe_b_chunk_000",
    arm_id="poe_b",
    sample_start=4,
    parameters=poe_base_params,
  )
  rep = audit_aminx_campaign_seed_policy([r_poe_s0, r_poe_s4])
  assert rep.ok is False
  assert {f.code for f in rep.findings} == {"poe_sample_start_mismatch"}

  # 6. PoE temp_idx schedule mismatch (reordered temperatures)
  r_poe_t_reordered = _make_scoped_row(
    job_id="poe_b_chunk_000",
    arm_id="poe_b",
    sample_start=0,
    parameters={**poe_base_params, "temperature": [0.2, 0.1]},
  )
  rep = audit_aminx_campaign_seed_policy([r_poe_s0, r_poe_t_reordered])
  assert rep.ok is False
  assert {f.code for f in rep.findings} == {"poe_temp_idx_mismatch"}

  # 7. PoE noise_idx schedule mismatch (reordered backbone_noise)
  r_poe_n_reordered = _make_scoped_row(
    job_id="poe_b_chunk_000",
    arm_id="poe_b",
    sample_start=0,
    parameters={**poe_base_params, "backbone_noise": [0.2, 0.0]},
  )
  rep = audit_aminx_campaign_seed_policy([r_poe_s0, r_poe_n_reordered])
  assert rep.ok is False
  assert {f.code for f in rep.findings} == {"poe_noise_idx_mismatch"}

  # 8. Empty manifest refused
  empty_rep = audit_aminx_campaign_seed_policy([])
  assert empty_rep.ok is False
  assert {f.code for f in empty_rep.findings} == {"empty_manifest"}


# ---------------------------------------------------------------------------
# Real xtrax.campaign.LocalSequentialExecutor execution + resume round-trip
# ---------------------------------------------------------------------------


def test_local_sequential_executor_roundtrip_and_resume(
  tmp_path: Path,
  minimal_model: PrxteinLigandMPNN,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Real LocalSequentialExecutor stages Zarr into attempt_dir, stamps .done.json, and resumes with zero quarantine."""
  monkeypatch.setattr("aminx.host.prep.load_model", lambda **_kwargs: minimal_model)
  # Prove make_aminx_unit_fn NEVER calls legacy run_manifest_row.
  monkeypatch.setattr(
    legacy_campaign,
    "run_manifest_row",
    lambda *_args, **_kwargs: (_ for _ in ()).throw(
      AssertionError("make_aminx_unit_fn must execute inner compute, never run_manifest_row"),
    ),
  )

  spec = CampaignSpec(
    campaign_id="s2b_exec_camp",
    target_inputs=[_PDB_1UBQ],
    arms=[
      ArmSpec(
        arm_id="arm_a",
        backend="proteinmpnn",
        parameters={"checkpoint_id": "proteinmpnn_v_48_020"},
      ),
      ArmSpec(
        arm_id="arm_b",
        backend="proteinmpnn",
        parameters={"checkpoint_id": "proteinmpnn_v_48_020"},
      ),
    ],
    grid=ParamGrid(seed_policy={"arm": "shared"}),
    samples_per_target=2,
    chunk_size=2,
    seed=42,
    parameters={
      "temperature": 1.0,
      "backbone_noise": 0.0,
      "samples_batch_size": 2,
      "max_length": 32,
      "truncation_strategy": "center_crop",
    },
  )
  manifest = attach_client_input_hashes(plan_campaign(spec))
  assert audit_campaign_seed_policy(spec, manifest).ok is True
  assert audit_aminx_campaign_seed_policy(manifest).ok is True

  output_dir = tmp_path / "campaign_out"
  unit_fn = make_aminx_unit_fn()
  # Must be picklable for LocalProcessPoolExecutor / SlurmArrayExecutor.
  assert isinstance(pickle.loads(pickle.dumps(unit_fn)), AminxCampaignUnitFn)  # noqa: S301

  executor = LocalSequentialExecutor(cache_dir="off")
  summary_first = executor.run(manifest, unit_fn, output_dir=str(output_dir))
  assert summary_first.total_units == 2
  assert summary_first.completed_units == 2
  assert summary_first.skipped_units == 0
  assert summary_first.failed_units == 0
  assert not (output_dir / ".quarantine").exists()

  # Verify promoted Zarr stores, xtrax done markers, root attrs, and paired CRN draw identity.
  sampled_seqs: list[np.ndarray] = []
  for row in manifest.rows:
    store_path = _resolve_output_path(output_dir, row)
    done_marker_path = store_path.with_name(f"{store_path.name}.done.json")
    assert store_path.is_dir()
    assert done_marker_path.is_file()
    marker_data = json.loads(done_marker_path.read_text(encoding="utf-8"))
    assert marker_data["schema_version"] == CAMPAIGN_DONE_MARKER_SCHEMA_VERSION
    assert marker_data["manifest_row_hash"] == row.manifest_row_hash
    assert marker_data["input_hash"] == row.input_hash

    val = validate_unit_done(store_path, row, deep_verify=True, quarantine_on_failure=False)
    assert val.is_valid is True

    root = zarr.open_group(str(store_path), mode="r")
    assert root.attrs["seed_hash_schema"] == "seed_scope_v1"
    assert root.attrs["seed_scope_key"] == row.seed_scope_key
    assert "grid_job_seed_hash" in root.attrs
    sampled_seqs.append(np.asarray(root["structure_0"]["sequences"][...]))

  # Both arms share seed_scope_key and identical model/target -> identical sampled draws.
  np.testing.assert_array_equal(sampled_seqs[0], sampled_seqs[1])

  # Second run must cleanly reuse both stores without invoking inner compute or quarantining.
  def _fail_if_called(_spec: SamplingSpecification) -> dict[str, Any]:
    msg = "Inner sample() must not be invoked when xtrax resumes completed units."
    raise AssertionError(msg)

  resume_summary = executor.run(
    manifest,
    make_aminx_unit_fn(sample_fn=_fail_if_called),
    output_dir=str(output_dir),
  )
  assert resume_summary.total_units == 2
  assert resume_summary.completed_units == 0
  assert resume_summary.skipped_units == 2
  assert resume_summary.failed_units == 0
  assert not (output_dir / ".quarantine").exists()


def test_make_aminx_unit_fn_verifies_client_input_hash_and_dispatches_poe(tmp_path: Path) -> None:
  """client_input_hash tampering is refused; multistate rows dispatch to sample_multistate_poe_campaign_row."""
  # 1. Tampered client_input_hash raises InputHashMismatchError before compute runs.
  ar_manifest = attach_client_input_hashes(
    plan_campaign(
      _single_state_campaign_spec(
        arms=[
          ArmSpec(
            arm_id="arm_a",
            backend="proteinmpnn",
            parameters={"checkpoint_id": "proteinmpnn_v_48_020"},
          ),
        ],
      ),
    ),
  )
  tampered_row = dataclasses.replace(ar_manifest.rows[0], client_input_hash="0" * 64)
  compute_called = False

  def _sentinel_sample(_spec: SamplingSpecification) -> dict[str, Any]:
    nonlocal compute_called
    compute_called = True
    return {}

  unit_fn = make_aminx_unit_fn(sample_fn=_sentinel_sample)
  with pytest.raises(InputHashMismatchError, match="client_input_hash mismatch"):
    unit_fn(tampered_row)
  assert compute_called is False

  # 2. Multistate PoE row dispatches to sample_multistate_poe_campaign_row inside LocalSequentialExecutor.
  poe_spec = CampaignSpec(
    campaign_id="poe_dispatch",
    target_inputs=["bead_01"],
    arms=[
      ArmSpec(
        arm_id="poe_arm",
        backend="ligandmpnn",
        parameters={"checkpoint_id": "ligandmpnn_v_32_020_25"},
      ),
    ],
    samples_per_target=2,
    chunk_size=2,
    seed=7,
    parameters={
      "inputs": ["state_a.pdb", "state_b.pdb"],
      "multi_state_strategy": "product",
      "temperature": [0.1, 0.2],
      "backbone_noise": 0.0,
    },
  )
  poe_manifest = attach_client_input_hashes(plan_campaign(poe_spec))
  seen_poe_specs: list[SamplingSpecification] = []

  def _fake_poe_runner(spec: SamplingSpecification) -> dict[str, Any]:
    seen_poe_specs.append(spec)
    out = Path(str(spec.output_h5_path))
    grp = zarr.open_group(str(out), mode="w", zarr_format=3)
    grp.attrs["multistate_poe_fused"] = 1
    sub = grp.create_group("poe_fused")
    sub.create_array("sequences", data=np.zeros((2, 1, 2, 4), dtype=np.int32))
    return {"output_zarr_path": str(out)}

  poe_out = tmp_path / "poe_out"
  poe_exec = LocalSequentialExecutor(cache_dir="off")
  poe_summary = poe_exec.run(
    poe_manifest,
    make_aminx_unit_fn(sample_fn=_sentinel_sample, multistate_poe_fn=_fake_poe_runner),
    output_dir=str(poe_out),
  )
  assert poe_summary.completed_units == 1
  assert poe_summary.failed_units == 0
  assert compute_called is False
  assert len(seen_poe_specs) == 1
  assert seen_poe_specs[0].inputs == ["state_a.pdb", "state_b.pdb"]
  assert seen_poe_specs[0].batch_size == 2


# ---------------------------------------------------------------------------
# Schema bridging, driver backend_arm_id, fixed_policy, & loud refusals
# ---------------------------------------------------------------------------


def test_driver_arm_maps_backend_arm_id_and_exports_work() -> None:
  """Driver-backed arms map arm_id -> backend_arm_id and aminx.host exports are wired."""
  spec = CampaignSpec(
    campaign_id="driver_camp",
    target_inputs=[_PDB_1UBQ],
    arms=[
      ArmSpec(
        arm_id="caliby_arm",
        backend="caliby",
        parameters={"checkpoint_id": "caliby"},
      ),
      ArmSpec(
        arm_id="potts_shorthand",
        backend="potts",
        parameters={},
      ),
      ArmSpec(
        arm_id="stock_arm",
        backend="proteinmpnn",
        parameters={"checkpoint_id": "proteinmpnn_v_48_020"},
      ),
    ],
    samples_per_target=2,
    chunk_size=2,
    seed=42,
  )
  manifest = plan_campaign(spec)
  rows = rows_from_xtrax(manifest)
  by_arm = {r["arm_id"]: r for r in rows}

  assert by_arm["caliby_arm"]["model_family"] == "caliby"
  assert by_arm["caliby_arm"]["backend_arm_id"] == "caliby_arm"
  assert by_arm["potts_shorthand"]["model_family"] == "pottsmpnn"
  assert by_arm["potts_shorthand"]["backend_arm_id"] == "potts_shorthand"
  assert by_arm["potts_shorthand"]["checkpoint_id"] == "pottsmpnn_vanilla_20"
  assert by_arm["stock_arm"]["model_family"] == "proteinmpnn"
  assert "backend_arm_id" not in by_arm["stock_arm"]

  # Lazy exports from aminx.host resolve cleanly.
  assert aminx_host.spec_from_xtrax_row is spec_from_xtrax_row
  assert aminx_host.rows_from_xtrax is rows_from_xtrax
  assert aminx_host.audit_aminx_campaign_seed_policy is audit_aminx_campaign_seed_policy
  assert aminx_host.make_aminx_unit_fn is make_aminx_unit_fn


def test_fixed_policy_inline_and_loud_validation_refusals() -> None:
  """Inline fixed_policy wires fixed_mask/fixed_tokens; unknown/contradictory knobs refuse loudly."""
  # Inline fixed_policy declaration wires fixed_mask and fixed_tokens cleanly.
  inline_row = _make_scoped_row(
    job_id="inline_chunk_000",
    arm_id="arm_a",
    seed_scope_key=None,
    parameters={"max_length": 16, "fixed_policy": "H1|D3"},
  )
  inline_spec = spec_from_xtrax_row(inline_row)
  assert inline_spec.fixed_mask is not None
  assert inline_spec.fixed_tokens is not None
  assert np.asarray(inline_spec.fixed_mask).shape == (16,)
  assert np.asarray(inline_spec.fixed_mask).sum() == pytest.approx(2.0)

  # Unknown knob with typo suggestion refused loudly (never silently dropped).
  bad_knob_row = _make_scoped_row(
    job_id="bad_knob_chunk_000",
    arm_id="arm_a",
    seed_scope_key=None,
    parameters={"temperatur": 0.2},
  )
  with pytest.raises(ValueError, match="did you mean 'temperature'"):
    spec_from_xtrax_row(bad_knob_row)

  # Excluded field refused loudly.
  excluded_row = _make_scoped_row(
    job_id="excluded_chunk_000",
    arm_id="arm_a",
    seed_scope_key=None,
    parameters={"decoding_order_fn": "custom_fn"},
  )
  with pytest.raises(SpecPartitionError, match="decoding_order_fn"):
    spec_from_xtrax_row(excluded_row)

  # Bare symbolic fixed_policy without fixed_mask or fixed_arms mapping refused loudly.
  bare_policy_row = _make_scoped_row(
    job_id="bare_policy_chunk_000",
    arm_id="arm_a",
    seed_scope_key=None,
    parameters={"fixed_policy": "catalytic_triad"},
  )
  with pytest.raises(ValueError, match="Refusing to silently design every residue"):
    spec_from_xtrax_row(bare_policy_row)

  # Contradictory fixed_policy='none' with non-empty fixed_mask refused loudly.
  contra_mask_row = _make_scoped_row(
    job_id="contra_mask_chunk_000",
    arm_id="arm_a",
    seed_scope_key=None,
    parameters={"max_length": 4, "fixed_policy": "none", "fixed_mask": [1.0, 0.0, 0.0, 0.0]},
  )
  with pytest.raises(ValueError, match="contradictory"):
    spec_from_xtrax_row(contra_mask_row)

  # Unsupported arm_backend refused loudly.
  bad_backend_row = _make_scoped_row(
    job_id="bad_backend_chunk_000",
    arm_id="arm_a",
    seed_scope_key=None,
    arm_backend="not_a_real_backend",
  )
  with pytest.raises(ValueError, match="Unsupported xtrax arm_backend"):
    spec_from_xtrax_row(bad_backend_row)

  # Authoritative field conflicts refused loudly.
  bad_grid_row = _make_scoped_row(
    job_id="bad_grid_chunk_000",
    arm_id="arm_a",
    seed_scope_key=None,
    parameters={"grid_mode": False},
  )
  with pytest.raises(ValueError, match="grid_mode"):
    spec_from_xtrax_row(bad_grid_row)

  bad_seed_row = _make_scoped_row(
    job_id="bad_seed_chunk_000",
    arm_id="arm_a",
    seed=42,
    seed_scope_key=None,
    parameters={"random_seed": 99},
  )
  with pytest.raises(ValueError, match="random_seed"):
    spec_from_xtrax_row(bad_seed_row)

  # sampling_spec_payload_from_xtrax_row matches campaign_sampling_spec_payload contract.
  clean_payload = sampling_spec_payload_from_xtrax_row(inline_row)
  assert clean_payload["campaign_mode"] is True
  assert clean_payload["grid_mode"] is True
  assert clean_payload["job_id"] == "inline"


def test_base_spec_interactions_poe_batch_size_driver_num_samples_and_cross_family_refusal() -> (
  None
):
  """Regression tests for base_spec with PoE batch_size, driver num_samples, cross-family checkpoints, and fixed_group."""
  # 1. base_spec with default batch_size=32 + multistate PoE row -> batch_size == len(inputs).
  base_default = SamplingSpecification(
    inputs=[_PDB_1UBQ],
    checkpoint_id="ligandmpnn_v_32_020_25",
  )
  assert base_default.batch_size == 32
  poe_row = build_manifest_row(
    campaign_id="base_poe",
    job_id="bead_01_arm_poe_chunk_000",
    chunk_id=0,
    sample_start=0,
    sample_count=4,
    target_input="bead_01",
    arm_id="poe",
    arm_backend="ligandmpnn",
    seed=42,
    parameters={
      "inputs": ["state_a.pdb", "state_b.pdb"],
      "multi_state_strategy": "product",
      "temperature": 0.2,
    },
  )
  poe_spec = spec_from_xtrax_row(poe_row, base_spec=base_default)
  assert poe_spec.inputs == ["state_a.pdb", "state_b.pdb"]
  assert poe_spec.batch_size == 2
  assert poe_spec.num_samples == 4

  # 2. base_spec (default num_samples=1) + driver-backed arm with sample_count=6 -> num_samples == 6.
  base_driver = SamplingSpecification(inputs=[_PDB_1UBQ], checkpoint_id="caliby")
  assert base_driver.num_samples == 1
  driver_row = build_manifest_row(
    campaign_id="base_driver",
    job_id="1ubq_arm_caliby_chunk_000",
    chunk_id=0,
    sample_start=0,
    sample_count=6,
    target_input=_PDB_1UBQ,
    arm_id="caliby_arm",
    arm_backend="caliby",
    seed=42,
    parameters={"checkpoint_id": "caliby"},
  )
  driver_spec = spec_from_xtrax_row(driver_row, base_spec=base_driver)
  assert driver_spec.model_family == "caliby"
  assert driver_spec.num_samples == 6
  assert driver_spec.sample_count == 6

  # 3. Cross-family switch on base_spec without checkpoint_id override is refused loudly.
  base_protein = SamplingSpecification(
    inputs=[_PDB_1UBQ],
    checkpoint_id="proteinmpnn_v_48_020",
  )
  cross_family_row = build_manifest_row(
    campaign_id="cross_fam",
    job_id="1ubq_arm_lig_chunk_000",
    chunk_id=0,
    sample_start=0,
    sample_count=2,
    target_input=_PDB_1UBQ,
    arm_id="lig",
    arm_backend="ligandmpnn",
    seed=42,
    parameters={},
  )
  with pytest.raises(ValueError, match="without overriding checkpoint_id"):
    spec_from_xtrax_row(cross_family_row, base_spec=base_protein)

  # Same cross-family switch WITH explicit checkpoint_id succeeds cleanly.
  cross_family_explicit = build_manifest_row(
    campaign_id="cross_fam",
    job_id="1ubq_arm_lig_chunk_000",
    chunk_id=0,
    sample_start=0,
    sample_count=2,
    target_input=_PDB_1UBQ,
    arm_id="lig",
    arm_backend="ligandmpnn",
    seed=42,
    parameters={"checkpoint_id": "ligandmpnn_v_32_020_25"},
  )
  lig_spec = spec_from_xtrax_row(cross_family_explicit, base_spec=base_protein)
  assert lig_spec.model_family == "ligandmpnn"
  assert lig_spec.checkpoint_id == "ligandmpnn_v_32_020_25"

  # 4. Symbolic fixed_policy cannot silently reuse base_spec.fixed_mask from another fixed_group.
  base_with_mask = SamplingSpecification(
    inputs=[_PDB_1UBQ],
    checkpoint_id="proteinmpnn_v_48_020",
    max_length=8,
    fixed_mask=np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    fixed_group="triad_a",
  )
  mismatched_policy_row = _make_scoped_row(
    job_id="mismatch_pol_chunk_000",
    arm_id="arm_a",
    seed_scope_key=None,
    parameters={"max_length": 8, "fixed_policy": "triad_b"},
  )
  with pytest.raises(ValueError, match=r"conflicts with base_spec\.fixed_group"):
    spec_from_xtrax_row(mismatched_policy_row, base_spec=base_with_mask)

  matching_policy_row = _make_scoped_row(
    job_id="match_pol_chunk_000",
    arm_id="arm_a",
    seed_scope_key=None,
    parameters={"max_length": 8, "fixed_policy": "triad_a"},
  )
  matched_spec = spec_from_xtrax_row(matching_policy_row, base_spec=base_with_mask)
  assert matched_spec.fixed_group == "triad_a"
  assert matched_spec.fixed_mask is not None



# ---------------------------------------------------------------------------
# altloc: xtrax decides reuse from its own hash of the row parameters
# ---------------------------------------------------------------------------


def test_explicit_altloc_in_parameters_gives_new_row_identities() -> None:
  """An ``altloc`` written into ``parameters`` sets a row apart from one that never said it."""
  base = {"temperature": 0.2, "backbone_noise": 0.0, "max_length": 32}
  silent = plan_campaign(_single_state_campaign_spec(parameters=base))
  said = plan_campaign(_single_state_campaign_spec(parameters={**base, "altloc": "first"}))
  for old, new in zip(silent.rows, said.rows, strict=True):
    assert old.input_hash != new.input_hash
    assert old.manifest_row_hash != new.manifest_row_hash
    assert spec_from_xtrax_row(new).altloc == "first"

  # ``base_spec`` reaches the computation but not xtrax's hashes, so it cannot set rows apart.
  other = SamplingSpecification(inputs=["x.pdb"], altloc="occupancy")
  assert spec_from_xtrax_row(silent.rows[0], base_spec=other).altloc == "occupancy"
  assert spec_from_xtrax_row(silent.rows[0]).altloc == "first"


def _stale_campaign_spec(**parameters: Any) -> CampaignSpec:  # noqa: ANN401
  return _single_state_campaign_spec(
    campaign_id="stale_reuse",
    arms=[
      ArmSpec(
        arm_id="arm_a",
        backend="proteinmpnn",
        parameters={"checkpoint_id": "proteinmpnn_v_48_020"},
      ),
    ],
    samples_per_target=2,
    chunk_size=2,
    parameters={"temperature": 1.0, "max_length": 128, **parameters},
  )


def _write_store(spec: SamplingSpecification) -> dict[str, Any]:
  zarr.open_group(str(spec.output_h5_path), mode="w").attrs["written"] = True
  return {}


def _fail_if_computed(_spec: SamplingSpecification) -> dict[str, Any]:
  msg = "a unit was computed"
  raise AssertionError(msg)


def _folder_from_the_old_rules(output_dir: Path, monkeypatch: pytest.MonkeyPatch) -> CampaignManifest:
  """A finished campaign as the earlier rules left it: rows carry no reuse key, epoch 5."""
  manifest = plan_campaign(_stale_campaign_spec())
  with monkeypatch.context() as patched:
    patched.setattr(legacy_campaign, "SAMPLING_NUMERICS_EPOCH", 5)
    rows = [
      dataclasses.replace(row, client_input_hash=compute_xtrax_row_input_hash(row)[0])
      for row in manifest.rows
    ]
  manifest = dataclasses.replace(manifest, rows=rows)

  def _old_unit(row: ManifestRow) -> None:
    zarr.open_group(row.output_locator, mode="w").attrs["old"] = True

  done = LocalSequentialExecutor(cache_dir="off").run(manifest, _old_unit, output_dir=str(output_dir))
  assert done.completed_units == len(manifest.rows)
  return manifest


def _stores(output_dir: Path) -> dict[str, bytes]:
  return {
    str(path.relative_to(output_dir)): path.read_bytes()
    for path in sorted(output_dir.rglob("*"))
    if path.is_file() and ".zarr" in str(path)
  }


def test_resuming_an_old_manifest_is_refused_not_reused(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  manifest = _folder_from_the_old_rules(tmp_path, monkeypatch)
  before = _stores(tmp_path)

  with pytest.raises(legacy_campaign.InputHashMismatchError, match="attach_client_input_hashes"):
    LocalSequentialExecutor(cache_dir="off").run(
      manifest, make_aminx_unit_fn(sample_fn=_fail_if_computed), output_dir=str(tmp_path),
    )
  assert _stores(tmp_path) == before


def test_replanning_over_an_old_folder_recomputes_and_keeps_the_old_stores(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  _folder_from_the_old_rules(tmp_path, monkeypatch)
  before = _stores(tmp_path)

  manifest = attach_client_input_hashes(plan_campaign(_stale_campaign_spec()))
  summary = LocalSequentialExecutor(cache_dir="off").run(
    manifest, make_aminx_unit_fn(sample_fn=_write_store), output_dir=str(tmp_path),
  )
  assert (summary.completed_units, summary.skipped_units) == (len(manifest.rows), 0)
  after = _stores(tmp_path)
  assert {name: after[name] for name in before} == before

  again = LocalSequentialExecutor(cache_dir="off").run(
    manifest, make_aminx_unit_fn(sample_fn=_fail_if_computed), output_dir=str(tmp_path),
  )
  assert (again.completed_units, again.skipped_units) == (0, len(manifest.rows))


@pytest.mark.parametrize(
  "setting",
  [
    {"altloc": "occupancy"},
    {"residue_reading": "proteinmpnn"},
    {"gap_averaging": "all_states"},
    {"tie_combination": "weighted_mean"},
  ],
)
def test_a_setting_that_changes_results_gives_a_new_unit(setting: dict[str, Any]) -> None:
  plain = attach_client_input_hashes(plan_campaign(_stale_campaign_spec()))
  changed = attach_client_input_hashes(plan_campaign(_stale_campaign_spec(**setting)))
  assert plain.rows[0].output_locator != changed.rows[0].output_locator


def test_a_base_spec_change_is_refused_for_finished_units(tmp_path: Path) -> None:
  manifest = attach_client_input_hashes(plan_campaign(_stale_campaign_spec()))
  LocalSequentialExecutor(cache_dir="off").run(
    manifest, make_aminx_unit_fn(sample_fn=_write_store), output_dir=str(tmp_path),
  )
  base = SamplingSpecification(inputs=[_PDB_1UBQ], altloc="occupancy")
  with pytest.raises(legacy_campaign.InputHashMismatchError):
    LocalSequentialExecutor(cache_dir="off").run(
      manifest,
      make_aminx_unit_fn(base_spec=base, sample_fn=_fail_if_computed),
      output_dir=str(tmp_path),
    )


def test_importing_the_bridge_guards_the_executors_before_any_unit_fn_exists() -> None:
  code = (
    "import aminx.host.xtrax_campaign\n"
    "from xtrax.campaign import LocalProcessPoolExecutor, LocalSequentialExecutor\n"
    "for executor in (LocalSequentialExecutor, LocalProcessPoolExecutor):\n"
    "  assert executor.run._aminx_reuse_guard\n"
  )
  subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})  # noqa: S603


def test_a_unit_from_another_numerics_epoch_is_not_reused(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  with monkeypatch.context() as patched:
    patched.setattr(legacy_campaign, "SAMPLING_NUMERICS_EPOCH", 5)
    manifest = attach_client_input_hashes(plan_campaign(_stale_campaign_spec()))
    LocalSequentialExecutor(cache_dir="off").run(
      manifest, make_aminx_unit_fn(sample_fn=_write_store), output_dir=str(tmp_path),
    )
  before = _stores(tmp_path)

  with pytest.raises(legacy_campaign.InputHashMismatchError, match="another reuse key"):
    LocalSequentialExecutor(cache_dir="off").run(
      manifest, make_aminx_unit_fn(sample_fn=_fail_if_computed), output_dir=str(tmp_path),
    )
  assert _stores(tmp_path) == before


_TASK_MODULES = {
  "bridge": "from aminx.host.xtrax_campaign import make_aminx_unit_fn\nunit = make_aminx_unit_fn()\n",
  "wrapped": "def unit(row):\n  raise AssertionError('a unit was computed')\n",
  "absent": None,
}


@pytest.mark.parametrize("task", sorted(_TASK_MODULES))
def test_slurm_submission_does_not_reuse_an_old_folder(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: str,
) -> None:
  """``SlurmArrayExecutor`` ignores the unit function given to it and imports ``fn_spec``."""
  manifest = _folder_from_the_old_rules(tmp_path, monkeypatch)
  before = _stores(tmp_path)
  module = f"aminx_reuse_task_{task}"
  source = _TASK_MODULES[task]
  if source is not None:
    (tmp_path / f"{module}.py").write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
  executor = SlurmArrayExecutor(
    manifest_path=tmp_path / "manifest.json", fn_spec=f"{module}:unit", compilation_cache="off",
  )

  with pytest.raises(legacy_campaign.InputHashMismatchError):
    executor.run(manifest, None, output_dir=str(tmp_path))
  with pytest.raises(legacy_campaign.InputHashMismatchError):
    executor.generate_script(manifest, tmp_path)
  assert _stores(tmp_path) == before
  assert not (tmp_path / "submit_campaign.sh").exists()


def test_a_wrapping_unit_fn_does_not_reuse_an_old_folder(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  manifest = _folder_from_the_old_rules(tmp_path, monkeypatch)
  inner = make_aminx_unit_fn(sample_fn=_fail_if_computed)

  with pytest.raises(legacy_campaign.InputHashMismatchError, match="no numerics epoch"):
    LocalSequentialExecutor(cache_dir="off").run(
      manifest, lambda row: inner(row), output_dir=str(tmp_path),
    )


def test_the_reuse_check_leaves_other_campaigns_alone(tmp_path: Path) -> None:
  manifest = plan_campaign(_stale_campaign_spec())
  rows = [dataclasses.replace(row, arm_backend="not_an_aminx_backend") for row in manifest.rows]
  manifest = dataclasses.replace(manifest, rows=rows)

  def _unit(row: ManifestRow) -> None:
    zarr.open_group(row.output_locator, mode="w").attrs["other"] = True

  executor = LocalSequentialExecutor(cache_dir="off")
  executor.run(manifest, _unit, output_dir=str(tmp_path))
  again = executor.run(manifest, _unit, output_dir=str(tmp_path))
  assert again.skipped_units == len(rows)


@pytest.mark.parametrize("route", ["wrapper", "unimportable_fn_spec"])
def test_another_epoch_is_not_reused_where_the_unit_fn_cannot_be_looked_into(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str,
) -> None:
  with monkeypatch.context() as patched:
    patched.setattr(legacy_campaign, "SAMPLING_NUMERICS_EPOCH", 5)
    manifest = attach_client_input_hashes(plan_campaign(_stale_campaign_spec()))
    LocalSequentialExecutor(cache_dir="off").run(
      manifest, make_aminx_unit_fn(sample_fn=_write_store), output_dir=str(tmp_path),
    )
  before = _stores(tmp_path)

  with pytest.raises(legacy_campaign.InputHashMismatchError, match="numerics epoch"):
    if route == "wrapper":
      inner = make_aminx_unit_fn(sample_fn=_fail_if_computed)
      LocalSequentialExecutor(cache_dir="off").run(
        manifest, lambda row: inner(row), output_dir=str(tmp_path),
      )
    else:
      SlurmArrayExecutor(
        manifest_path=tmp_path / "manifest.json",
        fn_spec="no_such_module:unit",
        compilation_cache="off",
      ).run(manifest, None, output_dir=str(tmp_path))
  assert _stores(tmp_path) == before


def test_the_unit_function_itself_refuses_an_unattached_row(tmp_path: Path) -> None:
  manifest = plan_campaign(_stale_campaign_spec())
  unit = make_aminx_unit_fn(output_dir=tmp_path, sample_fn=_fail_if_computed)
  with pytest.raises(legacy_campaign.InputHashMismatchError, match="no reuse key"):
    unit(manifest.rows[0])


def test_the_refusal_says_what_helps_another_packages_rows(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  manifest = _folder_from_the_old_rules(tmp_path, monkeypatch)
  with pytest.raises(legacy_campaign.InputHashMismatchError) as caught:
    LocalSequentialExecutor(cache_dir="off").run(
      manifest, lambda _row: None, output_dir=str(tmp_path),
    )
  message = str(caught.value)
  assert "another package" in message
  assert "resume them in a process that does not import aminx.host.xtrax_campaign" in message
  assert "a new output folder works for one run only" in message


def test_a_new_folder_helps_rows_without_a_key_for_one_run_only(tmp_path: Path) -> None:
  manifest = plan_campaign(_stale_campaign_spec())

  def _own_unit(row: ManifestRow) -> None:
    zarr.open_group(row.output_locator, mode="w").attrs["own"] = True

  executor = LocalSequentialExecutor(cache_dir="off")
  first = executor.run(manifest, _own_unit, output_dir=str(tmp_path))
  assert first.completed_units == len(manifest.rows)
  with pytest.raises(legacy_campaign.InputHashMismatchError):
    executor.run(manifest, _own_unit, output_dir=str(tmp_path))


def test_a_new_folder_does_not_help_the_aminx_unit_with_an_unattached_row(tmp_path: Path) -> None:
  manifest = plan_campaign(_stale_campaign_spec())
  with pytest.raises(legacy_campaign.InputHashMismatchError, match="new output folder alone does not"):
    LocalSequentialExecutor(cache_dir="off").run(
      manifest, make_aminx_unit_fn(sample_fn=_fail_if_computed), output_dir=str(tmp_path),
    )


@pytest.mark.parametrize(
  "name", ["LocalSequentialExecutor", "LocalProcessPoolExecutor", "SlurmArrayExecutor"],
)
def test_a_missing_executor_class_raises_instead_of_going_unguarded(
  name: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
  from xtrax import campaign as xtrax_campaign_package  # noqa: PLC0415

  from aminx.host import xtrax_campaign as bridge  # noqa: PLC0415

  monkeypatch.delattr(xtrax_campaign_package, name)
  with pytest.raises(AttributeError, match=name):
    bridge._guard_xtrax_executors()  # noqa: SLF001


def _one_arm(backend: str, **base: Any) -> tuple[ManifestRow, SamplingSpecification]:  # noqa: ANN401
  spec = _single_state_campaign_spec(
    campaign_id="one_arm",
    arms=[ArmSpec(arm_id="arm_a", backend=backend, parameters={})],
    samples_per_target=1,
    chunk_size=1,
    parameters={"max_length": 128},
  )
  base_spec = SamplingSpecification(inputs=_PDB_1UBQ, **base)
  manifest = attach_client_input_hashes(plan_campaign(spec), base_spec=base_spec)
  (row,) = manifest.rows
  return row, base_spec


class _Loaded(Exception):  # noqa: N818
  """Raised in place of loading weights."""


@pytest.mark.parametrize(
  ("name", "value"),
  [
    ("chain_id", "A"),
    ("omit_aa", ("A",)),
    ("backbone_noise", 0.2),
    ("temperature", 0.7),
    ("tied_positions", [(1, 2)]),
    ("fixed_positions", [1, 2]),
    (None, None),
  ],
)
def test_the_xtrax_thermompnn_unit_refuses_what_it_would_drop(
  name: str | None,
  value: Any,  # noqa: ANN401
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  def load(_self: Any, _spec: Any) -> Any:  # noqa: ANN401
    raise _Loaded

  monkeypatch.setattr(ThermoMPNNDriver, "load", load)
  row, base_spec = _one_arm("thermompnn", **({} if name is None else {name: value}))
  unit = AminxCampaignUnitFn(base_spec=base_spec, output_dir=tmp_path)
  expected, match = (_Loaded, None) if name is None else (ValueError, name)
  with pytest.raises(expected, match=match):
    unit(replace(row, output_locator=str(tmp_path / "unit.zarr")))


@pytest.mark.parametrize(("backend", "own"), [("caliby", 0.01), ("protonpottsmpnn", 0.05)])
def test_an_xtrax_arm_resolves_an_unset_temperature_for_its_family(
  backend: str,
  own: float,
) -> None:
  row, base_spec = _one_arm(backend)
  assert spec_from_xtrax_row(row, base_spec=base_spec).temperature == (own,)


@pytest.mark.parametrize("altloc", ["all", "occupancy"])
def test_the_xtrax_thermompnn_unit_carries_altloc(
  altloc: str,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  seen: list[Any] = []

  def load(_self: Any, spec: Any) -> Any:  # noqa: ANN401
    seen.append(spec.altloc)
    raise _Loaded

  monkeypatch.setattr(ThermoMPNNDriver, "load", load)
  row, base_spec = _one_arm("thermompnn", altloc=altloc)
  unit = AminxCampaignUnitFn(base_spec=base_spec, output_dir=tmp_path)
  with pytest.raises(_Loaded):
    unit(replace(row, output_locator=str(tmp_path / "unit.zarr")))
  assert seen == [altloc]


@pytest.mark.parametrize("numbering", ["proteinmpnn", "pdb_number"])
def test_the_xtrax_thermompnn_unit_carries_residue_numbering(
  numbering: str,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  seen: list[Any] = []

  def load(_self: Any, spec: Any) -> Any:  # noqa: ANN401
    seen.append(spec.residue_numbering)
    raise _Loaded

  monkeypatch.setattr(ThermoMPNNDriver, "load", load)
  row, base_spec = _one_arm("thermompnn", residue_numbering=numbering)
  unit = AminxCampaignUnitFn(base_spec=base_spec, output_dir=tmp_path)
  with pytest.raises(_Loaded):
    unit(replace(row, output_locator=str(tmp_path / "unit.zarr")))
  assert seen == [numbering]


@pytest.mark.parametrize("family", ["pottsmpnn", "lasermpnn", "caliby", "fampnn"])
def test_an_xtrax_unit_writes_every_design(
  family: str,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  import zarr  # noqa: PLC0415

  from tests.host.test_driver_campaign_chunks import _weights  # noqa: PLC0415

  base_spec = SamplingSpecification(inputs=_PDB_1UBQ, **_weights(family, tmp_path, monkeypatch))
  arms = [ArmSpec(arm_id="arm_a", backend=family, parameters={})]
  spec = _single_state_campaign_spec(
    campaign_id="count",
    arms=arms,
    samples_per_target=3,
    chunk_size=3,
    parameters={"max_length": 128},
  )
  (row,) = attach_client_input_hashes(plan_campaign(spec), base_spec=base_spec).rows
  store = tmp_path / "unit.zarr"
  AminxCampaignUnitFn(base_spec=base_spec, output_dir=tmp_path)(replace(row, output_locator=str(store)))
  root = zarr.open_group(str(store), mode="r")
  designs = sum(
    node.shape[0]
    for path, node in root.members(max_depth=None)
    if isinstance(node, zarr.Array) and path.rsplit("/", 1)[-1] in ("sequence", "sequences")
  )
  assert designs == 3
