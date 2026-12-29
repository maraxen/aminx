"""S0 golden seed keys, unit hashes, and legacy-resume probe for campaign composition (#3982).

Captured on unmodified ``aminx`` ``main`` (commit ``769004bc``, ``_SEED_HASH_SCHEMA_PIN="grid_v1"``,
``SAMPLING_NUMERICS_EPOCH=5``) BEFORE ``seed_scope_key`` exists on ``SamplingSpecification``.

NEVER regenerate these pinned digests blindly to make a failing test pass: a drift here
means a refactor silently changed PRNG streams, manifest row hashes, or unit input hashes
and broke reproducibility / done-marker resume for existing stores.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest
import zarr
from xtrax.run import zarr_content_digest

from aminx.host import _sampling_grid_lineage as gl
from aminx.host.campaign import (
  InputHashMismatchError,
  _done_marker_path,
  _read_done_marker,
  _validate_done_marker,
  _write_done_marker,
  build_manifest_row,
  compute_unit_input_hash,
)
from aminx.host.spec_partition import campaign_sampling_spec_payload
from aminx.run.spec_json import _coerce_field_value, migrate_removed_spec_keys
from aminx.run.specs import SamplingSpecification

_COMMON_OWNED: dict[str, Any] = {
  "samples_chunk_size": 16,
  "output_path": "/golden/out/row.zarr",
  "output_zarr_path": "/golden/out/row.zarr",
  "output_h5_path": "/golden/out/row.zarr",
}

_ROW_DEFS: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
  (
    "proteinmpnn_default",
    {
      "inputs": ["golden/1ubq.pdb"],
      "model_family": "proteinmpnn",
      "checkpoint_id": "proteinmpnn_v_48_020",
      "random_seed": 42,
      "temperature": 0.1,
      "backbone_noise": 0.0,
      "campaign_mode": True,
      "return_logits": False,
    },
    {"job_id": "s0_job_00", "chunk_id": 0, "sample_start": 0, "sample_count": 16},
  ),
  (
    "proteinmpnn_seed0",
    {
      "inputs": ["golden/1ubq.pdb"],
      "model_family": "proteinmpnn",
      "checkpoint_id": "proteinmpnn_v_48_020",
      "random_seed": 0,
      "temperature": 0.1,
      "backbone_noise": 0.0,
      "campaign_mode": True,
      "return_logits": False,
    },
    {"job_id": "s0_job_01", "chunk_id": 0, "sample_start": 0, "sample_count": 16},
  ),
  (
    "proteinmpnn_multi_temp_noise",
    {
      "inputs": ["golden/1ubq.pdb"],
      "model_family": "proteinmpnn",
      "checkpoint_id": "proteinmpnn_v_48_020",
      "random_seed": 42,
      "temperature": (0.1, 0.2, 0.3),
      "backbone_noise": (0.0, 0.02),
      "campaign_mode": True,
      "return_logits": False,
    },
    {"job_id": "s0_job_02", "chunk_id": 2, "sample_start": 32, "sample_count": 16},
  ),
  (
    "proteinmpnn_order_seed",
    {
      "inputs": ["golden/1ubq.pdb"],
      "model_family": "proteinmpnn",
      "checkpoint_id": "proteinmpnn_v_48_020",
      "random_seed": 42,
      "temperature": 0.1,
      "backbone_noise": 0.0,
      "decoding_order_seed": 7,
      "fixed_position_context": "canonical_order",
      "campaign_mode": True,
      "return_logits": False,
    },
    {"job_id": "s0_job_03", "chunk_id": 0, "sample_start": 0, "sample_count": 16},
  ),
  (
    "proteinmpnn_fixed_mask_tokens",
    {
      "inputs": ["golden/1ubq.pdb"],
      "model_family": "proteinmpnn",
      "checkpoint_id": "proteinmpnn_v_48_020",
      "random_seed": 42,
      "temperature": 0.1,
      "backbone_noise": 0.0,
      "fixed_mask": [1, 0, 1, 0],
      "fixed_tokens": [0, 0, 5, 0],
      "campaign_mode": True,
      "return_logits": False,
    },
    {"job_id": "s0_job_04", "chunk_id": 0, "sample_start": 0, "sample_count": 16},
  ),
  (
    "ligandmpnn_conditioned",
    {
      "inputs": ["golden/1ubq.pdb"],
      "model_family": "ligandmpnn",
      "checkpoint_id": "ligandmpnn_v_32_020_25",
      "random_seed": 42,
      "temperature": 0.1,
      "backbone_noise": 0.0,
      "ligand_conditioning": True,
      "sidechain_conditioning": True,
      "campaign_mode": True,
      "return_logits": False,
    },
    {"job_id": "s0_job_05", "chunk_id": 0, "sample_start": 0, "sample_count": 16},
  ),
  (
    "ligandmpnn_ablated",
    {
      "inputs": ["golden/1ubq.pdb"],
      "model_family": "ligandmpnn",
      "checkpoint_id": "ligandmpnn_v_32_020_25",
      "random_seed": 42,
      "temperature": 0.1,
      "backbone_noise": 0.0,
      "ligand_conditioning": False,
      "sidechain_conditioning": False,
      "campaign_mode": True,
      "return_logits": False,
    },
    {"job_id": "s0_job_06", "chunk_id": 0, "sample_start": 0, "sample_count": 16},
  ),
  (
    "proteinmpnn_pssm_inactive_defaults",
    {
      "inputs": ["golden/1ubq.pdb"],
      "model_family": "proteinmpnn",
      "checkpoint_id": "proteinmpnn_v_48_020",
      "random_seed": 42,
      "temperature": 0.1,
      "backbone_noise": 0.0,
      "pssm_jsonl": None,
      "pssm_multi": 0.0,
      "pssm_threshold": 0.0,
      "pssm_log_odds_flag": False,
      "pssm_bias_flag": False,
      "campaign_mode": True,
      "return_logits": False,
    },
    {"job_id": "s0_job_00", "chunk_id": 0, "sample_start": 0, "sample_count": 16},
  ),
  (
    "proteinmpnn_pssm_active",
    {
      "inputs": ["golden/1ubq.pdb"],
      "model_family": "proteinmpnn",
      "checkpoint_id": "proteinmpnn_v_48_020",
      "random_seed": 42,
      "temperature": 0.1,
      "backbone_noise": 0.0,
      "pssm_multi": 0.5,
      "pssm_bias_flag": True,
      "campaign_mode": True,
      "return_logits": False,
    },
    {"job_id": "s0_job_08", "chunk_id": 0, "sample_start": 0, "sample_count": 16},
  ),
  (
    "multistate_poe_fused",
    {
      "inputs": ["golden/state_a.pdb", "golden/state_b.pdb"],
      "model_family": "proteinmpnn",
      "checkpoint_id": "proteinmpnn_v_48_020",
      "random_seed": 42,
      "multi_state_strategy": "product",
      "temperature": 0.1,
      "backbone_noise": 0.0,
      "campaign_mode": True,
      "return_logits": False,
    },
    {"job_id": "s0_job_poe", "chunk_id": 1, "sample_start": 16, "sample_count": 16},
  ),
]

_ROW_DEF_BY_NAME: dict[str, tuple[int, dict[str, Any], dict[str, Any]]] = {
  name: (idx, spec_kw, owned_kw) for idx, (name, spec_kw, owned_kw) in enumerate(_ROW_DEFS)
}

# Pinned on aminx main 769004bc (grid_v1, SAMPLING_NUMERICS_EPOCH=5, #3982). unit_input_hash alone
# re-pinned for SAMPLING_NUMERICS_EPOCH=6 (altloc honoured); each old value is reproduced at epoch 5.
_GOLDEN_ROWS: dict[str, dict[str, Any]] = {
  "proteinmpnn_default": {
    "grid_job_seed_hash": "3ecfeba04e6f4d869a4bc0defc423cb19e6b6dcc98ef09aaf6e0361f92ec0b17",
    "base_key_words": [3079705363, 452137958],
    "grid_manifest_row_hash": "bfe9605631e6d9a7bce0aab1fe0e252f0a4977a95c92b1485733a794f1f1d9f5",
    "campaign_manifest_row_hash": "17ad1d614bad4806005277d69e760775ae18a8ed626fd11d1f57394464c05104",
    "unit_input_hash": "4a4c109bbd7b482d96f4bba43b31f4605fdb4db7979c71daa6b713ee83efa047",
  },
  "proteinmpnn_seed0": {
    "grid_job_seed_hash": "ba8e60ada25fba6ee38261a096ccbb0f6939a3776c33d54d400610ceb11f3cbb",
    "base_key_words": [3702388383, 4165656795],
    "grid_manifest_row_hash": "2a8f5f704a6c349a36678ced280edf3708d0d11804e72b02ea5875983c03c75c",
    "campaign_manifest_row_hash": "36176d77a05bfa96f4bc4dbb676f059c059fbd78f1b77d4c20e4048c4671bb5f",
    "unit_input_hash": "13e3cc56dd7861377751eb8cbe766b851e6f3f0cbc8c98fe5a6c3a2adf9953cd",
  },
  "proteinmpnn_multi_temp_noise": {
    "grid_job_seed_hash": "7cc186a3c70f55554f02f1a48c3cd94b05b56c72563214897b8795a0cd5d0055",
    "base_key_words": [740740716, 586470832],
    "grid_manifest_row_hash": "cf0487bee37a8de4dadc5472cb16b9b9f6a7e6e8180028a78bcaa1ab49223fc7",
    "campaign_manifest_row_hash": "d75164ba0ad50c99a4b31adcf1cad00116f6278e06d751dafcfd180436a155c0",
    "unit_input_hash": "424fe52de0a849c8dbd68c60b66979c6e3534795b50786951df63a0dc1653524",
  },
  "proteinmpnn_order_seed": {
    "grid_job_seed_hash": "137051d75b91952302ed6b04aa038ddb87b29d07de9e73948beb0119f09260aa",
    "base_key_words": [2260599879, 2345377109],
    "grid_manifest_row_hash": "791cb059c140544d5afd11a7569061061d5eceeaf4f5aa2de3ae3565bd0eee7f",
    "campaign_manifest_row_hash": "18c846731f6a8e8aad3299742f94a8375a273ffddde941bdb43ebf8bb09f272d",
    "unit_input_hash": "a87b4d426007fcfc685116586474c9464bbf14020be934f24dea2ac59b487b32",
  },
  "proteinmpnn_fixed_mask_tokens": {
    "grid_job_seed_hash": "6415e6353c377c4e1ba7acdcd3ea2b43c5c913b49afe3fb0e456e102904c2240",
    "base_key_words": [2901898827, 2449414744],
    "grid_manifest_row_hash": "9bce4eea770148921582183c3545c448faae24dc79578cf333a8658d02f1b3e6",
    "campaign_manifest_row_hash": "0351f74c8f88dbd09ac909f19220a17d597d4c4850e1604d5db3ba673ed91375",
    "unit_input_hash": "ee71b4dd22f09217c6d1ecd30ab24d6ab713e57bb20f46f0220a2d071cf4f887",
  },
  "ligandmpnn_conditioned": {
    "grid_job_seed_hash": "e72fad203c002ae9ca18c50315fd7e0ba9cc8c4e5e6500d16274854274b840a5",
    "base_key_words": [3949617902, 3562603840],
    "grid_manifest_row_hash": "9235a333b4c39923d3b1e7af5d2f928cd4d341eb1a5c03658096ae763ca77d05",
    "campaign_manifest_row_hash": "c915c12edd0a5616402cdaa8adfd007639b05c71431ae267a01d55403e261e50",
    "unit_input_hash": "effdfe1ecd6d449a50628a44f50da2a36446fe39d9021316cb6879de5fb49920",
  },
  "ligandmpnn_ablated": {
    "grid_job_seed_hash": "d91991d7a913a043ab1e820dc24005703504b36d89c55c1fec6c26911534b523",
    "base_key_words": [1625463403, 1318710898],
    "grid_manifest_row_hash": "fff641dd8cbeaeb9413f894c2eb7c6acf8ab701a0399fa66f0a74df550a7306b",
    "campaign_manifest_row_hash": "bc1c4214304d34c2285276a6d2f78c9464c799906e985d86998b4cd2425e2e15",
    "unit_input_hash": "b1dcfc910b089606a49ca813269bc7e3c0dc991d8e9d795908475caff8fd4be0",
  },
  "proteinmpnn_pssm_inactive_defaults": {
    "grid_job_seed_hash": "3ecfeba04e6f4d869a4bc0defc423cb19e6b6dcc98ef09aaf6e0361f92ec0b17",
    "base_key_words": [3079705363, 452137958],
    "grid_manifest_row_hash": "bfe9605631e6d9a7bce0aab1fe0e252f0a4977a95c92b1485733a794f1f1d9f5",
    "campaign_manifest_row_hash": "17ad1d614bad4806005277d69e760775ae18a8ed626fd11d1f57394464c05104",
    "unit_input_hash": "4a4c109bbd7b482d96f4bba43b31f4605fdb4db7979c71daa6b713ee83efa047",
  },
  "proteinmpnn_pssm_active": {
    "grid_job_seed_hash": "e3cd2c5b14f48ed5096b83b4e424a6e8245e083e51f4ae249dbe09ddf6104985",
    "base_key_words": [3771030698, 2139597473],
    "grid_manifest_row_hash": "5d483048c7ac345ade92253eb90545a29cf53f110c1c4f789d82e96bf3890178",
    "campaign_manifest_row_hash": "2fb0d70a57e475012bc4e88f14088be3c76efb0d67c0afd2e947d9346a996553",
    "unit_input_hash": "66ba8b7119165b93765c70b55b25f7bd2e7dbae3fdb7b446be9481dbb6ddb829",
  },
  "multistate_poe_fused": {
    "grid_job_seed_hash": "be5707b73054704cf8eaa0bf1850092967b12ae755ca496fbe45834a24e3911c",
    "base_key_words": [2750641928, 3309591624],
    "grid_manifest_row_hash": "7153940e826e07292167e997476c4ad8b58353da0732e25c6e21772410683648",
    "campaign_manifest_row_hash": "16245eb6c06893d1b216b74c18b0329560c4b1904c4768e686a8b199847979b5",
    "unit_input_hash": "d86d88f1aba2dcee43a1b2a311efa117b137c609aad34ce0fe528ce1a1becbc1",
    "poe_sample_start_key_words": [4218351102, 1518662520],
  },
}


def _build_row(
  row_name: str,
) -> tuple[dict[str, Any], SamplingSpecification, dict[str, int | str], dict[str, Any]]:
  job_index, spec_kw, owned_kw = _ROW_DEF_BY_NAME[row_name]
  base = SamplingSpecification(**spec_kw)
  owned = {"grid_mode": True, **_COMMON_OWNED, **owned_kw}
  payload = campaign_sampling_spec_payload(base, campaign_owned=owned)
  worker_payload = {
    k: _coerce_field_value(SamplingSpecification, k, v)
    for k, v in migrate_removed_spec_keys(payload).items()
  }
  row_spec = SamplingSpecification(**worker_payload)
  lineage = gl._resolve_grid_lineage(row_spec)
  assert lineage is not None
  manifest_row = build_manifest_row(
    row_spec,
    campaign_id="s0_golden",
    job_index=job_index,
    chunk_id=int(owned["chunk_id"]),
    sample_start=int(owned["sample_start"]),
    sample_count=int(owned["sample_count"]),
    fixed_policy="none",
    state_weight_profile="equal",
    planner_version="s0_probe_v1",
    dataset_fingerprint="0" * 64,
    environment_image="aminx-s0-golden",
    git_sha="0" * 40,
    config_hash="0" * 64,
    job_id=str(owned["job_id"]),
    git_provenance_source="explicit",
  )
  return payload, row_spec, lineage, manifest_row


def _make_store(tmp_path: Path) -> Path:
  store_path = tmp_path / "output.zarr"
  root = zarr.open_group(str(store_path), mode="a")
  arr = root.create_array(name="data", shape=(2,), dtype="int32")
  arr[...] = np.array([1, 2], dtype=np.int32)
  return store_path


@pytest.mark.parametrize("row_name", list(_GOLDEN_ROWS))
def test_golden_seed_keys_and_hashes(row_name: str) -> None:
  """Pin pre-S1 seed keys, row hashes, and unit input hashes for representative rows."""
  payload, row_spec, lineage, manifest_row = _build_row(row_name)
  expected = _GOLDEN_ROWS[row_name]

  assert gl._grid_job_seed_hash(row_spec, lineage) == expected["grid_job_seed_hash"]
  base_key = gl._base_sampling_key(row_spec, grid_lineage=lineage)
  assert jax.random.key_data(base_key).tolist() == expected["base_key_words"]
  assert gl._grid_manifest_row_hash(row_spec, lineage) == expected["grid_manifest_row_hash"]
  assert manifest_row["manifest_row_hash"] == expected["campaign_manifest_row_hash"]

  unit_hash, _ = compute_unit_input_hash(payload)
  assert unit_hash == expected["unit_input_hash"]

  if "poe_sample_start_key_words" in expected:
    poe_key = jax.random.fold_in(base_key, int(lineage["sample_start"]))
    assert jax.random.key_data(poe_key).tolist() == expected["poe_sample_start_key_words"]


def test_pssm_inactive_defaults_match_default_unit_input_hash() -> None:
  """Inactive PSSM defaults are filtered so they preserve the default unit input hash."""
  assert (
    _GOLDEN_ROWS["proteinmpnn_pssm_inactive_defaults"]["unit_input_hash"]
    == _GOLDEN_ROWS["proteinmpnn_default"]["unit_input_hash"]
  )
  assert (
    _GOLDEN_ROWS["proteinmpnn_pssm_active"]["unit_input_hash"]
    != _GOLDEN_ROWS["proteinmpnn_default"]["unit_input_hash"]
  )


@pytest.mark.parametrize("row_name", list(_GOLDEN_ROWS))
def test_planted_unfiltered_sentinel_moves_unit_input_hash_while_seed_scope_none_preserves_it(
  row_name: str,
) -> None:
  """Planted control: ``seed_scope_key=None`` preserves every S0 golden hash; an unfiltered key moves it."""
  payload, _, _, _ = _build_row(row_name)
  assert "seed_scope_key" in payload
  assert payload["seed_scope_key"] is None

  filtered_hash, filtered_components = compute_unit_input_hash(payload)
  assert filtered_hash == _GOLDEN_ROWS[row_name]["unit_input_hash"]
  assert filtered_components["versions"]["seed_hash_schema_pin"] == "grid_v1"

  unfiltered_sentinel_hash, _ = compute_unit_input_hash(
    {**payload, "_s1_unfiltered_sentinel": None},
  )
  assert unfiltered_sentinel_hash != _GOLDEN_ROWS[row_name]["unit_input_hash"]


def test_resume_across_field_baseline_and_planted_mismatch(tmp_path: Path) -> None:
  """``T-resume-across-field`` probe on an epoch-5 ``grid_v1`` Zarr store + v3 marker.

  Writes a v3 done marker from a legacy pre-S1 payload (no ``seed_scope_key`` key), then
  validates resume under the post-S1 ``SamplingSpecification(..., seed_scope_key=None)``
  payload, and asserts planted controls (unfiltered sentinel and active ``seed_scope_key``)
  still raise ``InputHashMismatchError``.
  """
  payload, _, _, manifest_row = _build_row("proteinmpnn_default")
  assert "seed_scope_key" in payload
  assert payload["seed_scope_key"] is None

  legacy_payload = {k: v for k, v in payload.items() if k != "seed_scope_key"}
  legacy_hash, legacy_components = compute_unit_input_hash(legacy_payload)
  assert legacy_hash == _GOLDEN_ROWS["proteinmpnn_default"]["unit_input_hash"]
  assert legacy_components["versions"]["seed_hash_schema_pin"] == "grid_v1"

  store_path = _make_store(tmp_path)
  marker_path = _done_marker_path(store_path)

  _write_done_marker(
    marker_path=marker_path,
    output_h5_path=store_path,
    manifest_row_hash=manifest_row["manifest_row_hash"],
    attempt_id="s0_attempt_1",
    content_digest_sha256=zarr_content_digest(store_path),
    lock_backend="local_fs",
    input_hash=legacy_hash,
    input_hash_components=legacy_components,
  )
  marker = _read_done_marker(marker_path)
  assert marker is not None

  post_s1_hash, post_s1_components = compute_unit_input_hash(payload)
  assert post_s1_hash == legacy_hash
  assert post_s1_components["versions"]["seed_hash_schema_pin"] == "grid_v1"

  _validate_done_marker(
    marker=marker,
    marker_path=marker_path,
    output_h5_path=store_path,
    manifest_row_hash=manifest_row["manifest_row_hash"],
    input_hash=post_s1_hash,
  )

  unfiltered_sentinel_hash, _ = compute_unit_input_hash(
    {**payload, "_s1_unfiltered_sentinel": None},
  )
  with pytest.raises(InputHashMismatchError, match="different inputs"):
    _validate_done_marker(
      marker=marker,
      marker_path=marker_path,
      output_h5_path=store_path,
      manifest_row_hash=manifest_row["manifest_row_hash"],
      input_hash=unfiltered_sentinel_hash,
    )

  scoped_hash, scoped_components = compute_unit_input_hash(
    {**payload, "seed_scope_key": "contrast_rep_0"},
  )
  assert scoped_components["versions"]["seed_hash_schema_pin"] == "seed_scope_v1"
  with pytest.raises(InputHashMismatchError, match="different inputs"):
    _validate_done_marker(
      marker=marker,
      marker_path=marker_path,
      output_h5_path=store_path,
      manifest_row_hash=manifest_row["manifest_row_hash"],
      input_hash=scoped_hash,
    )
