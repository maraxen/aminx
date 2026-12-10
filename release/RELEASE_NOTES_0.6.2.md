# aminx 0.6.2

Beta, still largely experimental. This release delivers the Campaign Composition v3 `xtrax.campaign` integration (`seed_scope_key` / `seed_scope_v1` CRN scoping, `rows_from_xtrax` / `spec_from_xtrax_row`, inner-compute `make_aminx_unit_fn`, and `aminx` domain C3 audit on `xtrax>=0.4.1b16`), wires `omit_aa_per_position` end-to-end into PottsMPNN and ProtonPottsMPNN, and ships parity and CI speed improvements.

## What's new

- **Single-planner `xtrax.campaign` bridge, inner-compute `unit_fn`, and domain C3 audit** (#3984, PR #349):
  - Added `aminx.host.xtrax_campaign` (`spec_from_xtrax_row`, `rows_from_xtrax`, `sampling_spec_payload_from_xtrax_row`, `sampling_spec_from_payload`, `strip_xtrax_chunk_suffix`, `compute_xtrax_row_input_hash`, `attach_client_input_hashes`, picklable `AminxCampaignUnitFn` / `make_aminx_unit_fn`, and `audit_aminx_campaign_seed_policy`), lazily re-exported from `aminx.host`.
  - Routes stripped `xtrax.campaign.ManifestRow` records strictly through `campaign_sampling_spec_payload` (restoring `grid_v1` chunk invariance via `_chunk_{chunk_id:03d}` stripping, mapping `arm_id` -> `backend_arm_id` on driver-backed arms, supporting scalar `target_input` and multistate `inputs`, wiring `fixed_policy` and `state_weight_profile`, and refusing unknown or conflicting knobs loudly).
  - `make_aminx_unit_fn` executes inner `aminx` compute (`sample`, `sample_multistate_poe_campaign_row`, or `thermompnn` `score`+`write_outputs`) directly into `xtrax`'s lease-scoped `attempt_dir` and verifies `client_input_hash`, leaving leasing, staging, timeouts, and `.done.json` markers solely to `xtrax.campaign`.
  - `audit_aminx_campaign_seed_policy` enforces domain C3 invariants across rows sharing a `seed_scope_key` (equal `decoding_order_seed`, equal `fixed_position_context`, identical structure list & order, refusal of AR-vs-PoE scope collision, and PoE `(sample_start, noise_idx, temp_idx)` schedule alignment).
  - Legacy `plan_campaign_manifest` is marked frozen/deprecated in its docstring while remaining unmodified for existing manifests and S0/S1 goldens.
- **CRN `seed_scope_key` and `seed_scope_v1` PRNG scoping** (#3982, #3983, #3985, PRs #345–#346):
  - Adds `seed_scope_key: str | None = None` on `SamplingSpecification` / `GridLineageConfig` and `--seed-scope-key` on `aminx run sample` and `aminx spec emit-sample`.
  - Scoped runs derive base PRNG keys from frozen `"seed_scope_v1"` keyed solely on `seed_scope_key` so paired contrast arms draw identical keys across `job_id` and conditioning differences; unscoped (`seed_scope_key=None`) runs remain byte-identical to `"grid_v1"` (guarded by S0 golden tests).
- **Per-position amino-acid omission (`omit_aa_per_position`) for PottsMPNN and ProtonPottsMPNN** (#3819, PR #347):
  - Wired into `PottsMPNN` (`omit_aa_mask=1.0` + `bias_by_res=-inf` with tied-group propagation) and `ProtonPottsMPNN` (v6 canonical-letter expansion across all design methods, plus excluding omitted centre AAs from automatic `center_types` placement), unlocked across direct specs, CLI, and campaigns.
- **Dependencies, Parity & CI** (PRs #342–#344, #348–#349):
  - Bumped `xtrax` floor from `>=0.4.1b11` to `>=0.4.1b16` (`io,export,pack`, `eda`, `onnx`) and `jaxlint` lint floor to `>=0.4.4`.
  - Upgraded FrustraMPNN parity record to Ring 2 registry `9dc2c043` (WP36a) and adopted WP48 fast/heavy evidence-tier CI lanes (`#2391` `padded_length=512`).
  - Optimized PR/main CI with 8-shard duration-balanced LPT sharding, smooth `pr-selected` sharding, fail-closed post-merge `main` tested-tree dedup, and explicit workflow timeouts/concurrency guards (#2606).

## Read before upgrading

- **`xtrax>=0.4.1b16` required:** `aminx 0.6.2` requires `xtrax>=0.4.1b16`. Note two intentional upstream fail-closed changes in `xtrax>=0.4.1b12`/`b14`:
  - `ChunkedMap(batch_size=0)` is now rejected (`ValueError`) and `BatchPlanner` raises `BudgetInfeasibleError` when even `batch_size=1` exceeds the configured memory budget (`#6941`).
  - `zarr_content_digest` only excludes sink-stamped provenance attrs listed in `xtrax.provenance_keys` (`#5031`); stores written by `ZarrStagingSink` stamp this automatically.
- **Legacy `plan_campaign_manifest` frozen:** existing S0/S1 manifests and `grid_v1` hashes are unchanged (`SAMPLING_NUMERICS_EPOCH = 5`); new campaigns should plan via `xtrax.campaign.plan_campaign` and execute via `aminx.host.xtrax_campaign`.
