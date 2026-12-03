# aminx 0.5.6

Hotfix release fixing cross-chain relative-position encodings in LigandMPNN (`aminx.model.ligand_features.PositionalEncodings`).

## Impact notice

**Every multi-chain LigandMPNN score or sample from earlier versions (`<=0.5.5`) is affected (absolute NLL shifts 0.5–1.6 nats/seq; within-arm rankings barely change).**

## What changed

- **Cross-chain positional encoding fix (`aminx.model.ligand_features.PositionalEncodings`):**
  - `PositionalEncodings.__call__` now calls the shared `aminx.model.features.encode_relative_positions` helper (also used by `ProteinFeatures._encode_and_project_edges`), matching the Dauparas reference formula `clip(offset + max_rel, 0, 2 * max_rel) * same_chain + (1 - same_chain) * (2 * max_rel + 1)` over `2 * max_rel + 2` bins.
  - All cross-chain pairs (`same_chain == 0`) now map to the dedicated final bin (`2 * num_embeddings + 1`, bin `65` for `num_embeddings=32`) regardless of residue index offset.
  - Trained `w_pos` weights and bias layout (`Linear(2 * num_embeddings + 2, 16, use_bias=True)`) are unchanged; `ProteinFeatures` and `Packer` already encoded cross-chain edges correctly.
- **Added unit tests** in `tests/model/test_ligand_positional_encoding.py` verifying reference formula parity, cross-chain offset invariance (`-100`, `0`, `+100`), shared-`w_pos` agreement across protein/ligand/packer paths, and full `ProteinFeaturesLigand` edge-tensor invariance to shifting the other chain's residue numbers.

## Evidence

Pre-registered Bathos parity gates against the `aminx 0.5.6` wheel passed on both Titanix GPU 0 and CPU (`outcome = "pass"`):

- **Titanix GPU 0** (`bth run` `c24907f4-0326-44fb-90e6-bc6d26cb7c2f`, `jax_backend = "gpu"`, `aminx_version = "0.5.6"`):
  - `ligand_reac1_reac`: `max |Δ log p| = 1.25e-5` (all & fixed), `8.82e-6` (designable), `median = 8.34e-7`, `Pearson = 0.999999999998`, `ligand_off` control `3.07` nats
  - `ligand_1LVB_A`: `max |Δ log p| = 1.60e-5` (all & fixed), `1.29e-5` (designable), `median = 8.34e-7`, `Pearson = 0.999999999998`, `ligand_off` control `3.67` nats
  - `protein_reac1_reac`: `max |Δ log p| = 3.12e-5` (all)
  - `ctl_ligand_off_detected = 2/2`, `order_null_median_min = 0.0948`
- **Titanix CPU** (`bth run` `6c760395-a2da-4714-ae8a-534c9807c839`, `jax_backend = "cpu"`, `aminx_version = "0.5.6"`):
  - `ligand_reac1_reac`: `max |Δ log p| = 1.98e-5` (all & fixed), `7.87e-6` (designable), `median = 8.34e-7`, `Pearson = 0.999999999998`, `ligand_off` control `3.07` nats
  - `ligand_1LVB_A`: `max |Δ log p| = 1.68e-5` (all & fixed), `1.29e-5` (designable), `median = 8.34e-7`, `Pearson = 0.999999999998`, `ligand_off` control `3.67` nats
  - `protein_reac1_reac`: `max |Δ log p| = 3.39e-5` (all)
  - `ctl_ligand_off_detected = 2/2`, `order_null_median_min = 0.0948`

## Read before upgrading

- `SAMPLING_NUMERICS_EPOCH` remains `3` (ProteinMPNN/SolubleMPNN units are unaffected, and epoch `4` is already used by `0.6.0`). Re-run multi-chain LigandMPNN campaigns into fresh output directories instead of resuming over `<=0.5.5` stamps.
