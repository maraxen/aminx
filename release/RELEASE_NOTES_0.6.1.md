# aminx 0.6.1

Beta, still largely experimental. This patch release fixes LigandMPNN's cross-chain positional encoding to match Dauparas's reference implementation across multi-chain inputs, and promotes the post-0.6.0 ThermoMPNN SSM knobs, descriptive option migration errors, and ThermoMPNN float16 parity sign-off.

## What's new

- **LigandMPNN cross-chain positional encoding fix** (tev debt `#3827`, praxia lesson `#805`):
  - Extracted shared helper `encode_relative_positions` in `aminx.model.features` and routed `aminx.model.ligand_features.PositionalEncodings` through it so intra-chain offsets map to classes `0..2*num_embeddings` and all cross-chain edges collapse to class `2*num_embeddings + 1` (class `65` for `num_embeddings=32`), matching Dauparas's `model_utils.PositionalEncodings` as well as `ProteinFeatures` and `packer.PositionalEncodings`.
  - Previously, `ligand_features.PositionalEncodings` concatenated `one_hot(offset, 65)` with a separate float chain indicator, leaking cross-chain residue-number differences into cross-chain edge features and misaligning with the trained `w_pos` weights.
  - Pre-registered Bathos parity verification (`scripts/parity/ligandmpnn_multichain_parity.py`) passed on both titanix GPU 0 and CPU (`outcome = "pass"`):
    - **Titanix GPU 0** (`c24907f4-0326-44fb-90e6-bc6d26cb7c2f`): `ligand_reac1_reac` `max |Δ log p| = 1.25e-5` (designable `8.82e-6`, `median = 8.34e-7`, `Pearson = 0.999999999998`), `ligand_1LVB_A` `max |Δ log p| = 1.60e-5` (designable `1.29e-5`, `median = 8.34e-7`, `Pearson = 0.999999999998`), `protein_reac1_reac` `max |Δ log p| = 3.12e-5`, `ctl_ligand_off_detected = 2/2`, `order_null_median_min = 0.0948`.
    - **Titanix CPU** (`6c760395-a2da-4714-ae8a-534c9807c839`): `ligand_reac1_reac` `max |Δ log p| = 1.98e-5` (designable `7.87e-6`, `median = 8.34e-7`, `Pearson = 0.999999999998`), `ligand_1LVB_A` `max |Δ log p| = 1.68e-5` (designable `1.29e-5`, `median = 8.34e-7`, `Pearson = 0.999999999998`), `protein_reac1_reac` `max |Δ log p| = 3.39e-5`, `ctl_ligand_off_detected = 2/2`, `order_null_median_min = 0.0948`.
- **ThermoMPNN upstream SSM knobs `chains`, `threshold`, and `ss_penalty`** (#3221): adds upstream-matching chain selection (`ThermoMPNNOptions.chains`), raw ΔΔG `NaN` masking above `threshold` (`ThermoMPNNOptions.threshold`), and `+2.0` kcal/mol disulfide-breakage penalty (`ThermoMPNNOptions.ss_penalty`), with `spec_json` round-trip support.
- **Descriptive migration errors for removed `FAMPNNOptions` and `AntiBMPNNOptions` keys** (#3427): `options_from_json_value` raises `SpecJSONDecodeError` (`ValueError`) with per-field replacement/removal guidance for legacy keys (`sigma_min`, `sigma_max`, `rho`, `pack_each_step`, and legacy `AntiBMPNNOptions` fields), and documents the upstream-aligned `FAMPNNOptions` defaults (`num_seq_steps=100`, `num_scn_steps=50`).
- **ThermoMPNN `thermo_mpnn_parity_v2` float16 sign-off & figure harmonization** (#3426): harmonizes reported float16 parity figures across `options.py`, `thermo_mpnn/driver.py`, and `docs/MODEL_FAMILIES.md` under `float16_policy == "reported_not_graded"`.

## Read before upgrading

- **Multi-chain LigandMPNN impact notice:** **Every multi-chain LigandMPNN score or sample from earlier versions is affected (absolute NLL shifts 0.5–1.6 nats/seq; within-arm rankings barely change).**
- **Re-run multi-chain LigandMPNN campaigns into fresh output directories.** `SAMPLING_NUMERICS_EPOCH = 5` is unchanged from post-0.6.0 `main` (it was already `5` prior to `0.6.1`), so existing `0.6.x` campaign output directories will not automatically invalidate cached units for multi-chain LigandMPNN; use fresh output directories when re-running multi-chain LigandMPNN campaigns on `0.6.1`.
- **Legacy `FAMPNNOptions` / `AntiBMPNNOptions` JSON specs** (#3427): saved JSON specs carrying removed keys now fail loudly with `SpecJSONDecodeError`; pass `num_seq_steps=8, num_scn_steps=18` explicitly if reproducing earlier fast-step FAMPNN counts.
