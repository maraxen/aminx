# aminx 0.6.0

Beta, still largely experimental. This minor release ships the silent-correctness and TeV hardening sprint (#317) alongside the LASErMPNN PDB sink with upstream hydrogen parity, FrustraMPNN pinned registry weights, persistent JAX compilation cache wiring, and default memory-bounded tile sizing for unsized axes.

## What's new

- **LASErMPNN PDB output & fixed-coordinate preservation** (#304, #307, #313, #314, #3504):
  - `LaserOptions.pdb_output_dir` writes sampled structures via `proxide.write_pdb` (with optional `pdb_provenance="sidecar"`), matching upstream `run_inference.py` for titratable hydrogens (`HIS` loses `HD1`, disulfide `CYS` loses `HG`, protonated non-proline with finite `phi` gains backbone `H`, heavy-width output is cleaned without backbone `H`, `UNK` alpha hydrogens named `HA2`/`HA3`).
  - `LaserOptions.keep_fixed_input_coords` (default `False`) preserves raw input coordinates bitwise for non-repacked fixed residues and builds designed side chains directly on the raw input backbone.
- **CHARMM PDB/mmCIF normalization** (#3505): `aminx.io.charmm` normalizes `HSD`/`HSE`/`HSP` -> `HIS` and protein `OT1` -> `O`, `OT2` -> `OXT` before proxide and ProDy LASEr parsing (while leaving standard inputs and `HETATM` ligands untouched), preventing `HSP` -> `X` tokenization, dropped terminal `O`, and C-terminal residues routing into LASEr's ligand sink.
- **Caliby `omit_aa` and `omit_aa_per_position`** (#3238): wired into `-inf` logit masking for Potts sampling and scoring (`score:logits` / `score:nll`) with alphabet/bounds validation and full-20-AA omission refusal; sidechain packer checkpoints and remaining unsupported constraints stay explicitly refused.
- **LigandMPNN side-chain conditioning in `score_conditionals`** (#3534): `ScoreConditionalsUnit.fixed_mask` accepts an optional `(L,)` 0/1 mask revealing input `atom_37` side-chain atoms to the LigandMPNN encoder, orthogonal to `ar_masks` sequence visibility.
- **Scoring contract clarity & split-path cleanup** (#3266, #3625):
  - Added `decoded_last_ar_mask(seq_len, position, ...)` for upstream-matching `--conditional_probs_only` masks and documented that `ScoringSpecification.ar_mask=None` (`1 - I`) is cyclic with multi-layer self-dependence.
  - Split-path scoring (`score_candidate` / `score_pairs`) no longer fabricates or returns an unused `decoding_order` (now returns `(nll, logits, None)`).
- **Default budget-bounded tile sizing** (#3501): `plan_axis_strategy` now defaults to `size_unsized_tiles=True`, giving over-budget `default_batch_size=0` axes a positive `ChunkedMap(batch_size>=1)` instead of falling through to `ChunkedMap(batch_size=0)`.
- **FrustraMPNN pinned registry weights & API parity** (#306, #315, #3679): loads sha256-verified weights from `family_weights.json` (per-row Hub revision `3070f2dd`) with Ring 0 and `s8_entry` API-layer parity.
- **Persistent JAX compilation cache & loop complexity guards** (#303, #308, #3527, #1981): configures xtrax's JAX compilation cache at aminx CLI, campaign, and MCP entry points, and adds loop-scaling regression guards across tiling, STE, scoring, dispatch, and encode.

## Read before upgrading

- **One-time campaign unit hash transition (resume recomputes once).** Upgrading from 0.5.5 (or earlier) to 0.6.0 intentionally transitions campaign unit hashes for two reasons:
  1. `SAMPLING_NUMERICS_EPOCH` is now `4` (was `3`, #3501) because `plan_axis_strategy(size_unsized_tiles=True)` changes float reduction order on over-budget axes for legacy callers.
  2. `_checkpoint_id_identity` (#3737) now hashes pinned checkpoints by weight `sha256` only and omits `hub_revision` (kept only as a fallback when `sha256` is absent). Existing Hub-resolved campaign units will recompute once on 0.6.0, and future additive or byte-identical Hub revision bumps will no longer rehash campaign units.
- **FrustraMPNN local weight search removed** (#315): implicit fallback scanning of `~/repos`, `outputs`, and `tests/data/fixtures` is gone. Weights resolve through the pinned registry; pass `model_local_path` to override locally.
- **Scoring `ar_mask=None` vs `decoded_last_ar_mask`** (#3266): `ar_mask=None` keeps its `1 - I` behavior so existing callers and goldens are unchanged; call `decoded_last_ar_mask(L, i)` when you need strict `p(s_i | s_{-i}, X)` decoded-last conditioning.
- **Split-path `score_candidate` / `score_pairs` return value** (#3625): the third tuple element (`decoding_order`) is now `None` rather than a fabricated unused permutation.
- **Dependency floors bumped** (#303, #307, #310): requires `xtrax[io,export,pack]>=0.4.1b11`, `proxide>=0.3.0`, `zstandard>=0.23`, and declares `orbax-checkpoint>=0.11` directly.
- **Global HuggingFace weights pin not moved**: `HF_REVISION` is unchanged from 0.5.5 (`5ff5cf16`); FrustraMPNN uses a per-row revision (`3070f2dd`) in `family_weights.json`.
