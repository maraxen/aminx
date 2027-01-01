# Model families: PottsMPNN, ProtonPottsMPNN and LASErMPNN

Aminx dispatches most work through its stock ProteinMPNN/LigandMPNN path. Two
families instead route through a `FamilyDriver`, which owns loading,
featurization and the forward passes for that model: **PottsMPNN**,
**ProtonPottsMPNN** and **LASErMPNN**.

Select one with `--model-family`. **It is a group-level option, so it goes
before the verb, not after it** — it is declared on the `aminx run` and
`aminx spec` groups (`@run_app.callback()` / `@spec_app.callback()`), and it
therefore applies to every verb underneath: `run sample|score|jacobian|inspect`
and every `spec emit-*`. Verb-specific flags like `--output-kind` still come
after the verb.

```bash
aminx run --model-family pottsmpnn score --output-kind energy --inputs 1ubq.pdb
aminx run --model-family lasermpnn sample --inputs 1ubq.pdb
aminx spec --model-family lasermpnn emit-sample --inputs 1ubq.pdb
```

`aminx run score --model-family ...` does **not** work, and
`aminx run score --help` does not list the flag, because it belongs to the
parent group. If you are looking for it, run `aminx run --help`.

You can usually leave it unset. `RunSpecification.__post_init__` derives the
family from `checkpoint_id`: a name starting `pottsmpnn_` resolves to
`pottsmpnn`, `protonpottsmpnn_` to `protonpottsmpnn`, and `lasermpnn_` to
`lasermpnn`. An explicit `--model-family` is
always respected, even when it disagrees with `checkpoint_id`.

## Which purposes each family actually runs

This is the part worth reading before trusting a number. A driver declares the
purposes it handles; for anything else a family may deliberately fall back to
the stock MPNN path. **The two families differ here, and the difference is not
symmetric.**

| purpose | `pottsmpnn` | `lasermpnn` |
| :--- | :--- | :--- |
| `sample` | PottsMPNN | LASErMPNN |
| `score:energy` | PottsMPNN | — (not an allowed output kind) |
| `score:ddg` | PottsMPNN | — (not an allowed output kind) |
| `score:nll` | **stock MPNN (declared fallback)** | LASErMPNN |
| `score:logits` | **stock MPNN (declared fallback)** | LASErMPNN |
| `score:proofread_unconditional` | — | LASErMPNN |
| `score:proofread_conditional` | — | LASErMPNN |
| `jacobian` | **stock MPNN (declared fallback)** | — |
| `inspect` | **stock MPNN (declared fallback)** | — |

So `--model-family pottsmpnn` with `--output-kind nll` returns **stock
ProteinMPNN** scores, not Potts scores. That is intentional — PottsMPNN
declares `jacobian`, `inspect`, `score:nll` and `score:logits` as fallback
purposes — but it means the family flag alone does not tell you which model
produced a number. Use `--output-kind energy` or `ddg` for the Potts model
itself. LASErMPNN declares an empty fallback set, so a lasermpnn request is
never answered by a different model.

Source of truth, if this table ever drifts: `_HANDLED` and
`mpnn_fallback_purposes` in `src/aminx/families/potts_mpnn/driver.py` and
`src/aminx/families/laser_mpnn/driver.py`.

## Allowed `--output-kind` per family

Enforced at spec construction by `_validate_output_kind`
(`src/aminx/run/specs.py`), which raises `ValueError` naming the allowed set.

| family | allowed output kinds |
| :--- | :--- |
| `proteinmpnn` | `nll` |
| `ligandmpnn` | `nll` |
| `membrane` | `nll` |
| `pottsmpnn` | `nll`, `logits`, `energy`, `ddg` |
| `protonpottsmpnn` | `energy`, `ddg`, `selectivity` |
| `lasermpnn` | `nll`, `logits`, `proofread_unconditional`, `proofread_conditional` |
| `thermompnn` | `ddg` |

## ThermoMPNN & ThermoMPNN-D

`--model-family thermompnn` runs ThermoMPNN v1/v2 single-mutant (`mode="single"`) and ThermoMPNN-D double-mutant (`mode="double"`) ΔΔG scoring (`score:ddg`) with no fallback to stock MPNN. Options live on `ThermoMPNNOptions`:

- `chains`: optional `tuple[str, ...]` restricting structure loading and scoring to the listed chain IDs in order (missing chains raise `ValueError`). The default, `None`, follows the original of the checkpoint: v1 reads chain `A` only (`custom_inference.py --chain`) and raises if there is none; v2 and D read every chain in file order (`v2_ssm.py --chains`). mmCIF files and `reading="aminx"` read every chain.
- `reading`: `"original"` (default) reads a `.pdb` or `.ent` file as the original of the checkpoint does: ThermoMPNN for v1, ThermoMPNN-D for v2 and D (residue names, selenium residues, rows for numbering gaps, masking of residues with a missing backbone atom, first model). With `model_local_path` the network is read from the weights. `"aminx"` is an aminx extension: aminx's structure parser, one row per residue in the file, every chain, and a residue that lacks N, C or O kept in the graph. mmCIF files, other file names and an `altloc` other than `first` are always read by that parser; for mmCIF the default reading still reads `MSE` as methionine. A direct call of `prepare_structure` must pass the `checkpoint_id` whose weights will score the arrays.
- `include_distance_limit`: `bool` (default `False`). Double-mutant pairs are those with `0 < CA distance < distance_threshold`, the rule of `v2_ssm.py`. `True` is an aminx extension that takes `<= distance_threshold`. Distances are computed in float64, from the file's float64 coordinates for a PDB file read as the original reads it. Other inputs (mmCIF, `reading="aminx"`, another `altloc`, float32 coordinate arrays) only have float32 coordinates: there a pair within about 1e-5 Å of the limit (more for coordinates of several hundred Å), including one written as exactly at it, can fall on the other side than in the original.
- `threshold`: optional `float` ΔΔG cutoff in kcal/mol (default `None`, unfiltered dense arrays; upstream CLI defaults to `-0.5`). When set, raw predictions with `raw_ddg > threshold` are masked to `NaN` before `ss_penalty` is added (matching upstream `v2_ssm.py:322,348,383,508-509`) while preserving array shapes.
- `ss_penalty`: `bool` (default `False`, upstream `v2_ssm.py --ss_penalty` / `ssm_utils.py:disulfide_penalty`). When `True`, detects disulfide-engaged cysteines by pairwise `SG`–`SG` distance `0 < d < 3.0` Å and adds `+2.0` kcal/mol to non-wild-type mutations disrupting a disulfide residue (applied once per double mutant via logical OR across the two mutated sites, after raw `threshold` filtering without re-thresholding).
- `dtype` and `allow_float16`: `dtype="float32"` is the default and validated parity precision (`<= 1.3e-5` max-abs vs PyTorch in float32, `<= 1e-14` in float64). `dtype="float16"` is **not validated** and raises `ValueError` unless `allow_float16=True` is passed (which still emits a `UserWarning`); use float16 for screening or ranking only.

### ThermoMPNN float16 parity sign-off (#3426)

The owner signed off `scripts/parity/thermo_mpnn_parity_v2.bth.toml` with `float16_policy == "reported_not_graded"` and zero `[outcomes]` changes (the raw `.bth.toml` file is intentionally left untouched so existing ledger run digests checked by `default_sidecar_digest` remain valid). Harmonized float16 evidence across the three parity vehicles:

| Vehicle | Run(s) | Structure | Measured max-abs | Band / policy |
| :--- | :--- | :--- | ---: | :--- |
| `thermo_mpnn_parity` (v1, PyTorch vs JAX) | `0d1a8493`, `b5486e8d` | `1ubq.pdb` (76 res) | `0.0278` | `1.5e-2` (failed deterministically; `thermo_mpnn_parity_v2` records `float16_policy == "reported_not_graded"`) |
| `thermo_mpnn_driver_f16` (v1, driver f16 vs f32) | `f12f3209` | `1ubq.pdb` (76 res) | `0.048` | `1.5e-2` (failed) |
| `thermo_mpnn_driver_f16_v2` (v2, driver f16 vs f32) | `18c1d29c` | `ho1` / `1SMD.pdb` (496 res) | `0.3995` | `0.1499` (`K * eps16 * S`, failed; correlation stayed `>= 0.9997`) |

## ProtonPottsMPNN (pH-aware Potts design and scoring)

`--model-family protonpottsmpnn` runs the ProtonPottsMPNN v6 model: a Potts head over a **30-token** vocabulary
(the 20 standard residues, `X`, and the protonation-state tokens `HIS-P`/`HIS-S`/`HIS-A`, `ASP-P`/`ASP-D`/`ASP-A`,
`GLU-P`/`GLU-D`/`GLU-A`). Its token order differs from upstream's; result arrays carry a `vocabulary` attribute naming
the symbol of each index, so read results through it, not through the 20-letter alphabet.

| purpose | what runs |
| :--- | :--- |
| `score:energy` | Potts energy of the reference sequence and of each variant in `variants_json` |
| `score:ddg` | variant energy minus reference energy (needs `variants_json`) |
| `score:selectivity` | pH selectivity gap at the centres named in `explicit_centers` (protonated minus mean deprotonated contrast) |
| `sample` | pH design: block descent or centre-free greedy, on the Potts energy only |

There is **no fallback to stock MPNN**: any other purpose is refused. Options are `ProtonPottsOptions`
(`--protonpotts-options-json`); residues are addressed `"<chain>:<number>"` (`"A:42"`). aminx **consumes**
protonation labels (`protonation_labels_json`), it does not assign them. The checkpoint is a converted `.eqx`
(`scripts/parity/convert_protonpotts_checkpoint.py`), not the upstream `.ckpt`.

Known limits, each tracked as debt: MCMC/two-phase/Gibbs design (#2616), decoder-backed design and the 30-token
decoder (#2617), upstream design knobs that are not exposed (#2621, the alias map names each one), and the gaps of
the pH surface itself (#2622) — including that trajectories are not recorded (`record_trajectory` is accepted and
changes nothing). ProteinSMC sampling kernels for the Potts-head families are #2615.

## Installation: LASErMPNN needs an extra

LASErMPNN's host featurizer parses structures with ProDy, as upstream does, and
ProDy is **not** a core dependency. It ships in the `laser` extra:

```bash
uv sync --extra laser     # or: pip install 'aminx[laser]'
```

Without it a lasermpnn request fails with
`ModuleNotFoundError: No module named 'prody'`, raised from
`aminx/families/laser_mpnn/featurize.py` rather than from a message naming the
extra. PottsMPNN has no such requirement and works in a default install.

## Checkpoints

From 0.2.1 a family checkpoint resolves by `--checkpoint-id` with no `--model-local-path`. Order:
`model_local_path`, then a `--checkpoint-registry-path` entry, then the pinned table
(`aminx/io/family_weights.json`) through `AMINX_WEIGHTS_DIR` (authoritative, fails closed) or the
Hugging Face repo at `HF_REVISION`. Every artifact and its `.json` manifest is checked against the
pinned sha256; a changed or truncated file is refused.

| family | checkpoint ids |
| :--- | :--- |
| `pottsmpnn` | `pottsmpnn_vanilla_20`, `pottsmpnn_vanilla_30`, `pottsmpnn_sol_20`, `pottsmpnn_sol_30`, `pottsmpnn_ft` |
| `lasermpnn` | `lasermpnn_nothing_heldout`, `lasermpnn_noise_ligandmpnn_split`, `lasermpnn_soluble_65000` |
| `protonpottsmpnn` | `protonpottsmpnn_v6_30` |

Only checkpoints that a graded parity run used are published. The MSA PottsMPNN variants are not
(they need vocab 22, debt #2067), nor is the upstream ligand-encoder pretraining file. These are
converted copies of MIT-licensed weights; see `NOTICE-weights.md`. Your own converted `.eqx` (or an
upstream `.pt`) still works through `--model-local-path`.

## Potts-specific spec helper

`aminx spec emit-potts` emits a Potts specification directly, alongside the
generic `spec emit-sample` / `emit-score` / `emit-jacobian` / `emit-inspect`.

## Known gaps

These are tracked and deliberately listed here so a result is not read as
stronger than it is.

- **An unrecognized `--model-family` is accepted and silently runs stock
  ProteinMPNN.** The flag is a free string: a typo such as `--model-family
  lasermpn` passes the CLI, passes `RunSpecification` (whose `Literal`
  annotation is not enforced at runtime), resolves no driver, and falls through
  to the stock path with no error and no warning. Check your spelling, or
  confirm the family on the emitted spec. Tracked as debt #2484.
- **Some declared options are not read.** Eight fields across
  `PottsMPNNOptions` / `LaserOptions` are accepted and ignored (debt #2435),
  and three specced `PottsMPNNOptions` fields are unimplemented (debt #2433).
  Setting one gets default behaviour, not an error.
- **Not ported from upstream:** PottsMPNN's recursive mutation beam search
  (#2070), LASErMPNN's entropy-based decoding `--ebd` (#2069), CA-only
  PottsMPNN checkpoints (#2068), and MSA vocab-22 PottsMPNN checkpoints
  (#2067).
- **`tied_positions` on the Potts path is sampling-only:** `sample` wires
  explicit global 0-based `tied_positions` index groups (`"auto"` and
  `"direct"` raise `ValueError`), while `score()` still ignores
  `tied_positions`.

## Numerical expectations

Both families are validated against their upstream implementations by the
`tests/port` waves, tiered as dtype/shape, f64, then f32. The f64 tiers are the
correctness check and pass tightly. f32 is a separate question: two f32
implementations of the same model make nearly the same error against an f64
truth, so an f32 comparison between them is a tighter test than either against
truth, and the bands reflect that. Use f64 only for parity assertions and
validation — it is not a production dtype, since it costs GPU performance.
