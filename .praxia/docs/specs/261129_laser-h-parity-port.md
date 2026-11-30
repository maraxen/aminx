---
title: LASEr backbone N-H and titratable-H parity in the PDB sink (ADR 261004 Option B)
description: Port upstream LASErMPNN impute_backbone_nh_coords and cleanup_titratable_hydrogens into aminx's pdb_sink with an additive f32 oracle dump; Option B is ~40 executable lines, not an epic
status: implemented
task_id: 261129_laser-h-parity-port
date: '261129'
backlog_ids: ''
adversarial_review: 'R1 spec-challenger (Sonnet, dsp_1afa7d026ed2ee3e) needs_work: 3 blockers and 6 majors, folded into R2'
---
# LASEr backbone N-H and titratable-H parity in the PDB sink (ADR 261004 Option B)

**Revision R2 (2026-11-29).** R2 folds in the first adversarial round (§9).

## 0. Summary and size correction

ADR `.praxia/docs/decisions/261004_laser-pdb-output-scope.md` sized Option B at about 600 upstream lines:
- backbone N-H imputation;
- titratable-H cleanup through a 390-line geometric H-bond detector;
- a histidine tautomer choice made by H-bond distance.

**Reading upstream shows that sizing is wrong.** The code that matters for parity is two methods:
- `impute_backbone_nh_coords`: 22 lines.
- `cleanup_titratable_hydrogens`: about 20 executable lines in an 86-line body, most of which is commented out.

The cleanup takes the detector as an argument and **never calls it**. Its histidine rule is unconditional: it deletes HD1 on every His, so every His becomes HIE. No distance test takes part.

The math is already in aminx: `_extend` in `featurize.py` is algebraically the same NeRF extension as upstream's `extend_coordinates`, with the same `1e-6` epsilon. What is left:
- one sink-local module;
- one appended `H` row per residue;
- an additive oracle dump;
- a port-wave test.

This is one sprint, not an epic (OD2).

## 1. Assumptions

Tags:
- **V**: verified, read at the cited file:line by the orchestrator or by the R1 challenger.
- **R**: reported by recon (dispatch `dsp_88afad3ff77708c2`) and not re-read.
- **U**: unverified. Each U item has a probe in the task list.

| # | Assumption | Tag | Evidence |
|---|---|---|---|
| A1 | Upstream inference calls `impute_backbone_nh_coords(fa.float(), seq, phi[:, :1])`, then `cleanup_titratable_hydrogens(fa.float(), ...)` | V | `~/repos/LASErMPNN/run_inference.py:749-750` |
| A2 | NH geometry: bond 1.0 Å, angle 120°, dihedral `phi + 180`. Parent atoms C, CA, N, taken as index triples `[[2,2,2],[1,1,1],[0,0,0]]`. Pro gets NaN | V | `utils/build_rotamers.py:50-52, 388-409` |
| A3 | Cleanup rules: X is treated as G. A Cys loses HG when its SG is strictly `<` 2.5 Å from another Cys SG with the same `batch_indices`. Every His loses HD1. The detector and `histidine_max_hbond_distance` are never used | V | `utils/build_rotamers.py:411-496` |
| A4 | Upstream always protonates at inference: `add_nonrotatable_hydrogens=True`, regardless of `build_hydrogens` | V | `run_inference.py:747` |
| A5 | Upstream production runs in float32: coords `.float()`, buffers in the default dtype, and phi built with `torch.tensor([phi, psi], dtype=torch.float)` | V | `run_inference.py:198, 749`; `build_rotamers.py:51-52` |
| A5b | aminx's production phi is float64 under x64. The sink must round it to f32 before `+180` | V (R1) | `driver.py:633`, `featurize.py:1599` |
| A6 | Upstream's writer appends atom `H` **last** in each residue, and only when the NH is finite | V | `run_inference.py:660-670` |
| A7 | aminx `_extend` is algebraically equal to upstream `extend_coordinates`, with the same epsilon. That does **not** mean bit-identical: NumPy and torch f32 trig and FMA can differ by an ulp or more | V (algebra) | `featurize.py:656-679` vs `build_rotamers.py:534-561` |
| A8 | aminx featurizes `phi_psi_angles` (L,2) in degrees with prody `calcPhi`, returning NaN on ValueError | V | `featurize.py:489, 1241, 1641` |
| A9 | `_emit_level` passes per-level `features` to `pdb_sink.write_sample_pdb` | V | `sample_host.py:530, 541-568` |
| A10 | PDBs are written only from `sidechain_coords`. `sidechain_coords_2` is never written | V | `sample_host.py:510` |
| A11 | proxide `write_pdb` keeps per-residue atom order and accepts the atom name `H` | V | `origin/main:src/proxide/io/writing.py` (only diagnostic `sorted` calls); installed wheel `proxide/io/writing.py:753-786` (R1) |
| A12 | The slot indices of SG, HG and HD1 are the same in aminx's and upstream's orders, and they are **heavy-order slots**, present at both widths 14 and 24 | V | `featurize.py:61-63, 74, 81`; upstream `constants.py:54-55, 67` |
| A12b | At heavy width (14), the rotatable H slots HG, HG1, HD1 and HE2 are filled and written today | V | `.praxia/docs/specs/261124_laser-pdb-sink.md:37` (A3, spike S2); `pdb_sink._name_table(protonated=False)` |
| A13 | The aminx sampler never applies `nan_to_num` to phi. The only `nan_to_num` calls are at `featurize.py:706, 929`, and neither touches phi | V (R1) | |
| A14 | The dump's **rebuilt** coordinates contain at least one Cys SG–SG pair under 2.5 Å. The dump rebuilds from input chi on an idealized backbone, so a disulfide in the input PDB does not guarantee this | **U** | T1 probe. §4 does not depend on the answer |
| A15 | `dump_laser_oracles.py --only` accepts only `"order"` and dispatches to the one-off `_run_order_dumps`. `laser_order` is not in `WAVES` | V (R1) | `dump_laser_oracles.py:83-89, 1150-1156, 1171-1173` |
| A16 | `.float()` on an f32 tensor returns the same tensor, and the cleanup mutates in place. So upstream's pre-cleanup coordinates must be copied **before** the cleanup call | V (torch semantics; R1) | `run_inference.py:749-750` |
| A17 | Residues missing backbone N, CA or C are dropped at featurization, not in the sink | V (R1) | `featurize.py:1210-1215`; upstream `run_inference.py:203` |
| A18 | prody `calcPhi` raises, which gives NaN, at a chain break inside one chain | **U** | T1 probe plus a chain-break fixture |

## 2. Scope

**In scope**
- The parity reference is upstream `run_inference.py`, single-design path (OD3).
- Only the PDB sink's output changes. Stored `sidechain_coords`, the sample schema and bathos outputs are unchanged.

**Out of scope**
- `RigorousHydrogenBondNetworkDetector`.
- Any HID or HIP choice.
- Ligand hydrogens.
- Re-sealing any existing oracle dump.
- `run_batch_inference_ligandmpnn.py`, where the cleanup is commented out.

## 3. Design

**D1. Module.** Add `src/aminx/families/laser_mpnn/hydrogens_out.py` with pure NumPy functions. The working dtype defaults to `np.float32`.

- `impute_backbone_nh(fa_coords, laser_index, phi_deg, *, dtype)` returns (L,3).
  - Cast `fa_coords` and `phi_deg` to `dtype` **first**.
  - Compute the dihedral as `phi + dtype(180)`. Convert it with `np.deg2rad` in `dtype`.
  - Compute the angle as `np.deg2rad(dtype(120))`. Never derive it from an f64 radian constant.
  - Use bond length `dtype(1.0)`. Take parent atoms C, CA, N from slots 2, 1 and 0, then call `_extend`.
  - Pro rows become NaN. NaN phi propagates, so chain starts and breaks get no H.
- `cleanup_titratable(fa_coords, laser_index, batch_indices, *, cys_cutoff=2.5)` works on a **copy**.
  - The Cys rule compares SG–SG pairwise distances with a strict `<`, excludes self pairs, and requires the same batch index. Matching pairs get HG set to NaN.
  - Every His gets HD1 set to NaN.
  - The X→G remap is kept for fidelity, though it changes nothing.
  - Letters come from `LASER_ALPHABET`, not canonical indices, because the sink receives `laser_of[sequence]` (`sample_host.py:560`).

**D2. Sink integration and gating (OD1).** `pdb_sink.build_full_protein`:
- `_check_layout` additionally validates `features.phi_psi_angles.shape == (L, 2)`.
- **The cleanup always runs**, at width 14 or 24. It only removes atoms, and its slots are heavy-order (A12).
- **The backbone N-H is added only for protonated output** (width 24, i.e. `build_hydrogens` true). This matches how #307 gates the other added hydrogens.
- phi is `features.phi_psi_angles[:, :1]`, rounded to f32 (A5b). `batch_indices` is `np.zeros(L)`, since there is one structure per item (`featurize.py:1646`).
- `_protein_rows` appends one `H` row after a residue's slot atoms wherever the NH is finite: element H, ATOM, not hetero, with the residue's probability as B-factor (A6, A11).
- The residue name stays `HIS` (`featurize.py:242-250`). A test asserts this.

**D3. Precision.** f32 is normative (A5). The functions take `dtype` so that the f64 tier in §4 can run.

**D4. Docstring and changelog.**
- Update the divergence list in `pdb_sink.py:1-28`:
  - remove "no backbone N-H" (protonated) and "no titratable-H cleanup";
  - add "His is always HIE, as upstream; resname HIS";
  - add "heavy-width output gets the cleanup but no backbone N-H (upstream always protonates)".
- Add a changelog note. **Default PDB output changes for everyone:**
  - His loses HD1 at both widths.
  - Disulfide-bonded Cys loses HG.
  - Protonated output gains backbone `H`.

## 4. Oracle dump and wave `laser_h_out`

**Dump (T2).** Add a new `--only` choice, `h_out`, with its own function, following the `laser_order` precedent (A15). It is **not** added to `WAVES`, because a full dump would then write an empty npz. It imports no aminx code. It covers every dump fixture with each of the three pinned checkpoints. It writes `laser_h_out/h_out_f32.npz` and `laser_h_out/h_out_f64.npz` through `_append_dump_row`, which refuses to change an existing sha.

Each npz holds, per fixture:
1. `fa_pre`: upstream `build_rotamers(..., add_nonrotatable_hydrogens=True)` output, **copied before cleanup** (A16).
2. `phi` and its dtype, `sequence`, and `batch_indices`.
3. `nh`: the output of `impute_backbone_nh_coords`.
4. `fa_post`: the output of `cleanup_titratable_hydrogens`.
5. The atom-name list and coordinates produced by upstream `output_protein_structure`, called by the dump itself.

The f64 file holds the same calls made with `.double()` inputs.

**Synthetic cleanup cases.** A14 may fail, and the cleanup is pure, so the dump also runs upstream's cleanup on synthetic width-24 coordinates. Rows:
- two Cys with SG–SG at 2.0 Å: HG removed;
- at exactly 2.5 Å: kept, because the test is strict `<`;
- at 3.0 Å: kept;
- one self-only Cys;
- more than 25 Cys, to exercise `torch.cdist`'s matmul path;
- His rows.

A missing manifest row hard-fails, mirroring `laser_rotamers/algo.py:60-63`.

**Tiers.**
- **Tier K (kernel).** Feed upstream's own `fa_pre` and `phi` into the aminx functions.
  - NaN masks must match exactly.
  - f32 tolerance is `atol = 5e-5`, `rtol = 0`, fixed now. That is about 6 f32 ulp at 128 Å, about 4 times below the `laser_rotamers` f32 precedent (`1e-4`), and about 20 times below the negative control's error.
  - f64 against `h_out_f64.npz` uses `atol = 1e-9`, the `laser_rotamers` f64 precedent.
  - The synthetic cases must match exactly: they are NaN masks over unchanged coordinates.
- **Tier P (pipeline).** aminx-featurized phi plus aminx `build_rotamers`, compared with upstream `nh` and `fa_post` at `atol = 1e-4`. This inherits the `laser_rotamers` f32 floor, which has not been measured. A failure that appears here but not in K is reported separately.
- **Writer.** For every fixture, the per-residue atom names and their order from aminx's PDB must equal upstream `output_protein_structure`'s. Coordinates are compared at PDB column precision.

**Registration.** Add targets and manifest TOMLs, `tests/port/test_laser_h_out.py` and `tests/port/reference/laser_h_out/algo.py`. Add the wave name to `tests/lint/test_port_tolerances_match_targets.py:55-60`.

## 5. Controls and pre-registration

- **N-H negative control (near miss).** Use the same construction with bond length 1.001 Å. It must **fail** Tier K f32, since its error is about 1e-3 against the 5e-5 tolerance. A second near miss drops the `+180`. `_hydrogen_positions` is **not** used as a control: it fails for unrelated reasons (wrong shape, previous-C parent).
- **Cleanup negative control.** Passing coordinates through without cleanup must fail the NaN-mask check on the synthetic Cys 2.0 Å row and on every His row.
- **Sink gating tests (CPU, no oracle).**
  - Width 14: His has no HD1, disulfide Cys has no HG, and there is no `H` row.
  - Width 24: the same, plus an `H` row on every non-Pro residue with finite phi, and none on chain starts.
  - Use f64 `features` to exercise the f32 rounding.
  - Use a non-identity `laser_of` permutation (`driver.py:84-106`).
- **Pre-registration.** Commit a bathos sidecar `scripts/parity/laser_h_out_parity.bth.toml` **before** the dump or any grade. It records the outcomes, the tolerances above (fixed, not revisable after measurement), the reference variant and both negative controls.
  - pass: K, P, the writer check and the synthetic cases are all within tolerance, and both negative controls fail.

## 6. Tasks

| T | What | Who | Gate |
|---|---|---|---|
| T1 | Probes: A14 (rebuilt-coord SG–SG pairs) and A18 (calcPhi at chain breaks). Pick or add a chain-break fixture. Record the answers here | Haiku recon, spot-checked | answers with file:line |
| T2 | The `--only h_out` dump function and synthetic cases (§4). Run in the torch CPU oracle env and record the host in the manifest | Cursor code; dump on the oracle host | existing dump shas unchanged |
| T3 | `hydrogens_out.py`, sink integration (D1–D2), docstring and changelog (D4), CPU tests (§5). Update `tests/families/laser_mpnn/test_pdb_sink.py:77-109, :103, :671-701`, which assert atom counts, names and elements | Cursor | CI |
| T4 | Wave files and registration (§4). Commit the sidecar first (§5) | Cursor | lint test green |
| T5 | Graded run under `bth run`, verified by its record; Opus review | orchestrator | outcome `pass`, both controls fail |
| T6 | ADR amendment: correct Option B's sizing and claims (§0) and link this spec | orchestrator | — |

## 7. Owner decisions (2026-11-29)

- **OD1. Gating:** the cleanup always runs; the backbone N-H is added only for protonated output.
  - The first answer was "keep the aminx flag for both steps". It rested on a false premise, that heavy-width output has no hydrogens. R1 showed that HG, HD1 and HE2 are heavy-order slots, filled and written today. The question was re-asked with those facts, and the owner chose (a).
  - Rationale: upstream only ever writes protonated output, so parity cannot decide this. The cleanup removes atoms that are wrong at both widths: HG on disulfide-bonded Cys, and His with both HD1 and HE2. The N-H is an added hydrogen, like the non-rotatable H that #307 already gates on `build_hydrogens`.
- **OD2. Size:** one sprint, under a debt or backlog item, not an epic.
- **OD3. Reference variant:** `run_inference.py`.
- **OD4. Disulfide evidence:** if the T1 probe finds no rebuilt SG–SG pair under 2.5 Å, the synthetic upstream cleanup rows in §4 are enough. No new fixture.
- **OD5. Chain breaks:** match upstream exactly, whatever prody `calcPhi` does. A chain-break fixture test pins the behavior, and any oddity is recorded as an upstream quirk, not guarded.
- **OD6. Consumers:** every affected golden, test or doc that asserts PDB atom counts or names is fixed in this PR.
- **OD7. Oracle host:** the `h_out` dump runs in the titanix oracle env and is sealed under `AMINX_LASER_ORACLE_DIR` (`~/projects/aminx-oracles/dumps/b3_laser_owned`).
- **OD8. Same PR:** the T6 ADR amendment and the implementation ship in #313.
- **OD9. Release:** an Unreleased changelog entry, no version bump.
- **OD10. Runs:** narrow pytest and the graded `bth run` happen on titanix from a pushed commit. CI gates the full suite.
- **OD12. Unknown residues (X, written UNK): use glycine names HA2/HA3.** Decided 2026-11-30.
  - The un-graded wave run at 57afdcde found that upstream's protonated X layout is `x_placeholder`, Ala's list (`constants.py:181, 200`), while X reuses the Gly geometry row.
  - So the two filled slots (4, 5) hold glycine-style alpha hydrogens, but upstream writes them as `CB` and `HA`: a hydrogen labelled as carbon. aminx wrote them as `HA` and `HB1`.
  - Coordinates match upstream (Tier K and Tier P passed). Only the names are at issue.
  - The owner chose to name the two hydrogens HA2 and HA3 and document this as a divergence. The writer check expects these names for X residues and upstream's names everywhere else.
  - The change is disclosed in the sidecar before the graded run.
- **OD11. Finish (revised 2026-11-29 by the owner):** the orchestrator merges #313 itself once CI is green, the graded run records `pass` with every negative control failing, and review is clean. If any of these falls short, it stops and reports instead.

## 8. Risks

- **Downstream breakage.** Default PDB output changes for everyone (D4). Golden consumers of PDB atom counts outside `test_pdb_sink.py` are **unverified**; T3 greps for them.
- **Unmeasured P floor.** Tier P's floor is the unmeasured `laser_rotamers` f32 tolerance. A P-only failure is a featurization finding, not a kernel defect.
- **Fixture coverage.** If A14 fails, Cys parity rests on the synthetic upstream rows alone. That is still upstream evidence, not aminx against aminx.
- **Batch-index mask.** With one structure per item, the batch-index part of the Cys mask is vacuous. It is kept for fidelity and not listed as a divergence.

## 9. R1 adversarial review: disposition

Spec-challenger (Sonnet, `dsp_1afa7d026ed2ee3e`) returned needs_work.

| # | Objection | Disposition |
|---|---|---|
| 1 | The OD1 premise that heavy width has no H is false | **Accepted.** Verified at `featurize.py:61-63, 74, 81` and the #307 spec's A3. OD1 was re-asked and decided (a) |
| 2 | An f32 `atol` of 1e-6 is unachievable, and post-hoc revision is not allowed | **Accepted.** Tolerance fixed a priori at 5e-5; the revision clause is removed; the f32 120° constant is specified |
| 3 | `--only laser_h_out` does not exist, and adding the wave to `WAVES` would emit an empty npz | **Accepted.** Verified at `dump_laser_oracles.py:1150-1173`. Follows the `laser_order` precedent |
| 4 | A14 probes the wrong data | **Accepted.** Synthetic upstream cleanup rows were added |
| 5 | The `_hydrogen_positions` control fails trivially | **Accepted.** Replaced with near-miss controls |
| 6 | Residue dropping happens in featurization; phi shape; chain breaks | **Accepted.** A17, A18, `_check_layout` validation, chain-break fixture |
| 7 | T3 omits tests that will break | **Accepted.** Listed in T3 |
| 8 | A5, A13 and A12 can be settled by reading | **Accepted.** Tags updated to V; A5b added |
| 9 | Bank `fa_pre` before cleanup; the dump calls upstream's writer | **Accepted.** §4 items 1 and 5 |
| 10 | Tier P shares the unmeasured floor | **Accepted** as a risk (§8) |
| 11 | Assert the resname stays HIS | **Accepted** (D2) |
| 12 | X→G and the batch mask are vacuous; use `LASER_ALPHABET`; default output changes | **Accepted** (D1, D4, §8) |

### Code review and runtime findings (after R2)

| Source | Finding | Disposition |
|---|---|---|
| Sonnet code review (`dsp_f6e52dda264b4c64`) | f64 dump built outside `f64_runtime`, so upstream NH was f32-rounded | **Fixed** (7bbd0868): f64 dump under `f64_runtime(RBF_Encoding)`, dtype asserted per array |
| Sonnet code review | Graded vehicle could pass on a truncated dump | **Fixed**: `coverage_ok` (3 pinned checkpoints × the fixture set) is in the pass condition |
| Sonnet code review | No chain-break test; f64-phi rounding test not discriminating; cleanup control compared two dump arrays | **Fixed** (7bbd0868) |
| titanix f32 dump | `fa_pre` asserted f32, but upstream `build_rotamers` returns float64 on the f32 path | **Fixed** (57afdcde): `fa_pre` is float64 in both files |
| titanix narrow run | Four test-construction bugs: proxide reads HIS back as HIE; HD1 is also a ring H on PHE/TYR/TRP; collinear input broke featurize's hull; a letter permutation without rebuilt coordinates | **Fixed** (57afdcde) |
| titanix un-graded wave | Upstream names X's two alpha hydrogens CB/HA (`x_placeholder`) | **OD12** (fc792518): HA2/HA3, disclosed in the sidecar before grading |

## 10. Outcome (2026-11-30)

- **Oracle dumps:** sealed in the titanix CPU torch env (`/home/solab/projects/aminx-oracles/.venv`, built from the spec now committed at `parity/oracle_envs/laser_torch_cpu`; upstream at the `VENDOR_PIN` commit), under `AMINX_LASER_ORACLE_DIR=~/projects/aminx-oracles/dumps/b3_laser_owned`.
  - `laser_h_out/h_out_f64.npz`: `132da0af58de8e4b34ec7f82e56ade92dbdb256e0281f7f00ec63193e1a7df23`, dumped at 7bbd0868.
  - `laser_h_out/h_out_f32.npz`: `5f327f7da13a43cd426009c475e97a997620ffd49d45eb2d6a17234f0f1dbf54`, dumped at 57afdcde.
  - Existing `oracle_manifest.toml` rows are byte-identical to the backup.
- **Tests on titanix at fc792518:**
  - narrow CPU 39/39;
  - `laser_h_out` wave 254/254;
  - `laser_rotamers` wave 315/315;
  - consumers (`test_sample.py`, `test_x_draw_registry.py`) 26/26.
- **CI** run 46439706121: green, 645 passed in the shard.
- **Graded run `4ba26541-2336-4b98-8715-63aa97dbf2a9`** (`bth run` on titanix):
  - outcome **pass**, `git_dirty` false, git fc792518, sidecar sha `bac9c7d7…`.
  - The vehicle does not persist its result payload, so per-tier margins were not retained. The evaluated outcome is the record.
