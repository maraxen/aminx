---
title: LASEr backbone N-H and titratable-H parity in the PDB sink (ADR 261004 Option B)
description: Port upstream LASErMPNN impute_backbone_nh_coords and cleanup_titratable_hydrogens into aminx's pdb_sink with an additive f32 oracle wave; Option B is ~40 executable lines, not an epic
status: draft
task_id: 261129_laser-h-parity-port
date: '261129'
backlog_ids: ''
adversarial_review: ''
---
# LASEr backbone N-H and titratable-H parity in the PDB sink (ADR 261004 Option B)

## 0. Summary and size correction

ADR `.praxia/docs/decisions/261004_laser-pdb-output-scope.md` sized Option B as roughly 600 upstream lines:
- backbone N-H imputation;
- titratable-H cleanup through a 390-line geometric H-bond detector;
- a histidine tautomer choice made by H-bond distance.

**Reading upstream shows that sizing is wrong.** The parity-relevant code is two methods:
- `impute_backbone_nh_coords`, 22 lines.
- `cleanup_titratable_hydrogens`, about 20 executable lines in an 86-line body that is mostly commented-out code.

The cleanup takes the detector as a parameter and **never calls it**. Its histidine rule is unconditional: it deletes HD1 on every His, so every His is written as HIE. No distance test takes part.

The math aminx needs already exists: `_extend` in `featurize.py` is the same NeRF extension as upstream's `extend_coordinates`, with the same `1e-6` epsilon. What remains is one sink-local function, one appended `H` row per residue, an additive oracle dump, and a port-wave test. That is one sprint, not an epic (owner decision OD2).

## 1. Assumptions

Each assumption carries one of three tags:
- **V**: verified by me, read at the cited file:line.
- **R**: reported by recon (dispatch `dsp_88afad3ff77708c2`) and not re-read by me.
- **U**: unverified. Each U item has a probe in the task list.

| # | Assumption | Tag | Evidence |
|---|---|---|---|
| A1 | Upstream inference calls `impute_backbone_nh_coords(fa.float(), seq, phi[:, :1])` and then `cleanup_titratable_hydrogens(fa.float(), ...)`. | V | `~/repos/LASErMPNN/run_inference.py:749-750` |
| A2 | The NH is placed with bond 1.0 Å, angle 120°, dihedral `phi + 180`. The parent atoms are C, CA, N, gathered as index triples `[[2,2,2],[1,1,1],[0,0,0]]`. Pro gets NaN. | V | `utils/build_rotamers.py:50-52, 388-409` |
| A3 | Cleanup steps: X is treated as G; a Cys loses HG when its SG is within 2.5 Å of another Cys SG with the same `batch_indices`; every His loses HD1. The detector and `histidine_max_hbond_distance` are unused. | V | `utils/build_rotamers.py:411-496`, read without comments |
| A4 | Upstream protonates unconditionally at inference: `add_nonrotatable_hydrogens=True` is hard-coded and does not read `build_hydrogens`. | V | `run_inference.py:747` |
| A5 | The production precision is float32. The `.float()` call and the default-dtype buffers (`torch.tensor([[1.0]])`, `torch.tensor([120.0])`) make the NH arithmetic f32. | V for coords and buffers; **U** for the dtype of `batch_data.phi_psi_angles` | `run_inference.py:749`, `build_rotamers.py:51-52` |
| A6 | The writer appends atom `H` as the **last** atom of a residue, only when the NH is finite. | V | `run_inference.py:660-670` |
| A7 | aminx `_extend` matches upstream `extend_coordinates` operation for operation, with the same epsilon. | V | `featurize.py:656-679` vs `build_rotamers.py:534-561` |
| A8 | aminx featurizes `phi_psi_angles` (L,2) in degrees with prody `calcPhi`, giving NaN on ValueError, as upstream does. | V for the field (`featurize.py:489, 1641`); R for the computation (`featurize.py:1241`) | |
| A9 | `_emit_level` passes `features` (which carries `phi_psi_angles`) to `pdb_sink.write_sample_pdb`. The sink can do both steps without new plumbing. | V | `sample_host.py:541-568` |
| A10 | PDBs are written only from `sidechain_coords`. `sidechain_coords_2` (tied) is never written to PDB. | V | `sample_host.py:510`; `_emit_pdbs` reads no `_2` key |
| A11 | proxide `write_pdb` preserves per-residue atom order. Its only `sorted` calls build diagnostic messages. | V (grep of `origin/main:src/proxide/io/writing.py`) | `writing.py:148, 350, 394, 672` |
| A12 | The HG, HD1 and SG slot indices are the same in aminx's hydrogen-extended order and upstream's `hydrogen_extended_dataset_atom_order`. | R | `featurize.py:62, 74` vs upstream `constants.py:55, 67` |
| A13 | The aminx sampler does not `nan_to_num` the phi angles anywhere between featurization and the sink. | **U** | probe in T1 |
| A14 | The 20 dump fixtures plus `4jnj-1_prot.pdb` contain at least one His and at least one disulfide pair. | **U** | probe in T1 |
| A15 | Oracle dumps are produced in the torch CPU env by `scripts/parity/dump_laser_oracles.py`. `--only` with `_append_dump_row` adds rows without re-sealing existing ones. | R | `dump_laser_oracles.py:15-18, 929` |

## 2. Scope

**In scope**
- **Parity reference:** upstream `run_inference.py`, the single-design path. The batch, tied and ligandmpnn single scripts use the same two calls (R).
- **Out of reference:** `run_batch_inference_ligandmpnn.py`, where the cleanup is commented out at `:173-174` (R). That variant is not the reference.
- **Output-only change:** only the PDB-sink output changes. Stored `sidechain_coords`, the sample schema and bathos outputs stay unchanged.

**Out of scope**
- Porting `RigorousHydrogenBondNetworkDetector`. It is dead on this path.
- Any HID or HIP choice. Upstream always writes HIE, and parity means doing the same.
- Ligand hydrogens.
- Re-sealing any existing oracle dump.

## 3. Design

**D1. Location.** A new module `src/aminx/families/laser_mpnn/hydrogens_out.py` (name is open to review) with two pure NumPy functions:
- `impute_backbone_nh(fa_coords, sequence, phi_deg, *, dtype=np.float32) -> (L,3)` builds C, CA, N parent triples from slots 2, 1 and 0, then calls `_extend` with lengths 1.0, angles `deg2rad(120)` and dihedrals `deg2rad(phi + 180)`. Pro rows get NaN. It casts to `dtype` before any arithmetic, in upstream's order: phi to f32, then `+180`, then `deg2rad`.
- `cleanup_titratable(fa_coords, sequence, batch_indices, *, cys_cutoff=2.5) -> (L,W,3)` works on a **copy**, because upstream mutates in place. It maps X to G, removes HG from Cys pairs (SG–SG distance below 2.5, excluding self, same batch index), and removes HD1 from every His.

**D2. Sink integration.** `pdb_sink.build_full_protein` calls both functions when the coordinates are protonated width (see OD1).
- It reads `features.phi_psi_angles[:, :1]` and uses `batch_indices = np.zeros(L)`, since one structure per item gives the same mask (R: `featurize.py:1646`).
- `_protein_rows` appends one `H` row (element H, ATOM, not hetero) after each residue's slot atoms, wherever the NH is finite (A6, A11).
- The B-factor of the `H` row is the residue's probability, the same as every other atom in that residue.

**D3. Precision.** f32 is normative, because it matches the production path (A5). The functions take `dtype` so an f64 tier can be tested against an upstream dump made in double (§4). If the T1 probe finds that upstream phi is float64, D1's cast order changes to match: `+180` in f64, then cast. T1 records which case holds before any tolerance is pre-registered.

**D4. Docstring.** Update the divergence list in `pdb_sink.py:1-28`:
- Remove "no backbone N-H" and "no titratable-H cleanup".
- Add "His is always HIE, as upstream".
- Add "Cys HG removal uses one structure's SG pairs only".
- Keep the atom-order, ligand and residue-name notes. The H atom is last, as upstream.

## 4. Oracle wave `laser_h_out`

- **Dump (T2)**, additive via `--only laser_h_out`. For each fixture and checkpoint, store:
  - the upstream post-`build_rotamers` `fa_coords`;
  - `phi_psi_angles` with its dtype;
  - `batch_indices`;
  - `nh_coords` and the post-cleanup `fa_coords`;
  - `nh_coords_f64` and `cleanup_f64` from the same calls made in double.

  It imports no aminx code (existing rule). A missing manifest row must hard-fail, mirroring `laser_rotamers/algo.py:60-63`.
- **Tier K (kernel):** feed upstream's own `fa_coords` and `phi` into the aminx functions.
  - NaN masks must match exactly.
  - f32: `atol = 1e-6`, `rtol = 0` (provisional; see §5).
  - f64 against the double rows: `atol = 1e-12`.
  - This isolates `_extend` plus the masks.
- **Tier P (pipeline):** aminx-featurized phi and aminx `build_rotamers` output, against upstream's final arrays at the `laser_rotamers` f32 tolerance (`atol = 1e-4`). A failure here that Tier K does not show points to featurization or chain-break handling. It is reported separately.
- **Writer check:** the PDB of one fixture lists, per residue, the same atom names in the same order as upstream's `output_protein_structure`. Coordinates are compared at the PDB column's precision.
- **Registration:** add the wave to `WAVES` (`dump_laser_oracles.py:83-89`) and to `tests/lint/test_port_tolerances_match_targets.py:55-60` (R). Add a targets TOML, a manifest TOML and `tests/port/test_laser_h_out.py`.

## 5. Controls and pre-registration

- **Negative control, NH:** aminx's own `_hydrogen_positions` (`featurize.py:988`; 1.01 Å, bisector construction) must **fail** Tier K. A gate it passes cannot tell the constructions apart.
- **Negative control, cleanup:** passing `fa_coords` through without cleanup must fail the NaN-mask check. This requires A14. If no fixture has a disulfide, add a synthetic two-Cys case with the SGs placed 2.0 Å apart (positive) and 3.0 Å apart (negative) as a CPU unit test that needs no oracle.
- **Pre-registration:** a bathos sidecar `scripts/parity/laser_h_out_parity.bth.toml` is committed **before** the dump or any grade. It names:
  - the outcomes: pass means K and P are within tolerance and both negative controls fail as required;
  - the tolerances above;
  - the reference variant.

  The f32 Tier K tolerance is provisional. If T1 shows the two sides cannot be bit-identical, for example because of a mixed-precision phi, the tolerance is revised in the sidecar **before** T2's grade, and the reason is recorded.

## 6. Tasks

| T | What | Who | Gate |
|---|---|---|---|
| T1 | Probes: A5 (phi dtype upstream), A13 (no phi `nan_to_num` in aminx), A14 (His and disulfide coverage in the fixtures), A12 (slot indices, re-read). Write the answers into this spec. | Haiku recon, spot-checked | answers recorded with file:line |
| T2 | Dump extension (`--only laser_h_out`), run in the torch CPU oracle env; manifest rows appended. | Cursor (code); dump run on the oracle host | existing dump shas unchanged |
| T3 | `hydrogens_out.py`, sink integration, `H` row, docstring (D1–D4), CPU unit tests including the synthetic Cys control. | Cursor | CI, narrow local test |
| T4 | Port wave files and registration (§4), sidecar committed first (§5). | Cursor | lint test green |
| T5 | Graded run under `bth run`, verified by its record; review by Opus. | orchestrator | outcome `pass`, both controls fail |
| T6 | ADR amendment: correct Option B's sizing and claims (§0), link this spec. | orchestrator | — |

## 7. Owner decisions

- **OD1. `build_hydrogens` gating.** Upstream always protonates its PDB output (A4); aminx follows the checkpoint's `build_hydrogens`. Choose one:
  - (a) Keep the aminx flag and apply both steps only to protonated output, documenting the gating divergence.
  - (b) Always protonate PDB output, as upstream does.
- **OD2. Epic or sprint.** Given §0, run this as one sprint under debt or backlog, not as an epic.
- **OD3. Reference variant.** Confirm `run_inference.py` (A1) over the ligandmpnn batch script that skips the cleanup.

## 8. Risks

- **f32 op order:** a mismatch in op order between NumPy and torch can exceed `1e-6`. Tier K measures it, and the sidecar rule in §5 governs any change to the tolerance.
- **Untracked dump host:** the oracle host is unstated in the dump script (R: a seal-asymmetry doc names titanix). T2 records the host in the dump manifest.
- **Fixture coverage:** if A14 fails, the cleanup is proven only by the synthetic test. Tier K then covers His only.
