---
title: 'LASEr PDB output: the spec understates upstream''s output pipeline'
description: 'Decision request: upstream LASEr writes PDBs through backbone N-H imputation, titratable-H cleanup with a geometric H-bond detector, and probability B-factors -- none of which the spec names; choose minimal writer vs full parity port'
status: accepted
task_id: 260929_potts-laser-xtrax-compose
date: '261004'
supersedes: ''
backlog_ids: ''
---
# LASEr PDB output: the spec understates upstream's output pipeline

**Status: decided 2026-11-23. Option C, done by extending proxide's `write_pdb` (proxide 0.3.0) and adding an aminx sink (aminx#307), specified in `.praxia/docs/specs/261124_laser-pdb-sink.md`.** See "Decision" at the end.
Option B, the hydrogen parity port, is still open.

## Where things stand

On side branch `wt/260929-laser-rotamers-wave`: aminx now ports upstream's
non-rotatable hydrogen placement (`2f803547`; the `laser_rotamers` wave passes
315/315 incl. hydrogens) and the LaserDriver `sample` purpose (`54216d92`),
which returns `sidechain_coords` (protonated when the checkpoint's
`build_hydrogens` is true). **No full-atom PDB writer exists anywhere in
`src/aminx`.**

The spec (5.6) asks for "PDB (hydrogens per checkpoint `build_hydrogens`)" and
says nothing more.

## What upstream actually does before writing a PDB

`run_inference.py:745-759` (and the batch/tied equivalents):

1. `build_rotamers(..., add_nonrotatable_hydrogens=True)` -- **ported.**
2. `impute_backbone_nh_coords(full_atom_coords, seq, phi)` --
   `utils/build_rotamers.py:388`: backbone amide H from phi. Not ported.
3. `cleanup_titratable_hydrogens(..., hbond_network_detector)` --
   `utils/build_rotamers.py:411`, ~150 lines: cysteine handling (disulfide
   distance 2.5 A) and histidine tautomer choice by H-bond distance, using
   `RigorousHydrogenBondNetworkDetector` (`utils/hbond_network.py`, ~390
   lines). The detector is **geometric** -- only `register_buffer` lookup
   tables, no learned weights -- so it is portable without new oracle weights,
   but it is a real port.
4. `output_protein_structure(..., sampled_probs)` -- per-residue **B-factor =
   the sampled token's probability**, residue identifiers from the input, then
   the input ligand appended; `pr.writePDB`.

None of 2-4 appears in the spec.

## Options

- **A. Minimal writer now.** Write heavy atoms + non-rotatable hydrogens with
  input residue identifiers and the ligand, document 2-4 as known divergences
  (no backbone N-H, no titratable-H cleanup, B-factors 0 or the probability).
  Small; aminx's PDBs would differ from upstream's in exactly the documented
  hydrogens.
- **B. Full parity port.** Port 2-4 (~600 upstream lines), with a new oracle
  wave over upstream's final full-atom coordinates (dumpable from the existing
  oracle env; the detector needs no weights). Largest; makes aminx's PDB output
  match upstream's atom for atom.
- **C. A now, B as a follow-up epic** -- A unblocks users of `sample`; B is
  scheduled separately with its own wave.

## Recommendation

C. The spec only asks for "PDB with hydrogens", which A delivers honestly with
its divergences named; the parity port is real work that deserves its own
pre-registered wave rather than being folded into this sprint at the end.

Related open decisions: `261003_laser-score-tier3-f32-design.md`,
`261004_sample-dist-pilot-fixtures-and-low-t.md`.


## Decision (2026-11-23, user; revised the same day)

**C, with the PDB writer in proxide. The decision is to extend proxide's existing `write_pdb`, not to port aminx's
`laser_pdb.py` into proxide.**

An earlier draft of this section said to port `src/aminx/io/laser_pdb.py` from commit `095a49e0` (local tag
`archive/wt/260929-laser-rotamers-wave`) into proxide, and cited proxide `writing.py:87-160` for the writer's
defects. Those line numbers came from a stale proxide branch (`fix/parameterize-solvent-atoms`). proxide `main` had
already fixed most of the cited defects. Recon on 2026-11-23 (task `261123_proxide-pdb-writer`) found this, and the
user re-decided: a ported writer would have been a third PDB writer in proxide.

- **Writer: proxide (debt #3583), extending `write_pdb` on `main`.** It adds insertion codes, a per-atom hetero flag
  that exists only on the Full layout, so Atom37 and Atom14 output stays byte-identical, and configurable options. It
  also returns a `WriteReport` and can write an opt-in `.prov.toml` provenance sidecar. The tests from `095a49e0`
  were ported as acceptance tests; its writer code was not. Spec: proxide
  `.praxia/docs/specs/261123_pdb-writer-icode-hetero.md`. The work merged in maraxen/proxide#103 and shipped in
  proxide 0.3.0 (tag `v0.3.0`).
- **B-factor: the sampled token's probability per residue**, as upstream LASErMPNN does, repeated on each atom of
  the residue.
- **aminx side (debt #3565): done in aminx#307.** It adds `src/aminx/families/laser_mpnn/pdb_sink.py`, which
  builds a Full-layout structure from a LASEr sample and writes it through `proxide.write_pdb`. aminx now requires
  `proxide>=0.3.0`. Spec: `.praxia/docs/specs/261124_laser-pdb-sink.md`. The sink's module docstring lists the
  remaining divergences from upstream: no backbone amide N-H, no titratable-H cleanup, slot-order atoms, and
  canonical residue names.
- **Commit `095a49e0` stays unmerged.** Its tag is kept only as a historical record.
- **Option B is still a follow-up epic in aminx**, to be pre-registered separately. It covers the parity port of
  upstream steps 2 and 3 (backbone N-H imputation and titratable-H cleanup) with a new oracle wave. It concerns
  hydrogen placement, not writing.

### Where things stand, updated

- Commits `2f803547` (non-rotatable hydrogen placement, `families/laser_mpnn/featurize.py:795 build_rotamers`) and
  `54216d92` (the LaserDriver `sample` purpose) are on main. The "Where things stand" section above predates their
  merge.
- The writer shipped in proxide 0.3.0, and the aminx sink merged in aminx#307 (`22eb9215`). Options A and C are
  therefore complete. Only B remains open.

### Amendment (2026-11-29): Option B was mis-sized

The Option B estimate above is wrong on three points. Upstream code read for spec
`.praxia/docs/specs/261129_laser-h-parity-port.md` shows:

- **Size.** Parity needs two methods: `impute_backbone_nh_coords` (22 lines,
  `utils/build_rotamers.py:388-409`) and about 20 executable lines of `cleanup_titratable_hydrogens`
  (`:411-496`, mostly commented out). The estimate of about 600 lines was wrong.
- **No H-bond detector.** `cleanup_titratable_hydrogens` is passed `RigorousHydrogenBondNetworkDetector`
  but never calls it. No detector port and no new weights are needed.
- **No tautomer choice.** Every His loses HD1 and is written as HIE. The distance-based HID/HIP logic is
  commented out. A Cys loses HG when its SG is within 2.5 Å of another Cys SG.

aminx's `_extend` already implements the NeRF step, so Option B is one sprint rather than an epic. It is
implemented in aminx#313, under the owner decisions recorded in the spec (§7):
- the cleanup always runs;
- backbone N-H is added only when `build_hydrogens` is set;
- the parity reference is `run_inference.py`.

Graded parity run `4ba26541` (pass) and the sealed `laser_h_out` dumps are recorded in the spec's §10.
