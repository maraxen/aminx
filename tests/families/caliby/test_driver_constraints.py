# ruff: noqa: S101
"""End-to-end CalibyDriver positional constraint & potts_only_cond tests (#3241)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aminx.families.caliby as caliby_pkg
from aminx.families.caliby.driver import (
  CalibyDriver,
  _CalibyStages,
  _potts_21_with_graph,
  _prepare_structure,
  _resolve_item_constraints,
)
from aminx.families.caliby.model import CalibyModel
from aminx.families.caliby.potts import AMINX21_ALPHABET
from aminx.families.caliby.potts_sampler import compute_potts_energy, dense_to_sparse_potts_couplings
from aminx.run.options import CalibyOptions


def _format_pdb_atom(
  serial: int,
  atom_name: str,
  resname: str,
  chain: str,
  resseq: int,
  xyz: tuple[float, float, float],
) -> str:
  name_col = f" {atom_name:<3s}" if len(atom_name) < 4 else atom_name[:4]
  x, y, z = xyz
  return (
    f"ATOM  {serial:5d} {name_col} {resname:>3s} {chain:1s}{resseq:4d}    "
    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C  "
  )


def _bb_and_trp_atoms(cx: float, cy: float = 0.0, cz: float = 0.0) -> dict[str, tuple[float, float, float]]:
  """Backbone + rich TRP heavy sidechain atoms so Atom14 slots 4..13 are populated."""
  return {
    "N": (cx - 1.46, cy + 0.10, cz - 0.20),
    "CA": (cx, cy, cz),
    "C": (cx + 0.54, cy + 1.42, cz + 0.15),
    "O": (cx + 1.75, cy + 1.65, cz + 0.35),
    "CB": (cx + 0.20, cy - 1.50, cz + 0.30),
    "CG": (cx + 0.50, cy - 2.60, cz + 0.80),
    "CD1": (cx + 1.60, cy - 3.10, cz + 1.20),
    "CD2": (cx - 0.40, cy - 3.50, cz + 1.10),
    "NE1": (cx + 1.40, cy - 4.30, cz + 1.80),
    "CE2": (cx + 0.10, cy - 4.60, cz + 1.70),
    "CE3": (cx - 1.70, cy - 3.60, cz + 0.90),
    "CZ2": (cx - 0.60, cy - 5.70, cz + 2.20),
    "CZ3": (cx - 2.40, cy - 4.70, cz + 1.40),
    "CH2": (cx - 1.90, cy - 5.80, cz + 2.00),
  }


def _write_dimer_pdb(path: Path) -> Path:
  """Write a 2-chain x 6-residue dimer PDB with real sidechains (12 residues total)."""
  chain_a_res = ("TRP", "ARG", "ASP", "LEU", "LYS", "SER")
  chain_b_res = ("TRP", "ARG", "ASP", "LEU", "LYS", "SER")
  lines: list[str] = []
  serial = 1

  for i, resname in enumerate(chain_a_res):
    atoms = _bb_and_trp_atoms(3.8 * i, cy=0.0, cz=0.0)
    for atom_name, xyz in atoms.items():
      if resname != "TRP" and atom_name not in ("N", "CA", "C", "O", "CB", "CG"):
        continue
      lines.append(_format_pdb_atom(serial, atom_name, resname, "A", i + 1, xyz))
      serial += 1

  for i, resname in enumerate(chain_b_res):
    atoms = _bb_and_trp_atoms(3.8 * i, cy=6.0, cz=1.5)
    for atom_name, xyz in atoms.items():
      if resname != "TRP" and atom_name not in ("N", "CA", "C", "O", "CB", "CG"):
        continue
      lines.append(_format_pdb_atom(serial, atom_name, resname, "B", i + 1, xyz))
      serial += 1

  lines.append("END")
  path.write_text("\n".join(lines) + "\n", encoding="utf-8")
  return path


def _factor_potts_model(seed: int = 19) -> CalibyModel:
  """Construct a small factor-parameterized CalibyModel with active W_s (matching real ckpts)."""
  return CalibyModel(
    node_features=32,
    edge_features=32,
    hidden_dim=32,
    num_encoder_layers=1,
    num_decoder_layers=1,
    k_neighbors=8,
    num_positional_embeddings=16,
    num_rbf=8,
    model_version=1,
    num_factors=8,
    parameterization="factor",
    use_sequence=True,
    update_decoder_edges=True,
    key=jax.random.PRNGKey(seed),
  )


def test_caliby_options_constraint_validation_and_public_exports(tmp_path: Path) -> None:
  """CalibyOptions validates/coerces pos_constraint_csv & potts_only_cond; __init__ exports symbols."""
  csv_path = tmp_path / "c.csv"
  opts_path = CalibyOptions(pos_constraint_csv=csv_path, potts_only_cond=True)
  opts_str = CalibyOptions(pos_constraint_csv=str(csv_path), potts_only_cond=True)
  assert opts_path == opts_str
  assert opts_path.pos_constraint_csv == str(csv_path)
  assert opts_path.potts_only_cond is True
  assert hash(opts_path) == hash(opts_str)

  assert CalibyOptions().pos_constraint_csv is None
  assert CalibyOptions().potts_only_cond is False

  with pytest.raises(ValueError, match="non-empty path"):
    CalibyOptions(pos_constraint_csv="   ")
  with pytest.raises(TypeError, match="pos_constraint_csv"):
    CalibyOptions(pos_constraint_csv=123)  # type: ignore[arg-type]
  with pytest.raises(TypeError, match="potts_only_cond"):
    CalibyOptions(potts_only_cond="yes")  # type: ignore[arg-type]

  for sym in (
    "CALIBY_DISTILL_CHECKPOINTS",
    "VALID_POS_CONSTRAINT_COLUMNS",
    "CalibyPosConstraints",
    "FoldedPottsParams",
    "ResolvedPosConstraints",
    "fold_symmetry_pos",
    "parse_pos_constraint_csv",
    "parse_pos_constraint_csv_text",
    "resolve_pos_constraints",
    "unfold_symmetry_pos",
    "validate_constraints_for_checkpoint",
  ):
    assert hasattr(caliby_pkg, sym), f"Missing public export {sym!r} in aminx.families.caliby"
    assert sym in caliby_pkg.__all__


@pytest.mark.parametrize("proposal", ["dlmc", "chromatic"])
def test_knob_semantics_pos_constraint_csv(tmp_path: Path, proposal: str) -> None:
  """CalibyDriver honors all 5 pos_constraint_csv columns plus omit_aa union end-to-end (#3241)."""
  pdb_path = _write_dimer_pdb(tmp_path / "dimer_test.pdb")
  csv_path = tmp_path / "constraints.csv"
  # A1=0 (TRP), A2=1 (ARG), A3=2 (ASP), A4=3 (LEU), A5=4 (LYS), A6=5 (SER)
  # B1=6 (TRP), B2=7 (ARG), B3=8 (ASP), B4=9 (LEU), B5=10 (LYS), B6=11 (SER)
  csv_path.write_text(
    "pdb_key,fixed_pos_seq,fixed_pos_scn,fixed_pos_override_seq,pos_restrict_aatype,symmetry_pos\n"
    'dimer_test,"A1","A1","A2:M","A3:ACDE,B4:FYW","A5,B5|A6,B6"\n',
    encoding="utf-8",
  )

  drv = CalibyDriver()
  model = _factor_potts_model()

  # Also pass omit_aa=("C",) to verify union with pos_restrict_aatype ("A3:ACDE" -> only A, D, E!)
  spec = SimpleNamespace(
    inputs=[pdb_path],
    checkpoint_id="caliby",
    caliby=CalibyOptions(
      pos_constraint_csv=csv_path,
      potts_proposal=proposal,
      potts_sweeps=15 if proposal == "dlmc" else 4,
      potts_temperature=5.0,
      temperature_init=5.0,
      annealing_fraction=0.0,
      regularization=None,
    ),
    omit_aa=("C",),
    omit_aa_per_position={9: "Y"},  # B4 (index 9): FYW \ {Y} -> only F, W!
    num_samples=12,
    temperature=None,
    random_seed=42,
    sequences_to_score=None,
  )

  batch = next(iter(drv.batches(spec)))
  prep = batch.arrays["prepared"][0]
  assert prep.pdb_key == "dimer_test"

  stages = drv.stages(spec, "sample", model)
  out = stages(
    batch,
    chunk_start=0,
    chunk_count=spec.num_samples,
    scalar_dropout=False,
    dropout_key=jax.random.PRNGKey(7),
  )
  seqs = np.asarray(out["sequences"])[0, :, 0, :]  # (N_samples, 12)
  energies = np.asarray(out["energy"])[0, :, 0]  # (N_samples,)
  assert seqs.shape == (12, 12)
  assert np.all(np.isfinite(energies))
  assert np.all(seqs < 20), "X (index 20) must never be sampled"

  # 1. fixed_pos_seq: A1 (idx 0) stays WT TRP
  assert np.all(seqs[:, 0] == AMINX21_ALPHABET.index("W"))
  # 2. fixed_pos_override_seq: A2 (idx 1) mutated from ARG -> MET and held fixed
  assert np.all(seqs[:, 1] == AMINX21_ALPHABET.index("M"))
  # 3. pos_restrict_aatype unioned with omit_aa & omit_aa_per_position:
  #    A3 (idx 2): ACDE \ {C} = {A, D, E}
  allowed_a3 = {AMINX21_ALPHABET.index(ch) for ch in "ADE"}
  assert set(seqs[:, 2].tolist()).issubset(allowed_a3)
  #    B4 (idx 9): FYW \ {Y} = {F, W}
  allowed_b4 = {AMINX21_ALPHABET.index(ch) for ch in "FW"}
  assert set(seqs[:, 9].tolist()).issubset(allowed_b4)
  #    Global omit_aa=('C',) never appears anywhere
  assert np.all(seqs != AMINX21_ALPHABET.index("C"))
  # 4. symmetry_pos: (A5=4, B5=10) and (A6=5, B6=11) have identical tokens in every sample
  assert np.array_equal(seqs[:, 4], seqs[:, 10])
  assert np.array_equal(seqs[:, 5], seqs[:, 11])

  # 5. fixed_pos_scn reveals Atom14 sidechain atoms at A1 (idx 0) ONLY, leaving A2..B6 backbone-only
  resolved = _resolve_item_constraints(prep, stages._constraints_map, "caliby")  # noqa: SLF001
  assert resolved is not None and resolved.atom_cond_mask is not None
  atom_cond_np = np.asarray(resolved.atom_cond_mask)
  assert np.all(atom_cond_np[0, :14] == 1.0), "TRP at A1 must expose all 14 heavy atoms"
  assert np.all(atom_cond_np[1:, :4] == 1.0), "Backbone atoms remain conditioned everywhere"
  assert np.all(atom_cond_np[1:, 4:] == 0.0), "Non-fixed_pos_scn residues must stay backbone-only"

  # 6. Verify fixed_pos_scn actually changes Potts parameters vs backbone-only (same seq constraints)
  csv_no_scn = tmp_path / "no_scn.csv"
  csv_no_scn.write_text(
    "pdb_key,fixed_pos_seq,fixed_pos_override_seq,pos_restrict_aatype,symmetry_pos\n"
    'dimer_test,"A1","A2:M","A3:ACDE,B4:FYW","A5,B5|A6,B6"\n',
    encoding="utf-8",
  )
  spec_no_scn = SimpleNamespace(
    inputs=[pdb_path],
    checkpoint_id="caliby",
    caliby=CalibyOptions(pos_constraint_csv=csv_no_scn),
    random_seed=42,
    sequences_to_score=None,
  )
  logits_with_scn = np.asarray(
    drv.stages(spec, "score:logits", model)(
      batch, chunk_start=0, chunk_count=1, scalar_dropout=False, dropout_key=jax.random.PRNGKey(7)
    )["logits"]
  )
  logits_no_scn = np.asarray(
    drv.stages(spec_no_scn, "score:logits", model)(
      batch, chunk_start=0, chunk_count=1, scalar_dropout=False, dropout_key=jax.random.PRNGKey(7)
    )["logits"]
  )
  # Compare on unmasked finite positions (A1, A2, A4; standard AAs except C)
  valid_aa = [i for i in range(20) if i != AMINX21_ALPHABET.index("C")]
  scn_diff = float(
    np.max(np.abs(logits_with_scn[0, [0, 1, 3]][:, valid_aa] - logits_no_scn[0, [0, 1, 3]][:, valid_aa]))
  )
  assert scn_diff > 1e-5, (
    f"fixed_pos_scn must alter Potts parameters via revealed sidechains ({scn_diff})"
  )

  # 7. Verify reported folded energies match exact unfolded Potts energies
  eff_item, _, mpnn_seq_cond = stages._prepare_constrained_item(prep)  # noqa: SLF001
  h_21, j_21, edge_idx, mask_i, mask_ij = _potts_21_with_graph(
    model,
    eff_item,
    spec.caliby,
    key=jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(7), 42), 0),
    mpnn_seq_cond_mask=mpnn_seq_cond,
  )
  j_use = j_21 if edge_idx is None else dense_to_sparse_potts_couplings(j_21, edge_idx)
  e_use = (
    jnp.broadcast_to(jnp.arange(12, dtype=jnp.int32)[None, :], (12, 12))
    if edge_idx is None
    else edge_idx
  )
  u_unfolded, _ = compute_potts_energy(
    jnp.asarray(seqs, dtype=jnp.int32),
    jnp.broadcast_to(h_21[None], (12, *h_21.shape)),
    jnp.broadcast_to(j_use[None], (12, *j_use.shape)),
    jnp.broadcast_to(e_use[None], (12, *e_use.shape)),
    mask_i=jnp.broadcast_to(mask_i[None], (12, *mask_i.shape)),
    mask_ij=jnp.broadcast_to(mask_ij[None], (12, *mask_ij.shape)),
  )
  np.testing.assert_allclose(energies, np.asarray(u_unfolded), atol=1e-4, rtol=1e-5)


def test_fixed_pos_scn_distill_refusal_override_overlap_and_omit_conflict(tmp_path: Path) -> None:
  """Enforce distill fixed_pos_scn refusal, override+scn overlap refusal, packer refusal, and omit conflict."""
  pdb_path = _write_dimer_pdb(tmp_path / "dimer_err.pdb")
  prep = _prepare_structure(pdb_path, None)
  model = _factor_potts_model()
  drv = CalibyDriver()
  batch = SimpleNamespace(arrays={"prepared": (prep,)})

  # 1. Distilled checkpoints refuse fixed_pos_scn (both in load() and _CalibyStages)
  csv_scn = tmp_path / "scn.csv"
  csv_scn.write_text("pdb_key,fixed_pos_scn\ndimer_err,A1-2\n", encoding="utf-8")
  for distill_ckpt in ("caliby_distill", "soluble_caliby_distill"):
    spec_distill = SimpleNamespace(
      inputs=[pdb_path],
      checkpoint_id=distill_ckpt,
      caliby=CalibyOptions(checkpoint_id=distill_ckpt, pos_constraint_csv=csv_scn),
      random_seed=0,
      num_samples=2,
      temperature=None,
      sequences_to_score=None,
    )
    with pytest.raises(ValueError, match="fixed_pos_scn"):
      drv.load(spec_distill)
    with pytest.raises(ValueError, match="fixed_pos_scn"):
      _CalibyStages(model, spec_distill, "sample")

  # 2. Packer checkpoints refuse pos_constraint_csv
  csv_seq = tmp_path / "seq.csv"
  csv_seq.write_text("pdb_key,fixed_pos_seq\ndimer_err,A1\n", encoding="utf-8")
  spec_packer = SimpleNamespace(
    inputs=[pdb_path],
    checkpoint_id="caliby_packer_010",
    caliby=CalibyOptions(checkpoint_id="caliby_packer_010", pos_constraint_csv=csv_seq),
    random_seed=0,
    sequences_to_score=None,
  )
  with pytest.raises(ValueError, match="pos_constraint_csv"):
    drv.load(spec_packer)

  # 3. fixed_pos_override_seq + fixed_pos_scn overlap at same position raises ValueError
  csv_overlap = tmp_path / "overlap.csv"
  csv_overlap.write_text(
    'pdb_key,fixed_pos_scn,fixed_pos_override_seq\ndimer_err,"A1-2","A2:W"\n',
    encoding="utf-8",
  )
  spec_overlap = SimpleNamespace(
    inputs=[pdb_path],
    checkpoint_id="caliby",
    caliby=CalibyOptions(pos_constraint_csv=csv_overlap, potts_sweeps=4),
    random_seed=0,
    num_samples=2,
    temperature=None,
    sequences_to_score=None,
  )
  with pytest.raises(ValueError, match="Cannot fix sidechains"):
    _CalibyStages(model, spec_overlap, "sample")(
      batch, chunk_start=0, chunk_count=spec_overlap.num_samples, scalar_dropout=False, dropout_key=jax.random.PRNGKey(0)
    )

  # 4. omit_aa + pos_restrict_aatype banning all 20 AAs at a free position raises ValueError
  csv_restrict = tmp_path / "restrict.csv"
  csv_restrict.write_text("pdb_key,pos_restrict_aatype\ndimer_err,A3:AC\n", encoding="utf-8")
  spec_conflict = SimpleNamespace(
    inputs=[pdb_path],
    checkpoint_id="caliby",
    caliby=CalibyOptions(pos_constraint_csv=csv_restrict, potts_sweeps=4),
    omit_aa=("A", "C"),
    random_seed=0,
    num_samples=2,
    temperature=None,
    sequences_to_score=None,
  )
  with pytest.raises(ValueError, match="ban all 20 standard amino acids"):
    _CalibyStages(model, spec_conflict, "sample")(
      batch, chunk_start=0, chunk_count=spec_conflict.num_samples, scalar_dropout=False, dropout_key=jax.random.PRNGKey(0)
    )


def test_knob_semantics_potts_only_cond(tmp_path: Path) -> None:
  """potts_only_cond=True zeroes MPNN seq_cond_mask while keeping Potts fixed-seq clamping (#3241)."""
  pdb_path = _write_dimer_pdb(tmp_path / "dimer_cond.pdb")
  csv_path = tmp_path / "fixed_seq.csv"
  csv_path.write_text(
    'pdb_key,fixed_pos_seq,fixed_pos_override_seq\ndimer_cond,"A1-2","A3:M"\n',
    encoding="utf-8",
  )

  drv = CalibyDriver()
  model = _factor_potts_model(seed=29)
  prep = _prepare_structure(pdb_path, None)
  batch = SimpleNamespace(arrays={"prepared": (prep,)})

  def _run(
    purpose: str,
    *,
    ckpt: str = "caliby",
    csv: Path | None = csv_path,
    potts_only: bool = False,
    ens_c: int = 1,
    ens_std: float = 0.0,
  ) -> dict[str, np.ndarray]:
    spec = SimpleNamespace(
      inputs=[pdb_path],
      checkpoint_id=ckpt,
      caliby=CalibyOptions(
        checkpoint_id=ckpt,
        pos_constraint_csv=csv,
        potts_only_cond=potts_only,
        potts_sweeps=10,
        potts_temperature=2.0,
        temperature_init=2.0,
        annealing_fraction=0.0,
        regularization=None,
        ensemble_conformers=ens_c,
        ensemble_noise_std=ens_std,
      ),
      num_samples=8,
      temperature=None,
      random_seed=11,
      sequences_to_score=None,
    )
    out = drv.stages(spec, purpose, model)(
      batch,
      chunk_start=0,
      chunk_count=spec.num_samples,
      scalar_dropout=False,
      dropout_key=jax.random.PRNGKey(3),
    )
    return {k: np.asarray(v) for k, v in out.items()}

  # 1. Compare MPNN-conditioned (potts_only_cond=False) vs Potts-only (potts_only_cond=True) vs unconstrained
  logits_full_cond = _run("score:logits", potts_only=False)["logits"]
  logits_potts_only = _run("score:logits", potts_only=True)["logits"]
  logits_uncond = _run("score:logits", csv=None, potts_only=False)["logits"]

  # On positions where input seq wasn't overridden, potts_only_cond=True must produce identical
  # Potts parameters (h_21, J_21) to unconstrained; here override changes wt_oh at A3 in score:logits,
  # so verify directly on _potts_21_with_graph AND verify score:logits differs between False and True!
  assert float(np.max(np.abs(logits_full_cond - logits_potts_only))) > 1e-4, (
    "potts_only_cond=False must feed fixed sequence tokens into MPNN W_s, changing Potts params"
  )

  # Direct check on (h_21, J_21): potts_only_cond=True produces bitwise-identical (h_21, J_21) to unconstrained
  h_uncond, j_uncond, _, _, _ = _potts_21_with_graph(
    model, prep, CalibyOptions(), key=jax.random.PRNGKey(0), mpnn_seq_cond_mask=None
  )
  st_potts_only = _CalibyStages(
    model,
    SimpleNamespace(
      checkpoint_id="caliby",
      caliby=CalibyOptions(pos_constraint_csv=csv_path, potts_only_cond=True),
    ),
    "sample",
  )
  eff_po, _, mask_po = st_potts_only._prepare_constrained_item(prep)  # noqa: SLF001
  assert mask_po is None
  h_po, j_po, _, _, _ = _potts_21_with_graph(
    model, eff_po, CalibyOptions(), key=jax.random.PRNGKey(0), mpnn_seq_cond_mask=mask_po
  )
  np.testing.assert_array_equal(np.asarray(h_po), np.asarray(h_uncond))
  np.testing.assert_array_equal(np.asarray(j_po), np.asarray(j_uncond))

  # 2. Yet in BOTH potts_only_cond=False and potts_only_cond=True, sampling strictly clamps fixed positions!
  samp_full = _run("sample", potts_only=False)["sequences"][0, :, 0, :]
  samp_po = _run("sample", potts_only=True)["sequences"][0, :, 0, :]
  for seqs in (samp_full, samp_po):
    assert np.all(seqs[:, 0] == AMINX21_ALPHABET.index("W"))  # fixed_pos_seq A1
    assert np.all(seqs[:, 1] == AMINX21_ALPHABET.index("R"))  # fixed_pos_seq A2
    assert np.all(seqs[:, 2] == AMINX21_ALPHABET.index("M"))  # fixed_pos_override_seq A3:M
  assert not np.array_equal(samp_full, samp_po), (
    "potts_only_cond=False vs True must alter sampled free positions via MPNN sequence conditioning"
  )

  # 3. Distilled checkpoint forces potts_only_cond=True (upstream atom_mpnn_denoiser.py:168-170)
  distill_false = _run("sample", ckpt="caliby_distill", potts_only=False)["sequences"]
  distill_true = _run("sample", ckpt="caliby_distill", potts_only=True)["sequences"]
  np.testing.assert_array_equal(distill_false, distill_true)
  assert np.all(distill_false[0, :, 0, 2] == AMINX21_ALPHABET.index("M"))

  # 4. Gaussian conformer ensemble respects potts_only_cond too
  ens_full = _run("sample", potts_only=False, ens_c=2, ens_std=0.1)["sequences"][0, :, 0, :]
  ens_po = _run("sample", potts_only=True, ens_c=2, ens_std=0.1)["sequences"][0, :, 0, :]
  assert np.all(ens_full[:, 2] == AMINX21_ALPHABET.index("M"))
  assert np.all(ens_po[:, 2] == AMINX21_ALPHABET.index("M"))
  assert not np.array_equal(ens_full, ens_po)
  del logits_uncond
