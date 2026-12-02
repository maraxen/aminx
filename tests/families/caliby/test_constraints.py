# ruff: noqa: S101
"""Unit and integration tests for Caliby positional constraints and Potts symmetry folding."""

from __future__ import annotations

import io
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.families.caliby.constraints import (
  CALIBY_DISTILL_CHECKPOINTS,
  VALID_POS_CONSTRAINT_COLUMNS,
  CalibyPosConstraints,
  fold_symmetry_pos,
  parse_pos_constraint_csv,
  parse_pos_constraint_csv_text,
  resolve_pos_constraints,
  unfold_symmetry_pos,
  validate_constraints_for_checkpoint,
)
from aminx.families.caliby.potts import AMINX21_ALPHABET, CALIBY21_ALPHABET
from aminx.families.caliby.potts_sampler import (
  compute_potts_energy,
  dense_to_sparse_potts_couplings,
  sample_potts,
)


def _make_multichain_structure(
  chain_lengths: tuple[tuple[str, int], ...] = (("A", 8), ("B", 8)),
  *,
  res_offset: int = 1,
  alphabet: str = AMINX21_ALPHABET,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
  """Build synthetic multi-chain ``(chain_ids, residue_idx, aatype, atom23_mask)``."""
  chain_ids: list[str] = []
  res_ids: list[int] = []
  aatype: list[int] = []
  std_aas = [alphabet.index(ch) for ch in "ACDEFGHIKLMNPQRSTVWY"]

  pos = 0
  for chain, length in chain_lengths:
    for r in range(res_offset, res_offset + length):
      chain_ids.append(chain)
      res_ids.append(r)
      aatype.append(std_aas[pos % len(std_aas)])
      pos += 1

  seq_len = len(chain_ids)
  atom23_mask = np.zeros((seq_len, 23), dtype=np.float32)
  # Backbone N, CA, C, O (0..3) and some resolved sidechain atoms (4..8)
  atom23_mask[:, :9] = 1.0
  return (
    chain_ids,
    np.asarray(res_ids, dtype=np.int32),
    np.asarray(aatype, dtype=np.int32),
    atom23_mask,
  )


def _make_synthetic_potts(
  num_l: int = 16,
  num_k: int = 6,
  num_states: int = 21,
  *,
  seed: int = 0,
  coupling_scale: float = 0.5,
  include_edges: list[tuple[int, int]] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  """Build a symmetric sparse-kNN Potts model ``(h, J, edge_idx, mask_i, mask_ij)``."""
  rng = np.random.default_rng(seed)
  h = rng.normal(0.0, 0.8, size=(num_l, num_states)).astype(np.float32)

  # Build neighbor lists (symmetric graph) so reciprocal edges exist cleanly
  adj: list[set[int]] = [set() for _ in range(num_l)]
  half_k = num_k // 2
  for i in range(num_l):
    for d in range(1, half_k + 1):
      j = (i + d) % num_l
      if j != i:
        adj[i].add(j)
        adj[j].add(i)
    for d in range(1, num_k - half_k + 1):
      j = (i - d) % num_l
      if j != i:
        adj[i].add(j)
        adj[j].add(i)

  if include_edges is not None:
    for u, v in include_edges:
      if u != v:
        adj[u].add(v)
        adj[v].add(u)

  k_eff = max(len(nbs) for nbs in adj)
  edge_idx_np = np.zeros((num_l, k_eff), dtype=np.int32)
  mask_ij_np = np.zeros((num_l, k_eff), dtype=np.float32)
  for i in range(num_l):
    nbs = sorted(adj[i])
    for slot, nb in enumerate(nbs):
      edge_idx_np[i, slot] = nb
      mask_ij_np[i, slot] = 1.0

  j_raw = rng.normal(0.0, coupling_scale, size=(num_l, num_l, num_states, num_states)).astype(
    np.float32,
  )
  j_sym = 0.5 * (j_raw + np.transpose(j_raw, (1, 0, 3, 2)))
  for i in range(num_l):
    j_sym[i, i] = 0.0

  edge_idx = jnp.asarray(edge_idx_np, dtype=jnp.int32)
  mask_ij = jnp.asarray(mask_ij_np, dtype=jnp.float32)
  j_knn = dense_to_sparse_potts_couplings(jnp.asarray(j_sym), edge_idx) * mask_ij[..., None, None]
  mask_i = jnp.ones((num_l,), dtype=jnp.float32)
  return jnp.asarray(h), j_knn, edge_idx, mask_i, mask_ij


# ---------------------------------------------------------------------------
# 1. CSV parsing tests (all 5 columns, files, streams, empty cells, errors)
# ---------------------------------------------------------------------------


def test_parse_pos_constraint_csv_all_five_columns_round_trip(tmp_path: Path) -> None:
  """CSV parsing handles all 5 upstream columns, ranges, multi-chain, and empty cells."""
  csv_content = (
    "pdb_key,fixed_pos_seq,fixed_pos_scn,fixed_pos_override_seq,pos_restrict_aatype,symmetry_pos\n"
    '7xhz,"A1-3,B2","A1-2",,,\n'
    '7xz3,,,"A4:W,B5:C",,\n'
    '8huz,,,,"A3:ACDE,B6:FYW",\n'
    '1tnf,,,,,"A1,B1|A2,B2"\n'
    "empty_row,,,,,\n"
    "\n"
    'combo,"A1-2","A1","A5:M","A6:GP","A7,B7|A8,B8"\n'
  )
  csv_path = tmp_path / "constraints.csv"
  csv_path.write_text(csv_content, encoding="utf-8")

  from_file = parse_pos_constraint_csv(csv_path)
  from_text = parse_pos_constraint_csv_text(csv_content)
  from_stream = parse_pos_constraint_csv(io.StringIO(csv_content))

  assert from_file == from_text == from_stream
  assert set(from_file.keys()) == {"7xhz", "7xz3", "8huz", "1tnf", "empty_row", "combo"}

  assert from_file["7xhz"] == CalibyPosConstraints(
    pdb_key="7xhz",
    fixed_pos_seq="A1-3,B2",
    fixed_pos_scn="A1-2",
  )
  assert from_file["7xhz"].has_sidechain_conditioning is True
  assert from_file["7xz3"] == CalibyPosConstraints(
    pdb_key="7xz3",
    fixed_pos_override_seq="A4:W,B5:C",
  )
  assert from_file["8huz"] == CalibyPosConstraints(
    pdb_key="8huz",
    pos_restrict_aatype="A3:ACDE,B6:FYW",
  )
  assert from_file["1tnf"] == CalibyPosConstraints(
    pdb_key="1tnf",
    symmetry_pos="A1,B1|A2,B2",
  )
  assert from_file["empty_row"].is_empty is True
  assert from_file["combo"].has_sidechain_conditioning is True
  assert VALID_POS_CONSTRAINT_COLUMNS == (
    "pdb_key",
    "fixed_pos_seq",
    "fixed_pos_scn",
    "fixed_pos_override_seq",
    "pos_restrict_aatype",
    "symmetry_pos",
  )


def test_parse_pos_constraint_csv_subset_columns_homooligomer_format() -> None:
  """Subset CSV headers (matching upstream homooligomer_constraints.csv) parse cleanly."""
  entry_id = "1TNF-assembly1"
  csv_content = f'pdb_key,symmetry_pos\n{entry_id},"A6,B6,C6|A7,B7,C7"\n'
  parsed = parse_pos_constraint_csv_text(csv_content)
  assert parsed[entry_id] == CalibyPosConstraints(
    pdb_key=entry_id,
    symmetry_pos="A6,B6,C6|A7,B7,C7",
  )


@pytest.mark.parametrize(
  ("bad_csv", "match"),
  [
    ("", "empty or missing a header"),
    ("fixed_pos_seq\nA1-5\n", "pdb_key"),
    ("pdb_key,unknown_col\n7xhz,A1\n", "Invalid columns"),
    ("pdb_key,fixed_pos_seq,fixed_pos_seq\n7xhz,A1,A2\n", "Duplicate columns"),
    ("pdb_key,fixed_pos_seq\n7xhz,A1\n7xhz,A2\n", "Duplicate pdb_key"),
    ("pdb_key,fixed_pos_seq\n,A1\n", "missing a non-empty 'pdb_key'"),
    ("pdb_key,fixed_pos_seq\n7xhz,A1,A2\n", "extra unnamed fields"),
  ],
)
def test_parse_pos_constraint_csv_rejects_malformed_inputs(bad_csv: str, match: str) -> None:
  """Malformed CSV headers, duplicate keys, unknown columns, or unquoted commas raise ValueError."""
  with pytest.raises(ValueError, match=match):
    parse_pos_constraint_csv_text(bad_csv)


# ---------------------------------------------------------------------------
# 2. Checkpoint validation (distill fixed_pos_scn guard)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
  "distill_ckpt",
  ["caliby_distill", "soluble_caliby_distill", "student-seq_des", "CALIBY_DISTILL"],
)
def test_validate_constraints_rejects_fixed_pos_scn_on_distill_checkpoints(
  distill_ckpt: str,
) -> None:
  """Distilled / student checkpoints reject fixed_pos_scn for raw, resolved, and mapped inputs."""
  raw = CalibyPosConstraints(pdb_key="7xhz", fixed_pos_seq="A1-3", fixed_pos_scn="A1-2")
  with pytest.raises(ValueError, match="fixed_pos_scn"):
    validate_constraints_for_checkpoint(raw, distill_ckpt)

  with pytest.raises(ValueError, match="fixed_pos_scn"):
    validate_constraints_for_checkpoint({"7xhz": raw}, distill_ckpt)

  chain_ids, res_idx, aatype, atom23_mask = _make_multichain_structure()
  resolved = resolve_pos_constraints(
    raw,
    chain_ids=chain_ids,
    residue_idx=res_idx,
    aatype=aatype,
    atom23_mask=atom23_mask,
  )
  with pytest.raises(ValueError, match="fixed_pos_scn"):
    validate_constraints_for_checkpoint(resolved, distill_ckpt)

  # Also check explicit task="student-seq_des" even with generic checkpoint name
  with pytest.raises(ValueError, match="fixed_pos_scn"):
    validate_constraints_for_checkpoint(raw, "custom_ckpt", task="student-seq_des")

  # Non-sidechain constraints remain allowed on distill checkpoints
  seq_only = CalibyPosConstraints(
    pdb_key="7xhz",
    fixed_pos_seq="A1-2",
    fixed_pos_override_seq="A4:W",
    pos_restrict_aatype="A5:ACDE",
    symmetry_pos="A6,B6|A7,B7",
  )
  validate_constraints_for_checkpoint(seq_only, distill_ckpt)
  assert {"caliby_distill", "soluble_caliby_distill", "student-seq_des"} == CALIBY_DISTILL_CHECKPOINTS


@pytest.mark.parametrize("ckpt", ["caliby", "soluble_caliby", "soluble_caliby_v1"])
def test_validate_constraints_allows_fixed_pos_scn_on_non_distill_checkpoints(ckpt: str) -> None:
  """Non-distilled Caliby Potts checkpoints allow fixed_pos_scn."""
  raw = CalibyPosConstraints(pdb_key="7xhz", fixed_pos_seq="A1-3", fixed_pos_scn="A1-2")
  validate_constraints_for_checkpoint(raw, ckpt)
  validate_constraints_for_checkpoint(None, ckpt)


# ---------------------------------------------------------------------------
# 3. Constraint resolution & conflict / invalid selector rejection
# ---------------------------------------------------------------------------


def test_resolve_pos_constraints_all_five_columns_and_alphabets() -> None:
  """All 5 columns resolve accurately onto masks, atom_cond_mask, aatype, and symmetry groups."""
  chain_ids, res_idx, aatype, atom23_mask = _make_multichain_structure((("A", 8), ("B", 8)))
  constraints = CalibyPosConstraints(
    pdb_key="demo",
    fixed_pos_seq="A1-2,B1",
    fixed_pos_scn="A1-2",
    fixed_pos_override_seq="A4:W,B3:C",
    pos_restrict_aatype="A5:ACDE,B4:FYW",
    symmetry_pos="A6,B6|A7,B7",
  )

  for alphabet in (AMINX21_ALPHABET, CALIBY21_ALPHABET):
    _, _, aa_alpha, _ = _make_multichain_structure((("A", 8), ("B", 8)), alphabet=alphabet)
    resolved = resolve_pos_constraints(
      constraints,
      chain_ids=chain_ids,
      residue_idx=res_idx,
      aatype=aa_alpha,
      atom23_mask=atom23_mask,
      alphabet=alphabet,
    )

    # fixed_pos_seq (A1=0, A2=1, B1=8) U override (A4=3, B3=10)
    expected_fixed = {0, 1, 3, 8, 10}
    assert set(np.flatnonzero(np.asarray(resolved.seq_cond_mask)).tolist()) == expected_fixed
    assert set(np.flatnonzero(~np.asarray(resolved.mask_sample)).tolist()) == expected_fixed
    assert set(np.flatnonzero(np.asarray(resolved.override_mask)).tolist()) == {3, 10}
    assert int(resolved.aatype[3]) == alphabet.index("W")
    assert int(resolved.aatype[10]) == alphabet.index("C")

    # fixed_pos_scn (A1=0, A2=1)
    assert set(np.flatnonzero(np.asarray(resolved.scn_cond_mask)).tolist()) == {0, 1}
    assert resolved.atom_cond_mask is not None
    atom_cond_np = np.asarray(resolved.atom_cond_mask)
    # Backbone 0..3 conditioned everywhere; sidechain 4..8 conditioned ONLY at {0, 1}
    assert np.all(atom_cond_np[:, :4] == 1.0)
    assert np.all(atom_cond_np[[0, 1], 4:9] == 1.0)
    assert np.all(atom_cond_np[2:, 4:] == 0.0)

    # pos_restrict_aatype (A5=4 -> ACDE, B4=11 -> FYW)
    assert set(np.flatnonzero(np.asarray(resolved.restrict_pos_mask)).tolist()) == {4, 11}
    assert resolved.pos_restrict_aatype is not None
    allowed_np = np.asarray(resolved.allowed_aatype_mask)
    omit_np = np.asarray(resolved.omit_mask)
    logit_np = np.asarray(resolved.logit_mask)
    for idx, letters in ((4, "ACDE"), (11, "FYW")):
      allowed_idxs = {alphabet.index(ch) for ch in letters}
      assert set(np.flatnonzero(allowed_np[idx]).tolist()) == allowed_idxs
      assert set(np.flatnonzero(~omit_np[idx]).tolist()) == allowed_idxs
      for a in range(len(alphabet)):
        if a in allowed_idxs:
          assert logit_np[idx, a] == 0.0
        else:
          assert np.isneginf(logit_np[idx, a])
    # Unrestricted positions have zero omit_mask and zero logit_mask
    assert not np.any(omit_np[0])
    assert np.all(logit_np[0] == 0.0)

    # symmetry_pos: A6=5, B6=13; A7=6, B7=14
    assert resolved.symmetry_groups == ((5, 13), (6, 14))
    assert resolved.has_symmetry is True


def test_resolve_whole_chain_selector_and_gapped_range_option() -> None:
  """Whole-chain selectors ('B') and optional allow_missing_in_ranges behave as documented."""
  chain_ids = ["A", "A", "A", "B", "B"]
  res_idx = np.array([1, 2, 5, 10, 11], dtype=np.int32)
  aatype = np.array([0, 1, 2, 3, 4], dtype=np.int32)

  # Whole chain B selects indices 3, 4
  res_chain = resolve_pos_constraints(
    CalibyPosConstraints(fixed_pos_seq="B"),
    chain_ids=chain_ids,
    residue_idx=res_idx,
    aatype=aatype,
  )
  assert set(np.flatnonzero(np.asarray(res_chain.seq_cond_mask)).tolist()) == {3, 4}

  # Missing residue A3 inside range A1-5 raises by default
  with pytest.raises(ValueError, match="A3"):
    resolve_pos_constraints(
      CalibyPosConstraints(fixed_pos_seq="A1-5"),
      chain_ids=chain_ids,
      residue_idx=res_idx,
      aatype=aatype,
    )

  # With allow_missing_in_ranges=True, selects existing A1, A2, A5 (indices 0, 1, 2)
  res_gap = resolve_pos_constraints(
    CalibyPosConstraints(fixed_pos_seq="A1-5"),
    chain_ids=chain_ids,
    residue_idx=res_idx,
    aatype=aatype,
    allow_missing_in_ranges=True,
  )
  assert set(np.flatnonzero(np.asarray(res_gap.seq_cond_mask)).tolist()) == {0, 1, 2}


@pytest.mark.parametrize(
  ("constraints", "match"),
  [
    # Overlap between fixed_pos_override_seq and fixed_pos_scn
    (
      CalibyPosConstraints(fixed_pos_scn="A1-5", fixed_pos_override_seq="A3:W"),
      "Cannot fix sidechains",
    ),
    # Unknown chain_id
    (CalibyPosConstraints(fixed_pos_seq="Z1"), "Unknown chain ID"),
    (CalibyPosConstraints(fixed_pos_seq="Z"), "Unknown chain ID"),
    # Unknown res_id
    (CalibyPosConstraints(fixed_pos_seq="A99"), "Unknown residue"),
    (CalibyPosConstraints(fixed_pos_override_seq="B42:A"), "Unknown residue"),
    # Malformed range / selector
    (CalibyPosConstraints(fixed_pos_seq="A5-2"), "start residue 5 > end residue 2"),
    (CalibyPosConstraints(fixed_pos_seq="A-5"), "Invalid position selector"),
    (CalibyPosConstraints(fixed_pos_seq="123"), "Invalid position selector"),
    (CalibyPosConstraints(fixed_pos_seq="A1,,A2"), "empty entry between commas"),
    # Invalid override AA / format / conflicting duplicates
    (CalibyPosConstraints(fixed_pos_override_seq="A1:X"), "Invalid override amino acid"),
    (CalibyPosConstraints(fixed_pos_override_seq="A1:Z"), "Invalid override amino acid"),
    (CalibyPosConstraints(fixed_pos_override_seq="A1:AW"), "Invalid override amino acid"),
    (CalibyPosConstraints(fixed_pos_override_seq="A1:w"), "Invalid override amino acid"),
    (CalibyPosConstraints(fixed_pos_override_seq="A1"), "Invalid override format"),
    (CalibyPosConstraints(fixed_pos_override_seq="A1:W,A1:Y"), "Conflicting fixed_pos_override_seq"),
    # Invalid pos_restrict_aatype
    (CalibyPosConstraints(pos_restrict_aatype="A1:"), "Empty allowed amino acid set"),
    (CalibyPosConstraints(pos_restrict_aatype="A1:AX"), "Invalid amino acid"),
    (CalibyPosConstraints(pos_restrict_aatype="A1:AB"), "Invalid amino acid"),
    (CalibyPosConstraints(pos_restrict_aatype="A1"), "Invalid restriction format"),
    (CalibyPosConstraints(pos_restrict_aatype="A1:AC,A1:WY"), "intersection of allowed"),
    # Overlap between fixed_pos_seq / override and pos_restrict_aatype
    (
      CalibyPosConstraints(fixed_pos_seq="A3", pos_restrict_aatype="A3:ACDE"),
      "Conflicting constraints",
    ),
    (
      CalibyPosConstraints(fixed_pos_override_seq="A3:W", pos_restrict_aatype="A3:WY"),
      "Conflicting constraints",
    ),
    # Malformed / conflicting symmetry_pos
    (CalibyPosConstraints(symmetry_pos="A1,B1|"), "empty group"),
    (CalibyPosConstraints(symmetry_pos="A1"), "at least 2 positions"),
    (CalibyPosConstraints(symmetry_pos="A1,A1"), "Duplicate position"),
    (CalibyPosConstraints(symmetry_pos="A1,B1|A1,B2"), "multiple symmetry groups"),
    # Conflicting fixed AAs within a symmetry group
    (
      CalibyPosConstraints(fixed_pos_override_seq="A1:W,B1:Y", symmetry_pos="A1,B1"),
      "Conflicting fixed amino acids",
    ),
    # Conflicting pos_restrict_aatype within a symmetry group
    (
      CalibyPosConstraints(pos_restrict_aatype="A1:AC,B1:WY", symmetry_pos="A1,B1"),
      "intersection of allowed amino acids",
    ),
    # Conflicting fixed + restrict across different members of a symmetry group
    (
      CalibyPosConstraints(
        fixed_pos_override_seq="A1:W",
        pos_restrict_aatype="B1:ACDE",
        symmetry_pos="A1,B1",
      ),
      "disallowed by restriction",
    ),
  ],
)
def test_resolve_pos_constraints_validation_failures(
  constraints: CalibyPosConstraints,
  match: str,
) -> None:
  """Invalid selectors, bad AAs, and conflicting constraints raise ValueError."""
  chain_ids, res_idx, aatype, atom23_mask = _make_multichain_structure((("A", 6), ("B", 6)))
  with pytest.raises(ValueError, match=match):
    resolve_pos_constraints(
      constraints,
      chain_ids=chain_ids,
      residue_idx=res_idx,
      aatype=aatype,
      atom23_mask=atom23_mask,
    )


def test_resolve_pos_constraints_ignores_masked_pad_tokens() -> None:
  """Selectors targeting padded tokens (token_mask=0) raise ValueError."""
  chain_ids, res_idx, aatype, _ = _make_multichain_structure((("A", 4),))
  token_mask = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32)
  with pytest.raises(ValueError, match="A4"):
    resolve_pos_constraints(
      CalibyPosConstraints(fixed_pos_seq="A4"),
      chain_ids=chain_ids,
      residue_idx=res_idx,
      aatype=aatype,
      token_mask=token_mask,
    )


# ---------------------------------------------------------------------------
# 4. Symmetry folding / unfolding & exact Potts energy equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sparse", [True, False])
def test_fold_symmetry_pos_exact_energy_equivalence(sparse: bool) -> None:
  """Folded and unfolded Potts energies agree identically on any symmetric sequence.

  Includes direct couplings between symmetric copies (intra-group J[i, j]), inter-group
  couplings, and unsymmetrized residues.
  """
  # Homotrimer 3 chains x 4 residues + 2 unsymmetrized residues = 14 tokens
  symmetry_groups = (
    (0, 4, 8),
    (1, 5, 9),
    (2, 6, 10),
    (3, 7, 11),
  )
  # Explicitly include direct intra-group couplings (0,4), (4,8), (0,8), (1,5), (2,10)
  intra_edges = [(0, 4), (4, 8), (0, 8), (1, 5), (2, 10), (3, 12), (11, 13)]
  h, j_knn, edge_idx, mask_i, mask_ij = _make_synthetic_potts(
    num_l=14,
    num_k=6,
    seed=23,
    include_edges=intra_edges,
  )

  if sparse:
    h_in, j_in, e_in, mi_in, mij_in = h, j_knn, edge_idx, mask_i, mask_ij
  else:
    num_l, num_states = h.shape
    row_idx = jnp.arange(num_l, dtype=jnp.int32)[:, None]
    j_dense = (
      jnp.zeros((num_l, num_l, num_states, num_states), dtype=jnp.float32)
      .at[row_idx, edge_idx]
      .add(j_knn)
    )
    mij_dense = jnp.zeros((num_l, num_l), dtype=jnp.float32).at[row_idx, edge_idx].add(mask_ij)
    h_in, j_in, e_in, mi_in, mij_in = h, j_dense, None, mask_i, mij_dense

  folded = fold_symmetry_pos(h_in, j_in, e_in, mi_in, mij_in, symmetry_groups)

  # Non-representative sites are zeroed in h, J, mask_i, mask_ij
  non_reps = [idx for grp in symmetry_groups for idx in grp[1:]]
  assert np.all(np.asarray(folded.h)[non_reps] == 0.0)
  assert np.all(np.asarray(folded.mask_i)[non_reps] == 0.0)
  assert np.all(np.asarray(folded.J)[non_reps, :] == 0.0)
  assert np.all(np.asarray(folded.J)[:, non_reps] == 0.0)
  assert np.all(np.asarray(folded.mask_ij)[non_reps, :] == 0.0)
  assert np.all(np.asarray(folded.mask_ij)[:, non_reps] == 0.0)

  # Test exact energy equivalence across 16 random symmetric sequences
  rng = np.random.default_rng(77)
  raw_seqs = jnp.asarray(rng.integers(0, 20, size=(16, 14)), dtype=jnp.int32)
  sym_seqs = unfold_symmetry_pos(raw_seqs, symmetry_groups)

  for b in range(16):
    # Energy on raw_seqs with folded params == energy on sym_seqs with folded params
    # == energy on sym_seqs with original unfolded params!
    u_fold_raw, _ = compute_potts_energy(
      raw_seqs[b],
      folded.h,
      folded.J,
      folded.edge_idx,
      mask_i=folded.mask_i,
      mask_ij=folded.mask_ij,
    )
    u_fold_sym, _ = compute_potts_energy(
      sym_seqs[b],
      folded.h,
      folded.J,
      folded.edge_idx,
      mask_i=folded.mask_i,
      mask_ij=folded.mask_ij,
    )
    u_unfold_sym, _ = compute_potts_energy(
      sym_seqs[b],
      h,
      j_knn,
      edge_idx,
      mask_i=mask_i,
      mask_ij=mask_ij,
    )
    assert float(u_fold_raw) == pytest.approx(float(u_fold_sym), abs=1e-5)
    assert float(u_fold_sym) == pytest.approx(float(u_unfold_sym), abs=1e-4, rel=1e-5)


def test_fold_and_unfold_batched_per_item_symmetry_and_knn_square_graph() -> None:
  """Batched heterogeneous per-item symmetry_pos and K==L kNN-ordered graphs fold accurately."""
  # K == L = 6 with non-identity kNN-ordered edge_idx (small-protein edge case)
  num_l = 6
  rng = np.random.default_rng(9)
  h_1 = rng.normal(0.0, 0.7, size=(num_l, 21)).astype(np.float32)
  j_raw = rng.normal(0.0, 0.4, size=(num_l, num_l, 21, 21)).astype(np.float32)
  j_sym = 0.5 * (j_raw + np.transpose(j_raw, (1, 0, 3, 2)))
  for i in range(num_l):
    j_sym[i, i] = 0.0

  # Permuted edge_idx where K == L (not [0, 1, ..., L-1])
  edge_perm = np.stack([np.roll(np.arange(num_l, dtype=np.int32), -i) for i in range(num_l)])
  edge_idx = jnp.asarray(edge_perm, dtype=jnp.int32)
  mask_ij = jnp.asarray((edge_perm != np.arange(num_l)[:, None]).astype(np.float32))
  j_knn = dense_to_sparse_potts_couplings(jnp.asarray(j_sym), edge_idx) * mask_ij[..., None, None]
  mask_i = jnp.ones((num_l,), dtype=jnp.float32)

  # Batch of 2 with different symmetry specs: item 0 ties (0,3),(1,4); item 1 ties (2,5)
  h_b = jnp.stack([jnp.asarray(h_1), jnp.asarray(h_1) * 0.5], axis=0)
  j_b = jnp.stack([j_knn, j_knn * 0.5], axis=0)
  e_b = jnp.stack([edge_idx, edge_idx], axis=0)
  mi_b = jnp.stack([mask_i, mask_i], axis=0)
  mij_b = jnp.stack([mask_ij, mask_ij], axis=0)
  per_batch_sym = [[[0, 3], [1, 4]], [[2, 5]]]

  folded = fold_symmetry_pos(h_b, j_b, e_b, mi_b, mij_b, per_batch_sym)
  s_raw = jnp.asarray(rng.integers(0, 20, size=(2, num_l)), dtype=jnp.int32)
  s_sym = unfold_symmetry_pos(s_raw, per_batch_sym)

  assert int(s_sym[0, 0]) == int(s_sym[0, 3])
  assert int(s_sym[0, 1]) == int(s_sym[0, 4])
  assert int(s_sym[1, 2]) == int(s_sym[1, 5])

  u_fold, _ = compute_potts_energy(
    s_sym,
    folded.h,
    folded.J,
    folded.edge_idx,
    mask_i=folded.mask_i,
    mask_ij=folded.mask_ij,
  )
  u_orig, _ = compute_potts_energy(s_sym, h_b, j_b, e_b, mask_i=mi_b, mask_ij=mij_b)
  np.testing.assert_allclose(np.asarray(u_fold), np.asarray(u_orig), atol=1e-4, rtol=1e-5)


# ---------------------------------------------------------------------------
# 5. End-to-end integration tests with Wave 1 potts_sampler.sample_potts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("proposal", ["dlmc", "chromatic"])
def test_e2e_fixed_seq_override_and_restrict_aatype_with_sample_potts(
  proposal: str,
) -> None:
  """End-to-end sample_potts honors fixed_pos_seq, fixed_pos_override_seq, and pos_restrict_aatype.

  Tested at high temperature T=10.0 to confirm zero probability outside allowed sets.
  """
  chain_ids, res_idx, aatype, atom23_mask = _make_multichain_structure((("A", 8), ("B", 8)))
  constraints = CalibyPosConstraints(
    pdb_key="e2e",
    fixed_pos_seq="A1-2,B1",
    fixed_pos_override_seq="A4:W,B3:C",
    pos_restrict_aatype="A5:ACDE,A6:F,B4:KRN",
  )
  resolved = resolve_pos_constraints(
    constraints,
    chain_ids=chain_ids,
    residue_idx=res_idx,
    aatype=aatype,
    atom23_mask=atom23_mask,
  )
  h, j_knn, edge_idx, mask_i, mask_ij = _make_synthetic_potts(num_l=16, num_k=4, seed=17)

  num_samples = 16
  # Test via pos_restrict_aatype kwarg
  s_out, u_out = sample_potts(
    h,
    j_knn,
    edge_idx,
    mask_i,
    mask_ij,
    S=resolved.aatype,
    mask_sample=resolved.mask_sample,
    pos_restrict_aatype=resolved.pos_restrict_aatype,
    num_samples=num_samples,
    num_sweeps=25 if proposal == "dlmc" else 8,
    temperature=10.0,
    temperature_init=10.0,
    proposal=proposal,
    key=jax.random.PRNGKey(101),
  )
  assert s_out.shape == (num_samples, 16)
  assert np.all(np.isfinite(np.asarray(u_out)))

  s_np = np.asarray(s_out)
  # Fixed wild-type positions A1(0), A2(1), B1(8) remain strictly clamped
  for idx in (0, 1, 8):
    assert np.all(s_np[:, idx] == int(aatype[idx]))
  # Overridden positions A4(3)->W, B3(10)->C remain strictly clamped
  assert np.all(s_np[:, 3] == AMINX21_ALPHABET.index("W"))
  assert np.all(s_np[:, 10] == AMINX21_ALPHABET.index("C"))
  # Restricted positions A5(4) in ACDE, A6(5) singleton F, B4(11) in KRN
  allowed_a5 = {AMINX21_ALPHABET.index(ch) for ch in "ACDE"}
  allowed_b4 = {AMINX21_ALPHABET.index(ch) for ch in "KRN"}
  assert set(s_np[:, 4].tolist()).issubset(allowed_a5)
  assert np.all(s_np[:, 5] == AMINX21_ALPHABET.index("F"))
  assert set(s_np[:, 11].tolist()).issubset(allowed_b4)
  # X (index 20) is never sampled anywhere
  assert np.all(s_np < 20)

  # Also verify omit_mask compatibility gives the same hard-mask guarantee at T=10.0
  s_omit, _ = sample_potts(
    h,
    j_knn,
    edge_idx,
    mask_i,
    mask_ij,
    S=resolved.aatype,
    mask_sample=resolved.mask_sample,
    omit_mask=resolved.omit_mask,
    num_samples=num_samples,
    num_sweeps=25 if proposal == "dlmc" else 8,
    temperature=10.0,
    temperature_init=10.0,
    proposal=proposal,
    key=jax.random.PRNGKey(202),
  )
  s_omit_np = np.asarray(s_omit)
  assert np.all(s_omit_np[:, 3] == AMINX21_ALPHABET.index("W"))
  assert set(s_omit_np[:, 4].tolist()).issubset(allowed_a5)
  assert np.all(s_omit_np[:, 5] == AMINX21_ALPHABET.index("F"))
  assert set(s_omit_np[:, 11].tolist()).issubset(allowed_b4)


@pytest.mark.parametrize("proposal", ["dlmc", "chromatic"])
def test_e2e_symmetry_fold_sample_unfold_with_potts_energy_equivalence(
  proposal: str,
) -> None:
  """fold_symmetry_pos -> sample_potts -> unfold_symmetry_pos guarantees exact symmetry & energy."""
  # Homodimer: 2 chains of 6 residues each (12 tokens), plus fixed override + restriction
  chain_ids, res_idx, aatype, atom23_mask = _make_multichain_structure((("A", 6), ("B", 6)))
  constraints = CalibyPosConstraints(
    pdb_key="dimer",
    fixed_pos_override_seq="B1:W",  # On non-rep copy B1 -> propagates to rep A1!
    pos_restrict_aatype="A2:ACDE,B2:CDEF",  # Intersects to CDE for pair (A2, B2)!
    symmetry_pos="A1,B1|A2,B2|A3,B3|A4,B4|A5,B5|A6,B6",
  )
  resolved = resolve_pos_constraints(
    constraints,
    chain_ids=chain_ids,
    residue_idx=res_idx,
    aatype=aatype,
    atom23_mask=atom23_mask,
  )

  # Build sparse Potts model with direct cross-chain couplings between symmetric copies
  cross_edges = [(i, i + 6) for i in range(6)]
  h, j_knn, edge_idx, mask_i, mask_ij = _make_synthetic_potts(
    num_l=12,
    num_k=4,
    seed=31,
    include_edges=cross_edges,
  )

  folded = fold_symmetry_pos(h, j_knn, edge_idx, mask_i, mask_ij, resolved.symmetry_groups)

  num_samples = 12
  s_folded, u_folded = sample_potts(
    folded.h,
    folded.J,
    folded.edge_idx,
    folded.mask_i,
    folded.mask_ij,
    S=resolved.aatype,
    mask_sample=resolved.mask_sample,
    pos_restrict_aatype=resolved.pos_restrict_aatype,
    num_samples=num_samples,
    num_sweeps=30 if proposal == "dlmc" else 8,
    temperature=0.5,
    temperature_init=2.0,
    proposal=proposal,
    key=jax.random.PRNGKey(303),
  )
  s_unfolded = unfold_symmetry_pos(s_folded, resolved.symmetry_groups)

  s_np = np.asarray(s_unfolded)
  # 1. Exact symmetry across every pair (A_i, B_i)
  for rep, copy in resolved.symmetry_groups:
    assert np.array_equal(s_np[:, rep], s_np[:, copy])

  # 2. Propagated fixed override on (A1, B1) -> W
  w_idx = AMINX21_ALPHABET.index("W")
  assert np.all(s_np[:, 0] == w_idx)
  assert np.all(s_np[:, 6] == w_idx)

  # 3. Intersected restriction on (A2, B2) -> CDE
  allowed_cde = {AMINX21_ALPHABET.index(ch) for ch in "CDE"}
  assert set(s_np[:, 1].tolist()).issubset(allowed_cde)
  assert set(s_np[:, 7].tolist()).issubset(allowed_cde)

  # 4. Exact Potts energy equivalence between folded sampler energy and unfolded Potts energy
  u_unfolded, _ = compute_potts_energy(
    s_unfolded,
    jnp.broadcast_to(h[None], (num_samples, *h.shape)),
    jnp.broadcast_to(j_knn[None], (num_samples, *j_knn.shape)),
    jnp.broadcast_to(edge_idx[None], (num_samples, *edge_idx.shape)),
    mask_i=jnp.broadcast_to(mask_i[None], (num_samples, *mask_i.shape)),
    mask_ij=jnp.broadcast_to(mask_ij[None], (num_samples, *mask_ij.shape)),
  )
  np.testing.assert_allclose(np.asarray(u_folded), np.asarray(u_unfolded), atol=1e-4, rtol=1e-5)
