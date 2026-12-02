"""Full-atom PDB/mmCIF reader that reproduces upstream FAMPNN structure loading without Biopython.

Ports ``fampnn.data.protein.read_pdb`` (``fampnn/data/protein.py:77-202``, run with
``max_conformers=1``) and the feature assembly of ``fampnn.data.data.load_feats_from_pdb`` /
``process_single_pdb`` (``fampnn/data/data.py:19-56, 582-617``). Behaviour reproduced:

* PDB and mmCIF (``.cif``) input, first model only; chains in order of first appearance; hetero
  residues are skipped unless their name is in upstream's ``ncaa_mapping`` (those become ``X``);
  unknown residue names become ``X``;
* atoms outside upstream's 37-name table (hydrogens, ``OXT`` is kept) are dropped; for an altloc atom
  the smallest altloc conformer (``' '``, ``'A'``, ``'B'``, ..., overwriting on equal altloc) is
  used to match Biopython ``DisorderedAtom.disordered_get_list()``;
* a residue with no recognised atom is skipped;
* ``residue_index = resseq + offset`` where ``offset`` counts insertion codes seen so far in the chain
  (it restarts at 0 for every chain; ``read_pdb`` increments it *before* the residue that carries the code);
* ``missing_atom_mask = (1 - atom_mask) * restype_atom37_mask[aatype]``: atoms the residue type has but
  the file lacks.

Known gaps (untested against upstream): point-mutation residues (two residue names under one residue
number), which Biopython merges into a ``DisorderedResidue``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aminx.families.fampnn.constants import FAMPNN_ALPHABET, RESTYPE_ATOM37_MASK

# fampnn/data/residue_constants.py:535-574
ATOM_TYPES: tuple[str, ...] = (
  "N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1", "SG", "CD", "CD1", "CD2", "ND1", "ND2",
  "OD1", "OD2", "SD", "CE", "CE1", "CE2", "CE3", "NE", "NE1", "NE2", "OE1", "OE2", "CH2", "NH1", "NH2",
  "OH", "CZ", "CZ2", "CZ3", "NZ", "OXT",
)  # fmt: skip
_ATOM_ORDER = {name: i for i, name in enumerate(ATOM_TYPES)}

# residue_constants.py:857-885 (restype_1to3 inverted)
_THREE_TO_ONE = {
  "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
  "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
  "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}  # fmt: skip
# residue_constants.py:1302-1314: hetero residues that are kept (and typed X, because the lookup below
# uses restype_3to1, not this mapping's values)
_NCAA = frozenset({"MSE", "CME", "CSO", "TPO", "SEP", "PTR", "MLY", "HYP", "PCA", "ACE", "GTS", "GSH"})  # fmt: skip
_X = 20


@dataclass(frozen=True)
class FampnnStructure:
  """One structure as upstream FAMPNN's loader sees it (single conformer)."""

  atom37_xyz: np.ndarray  # (L, 37, 3) float64; zero where absent
  atom37_mask: np.ndarray  # (L, 37) 1 where the file had the atom
  missing_atom_mask: (
    np.ndarray
  )  # (L, 37) 1 where the residue type has the atom but the file does not
  aatype: np.ndarray  # (L,) FAMPNN order 0..20 (X = 20)
  residue_index: np.ndarray  # (L,) PDB residue number plus insertion-code offset
  chain_index: np.ndarray  # (L,) 0-based chain order of first appearance
  chain_id_mapping: dict[str, int]


_ResKey = tuple[str, int, str]
_ChainMap = dict[str, dict[_ResKey, dict]]


def _hetfield(resname: str, *, is_het: bool) -> str:
  """Biopython-compatible residue hetfield (``' '``, ``'W'``, or ``'H_<resname>'``)."""
  if not is_het:
    return " "
  if resname in ("HOH", "WAT"):
    return "W"
  return f"H_{resname}"


def _add_atom(
  chains: _ChainMap,
  chain: str,
  resseq: int,
  icode: str,
  resname: str,
  atom_name: str,
  coords: tuple[float, float, float],
  *,
  is_het: bool,
  altloc: str = " ",
) -> None:
  """Insert one atom record into insertion-ordered ``chains`` keyed by Biopython ``res.id``."""
  res_key: _ResKey = (_hetfield(resname, is_het=is_het), resseq, icode)
  chain_res = chains.setdefault(chain, {})
  res = chain_res.get(res_key)
  if res is None:
    res = {
      "chain": chain,
      "het": is_het,
      "resseq": resseq,
      "icode": icode,
      "resname": resname,
      "atoms": {},
      "altloc": {},
    }
    chain_res[res_key] = res
  if atom_name in _ATOM_ORDER:
    alt = " " if not altloc or altloc in (".", "?") else altloc
    prev_alt = res["altloc"].get(atom_name)
    if prev_alt is None or alt <= prev_alt:
      res["altloc"][atom_name] = alt
      res["atoms"][atom_name] = coords


def _read_pdb_chains(path: Path) -> _ChainMap:
  """Parse first-model PDB ``ATOM``/``HETATM`` records into file-ordered chains."""
  chains: _ChainMap = {}
  for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
    rec = line[:6].strip()
    if rec == "ENDMDL":
      break
    if rec not in ("ATOM", "HETATM") or len(line) < 54:
      continue
    _add_atom(
      chains,
      chain=line[21],
      resseq=int(line[22:26]),
      icode=line[26],
      resname=line[17:20].strip(),
      atom_name=line[12:16].strip(),
      coords=(float(line[30:38]), float(line[38:46]), float(line[46:54])),
      is_het=rec == "HETATM",
      altloc=line[16],
    )
  return chains


def _tokenize_cif_line(line: str) -> list[str]:
  """Split one mmCIF data line into tokens, handling quoted strings and ``#`` comments."""
  tokens: list[str] = []
  i = 0
  n = len(line)
  while i < n:
    while i < n and line[i].isspace():
      i += 1
    if i >= n or line[i] == "#":
      break
    ch = line[i]
    if ch in ("'", '"'):
      quote = ch
      i += 1
      start = i
      while i < n:
        if line[i] == quote and (i + 1 == n or line[i + 1].isspace()):
          break
        i += 1
      tokens.append(line[start:i])
      if i < n:
        i += 1
    else:
      start = i
      while i < n and not line[i].isspace():
        i += 1
      tokens.append(line[start:i])
  return tokens


def _col_index(col_map: dict[str, int], *names: str) -> int | None:
  for name in names:
    if name in col_map:
      return col_map[name]
  return None


def _find_cif_atom_site(lines: list[str]) -> tuple[list[str], int]:
  """Locate the ``_atom_site.`` loop header and return ``(columns, data_start_line)``."""
  i = 0
  while i < len(lines):
    if lines[i].strip() == "loop_":
      j = i + 1
      loop_cols: list[str] = []
      while j < len(lines) and lines[j].lstrip().startswith("_"):
        loop_cols.append(lines[j].strip())
        j += 1
      if loop_cols and all(c.startswith("_atom_site.") for c in loop_cols):
        return loop_cols, j
      i = j
      continue
    i += 1
  return [], -1


def _resolve_cif_columns(cols: list[str]) -> dict[str, int | None] | None:
  """Map required and optional ``_atom_site`` columns matching Biopython ``MMCIFParser`` defaults."""
  col_map = {name: idx for idx, name in enumerate(cols)}
  resolved = {
    "group": _col_index(col_map, "_atom_site.group_PDB"),
    "atom": _col_index(col_map, "_atom_site.label_atom_id", "_atom_site.auth_atom_id"),
    "comp": _col_index(col_map, "_atom_site.label_comp_id", "_atom_site.auth_comp_id"),
    "chain": _col_index(col_map, "_atom_site.auth_asym_id", "_atom_site.label_asym_id"),
    "seq": _col_index(col_map, "_atom_site.auth_seq_id", "_atom_site.label_seq_id"),
    "x": _col_index(col_map, "_atom_site.Cartn_x"),
    "y": _col_index(col_map, "_atom_site.Cartn_y"),
    "z": _col_index(col_map, "_atom_site.Cartn_z"),
    "icode": _col_index(col_map, "_atom_site.pdbx_PDB_ins_code"),
    "model": _col_index(col_map, "_atom_site.pdbx_PDB_model_num"),
    "alt": _col_index(col_map, "_atom_site.label_alt_id"),
  }
  required = ("group", "atom", "comp", "chain", "seq", "x", "y", "z")
  if any(resolved[k] is None for k in required):
    return None
  return resolved


def _read_cif_chains(path: Path) -> _ChainMap:
  """Parse first-model mmCIF ``_atom_site`` records matching Biopython ``MMCIFParser`` defaults."""
  lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
  cols, data_start = _find_cif_atom_site(lines)
  if not cols or data_start < 0:
    return {}
  idx = _resolve_cif_columns(cols)
  if idx is None:
    return {}
  i_group = int(idx["group"])  # type: ignore[arg-type]
  i_atom = int(idx["atom"])  # type: ignore[arg-type]
  i_comp = int(idx["comp"])  # type: ignore[arg-type]
  i_chain = int(idx["chain"])  # type: ignore[arg-type]
  i_seq = int(idx["seq"])  # type: ignore[arg-type]
  i_x = int(idx["x"])  # type: ignore[arg-type]
  i_y = int(idx["y"])  # type: ignore[arg-type]
  i_z = int(idx["z"])  # type: ignore[arg-type]
  i_icode = idx["icode"]
  i_model = idx["model"]
  i_alt = idx["alt"]

  chains: _ChainMap = {}
  ncols = len(cols)
  buf: list[str] = []
  first_model: str | None = None
  for raw in lines[data_start:]:
    stripped = raw.strip()
    if not stripped or stripped.startswith("#"):
      if buf:
        break
      continue
    if stripped == "loop_" or stripped.startswith(("_", "data_", "save_", "stop_")):
      break
    buf.extend(_tokenize_cif_line(raw))
    while len(buf) >= ncols:
      row = buf[:ncols]
      del buf[:ncols]
      if i_model is not None:
        model_id = row[i_model]
        if first_model is None:
          first_model = model_id
        elif model_id != first_model:
          return chains
      rec = row[i_group]
      if rec not in ("ATOM", "HETATM"):
        continue
      seq_raw = row[i_seq]
      if seq_raw in (".", "?"):
        continue
      icode_raw = row[i_icode] if i_icode is not None else "."
      icode = " " if icode_raw in (".", "?", "") else icode_raw
      _add_atom(
        chains,
        chain=row[i_chain],
        resseq=int(seq_raw),
        icode=icode,
        resname=row[i_comp],
        atom_name=row[i_atom],
        coords=(float(row[i_x]), float(row[i_y]), float(row[i_z])),
        is_het=rec == "HETATM",
        altloc=row[i_alt] if i_alt is not None else ".",
      )
  return chains


def read_fampnn_pdb(path: str | Path) -> FampnnStructure:
  """Read PDB or mmCIF ``path`` the way upstream ``read_pdb`` does.

  Raises
  ------
  ValueError
    If the file has no residue with a recognised atom.
  """
  file_path = Path(path)
  chains = (
    _read_cif_chains(file_path)
    if file_path.suffix.lower() == ".cif"
    else _read_pdb_chains(file_path)
  )

  rows: list[dict] = []
  for chain_res in chains.values():
    off = 0
    for res in chain_res.values():
      if res["icode"] != " ":
        off += 1
      if res["het"] and res["resname"] not in _NCAA:
        continue
      if not res["atoms"]:
        continue
      res["off"] = off
      rows.append(res)
  if not rows:
    msg = f"no residues with recognised atoms in {path}"
    raise ValueError(msg)

  num = len(rows)
  xyz = np.zeros((num, 37, 3))
  amask = np.zeros((num, 37))
  aatype = np.zeros((num,), dtype=np.int64)
  ridx = np.zeros((num,), dtype=np.int64)
  cidx = np.zeros((num,), dtype=np.int64)
  mapping = {cid: n for n, cid in enumerate(chains)}
  for i, res in enumerate(rows):
    letter = _THREE_TO_ONE.get(res["resname"], "X")
    aatype[i] = FAMPNN_ALPHABET.index(letter) if letter != "X" else _X
    for name, pos in res["atoms"].items():
      xyz[i, _ATOM_ORDER[name]] = pos
      amask[i, _ATOM_ORDER[name]] = 1.0
    ridx[i] = res["resseq"] + res["off"]
    cidx[i] = mapping[res["chain"]]
  # residue_constants.restype_atom37_mask: all-zero row for X, so every atom of an X residue counts as ghost
  type_mask = np.asarray(RESTYPE_ATOM37_MASK, dtype=np.float64)[aatype]
  type_mask[aatype == _X] = 0.0
  missing = (1.0 - amask) * type_mask
  return FampnnStructure(xyz * amask[..., None], amask, missing, aatype, ridx, cidx, mapping)
