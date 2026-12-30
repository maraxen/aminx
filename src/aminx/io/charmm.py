"""CHARMM residue and terminal-oxygen name normalization for PDB and mmCIF inputs.

QM/MM and CHARMM-prepared structures commonly name histidine protonation states
``HSD``/``HSE``/``HSP`` and C-terminal carboxylate oxygens ``OT1``/``OT2``.
Normalizing these to standard PDB/mmCIF names (``HIS``, ``O``, ``OXT``) before
parsing/featurization prevents terminal residues from losing backbone ``O`` (or
being routed to the ligand sink) and ensures all three histidine protonation
states tokenize consistently as ``H``.
"""

from __future__ import annotations

import io
import re
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final

CHARMM_RESNAME_MAP: Final[dict[str, str]] = {
  "HSD": "HIS",
  "HSE": "HIS",
  "HSP": "HIS",
}

CHARMM_TERMINAL_ATOM_MAP: Final[dict[str, str]] = {
  "OT1": "O",
  "OT2": "OXT",
}

_CHARMM_TOKENS: Final[tuple[str, ...]] = (
  *CHARMM_RESNAME_MAP.keys(),
  *CHARMM_TERMINAL_ATOM_MAP.keys(),
)

_PDB_TERMINAL_ATOM_FIELD: Final[dict[str, str]] = {
  "OT1": " O  ",
  "OT2": " OXT",
}

_PROTEIN_RESNAMES: Final[frozenset[str]] = frozenset(
  {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "MSE",
    "UNK",
    "XAA",
    "HID",
    "HIE",
    "HIP",
    "CYX",
    "CYM",
    "ASH",
    "GLH",
    "LYN",
    *CHARMM_RESNAME_MAP.keys(),
  },
)

_PDB_SUFFIXES: Final[frozenset[str]] = frozenset({".pdb", ".ent"})
_CIF_SUFFIXES: Final[frozenset[str]] = frozenset({".cif", ".mmcif"})
_CIF_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"""'[^']*'|"[^"]*"|\S+""")
_CIF_STOP_PREFIXES: Final[tuple[str, ...]] = (
  "#",
  "_",
  "loop_",
  "data_",
  "save_",
  "stop_",
  "global_",
)


def _unquote_cif(token: str) -> str:
  if len(token) >= 2 and token[0] == token[-1] and token[0] in {"'", '"'}:
    return token[1:-1]
  return token


def _is_model_line(line: str) -> bool:
  return line.startswith("MODEL") and (len(line) == 5 or line[5] in {" ", "\t", "\r", "\n"})


def normalize_pdb_charmm_text(text: str) -> tuple[str, bool]:
  """Normalize CHARMM histidine and terminal-oxygen names in PDB text.

  Returns ``(normalized_text, changed)``. Standard PDB inputs containing none of
  ``HSD``/``HSE``/``HSP``/``OT1``/``OT2`` are returned verbatim with ``changed=False``.
  """
  if not any(token in text for token in _CHARMM_TOKENS):
    return text, False

  lines = text.splitlines(keepends=True)
  res_atoms: dict[tuple[int, str, str, str], set[str]] = {}
  model_idx = 0
  for line in lines:
    if _is_model_line(line):
      model_idx += 1
      continue
    if len(line) >= 27 and line.startswith(("ATOM  ", "HETATM")):
      key = (model_idx, line[21:22], line[22:26], line[26:27])
      res_atoms.setdefault(key, set()).add(line[12:16].strip())

  changed = False
  out: list[str] = []
  model_idx = 0
  for raw_line in lines:
    if _is_model_line(raw_line):
      model_idx += 1
      out.append(raw_line)
      continue
    updated = raw_line
    if raw_line.startswith("TER") and len(raw_line) >= 20:
      resname = raw_line[17:20].strip()
      mapped = CHARMM_RESNAME_MAP.get(resname)
      if mapped is not None:
        updated = raw_line[:17] + f"{mapped:>3s}" + raw_line[20:]
        changed = True
      out.append(updated)
      continue
    if len(raw_line) >= 20 and raw_line.startswith(("ATOM  ", "HETATM")):
      record = raw_line[:6]
      atom_field = raw_line[12:16]
      atom_name = atom_field.strip()
      resname_field = raw_line[17:20]
      resname = resname_field.strip()
      mapped_resname = CHARMM_RESNAME_MAP.get(resname)
      effective_resname = mapped_resname if mapped_resname is not None else resname
      key = (
        (model_idx, raw_line[21:22], raw_line[22:26], raw_line[26:27])
        if len(raw_line) >= 27
        else None
      )
      atoms_in_res = res_atoms.get(key, set()) if key is not None else set()
      is_protein = (
        record == "ATOM  "
        or effective_resname in _PROTEIN_RESNAMES
        or {"N", "CA", "C"} <= atoms_in_res
      )
      new_atom_field = atom_field
      if is_protein and atom_name in CHARMM_TERMINAL_ATOM_MAP:
        target = CHARMM_TERMINAL_ATOM_MAP[atom_name]
        if target not in atoms_in_res:
          new_atom_field = _PDB_TERMINAL_ATOM_FIELD[atom_name]
      new_resname_field = f"{mapped_resname:>3s}" if mapped_resname is not None else resname_field
      if new_atom_field != atom_field or new_resname_field != resname_field:
        updated = (
          raw_line[:12] + new_atom_field + raw_line[16:17] + new_resname_field + raw_line[20:]
        )
        changed = True
    out.append(updated)

  if not changed:
    return text, False
  return "".join(out), True


def _normalize_cif_atom_site_loop(
  lines: list[str],
  headers: list[str],
  row_indices: list[int],
) -> bool:
  """Normalize one mmCIF ``_atom_site`` loop in place. Returns True if modified."""
  col_map = {tag: col for col, tag in enumerate(headers)}
  group_col = col_map.get("_atom_site.group_PDB")
  comp_cols = tuple(
    col_map[tag]
    for tag in ("_atom_site.label_comp_id", "_atom_site.auth_comp_id")
    if tag in col_map
  )
  atom_cols = tuple(
    col_map[tag]
    for tag in ("_atom_site.label_atom_id", "_atom_site.auth_atom_id")
    if tag in col_map
  )
  if not comp_cols and not atom_cols:
    return False

  model_col = col_map.get("_atom_site.pdbx_PDB_model_num")
  chain_col = (
    col_map["_atom_site.auth_asym_id"]
    if "_atom_site.auth_asym_id" in col_map
    else col_map.get("_atom_site.label_asym_id")
  )
  seq_col = (
    col_map["_atom_site.auth_seq_id"]
    if "_atom_site.auth_seq_id" in col_map
    else col_map.get("_atom_site.label_seq_id")
  )
  ins_col = col_map.get("_atom_site.pdbx_PDB_ins_code")

  def _res_key(tokens: list[tuple[int, int, str]]) -> tuple[str, str, str, str]:
    return (
      tokens[model_col][2] if model_col is not None else "",
      tokens[chain_col][2] if chain_col is not None else "",
      tokens[seq_col][2] if seq_col is not None else "",
      tokens[ins_col][2] if ins_col is not None else "",
    )

  n_cols = len(headers)
  tokenized: list[tuple[int, list[tuple[int, int, str]]]] = []
  res_atoms: dict[tuple[str, str, str, str], set[str]] = {}
  for row_idx in row_indices:
    tokens = [
      (match.start(), match.end(), _unquote_cif(match.group(0)))
      for match in _CIF_TOKEN_RE.finditer(lines[row_idx])
    ]
    if len(tokens) != n_cols:
      continue
    bucket = res_atoms.setdefault(_res_key(tokens), set())
    for col in atom_cols:
      bucket.add(tokens[col][2])
    tokenized.append((row_idx, tokens))

  changed = False
  for row_idx, tokens in tokenized:
    if not any(tokens[col][2] in CHARMM_RESNAME_MAP for col in comp_cols) and not any(
      tokens[col][2] in CHARMM_TERMINAL_ATOM_MAP for col in atom_cols
    ):
      continue
    atoms_in_res = res_atoms.get(_res_key(tokens), set())
    replacements: list[tuple[int, int, str]] = []
    for col in comp_cols:
      start, end, value = tokens[col]
      mapped = CHARMM_RESNAME_MAP.get(value)
      if mapped is not None:
        replacements.append((start, end, mapped))
    group_is_atom = group_col is None or tokens[group_col][2] == "ATOM"
    comp_is_protein = any(
      CHARMM_RESNAME_MAP.get(tokens[col][2], tokens[col][2]) in _PROTEIN_RESNAMES
      for col in comp_cols
    )
    is_protein = group_is_atom or comp_is_protein or ({"N", "CA", "C"} <= atoms_in_res)
    if is_protein:
      for col in atom_cols:
        start, end, value = tokens[col]
        target = CHARMM_TERMINAL_ATOM_MAP.get(value)
        if target is not None and target not in atoms_in_res:
          replacements.append((start, end, target))
    if replacements:
      line = lines[row_idx]
      for start, end, new_value in sorted(replacements, key=lambda item: item[0], reverse=True):
        line = line[:start] + new_value + line[end:]
      lines[row_idx] = line
      changed = True
  return changed


def normalize_cif_charmm_text(text: str) -> tuple[str, bool]:
  """Normalize CHARMM histidine and terminal-oxygen names in mmCIF ``_atom_site`` loops.

  Returns ``(normalized_text, changed)``. Standard mmCIF inputs containing none of
  ``HSD``/``HSE``/``HSP``/``OT1``/``OT2`` are returned verbatim with ``changed=False``.
  """
  if not any(token in text for token in _CHARMM_TOKENS):
    return text, False

  lines = text.splitlines(keepends=True)
  n_lines = len(lines)
  changed = False
  idx = 0

  while idx < n_lines:
    if lines[idx].strip() != "loop_":
      idx += 1
      continue
    idx += 1
    headers: list[str] = []
    while idx < n_lines and lines[idx].lstrip().startswith("_"):
      headers.append(lines[idx].strip().split()[0])
      idx += 1
    if not headers or not all(tag.startswith("_atom_site.") for tag in headers):
      continue

    row_indices: list[int] = []
    while idx < n_lines:
      stripped = lines[idx].strip()
      if not stripped or stripped.startswith(_CIF_STOP_PREFIXES):
        break
      row_indices.append(idx)
      idx += 1

    if _normalize_cif_atom_site_loop(lines, headers, row_indices):
      changed = True

  if not changed:
    return text, False
  return "".join(lines), True


def _normalize_file_text(path: Path) -> tuple[str, bool] | None:
  suffix = path.suffix.lower()
  if suffix in _PDB_SUFFIXES:
    return normalize_pdb_charmm_text(path.read_text(encoding="utf-8", errors="surrogateescape"))
  if suffix in _CIF_SUFFIXES:
    return normalize_cif_charmm_text(path.read_text(encoding="utf-8", errors="surrogateescape"))
  return None


@contextmanager
def normalized_charmm_path(file_path: str | Path) -> Iterator[tuple[Path, bool]]:
  """Yield ``(path_to_parse, was_normalized)`` with CHARMM names normalized if needed.

  Files without CHARMM residue/atom names (and non-PDB/mmCIF inputs) are yielded
  unchanged with zero temporary files created. When normalization occurs, a
  temporary file preserving the original filename and suffix is yielded and
  cleaned up when the context exits.
  """
  path = Path(file_path)
  if not path.is_file():
    yield path, False
    return
  normalized = _normalize_file_text(path)
  if normalized is None or not normalized[1]:
    yield path, False
    return
  with tempfile.TemporaryDirectory(prefix="aminx_charmm_") as tmp_dir:
    tmp_path = Path(tmp_dir) / path.name
    tmp_path.write_text(normalized[0], encoding="utf-8", errors="surrogateescape")
    yield tmp_path, True


def _normalize_stream(stream: Any) -> Any:  # noqa: ANN401
  pos = stream.tell() if hasattr(stream, "tell") else None
  content = stream.read()
  if not isinstance(content, str):
    if pos is not None and hasattr(stream, "seek"):
      stream.seek(pos)
    return stream
  if "_atom_site." in content:
    normalized, changed = normalize_cif_charmm_text(content)
  else:
    normalized, changed = normalize_pdb_charmm_text(content)
  if not changed:
    if pos is not None and hasattr(stream, "seek"):
      stream.seek(pos)
      return stream
    return io.StringIO(content)
  return io.StringIO(normalized)


@contextmanager
def normalized_charmm_inputs(
  inputs: Any,  # noqa: ANN401
  chain_id: Any = None,  # noqa: ANN401
  sources: dict[str, str] | None = None,
) -> Iterator[tuple[Any, Any]]:
  """Normalize CHARMM names across ``create_protein_dataset`` inputs.

  Preserves the exact container/value types for unchanged inputs so callers and
  mocks see identical arguments when no CHARMM names are present. When a file
  path is normalized and ``chain_id`` is a dict keyed by input path, the dict
  is copied with the temporary path mapped to the same chain entry.
  """
  tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
  path_remap: dict[str, str] = {}

  def _materialize(path: Path, slot: int) -> Path:
    nonlocal tmp_ctx
    if tmp_ctx is None:
      tmp_ctx = tempfile.TemporaryDirectory(prefix="aminx_charmm_")
    subdir = Path(tmp_ctx.name) / str(slot)
    subdir.mkdir(parents=True, exist_ok=True)
    return subdir / path.name

  def _normalize_one(item: Any, slot: int) -> Any:  # noqa: ANN401
    if isinstance(item, (str, Path)):
      path = Path(item)
      if not path.is_file():
        return item
      normalized = _normalize_file_text(path)
      if normalized is None or not normalized[1]:
        return item
      tmp_path = _materialize(path, slot)
      tmp_path.write_text(normalized[0], encoding="utf-8", errors="surrogateescape")
      replacement: str | Path = str(tmp_path) if isinstance(item, str) else tmp_path
      path_remap[str(item)] = str(replacement)
      if sources is not None:
        sources[str(replacement)] = str(item)
      return replacement
    if hasattr(item, "read"):
      return _normalize_stream(item)
    return item

  try:
    if isinstance(inputs, (str, Path)) or hasattr(inputs, "read"):
      norm_inputs: Any = _normalize_one(inputs, 0)
    elif isinstance(inputs, Sequence):
      items = [_normalize_one(item, idx) for idx, item in enumerate(inputs)]
      if all(new is old for new, old in zip(items, inputs, strict=True)):
        norm_inputs = inputs
      elif isinstance(inputs, tuple):
        norm_inputs = tuple(items)
      else:
        norm_inputs = items
    else:
      norm_inputs = inputs

    norm_chain_id = chain_id
    if path_remap and isinstance(chain_id, dict):
      updated_chain_id = dict(chain_id)
      for old_key, new_key in path_remap.items():
        if old_key in chain_id:
          updated_chain_id[new_key] = chain_id[old_key]
      norm_chain_id = updated_chain_id

    yield norm_inputs, norm_chain_id
  finally:
    if tmp_ctx is not None:
      tmp_ctx.cleanup()
