"""Alternate locations: keep one position of each atom before a structure is parsed.

A PDB or mmCIF file may list one atom several times (``altLoc`` / ``label_alt_id``). proxide's
loader, which the runner reaches through ``create_protein_dataset``, ignores any ``altloc``
argument and keeps the last line. aminx therefore resolves alternates in the text itself and hands
proxide a file in which each atom occurs once.

Modes:

``"first"``
  The first line in the file wins, **per atom**, as in the reference ProteinMPNN parser
  (``parse_PDB_biounits``). The atoms of one residue can therefore come from different
  conformers, when different conformers list different atoms first.
``"occupancy"``
  The highest occupancy wins, per atom; ties go to the lower B-factor, then to the earlier line.
  Atoms of one residue can come from different conformers here too, when the occupancies differ
  from atom to atom.
``"all"``
  The text is left alone. The atom37 representation has one slot per protein atom, so this does
  **not** return every position: protein atoms keep the last position. Ligand atoms are all kept.
  A warning is logged, once per process, when a file does have alternates for protein atoms.
``"last"``
  The same result as ``"all"``, named for what happens to protein atoms. No warning.

When the alternates of one residue are *different* amino acids, the residue gets one name:

* ``"first"``: the name on the residue's first line that the reference reads (``ATOM``, or
  ``HETATM`` selenomethionine; other ``HETATM`` lines lose to these). N, CA, C and O are still taken per atom from
  whichever line comes first, even a line of the other amino acid (what the reference does). Side
  chain atoms of the other amino acid are dropped.
* ``"occupancy"``: the amino acid with the highest mean occupancy (ties: listed first), and only
  its atoms plus those that carry no alternate id.

Repeated ``HETATM`` atom names with no alternate id are left alone: ligand files often repeat a
name for distinct atoms. MODEL records are never merged with one another.
"""

from __future__ import annotations

import contextlib
import io
import logging
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, cast

from aminx.io.charmm import _CIF_STOP_PREFIXES, _CIF_TOKEN_RE, _is_model_line, _unquote_cif

logger = logging.getLogger(__name__)

AltlocMode = Literal["first", "occupancy", "all", "last"]
ALTLOC_MODES: Final[tuple[str, ...]] = ("first", "occupancy", "all", "last")
# Modes that leave the text alone, so that the last position fills a protein atom's slot.
_UNRESOLVED: Final[frozenset[str]] = frozenset({"all", "last"})

_BACKBONE: Final[frozenset[str]] = frozenset({"N", "CA", "C", "O"})
_PDB_SUFFIXES: Final[frozenset[str]] = frozenset({".pdb", ".ent", ".brk", ".pqr"})
_CIF_SUFFIXES: Final[frozenset[str]] = frozenset({".cif", ".mmcif"})
_PDB_ID_LENGTH: Final[int] = 4


def check_altloc(altloc: object) -> AltlocMode:
  """Return ``altloc`` if it is a known mode, else raise ``ValueError``."""
  if altloc not in ALTLOC_MODES:
    msg = f"altloc must be one of {list(ALTLOC_MODES)}, got {altloc!r}"
    raise ValueError(msg)
  return cast("AltlocMode", altloc)


@dataclass
class _Record:
  line: int
  residue: tuple[str, ...]
  atom: str
  resname: str
  has_alt: bool
  occupancy: float
  b_factor: float
  is_atom: bool

  @property
  def reference_reads(self) -> bool:
    """Whether the reference parser reads this line: ``ATOM``, or ``HETATM`` selenomethionine."""
    return self.is_atom or self.resname == "MSE"


@dataclass
class _Edits:
  drop: set[int] = field(default_factory=set)
  rename: dict[int, str] = field(default_factory=dict)


def _number(text: str, default: float) -> float:
  try:
    return float(text)
  except ValueError:
    return default


def _one_residue_name(records: list[_Record], mode: str, edits: _Edits) -> list[_Record]:
  """Give a residue whose alternates disagree on the amino acid a single name."""
  alternates = [r for r in records if r.has_alt]
  names = list(dict.fromkeys(r.resname for r in alternates))
  if len(names) < 2:
    return records
  if mode == "first":
    winner = next((r for r in records if r.reference_reads), records[0]).resname
  else:
    winner = max(
      names,
      key=lambda n: float(
        sum(r.occupancy for r in alternates if r.resname == n)
        / sum(r.resname == n for r in alternates),
      ),
    )
  kept = []
  for record in records:
    other = record.has_alt and record.resname != winner
    shares_backbone = mode == "first" and record.atom in _BACKBONE and record.reference_reads
    if other and not shares_backbone:
      edits.drop.add(record.line)
      continue
    if record.resname != winner:
      edits.rename[record.line] = winner
    kept.append(record)
  return kept


def _plan(records: list[_Record], mode: str) -> _Edits:
  """Which lines to drop, and which to rename, for ``mode``."""
  edits = _Edits()
  residues: dict[tuple[str, ...], list[_Record]] = {}
  for record in records:
    residues.setdefault(record.residue, []).append(record)
  for members in residues.values():
    atoms: dict[str, list[_Record]] = {}
    for record in _one_residue_name(members, mode, edits):
      atoms.setdefault(record.atom, []).append(record)
    for copies in atoms.values():
      if len(copies) == 1:
        continue
      if not (all(r.is_atom for r in copies) or any(r.has_alt for r in copies)):
        continue
      if mode == "first":
        best = next((r for r in copies if r.reference_reads), copies[0])
      else:
        best = max(copies, key=lambda r: (r.occupancy, -r.b_factor, -r.line))
      edits.drop.update(r.line for r in copies if r is not best)
  return edits


def resolve_pdb_altlocs(text: str, mode: str) -> str:
  """``text`` (PDB) with one position per atom; the same object when nothing changes."""
  if check_altloc(mode) in _UNRESOLVED:
    return text
  lines = text.splitlines(keepends=True)
  records = _pdb_records(lines)
  edits = _plan(records, mode)
  if not edits.drop and not edits.rename:
    return text
  for index, name in edits.rename.items():
    lines[index] = f"{lines[index][:17]}{name:>3s}{lines[index][20:]}"
  return "".join(line for index, line in enumerate(lines) if index not in edits.drop)


def _pdb_records(lines: list[str]) -> list[_Record]:
  records: list[_Record] = []
  model = 0
  for index, line in enumerate(lines):
    if _is_model_line(line):
      model += 1
      continue
    if not line.startswith(("ATOM  ", "HETATM")) or len(line.rstrip("\r\n")) < 54:
      continue
    records.append(
      _Record(
        line=index,
        residue=(str(model), line[21], line[22:26].strip(), line[26].strip()),
        atom=line[12:16].strip(),
        resname=line[17:20].strip(),
        has_alt=line[16] != " ",
        occupancy=_number(line[54:60], 1.0),
        b_factor=_number(line[60:66], 0.0),
        is_atom=line.startswith("ATOM  "),
      ),
    )
  return records


def _cif_loops(lines: list[str]) -> Iterator[tuple[list[str], list[int]]]:
  """``(column tags, row line numbers)`` of every ``_atom_site`` loop."""
  index = 0
  while index < len(lines):
    if lines[index].strip() != "loop_":
      index += 1
      continue
    index += 1
    tags: list[str] = []
    while index < len(lines) and lines[index].lstrip().startswith("_"):
      tags.append(lines[index].strip().split()[0])
      index += 1
    if not tags or not all(tag.startswith("_atom_site.") for tag in tags):
      continue
    rows: list[int] = []
    while index < len(lines):
      stripped = lines[index].strip()
      if not stripped or stripped.startswith(_CIF_STOP_PREFIXES):
        break
      rows.append(index)
      index += 1
    yield tags, rows


def resolve_cif_altlocs(text: str, mode: str) -> str:
  """``text`` (mmCIF) with one position per atom; the same object when nothing changes.

  Only rows written one per line are read, which is also all proxide's mmCIF reader reads.
  """
  if check_altloc(mode) in _UNRESOLVED:
    return text
  lines = text.splitlines(keepends=True)
  records, comp_spans = _cif_records(lines)
  edits = _plan(records, mode)
  if not edits.drop and not edits.rename:
    return text
  for index, name in edits.rename.items():
    line = lines[index]
    for start, end in sorted(comp_spans[index], reverse=True):
      line = line[:start] + name + line[end:]
    lines[index] = line
  return "".join(line for index, line in enumerate(lines) if index not in edits.drop)


def _cif_records(lines: list[str]) -> tuple[list[_Record], dict[int, list[tuple[int, int]]]]:
  """Atom records of an mmCIF file, and where each row states its residue name."""
  records: list[_Record] = []
  comp_spans: dict[int, list[tuple[int, int]]] = {}
  for tags, rows in _cif_loops(lines):
    columns = {tag.removeprefix("_atom_site."): col for col, tag in enumerate(tags)}
    for index in rows:
      matches = list(_CIF_TOKEN_RE.finditer(lines[index]))
      if len(matches) != len(tags):
        continue
      values = [_unquote_cif(m.group(0)) for m in matches]

      present = {
        name: values[col] for name, col in columns.items() if values[col] not in (".", "?")
      }
      comp_spans[index] = [
        matches[columns[name]].span()
        for name in ("label_comp_id", "auth_comp_id")
        if name in columns
      ]
      records.append(
        _Record(
          line=index,
          residue=(
            present.get("pdbx_PDB_model_num", ""),
            present.get("auth_asym_id", "") or present.get("label_asym_id", ""),
            present.get("auth_seq_id", "") or present.get("label_seq_id", ""),
            present.get("pdbx_PDB_ins_code", ""),
          ),
          atom=present.get("label_atom_id", "") or present.get("auth_atom_id", ""),
          resname=present.get("label_comp_id", "") or present.get("auth_comp_id", ""),
          has_alt=bool(present.get("label_alt_id", "")),
          occupancy=_number(present.get("occupancy", ""), 1.0),
          b_factor=_number(present.get("B_iso_or_equiv", ""), 0.0),
          is_atom=present.get("group_PDB", "") != "HETATM",
        ),
      )
  return records, comp_spans


_warned_all = False


def _warn_if_protein_alternates(text: str, source: str, *, is_cif: bool) -> None:
  """Under ``"all"``, say once that a protein atom's earlier positions are not returned."""
  global _warned_all  # noqa: PLW0603
  if _warned_all:
    return
  lines = text.splitlines(keepends=True)
  records = _cif_records(lines)[0] if is_cif else _pdb_records(lines)
  seen: set[tuple[tuple[str, ...], str]] = set()
  for record in records:
    if not record.reference_reads:
      continue
    key = (record.residue, record.atom)
    if key in seen:
      _warned_all = True
      logger.warning(
        "altloc='all': %s has alternate locations for protein atoms. Protein atoms keep the "
        "last position only (ligand atoms are all kept). Use altloc='first' or 'occupancy' to "
        "choose, or 'last' to keep this result without the warning.",
        source,
      )
      return
    seen.add(key)


def _resolve_file(path: Path, mode: str) -> str | None:
  """The resolved text of ``path``, or ``None`` when it needs no change."""
  if mode == "last" or not path.is_file():
    return None
  suffix = path.suffix.lower()
  if suffix not in _PDB_SUFFIXES | _CIF_SUFFIXES | {""}:
    return None
  text = path.read_text(encoding="utf-8", errors="surrogateescape")
  is_cif = suffix in _CIF_SUFFIXES or (not suffix and "_atom_site." in text)
  if mode == "all":
    _warn_if_protein_alternates(text, str(path), is_cif=is_cif)
    return None
  resolved = (resolve_cif_altlocs if is_cif else resolve_pdb_altlocs)(text, mode)
  return None if resolved is text else resolved


def _write(directory: str, slot: int, name: str, text: str) -> Path:
  folder = Path(directory) / str(slot)
  folder.mkdir(parents=True, exist_ok=True)
  target = folder / name
  target.write_text(text, encoding="utf-8", errors="surrogateescape")
  return target


# Suffixes whose text this module can read. An input outside them is passed on unchanged.
_READABLE_SUFFIXES: Final[frozenset[str]] = _PDB_SUFFIXES | _CIF_SUFFIXES | {""}


def altloc_leaves_unchanged(inputs: Sequence[str], mode: str) -> bool:
  """Whether ``mode`` reads every input exactly as the last-position rule does.

  ``True`` for ``"all"`` and ``"last"``. Otherwise every input must be a local file, or a
  directory of them, that this module can read and that needs no change. Anything else (a PDB id,
  a missing path, another format) answers ``False``, because it cannot be checked.
  """
  if check_altloc(mode) in _UNRESOLVED:
    return True
  for item in inputs:
    path = Path(item).expanduser()
    files = [p for p in path.rglob("*") if p.is_file()] if path.is_dir() else [path]
    for file in files:
      if not file.is_file() or file.suffix.lower() not in _READABLE_SUFFIXES:
        return False
      if _resolve_file(file, mode) is not None:
        return False
  return True


@contextmanager
def altloc_resolved_path(file_path: str | Path, mode: str) -> Iterator[tuple[Path, bool]]:
  """Yield ``(path_to_parse, was_rewritten)`` for one structure file."""
  path = Path(file_path)
  resolved = _resolve_file(path, check_altloc(mode))
  if resolved is None:
    yield path, False
    return
  with tempfile.TemporaryDirectory(prefix="aminx_altloc_") as directory:
    yield _write(directory, 0, path.name, resolved), True


def _resolve_stream(stream: Any, mode: str) -> Any:  # noqa: ANN401
  position = stream.tell() if hasattr(stream, "tell") else None
  content = stream.read()
  is_bytes = isinstance(content, bytes)
  text = content.decode("utf-8", "surrogateescape") if is_bytes else content
  is_cif = "_atom_site." in text
  if mode == "all":
    _warn_if_protein_alternates(text, "an input stream", is_cif=is_cif)
  resolver = resolve_cif_altlocs if is_cif else resolve_pdb_altlocs
  resolved = resolver(text, mode)
  if resolved is text and position is not None and hasattr(stream, "seek"):
    stream.seek(position)
    return stream
  if is_bytes:
    return io.BytesIO(resolved.encode("utf-8", "surrogateescape"))
  return io.StringIO(resolved)


def _fetch_if_pdb_id(item: str) -> Path:
  """The file proxide would parse for ``item``: a bare 4-character PDB id is downloaded."""
  path = Path(item)
  if len(item) == _PDB_ID_LENGTH and item.isascii() and item.isalnum() and not path.exists():
    from proxide.io.fetching import fetch_rcsb  # noqa: PLC0415

    # A failed download is left to proxide, which reports it and skips the input.
    with contextlib.suppress(Exception):
      return Path(fetch_rcsb(item, format_type="mmcif"))
  return path


@contextmanager
def altloc_resolved_inputs(
  inputs: Any,  # noqa: ANN401
  chain_id: Any,  # noqa: ANN401
  mode: str,
  sources: dict[str, str] | None = None,
) -> Iterator[tuple[Any, Any]]:
  """``(inputs, chain_id)`` for ``create_protein_dataset`` with alternates resolved.

  Inputs that need no change are passed through as the same objects. A directory that holds a
  file with alternates is replaced by its files, in the order proxide would have read them, and a
  per-input ``chain_id`` is repeated to match. The loader parses eagerly, so the temporary files
  are only needed until it is constructed.
  """
  if check_altloc(mode) == "last":
    yield inputs, chain_id
    return
  single = isinstance(inputs, (str, Path)) or hasattr(inputs, "read")
  items = [inputs] if single else list(inputs)
  per_input = (
    isinstance(chain_id, Sequence) and not isinstance(chain_id, str) and len(chain_id) == len(items)
  )
  with tempfile.TemporaryDirectory(prefix="aminx_altloc_") as directory:
    out: list[Any] = []
    chains: list[Any] = []
    renamed: dict[str, list[str]] = {}
    slot = 0
    changed = False

    def rewritten(path: Path) -> str | None:
      nonlocal slot
      resolved = _resolve_file(path, mode)
      if resolved is None:
        return None
      slot += 1
      target = str(_write(directory, slot, path.name, resolved))
      if sources is not None:
        sources[target] = str(path)
      return target

    for position, item in enumerate(items):
      replacements = [item]
      if hasattr(item, "read"):
        replacements = [_resolve_stream(item, mode)]
      elif isinstance(item, (str, Path)):
        fetch = isinstance(item, str) and mode != "all"
        path = _fetch_if_pdb_id(item) if fetch else Path(item)
        if path.is_dir():
          files = [p for p in path.rglob("*") if p.is_file()]
          new = [rewritten(p) for p in files]
          if any(new):
            replacements = [n or str(p) for p, n in zip(files, new, strict=True)]
        else:
          new_path = rewritten(path)
          if new_path is not None:
            replacements = [new_path]
      if len(replacements) != 1 or replacements[0] is not item:
        changed = True
        renamed[str(item)] = [str(r) for r in replacements]
      out.extend(replacements)
      if per_input:
        chains.extend([chain_id[position]] * len(replacements))

    if not changed:
      yield inputs, chain_id
      return
    if isinstance(chain_id, dict):
      chain_id = dict(chain_id)
      for old, new_keys in renamed.items():
        if old in chain_id:
          chain_id.update(dict.fromkeys(new_keys, chain_id[old]))
    elif per_input:
      chain_id = chains
    yield out, chain_id
