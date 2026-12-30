"""Refuse a LigandMPNN run that would leave out a ligand present in the structure file.

Ligand atoms reach the model only through ``ligand_context_path``: the parsed structure keeps
residues, not the other atoms. With ``ligand_conditioning`` unset and no context file, the run
used an empty placeholder without saying so. The reference LigandMPNN reads the ligand from the
structure file itself, so such a run does not do what the file suggests.

An atom counts when the reference parser would use it as context
(``data_utils.parse_PDB``): occupancy above zero, in a selected chain, neither protein nor
water (ProDy's classes; an amino acid residue with no CA atom is not protein there), and an
element other than hydrogen.

The parsed structure does not record these atoms, so this is one extra pass over the record
lines of the file, made only when the run would otherwise use the placeholder.
"""

from __future__ import annotations

import gzip
import shlex
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, NamedTuple

# ProDy's standard and non-standard amino acid residue names.
_PROTEIN = frozenset(
  """ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL
  ASX GLX ASH GLH CSO CYX HIP HID HIE HSD HSE HSP HISD HISE HISP LYN TYM ARN MSE CME SEC SEP
  TPO PTR PHD XLE XAA MEN CSB""".split(),  # noqa: SIM905
)
# ProDy's water residue names.
_WATER = frozenset("HOH DOD WAT TIP3 H2O OH2 TIP TIP2 TIP4 SPC SOL T3P".split())  # noqa: SIM905
# Elements the reference never treats as context: hydrogen, and a blank or unknown column.
_NOT_CONTEXT = frozenset({"", "H", "D", "X", "?", "."})

_CIF_SUFFIXES = (".cif", ".mmcif")
_PDB_SUFFIXES = (".pdb", ".ent")


class _Atom(NamedTuple):
  residue: tuple[str, str]  # (chain, number with insertion code)
  chain: str
  resname: str
  name: str
  element: str
  occupancy: str


def _pdb_records(lines: Sequence[str]) -> Iterator[_Atom]:
  for line in lines:
    if line.startswith("ENDMDL"):
      return
    if line.startswith(("ATOM  ", "HETATM")):
      chain = line[21:22].strip()
      yield _Atom(
        (chain, line[22:27].strip()),
        chain,
        line[17:21].strip(),
        line[12:16].strip(),
        line[76:78].strip(),
        line[54:60].strip(),
      )


def _cif_records(lines: Sequence[str]) -> Iterator[_Atom]:
  tags: list[str] = []
  first_model: str | None = None
  for line in lines:
    stripped = line.strip()
    if stripped.startswith("_atom_site."):
      tags.append(stripped.split()[0].removeprefix("_atom_site."))
      continue
    if not tags:
      continue
    if not stripped or stripped.startswith(("#", "loop_", "_", "data_")):
      tags = []
      continue
    values = shlex.split(stripped) if "'" in stripped or '"' in stripped else stripped.split()
    if len(values) != len(tags):
      continue
    row = dict(zip(tags, values, strict=True))
    model = row.get("pdbx_PDB_model_num", "1")
    first_model = model if first_model is None else first_model
    if model != first_model:
      continue
    chain = row.get("auth_asym_id", row.get("label_asym_id", ""))
    number = row.get("auth_seq_id", row.get("label_seq_id", ""))
    yield _Atom(
      (chain, number + row.get("pdbx_PDB_ins_code", "")),
      chain,
      row.get("auth_comp_id", row.get("label_comp_id", "")),
      row.get("auth_atom_id", row.get("label_atom_id", "")),
      row.get("type_symbol", ""),
      row.get("occupancy", "1"),
    )


def _occupied(value: str) -> bool:
  try:
    return float(value) > 0
  except ValueError:
    return False


def context_residue_names(path: str | Path, chain_id: Any = None) -> list[str]:  # noqa: ANN401
  """Residue names of the atoms in ``path`` that the reference would use as ligand context.

  Returns an empty list for anything that is not a readable local PDB or mmCIF file.
  """
  source = Path(path)
  suffixes = [suffix.lower() for suffix in source.suffixes]
  compressed = bool(suffixes) and suffixes[-1] == ".gz"
  suffix = suffixes[-2] if compressed and len(suffixes) > 1 else (suffixes[-1] if suffixes else "")
  if suffix not in (*_PDB_SUFFIXES, *_CIF_SUFFIXES) or not source.is_file():
    return []
  opener = gzip.open if compressed else open
  with opener(source, "rt", encoding="utf-8", errors="replace") as handle:
    lines = handle.read().splitlines()
  parse = _cif_records if suffix in _CIF_SUFFIXES else _pdb_records
  records = [atom for atom in parse(lines) if _occupied(atom.occupancy)]
  chains = None
  if chain_id is not None:
    chains = {chain_id} if isinstance(chain_id, str) else set(chain_id)
  # ProDy's "protein": an amino acid residue name AND an atom named CA in that residue.
  protein = {a.residue for a in records if a.name == "CA" and a.resname.upper() in _PROTEIN}
  found = {
    atom.resname
    for atom in records
    if atom.residue not in protein
    and atom.resname.upper() not in _WATER
    and atom.element.upper() not in _NOT_CONTEXT
    and (chains is None or atom.chain in chains)
  }
  return sorted(found)


def refuse_unsupplied_ligand(spec: Any) -> None:  # noqa: ANN401
  """Refuse LigandMPNN on a ligand-bearing file when nobody said what to do with the ligand."""
  if (
    getattr(spec, "model_family", None) != "ligandmpnn"
    or getattr(spec, "ligand_context_path", None) is not None
    or getattr(spec, "ligand_conditioning", None) is not None
  ):
    return
  inputs = spec.inputs
  items = [inputs] if isinstance(inputs, (str, Path)) else list(inputs)
  for item in items:
    if not isinstance(item, (str, Path)):
      continue
    names = context_residue_names(item, getattr(spec, "chain_id", None))
    if not names:
      continue
    shown = ", ".join(names[:8]) + (", ..." if len(names) > 8 else "")
    msg = (
      f"LigandMPNN: {Path(item).name} holds non-protein, non-water atoms ({shown}) that the run "
      "would not use, because ligand atoms are read only from ligand_context_path. Give "
      "ligand_context_path (--ligand-context-path), or set ligand_conditioning=False "
      "(--no-ligand-conditioning) to design or score without the ligand on purpose."
    )
    raise ValueError(msg)
