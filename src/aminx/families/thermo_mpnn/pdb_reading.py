"""Read a PDB file as the original ThermoMPNN and ThermoMPNN-D read it.

The rules are ports of ``alt_parse_PDB_biounits`` in ``protein_mpnn_utils.py`` of
Kuhlman-Lab/ThermoMPNN (commit 370f76e, MIT; ``"v1"``) and of ``custom_parse_PDB_biounits`` in
``thermompnn/ssm_utils.py`` of Kuhlman-Lab/ThermoMPNN-D (commit df9a75a, MIT; ``"d"``, used for
the ThermoMPNN-D and v2 checkpoints), with the mask of their featurizers:

- Only ``ATOM`` records are read, and ``HETATM`` records of selenomethionine (``MSE``), which
  become ``MET``. ``"d"`` also reads ``MSE`` as ``MET`` and ``SEC`` as ``CYS`` on ``ATOM``
  records.
- A residue name other than the 20 standard ones is unknown (``X``).
- The first listed position of an atom, and the first listed name of a residue, are used. A file
  with several models therefore reads as its first model, plus residues that only a later model
  holds.
- A chain has a row for every number from its lowest to its highest; the residues of one number
  are ordered by insertion code. A number with no residue is a row of ``X`` without coordinates.
- A residue is in the graph only when it has N, CA, C and O.
- ``"v1"`` reads chain ``A`` unless chains are named (``analysis/custom_inference.py``). ``"d"``
  reads every chain, in the order in which the file first names them (``ssm_utils.get_chains``).

For a file with several models and no named chains, the original ThermoMPNN-D also appends
padding rows after the residues. They are not produced here. In a structure with fewer than 48
complete residues they can also enter the original's neighbour lists, so its values for such a
file may differ from these.

Only files named ``.pdb`` or ``.ent`` are read here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from aminx.families.thermo_mpnn.model import THERMO_ALPHABET

ThermoNetwork = Literal["v1", "d"]

_ONE_LETTER: dict[str, str] = {
  "ALA": "A",
  "ARG": "R",
  "ASN": "N",
  "ASP": "D",
  "CYS": "C",
  "GLN": "Q",
  "GLU": "E",
  "GLY": "G",
  "HIS": "H",
  "ILE": "I",
  "LEU": "L",
  "LYS": "K",
  "MET": "M",
  "PHE": "F",
  "PRO": "P",
  "SER": "S",
  "THR": "T",
  "TRP": "W",
  "TYR": "Y",
  "VAL": "V",
}
_BACKBONE: tuple[str, ...] = ("N", "CA", "C", "O")
_UNKNOWN: int = THERMO_ALPHABET.index("X")


@dataclass
class ThermoStructure:
  """The rows of a PDB file as the original reads them.

  Attributes
  ----------
  coords : np.ndarray
    ``(L, 4, 3)`` N, CA, C, O; NaN where the file has no such atom.
  sg_coords : np.ndarray
    ``(L, 3)`` SG; NaN where absent.
  ca_float64 : np.ndarray
    ``(L, 3)`` CA in the precision the originals choose residue pairs in; NaN where absent.
  sequence : np.ndarray
    ``(L,)`` indices into ``THERMO_ALPHABET``.
  numbers : np.ndarray
    ``(L,)`` residue numbers as printed in the file.
  chain_index : np.ndarray
    ``(L,)`` index into ``chain_ids``.
  chain_ids : tuple[str, ...]
    Chain letters in row order.
  """

  coords: np.ndarray
  sg_coords: np.ndarray
  sequence: np.ndarray
  numbers: np.ndarray
  chain_index: np.ndarray
  chain_ids: tuple[str, ...]
  ca_float64: np.ndarray


def read_thermompnn_pdb(
  path: Path,
  network: ThermoNetwork,
  chains: tuple[str, ...] | None = None,
) -> ThermoStructure:
  """Read ``path`` by the rules of ``network``'s original (module docstring).

  Raises
  ------
  ValueError
    A requested chain (for ``"v1"``, chain ``A`` by default) has no residue in the file, or no
    chain has one.
  """
  file_order: list[str] = []
  # chain -> number -> insertion code -> (residue name, {atom: xyz})
  found: dict[str, dict[int, dict[str, tuple[str, dict[str, tuple[float, ...]]]]]] = {}
  with path.open("rb") as handle:
    for raw in handle:
      line = raw.decode("utf-8", "ignore").rstrip()
      if line[:6] == "HETATM" and line[17:20] == "MSE":
        line = line.replace("HETATM", "ATOM  ").replace("MSE", "MET")
      elif network == "d" and line[17:20] == "MSE":
        line = line.replace("MSE", "MET")
      elif network == "d" and line[17:20] == "SEC":
        line = line.replace("SEC", "CYS")
      if line[:6] != "HETATM" and line[:4] != "ATOM":
        continue
      chain = line[21:22]
      if chain not in file_order:
        file_order.append(chain)
      if line[:4] != "ATOM":
        continue
      label = line[22:27].strip()
      code = label[-1:] if label[-1:].isalpha() else ""
      number = int(label.removesuffix(code))
      xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
      residue = found.setdefault(chain, {}).setdefault(number, {}).setdefault(
        code,
        (line[17:20], {}),
      )
      residue[1].setdefault(line[12:16].strip(), xyz)

  readable = [chain for chain in file_order if chain in found]
  wanted = chains or (("A",) if network == "v1" else tuple(readable))
  absent = [chain for chain in wanted if chain not in found]
  if absent or not wanted:
    hint = (
      " ThermoMPNN reads chain A unless chains are named (ThermoMPNNOptions.chains); a blank"
      ' chain ID cannot be named, so use ThermoMPNNOptions(reading="aminx") for it.'
      if network == "v1" and not chains
      else ""
    )
    msg = f"{path}: requested chain(s) {absent} absent; chains with residues: {readable}.{hint}"
    raise ValueError(msg)

  nowhere = (np.nan, np.nan, np.nan)
  coords: list[list[tuple[float, ...]]] = []
  sg_coords: list[tuple[float, ...]] = []
  sequence: list[int] = []
  numbers: list[int] = []
  chain_index: list[int] = []
  for index, chain in enumerate(wanted):
    residues = found[chain]
    for number in range(min(residues), max(residues) + 1):
      codes = residues.get(number, {"": ("GAP", {})})
      for code in sorted(codes):
        name, atoms = codes[code]
        coords.append([atoms.get(atom, nowhere) for atom in _BACKBONE])
        sg_coords.append(atoms.get("SG", nowhere))
        letter = _ONE_LETTER.get(name)
        sequence.append(_UNKNOWN if letter is None else THERMO_ALPHABET.index(letter))
        numbers.append(number)
        chain_index.append(index)
  return ThermoStructure(
    coords=np.asarray(coords, dtype=np.float32),
    sg_coords=np.asarray(sg_coords, dtype=np.float32),
    sequence=np.asarray(sequence, dtype=np.int32),
    numbers=np.asarray(numbers, dtype=np.int32),
    chain_index=np.asarray(chain_index, dtype=np.int32),
    chain_ids=tuple(wanted),
    ca_float64=np.asarray([row[_BACKBONE.index("CA")] for row in coords], dtype=np.float64),
  )
