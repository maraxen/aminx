"""The position a model gives each residue of a structure file.

The relative-position features read ``residue_index``. A PDB file can give several residues one
number and tell them apart by an insertion code (``82``, ``82A``, ``82B``), as antibody numbering
schemes do. ``residue_numbering`` says what position each gets:

``"proteinmpnn"``
  As the original ProteinMPNN's ``parse_PDB_biounits``: each (number, code) pair of a chain has a
  position of its own, the codes of one number in sorted order (the residue without a code
  first), whatever their order in the file. Gaps in the numbering are kept. ThermoMPNN's parser
  has the same rule.

``"ligandmpnn"``
  As the original LigandMPNN's ``featurize``: a residue whose number equals the previous one's
  takes the next position, so residues follow file order.

``"pdb_number"``
  The number the file prints; residues that share a number share a position. aminx's behaviour
  before this setting existed.

Unset, the rule is the one of the model family's original (:func:`resolve_residue_numbering`). The
two originals agree except where the codes of one number are not in sorted order in the file
(``112B, 112A, 112``, as IMGT numbering writes some loops). **One case is not matched:** aminx's
parser returns the residues of one number in sorted code order, so for such a file
``"ligandmpnn"`` gives ProteinMPNN's positions, with a warning.

A file whose numbering starts again inside a chain is refused by aminx's parser. (The original
ProteinMPNN merges the residues that repeat a (number, code) pair; the original LigandMPNN
fails.)

When no position differs from the number, the protein is returned as it was. Otherwise it is a
:class:`NumberedProtein`: ``residue_index`` holds the model's positions, and
``pdb_residue_index`` the numbers the file prints, which together with ``insertion_codes`` and
``chain_index`` name each residue. Anything that selects a residue by number must read
:func:`pdb_numbers`.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Final, Literal, get_args

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from proxide.core.containers import Protein

ResidueNumbering = Literal["proteinmpnn", "ligandmpnn", "pdb_number"]
RESIDUE_NUMBERINGS: Final[tuple[str, ...]] = get_args(ResidueNumbering)

_LIGANDMPNN_FAMILIES: Final[frozenset[str]] = frozenset({"ligandmpnn", "membrane"})
_CA: Final[int] = 1  # atom37


@struct.dataclass(kw_only=True)
class NumberedProtein(Protein):
  """A ``Protein`` whose ``residue_index`` is not the numbering of its file."""

  pdb_residue_index: Any = None


def check_residue_numbering(numbering: object) -> ResidueNumbering:
  """``numbering`` itself, or ``ValueError`` when it is not a known rule."""
  if numbering not in RESIDUE_NUMBERINGS:
    msg = f"residue_numbering must be one of {', '.join(RESIDUE_NUMBERINGS)}; got {numbering!r}."
    raise ValueError(msg)
  return numbering  # type: ignore[return-value]


def resolve_residue_numbering(numbering: object, model_family: str | None) -> ResidueNumbering:
  """``numbering`` if given, else the rule of ``model_family``'s original."""
  if numbering is not None:
    return check_residue_numbering(numbering)
  return "ligandmpnn" if model_family in _LIGANDMPNN_FAMILIES else "proteinmpnn"


def warn_unsorted_codes(inputs: Any, numbering: str) -> None:  # noqa: ANN401
  """Warn for PDB files where ``"ligandmpnn"`` cannot follow the file's order (module docstring)."""
  if numbering != "ligandmpnn":
    return
  items = [inputs] if isinstance(inputs, (str, Path)) else inputs
  for item in items:
    if not isinstance(item, (str, Path)) or Path(item).suffix.lower() not in (".pdb", ".ent"):
      continue
    if not Path(item).is_file():
      continue
    last: tuple[str, str] | None = None
    with Path(item).open(encoding="utf-8", errors="replace") as handle:
      for line in handle:
        if not line.startswith("ATOM") or line[12:16].strip() != "CA":
          continue
        key, code = line[21:26], line[26:27].strip()
        if last is not None and last[0] == key and code < last[1]:
          warnings.warn(
            f"{item}: the insertion codes of residue {key.strip()!r} are not in sorted order. "
            "The original LigandMPNN numbers them in file order; aminx numbers them sorted, "
            "as ProteinMPNN does.",
            UserWarning,
            stacklevel=2,
          )
          break
        last = (key, code)


def numbering_leaves_unchanged(inputs: Any, numbering: str) -> bool:  # noqa: ANN401
  """Whether every file in ``inputs`` gives under ``numbering`` the positions it prints."""
  if check_residue_numbering(numbering) == "pdb_number":
    return True
  from aminx.io.parsing.dispatch import parse_structure  # noqa: PLC0415 -- dispatch imports this

  for path in inputs:
    try:
      protein = parse_structure(path, residue_numbering=numbering)
    except Exception:  # noqa: BLE001 -- a file that cannot be read cannot be vouched for
      return False
    if getattr(protein, "pdb_residue_index", None) is not None:
      return False
  return True


def pdb_numbers(protein: Any) -> np.ndarray:  # noqa: ANN401
  """The residue numbers of ``protein``'s file, whatever ``residue_numbering`` it was read with."""
  numbers = getattr(protein, "pdb_residue_index", None)
  return np.asarray(protein.residue_index if numbers is None else numbers)


def label_numbers(protein: Any) -> np.ndarray:  # noqa: ANN401
  """The numbers that ``(chain, residue)`` labels name: those the file prints.

  A record that is not a ``Protein`` (a partial copy made for one step) has to say whether it was
  renumbered, with a ``pdb_residue_index`` attribute that is ``None`` if it was not. Without it
  ``residue_index`` may hold positions, and a label would select another residue.
  """
  if not isinstance(protein, Protein) and not hasattr(protein, "pdb_residue_index"):
    msg = (
      "a (chain, residue) label was given for a record that does not carry pdb_residue_index, so "
      "residue_index may hold model positions. Copy the field from the source protein (None if "
      "it has none)."
    )
    raise TypeError(msg)
  return pdb_numbers(protein)


def is_structure(value: Any) -> bool:  # noqa: ANN401
  """Whether ``value`` is a parsed structure (or a record of one) and not an array of numbers."""
  return hasattr(value, "residue_index")


def printed_numbers(structure: Any) -> Any:  # noqa: ANN401
  """The array of numbers the file prints, taken from a parsed structure without converting it.

  Raises ``TypeError`` for a partial record that does not say whether it was renumbered, as
  :func:`label_numbers` does.
  """
  if not isinstance(structure, Protein) and not hasattr(structure, "pdb_residue_index"):
    msg = (
      "this record does not carry pdb_residue_index, so residue_index may hold model positions. "
      "Pass the parsed structure, or copy the field from it (None if it has none)."
    )
    raise TypeError(msg)
  numbers = getattr(structure, "pdb_residue_index", None)
  return structure.residue_index if numbers is None else numbers


def check_declared_numbers(residue_numbers: object, caller: str) -> None:
  """For a bare array given to ``caller``: warn unless ``residue_numbers="pdb"`` declares it.

  The values cannot show whether they are the numbers a file prints or model positions, which
  differ for a file with insertion codes.
  """
  if residue_numbers == "pdb":
    return
  if residue_numbers is not None:
    msg = f"residue_numbers must be 'pdb' or None; got {residue_numbers!r}."
    raise ValueError(msg)
  warnings.warn(
    f"{caller} needs the residue numbers printed in the structure file. For a file with "
    "insertion codes, a parsed structure's residue_index holds model positions instead. Pass "
    "the parsed structure, or aminx.io.residue_numbering.pdb_numbers(protein) with "
    "residue_numbers='pdb'.",
    UserWarning,
    stacklevel=3,
  )


def has_residue_labels(tied_positions: Any) -> bool:  # noqa: ANN401
  """Whether ``tied_positions`` names residues by ``(chain, residue)`` pairs."""
  if not isinstance(tied_positions, (list, tuple)):
    return False
  return any(
    isinstance(item, (list, tuple)) and len(item) > 0 and isinstance(item[0], (list, tuple))
    for item in tied_positions
  )


def use_line_reader_or_refuse(path: Path, requested: str | None, error: Exception) -> None:
  """Called when a family's parser fails and its simple line reader would take over.

  That reader tells residues apart by ``(chain, number)`` only, so it cannot honour any
  ``residue_numbering``: an explicit one is refused, the default is warned about.
  """
  if requested is not None:
    msg = (
      f"{path}: residue_numbering={requested!r} cannot be applied, because the structure parser "
      f"failed ({error}) and the fallback reader does not follow the setting."
    )
    raise ValueError(msg) from error
  warnings.warn(
    f"{path}: the structure parser failed ({error}). Falling back to a line reader that merges "
    "residues sharing a chain and number (82 and 82A, or numbering that starts again).",
    UserWarning,
    stacklevel=3,
  )


def warn_line_reader_merges_codes(path: Path) -> None:
  """Warn when the line reader is used on a PDB file that has insertion codes."""
  with path.open(encoding="utf-8", errors="replace") as handle:
    if any(line.startswith("ATOM") and line[26:27].strip() for line in handle):
      warnings.warn(
        f"{path}: with chains selected, residues that differ only by insertion code are merged.",
        UserWarning,
        stacklevel=3,
      )


def _row_positions(
  numbers: np.ndarray,
  chains: np.ndarray,
  codes: list[str] | None,
  atoms: np.ndarray | None,
  numbering: str,
) -> np.ndarray:
  """Positions of one structure's residues. Rows without atoms (padding) keep their number."""
  out = numbers.copy()
  if numbering == "ligandmpnn":
    # The original sees only residues that have a CA.
    present = np.ones(len(numbers), bool) if atoms is None else atoms[:, _CA] > 0
  else:
    present = np.ones(len(numbers), bool) if atoms is None else np.any(atoms > 0, axis=-1)
  for chain in np.unique(chains[present]):
    rows = np.flatnonzero(present & (chains == chain))
    own = numbers[rows]
    if numbering == "ligandmpnn":
      out[rows] = own + np.concatenate([[0], np.cumsum(own[1:] == own[:-1])])
      continue
    distinct = np.unique(own)
    if len(distinct) == len(own):
      continue
    if codes is None:
      msg = (
        "residue_numbering='proteinmpnn' orders residues that share a number by insertion code, "
        "and this structure has repeated numbers but no insertion codes. Use "
        "residue_numbering='pdb_number' or 'ligandmpnn'."
      )
      raise ValueError(msg)
    keys = [(int(numbers[row]), codes[row].strip()) for row in rows]
    slot = {key: index for index, key in enumerate(sorted(set(keys)))}
    rank = {int(number): index for index, number in enumerate(distinct)}
    out[rows] = [number + slot[(number, code)] - rank[number] for number, code in keys]
  return out


def renumber_protein(protein: Any, numbering: str) -> Any:  # noqa: ANN401
  """``protein`` (one structure or a batch) with ``residue_index`` under ``numbering``."""
  if check_residue_numbering(numbering) == "pdb_number":
    return protein
  if getattr(protein, "pdb_residue_index", None) is not None:
    msg = "this protein has been renumbered already"
    raise ValueError(msg)
  numbers = np.asarray(protein.residue_index)
  batched = numbers.ndim == 2
  rows = numbers if batched else numbers[None]
  chains = np.asarray(protein.chain_index).reshape(rows.shape)
  atoms = None if protein.atom_mask is None else np.asarray(protein.atom_mask)
  if atoms is not None:
    atoms = atoms.reshape(*rows.shape, -1)
  codes = protein.insertion_codes
  if codes is None:
    per_row: list[list[str] | None] = [None] * len(rows)
  elif codes and isinstance(codes[0], str):  # one structure, or an inter-mode concatenation
    per_row = [list(codes)]
  else:
    per_row = [None if row is None else list(row) for row in codes]
  positions = np.stack(
    [
      _row_positions(
        rows[i], chains[i], per_row[i], None if atoms is None else atoms[i], numbering,
      )
      for i in range(len(rows))
    ],
  )
  if np.array_equal(positions, rows):
    return protein
  given = {name: getattr(protein, name) for name in Protein.__dataclass_fields__}
  renumbered = (positions if batched else positions[0]).astype(numbers.dtype)
  if isinstance(protein.residue_index, jax.Array):
    renumbered = jnp.asarray(renumbered)
  given["residue_index"] = renumbered
  return NumberedProtein(**given, pdb_residue_index=numbers)
