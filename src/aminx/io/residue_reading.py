"""Which records of a structure file become residues, and which residues count.

Two readings, chosen by ``residue_reading``:

``"unknown"`` (default)
  Every residue the parser finds is kept, HETATM ones included. A modified residue such as
  ``MSE`` or ``SEP`` is read as ``X``.

``"proteinmpnn"``
  As ``parse_PDB_biounits`` and ``tied_featurize`` in the original ProteinMPNN
  (``protein_mpnn_utils.py``) read a PDB file:

  1. a ``HETATM`` record of ``MSE`` is turned into an ``ATOM`` record of ``MET`` (read as ``M``);
  2. every record that then does not start with ``ATOM`` is skipped: all other ``HETATM``
     records, and also ``MODEL``, ``ENDMDL``, ``TER`` and ``CONECT``;
  3. a residue name outside the twenty standard ones is read as ``X`` (``HSD``, ``CYX``, ``SEC``,
     and ``MSE`` on an ``ATOM`` record), and CHARMM names are not normalised;
  4. a residue missing any of ``N``, ``CA``, ``C`` or ``O`` is masked.

  The original also keeps the first position of each atom: that is ``altloc="first"``, a separate
  setting. Matching the original needs both. What still differs: the original adds a masked ``X``
  row for every gap in the numbering and puts the designed chains first. The positions of residues
  with insertion codes are another setting, ``residue_numbering``
  (:mod:`aminx.io.residue_numbering`), whose default already follows the original.

  Only PDB text can be read this way (the original reads nothing else). The rules are those of
  the full-backbone model. Its CA-only model reads and masks on ``CA`` alone, so the run
  specification refuses this reading with a CA-only checkpoint. ``parse_structure`` cannot know
  the checkpoint; do not use this reading to prepare CA-only input.
"""

from __future__ import annotations

import dataclasses
import io
import tempfile
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, get_args

import numpy as np

from aminx.io.residue_numbering import renumber_protein

if TYPE_CHECKING:
  from collections.abc import Iterator

ResidueReading = Literal["unknown", "proteinmpnn"]
RESIDUE_READINGS: Final[tuple[str, ...]] = get_args(ResidueReading)

_STANDARD: Final[frozenset[str]] = frozenset(
  {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
  },
)
_PDB_SUFFIXES: Final[frozenset[str]] = frozenset({".pdb", ".ent", ".brk", ".pqr", ""})
_BACKBONE_ATOM37: Final[tuple[int, ...]] = (0, 1, 2, 4)  # N, CA, C, O


def check_residue_reading(reading: object) -> ResidueReading:
  """``reading`` itself, or ``ValueError`` when it is not a known reading."""
  if reading not in RESIDUE_READINGS:
    msg = f"residue_reading must be one of {', '.join(RESIDUE_READINGS)}; got {reading!r}."
    raise ValueError(msg)
  return reading  # type: ignore[return-value]


def rewrite_pdb_text(text: str) -> str:
  """The records the original ProteinMPNN reads from ``text``, as PDB text."""
  kept = []
  for raw in text.split("\n"):
    line = raw.rstrip()
    if line[:6] == "HETATM" and line[17:20] == "MSE":
      line = line.replace("HETATM", "ATOM  ").replace("MSE", "MET")
    if line[:4] != "ATOM":
      continue
    if line[17:20] not in _STANDARD:
      line = f"{line[:17]}UNK{line[20:]}"
    kept.append(line)
  return "\n".join(kept) + "\n"


def _refuse_cif(text: str, source: str) -> None:
  if "_atom_site." in text:
    msg = f"residue_reading='proteinmpnn' reads PDB text only; {source} is mmCIF."
    raise ValueError(msg)


def _rewritten_file(path: Path, directory: str, slot: int) -> Path:
  if not path.is_file() or path.suffix.lower() not in _PDB_SUFFIXES:
    msg = f"residue_reading='proteinmpnn' needs a local PDB file; got {str(path)!r}."
    raise ValueError(msg)
  text = path.read_text(encoding="utf-8", errors="surrogateescape")
  _refuse_cif(text, str(path))
  folder = Path(directory) / str(slot)
  folder.mkdir(parents=True, exist_ok=True)
  target = folder / path.name
  target.write_text(rewrite_pdb_text(text), encoding="utf-8", errors="surrogateescape")
  return target


def _rewritten_stream(stream: Any) -> io.StringIO | io.BytesIO:  # noqa: ANN401
  content = stream.read()
  is_bytes = isinstance(content, bytes)
  text = content.decode("utf-8", "surrogateescape") if is_bytes else content
  _refuse_cif(text, "an input stream")
  rewritten = rewrite_pdb_text(text)
  if is_bytes:
    return io.BytesIO(rewritten.encode("utf-8", "surrogateescape"))
  return io.StringIO(rewritten)


@contextmanager
def reading_resolved_inputs(
  inputs: Any,  # noqa: ANN401
  chain_id: Any,  # noqa: ANN401
  reading: str,
  sources: dict[str, str] | None = None,
) -> Iterator[tuple[Any, Any]]:
  """``(inputs, chain_id)`` with the reading applied to the text of every input.

  ``"unknown"`` passes both through unchanged. ``sources`` collects temporary path to given path.
  """
  if check_residue_reading(reading) == "unknown":
    yield inputs, chain_id
    return
  single = isinstance(inputs, (str, Path)) or hasattr(inputs, "read")
  items = [inputs] if single else list(inputs)
  with tempfile.TemporaryDirectory(prefix="aminx_reading_") as directory:
    out: list[Any] = []
    for slot, item in enumerate(items):
      if hasattr(item, "read"):
        out.append(_rewritten_stream(item))
        continue
      target = str(_rewritten_file(Path(item), directory, slot))
      if sources is not None:
        sources[target] = str(item)
      if isinstance(chain_id, dict) and str(item) in chain_id:
        chain_id = {**chain_id, target: chain_id[str(item)]}
      out.append(target)
    yield out, chain_id


def original_path(path: str, sources: dict[str, str]) -> str:
  """The path the caller gave for ``path``, through every temporary copy of it."""
  while path in sources:
    path = sources[path]
  return path


def _finish_protein(protein: Any, reading: str, sources: dict[str, str]) -> Any:  # noqa: ANN401
  changes: dict[str, Any] = {}
  source = getattr(protein, "source", None)
  if source is not None and str(source) in sources:
    changes["source"] = original_path(str(source), sources)
  if reading != "unknown":
    mask = np.asarray(protein.mask)
    atoms = None if protein.atom_mask is None else np.asarray(protein.atom_mask)
    if atoms is None or atoms.shape[:-1] != mask.shape or atoms.shape[-1] != 37:
      msg = "residue_reading='proteinmpnn' needs an atom37 atom_mask to find incomplete backbones."
      raise ValueError(msg)
    complete = np.all(atoms[..., list(_BACKBONE_ATOM37)] > 0, axis=-1)
    changes["mask"] = (mask * complete).astype(mask.dtype)
  return dataclasses.replace(protein, **changes) if changes else protein


def finish_protein(protein: Any, reading: str, sources: dict[str, str]) -> Any:  # noqa: ANN401
  """``protein`` with its given path as ``source`` and, under ``"proteinmpnn"``, its mask."""
  return _finish_protein(protein, check_residue_reading(reading), sources)


def finish_dataset(
  dataset: Any,  # noqa: ANN401
  reading: str,
  sources: dict[str, str],
  numbering: str,
) -> Any:  # noqa: ANN401
  """:func:`finish_protein` and the numbering rule over every batch of a protein dataset."""
  if reading == "unknown" and not sources and numbering == "pdb_number":
    return dataset
  finished = dataset.map(
    lambda protein: renumber_protein(finish_protein(protein, reading, sources), numbering),
  )
  skipped: Sequence[dict[str, Any]] | None = getattr(dataset, "skipped_frames", None)
  if skipped is not None:
    finished.skipped_frames = [
      {**entry, "source": original_path(str(entry["source"]), sources)} for entry in skipped
    ]
  return finished
