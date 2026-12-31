"""Parsing module - all parsing handled by proxide.

What these entry points actually support:
- ``parse_structure`` / ``parse_input``: single structure files (PDB, mmCIF).
- ``parse_trajectory``: an AMBER topology (parm7/prmtop) plus selected XTC frames, via
  proxide's ``parse_amber_trajectory``. A trajectory alone has no residue identities, so
  the topology is required.
- ``parse_protein`` / ``parse_mdcath`` / ``parse_mdtraj_h5``: aliases of ``parse_input``
  (single structure file); they do NOT read MD-CATH or MDTraj HDF5 datasets.

Legacy biotite/mdtraj-based parsers have been removed; do not add mdtraj back.
"""

import contextlib
import warnings
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from proxide import OutputSpec
from proxide.core.containers import Protein

from aminx.io.altloc import altloc_resolved_path, check_altloc
from aminx.io.charmm import normalized_charmm_path
from aminx.io.residue_numbering import (
  check_residue_numbering,
  renumber_protein,
  warn_unsorted_codes,
)
from aminx.io.residue_reading import check_residue_reading, finish_protein, reading_resolved_inputs

# How proxide types a modified residue that is chemically a standard one (MSE, selenomethionine).
# proxide >= 0.2.0 defaults to ``"parent_residue"`` (MSE -> MET). The reference LigandMPNN parser
# tokenises MSE as X, and aminx promises token parity with it, so every aminx parse path asks for
# ``"unknown"`` (the unknown residue index). Needs proxide with ``OutputSpec.modified_residue_typing``.
# The original ProteinMPNN differs: it reads a ``HETATM`` ``MSE`` as M. ``residue_reading="proteinmpnn"``
# (:mod:`aminx.io.residue_reading`) gives that reading by rewriting the records before parsing.
MODIFIED_RESIDUE_TYPING = "unknown"


def require_modified_residue_typing_support() -> None:
  """Raise unless the installed proxide can honour ``MODIFIED_RESIDUE_TYPING``.

  proxide 0.2.0 has no ``OutputSpec.modified_residue_typing``, and its ``load_rust`` (the path
  ``create_protein_dataset(parse_kwargs=...)`` ends in) silently drops keywords it does not read.
  Without this check the runner would keep tokenising MSE as M on such a proxide and report nothing.
  """
  if not hasattr(OutputSpec(), "modified_residue_typing"):
    msg = (
      "the installed proxide has no OutputSpec.modified_residue_typing, so selenomethionine "
      f"(MSE) cannot be tokenised as X for parity with the reference parser (requested "
      f"{MODIFIED_RESIDUE_TYPING!r}); install a proxide that provides it (> 0.2.0)"
    )
    raise RuntimeError(msg)


def _output_spec(k_neighbors: int, kwargs: dict[str, Any]) -> OutputSpec:
  """Build the aminx OutputSpec: RBF on, Atom37-compatible, optional physics/solvent flags."""
  require_modified_residue_typing_support()
  compute_physics = kwargs.get("compute_physics", False)
  compute_vdw = kwargs.get("compute_vdw", compute_physics)
  compute_estat = kwargs.get("compute_electrostatics", compute_physics)

  spec_args = {
    "compute_rbf": True,
    "rbf_num_neighbors": k_neighbors,
    "compute_vdw": compute_vdw,
    "compute_electrostatics": compute_estat,
    "parameterize_md": compute_vdw or compute_estat,
    "modified_residue_typing": MODIFIED_RESIDUE_TYPING,
  }
  for key in ("remove_solvent", "add_hydrogens", "force_field"):
    if key in kwargs:
      spec_args[key] = kwargs[key]
  return OutputSpec(**spec_args)


def parse_structure(
  file_path: str | Path,
  k_neighbors: int = 48,
  *,
  altloc: str | None = None,
  residue_reading: str | None = None,
  residue_numbering: str | None = None,
  **kwargs: Any,  # noqa: ANN401
) -> Protein:
  """Parse structure using proxide with customized OutputSpec.

  This wrapper enables RBF compilation and ensures Atom37-compatible
  Atom ordering.

  ``altloc`` picks among an atom's alternate locations: ``"first"`` (the run specification's
  default, the reference ProteinMPNN rule), ``"occupancy"``, ``"all"`` or ``"last"``;
  :mod:`aminx.io.altloc` states each rule. ``None``, the default, leaves the choice to proxide
  (highest occupancy) and the file untouched. Any other value raises ``ValueError``.

  ``residue_reading="proteinmpnn"`` reads a PDB file as the original ProteinMPNN does
  (:mod:`aminx.io.residue_reading`); ``None``, the default, keeps every residue.

  ``residue_numbering`` sets the position each residue gets in ``residue_index``
  (:mod:`aminx.io.residue_numbering`). ``None``, the default, is the original ProteinMPNN's rule;
  pass ``"ligandmpnn"`` for that family, or ``"pdb_number"`` for the numbers the file prints.
  """
  if altloc is not None:
    check_altloc(altloc)
  numbering = check_residue_numbering(
    "proteinmpnn" if residue_numbering is None else residue_numbering,
  )
  spec = _output_spec(k_neighbors, kwargs)

  # Prefer legacy rust module when present, then proxide's current backend path,
  # then older top-level parsing export.
  _parse_structure = None
  with contextlib.suppress(ModuleNotFoundError, ImportError):
    from proxide.io.parsing.rust import parse_structure as _parse_structure  # noqa: PLC0415

  if _parse_structure is None:
    with contextlib.suppress(ModuleNotFoundError, ImportError):
      from proxide.io.parsing.backend import parse_structure as _parse_structure  # noqa: PLC0415

  if _parse_structure is None:
    try:
      from proxide.io.parsing import parse_structure as _parse_structure  # noqa: PLC0415
    except (ModuleNotFoundError, ImportError) as exc:
      msg = (
        "No proxide parsing backend available. Install proxide with parsing support "
        "or provide a runtime that includes either proxide.io.parsing.backend "
        "(preferred) or proxide.io.parsing.rust."
      )
      raise ModuleNotFoundError(msg) from exc

  reading = "unknown" if residue_reading is None else check_residue_reading(residue_reading)
  sources: dict[str, str] = {}
  with (
    reading_resolved_inputs([file_path], None, reading, sources) as (read, _),
    # The original does not normalise CHARMM names, so that reading does not either.
    (
      normalized_charmm_path(file_path)
      if reading == "unknown"
      else contextlib.nullcontext((Path(read[0]), False))
    ) as (normalized_path, was_normalized),
    (
      altloc_resolved_path(normalized_path, altloc)
      if altloc is not None
      else contextlib.nullcontext((normalized_path, False))
    ) as (resolved_path, was_resolved),
  ):
    # Alternates are already resolved above; proxide's own pass must not choose differently.
    backend = {} if altloc is None else {"altloc": "occupancy" if altloc == "occupancy" else "all"}
    protein = _parse_structure(resolved_path, spec=spec, **backend)
  if was_normalized or was_resolved:
    sources[str(resolved_path)] = str(file_path)
  if reading != "unknown" or sources:
    protein = finish_protein(protein, reading, sources)
  warn_unsorted_codes(file_path, numbering)
  return renumber_protein(protein, numbering)


def parse_trajectory(
  topology: str | Path,
  trajectory: str | Path | None = None,
  frames: Sequence[int] | None = None,
  k_neighbors: int = 48,
  **kwargs: Any,  # noqa: ANN401
) -> Iterator[Protein]:
  """Load selected frames of an MD trajectory, with residue identities from its topology.

  Args:
    topology: AMBER ``.parm7``/``.prmtop`` file (atom names, residues, chains).
    trajectory: ``.xtc`` trajectory whose atom count matches the topology. Omitting it
      is the deprecated single-path form: ``topology`` is then parsed as an ordinary
      structure file exactly as :func:`parse_input` does (what this function did when it
      was an alias of ``parse_input``), with a ``DeprecationWarning``.
    frames: Frame indices to load (negative counts from the end). ``None`` loads frame 0
      only; loading a whole trajectory must be requested explicitly.
    k_neighbors: Neighbours for the RBF features, as in :func:`parse_structure`.
    **kwargs: The same physics/solvent flags :func:`parse_structure` accepts.

  Yields:
    One ``Protein`` per requested frame, in the order given (the same iterator shape as
    :func:`parse_input`). Each frame is parsed on its own, so its features belong to it.
    Water and ions are excluded; AMBER variants (``HIE``, ``CYX``, ...) map to their
    parent amino acids; chains follow the topology's molecules (disulfides excluded).

  Raises:
    ImportError: If the installed proxide predates ``parse_amber_trajectory``.
  """
  if trajectory is None:
    if frames is not None:
      msg = "parse_trajectory: `frames` requires a `trajectory`"
      raise TypeError(msg)
    warnings.warn(
      "parse_trajectory(path) is deprecated: it parses a single structure file, exactly like "
      "parse_input(path). Call parse_input for structures, or "
      "parse_trajectory(topology, trajectory, frames=...) for MD trajectories.",
      DeprecationWarning,
      stacklevel=2,
    )
    return parse_input(topology, k_neighbors=k_neighbors, **kwargs)

  # Resolved eagerly so a too-old proxide fails at the call, not at first iteration.
  try:
    from proxide.io.parsing.backend import parse_amber_trajectory  # noqa: PLC0415
  except ImportError as exc:
    import proxide  # noqa: PLC0415

    # proxide's version string is not bumped between builds, so name the capability,
    # not a version number.
    msg = (
      "aminx.io.parsing.parse_trajectory needs proxide.io.parsing.backend."
      f"parse_amber_trajectory, which the installed proxide ({proxide.__file__}) lacks. "
      "Install a proxide build that includes the AMBER parm7 reader "
      "(proxide branch feat/parm7-amber-trajectory)."
    )
    raise ImportError(msg) from exc

  spec = _output_spec(k_neighbors, kwargs)
  selected = [0] if frames is None else [int(f) for f in frames]
  return iter(parse_amber_trajectory(topology, trajectory, frames=selected, spec=spec))


def parse_input(file_path: str | Path, **kwargs: Any) -> Iterator[Protein]:  # noqa: ANN401
  """Unified entry point that defaults to our configured parse_structure."""
  # For now, just route to parse_structure which returns a single Protein
  # The original parse_input yielded generator, so to maintain compat
  # we yield
  yield parse_structure(file_path, **kwargs)


# Aliases for specific formats
parse_protein = parse_input
parse_mdcath = parse_input
parse_mdtraj_h5 = parse_input

__all__ = [
  "parse_input",
  "parse_mdcath",
  "parse_mdtraj_h5",
  "parse_protein",
  "parse_structure",
  "parse_trajectory",
]
