"""FamilyDriver implementation for ThermoMPNN (v1) and ThermoMPNN-D (v2).

Supports ``score:ddg`` across single-checkpoint v1 (``thermo_mpnn_v1_default``)
and 3-member v2 ensembles (``thermo_mpnn_v2_ensemble`` for single-mutant SSM and
``thermo_mpnn_d_ensemble`` for epistatic double-mutant ΔΔG).

Precision: ``dtype="float32"`` is the default. ``dtype="float16"`` is available but NOT
validated. Evidence across the three parity vehicles:
- ``thermo_mpnn_parity`` (PyTorch vs JAX on ``1ubq.pdb``, v1 runs ``0d1a8493``/``b5486e8d``):
  ``v1_f16_max_abs_diff = 0.0278`` (> ``1.5e-2`` band); owner signed off ``thermo_mpnn_parity_v2``
  with ``float16_policy == "reported_not_graded"`` and zero ``[outcomes]`` changes.
- ``thermo_mpnn_driver_f16`` (driver float16 vs float32 on ``1ubq.pdb``, v1 run ``f12f3209``):
  missed the ``1.5e-2`` bar with ``0.048`` max-abs.
- ``thermo_mpnn_driver_f16_v2`` (driver float16 vs float32, run ``18c1d29c``): failed on the
  496-residue held-out ``ho1`` (``1SMD.pdb``) with ``d_ddg`` max-abs ``0.3995`` vs tolerance
  ``0.1499`` while correlation stayed ``>= 0.9997``.

The error was observed to grow with system size: ddg max-abs difference rose from about
0.03-0.05 on a 76-residue structure to about 0.4 on a 496-residue one (three structures;
mechanism not established), so larger systems are less reliable. A follow-up diagnostic
(run 611e5c8c) found the worst error concentrated in a few entries (top 1% of pairs held
~65% of the squared error at 496 residues; rms error rose only ~2.5x), so individual
predictions can be far off even when the average error is small.
Selecting float16 raises ``ValueError`` unless ``allow_float16=True`` is passed
(``ThermoMPNNOptions.allow_float16`` or the ``allow_float16`` argument of
:meth:`ThermoMPNNDriver.score`); a bypassed call still emits a ``UserWarning`` from
:meth:`ThermoMPNNDriver.score`. Use float16 for screening or ranking only. The cause of the
large error has not been identified.
"""

from __future__ import annotations

import json
import logging
import math
import warnings
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int
from xtrax.tiling import AxisSpec

from aminx.families.thermo_mpnn.convert import (
  load_thermo_mpnn_checkpoint,
  load_thermo_mpnn_double_checkpoint,
  load_thermo_mpnn_double_pt,
  load_thermo_mpnn_pt,
)
from aminx.families.thermo_mpnn.model import (
  THERMO_ALPHABET,
  ThermoMPNN,
  ThermoMPNNDouble,
  cast_floating,
)
from aminx.families.thermo_mpnn.pdb_reading import ThermoNetwork, read_thermompnn_pdb
from aminx.host.bucketing import bucket_ladder
from aminx.host.design_options import (
  REFUSED_BY_EVERY_DRIVER,
  DesignSupport,
  numbering_of_parsed_inputs,
  other_family_blocks,
)
from aminx.host.family_driver import (
  FAMILY_DRIVERS,
  FamilyBatch,
  FamilyStages,
  SinkArraySpec,
)
from aminx.io.residue_numbering import (
  pdb_numbers,
  resolve_residue_numbering,
  use_line_reader_or_refuse,
  warn_unsorted_codes,
)
from aminx.run.options import _FLOAT16_REFUSAL, ThermoMPNNOptions
from aminx.utils.aa_convert import training_labels

V2_SINGLE_ENSEMBLE_IDS: tuple[str, str, str] = (
  "thermo_mpnn_v2_ens1",
  "thermo_mpnn_v2_ens2",
  "thermo_mpnn_v2_ens3",
)

V2_DOUBLE_ENSEMBLE_IDS: tuple[str, str, str] = (
  "thermo_mpnn_d_ens1",
  "thermo_mpnn_d_ens2",
  "thermo_mpnn_d_ens3",
)

DEFAULT_CHECKPOINT_ID: str = "thermo_mpnn_v1_default"
# Upstream ThermoMPNN-D disulfide penalty constants (thermompnn/ssm_utils.py:471, :477).
DISULFIDE_SG_CUTOFF_ANGSTROM: float = 3.0
DISULFIDE_PENALTY_KCAL_MOL: float = 2.0
# Atom37 index of cysteine sulfur SG (proxide.chem.residues.atom_order["SG"]).
_ATOM37_SG_INDEX: int = 10
_VALID_SCORE_MODES: frozenset[str] = frozenset(
  {"score:ddg", "score:ddg_double", "single", "double"},
)
_VALID_DTYPES: frozenset[str] = frozenset({"float32", "float16"})
_FLOAT16_WARNING: str = (
  "float16 is not validated for ThermoMPNN: the precision-based parity gate "
  "(scripts/parity/thermo_mpnn_driver_f16_v2.bth.toml, run 18c1d29c) failed on the "
  "496-residue held-out structure ho1 (1SMD.pdb, d_ddg max-abs 0.3995 vs tolerance 0.1499; "
  "correlation >= 0.9997). The error was observed to grow with system size: max-abs difference "
  "rose from 0.0278 on 76-residue 1ubq.pdb (thermo_mpnn_parity v1 runs 0d1a8493/b5486e8d) and "
  "0.048 on 76-residue 1ubq.pdb (thermo_mpnn_driver_f16 v1 run f12f3209) to 0.3995 on "
  "496-residue ho1 (three structures; mechanism not established), so larger systems are less "
  "reliable. A follow-up diagnostic (run 611e5c8c) found the worst error concentrated in a few "
  "entries (the top 1% of pairs held ~65% of the squared error at 496 residues, while the rms "
  "error rose only ~2.5x, 0.005 to 0.012), so individual predictions can be far off even when "
  "the average error is small. Use float16 for screening or ranking only."
)

log = logging.getLogger(__name__)

_AA3_TO_1: dict[str, str] = {
  "ALA": "A",
  "CYS": "C",
  "ASP": "D",
  "GLU": "E",
  "PHE": "F",
  "GLY": "G",
  "HIS": "H",
  "ILE": "I",
  "LYS": "K",
  "LEU": "L",
  "MET": "M",
  "ASN": "N",
  "PRO": "P",
  "GLN": "Q",
  "ARG": "R",
  "SER": "S",
  "THR": "T",
  "VAL": "V",
  "TRP": "W",
  "TYR": "Y",
}


def _options_for(spec: Any) -> ThermoMPNNOptions:  # noqa: ANN401
  """Return ``spec.thermompnn`` or the family defaults."""
  return getattr(spec, "thermompnn", None) or ThermoMPNNOptions()


def _resolve_checkpoint_id(spec: Any, opts: ThermoMPNNOptions) -> str:  # noqa: ANN401
  """Resolve the checkpoint id: explicit option, then ``spec.checkpoint_id``, then the default."""
  if opts.checkpoint_id:
    return str(opts.checkpoint_id)
  spec_id = getattr(spec, "checkpoint_id", None)
  if spec_id:
    return str(spec_id)
  return DEFAULT_CHECKPOINT_ID


def _is_double_checkpoint(checkpoint_id: str) -> bool:
  """Return True when ``checkpoint_id`` names a ThermoMPNN-D (double-mutant) checkpoint."""
  return (
    checkpoint_id in V2_DOUBLE_ENSEMBLE_IDS or "_d_" in checkpoint_id or "double" in checkpoint_id
  )


_ASK_FOR_ID: str = (
  "Set checkpoint_id (thermo_mpnn_v1_default, thermo_mpnn_v2_ensemble or thermo_mpnn_d_ensemble)."
)


def _network(checkpoint_id: str) -> ThermoNetwork:
  """Which original reads the inputs of ``checkpoint_id``: ThermoMPNN or ThermoMPNN-D.

  Names are taken as the loader takes them. A name that says neither raises ``ValueError``.
  """
  name = checkpoint_id.lower()
  if _is_double_checkpoint(name):
    return "d"
  if "v1" in name or "default" in name:
    return "v1"
  if "v2" in name:
    return "d"
  msg = (
    f"checkpoint_id {checkpoint_id!r} does not say whether the weights are ThermoMPNN or "
    f"ThermoMPNN-D, which read a structure differently. {_ASK_FOR_ID}"
  )
  raise ValueError(msg)


def _network_of_weights(model: object) -> ThermoNetwork | None:
  """Which network ``model`` is, or ``None`` when its layers do not say.

  ThermoMPNN's light attention has kernel 9 and its decoder order ignores the chain mask;
  ThermoMPNN-D's v2 single-mutant network has kernel 1 and applies it.
  """
  member = model.models[0] if isinstance(model, ThermoMPNNEnsemble) else model
  if isinstance(member, ThermoMPNNDouble):
    return "d"
  if not isinstance(member, ThermoMPNN):
    return None
  shape = (member.light_attention.kernel_size, member.apply_chain_mask_to_order)
  return {(9, False): "v1", (1, True): "d"}.get(shape)


def _pair_positions(ca: np.ndarray, ca_float64: np.ndarray | None) -> np.ndarray:
  """The CA positions pairs are chosen from, in float64.

  ``ca_float64`` is taken only while it is the same positions as ``ca``, the CA of the scored
  coordinates: a caller that moved or replaced the coordinates of a prepared structure gets pairs
  of the coordinates it scores.
  """
  if ca_float64 is not None:
    exact = np.asarray(ca_float64, dtype=np.float64)
    if exact.shape == ca.shape and np.array_equal(
      exact.astype(np.float32).astype(ca.dtype), ca, equal_nan=True,
    ):
      return exact
  return np.asarray(ca, dtype=np.float64)


def _warn_other_network(checkpoint_id: str, model: object, local_path: str | Path) -> None:
  """Warn when ``checkpoint_id`` names v1 for another network's weights, or the reverse."""
  found = _network_of_weights(model)
  try:
    named = _network(checkpoint_id)
  except ValueError:
    return
  if found is None or found == named:
    return
  if found == "v1":
    recognized = "ThermoMPNN v1"
  elif isinstance(model, ThermoMPNNDouble):
    recognized = "ThermoMPNN-D"
  else:
    recognized = "ThermoMPNN v2 (single-mutant)"
  warnings.warn(
    f"{local_path}: checkpoint_id {checkpoint_id!r} is ignored for these weights, which are "
    f"{recognized}.",
    UserWarning,
    stacklevel=3,
  )


def _prepare_original(
  path: Path,
  network: ThermoNetwork,
  chains: tuple[str, ...] | None,
  numbering: str,
) -> dict[str, Any]:
  """Feature arrays of a PDB file read as the original of ``network`` reads it."""
  read = read_thermompnn_pdb(path, network, chains)
  warn_unsorted_codes(path, numbering)
  positions = read.numbers.copy()
  for chain in range(len(read.chain_ids)):
    rows = np.flatnonzero(read.chain_index == chain)
    own = read.numbers[rows]
    # A position per row, as the originals count them (residue_numbering "proteinmpnn").
    if numbering == "proteinmpnn":
      positions[rows] = own[0] + np.arange(rows.size)
    elif numbering == "ligandmpnn":
      positions[rows] = own + np.concatenate([[0], np.cumsum(own[1:] == own[:-1])])
  mask = np.all(np.isfinite(read.coords), axis=(-1, -2)).astype(np.float32)
  unknown = read.sequence == THERMO_ALPHABET.index("X")
  return {
    "coords": read.coords,
    "mask": mask,
    "residue_index": positions.astype(np.int32),
    "chain_index": read.chain_index,
    "sequence": read.sequence,
    "sg_coords": read.sg_coords,
    "ca_float64": read.ca_float64,
    "chain_ids": read.chain_ids,
    "structure_id": path.stem,
    "length": int(read.sequence.size),
    # ThermoMPNN lists no mutation for an unknown residue; ThermoMPNN-D scores every row.
    "no_value": unknown if network == "v1" else np.zeros_like(unknown),
    # ThermoMPNN-D cannot name a pair with an unknown residue.
    "no_pair_value": unknown,
    # The originals choose residue pairs by CA distance, whether or not the residue is masked.
    "pair_candidates": np.all(np.isfinite(read.coords[:, 1]), axis=-1),
  }


def _selenomethionine_as_methionine(path: Path, prot: Any, sequence: np.ndarray) -> np.ndarray:  # noqa: ANN401
  """``sequence`` with the residues the file names MSE read as MET, as the originals read them.

  The parser types them unknown. Where it does not give a name per row, warn instead.
  """
  names = getattr(prot, "residue_names", None)
  if names is not None and len(names) == sequence.size:
    return np.where(np.asarray(names) == "MSE", THERMO_ALPHABET.index("M"), sequence).astype(
      np.int32,
    )
  if path.is_file() and b"MSE" in path.read_bytes():
    warnings.warn(
      f"{path}: the file mentions MSE and the parser gave no residue names, so selenomethionine "
      "may be read as unknown; the original ThermoMPNN reads it as MET.",
      UserWarning,
      stacklevel=3,
    )
  return sequence


def _warn_dropped_selenomethionine(path: Path) -> None:
  """Warn that the fallback line reader, which reads ``ATOM`` only, drops HETATM MSE."""
  with path.open("r", encoding="utf-8", errors="replace") as handle:
    dropped = {
      line[21:27].strip()
      for line in handle
      if line.startswith("HETATM") and line[17:20] == "MSE"
    }
  if dropped:
    warnings.warn(
      f"{path}: the fallback reader leaves out {len(dropped)} HETATM MSE residue(s), which the "
      f"original ThermoMPNN reads as MET: {', '.join(sorted(dropped))}",
      UserWarning,
      stacklevel=3,
    )


def _calc_dtype(name: str) -> Any:  # noqa: ANN401
  """Map an options dtype name to the JAX compute dtype."""
  return jnp.float16 if name == "float16" else jnp.float32


def _normalize_chains(chains: Sequence[str] | None) -> tuple[str, ...] | None:
  """Normalize optional chain list to a tuple of stripped chain IDs."""
  if chains is None:
    return None
  if isinstance(chains, (str, bytes)) or not isinstance(chains, Sequence):
    msg = (
      "chains must be a sequence of chain ID strings (e.g. ('A',)) or None, "
      f"got {type(chains).__name__}"
    )
    raise TypeError(msg)
  out: list[str] = []
  for item in chains:
    if not isinstance(item, str):
      msg = f"chains entries must be str, got {type(item).__name__}"
      raise TypeError(msg)
    stripped = item.strip()
    if not stripped:
      msg = "chains entries must be non-empty chain IDs"
      raise ValueError(msg)
    out.append(stripped)
  return tuple(out)


def _resolve_per_residue_chain_ids(
  chain_ids: Sequence[str],
  chain_index: np.ndarray,
) -> tuple[str, ...]:
  """Map either per-residue or per-chain ``chain_ids`` to one chain string per residue."""
  c_idx = np.asarray(chain_index, dtype=np.int32).reshape(-1)
  if len(chain_ids) == c_idx.shape[0]:
    return tuple(str(c) for c in chain_ids)
  resolved: list[str] = []
  for ci in c_idx:
    idx = int(ci)
    if idx < 0 or idx >= len(chain_ids):
      msg = f"chain_index {idx} out of range for chain_ids of length {len(chain_ids)}"
      raise ValueError(msg)
    resolved.append(str(chain_ids[idx]))
  return tuple(resolved)


def _select_chain_indices(
  per_res_chains: Sequence[str],
  chains: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
  """Return ``(keep_indices, new_chain_index, kept_chain_ids)`` for requested ``chains``.

  Matches upstream ``ssm_utils.get_chains`` + ``custom_parse_PDB``: validates that every
  requested chain exists in the structure and concatenates chains in requested order.
  """
  requested = list(dict.fromkeys(str(c).strip() for c in chains))
  available = list(dict.fromkeys(per_res_chains))
  for ch in requested:
    if ch not in available:
      msg = f"Chain {ch!r} not found in structure with chains {available}"
      raise ValueError(msg)
  keep_idx: list[int] = []
  new_ci: list[int] = []
  for ci_out, ch in enumerate(requested):
    for pos, res_ch in enumerate(per_res_chains):
      if res_ch == ch:
        keep_idx.append(pos)
        new_ci.append(ci_out)
  return (
    np.asarray(keep_idx, dtype=np.int64),
    np.asarray(new_ci, dtype=np.int32),
    tuple(requested),
  )


def _detect_disulfide_mask(sg_coords: np.ndarray, mask: np.ndarray) -> np.ndarray:
  """Detect disulfide-engaged residues by SG-SG distance ``0 < d < 3.0`` Å.

  Mirrors upstream ``ThermoMPNN-D/thermompnn/ssm_utils.py:disulfide_penalty`` (:469-476):
  pairwise Euclidean distance over SG atoms with non-finite entries ignored (replaced by
  10000 Å), flagging any residue that has a partner strictly within ``(0.0, 3.0)`` Å.
  """
  sg = np.asarray(sg_coords, dtype=np.float64)
  if sg.ndim != 2 or sg.shape[1] != 3:
    msg = f"sg_coords must have shape (L, 3), got {sg.shape}"
    raise ValueError(msg)
  valid_res = np.asarray(mask, dtype=np.float64).reshape(-1) > 0.0
  if valid_res.shape[0] != sg.shape[0]:
    msg = f"sg_coords length {sg.shape[0]} does not match mask length {valid_res.shape[0]}"
    raise ValueError(msg)
  has_sg = valid_res & np.all(np.isfinite(sg), axis=-1)
  engaged = np.zeros((sg.shape[0],), dtype=bool)
  idx = np.flatnonzero(has_sg)
  if idx.size < 2:
    return engaged
  pts = sg[idx]
  diff = pts[:, None, :] - pts[None, :, :]
  dist = np.sqrt(np.sum(diff * diff, axis=-1))
  hits = (dist > 0.0) & (dist < DISULFIDE_SG_CUTOFF_ANGSTROM)
  engaged[idx] = np.any(hits, axis=-1)
  return engaged


def _apply_disulfide_penalty_single(
  ddg: jax.Array,
  sequence: jax.Array,
  disulfide_mask: np.ndarray,
) -> jax.Array:
  """Add ``+2.0`` kcal/mol to non-wild-type single mutations at disulfide-engaged sites."""
  if not np.any(disulfide_mask):
    return ddg
  ss = jnp.asarray(disulfide_mask, dtype=jnp.bool_)[:, None]
  aa_idx = jnp.arange(ddg.shape[-1], dtype=jnp.int32)[None, :]
  is_mut = aa_idx != jnp.asarray(sequence, dtype=jnp.int32)[:, None]
  penalty = jnp.asarray(DISULFIDE_PENALTY_KCAL_MOL, dtype=ddg.dtype)
  zero = jnp.asarray(0.0, dtype=ddg.dtype)
  return ddg + jnp.where(ss & is_mut, penalty, zero)


def _apply_disulfide_penalty_double(
  ddg_double: jax.Array,
  pair_indices: jax.Array,
  sequence: jax.Array,
  disulfide_mask: np.ndarray,
) -> jax.Array:
  """Add ``+2.0`` kcal/mol once to double mutations breaking a disulfide at either position.

  Matches upstream ``ssm_utils.py:499-503``: logical OR across ``pos1`` and ``pos2``
  (mutating both cysteines of a disulfide adds ``+2.0`` once, not ``+4.0``).
  """
  if int(pair_indices.shape[0]) == 0 or not np.any(disulfide_mask):
    return ddg_double
  ss = jnp.asarray(disulfide_mask, dtype=jnp.bool_)
  seq_i32 = jnp.asarray(sequence, dtype=jnp.int32)
  p1 = pair_indices[:, 0]
  p2 = pair_indices[:, 1]
  aa_idx = jnp.arange(ddg_double.shape[-1], dtype=jnp.int32)
  m1 = ss[p1][:, None, None] & (aa_idx[None, :, None] != seq_i32[p1][:, None, None])
  m2 = ss[p2][:, None, None] & (aa_idx[None, None, :] != seq_i32[p2][:, None, None])
  penalty = jnp.asarray(DISULFIDE_PENALTY_KCAL_MOL, dtype=ddg_double.dtype)
  zero = jnp.asarray(0.0, dtype=ddg_double.dtype)
  return ddg_double + jnp.where(m1 | m2, penalty, zero)


def _apply_threshold(arr: jax.Array, threshold: float | None) -> jax.Array:
  """Mask entries strictly above ``threshold`` (``ddg > threshold``) to ``NaN``."""
  if threshold is None:
    return arr
  cutoff = jnp.asarray(threshold, dtype=arr.dtype)
  return jnp.where(arr <= cutoff, arr, jnp.asarray(jnp.nan, dtype=arr.dtype))


def _blank_rows(ddg: jax.Array, rows: np.ndarray | None) -> jax.Array:
  """``NaN`` for the rows of ``ddg`` marked in ``rows``."""
  if rows is None or not np.any(rows):
    return ddg
  return jnp.where(jnp.asarray(rows, dtype=jnp.bool_)[:, None], jnp.nan, ddg)


def _blank_pairs(
  ddg_double: jax.Array,
  pair_indices: jax.Array,
  row_marks: Sequence[np.ndarray | None],
) -> jax.Array:
  """``NaN`` for the pairs of ``ddg_double`` with a residue marked in any of ``row_marks``."""
  marks = [np.asarray(rows, dtype=bool) for rows in row_marks if rows is not None]
  if not marks:
    return ddg_double
  blank = jnp.asarray(np.logical_or.reduce(marks))
  pairs = blank[pair_indices[:, 0]] | blank[pair_indices[:, 1]]
  return jnp.where(pairs[:, None, None], jnp.nan, ddg_double)


def _ensure_dtype(model: eqx.Module, dtype: Any) -> eqx.Module:  # noqa: ANN401
  """Return ``model`` with floating leaves in ``dtype``, skipping the cast when already there."""
  target = jnp.dtype(dtype)
  floats = [
    leaf
    for leaf in jax.tree.leaves(model)
    if eqx.is_array(leaf) and jnp.issubdtype(leaf.dtype, jnp.floating)
  ]
  if all(leaf.dtype == target for leaf in floats):
    return model
  return cast_floating(model, target)


class ThermoMPNNEnsemble(eqx.Module):
  """Equinox module wrapper around a tuple of ThermoMPNN or ThermoMPNNDouble ensemble members."""

  models: tuple[ThermoMPNN | ThermoMPNNDouble, ...]

  def __init__(self, models: Sequence[ThermoMPNN | ThermoMPNNDouble]) -> None:
    """Initialize ``ThermoMPNNEnsemble`` with ``models``."""
    self.models = tuple(models)


@eqx.filter_jit
def _score_single_ddg(
  model: ThermoMPNN,
  coords: Float[Array, "L 4 3"],
  mask: Float[Array, " L"],
  residue_index: Int[Array, " L"],
  chain_index: Int[Array, " L"],
  sequence: Int[Array, " L"],
) -> Float[Array, "L 21"]:
  """Compute single-mutant ΔΔG matrix ``(L, 21)`` for a single ThermoMPNN model.

  Parameters
  ----------
  model : ThermoMPNN
    Single-mutant ThermoMPNN model instance.
  coords : Float[Array, "L 4 3"]
    Backbone ``(N, CA, C, O)`` coordinates.
  mask : Float[Array, " L"]
    Residue validity mask.
  residue_index : Int[Array, " L"]
    Residue index array.
  chain_index : Int[Array, " L"]
    Chain index array.
  sequence : Int[Array, " L"]
    Wild-type integer sequence in MPNN 21-letter alphabet.

  Returns
  -------
  Float[Array, "L 21"]
    Predicted ΔΔG matrix ``(L, 21)`` with wild-type self-mutations zeroed.
  """
  ddg_raw = model(coords, mask, residue_index, chain_index, sequence)
  wt_ddg = jnp.take_along_axis(ddg_raw, sequence[:, None], axis=-1)
  return ddg_raw - wt_ddg


@eqx.filter_jit
def _score_double_ddg(
  model: ThermoMPNNDouble,
  coords: Float[Array, "L 4 3"],
  mask: Float[Array, " L"],
  residue_index: Int[Array, " L"],
  chain_index: Int[Array, " L"],
  sequence: Int[Array, " L"],
  pair_indices: Int[Array, "P 2"],
  *,
  batch_size: int = 10000,
) -> tuple[Float[Array, "L 21"], Float[Array, "P 21 21"], Int[Array, "P 2"]]:
  """Compute single and double-mutant ΔΔG tensors for a ThermoMPNNDouble model.

  Parameters
  ----------
  model : ThermoMPNNDouble
    Double-mutant ThermoMPNN-D model instance.
  coords : Float[Array, "L 4 3"]
    Backbone ``(N, CA, C, O)`` coordinates.
  mask : Float[Array, " L"]
    Residue validity mask.
  residue_index : Int[Array, " L"]
    Residue index array.
  chain_index : Int[Array, " L"]
    Chain index array.
  sequence : Int[Array, " L"]
    Wild-type integer sequence in MPNN 21-letter alphabet.
  pair_indices : Int[Array, "P 2"]
    Residue index pairs ``(P, 2)`` to evaluate.
  batch_size : int, default=10000
    Pair batch chunk size for double-mutant evaluation.

  Returns
  -------
  tuple[Float[Array, "L 21"], Float[Array, "P 21 21"], Int[Array, "P 2"]]
    Tuple ``(ddg_single, ddg_double, pair_indices)``.
  """
  num_l = int(coords.shape[0])
  num_p = int(pair_indices.shape[0])
  aa_range = jnp.arange(21, dtype=jnp.int32)
  pos_i = jnp.repeat(jnp.arange(num_l, dtype=jnp.int32), 21)
  wt_i = jnp.repeat(sequence.astype(jnp.int32), 21)
  mut_i = jnp.tile(aa_range, num_l)
  single_pos = jnp.stack([pos_i, pos_i], axis=-1)
  single_aas = jnp.stack([mut_i, wt_i], axis=-1)
  ddg_single = model(
    coords,
    mask,
    residue_index,
    chain_index,
    sequence,
    single_pos,
    single_aas,
  ).reshape(num_l, 21)
  wt_single = jnp.take_along_axis(ddg_single, sequence[:, None].astype(jnp.int32), axis=-1)
  ddg_single = ddg_single - wt_single

  if num_p == 0:
    return ddg_single, jnp.zeros((0, 21, 21), dtype=ddg_single.dtype), pair_indices

  def _pair_block(pairs: Int[Array, "C 2"]) -> Float[Array, "C 21 21"]:
    """Double-mutant ddG for ``C`` pairs: the (C * 441) mutation grid in one model call."""
    c_len = int(pairs.shape[0])
    p_rep = jnp.repeat(pairs.astype(jnp.int32), 21 * 21, axis=0)
    aa_0 = jnp.tile(jnp.repeat(aa_range, 21), c_len)
    aa_1 = jnp.tile(aa_range, c_len * 21)
    double_aas = jnp.stack([aa_0, aa_1], axis=-1)
    return model(
      coords,
      mask,
      residue_index,
      chain_index,
      sequence,
      p_rep,
      double_aas,
    ).reshape(c_len, 21, 21)

  if batch_size <= 0 or num_p <= batch_size:
    ddg_double = _pair_block(pair_indices)
  else:
    # Chunk the pairs with lax.map (one compiled body, sequential over chunks) instead of a
    # Python loop. Pad the last chunk by repeating the final pair; those rows are sliced off.
    n_chunks = -(-num_p // batch_size)
    padded = jnp.pad(
      pair_indices.astype(jnp.int32),
      ((0, n_chunks * batch_size - num_p), (0, 0)),
      mode="edge",
    )
    chunks = padded.reshape(n_chunks, batch_size, 2)
    ddg_double = jax.lax.map(_pair_block, chunks).reshape(n_chunks * batch_size, 21, 21)[:num_p]

  return ddg_single, ddg_double, pair_indices


def _stack_pair_rows(rows: list[jax.Array], *, fill: float) -> jax.Array:
  """Stack per-item pair outputs, padding the pair axis to the largest count.

  Items in one batch can have different numbers of pairs (one may have P=0). Padded
  ``ddg_double`` rows are NaN and padded ``pair_indices`` rows are -1; consumers must
  check ``pair_indices >= 0``. A single item is returned unchanged.
  """
  if len(rows) == 1:
    return rows[0]
  n_pairs = max(int(row.shape[0]) for row in rows)
  padded = [
    jnp.pad(
      row,
      [(0, n_pairs - int(row.shape[0]))] + [(0, 0)] * (row.ndim - 1),
      constant_values=fill,
    )
    for row in rows
  ]
  return jnp.stack(padded, axis=0)


class _ThermoScoreStages:
  """Per-batch ``score:ddg`` stage callable for :class:`ThermoMPNNDriver`."""

  def __init__(
    self,
    driver: ThermoMPNNDriver,
    model: eqx.Module,
    *,
    double_mutant: bool = False,
    opts: ThermoMPNNOptions | None = None,
  ) -> None:
    """Initialize the ThermoMPNN score stage wrapper.

    Parameters
    ----------
    driver : ThermoMPNNDriver
        Parent ThermoMPNN family driver.
    model : eqx.Module
        Loaded ThermoMPNN model or ensemble.
    double_mutant : bool, default=False
        Whether to compute double-mutant epistatic ddG predictions.
    opts : ThermoMPNNOptions | None, optional
        ThermoMPNN configuration options.

    Returns
    -------
    None
        Initializes stage state.
    """
    self._driver = driver
    self._model = model
    self._double_mutant = double_mutant
    self._opts = opts or ThermoMPNNOptions()

  def __call__(
    self,
    batch: FamilyBatch,
    *,
    chunk_start: int,
    chunk_count: int,
    scalar_dropout: bool,
    dropout_key: jax.Array,
  ) -> Mapping[str, jax.Array]:
    """Execute ``score:ddg`` across a collated :class:`FamilyBatch`.

    Parameters
    ----------
    batch : FamilyBatch
        Collated structure batch.
    chunk_start : int
        Starting index of the current chunk.
    chunk_count : int
        Number of items in the current chunk.
    scalar_dropout : bool
        Whether scalar dropout is enabled.
    dropout_key : jax.Array
        PRNG key for dropout.

    Returns
    -------
    Mapping[str, jax.Array]
        Dictionary of ``ddg`` (and optional ``ddg_double``) arrays.
    """
    del chunk_start, chunk_count, scalar_dropout, dropout_key
    target_dtype = jnp.float16 if self._opts.dtype == "float16" else jnp.float32
    prepared = cast("tuple[Mapping[str, Any], ...]", batch.arrays.get("prepared", ()))
    if not prepared:
      coords = jnp.asarray(batch.arrays["coords"], dtype=target_dtype)
      mask = jnp.asarray(batch.arrays["mask"], dtype=target_dtype)
      res_idx = jnp.asarray(batch.arrays["residue_index"], dtype=jnp.int32)
      chain_idx = jnp.asarray(batch.arrays["chain_index"], dtype=jnp.int32)
      seq = jnp.asarray(batch.arrays["sequence"], dtype=jnp.int32)
      return self._driver.score(
        self._model,
        coords,
        mask,
        res_idx,
        chain_idx,
        seq,
        mode=self._opts.mode,
        double_mutant=self._double_mutant,
        distance_threshold=self._opts.distance_threshold,
        batch_size=self._opts.batch_size,
        dtype=self._opts.dtype,
        ensemble=self._opts.ensemble,
        allow_float16=self._opts.allow_float16,
        chains=self._opts.chains,
        chain_ids=batch.arrays.get("chain_ids"),
        threshold=self._opts.threshold,
        ss_penalty=self._opts.ss_penalty,
        sg_coords=batch.arrays.get("sg_coords"),
        include_distance_limit=self._opts.include_distance_limit,
      )

    ddg_rows: list[jax.Array] = []
    double_rows: list[jax.Array] = []
    pair_rows: list[jax.Array] = []
    for item in prepared:
      res = self._driver.score(
        self._model,
        jnp.asarray(item["coords"], dtype=target_dtype),
        jnp.asarray(item["mask"], dtype=target_dtype),
        jnp.asarray(item["residue_index"], dtype=jnp.int32),
        jnp.asarray(item["chain_index"], dtype=jnp.int32),
        jnp.asarray(item["sequence"], dtype=jnp.int32),
        mode=self._opts.mode,
        double_mutant=self._double_mutant,
        distance_threshold=self._opts.distance_threshold,
        batch_size=self._opts.batch_size,
        dtype=self._opts.dtype,
        ensemble=self._opts.ensemble,
        allow_float16=self._opts.allow_float16,
        chains=self._opts.chains,
        chain_ids=item.get("chain_ids"),
        threshold=self._opts.threshold,
        ss_penalty=self._opts.ss_penalty,
        sg_coords=item.get("sg_coords"),
        no_value=item.get("no_value"),
        no_pair_value=item.get("no_pair_value"),
        pair_candidates=item.get("pair_candidates"),
        ca_float64=item.get("ca_float64"),
        include_distance_limit=self._opts.include_distance_limit,
      )
      ddg_rows.append(res["ddg"])
      if "ddg_double" in res:
        double_rows.append(res["ddg_double"])
        pair_rows.append(res["pair_indices"])
    out: dict[str, jax.Array] = {
      "ddg": ddg_rows[0] if len(ddg_rows) == 1 else jnp.stack(ddg_rows, axis=0),
    }
    if double_rows:
      out["ddg_double"] = _stack_pair_rows(double_rows, fill=float("nan"))
      out["pair_indices"] = _stack_pair_rows(pair_rows, fill=-1)
    return out


class ThermoMPNNDriver:
  """Host ``FamilyDriver`` for ThermoMPNN (v1) and ThermoMPNN-D (v2).

  Attributes
  ----------
  family : str
    Registered family identifier (``"thermompnn"``).
  capabilities : tuple[str, ...]
    Supported capabilities (``("score:ddg",)``).
  """

  name: str = "thermompnn"
  family: str = "thermompnn"
  capabilities: tuple[str, ...] = ("score:ddg",)
  options_type = ThermoMPNNOptions
  mpnn_fallback_purposes: frozenset[str] = frozenset()
  design_support = DesignSupport(
    honoured={
      "thermompnn": ("score:ddg",),
      "residue_numbering": ("score:ddg",),
      "altloc": ("score:ddg",),
    },
    partial={},
    not_relevant={"ligand_ablation": "protein-only model; no ligand atoms are read"},
    refused=(
      *(name for name in REFUSED_BY_EVERY_DRIVER if name != "altloc"),
      "sample_start",
      "num_samples",
      "num_samples_per_pdb",
      "temperature",
      "bias",
      "fixed_positions",
      "fixed_mask",
      "fixed_tokens",
      "omit_aa",
      "omit_aa_per_position",
      "tied_positions",
      "backbone_noise",
      "ligand_conditioning",
      "sequences_to_score",
      *other_family_blocks("thermompnn"),
    ),
  )

  def refused_design_options(self, spec: Any, purpose: str) -> dict[str, str]:  # noqa: ANN401
    """``residue_numbering`` and ``altloc`` only reach inputs that are read from a file."""
    del purpose
    refused = numbering_of_parsed_inputs(spec)
    inputs = getattr(spec, "inputs", ())
    items = [inputs] if isinstance(inputs, (str, Path, Mapping)) else inputs
    if not all(isinstance(item, (str, Path)) for item in items):
      refused["altloc"] = "Arrays hold one position per atom; pass the structure file."
    return refused

  def handles(self, spec: Any, purpose: str) -> bool:  # noqa: ANN401
    """Return True if purpose is supported by ThermoMPNNDriver."""
    del spec
    return purpose in self.capabilities

  def prepare_structure(  # noqa: PLR0915
    self,
    pdb_path: str | Path | Mapping[str, Any],
    *,
    chains: Sequence[str] | None = None,
    residue_numbering: str | None = None,
    altloc: str = "first",
    checkpoint_id: str = DEFAULT_CHECKPOINT_ID,
    reading: str = "original",
    network: ThermoNetwork | None = None,
  ) -> dict[str, Any]:
    """Parse a structure path or feature mapping into ThermoMPNN backbone arrays.

    Parameters
    ----------
    pdb_path : str | Path | Mapping[str, Any]
      Path to a PDB/mmCIF file or pre-parsed dictionary of structure arrays.
    chains : Sequence[str] | None, optional
      Optional chain IDs to restrict loading/scoring to (upstream ``--chains``).
      ``None`` (or empty) follows the checkpoint's original (``ThermoMPNNOptions.chains``) for a
      PDB file and retains all chains otherwise; requesting an absent chain raises
      ``ValueError``.
    residue_numbering : str | None, optional
      The position each residue gets in ``residue_index`` (:mod:`aminx.io.residue_numbering`).
    altloc : str, default="first"
      Which position to read for an atom listed at several alternate locations
      (:mod:`aminx.io.altloc`). ``"first"`` is the original ThermoMPNN's rule. Files only.
    checkpoint_id : str, optional
      The checkpoint that will score the structure; it decides which original's reading of a PDB
      file is followed (:mod:`aminx.families.thermo_mpnn.pdb_reading`).
    reading : str, default="original"
      ``ThermoMPNNOptions.reading``.
    network : {"v1", "d"} | None, optional
      The original to follow, when it is known from the weights themselves; ``None`` takes it
      from ``checkpoint_id``. A direct caller must name the network its weights are.

    Returns
    -------
    dict[str, Any]
      Dictionary with ``coords`` ``(L, 4, 3)``, ``mask`` ``(L,)``,
      ``residue_index`` ``(L,)``, ``chain_index`` ``(L,)``, ``sequence`` ``(L,)``,
      ``sg_coords`` ``(L, 3)`` (NaN where SG is absent), ``chain_ids``,
      ``structure_id``, and ``length``. A PDB file read as the original reads it also gives
      ``no_value``, ``no_pair_value``, ``pair_candidates`` and (a PDB file read as the original
      reads it) ``ca_float64`` for :meth:`score`.
    """
    selected_chains = _normalize_chains(chains)
    numbering = resolve_residue_numbering(residue_numbering, "thermompnn")

    if isinstance(pdb_path, Mapping):
      raw_coords = np.asarray(pdb_path["coords"], dtype=np.float32)
      num_l = int(raw_coords.shape[0])
      seq_arr = np.clip(
        np.asarray(pdb_path.get("sequence", np.zeros((num_l,), dtype=np.int32)), dtype=np.int32),
        0,
        20,
      )
      sg_coords: np.ndarray | None
      if "sg_coords" in pdb_path and pdb_path["sg_coords"] is not None:
        sg_coords = np.asarray(pdb_path["sg_coords"], dtype=np.float32)
      elif raw_coords.ndim == 3 and raw_coords.shape[1] > _ATOM37_SG_INDEX:
        sg_coords = np.full((num_l, 3), np.nan, dtype=np.float32)
        if "atom_mask" in pdb_path and pdb_path["atom_mask"] is not None:
          amask = np.asarray(pdb_path["atom_mask"], dtype=np.float32)
          if amask.ndim == 3:
            amask = amask[0]
          sg_valid = amask[:, _ATOM37_SG_INDEX] > 0.0
        else:
          sg_valid = np.all(np.isfinite(raw_coords[:, _ATOM37_SG_INDEX, :]), axis=-1) & (
            seq_arr == THERMO_ALPHABET.index("C")
          )
        sg_coords[sg_valid] = raw_coords[sg_valid, _ATOM37_SG_INDEX, :]
      else:
        sg_coords = None
      coords_arr = (
        raw_coords[:, (0, 1, 2, 4), :]
        if raw_coords.ndim == 3 and raw_coords.shape[1] == 37
        else raw_coords
      )
      mask_arr = np.asarray(
        pdb_path.get("mask", np.ones((num_l,), dtype=np.float32)),
        dtype=np.float32,
      )
      res_idx = np.asarray(
        pdb_path.get("residue_index", np.arange(num_l, dtype=np.int32)),
        dtype=np.int32,
      )
      chain_idx = np.asarray(
        pdb_path.get("chain_index", np.zeros((num_l,), dtype=np.int32)),
        dtype=np.int32,
      )
      raw_chain_ids = pdb_path.get("chain_ids")
      chain_ids_tuple: tuple[str, ...] | None = (
        tuple(str(c) for c in raw_chain_ids) if raw_chain_ids is not None else None
      )
      if selected_chains:
        if chain_ids_tuple is None:
          msg = (
            "ThermoMPNN chains filtering on a pre-parsed mapping requires 'chain_ids' "
            "to identify residue chains."
          )
          raise ValueError(msg)
        per_res = _resolve_per_residue_chain_ids(chain_ids_tuple, chain_idx)
        keep_idx, chain_idx, chain_ids_tuple = _select_chain_indices(per_res, selected_chains)
        coords_arr = coords_arr[keep_idx]
        mask_arr = mask_arr[keep_idx]
        res_idx = res_idx[keep_idx]
        seq_arr = seq_arr[keep_idx]
        if sg_coords is not None:
          sg_coords = sg_coords[keep_idx]
        num_l = int(coords_arr.shape[0])
      out_dict: dict[str, Any] = {
        "coords": coords_arr,
        "mask": mask_arr,
        "residue_index": res_idx,
        "chain_index": chain_idx,
        "sequence": seq_arr,
        "structure_id": str(pdb_path.get("structure_id", "structure_0")),
        "length": num_l,
      }
      # A row the caller marks absent gets NaN, never a number.
      out_dict["no_value"] = mask_arr <= 0
      if sg_coords is not None:
        out_dict["sg_coords"] = sg_coords
      if chain_ids_tuple is not None:
        out_dict["chain_ids"] = chain_ids_tuple
      return out_dict

    path = Path(pdb_path)
    if (
      reading == "original"
      and altloc == "first"
      and path.suffix.lower() in (".pdb", ".ent")
      and path.is_file()
    ):
      return _prepare_original(
        path, network or _network(checkpoint_id), selected_chains, numbering,
      )
    try:
      from aminx.io.parsing import parse_structure  # noqa: PLC0415

      prot = parse_structure(path, residue_numbering=numbering, altloc=altloc)
      coords37 = np.asarray(prot.coordinates, dtype=np.float32)
      if coords37.ndim == 4:
        coords37 = coords37[0]
      coords4 = coords37[:, (0, 1, 2, 4), :] if coords37.shape[1] >= 5 else coords37[:, :4, :]
      mask_arr = np.asarray(prot.mask, dtype=np.float32)
      if mask_arr.ndim == 2:  # several models: the first, as for the coordinates above
        mask_arr = mask_arr[0]
      res_idx = np.asarray(prot.residue_index, dtype=np.int32).reshape(-1)
      chain_idx = np.asarray(prot.chain_index, dtype=np.int32).reshape(-1)
      # ``aatype`` is in AlphaFold order; THERMO_ALPHABET is the model's (ProteinMPNN) order.
      aatype_af = np.clip(np.asarray(prot.aatype, dtype=np.int32).reshape(-1), 0, 20)
      seq_arr = np.asarray(training_labels(aatype_af), dtype=np.int32)
      if reading == "original":
        seq_arr = _selenomethionine_as_methionine(path, prot, seq_arr)
      sg_coords = np.full((int(coords4.shape[0]), 3), np.nan, dtype=np.float32)
      raw_amask = getattr(prot, "atom_mask", None)
      amask = None if raw_amask is None else np.asarray(raw_amask, dtype=np.float32)
      if amask is not None and amask.ndim == 3:
        amask = amask[0]
      # Residues that lack N, C or O. Without an atom mask, an absent atom reads as all zeros.
      incomplete = (
        np.any(np.all(coords4 == 0.0, axis=-1), axis=-1)
        if amask is None
        else ~np.all(amask[:, (0, 2, 4)] > 0.0, axis=-1)
      )
      file_numbers = pdb_numbers(prot).reshape(-1)
      if coords37.shape[1] > _ATOM37_SG_INDEX:
        if amask is not None:
          sg_valid = amask[:, _ATOM37_SG_INDEX] > 0.0
        else:
          sg_valid = np.all(np.isfinite(coords37[:, _ATOM37_SG_INDEX, :]), axis=-1) & (
            seq_arr == THERMO_ALPHABET.index("C")
          )
        sg_coords[sg_valid] = coords37[sg_valid, _ATOM37_SG_INDEX, :]
      prot_chain_ids = getattr(prot, "chain_ids", None)
      if prot_chain_ids is not None:
        chain_ids_parsed = tuple(str(c) for c in prot_chain_ids)
      else:
        n_chains = int(np.max(chain_idx)) + 1 if chain_idx.size else 0
        chain_ids_parsed = tuple(chr(ord("A") + i) for i in range(n_chains))
    except Exception as error:
      if path.is_file():
        use_line_reader_or_refuse(path, residue_numbering, error)
        if altloc != "first":
          msg = (
            f"{path}: altloc={altloc!r} cannot be applied, because the structure parser failed "
            f"({error}) and the fallback reader does not follow the setting."
          )
          raise ValueError(msg) from error
        _warn_dropped_selenomethionine(path)
      residues: dict[tuple[str, int], dict[str, Any]] = {}
      chain_order: list[str] = []
      if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
          for line in handle:
            if not line.startswith("ATOM  "):
              continue
            atom_name = line[12:16].strip()
            if atom_name not in ("N", "CA", "C", "O", "SG"):
              continue
            alt_loc = line[16].strip()
            if alt_loc not in ("", "A"):
              continue
            res_name = line[17:20].strip()
            chain_id = line[21].strip() or "A"
            res_seq = int(line[22:26].strip())
            xyz = (
              float(line[30:38].strip()),
              float(line[38:46].strip()),
              float(line[46:54].strip()),
            )
            if chain_id not in chain_order:
              chain_order.append(chain_id)
            key = (chain_id, res_seq)
            if key not in residues:
              residues[key] = {"res_name": res_name, "atoms": {}}
            residues[key]["atoms"][atom_name] = xyz
      keys = list(residues.keys())
      num_res = len(keys)
      if num_res == 0:
        msg = f"No valid protein backbone residues found in {path}"
        raise ValueError(msg)  # noqa: B904
      coords4 = np.zeros((num_res, 4, 3), dtype=np.float32)
      mask_arr = np.zeros((num_res,), dtype=np.float32)
      res_idx = np.zeros((num_res,), dtype=np.int32)
      chain_idx = np.zeros((num_res,), dtype=np.int32)
      seq_arr = np.zeros((num_res,), dtype=np.int32)
      sg_coords = np.full((num_res, 3), np.nan, dtype=np.float32)
      for idx, (chain_id, res_seq) in enumerate(keys):
        entry = residues[(chain_id, res_seq)]
        atoms = entry["atoms"]
        if all(a in atoms for a in ("N", "CA", "C", "O")):
          coords4[idx, 0] = atoms["N"]
          coords4[idx, 1] = atoms["CA"]
          coords4[idx, 2] = atoms["C"]
          coords4[idx, 3] = atoms["O"]
          mask_arr[idx] = 1.0
        if "SG" in atoms:
          sg_coords[idx] = atoms["SG"]
        res_idx[idx] = res_seq
        chain_idx[idx] = chain_order.index(chain_id)
        aa1 = _AA3_TO_1.get(entry["res_name"], "X")
        seq_arr[idx] = THERMO_ALPHABET.index(aa1)
      chain_ids_parsed = tuple(chain_order)
      incomplete = np.zeros((num_res,), dtype=bool)  # this reader masks such residues
      file_numbers = res_idx

    if selected_chains:
      per_res = _resolve_per_residue_chain_ids(chain_ids_parsed, chain_idx)
      keep_idx, chain_idx, chain_ids_parsed = _select_chain_indices(per_res, selected_chains)
      coords4 = coords4[keep_idx]
      mask_arr = mask_arr[keep_idx]
      res_idx = res_idx[keep_idx]
      seq_arr = seq_arr[keep_idx]
      sg_coords = sg_coords[keep_idx]
      incomplete = incomplete[keep_idx]
      file_numbers = file_numbers[keep_idx]

    # The original hides such a residue from the graph.
    at_origin = (mask_arr > 0) & incomplete
    if np.any(at_origin):
      per_res = _resolve_per_residue_chain_ids(chain_ids_parsed, chain_idx)
      names = ", ".join(f"{per_res[i]}:{file_numbers[i]}" for i in np.flatnonzero(at_origin))
      warnings.warn(
        f"{path}: N, C or O is missing and is placed at the origin, so predictions at and near "
        f"these residues (chain:number in the file) differ from the original ThermoMPNN: {names}",
        UserWarning,
        stacklevel=2,
      )

    return {
      "coords": coords4,
      "mask": mask_arr,
      "residue_index": res_idx,
      "chain_index": chain_idx,
      "sequence": seq_arr,
      "sg_coords": sg_coords,
      "chain_ids": chain_ids_parsed,
      "structure_id": path.stem,
      "length": int(coords4.shape[0]),
      "no_value": mask_arr <= 0,
    }

  def collate_batch(
    self,
    items: Sequence[Mapping[str, Any]],
    *,
    input_indices: tuple[int, ...] | None = None,
    skipped: tuple[tuple[int, str], ...] = (),
  ) -> FamilyBatch:
    """Collate prepared structure dictionaries into a :class:`FamilyBatch`.

    Parameters
    ----------
    items : Sequence[Mapping[str, Any]]
      Sequence of prepared structure dictionaries from :meth:`prepare_structure`.
    input_indices : tuple[int, ...] | None, optional
      Indices of input structures in the batch.
    skipped : tuple[tuple[int, str], ...], default=()
      Skipped ``(index, reason)`` entries.

    Returns
    -------
    FamilyBatch
      Host batch ready for :meth:`stages`.
    """
    prepared = tuple(dict(it) for it in items)
    indices = input_indices if input_indices is not None else tuple(range(len(prepared)))
    lengths = tuple(int(np.asarray(it["coords"]).shape[0]) for it in prepared)
    arrays: dict[str, Any] = {"prepared": prepared}
    if len(prepared) == 1:
      arrays.update(prepared[0])
    return FamilyBatch(
      input_indices=indices,
      arrays=arrays,
      skipped=skipped,
      lengths=lengths,
    )

  def load_model(
    self,
    checkpoint_id: str | None = None,
    *,
    local_path: str | Path | None = None,
    key: jax.Array | None = None,
  ) -> ThermoMPNN | ThermoMPNNDouble | tuple[ThermoMPNN | ThermoMPNNDouble, ...]:
    """Load a single ThermoMPNN/ThermoMPNN-D model or 3-member v2 ensemble.

    Parameters
    ----------
    checkpoint_id : str | None, optional
      Checkpoint or ensemble identifier; ``None`` is ``"thermo_mpnn_v1_default"``. With a
      ``.pt``, ``.ckpt`` or ``.npz`` file the layers decide which network is loaded, and a v1
      identifier given for another network, or the reverse, warns.
    local_path : str | Path | None, optional
      Optional local path override (``.eqx``, ``.eqx.zst``, ``.pt``, ``.ckpt``, ``.npz``).
    key : jax.Array | None, optional
      Optional PRNG key for skeleton construction.

    Returns
    -------
    ThermoMPNN | ThermoMPNNDouble | tuple[ThermoMPNN | ThermoMPNNDouble, ...]
      Loaded model or 3-model ensemble tuple.
    """
    given = checkpoint_id
    checkpoint_id = given or DEFAULT_CHECKPOINT_ID
    if local_path is None:
      return self._load_named(checkpoint_id, local_path=None, key=key)
    try:
      loaded = self._load_named(checkpoint_id, local_path=local_path, key=key)
    except FileNotFoundError:
      raise
    except Exception as error:
      msg = (
        f"{local_path}: these weights do not load as checkpoint_id {checkpoint_id!r}. Set "
        "checkpoint_id to the network they are (thermo_mpnn_v1_default, thermo_mpnn_v2_ensemble "
        f"or thermo_mpnn_d_ensemble). {error}"
      )
      raise ValueError(msg) from error
    if given and Path(local_path).suffix.lower() in {".pt", ".ckpt", ".npz"}:
      _warn_other_network(given, loaded, local_path)
    return loaded

  def _load_named(
    self,
    checkpoint_id: str,
    *,
    local_path: str | Path | None,
    key: jax.Array | None,
  ) -> ThermoMPNN | ThermoMPNNDouble | tuple[ThermoMPNN | ThermoMPNNDouble, ...]:
    """The loader for ``checkpoint_id`` (see :meth:`load_model`)."""
    if local_path is not None:
      path = Path(local_path)
      if path.suffix.lower() in {".pt", ".ckpt", ".npz"}:
        if _is_double_checkpoint(checkpoint_id):
          return load_thermo_mpnn_double_pt(path, key=key)
        return load_thermo_mpnn_pt(path, key=key)

    if checkpoint_id == "thermo_mpnn_v2_ensemble":
      return tuple(
        load_thermo_mpnn_checkpoint(cid, local_path=local_path, key=key)
        for cid in V2_SINGLE_ENSEMBLE_IDS
      )
    if checkpoint_id == "thermo_mpnn_d_ensemble":
      return tuple(
        load_thermo_mpnn_double_checkpoint(cid, local_path=local_path, key=key)
        for cid in V2_DOUBLE_ENSEMBLE_IDS
      )
    if _is_double_checkpoint(checkpoint_id):
      return load_thermo_mpnn_double_checkpoint(
        checkpoint_id,
        local_path=local_path,
        key=key,
      )
    return load_thermo_mpnn_checkpoint(
      checkpoint_id,
      local_path=local_path,
      key=key,
    )

  def load(self, spec: Any) -> eqx.Module:  # noqa: ANN401
    """Load the ThermoMPNN model or ensemble for ``spec`` as an ``eqx.Module``.

    Parameters
    ----------
    spec : Any
        Run specification providing ``checkpoint_id`` and optional ``model_local_path``.

    Returns
    -------
    eqx.Module
        Loaded :class:`ThermoMPNN`, :class:`ThermoMPNNDouble`, or :class:`ThermoMPNNEnsemble`.
    """
    opts = _options_for(spec)
    given = opts.checkpoint_id or getattr(spec, "checkpoint_id", None)
    local_path = getattr(spec, "model_local_path", None)
    loaded = self.load_model(str(given) if given else None, local_path=local_path)
    # Weights keep the precision they were loaded in. stages() casts once to
    # opts.dtype, so a later float32 score() on this object is not upcast from float16.
    if isinstance(loaded, tuple):
      return ThermoMPNNEnsemble(loaded)
    return loaded

  def mpnn_core(self, model: eqx.Module) -> Any:  # noqa: ANN401
    """Return the embedded ProteinMPNN trunk, or None.

    Parameters
    ----------
    model : eqx.Module
        Loaded ThermoMPNN model or ensemble.

    Returns
    -------
    Any
        Embedded ``ProteinMPNN`` module or ``None``.
    """
    if isinstance(model, ThermoMPNNEnsemble) and model.models:
      return model.models[0].mpnn
    return getattr(model, "mpnn", None)

  def _reading_network(self, spec: Any, opts: ThermoMPNNOptions) -> ThermoNetwork:  # noqa: ANN401
    """The original to follow for ``spec``: from local weights, else from the checkpoint id.

    Raises ``ValueError`` when neither says.
    """
    local_path = getattr(spec, "model_local_path", None)
    if local_path is None:
      return _network(_resolve_checkpoint_id(spec, opts))
    network = _network_of_weights(self.load(spec))
    if network is not None:
      return network
    if not (opts.checkpoint_id or getattr(spec, "checkpoint_id", None)):
      msg = (
        f"{local_path}: these weights do not say whether they are ThermoMPNN or ThermoMPNN-D, "
        f"which read a structure differently. {_ASK_FOR_ID}"
      )
      raise ValueError(msg)
    return _network(_resolve_checkpoint_id(spec, opts))

  def batches(self, spec: Any) -> Iterator[FamilyBatch]:  # noqa: ANN401
    """Yield one :class:`FamilyBatch` per input structure in ``spec.inputs``.

    Parameters
    ----------
    spec : Any
        Run specification containing ``inputs``.

    Returns
    -------
    Iterator[FamilyBatch]
        Iterator of collated single-structure batches.
    """
    opts = _options_for(spec)
    raw_inputs = getattr(spec, "inputs", ())
    inputs_list = [raw_inputs] if isinstance(raw_inputs, (str, Path, Mapping)) else list(raw_inputs)
    # Before the loop: a network that cannot be told must raise, not skip every input.
    network = self._reading_network(spec, opts) if opts.reading == "original" else None
    pending: list[tuple[int, str]] = []
    for index, item in enumerate(inputs_list):
      try:
        prepared = self.prepare_structure(
          item,
          chains=opts.chains,
          residue_numbering=getattr(spec, "residue_numbering", None),
          altloc=getattr(spec, "altloc", "first"),
          checkpoint_id=_resolve_checkpoint_id(spec, opts),
          reading=opts.reading,
          network=network,
        )
      except Exception as exc:  # noqa: BLE001
        pending.append((index, str(exc)))
        continue
      yield self.collate_batch(
        (prepared,),
        input_indices=(index,),
        skipped=tuple(pending),
      )
      pending = []
    if pending:
      yield FamilyBatch(
        input_indices=(),
        arrays={"prepared": ()},
        skipped=tuple(pending),
        lengths=(),
      )

  def axes(self, spec: Any, purpose: str, batch: FamilyBatch) -> list[AxisSpec]:  # noqa: ANN401
    """Return named xtrax axes for ``batch``.

    Parameters
    ----------
    spec : Any
        Run specification.
    purpose : str
        Execution purpose string.
    batch : FamilyBatch
        Collated structure batch.

    Returns
    -------
    list[AxisSpec]
        Named axis specifications for ``structures`` and ``mutants``.
    """
    del spec, purpose
    return [
      AxisSpec(
        name="structures",
        cardinality=max(len(batch.input_indices), 1),
        default_batch_size=1,
        heterogeneous=True,
        bucket_boundaries=bucket_ladder(),
      ),
      AxisSpec(
        name="mutants",
        cardinality=21,
        default_batch_size=21,
      ),
    ]

  def stages(self, spec: Any, purpose: str, model: eqx.Module) -> FamilyStages:  # noqa: ANN401
    """Return the ``score:ddg`` stage callable for ``model``.

    Parameters
    ----------
    spec : Any
        Run specification.
    purpose : str
        Execution purpose string (must be ``"score:ddg"``).
    model : eqx.Module
        Loaded ThermoMPNN model or ensemble.

    Returns
    -------
    FamilyStages
        Callable stage object computing per-batch ddG predictions.
    """
    if purpose != "score:ddg":
      msg = f"Unsupported ThermoMPNN purpose: {purpose!r}; expected 'score:ddg'."
      raise ValueError(msg)
    opts = _options_for(spec)
    ckpt_id = _resolve_checkpoint_id(spec, opts)
    double_mutant = (
      opts.mode == "double"
      or _is_double_checkpoint(ckpt_id)
      or isinstance(model, ThermoMPNNDouble)
      or (
        isinstance(model, ThermoMPNNEnsemble)
        and bool(model.models)
        and isinstance(model.models[0], ThermoMPNNDouble)
      )
    )
    # Cast the weights once here, not on every score() call.
    model = _ensure_dtype(model, _calc_dtype(opts.dtype))
    return _ThermoScoreStages(self, model, double_mutant=double_mutant, opts=opts)

  def result_schema(self, spec: Any, purpose: str) -> Mapping[str, SinkArraySpec]:  # noqa: ANN401
    """Return sink array schema for ``score:ddg``.

    Parameters
    ----------
    spec : Any
        Run specification.
    purpose : str
        Execution purpose string (must be ``"score:ddg"``).

    Returns
    -------
    Mapping[str, SinkArraySpec]
        Mapping of output array names to :class:`SinkArraySpec`.
    """
    if purpose != "score:ddg":
      msg = f"Unsupported ThermoMPNN purpose: {purpose!r}; expected 'score:ddg'."
      raise ValueError(msg)
    opts = _options_for(spec)
    ckpt_id = _resolve_checkpoint_id(spec, opts)
    schema: dict[str, SinkArraySpec] = {
      "ddg": SinkArraySpec(
        dims=("L_total", "A"),
        dtype="float32",
        attrs={"alphabet": THERMO_ALPHABET},
      ),
    }
    if opts.mode == "double" or _is_double_checkpoint(ckpt_id):
      # "epistatic": ThermoMPNN-D pair head. "additive": s_i + s_j from single-mutant
      # predictions of a non-D checkpoint scored with mode="double".
      method = "epistatic" if _is_double_checkpoint(ckpt_id) else "additive"
      schema["ddg_double"] = SinkArraySpec(
        dims=("P", "A", "A"),
        dtype="float32",
        attrs={"alphabet": THERMO_ALPHABET, "ddg_double_method": method},
      )
      schema["pair_indices"] = SinkArraySpec(
        dims=("P", "pair"),
        dtype="int32",
        attrs={},
      )
    return schema

  def write_outputs(
    self,
    output_dir: str | Path,
    results: Mapping[str, Any],
    *,
    structure_id: str = "structure_0",
  ) -> Path:
    """Persist ``score:ddg`` predictions to a Zarr store at ``output_dir``.

    Parameters
    ----------
    output_dir : str | Path
      Target output directory (Zarr store root).
    results : Mapping[str, Any]
      Output dictionary from :meth:`score` or :meth:`stages`.
    structure_id : str, default="structure_0"
      Structure identifier recorded in store attributes.

    Returns
    -------
    Path
      Resolved path to ``output_dir``.
    """
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    try:
      import zarr  # noqa: PLC0415

      grp = zarr.open_group(str(out_path), mode="w", zarr_format=3)
      grp.attrs["family"] = self.family
      grp.attrs["structure_id"] = structure_id
      grp.attrs["alphabet"] = THERMO_ALPHABET
      for name, val in results.items():
        arr = np.asarray(val)
        grp.create_array(name, data=arr, overwrite=True)
    except Exception:  # noqa: BLE001
      (out_path / "zarr.json").write_text(
        json.dumps(
          {
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {
              "family": self.family,
              "structure_id": structure_id,
              "alphabet": THERMO_ALPHABET,
            },
          },
          indent=2,
          sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
      )
      for name, val in results.items():
        np.save(out_path / f"{name}.npy", np.asarray(val))
    return out_path

  def sample(
    self,
    model: object,
    features: object,
    *,
    key: jax.Array | None = None,
    options: object | None = None,
  ) -> Mapping[str, Any]:
    """Refuse ``sample`` on ``ThermoMPNNDriver`` (ThermoMPNN is ``score:ddg`` only).

    Parameters
    ----------
    model : object
      Loaded ThermoMPNN model or ensemble.
    features : object
      Prepared structure features.
    key : jax.Array | None, optional
      Optional PRNG key.
    options : object | None, optional
      Optional sampling configuration.

    Returns
    -------
    Mapping[str, Any]
      Never returns; always raises ``NotImplementedError``.
    """
    del model, features, key, options
    msg = "Family 'thermompnn' does not support 'sample'; supported capabilities: ('score:ddg',)."
    raise NotImplementedError(msg)

  def score(  # noqa: PLR0915
    self,
    model_or_ensemble: (
      ThermoMPNN | ThermoMPNNDouble | ThermoMPNNEnsemble | Sequence[ThermoMPNN | ThermoMPNNDouble]
    ),
    coords: Float[Array, "L 4 3"],
    mask: Float[Array, " L"],
    residue_index: Int[Array, " L"],
    chain_index: Int[Array, " L"],
    sequence: Int[Array, " L"],
    *,
    mode: str = "score:ddg",
    double_mutant: bool = False,
    pair_indices: Int[Array, "P 2"] | None = None,
    distance_threshold: float = 5.0,
    batch_size: int = 10000,
    dtype: str = "float32",
    ensemble: bool = True,
    allow_float16: bool = False,
    chains: Sequence[str] | None = None,
    chain_ids: Sequence[str] | None = None,
    threshold: float | None = None,
    ss_penalty: bool = False,
    sg_coords: Float[Array, "L 3"] | None = None,
    options: ThermoMPNNOptions | None = None,
    no_value: np.ndarray | None = None,
    no_pair_value: np.ndarray | None = None,
    pair_candidates: np.ndarray | None = None,
    ca_float64: np.ndarray | None = None,
    include_distance_limit: bool = False,
  ) -> dict[str, jax.Array]:
    """Compute ΔΔG predictions for a single model or a 3-model ensemble.

    Parameters
    ----------
    model_or_ensemble : ThermoMPNN | ThermoMPNNDouble | ThermoMPNNEnsemble | Sequence[...]
      Single model, ``ThermoMPNNEnsemble``, or sequence of ensemble member models.
    coords : Float[Array, "L 4 3"]
      Backbone ``(N, CA, C, O)`` coordinates.
    mask : Float[Array, " L"]
      Residue validity mask.
    residue_index : Int[Array, " L"]
      Residue index array.
    chain_index : Int[Array, " L"]
      Chain index array.
    sequence : Int[Array, " L"]
      Wild-type integer sequence ``(L,)``.
    mode : str, default="score:ddg"
      Scoring capability mode (must be ``"score:ddg"``, ``"single"``, or ``"double"``).
    double_mutant : bool, default=False
      Whether to evaluate double-mutant ΔΔG. A ``ThermoMPNNDouble`` model always gets
      double-mutant output when ``options`` is None (as on ``origin/main``), even if this
      is False. When ``options`` is given, ``options.mode`` decides and this argument is
      ignored, so ``options.mode="single"`` on a Double model returns single-mutant output.
    pair_indices : Int[Array, "P 2"] | None, optional
      Optional explicit ``(P, 2)`` residue pairs for double-mutant scoring.
    distance_threshold : float, default=5.0
      C-alpha distance cutoff (Angstroms) for epistatic residue pairs in double mode.
    batch_size : int, default=10000
      Pair batch chunk size for ThermoMPNN-D double-mutant scoring.
    dtype : str, default="float32"
      Floating-point precision for trunk and head evaluation (``"float32"`` or ``"float16"``).
      ``"float16"`` fails the parity band and raises ``ValueError`` unless ``allow_float16`` is
      true; a bypassed call emits a ``UserWarning``.
    allow_float16 : bool, default=False
      Explicit bypass for ``dtype="float16"``. Ignored when ``options`` is given
      (``options.allow_float16`` decides).
    ensemble : bool, default=True
      Whether to average across all ensemble members when using an ensemble.
    chains : Sequence[str] | None, optional
      Chain IDs to restrict scoring to (upstream ``--chains``). Requires ``chain_ids`` when
      non-empty. Ignored when ``options`` is given (``options.chains`` decides).
    chain_ids : Sequence[str] | None, optional
      Chain ID labels corresponding to ``chain_index`` (either one label per unique chain index
      or one per residue). Produced automatically by :meth:`prepare_structure`.
    threshold : float | None, optional
      Optional ΔΔG cutoff in kcal/mol. Entries strictly greater than ``threshold`` are masked
      to ``NaN`` (``None`` keeps all predictions). Ignored when ``options`` is given.
    ss_penalty : bool, default=False
      When ``True``, add ``+2.0`` kcal/mol to mutations disrupting disulfide-engaged cysteines
      (SG-SG distance ``0 < d < 3.0`` Å). Requires ``sg_coords`` (or 37-atom ``coords``).
      Ignored when ``options`` is given.
    sg_coords : Float[Array, "L 3"] | None, optional
      Optional per-residue cysteine ``SG`` coordinates (``NaN`` where absent). Produced
      automatically by :meth:`prepare_structure`.
    options : ThermoMPNNOptions | None, optional
      Optional ThermoMPNNOptions instance overriding individual knobs.
    no_value : np.ndarray | None, optional
      ``(L,)`` rows whose single-mutant values (and additive double values) are ``NaN``. A row
      with ``mask`` 0 that is not listed here is hidden from the graph and still gets a value.
    no_pair_value : np.ndarray | None, optional
      ``(L,)`` residues whose epistatic (ThermoMPNN-D) pair values are ``NaN``.
    pair_candidates : np.ndarray | None, optional
      ``(L,)`` residues that may form a pair by CA distance. ``None`` uses ``mask``.
    ca_float64 : np.ndarray | None, optional
      ``(L, 3)`` CA positions used only to choose pairs. The distances are always computed in
      float64, as in the originals. ``None``, or positions that are not those of ``coords``,
      takes them from ``coords``, so float32 ``coords`` carry their own rounding into the
      choice. :meth:`prepare_structure` returns
      this array for a PDB file read as the original reads it.
    include_distance_limit : bool, default=False
      A pair is chosen when ``0 < CA distance < distance_threshold``, as the original chooses.
      ``True`` is an aminx extension that takes ``CA distance <= distance_threshold``.
      Ignored when ``options`` is given.

    Returns
    -------
    dict[str, jax.Array]
      ``"ddg"`` ``(L, 21)`` float32. When double-mutant scoring is on, also
      ``"ddg_double"`` ``(P, 21, 21)`` float32 and ``"pair_indices"`` ``(P, 2)`` int32.
      For a ``ThermoMPNNDouble`` model ``ddg_double`` is epistatic; for a single-mutant
      model it is the additive approximation ``s_i + s_j`` (see the schema attribute
      ``ddg_double_method``). ``P`` is 0 when no residue pair is within
      ``distance_threshold``; no pairs are substituted.
    """
    if mode not in _VALID_SCORE_MODES:
      msg = f"Unsupported ThermoMPNN score mode: {mode!r}; expected one of {sorted(_VALID_SCORE_MODES)}."
      raise ValueError(msg)
    opts = options
    if opts is not None:
      double_mutant = opts.mode == "double"
      distance_threshold = opts.distance_threshold
      batch_size = opts.batch_size
      dtype = opts.dtype
      ensemble = opts.ensemble
      allow_float16 = opts.allow_float16
      chains = opts.chains
      threshold = opts.threshold
      ss_penalty = opts.ss_penalty
      include_distance_limit = opts.include_distance_limit
    if dtype not in _VALID_DTYPES:
      msg = f"Unsupported ThermoMPNN dtype: {dtype!r}; expected 'float32' or 'float16'."
      raise ValueError(msg)
    if dtype == "float16":
      if not allow_float16:
        raise ValueError(_FLOAT16_REFUSAL)
      warnings.warn(_FLOAT16_WARNING, UserWarning, stacklevel=2)
    selected_chains = _normalize_chains(chains)
    if threshold is not None:
      if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        msg = f"threshold must be a float or None, got {type(threshold).__name__}"
        raise TypeError(msg)
      threshold = float(threshold)
      if math.isnan(threshold):
        msg = "threshold must not be NaN"
        raise ValueError(msg)
    if not isinstance(ss_penalty, bool):
      msg = f"ss_penalty must be a bool, got {type(ss_penalty).__name__}"
      raise TypeError(msg)

    if mode in ("double", "score:ddg_double"):
      double_mutant = True

    if isinstance(model_or_ensemble, ThermoMPNNEnsemble):
      models: Sequence[Any] = model_or_ensemble.models
    elif isinstance(model_or_ensemble, Sequence):
      models = model_or_ensemble
    else:
      models = (model_or_ensemble,)
    if not models:
      msg = "ThermoMPNNDriver.score requires at least one model."
      raise ValueError(msg)

    if opts is None and isinstance(models[0], ThermoMPNNDouble):
      double_mutant = True

    if not ensemble and len(models) > 1:
      models = (models[0],)

    raw_coords_np = np.asarray(coords)
    sg_arr_np: np.ndarray | None = (
      np.asarray(sg_coords, dtype=np.float32) if sg_coords is not None else None
    )
    if raw_coords_np.ndim == 3 and raw_coords_np.shape[1] > _ATOM37_SG_INDEX:
      if sg_arr_np is None:
        seq_np = np.asarray(sequence, dtype=np.int32).reshape(-1)
        sg_arr_np = np.full((raw_coords_np.shape[0], 3), np.nan, dtype=np.float32)
        sg_valid = np.all(np.isfinite(raw_coords_np[:, _ATOM37_SG_INDEX, :]), axis=-1) & (
          seq_np == THERMO_ALPHABET.index("C")
        )
        sg_arr_np[sg_valid] = raw_coords_np[sg_valid, _ATOM37_SG_INDEX, :]
      coords = jnp.asarray(raw_coords_np[:, (0, 1, 2, 4), :])
    # Pairs are chosen from these, before ``coords`` is cast to the calculation dtype.
    ca_pairs = _pair_positions(raw_coords_np[:, 1], ca_float64)

    if selected_chains:
      if chain_ids is None:
        msg = (
          "ThermoMPNN chains filtering in score() requires chain_ids "
          "(pass chain_ids or load structures via prepare_structure/batches)."
        )
        raise ValueError(msg)
      chain_idx_np = np.asarray(chain_index, dtype=np.int32).reshape(-1)
      per_res = _resolve_per_residue_chain_ids(chain_ids, chain_idx_np)
      keep_idx, new_chain_idx, _ = _select_chain_indices(per_res, selected_chains)
      identity_keep = (
        keep_idx.shape[0] == chain_idx_np.shape[0]
        and bool(np.array_equal(keep_idx, np.arange(chain_idx_np.shape[0])))
        and bool(np.array_equal(new_chain_idx, chain_idx_np))
      )
      if not identity_keep:
        if pair_indices is not None:
          msg = "Cannot combine explicit pair_indices with chains subsetting in score()."
          raise ValueError(msg)
        keep_j = jnp.asarray(keep_idx, dtype=jnp.int32)
        ca_pairs = ca_pairs[keep_idx]
        coords = jnp.asarray(coords)[keep_j]
        mask = jnp.asarray(mask)[keep_j]
        residue_index = jnp.asarray(residue_index)[keep_j]
        chain_index = jnp.asarray(new_chain_idx, dtype=jnp.int32)
        sequence = jnp.asarray(sequence)[keep_j]
        if sg_arr_np is not None:
          sg_arr_np = sg_arr_np[keep_idx]
        no_value, no_pair_value, pair_candidates = (
          None if rows is None else np.asarray(rows)[keep_idx]
          for rows in (no_value, no_pair_value, pair_candidates)
        )

    disulfide_mask: np.ndarray | None = None
    if ss_penalty:
      if sg_arr_np is None:
        msg = (
          "ThermoMPNN ss_penalty=True requires sg_coords "
          "(pass sg_coords or prepare structures via prepare_structure/batches)."
        )
        raise ValueError(msg)
      in_file = np.asarray(mask) if pair_candidates is None else np.ones(sg_arr_np.shape[0])
      disulfide_mask = _detect_disulfide_mask(sg_arr_np, in_file)

    calc_dtype = _calc_dtype(dtype)
    coords = jnp.asarray(coords, dtype=calc_dtype)
    mask = jnp.asarray(mask, dtype=calc_dtype)
    models = tuple(_ensure_dtype(m, calc_dtype) for m in models)

    inv_n = 1.0 / float(len(models))
    if double_mutant:
      num_l = int(coords.shape[0])
      if pair_indices is None:
        i_idx, j_idx = np.triu_indices(num_l, k=1)
        # The originals' formula: Euclidean CA distance in float64 (ssm_utils.get_dmat, cdist).
        pair_dists = np.sqrt(np.sum((ca_pairs[i_idx] - ca_pairs[j_idx]) ** 2, axis=-1))
        paired = np.asarray(mask) > 0 if pair_candidates is None else np.asarray(pair_candidates)
        # A NaN CA gives a NaN distance, which is never within the threshold.
        if include_distance_limit:
          near = pair_dists <= distance_threshold
        else:
          # ThermoMPNN-D v2_ssm.py: (dmat < distance) and (dmat != 0).
          near = (pair_dists < distance_threshold) & (pair_dists != 0)
        valid_pair = paired[i_idx] & paired[j_idx] & near
        p_idx = jnp.asarray(np.stack([i_idx, j_idx], axis=-1)[valid_pair], dtype=jnp.int32)
        if p_idx.shape[0] == 0:
          log.warning(
            "ThermoMPNN double-mutant scoring: no residue pair within distance_threshold=%.2f A; "
            "returning zero epistatic pairs.",
            distance_threshold,
          )
          p_idx = jnp.zeros((0, 2), dtype=jnp.int32)
      else:
        p_idx = jnp.asarray(pair_indices, dtype=jnp.int32)

      if isinstance(models[0], ThermoMPNNDouble):
        first_s, first_d, _ = _score_double_ddg(
          models[0],
          coords,
          mask,
          residue_index,
          chain_index,
          sequence,
          p_idx,
          batch_size=batch_size,
        )
        sum_single = first_s
        sum_double = first_d
        for m in models[1:]:
          s_ddg, d_ddg, _ = _score_double_ddg(
            m,
            coords,
            mask,
            residue_index,
            chain_index,
            sequence,
            p_idx,
            batch_size=batch_size,
          )
          sum_single = sum_single + s_ddg
          sum_double = sum_double + d_ddg
        ddg_single = sum_single * inv_n
        ddg_double = sum_double * inv_n
      else:
        sum_single = _score_single_ddg(
          models[0],
          coords,
          mask,
          residue_index,
          chain_index,
          sequence,
        )
        for m in models[1:]:
          sum_single = sum_single + _score_single_ddg(
            m,
            coords,
            mask,
            residue_index,
            chain_index,
            sequence,
          )
        s_avg = sum_single * inv_n
        ddg_single = s_avg
        # Additive approximation s_i + s_j (not epistatic); see ddg_double_method in the schema.
        ddg_double = s_avg[p_idx[:, 0], :, None] + s_avg[p_idx[:, 1], None, :]
      ddg_single = ddg_single.astype(jnp.float32)
      ddg_double = ddg_double.astype(jnp.float32)
      # Match upstream v2_ssm.py (:322/:348/:383 -> :508-509): apply threshold on raw ddG first,
      # then add ss_penalty without re-thresholding (masked NaNs remain NaN).
      ddg_single = _apply_threshold(ddg_single, threshold)
      ddg_double = _apply_threshold(ddg_double, threshold)
      if disulfide_mask is not None:
        ddg_single = _apply_disulfide_penalty_single(ddg_single, sequence, disulfide_mask)
        ddg_double = _apply_disulfide_penalty_double(ddg_double, p_idx, sequence, disulfide_mask)
      ddg_single = _blank_rows(ddg_single, no_value)
      # The additive sum has a value for an unknown wild type (ThermoMPNN-D
      # format_output_double); only the pair head cannot name one.
      epistatic = isinstance(models[0], ThermoMPNNDouble)
      ddg_double = _blank_pairs(ddg_double, p_idx, (no_value, no_pair_value if epistatic else None))
      return {
        "ddg": ddg_single,
        "ddg_double": ddg_double,
        "pair_indices": p_idx.astype(jnp.int32),
      }

    if isinstance(models[0], ThermoMPNNDouble):
      first_s, _, _ = _score_double_ddg(
        models[0],
        coords,
        mask,
        residue_index,
        chain_index,
        sequence,
        jnp.zeros((0, 2), dtype=jnp.int32),
        batch_size=batch_size,
      )
      sum_ddg = first_s
      for m in models[1:]:
        s_ddg, _, _ = _score_double_ddg(
          m,
          coords,
          mask,
          residue_index,
          chain_index,
          sequence,
          jnp.zeros((0, 2), dtype=jnp.int32),
          batch_size=batch_size,
        )
        sum_ddg = sum_ddg + s_ddg
    else:
      sum_ddg = _score_single_ddg(
        models[0],
        coords,
        mask,
        residue_index,
        chain_index,
        sequence,
      )
      for m in models[1:]:
        sum_ddg = sum_ddg + _score_single_ddg(
          m,
          coords,
          mask,
          residue_index,
          chain_index,
          sequence,
        )
    ddg_out = (sum_ddg * inv_n).astype(jnp.float32)
    # Match upstream v2_ssm.py (:322 -> :508-509): apply threshold on raw ddG first,
    # then add ss_penalty without re-thresholding (masked NaNs remain NaN).
    ddg_out = _apply_threshold(ddg_out, threshold)
    if disulfide_mask is not None:
      ddg_out = _apply_disulfide_penalty_single(ddg_out, sequence, disulfide_mask)
    return {"ddg": _blank_rows(ddg_out, no_value)}


def get_driver(*, family: str = "thermompnn") -> ThermoMPNNDriver:
  """Return a ``ThermoMPNNDriver`` instance for host dispatch.

  Parameters
  ----------
  family : str, default="thermompnn"
    Target family name.

  Returns
  -------
  ThermoMPNNDriver
    Instantiated driver for the ``"thermompnn"`` family.
  """
  del family
  return ThermoMPNNDriver()


FAMILY_DRIVERS.register("thermompnn")(ThermoMPNNDriver())
