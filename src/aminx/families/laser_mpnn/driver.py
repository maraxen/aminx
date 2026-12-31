"""LASErMPNN family driver for scoring, proofreading, and sampling.

Registration runs when this module is imported. Scoring reuses
``score_structure``; the alphabet permutation lives here, at the driver
boundary, because a silent off-by-one in that permutation still emits
plausible sequences.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int
from xtrax.tiling import AxisSpec

from aminx.families.laser_mpnn.featurize import (
  LASER_ALPHABET,
  LaserFeatures,
  LaserInputError,
  featurize,
)
from aminx.host.design_options import (
  REFUSED_BY_EVERY_DRIVER,
  DesignSupport,
  Partial,
  other_family_blocks,
)
from aminx.host.family_driver import (
  ALPHABET,
  FAMILY_DRIVERS,
  FamilyBatch,
  FamilyStages,
  SinkArraySpec,
)
from aminx.host.prep import _resolve_driver_checkpoint
from aminx.io.completeness import (
  mark_unsupplied,
  require_finite,
  restore_leaves,
  unsupplied_leaves,
)
from aminx.io.weights import family_checkpoints
from aminx.model.laser.decoder import LaserDecoder, score_structure
from aminx.model.laser.encoders import LaserEncoder
from aminx.model.laser.graphs import GraphStructure
from aminx.model.laser.joint_decode import LaserJointDecode
from aminx.model.laser.proofread import (
  conditional_focus_probs,
  focus_rows,
  proofread_dropout,
  reduce_proofread,
  unconditional_logits,
)
from aminx.run.options import LaserOptions

_HANDLED = frozenset(
  {
    "sample",
    "score:nll",
    "score:logits",
    "score:proofread_unconditional",
    "score:proofread_conditional",
  },
)
_GRAPH_K = 48
_LIG_LIG_K = 5
_LIG_CUTOFF = 20.0
_ENCODER_PREFIXES = (
  "ligand_encoder.",
  "ligand_encoder_output_gvp.",
  "backbone_frame_vec_input_layer.",
  "protein_encoder_layers.",
  "prot_prot_rbf_encoding.",
  "lig_prot_rbf_encoding.",
  "prot_prot_edge_input_layer.",
  "lig_prot_edge_input_layer.",
)
_DECODER_PREFIXES = (
  "protein_decoder_layers.",
  "sequence_label_embedding.",
  "sequence_output_layer.",
  "chi_prediction_layers.",
  "chi_vector_update_layers.",
  "chi_vector_layer_norms.",
)


def _shared_alphabet() -> tuple[tuple[int, ...], tuple[int, ...]]:
  """Canonical-from-LASEr and LASEr-from-canonical index tables.

  The two alphabets use the same 21 letters in different orders (E/Q are the
  visible swap versus the AlphaFold order). Asserting a bijection at import
  is what stops a shifted table from scoring the wrong residue as if it were
  the right one.
  """
  if len(ALPHABET) != 21 or len(LASER_ALPHABET) != 21 or set(ALPHABET) != set(LASER_ALPHABET):
    msg = "LASEr and canonical alphabets do not share the same 21 letters"
    raise RuntimeError(msg)
  laser_of_canonical = tuple(LASER_ALPHABET.index(letter) for letter in ALPHABET)
  if sorted(laser_of_canonical) != list(range(21)):
    msg = "canonical-to-LASEr alphabet map is not a bijection"
    raise RuntimeError(msg)
  canonical_of_laser = [0] * 21
  for canonical, laser in enumerate(laser_of_canonical):
    canonical_of_laser[laser] = canonical
  back = tuple(canonical_of_laser[index] for index in laser_of_canonical)
  if back != tuple(range(21)):
    msg = "LASEr alphabet map does not round-trip"
    raise RuntimeError(msg)
  return laser_of_canonical, tuple(canonical_of_laser)


_LASER_OF_CANONICAL_INDEX, _CANONICAL_OF_LASER_INDEX = _shared_alphabet()
# Axis ``i`` of a canonical logit vector is ``LASER_ALPHABET`` index
# ``_LASER_OF_CANONICAL[i]``. The inverse maps a LASEr sequence index onto
# ``ALPHABET``.
LASER_OF_CANONICAL = jnp.asarray(_LASER_OF_CANONICAL_INDEX, dtype=jnp.int32)
CANONICAL_OF_LASER = jnp.asarray(_CANONICAL_OF_LASER_INDEX, dtype=jnp.int32)


def canonical_logits(laser_logits: Float[Array, "... 21"]) -> Float[Array, "... 21"]:
  """Reorder LASEr sequence logits onto ``ALPHABET``."""
  return jnp.take(laser_logits, LASER_OF_CANONICAL, axis=-1)


def sequence_nll(
  logits: Float[Array, "l 21"],
  canonical_index: Int[Array, " l"],
) -> Float[Array, " l"]:
  """Per-position ``-log_softmax`` gathered at the given sequence.

  This is the sign-flip of ``dump_laser_oracles._score_arrays`` ``seq_log_prob``
  once logits are already in the canonical alphabet.
  """
  log_prob = jax.nn.log_softmax(logits, axis=-1)
  picked = jnp.take_along_axis(log_prob, canonical_index[:, None], axis=-1)
  return -picked[:, 0]


def _x64_enabled() -> bool:
  """Runtime x64 flag. The ty stub for ``jax.config`` does not list it."""
  return bool(getattr(jax.config, "jax_enable_x64", False))


def decoding_order(
  chain_mask: np.ndarray,
  contact: np.ndarray,
  *,
  seed: int,
) -> np.ndarray:
  """Fixed residues, then designable non-contact, then designable contact.

  Tier 2 is empty at inference (``extra_atom_contact_mask`` is zeros). The
  uniform stream is one draw per row from ``random_seed``, so a parent and a
  fresh subprocess that share the seed and the masks share the permutation.
  """
  length = int(np.asarray(chain_mask).shape[0])
  dtype = jnp.float64 if _x64_enabled() else jnp.float32
  uniforms = jax.random.uniform(jax.random.PRNGKey(seed), (length,), dtype=dtype)
  fixed = jnp.asarray(chain_mask, dtype=jnp.bool_)
  touched = jnp.asarray(contact, dtype=jnp.bool_)
  tier = jnp.where(
    fixed,
    jnp.asarray(0, dtype=dtype),
    jnp.where(touched, jnp.asarray(2, dtype=dtype), jnp.asarray(1, dtype=dtype)),
  )
  return np.asarray(jnp.argsort(uniforms + tier), dtype=np.int32)


class LASErMPNN(eqx.Module):
  """Encoder, decoder, and the ligand period/group tables the encoder reads."""

  encoder: LaserEncoder
  decoder: LaserDecoder
  period_index: Int[Array, " 118"]
  group_index: Int[Array, " 118"]
  pr_pr_knn_graph_k: Int[Array, ""]
  lig_pr_knn_graph_k: Int[Array, ""]
  lig_lig_knn_graph_k: Int[Array, ""]
  lig_pr_distance_cutoff: Float[Array, ""]
  build_hydrogens: bool = eqx.field(static=True)

  def __init__(
    self,
    *,
    key: jax.Array,
    period_index: np.ndarray | None = None,
    group_index: np.ndarray | None = None,
    pr_pr_knn_graph_k: int = _GRAPH_K,
    lig_pr_knn_graph_k: int = _GRAPH_K,
    lig_lig_knn_graph_k: int = _LIG_LIG_K,
    lig_pr_distance_cutoff: float = _LIG_CUTOFF,
    build_hydrogens: bool = False,
  ) -> None:
    keys = jax.random.split(key, 2)
    self.encoder = LaserEncoder(key=keys[0])
    self.decoder = LaserDecoder(key=keys[1])
    self.period_index = (
      jnp.zeros((118,), dtype=jnp.int32)
      if period_index is None
      else jnp.asarray(period_index, dtype=jnp.int32)
    )
    self.group_index = (
      jnp.zeros((118,), dtype=jnp.int32)
      if group_index is None
      else jnp.asarray(group_index, dtype=jnp.int32)
    )
    self.pr_pr_knn_graph_k = jnp.asarray(pr_pr_knn_graph_k, dtype=jnp.int32)
    self.lig_pr_knn_graph_k = jnp.asarray(lig_pr_knn_graph_k, dtype=jnp.int32)
    self.lig_lig_knn_graph_k = jnp.asarray(lig_lig_knn_graph_k, dtype=jnp.int32)
    cutoff_dtype = jnp.float64 if _x64_enabled() else jnp.float32
    self.lig_pr_distance_cutoff = jnp.asarray(lig_pr_distance_cutoff, dtype=cutoff_dtype)
    self.build_hydrogens = bool(build_hydrogens)


class _Prepared(NamedTuple):
  """One structure and the candidate sequences to teacher-force."""

  features: LaserFeatures
  laser_indices: np.ndarray
  canonical_indices: np.ndarray
  order: np.ndarray
  # One plain ``_Prepared`` per noise level when the spec sweeps two or more
  # (spec 261011 N-D5); empty for a single level.
  variants: tuple[_Prepared, ...] = ()


def _graph(model: LASErMPNN) -> GraphStructure:
  return GraphStructure(
    pr_pr_knn_graph_k=int(model.pr_pr_knn_graph_k),
    lig_pr_knn_graph_k=int(model.lig_pr_knn_graph_k),
    lig_lig_knn_graph_k=int(model.lig_lig_knn_graph_k),
    lig_pr_distance_cutoff=float(model.lig_pr_distance_cutoff),
  )


def _options(spec: Any) -> LaserOptions:  # noqa: ANN401
  options = getattr(spec, "laser", None)
  if options is None:
    return LaserOptions()
  return cast("LaserOptions", options)


def budget_mask_for(
  resnums: np.ndarray,
  ss_code: tuple[str, ...] | list[str],
  exposed: np.ndarray,
  *,
  selection: str | None,
  constrain_to_exposed_non_ss: bool,
) -> np.ndarray:
  """Rows the ALA/GLY budget may floor.

  An empty selection leaves the mask empty, matching upstream's default of
  zeros. ``constrain_ala_gly_to_exposed_non_ss`` further requires an exposed
  loop (not helix or sheet).
  """
  mask = np.zeros((int(np.asarray(resnums).shape[0]),), dtype=bool)
  if selection:
    wanted = {int(part) for part in selection.split(",") if part}
    mask = np.isin(np.asarray(resnums), list(wanted))
  if constrain_to_exposed_non_ss:
    non_ss = np.asarray([code not in {"H", "E"} for code in ss_code])
    mask = mask & non_ss & np.asarray(exposed, dtype=bool)
  return mask


def _strict(spec: Any) -> bool:  # noqa: ANN401
  """``strict_load`` applies only when the caller passed ``LaserOptions``.

  Parity scripts load a checkpoint with no options object. Defaulting that
  path to strict would reject the f64 ``D_mu`` skip and the score wave.
  """
  options = getattr(spec, "laser", None)
  if options is None:
    return False
  return bool(getattr(options, "strict_load", True))


def _inputs(spec: Any) -> list[Any]:  # noqa: ANN401
  raw = spec.inputs
  if isinstance(raw, (str, Path)):
    return [raw]
  return list(raw)


def _working_dtype() -> np.dtype[np.floating]:
  if _x64_enabled():
    return np.dtype(np.float64)
  return np.dtype(np.float32)


def _letters(sequence: str) -> np.ndarray:
  try:
    laser = [LASER_ALPHABET.index(letter) for letter in sequence]
  except ValueError as exc:
    msg = f"sequence contains a residue outside {LASER_ALPHABET}"
    raise ValueError(msg) from exc
  return np.asarray(laser, dtype=np.int32)


def _canonical_index(laser_indices: np.ndarray) -> np.ndarray:
  table = np.asarray(CANONICAL_OF_LASER)
  return table[laser_indices]


def _chi_for_candidate(features: LaserFeatures, laser_row: np.ndarray) -> np.ndarray:
  """Keep native chi only on residues whose letter did not change.

  A mismatched candidate must not be scored with the native rotamer (that is
  a different sequence's side chain). Matching letters keep the featurizer's
  chi, including its NaN slots.
  """
  native = np.asarray(features.sequence_indices)
  chi = np.asarray(features.chi_angles, dtype=_working_dtype())
  same = laser_row == native
  return np.where(same[:, None], chi, np.nan)


def _score_prepared(model: LASErMPNN, item: _Prepared, purpose: str) -> jax.Array:
  structure = _graph(model)
  period = np.asarray(model.period_index, dtype=np.int64)
  group = np.asarray(model.group_index, dtype=np.int64)
  rows: list[jax.Array] = []
  for row, canon in zip(item.laser_indices, item.canonical_indices, strict=True):
    scored = score_structure(
      model.encoder,
      model.decoder,
      item.features.backbone_coords,
      item.features.ligand_coords,
      item.features.ligand_atomic_numbers,
      item.features.ligand_subbatch_indices,
      period,
      group,
      structure,
      item.order,
      np.asarray(row, dtype=np.int32),
      _chi_for_candidate(item.features, row),
    )
    logits = canonical_logits(jnp.asarray(scored.sequence_logits))
    if purpose == "score:logits":
      rows.append(logits.astype(jnp.float32))
    else:
      rows.append(sequence_nll(logits, jnp.asarray(canon, dtype=jnp.int32)).astype(jnp.float32))
  return jnp.stack(rows)


def _score_noised(model: LASErMPNN, item: _Prepared, purpose: str) -> jax.Array:
  """One structure's scores; with a noise sweep the level axis sits at 1 (after N_cand)."""
  if not item.variants:
    return _score_prepared(model, item, purpose)
  return jnp.stack([_score_prepared(model, v, purpose) for v in item.variants], axis=1)


def _proofread_batch(
  model: LASErMPNN,
  prepared: tuple[_Prepared, ...],
  options: LaserOptions,
  *,
  purpose: str,
  scalar_dropout: bool,
  seed: int,
  dropout_key: jax.Array,
  masks: Mapping[str, Sequence[np.ndarray]] | None = None,
  edges: Mapping[str, Sequence[np.ndarray | None]] | None = None,
  vector: bool = False,
  force_no_dropout: bool = False,
  joint: LaserJointDecode | None = None,
) -> Mapping[str, jax.Array]:
  """Unconditional logits, or the dropout ensemble, on the focus rows.

  ``dropout_key`` is what makes production proofreading run at all: nothing
  here injects a mask catalog, so without a key every dropout call is a miss.
  The unconditional purpose uses that key in the same plan as the conditional
  one when ``options.proofread_dropout`` is on. ``masks`` is the parity replay
  for a single structure; a replay passes no key, so a miss raises. Vector
  dropout stays off unless a caller turns it on. ``force_no_dropout`` is the
  pre-fix unconditional path and ignores the option.
  """
  means: list[np.ndarray] = []
  stds: list[np.ndarray] = []
  plus: list[np.ndarray] = []
  ids: list[np.ndarray] = []
  if masks is not None and len(prepared) != 1:
    msg = "an injected dropout catalog covers one structure"
    raise ValueError(msg)
  structure = _graph(model)
  period = np.asarray(model.period_index)
  group = np.asarray(model.group_index)
  if joint is None:
    if purpose != "score:proofread_unconditional":
      msg = f"{purpose} needs the trained chi-offset heads"
      raise ValueError(msg)
    # The unconditional forward never calls the heads. NaN makes any use of them visible.
    joint = jax.tree_util.tree_map(
      lambda leaf: jnp.full_like(leaf, jnp.nan) if eqx.is_inexact_array(leaf) else leaf,
      LaserJointDecode(key=jax.random.PRNGKey(0)),
    )

  def _unconditional(features: LaserFeatures) -> np.ndarray:
    return unconditional_logits(
      model.encoder,
      model.decoder,
      features.backbone_coords,
      features.ligand_coords,
      features.ligand_atomic_numbers,
      features.ligand_subbatch_indices,
      period,
      group,
      structure,
      np.asarray(features.sequence_indices),
      np.asarray(features.chi_angles),
    )

  for item_index, item in enumerate(prepared):
    # Each batch member gets its own dropout stream. Sharing one would apply an
    # identical keep pattern to every structure in the batch.
    item_key = jax.random.fold_in(dropout_key, item_index)
    features = item.features
    rows = focus_rows(
      np.asarray(features.first_shell_ligand_contact_mask),
      np.asarray(features.resnum_indices),
      options.selection_string,
    )
    if purpose == "score:proofread_unconditional":
      # Same scalar flag and per-structure key as the conditional arm. One
      # forward, so the key is not folded again per focus. A catalog replay
      # passes no key: a miss must raise rather than draw a fresh keep.
      scalar = bool(options.proofread_dropout) and scalar_dropout
      enter = (not force_no_dropout) and (scalar or vector or masks is not None)
      if enter:
        with proofread_dropout(
          model.encoder,
          model.decoder,
          tuple(joint.chi_offset_prediction_layers),
          scalar=scalar,
          vector=vector,
          masks=masks,
          edges=edges,
          dropout_key=None if masks is not None else item_key,
        ):
          logits = _unconditional(features)
      else:
        logits = _unconditional(features)
      chosen = canonical_logits(jnp.asarray(logits)[rows])
      means.append(np.asarray(jax.nn.softmax(chosen, axis=-1), dtype=np.float32))
      ids.append(np.asarray(features.row_to_resindex)[rows].astype(np.int32))
      continue
    length = int(features.sequence_indices.shape[0])
    n_orders = int(options.n_decoding_orders)
    n_dropouts = int(options.n_dropouts)
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(length).astype(np.int32) for _ in range(n_orders)]
    focus_probs: list[np.ndarray] = []
    # Five inverse-CDF draws per residue plus the four-slot tail upstream
    # allocates. A fresh stream per (focus, dropout, order) cell is what
    # temperature 1 actually samples; one shared zero draw would freeze every chi.
    draw_count = length * 5 + 4
    for focus in rows:
      uniforms = [
        [rng.random((1, draw_count)) for _order in range(n_orders)] for _rep in range(n_dropouts)
      ]
      probs = conditional_focus_probs(
        model.encoder,
        model.decoder,
        joint,
        features.backbone_coords,
        features.ligand_coords,
        features.ligand_atomic_numbers,
        features.ligand_subbatch_indices,
        period,
        group,
        structure,
        np.asarray(features.sequence_indices),
        np.asarray(features.chi_angles),
        int(focus),
        orders,
        [[None] * n_orders for _ in range(n_dropouts)],
        uniforms,
        scalar=bool(options.proofread_dropout) and scalar_dropout,
        vector=False,
        repack_all=bool(options.repack_all or options.repack_only),
        dropout_key=jax.random.fold_in(item_key, int(focus)),
      )
      focus_probs.append(probs)
    stacked_probs = np.stack(focus_probs, axis=2)
    mean, std, both = reduce_proofread(jnp.asarray(stacked_probs))
    # Alphabet order is canonical. mean_plus_std stays a sum, not a softmax.
    means.append(np.asarray(canonical_logits(mean), dtype=np.float32))
    stds.append(np.asarray(canonical_logits(std), dtype=np.float32))
    plus.append(np.asarray(canonical_logits(both), dtype=np.float32))
    ids.append(np.asarray(features.row_to_resindex)[rows].astype(np.int32))
  if purpose == "score:proofread_unconditional":
    return {
      "proofread_mean": jnp.stack([jnp.asarray(row) for row in means]),
      "residue_ids": jnp.stack([jnp.asarray(row) for row in ids]),
    }
  return {
    "proofread_mean": jnp.stack([jnp.asarray(row) for row in means]),
    "proofread_std": jnp.stack([jnp.asarray(row) for row in stds]),
    "proofread_mean_plus_std": jnp.stack([jnp.asarray(row) for row in plus]),
    "residue_ids": jnp.stack([jnp.asarray(row) for row in ids]),
  }


class _ScoreStages:
  """Teacher-forced score for one batch. Not an ``eqx.Module`` and not jitted.

  The decoder's own ``filter_jit`` owns the traced body. Looping candidates
  here stays on the host, where each sequence is a concrete index array.
  """

  def __init__(
    self,
    model: LASErMPNN,
    purpose: str,
    options: LaserOptions,
    seed: int,
    joint: LaserJointDecode | None = None,
  ) -> None:
    self._joint = joint
    self._model = model
    self._purpose = purpose
    self._options = options
    self._seed = seed

  def __call__(
    self,
    batch: FamilyBatch,
    *,
    chunk_start: int,
    chunk_count: int,
    scalar_dropout: bool,
    dropout_key: jax.Array,
  ) -> Mapping[str, jax.Array]:
    del chunk_start, chunk_count
    prepared = cast("tuple[_Prepared, ...]", batch.arrays["prepared"])
    if self._purpose.startswith("score:proofread_"):
      return _proofread_batch(
        self._model,
        prepared,
        self._options,
        purpose=self._purpose,
        scalar_dropout=scalar_dropout,
        seed=self._seed,
        dropout_key=dropout_key,
        joint=self._joint,
      )
    stacked = jnp.stack([_score_noised(self._model, item, self._purpose) for item in prepared])
    key = "logits" if self._purpose == "score:logits" else "nll"
    payload: dict[str, jax.Array] = {key: stacked}
    if self._options.output_fasta or self._options.output_fasta_only:
      payload["fasta"] = jnp.stack(
        [jnp.asarray(item.canonical_indices[0]) for item in prepared],
      )
    if self._options.output_fasta_only:
      return {"fasta": payload["fasta"]}
    return payload


def backbone_noise_levels(spec: Any) -> tuple[float, ...]:  # noqa: ANN401
  """Every backbone noise level this spec asks for, or ``(0.0,)``.

  Levels share ONE draw (the key ``0x6262`` fold is not indexed by level) scaled
  by the level, so a single-level run is bit-identical to the first-level-only
  behaviour. A noise axis exists in the output iff there are two or more.
  """
  for bundle in getattr(spec, "noise", ()) or ():
    if bundle.feature_type == "backbone" and bundle.enabled and bundle.noise_levels:
      return tuple(float(level) for level in bundle.noise_levels)
  return (0.0,)


def noise_axis_dims(dims: tuple[str, ...], levels: Sequence[float]) -> tuple[str, ...]:
  """Insert ``D_noise`` right after the leading candidate/sample axis when D >= 2."""
  if len(levels) < 2:
    return dims
  return (dims[0], "D_noise", *dims[1:])


def refuse_proofread_noise(spec: Any, purpose: str) -> None:  # noqa: ANN401
  """Proofread reduces over an ensemble of one noised structure: no noise axis exists."""
  levels = backbone_noise_levels(spec)
  if purpose.startswith("score:proofread_") and len(levels) >= 2:
    msg = (
      f"lasermpnn {purpose}: a multi-level backbone_noise sweep ({len(levels)} levels) "
      "has no noise axis on proofread results; pass a single level."
    )
    raise ValueError(msg)


def backbone_noise_level(spec: Any) -> float:  # noqa: ANN401
  """The backbone noise level this spec asks for, or 0.0.

  ``spec.noise`` is a list of ``FeatureNoiseBundle``; ``backbone_noise`` is the
  scalar the caller sets and ``specs.py:361-365`` turns into one. Only the first
  level is used: upstream takes a single ``protein_training_noise`` float, so a
  schedule of several levels has no meaning on this path.
  """
  for bundle in getattr(spec, "noise", ()) or ():
    if bundle.feature_type == "backbone" and bundle.enabled and bundle.noise_levels:
      return float(bundle.noise_levels[0])
  return 0.0


def apply_backbone_noise(
  coords: Float[np.ndarray, "L 5 3"],
  level: float,
  draws: Float[np.ndarray, "L 1 3"] | None = None,
  key: jax.Array | None = None,
) -> Float[np.ndarray, "L 5 3"]:
  """LASEr's backbone noise: round to 2 decimals, then ONE shift per residue.

  Port of ``utils/pdb_dataset.py:411-413``::

      if protein_training_noise > 0.0:
          noised = torch.round(self.backbone_coords, decimals=2) + (
              protein_training_noise * torch.randn((shape[0], 1, 3), ...))

  THE SHAPE IS THE SEMANTICS. The draw is ``(L, 1, 3)`` and broadcasts across
  the atom axis, so every one of a residue's five backbone atoms moves by the
  SAME vector -- a rigid per-residue translation, not independent per-atom
  jitter. Spec 6.3 names iid-per-atom as this knob's NEGATIVE CONTROL precisely
  because the two are easy to confuse and only one is upstream's.

  The rounding is not cosmetic either: it happens BEFORE the shift and so is
  visible in the output even at a noise level small enough to be invisible
  itself.

  ``draws`` exists so a parity test can inject the same normal variates both
  sides; no cross-framework RNG agreement is possible otherwise. With neither
  ``draws`` nor ``key`` the call is a no-op rather than a silent unseeded draw.
  """
  if level <= 0.0:
    return coords
  rounded = np.round(np.asarray(coords), 2)
  if draws is None:
    if key is None:
      return coords
    draws = np.asarray(jax.random.normal(key, (rounded.shape[0], 1, 3)))
  shift = np.asarray(draws, dtype=rounded.dtype)
  if shift.shape != (rounded.shape[0], 1, 3):
    msg = f"backbone noise draws must be (L, 1, 3), got {shift.shape}"
    raise ValueError(msg)
  return rounded + float(level) * shift


def _prepare(path: Path, spec: Any, options: LaserOptions) -> _Prepared:  # noqa: ANN401
  features = featurize(
    path,
    fix_from_bfactor=options.fix_from_bfactor,
    use_water=options.use_water,
    noncanonical_aa_ligand=options.noncanonical_aa_ligand,
    ignore_ligand=options.ignore_ligand,
    dtype=_working_dtype(),
  )
  length = int(features.sequence_indices.shape[0])
  rows = [_letters(sequence) for sequence in _spec_sequences(spec)]
  for index, row in enumerate(rows):
    if int(row.shape[0]) != length:
      msg = f"sequences_to_score[{index}] length {row.shape[0]} != structure length {length}"
      raise ValueError(msg)
  laser = np.stack(rows)
  canonical = _canonical_index(laser)
  variants = tuple(
    _Prepared(
      noised,
      laser,
      canonical,
      decoding_order(
        np.asarray(noised.chain_mask),
        np.asarray(noised.extra_atom_contact_mask),
        seed=int(spec.random_seed),
      ),
    )
    for noised in (
      noised_features(features, spec, level, noise_fold=0) for level in backbone_noise_levels(spec)
    )
  )
  if len(variants) == 1:
    return variants[0]
  return variants[0]._replace(variants=variants)


def noised_features(
  features: LaserFeatures,
  spec: Any,  # noqa: ANN401
  level: float,
  *,
  noise_fold: int = 0,
) -> LaserFeatures:
  """``features`` with LASEr backbone noise at ``level``; ``level <= 0`` is a no-op.

  Keyed off ``random_seed`` so a run is reproducible, and folded with a constant
  so the noise draw cannot coincide with the decoding-order draw, which reads the
  same seed. The level is NOT folded in: every level of a sweep shares one draw.
  ``noise_fold`` separates the tied partner (1) from the primary structure (0).
  """
  if level <= 0.0:
    return features
  base = jax.random.fold_in(jax.random.PRNGKey(int(spec.random_seed)), 0x6262)
  key = base if noise_fold == 0 else jax.random.fold_in(base, noise_fold)
  # LaserFeatures is a frozen dataclass, not a NamedTuple, so dataclasses
  # .replace rather than ._replace.
  return dataclasses.replace(
    features,
    backbone_coords=apply_backbone_noise(features.backbone_coords, level, key=key),
  )


def _spec_sequences(spec: Any) -> tuple[str, ...]:  # noqa: ANN401
  raw = getattr(spec, "sequences_to_score", ())
  return tuple(str(item) for item in raw)


def _set_path(tree: Any, parts: list[str], value: jax.Array) -> Any:  # noqa: ANN401
  head, *rest = parts
  if head.isdigit():
    index = int(head)
    seq = list(tree)
    seq[index] = _set_path(seq[index], rest, value) if rest else value
    return tuple(seq)
  child = _set_path(getattr(tree, head), rest, value) if rest else value
  return eqx.tree_at(lambda obj, name=head: getattr(obj, name), tree, child)


def _assign_state(
  module: Any,  # noqa: ANN401
  state: dict[str, Any],
  prefixes: tuple[str, ...],
  dtype: np.dtype[np.floating],
) -> Any:  # noqa: ANN401
  for key, value in state.items():
    text = str(key)
    if not text.startswith(prefixes):
      continue
    # D_mu is a derived linspace. The f64 laser_score wave leaves it alone
    # so a cast does not fight the encoder's own reconstruction.
    if dtype == np.dtype(np.float64) and text.endswith("D_mu"):
      continue
    array = np.asarray(value.detach().cpu().numpy())
    if np.issubdtype(array.dtype, np.floating):
      array = array.astype(dtype, copy=False)
    module = _set_path(module, text.split("."), jnp.asarray(array))
  return module


def _torch_blob(path: Path) -> dict[str, Any]:
  import torch  # noqa: PLC0415

  blob = torch.load(path, map_location="cpu", weights_only=False)
  if not isinstance(blob, dict):
    msg = f"{path} is not a checkpoint dict"
    raise TypeError(msg)
  return blob


def _graph_from_blob(blob: dict[str, Any]) -> GraphStructure:
  params = blob["params"]
  if not isinstance(params, dict):
    msg = "checkpoint params is not a dict"
    raise TypeError(msg)
  model_params = params["model_params"]
  if not isinstance(model_params, dict):
    msg = "checkpoint model_params is not a dict"
    raise TypeError(msg)
  raw = model_params["graph_structure"]
  if not isinstance(raw, dict):
    msg = "checkpoint graph_structure is not a dict"
    raise TypeError(msg)
  return GraphStructure(
    pr_pr_knn_graph_k=int(raw["pr_pr_knn_graph_k"]),
    lig_pr_knn_graph_k=int(raw["lig_pr_knn_graph_k"]),
    lig_lig_knn_graph_k=int(raw["lig_lig_knn_graph_k"]),
    lig_pr_distance_cutoff=float(raw["lig_pr_distance_cutoff"]),
  )


def _assert_strict_keys(
  module: Any,  # noqa: ANN401
  state: dict[str, Any],
  prefixes: tuple[str, ...],
  dtype: np.dtype[np.floating],
) -> None:
  """Reject a checkpoint key the module cannot store.

  ``D_mu`` is skipped on f64 because the encoder rebuilds that linspace. Other
  prefix keys must name a real field, which is what ``strict_load`` asks for.
  """
  for key in state:
    text = str(key)
    if not text.startswith(prefixes):
      continue
    if dtype == np.dtype(np.float64) and text.endswith("D_mu"):
      continue
    obj: Any = module
    for part in text.split("."):
      if part.isdigit():
        obj = obj[int(part)]
        continue
      if not hasattr(obj, part):
        msg = f"strict_load: checkpoint key {text} is not a model field"
        raise ValueError(msg)
      obj = getattr(obj, part)


def _load_torch(path: Path, *, strict: bool = False) -> LASErMPNN:
  """Build an Equinox LASErMPNN from a torch checkpoint. Torch stays lazy."""
  blob = _torch_blob(path)
  state = blob["model_state_dict"]
  if not isinstance(state, dict):
    msg = "model_state_dict is not a dict"
    raise TypeError(msg)
  graph = _graph_from_blob(blob)
  dtype = _working_dtype()
  period = np.asarray(state["ligand_featurizer.atomic_number_idx_to_period_idx"])
  group = np.asarray(state["ligand_featurizer.atomic_number_idx_to_group_idx"])
  model = LASErMPNN(
    key=jax.random.PRNGKey(0),
    period_index=period.astype(np.int32, copy=False),
    group_index=group.astype(np.int32, copy=False),
    pr_pr_knn_graph_k=graph.pr_pr_knn_graph_k,
    lig_pr_knn_graph_k=graph.lig_pr_knn_graph_k,
    lig_lig_knn_graph_k=graph.lig_lig_knn_graph_k,
    lig_pr_distance_cutoff=graph.lig_pr_distance_cutoff,
    build_hydrogens=_checkpoint_build_hydrogens(blob),
  )
  if strict:
    _assert_strict_keys(model.encoder, state, _ENCODER_PREFIXES, dtype)
    _assert_strict_keys(model.decoder, state, _DECODER_PREFIXES, dtype)
  blank = mark_unsupplied((model.encoder, model.decoder))
  loaded = (
    _assign_state(blank[0], state, _ENCODER_PREFIXES, dtype),
    _assign_state(blank[1], state, _DECODER_PREFIXES, dtype),
  )
  # Not parameters of the checkpoint: a placeholder, and on f64 the linspace ``_assign_state``
  # leaves to the encoder.
  derived = ("dummy_param", "D_mu") if dtype == np.dtype(np.float64) else ("dummy_param",)
  missing = unsupplied_leaves(loaded)
  lacking = [name for name in missing if not name.endswith(derived)]
  if lacking:
    msg = (
      f"{path} lacks {len(lacking)} tensors of the model, which would keep random values: "
      f"{', '.join(lacking[:10])}"
    )
    raise ValueError(msg)
  encoder, decoder = restore_leaves(loaded, (model.encoder, model.decoder), missing)
  require_finite((encoder, decoder), str(path))
  model = eqx.tree_at(lambda module: module.encoder, model, encoder)
  return eqx.tree_at(lambda module: module.decoder, model, decoder)


def _checkpoint_build_hydrogens(blob: dict[str, Any]) -> bool:
  """``model_params['build_hydrogens']``. Absent means heavy atoms only."""
  params = blob.get("params")
  if not isinstance(params, dict):
    return False
  model_params = params.get("model_params")
  if not isinstance(model_params, dict):
    return False
  return bool(model_params.get("build_hydrogens", False))


_CHI_PREFIX = "chi_offset_prediction_layers."
_NO_HEADS = (
  "{path} holds no trained chi-offset heads. They turn each chi bin into an angle and later "
  "residues see that angle, so sampling and score:proofread_conditional cannot run without "
  "them (teacher-forced score:logits, score:nll and score:proofread_unconditional can). The "
  "LASErMPNN files published for aminx 0.6.2 and earlier do not hold them. Load a published "
  "checkpoint by checkpoint_id, or pass model_local_path with the original LASErMPNN .pt or a "
  ".eqx written from it by convert_torch_to_eqx."
)


def _laser_artifact(spec: Any) -> Path:  # noqa: ANN401
  """The weight file a spec names: ``model_local_path``, else the registry or family table."""
  local = getattr(spec, "model_local_path", None)
  if local is not None:
    return Path(str(local))
  artifact = _resolve_driver_checkpoint(spec, "lasermpnn")
  if artifact is None:
    msg = (
      "LaserDriver requires model_local_path, a checkpoint registry entry with sha256, "
      "or a checkpoint_id in the pinned family table (aminx.io.weights.family_checkpoints)"
    )
    raise ValueError(msg)
  return Path(artifact)


def _joint_from_torch(blob: dict[str, Any], path: Path) -> LaserJointDecode:
  """The chi-offset heads of a torch checkpoint. Every head tensor must be there."""
  state = blob["model_state_dict"]
  if not isinstance(state, dict):
    msg = "model_state_dict is not a dict"
    raise TypeError(msg)
  skeleton = LaserJointDecode(key=jax.random.PRNGKey(0))
  dtype = _working_dtype()
  _assert_strict_keys(skeleton, state, (_CHI_PREFIX,), dtype)
  wanted = len(jax.tree_util.tree_leaves(eqx.filter(skeleton, eqx.is_array)))
  found = sum(str(key).startswith(_CHI_PREFIX) for key in state)
  if found != wanted:
    msg = f"{path} has {found} chi-offset head tensors, the model needs {wanted}"
    raise ValueError(msg)
  loaded = _assign_state(skeleton, state, (_CHI_PREFIX,), dtype)
  for new, like in zip(
    jax.tree_util.tree_leaves(eqx.filter(loaded, eqx.is_array)),
    jax.tree_util.tree_leaves(eqx.filter(skeleton, eqx.is_array)),
    strict=True,
  ):
    if new.shape != like.shape:
      msg = f"{path}: chi-offset head tensor of shape {new.shape}, expected {like.shape}"
      raise ValueError(msg)
  require_finite(loaded, f"{path} (chi-offset heads)")
  return cast("LaserJointDecode", loaded)


def load_joint_decode(spec: Any) -> LaserJointDecode:  # noqa: ANN401
  """The trained chi-offset heads of the weights ``spec`` names.

  Parameters
  ----------
  spec : Any
    A sampling or scoring specification.

  Returns
  -------
  LaserJointDecode
    Heads read from the file.

  Raises
  ------
  ValueError
    If the file does not hold them. They are never initialised from a seed.
  """
  path = _laser_artifact(spec)
  if path.suffix.lower() == ".pt":
    return _joint_from_torch(_torch_blob(path), path)
  try:
    _, joint = _read_eqx(path)
  except (EOFError, ValueError, RuntimeError, OSError) as exc:
    msg = f"{path}: the chi-offset heads cannot be read: {exc}"
    raise ValueError(msg) from exc
  if joint is None:
    raise ValueError(_NO_HEADS.format(path=path))
  return joint


def convert_torch_to_eqx(source: Path, out: Path) -> tuple[LASErMPNN, LaserJointDecode]:
  """Write an original LASErMPNN ``.pt`` as ``.eqx``: the model, then the chi-offset heads.

  Parameters
  ----------
  source : Path
    Original torch checkpoint.
  out : Path
    Output ``.eqx``. Its ``.json`` manifest, which the loader reads, is written next to it.

  Returns
  -------
  tuple[LASErMPNN, LaserJointDecode]
    The two trees written.
  """
  trees = (_load_torch(source, strict=True), _joint_from_torch(_torch_blob(source), source))
  eqx.tree_serialise_leaves(out, trees)
  # The loader rebuilds the tree from this manifest; without it the hydrogen slots are dropped.
  written = out if out.suffix else out.with_suffix(".eqx")  # equinox appends a missing suffix
  written.with_suffix(".json").write_text(
    json.dumps(
      {"build_hydrogens": bool(trees[0].build_hydrogens), "chi_offset_heads": True},
      indent=2,
    )
    + "\n",
  )
  return trees


def _is_sample(spec: Any) -> bool:  # noqa: ANN401
  """Sampling specs have no ``output_kind``. Scoring specs always do."""
  return not hasattr(spec, "output_kind")


_log = logging.getLogger(__name__)


def _published_checkpoint_id(path: Path) -> str | None:
  """The id of the pinned LASErMPNN file whose sha256 ``path`` has, if any."""
  digest = hashlib.sha256(path.read_bytes()).hexdigest()
  for cid, entry in family_checkpoints().items():
    if entry.family == "lasermpnn" and entry.sha256 == digest:
      return cid
  return None


def _artifact_build_hydrogens(path: Path) -> bool:
  """``build_hydrogens`` for a serialised artifact, read from its ``.json`` manifest.

  ``build_hydrogens`` is a static field, so ``eqx.tree_serialise_leaves`` does not store it and a
  default skeleton would silently turn it off. Every upstream LASErMPNN checkpoint sets it, so a
  missing manifest is logged loudly rather than treated as a quiet ``False``.
  """
  manifest = path.with_suffix(".json")
  if not manifest.is_file():
    published = _published_checkpoint_id(path)
    if published is not None:
      msg = (
        f"{path} is the published {published} file without its manifest; loading it so would "
        f"drop the hydrogens. Put {manifest.name} next to it, or load it with "
        f"checkpoint_id={published!r}."
      )
      raise ValueError(msg)
    _log.warning(
      "%s has no manifest next to it; loading LASErMPNN with build_hydrogens=False. Upstream "
      "checkpoints set it True, so an artifact written without a manifest may run with the "
      "wrong static field.",
      path,
    )
    return False
  return bool(json.loads(manifest.read_text(encoding="utf-8")).get("build_hydrogens", False))


def _read_eqx(path: Path) -> tuple[LASErMPNN, LaserJointDecode | None]:
  """The model in ``path``, and the chi-offset heads stored after it, if any."""
  skeleton = LASErMPNN(key=jax.random.PRNGKey(0), build_hydrogens=_artifact_build_hydrogens(path))
  with path.open("rb") as stream:
    model = cast("LASErMPNN", eqx.tree_deserialise_leaves(stream, skeleton))
    require_finite(model, str(path))
    if not stream.read(1):
      return model, None
    stream.seek(-1, 1)
    joint = eqx.tree_deserialise_leaves(stream, LaserJointDecode(key=jax.random.PRNGKey(0)))
    if stream.read(1):
      msg = f"{path} holds more than a LASErMPNN model and its chi-offset heads"
      raise ValueError(msg)
  require_finite(joint, f"{path} (chi-offset heads)")
  return model, cast("LaserJointDecode", joint)


def _load_eqx(path: Path) -> LASErMPNN:
  return _read_eqx(path)[0]


class LaserDriver:
  """Score and sample LASErMPNN through the family-driver seam."""

  name = "lasermpnn"
  options_type = LaserOptions
  mpnn_fallback_purposes: frozenset[str] = frozenset()
  design_support = DesignSupport(
    honoured={
      "sample_start": ("sample",),
      "num_samples": ("sample",),
      "temperature": ("sample",),
      "bias": ("sample",),
      "fixed_positions": ("sample",),
      "omit_aa": ("sample",),
      "omit_aa_per_position": ("sample",),
      "backbone_noise": ("sample", "score:*"),
      "laser": ("sample", "score:*"),
    },
    partial={
      "sequences_to_score": Partial(
        ("score:*",),
        "required for every score purpose; proofreading purposes do not use its letters",
      ),
    },
    not_relevant={
      "ligand_conditioning": "ligand atoms in the input file are used unless laser.ignore_ligand",
    },
    refused=(
      *REFUSED_BY_EVERY_DRIVER,
      "residue_numbering",
      "num_samples_per_pdb",
      "fixed_mask",
      "fixed_tokens",
      "tied_positions",
      "ligand_ablation",
      *other_family_blocks("laser"),
    ),
    advice={
      "fixed_mask": "Pass the same positions as 0-based indices in fixed_positions.",
      "tied_positions": "For a two-structure joint decode use laser.tied_second_input.",
      "ligand_ablation": (
        "Remove the ligand_conditioning key, or plan the campaign again without it: a file or "
        "row from an earlier version holds false and did read the ligand. Set laser.ignore_ligand=True only "
        "to leave the ligand out, which changes the results."
      ),
    },
  )

  def refused_design_options(self, spec: Any, purpose: str) -> dict[str, str]:  # noqa: ANN401
    """``ligand_conditioning=True`` contradicts ``laser.ignore_ligand``."""
    del purpose
    if getattr(getattr(spec, "laser", None), "ignore_ligand", False):
      return {"ligand_conditioning": "Unset laser.ignore_ligand to condition on the ligand."}
    return {}

  def handles(self, spec: Any, purpose: str) -> bool:  # noqa: ANN401
    """True for ``sample``, scoring, and both proofread purposes."""
    del spec
    return purpose in _HANDLED

  def load(self, spec: Any) -> LASErMPNN:  # noqa: ANN401
    """Load a converted LASErMPNN. Does not enter inference mode.

    ``model_local_path`` wins. A ``.pt`` path is converted on the fly
    (torch is imported only there). Otherwise the registry artifact is
    loaded, and ``lasermpnn`` entries must carry ``sha256``.
    """
    path = _laser_artifact(spec)
    if path.suffix.lower() == ".pt":
      return _load_torch(path, strict=_strict(spec))
    return _load_eqx(path)

  def mpnn_core(self, model: eqx.Module) -> None:
    """LASErMPNN has no embedded stock MPNN, so there is no fallback core."""
    del model

  def batches(self, spec: Any) -> Iterator[FamilyBatch]:  # noqa: ANN401
    """One structure per batch, featurized by the B0 host port."""
    if _is_sample(spec):
      from aminx.families.laser_mpnn.sample_host import sample_batches  # noqa: PLC0415

      yield from sample_batches(spec)
      return
    options = _options(spec)
    pending: list[tuple[int, str]] = []
    for index, item in enumerate(_inputs(spec)):
      if not isinstance(item, (str, Path)):
        pending.append((index, "lasermpnn_requires_pdb"))
        continue
      try:
        prepared = _prepare(Path(item), spec, options)
      except (LaserInputError, ValueError) as exc:
        pending.append((index, str(exc)))
        continue
      length = int(prepared.features.sequence_indices.shape[0])
      yield FamilyBatch(
        input_indices=(index,),
        arrays={"prepared": (prepared,)},
        skipped=tuple(pending),
        lengths=(length,),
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
    """Structure axis, or samples and temperatures for ``sample``."""
    if purpose == "sample":
      from aminx.families.laser_mpnn.sample_host import sample_axes  # noqa: PLC0415

      return sample_axes(spec, batch)
    del purpose
    specs = [
      AxisSpec(
        name="structures",
        cardinality=max(len(batch.input_indices), 1),
        default_batch_size=1,
        heterogeneous=True,
      ),
    ]
    n_noise = len(backbone_noise_levels(spec))
    if n_noise >= 2:
      specs.append(AxisSpec(name="noise", cardinality=n_noise, default_batch_size=n_noise))
    return specs

  def stages(self, spec: Any, purpose: str, model: eqx.Module) -> FamilyStages:  # noqa: ANN401
    """Per-batch sample, teacher-forced score, or a proofread reduction."""
    if purpose == "sample":
      from aminx.families.laser_mpnn.sample_host import SampleStages  # noqa: PLC0415

      return SampleStages(model, spec)
    joint = load_joint_decode(spec) if purpose == "score:proofread_conditional" else None
    return _ScoreStages(
      cast("LASErMPNN", model),
      purpose,
      _options(spec),
      int(spec.random_seed),
      joint,
    )

  def result_schema(self, spec: Any, purpose: str) -> Mapping[str, SinkArraySpec]:  # noqa: ANN401
    """Per-position arrays. ``L_total`` is sliced by the family runner."""
    if purpose == "sample":
      from aminx.families.laser_mpnn.sample_host import sample_schema  # noqa: PLC0415

      return sample_schema(spec)
    options = _options(spec)
    refuse_proofread_noise(spec, purpose)
    levels = backbone_noise_levels(spec)
    # ``fasta`` is the candidate's own sequence: it does not depend on the noise.
    fasta = {
      "fasta": SinkArraySpec(dims=("N_cand", "L_total"), dtype="int32", attrs={}),
    }
    if purpose == "score:logits":
      body = {
        "logits": SinkArraySpec(
          dims=noise_axis_dims(("N_cand", "L_total", "alphabet"), levels),
          dtype="float32",
          attrs={},
        ),
      }
    elif purpose == "score:nll":
      body = {
        "nll": SinkArraySpec(
          dims=noise_axis_dims(("N_cand", "L_total"), levels),
          dtype="float32",
          attrs={},
        ),
      }
    elif purpose == "score:proofread_unconditional":
      # No candidate axis. Proofreading reads the structure's own sequence, so
      # there is one ensemble per structure, not one per scored candidate.
      # Spec 5.6 is "proofread_mean (R,21)"; the stray N_cand here was copied
      # from the nll/logits block and made the purpose unreachable end to end.
      body = {
        "proofread_mean": SinkArraySpec(dims=("R", "alphabet"), dtype="float32", attrs={}),
        "residue_ids": SinkArraySpec(dims=("R",), dtype="int32", attrs={}),
      }
    elif purpose == "score:proofread_conditional":
      body = {
        "proofread_mean": SinkArraySpec(dims=("R", "alphabet"), dtype="float32", attrs={}),
        "proofread_std": SinkArraySpec(dims=("R", "alphabet"), dtype="float32", attrs={}),
        "proofread_mean_plus_std": SinkArraySpec(
          dims=("R", "alphabet"),
          dtype="float32",
          attrs={},
        ),
        "residue_ids": SinkArraySpec(dims=("R",), dtype="int32", attrs={}),
      }
    else:
      msg = f"lasermpnn does not support {purpose} in v1"
      raise ValueError(msg)
    if options.output_fasta_only:
      return fasta
    if options.output_fasta:
      return {**body, **fasta}
    return body


FAMILY_DRIVERS.register("lasermpnn")(LaserDriver())
