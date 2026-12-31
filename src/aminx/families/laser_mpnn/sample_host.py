"""LASEr ``sample`` body: joint decode, tied decode, and rotamer coordinates.

The scan is ``decode_order`` / ``tied_decode``. This module only builds the
order, the uniform stream, and the result-schema arrays around those calls.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from xtrax.tiling import AxisSpec, BatchPlanner

from aminx.families.laser_mpnn import pdb_sink
from aminx.families.laser_mpnn.driver import (
  CANONICAL_OF_LASER,
  LASER_OF_CANONICAL,
  backbone_noise_levels,
  budget_mask_for,
  decoding_order,
  load_joint_decode,
  noise_axis_dims,
  noised_features,
)
from aminx.families.laser_mpnn.featurize import (
  MAX_PROTONATED_ATOMS,
  LaserFeatures,
  LaserInputError,
  build_rotamers,
  featurize,
)
from aminx.host._sampling_helper import _canonical_structure_id
from aminx.host.design_options import check_positions
from aminx.host.family_driver import FamilyBatch, SinkArraySpec, check_sample_window
from aminx.host.omit_aa_bias import compile_omit_aa_bias, omit_aa_is_active
from aminx.model.laser.encoders import encode_structure
from aminx.model.laser.graphs import GraphStructure, pack_edges, scatter_edge_values
from aminx.model.laser.joint_decode import (
  _disabled_mask,
  _sampling,
  _vmap_scan_residues,
  chi_position_mask,
  decode_order,
)
from aminx.model.laser.tied import tied_decode
from aminx.run.options import LaserOptions

_DRAWS_PER_STEP = 5


class _Sampled(NamedTuple):
  """One structure, the mask the order rule sees, and the optional tied partner."""

  features: LaserFeatures
  chain_mask: np.ndarray
  tied: LaserFeatures | None
  # One plain ``_Sampled`` per noise level when the spec sweeps two or more
  # (spec 261011 N-D5); empty for a single level.
  variants: tuple[_Sampled, ...] = ()


def _x64_enabled() -> bool:
  """Runtime x64 flag. The ty stub for ``jax.config`` does not list it."""
  return bool(getattr(jax.config, "jax_enable_x64", False))


def _options(spec: Any) -> LaserOptions:  # noqa: ANN401
  options = getattr(spec, "laser", None)
  if options is None:
    return LaserOptions()
  return cast("LaserOptions", options)


def _pdb_limit_reason(options: LaserOptions, features: LaserFeatures) -> str | None:
  """Skip reason when the conservative atom bound cannot fit in a PDB, else ``None``.

  The limit constant is read only when a PDB directory is set, so a disabled
  sink never consults it.
  """
  if options.pdb_output_dir is None:
    return None
  bound = int(features.sequence_indices.shape[0]) * (MAX_PROTONATED_ATOMS + 1)
  bound += int(features.ligand_coords.shape[0])
  if bound > pdb_sink._MAX_PDB_ATOMS:  # noqa: SLF001
    return f"pdb_sink: {bound} atoms exceed the PDB limit"
  return None


def _resolve_pdb_dir(spec: Any, options: LaserOptions) -> Path | None:  # noqa: ANN401
  raw = options.pdb_output_dir
  if raw is None:
    return None
  path = Path(raw)
  if path.is_absolute():
    return path
  output_dir = spec.run_spec.io.output_dir
  base = Path.cwd() if output_dir is None else Path(output_dir)
  return base / path


def _pdb_structure_ids(spec: Any) -> tuple[str, ...]:  # noqa: ANN401
  """Stems, with ``_s<input>`` on repeats, unique against every name this run emits.

  A stem that occurs once keeps its name. A repeated stem ``foo`` at index 0
  becomes ``foo_s0``. That collides with an input whose own stem is ``foo_s0``,
  so a taken name gains ``_s1``, ``_s2``, ... until it is unused.
  """
  stems = [_canonical_structure_id(item, index) for index, item in enumerate(_inputs(spec))]
  repeated = {stem for stem in stems if stems.count(stem) > 1}
  used: set[str] = set()
  emitted: list[str] = []
  for index, stem in enumerate(stems):
    base = f"{stem}_s{index}" if stem in repeated else stem
    candidate = base
    bump = 1
    while candidate in used:
      candidate = f"{base}_s{bump}"
      bump += 1
    used.add(candidate)
    emitted.append(candidate)
  return tuple(emitted)


def _inputs(spec: Any) -> list[Any]:  # noqa: ANN401
  raw = spec.inputs
  if isinstance(raw, (str, Path)):
    return [raw]
  return list(raw)


def _working_dtype() -> np.dtype[np.floating]:
  if _x64_enabled():
    return np.dtype(np.float64)
  return np.dtype(np.float32)


def _graph(model: Any) -> GraphStructure:  # noqa: ANN401
  return GraphStructure(
    pr_pr_knn_graph_k=int(model.pr_pr_knn_graph_k),
    lig_pr_knn_graph_k=int(model.lig_pr_knn_graph_k),
    lig_lig_knn_graph_k=int(model.lig_lig_knn_graph_k),
    lig_pr_distance_cutoff=float(model.lig_pr_distance_cutoff),
  )


def _temperatures(spec: Any) -> tuple[float | None, ...]:  # noqa: ANN401
  temps = tuple(spec.run_spec.sampling.temperature)
  if not temps:
    return (None,)
  return tuple(None if value is None else float(value) for value in temps)


def _featurize_one(
  path: Path,
  spec: Any,  # noqa: ANN401
  options: LaserOptions,
  *,
  noise_fold: int,
  level: float | None = None,
) -> LaserFeatures:
  """B0 features plus LASEr backbone noise. Fold 0 matches the score-path key."""
  features = _featurize_raw(path, options)
  return noised_features(
    features,
    spec,
    backbone_noise_levels(spec)[0] if level is None else level,
    noise_fold=noise_fold,
  )


def _featurize_raw(path: Path, options: LaserOptions) -> LaserFeatures:
  return featurize(
    path,
    fix_from_bfactor=options.fix_from_bfactor,
    use_water=options.use_water,
    noncanonical_aa_ligand=options.noncanonical_aa_ligand,
    ignore_ligand=options.ignore_ligand,
    dtype=_working_dtype(),
  )


def _chain_mask(features: LaserFeatures, spec: Any, options: LaserOptions) -> np.ndarray:  # noqa: ANN401
  """LASEr ``chain_mask``: 1 is fixed. ``repack_only`` fixes every row."""
  mask = np.array(features.chain_mask, dtype=bool, copy=True)
  fixed = getattr(spec, "fixed_positions", None)
  if fixed is not None:
    for slot in check_positions(fixed, mask.shape[0], "fixed_positions", "lasermpnn"):
      mask[slot] = True
  if options.repack_only:
    mask[:] = True
  return mask


def _tied_partner(
  options: LaserOptions,
  spec: Any,  # noqa: ANN401
  length: int,
  *,
  level: float | None = None,
) -> LaserFeatures | None:
  if not options.tied_second_input:
    return None
  try:
    partner = _featurize_one(
      Path(options.tied_second_input),
      spec,
      options,
      noise_fold=1,
      level=level,
    )
  except LaserInputError as exc:
    msg = f"tied_second_input: {exc}"
    raise ValueError(msg) from exc
  partner_length = int(partner.sequence_indices.shape[0])
  if partner_length != length:
    msg = f"tied structures must have the same residue count ({length} != {partner_length})"
    raise ValueError(msg)
  return partner


def sample_batches(spec: Any) -> Iterator[FamilyBatch]:  # noqa: ANN401
  """One structure per batch. Tied partners are featurized here, decoded later."""
  options = _options(spec)
  levels = backbone_noise_levels(spec)
  pending: list[tuple[int, str]] = []
  for index, item in enumerate(_inputs(spec)):
    if not isinstance(item, (str, Path)):
      pending.append((index, "lasermpnn_requires_pdb"))
      continue
    try:
      per_level = []
      for level in levels:
        features = _featurize_one(Path(item), spec, options, noise_fold=0, level=level)
        length = int(features.sequence_indices.shape[0])
        per_level.append(
          _Sampled(
            features,
            _chain_mask(features, spec, options),
            _tied_partner(options, spec, length, level=level),
          ),
        )
    except LaserInputError as exc:
      pending.append((index, str(exc)))
      continue
    sampled = per_level[0]
    if len(per_level) > 1:
      sampled = sampled._replace(variants=tuple(per_level))
    limit_reason = _pdb_limit_reason(options, sampled.features)
    if limit_reason is not None:
      pending.append((index, limit_reason))
      continue
    yield FamilyBatch(
      input_indices=(index,),
      arrays={"sampled": (sampled,)},
      skipped=tuple(pending),
      lengths=(length,),
    )
    pending = []
  if pending:
    yield FamilyBatch(
      input_indices=(),
      arrays={"sampled": ()},
      skipped=tuple(pending),
      lengths=(),
    )


def sample_axes(spec: Any, batch: FamilyBatch) -> list[AxisSpec]:  # noqa: ANN401
  """``samples`` and ``temperatures``, planned through ``BatchPlanner``."""
  n_samples = max(int(getattr(spec, "num_samples", 1) or 1), 1)
  n_temp = max(len(_temperatures(spec)), 1)
  specs = [
    AxisSpec(
      name="structures",
      cardinality=max(len(batch.input_indices), 1),
      default_batch_size=1,
      heterogeneous=True,
    ),
    AxisSpec(name="samples", cardinality=n_samples, default_batch_size=n_samples),
    AxisSpec(name="temperatures", cardinality=n_temp, default_batch_size=n_temp),
  ]
  n_noise = len(backbone_noise_levels(spec))
  if n_noise >= 2:
    specs.append(AxisSpec(name="noise", cardinality=n_noise, default_batch_size=n_noise))
  BatchPlanner().plan(specs)
  return specs


def _include_coords(options: LaserOptions) -> bool:
  """Coordinates stand in for the PDB sink. FASTA-only runs omit them."""
  return not options.output_fasta_only


def _include_tied_logits(spec: Any, options: LaserOptions) -> bool:  # noqa: ANN401
  return bool(options.tied_second_input) and bool(getattr(spec, "return_logits", False))


def sample_schema(spec: Any) -> dict[str, SinkArraySpec]:  # noqa: ANN401
  """§5.6 sample channels, with ``D_noise`` after ``N`` when the spec sweeps >= 2 levels."""
  levels = backbone_noise_levels(spec)
  return {
    name: array._replace(dims=noise_axis_dims(array.dims, levels))
    for name, array in _base_sample_schema(spec).items()
  }


def _base_sample_schema(spec: Any) -> dict[str, SinkArraySpec]:  # noqa: ANN401
  """§5.6 sample channels. ``sidechain_coords`` is omitted for FASTA-only runs."""
  options = _options(spec)
  fasta = {
    "fasta": SinkArraySpec(dims=("N", "L_total"), dtype="int32", attrs={}),
  }
  if options.output_fasta_only:
    return fasta
  sequence = SinkArraySpec(dims=("N", "L_total"), dtype="int32", attrs={})
  log_prob = SinkArraySpec(dims=("N", "L_total"), dtype="float32", attrs={})
  chi = SinkArraySpec(dims=("N", "L_total", "4"), dtype="float32", attrs={})
  mask = SinkArraySpec(dims=("N", "L_total", "4"), dtype="bool", attrs={})
  schema: dict[str, SinkArraySpec] = {
    "sequence": sequence,
    "seq_log_prob": log_prob,
    "chi_deg": chi,
    "chi_mask": mask,
  }
  if _include_coords(options):
    schema["sidechain_coords"] = SinkArraySpec(
      dims=("N", "L_total", "atom", "xyz"),
      dtype="float32",
      attrs={},
    )
  if options.tied_second_input:
    schema["seq_log_prob_2"] = log_prob
    schema["chi_deg_2"] = chi
    if _include_coords(options):
      schema["sidechain_coords_2"] = schema["sidechain_coords"]
    if _include_tied_logits(spec, options):
      schema["seq_logits_2"] = SinkArraySpec(
        dims=("N", "L_total", "alphabet"),
        dtype="float32",
        attrs={},
      )
      schema["chi_logits_2"] = SinkArraySpec(
        dims=("N", "L_total", "4", "chi_bin"),
        dtype="float32",
        attrs={},
      )
  if options.output_fasta:
    schema.update(fasta)
  return schema


def _logit_bias(
  spec: Any,  # noqa: ANN401
  chain_mask: np.ndarray,
) -> np.ndarray | None:
  """Canonical omit/bias, then LASEr column order. ``None`` when nothing is set."""
  length = int(chain_mask.shape[0])
  omit = tuple(getattr(spec, "omit_aa", ()) or ())
  per_position = getattr(spec, "omit_aa_per_position", None)
  bias = getattr(spec, "bias", None)
  if bias is None and not omit_aa_is_active(omit, per_position):
    return None
  compiled = compile_omit_aa_bias(
    bias,
    fixed_mask_row=chain_mask.astype(np.float32),
    omit_aa=omit,
    omit_aa_per_position=per_position,
    seq_len=length,
  )
  canonical = np.asarray(compiled, dtype=_working_dtype())
  table = np.asarray(CANONICAL_OF_LASER)
  return canonical[:, table]


def _budget(features: LaserFeatures, options: LaserOptions) -> np.ndarray:
  return budget_mask_for(
    np.asarray(features.resnum_indices),
    features.ss_code,
    np.asarray(features.exposed_mask),
    selection=options.budget_residue_selection,
    constrain_to_exposed_non_ss=bool(options.constrain_ala_gly_to_exposed_non_ss),
  )


def _charged(features: LaserFeatures, options: LaserOptions) -> np.ndarray:
  length = int(features.sequence_indices.shape[0])
  if not options.disable_charged_fs:
    return np.zeros((length,), dtype=bool)
  return np.asarray(features.first_shell_ligand_contact_mask, dtype=bool)


def _draw_dtype() -> jnp.dtype:
  if _x64_enabled():
    return jnp.float64
  return jnp.float32


def _order_and_uniforms(
  spec: Any,  # noqa: ANN401
  chain_mask: np.ndarray,
  contact: np.ndarray,
  key: jax.Array,
  *,
  tied: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
  """Per-sample order from ``decoding_order``, plus the uniform stream decode consumes."""
  injected_order = getattr(spec, "injected_decoding_order", None)
  injected_uniforms = getattr(spec, "injected_uniforms", None)
  order_key, draw_key, chi_key = jax.random.split(key, 3)
  if injected_order is None:
    seed = int(jax.random.randint(order_key, (), 0, np.int32(2**31 - 1)))
    order = decoding_order(chain_mask, contact, seed=seed)
  else:
    order = np.asarray(injected_order, dtype=np.int32)
  length = int(chain_mask.shape[0])
  if injected_uniforms is not None:
    uniforms = np.asarray(injected_uniforms, dtype=np.float64)
    return order, uniforms, None
  draw_dtype = _draw_dtype()
  if tied:
    seq_u = np.asarray(jax.random.uniform(draw_key, (length,), dtype=draw_dtype), dtype=np.float64)
    chi_u = np.asarray(
      jax.random.uniform(chi_key, (length, 4, 2), dtype=draw_dtype),
      dtype=np.float64,
    )
    return order, seq_u, chi_u
  uniforms = np.asarray(
    jax.random.uniform(draw_key, (length * _DRAWS_PER_STEP,), dtype=draw_dtype),
    dtype=np.float64,
  )
  return order, uniforms, None


def _canonical_sequence(laser_index: np.ndarray) -> np.ndarray:
  table = np.asarray(CANONICAL_OF_LASER)
  return table[np.asarray(laser_index, dtype=np.int32)].astype(np.int32, copy=False)


def _token_prob(logits: np.ndarray, laser_index: np.ndarray) -> np.ndarray:
  """``softmax(stored)[sampled]``: the post-min-p probability of the drawn token."""
  probs = jax.nn.softmax(jnp.asarray(logits), axis=-1)
  index = jnp.asarray(laser_index, dtype=jnp.int32)
  picked = jnp.take_along_axis(probs, index[:, None], axis=-1)[:, 0]
  return np.asarray(picked, dtype=np.float32)


def _input_backbone_coords(
  input_heavy: np.ndarray,
  dtype: np.dtype[np.floating],
) -> np.ndarray:
  """``(L, 5, 3)`` backbone in ``[N, CA, CB, C, O]`` order from raw input coordinates.

  Where input ``CB`` is absent (e.g. an input glycine designed to a non-glycine),
  imputes the tetrahedral virtual ``CB`` on the input ``(N, CA, C)`` frame so
  ``build_rotamers`` builds side chains cleanly on the input backbone without NaNs.
  """
  raw = np.asarray(input_heavy, dtype=dtype)
  nitrogen = raw[:, 0]
  ca = raw[:, 1]
  carbon = raw[:, 2]
  oxygen = raw[:, 3]
  input_cb = raw[:, 4]
  bond_c = carbon - ca
  bond_n = ca - nitrogen
  normal = np.cross(bond_n, bond_c)
  scalar = np.dtype(dtype).type
  virtual_cb = (
    scalar(-0.58273431) * normal + scalar(0.56802827) * bond_n - scalar(0.54067466) * bond_c + ca
  )
  has_cb = np.isfinite(input_cb).all(axis=-1, keepdims=True)
  cb = np.where(has_cb, input_cb, virtual_cb)
  return np.stack([nitrogen, ca, cb, carbon, oxygen], axis=1)


def _coords(
  model: Any,  # noqa: ANN401
  features: LaserFeatures,
  chi: np.ndarray,
  sequence: np.ndarray,
  *,
  chain_mask: np.ndarray,
  options: LaserOptions,
) -> np.ndarray:
  dtype = _working_dtype()
  add_h = bool(model.build_hydrogens)
  if not options.keep_fixed_input_coords:
    built = build_rotamers(
      features.backbone_coords,
      np.asarray(chi),
      np.asarray(sequence),
      dtype,
      add_nonrotatable_hydrogens=add_h,
    )
    return np.asarray(built, dtype=np.float32)

  if features.input_heavy_coords is None:
    msg = "keep_fixed_input_coords requires input_heavy_coords on LaserFeatures"
    raise ValueError(msg)
  input_backbone = _input_backbone_coords(np.asarray(features.input_heavy_coords), dtype)
  seq_arr = np.asarray(sequence)
  built = build_rotamers(
    input_backbone,
    np.asarray(chi),
    seq_arr,
    dtype,
    add_nonrotatable_hydrogens=add_h,
  )
  out = np.array(built, dtype=np.float32, copy=True)
  effective_repack = bool(options.repack_all or options.repack_only)
  if effective_repack or bool(options.ignore_chain_mask_zeros):
    return out
  preserve_fixed = np.asarray(chain_mask, dtype=bool) & (
    np.asarray(seq_arr, dtype=np.int64) == np.asarray(features.sequence_indices, dtype=np.int64)
  )
  if not np.any(preserve_fixed):
    return out
  raw_input = features.input_protonated_coords if add_h else features.input_heavy_coords
  if raw_input is None:
    msg = "keep_fixed_input_coords requires input_protonated_coords when build_hydrogens is True"
    raise ValueError(msg)
  out[preserve_fixed] = np.asarray(raw_input, dtype=np.float32)[preserve_fixed]
  return out


class SampleStages:
  """Per-chunk LASEr sample. One structure is decoded once per sample and temperature."""

  def __init__(self, model: Any, spec: Any) -> None:  # noqa: ANN401
    self._model = model
    self._spec = spec
    self._options = _options(spec)
    self._joint = load_joint_decode(spec)
    self._pdb_dir = _resolve_pdb_dir(spec, self._options)
    self._pdb_ids = _pdb_structure_ids(spec)

  def __call__(
    self,
    batch: FamilyBatch,
    *,
    chunk_start: int,
    chunk_count: int,
    scalar_dropout: bool,
    dropout_key: jax.Array,
  ) -> Mapping[str, jax.Array]:
    del scalar_dropout
    check_sample_window(self._spec, chunk_count)
    rows = [
      self._one(item, chunk_start, chunk_count, dropout_key) for item in batch.arrays["sampled"]
    ]
    if self._pdb_dir is not None:
      self._emit_pdbs(batch, rows, chunk_start)
    keys = rows[0].keys()
    return {key: jnp.stack([row[key] for row in rows]) for key in keys}

  def _emit_pdbs(
    self,
    batch: FamilyBatch,
    rows: list[dict[str, np.ndarray]],
    chunk_start: int,
  ) -> None:
    """Write one PDB per design. Reads ``rows`` and leaves them unchanged."""
    n_temp = max(len(_temperatures(self._spec)), 1)
    laser_of = np.asarray(LASER_OF_CANONICAL)
    for index, item in enumerate(batch.arrays["sampled"]):
      produced = rows[index]
      structure_id = self._pdb_ids[int(batch.input_indices[index])]
      sequence = np.asarray(produced["sequence"])
      coords = np.asarray(produced["sidechain_coords"])
      probability = np.asarray(produced["seq_log_prob"], dtype=np.float32)
      if sequence.ndim == 2:
        self._emit_level(
          item.features,
          sequence,
          coords,
          probability,
          structure_id=structure_id,
          chunk_start=chunk_start,
          n_temp=n_temp,
          level=None,
          laser_of=laser_of,
        )
        continue
      if sequence.ndim != 3:
        msg = f"sampled sequence ndim {sequence.ndim} is not 2 or 3"
        raise ValueError(msg)
      for level in range(sequence.shape[1]):
        self._emit_level(
          item.variants[level].features,
          sequence[:, level],
          coords[:, level],
          probability[:, level],
          structure_id=structure_id,
          chunk_start=chunk_start,
          n_temp=n_temp,
          level=level,
          laser_of=laser_of,
        )

  def _emit_level(
    self,
    features: LaserFeatures,
    sequence: np.ndarray,
    coords: np.ndarray,
    probability: np.ndarray,
    *,
    structure_id: str,
    chunk_start: int,
    n_temp: int,
    level: int | None,
    laser_of: np.ndarray,
  ) -> None:
    directory = self._pdb_dir
    if directory is None:
      return
    for local in range(sequence.shape[0]):
      row = chunk_start * n_temp + local
      suffix = f"_n{row:05d}.pdb" if level is None else f"_n{row:05d}_d{level:02d}.pdb"
      pdb_sink.write_sample_pdb(
        features,
        laser_of[sequence[local]],
        coords[local],
        probability[local],
        directory / f"{structure_id}{suffix}",
        structure_id=structure_id,
        provenance=self._options.pdb_provenance,
      )

  def _one(
    self,
    item: _Sampled,
    chunk_start: int,
    chunk_count: int,
    dropout_key: jax.Array,
  ) -> dict[str, np.ndarray]:
    """One level, or every level with the SAME dropout key, noise axis at 1."""
    if not item.variants:
      return self._one_level(item, chunk_start, chunk_count, dropout_key)
    per_level = [
      self._one_level(variant, chunk_start, chunk_count, dropout_key) for variant in item.variants
    ]
    return {key: np.stack([row[key] for row in per_level], axis=1) for key in per_level[0]}

  def _one_level(  # noqa: PLR0915
    self,
    item: _Sampled,
    chunk_start: int,
    chunk_count: int,
    dropout_key: jax.Array,
  ) -> dict[str, np.ndarray]:
    if item.tied is not None:
      return self._one_level_tied(item, chunk_start, chunk_count, dropout_key)
    temperatures = _temperatures(self._spec)
    n_temp = len(temperatures)
    n_samples = chunk_count * n_temp
    if n_samples == 0:
      return {}

    features = item.features
    options = self._options
    model = self._model
    structure = _graph(model)

    # 1. Hoist structure encoding and edge packing ONCE for this level:
    encoded = encode_structure(
      model.encoder,
      features.backbone_coords,
      features.ligand_coords,
      features.ligand_atomic_numbers,
      features.ligand_subbatch_indices,
      np.asarray(model.period_index),
      np.asarray(model.group_index),
      structure,
      protein_loop=True,
    )
    n_res = int(encoded.prot_scalars.shape[0])
    packed_pr = pack_edges(n_res, encoded.pr_pr_idx)
    packed_lp = pack_edges(n_res, encoded.lig_pr_idx)
    pr_edges = scatter_edge_values(n_res, packed_pr, encoded.pr_pr_eattr)
    lp_edges = scatter_edge_values(n_res, packed_lp, encoded.lig_pr_eattr)

    dtype = encoded.prot_scalars.dtype
    scalars = np.asarray(encoded.prot_scalars)
    vectors = np.asarray(encoded.prot_vectors)
    node_s = np.zeros((4, *scalars.shape), dtype=scalars.dtype)
    node_v = np.zeros((4, *vectors.shape), dtype=vectors.dtype)
    node_s[0] = scalars
    node_v[0] = vectors

    mask = np.asarray(item.chain_mask, dtype=bool)
    if options.repack_only:
      mask = np.ones((n_res,), dtype=bool)
    effective_repack = bool(options.repack_all or options.repack_only)

    budget_mask = _budget(features, options)
    charged_mask = _charged(features, options)
    region = (
      np.zeros((n_res,), dtype=bool) if budget_mask is None else np.asarray(budget_mask, dtype=bool)
    )
    charged = (
      np.zeros((n_res,), dtype=bool)
      if charged_mask is None
      else np.asarray(charged_mask, dtype=bool)
    )
    bias = _logit_bias(self._spec, item.chain_mask)
    logit_bias = (
      np.zeros((n_res, 21), dtype=dtype) if bias is None else np.asarray(bias, dtype=dtype)
    )
    disabled = _disabled_mask(tuple(options.disabled_residues))

    # Pre-convert shared tensors to JAX arrays once:
    j_lig_scalars = jnp.asarray(encoded.lig_scalars)
    j_pr_edges = jnp.asarray(pr_edges)
    j_pr_neighbours = jnp.asarray(packed_pr.neighbours)
    j_pr_mask = jnp.asarray(packed_pr.mask)
    j_lp_edges = jnp.asarray(lp_edges)
    j_lp_neighbours = jnp.asarray(packed_lp.neighbours)
    j_lp_mask = jnp.asarray(packed_lp.mask)
    j_input_sequence = jnp.asarray(features.sequence_indices, dtype=jnp.int32)
    j_input_chi = jnp.asarray(features.chi_angles, dtype=dtype)
    j_chain_mask = jnp.asarray(mask)
    j_first_shell = jnp.asarray(features.first_shell_ligand_contact_mask)
    j_budget_mask = jnp.asarray(region)
    j_charged_mask = jnp.asarray(charged)
    j_disabled = jnp.asarray(disabled)
    j_bias = jnp.asarray(logit_bias)
    j_node_s = jnp.asarray(node_s)
    j_node_v = jnp.asarray(node_v)

    sequence: list[np.ndarray] = [None] * n_samples  # type: ignore[list-item]
    seq_log_prob: list[np.ndarray] = [None] * n_samples  # type: ignore[list-item]
    chi_deg: list[np.ndarray] = [None] * n_samples  # type: ignore[list-item]
    chi_mask: list[np.ndarray] = [None] * n_samples  # type: ignore[list-item]
    coords: list[np.ndarray] | None = (
      [None] * n_samples if _include_coords(options) else None  # type: ignore[list-item]
    )

    # Process per temperature group across chunk_count samples:
    for temp_index, temperature in enumerate(temperatures):
      orders_list: list[np.ndarray] = []
      draws_list: list[np.ndarray] = []
      for offset in range(chunk_count):
        flat = (chunk_start + offset) * n_temp + temp_index
        key = jax.random.fold_in(dropout_key, flat)
        order, uniforms, _chi_u = _order_and_uniforms(
          self._spec,
          item.chain_mask,
          np.asarray(features.extra_atom_contact_mask),
          key,
          tied=False,
        )
        draws = np.asarray(uniforms, dtype=np.float64)
        if draws.ndim == 2:
          draws = draws[0]
        if _sampling(temperature, options.chi_temp, options.fs_sequence_temp):
          need = n_res * _DRAWS_PER_STEP
          if int(draws.shape[0]) < need:
            draws = np.pad(draws, (0, need - int(draws.shape[0])))
        else:
          draws = np.asarray(draws if draws.shape[0] else np.zeros((1,), dtype=np.float64))
        orders_list.append(order)
        draws_list.append(draws)

      orders_batch = jnp.stack([jnp.asarray(o, dtype=jnp.int32) for o in orders_list])
      draws_batch = jnp.stack([jnp.asarray(d) for d in draws_list])

      b_seq, b_logits, b_chi_deg, _b_chi_logits, _b_node = _vmap_scan_residues(
        self._joint,
        model.decoder,
        j_lig_scalars,
        j_pr_edges,
        j_pr_neighbours,
        j_pr_mask,
        j_lp_edges,
        j_lp_neighbours,
        j_lp_mask,
        orders_batch,
        j_input_sequence,
        j_input_chi,
        j_chain_mask,
        j_first_shell,
        j_budget_mask,
        j_charged_mask,
        j_disabled,
        j_bias,
        draws_batch,
        j_node_s,
        j_node_v,
        sequence_temperature=temperature,
        chi_temperature=options.chi_temp,
        fs_sequence_temp=options.fs_sequence_temp,
        seq_min_p=float(options.seq_min_p),
        chi_min_p=float(options.chi_min_p),
        ala_budget=int(options.ala_budget),
        gly_budget=int(options.gly_budget),
        ignore_chain_mask_zeros=bool(options.ignore_chain_mask_zeros),
        repack_all=effective_repack,
      )

      b_seq_np = np.asarray(b_seq)
      b_logits_np = np.asarray(b_logits)
      b_chi_deg_np = np.asarray(b_chi_deg, dtype=np.float32)

      for offset in range(chunk_count):
        idx = offset * n_temp + temp_index
        laser_index = b_seq_np[offset]
        sequence[idx] = _canonical_sequence(laser_index)
        seq_log_prob[idx] = _token_prob(b_logits_np[offset], laser_index)
        chi_deg[idx] = b_chi_deg_np[offset]
        chi_mask[idx] = np.asarray(chi_position_mask(laser_index))
        if coords is not None:
          coords[idx] = _coords(
            model,
            features,
            b_chi_deg_np[offset],
            laser_index,
            chain_mask=mask,
            options=options,
          )

    produced: dict[str, np.ndarray] = {
      "sequence": np.stack(sequence),
      "seq_log_prob": np.stack(seq_log_prob),
      "chi_deg": np.stack(chi_deg),
      "chi_mask": np.stack(chi_mask),
    }
    if coords is not None:
      produced["sidechain_coords"] = np.stack(coords)
    if self._options.output_fasta or self._options.output_fasta_only:
      produced["fasta"] = produced["sequence"]
    if self._options.output_fasta_only:
      return {"fasta": produced["fasta"]}
    return produced

  def _one_level_tied(
    self,
    item: _Sampled,
    chunk_start: int,
    chunk_count: int,
    dropout_key: jax.Array,
  ) -> dict[str, np.ndarray]:
    temperatures = _temperatures(self._spec)
    n_temp = len(temperatures)
    sequence: list[np.ndarray] = []
    seq_log_prob: list[np.ndarray] = []
    chi_deg: list[np.ndarray] = []
    chi_mask: list[np.ndarray] = []
    coords: list[np.ndarray] = []
    seq_log_prob_2: list[np.ndarray] = []
    chi_deg_2: list[np.ndarray] = []
    coords_2: list[np.ndarray] = []
    seq_logits_2: list[np.ndarray] = []
    chi_logits_2: list[np.ndarray] = []
    for offset in range(chunk_count):
      for temp_index, temperature in enumerate(temperatures):
        flat = (chunk_start + offset) * n_temp + temp_index
        key = jax.random.fold_in(dropout_key, flat)
        decoded = self._decode(item, temperature, key)
        sequence.append(decoded["sequence"])
        seq_log_prob.append(decoded["seq_log_prob"])
        chi_deg.append(decoded["chi_deg"])
        chi_mask.append(decoded["chi_mask"])
        if "sidechain_coords" in decoded:
          coords.append(decoded["sidechain_coords"])
        if "seq_log_prob_2" in decoded:
          seq_log_prob_2.append(decoded["seq_log_prob_2"])
          chi_deg_2.append(decoded["chi_deg_2"])
        if "sidechain_coords_2" in decoded:
          coords_2.append(decoded["sidechain_coords_2"])
        if "seq_logits_2" in decoded:
          seq_logits_2.append(decoded["seq_logits_2"])
          chi_logits_2.append(decoded["chi_logits_2"])
    produced: dict[str, np.ndarray] = {
      "sequence": np.stack(sequence),
      "seq_log_prob": np.stack(seq_log_prob),
      "chi_deg": np.stack(chi_deg),
      "chi_mask": np.stack(chi_mask),
    }
    if coords:
      produced["sidechain_coords"] = np.stack(coords)
    if seq_log_prob_2:
      produced["seq_log_prob_2"] = np.stack(seq_log_prob_2)
      produced["chi_deg_2"] = np.stack(chi_deg_2)
    if coords_2:
      produced["sidechain_coords_2"] = np.stack(coords_2)
    if seq_logits_2:
      produced["seq_logits_2"] = np.stack(seq_logits_2)
      produced["chi_logits_2"] = np.stack(chi_logits_2)
    if self._options.output_fasta or self._options.output_fasta_only:
      produced["fasta"] = produced["sequence"]
    if self._options.output_fasta_only:
      return {"fasta": produced["fasta"]}
    return produced

  def _decode(
    self,
    item: _Sampled,
    temperature: float | None,
    key: jax.Array,
  ) -> dict[str, np.ndarray]:
    if item.tied is not None:
      return self._decode_tied(item, temperature, key)
    return self._decode_one(item, temperature, key)

  def _decode_one(
    self,
    item: _Sampled,
    temperature: float | None,
    key: jax.Array,
  ) -> dict[str, np.ndarray]:
    features = item.features
    options = self._options
    model = self._model
    order, uniforms, _chi_u = _order_and_uniforms(
      self._spec,
      item.chain_mask,
      np.asarray(features.extra_atom_contact_mask),
      key,
      tied=False,
    )
    decoded = decode_order(
      model.encoder,
      model.decoder,
      self._joint,
      features.backbone_coords,
      features.ligand_coords,
      features.ligand_atomic_numbers,
      features.ligand_subbatch_indices,
      np.asarray(model.period_index),
      np.asarray(model.group_index),
      _graph(model),
      np.asarray(features.sequence_indices),
      np.asarray(features.chi_angles),
      item.chain_mask,
      np.asarray(features.first_shell_ligand_contact_mask),
      order,
      uniforms,
      sequence_temperature=temperature,
      chi_temperature=options.chi_temp,
      fs_sequence_temp=options.fs_sequence_temp,
      seq_min_p=float(options.seq_min_p),
      chi_min_p=float(options.chi_min_p),
      ala_budget=int(options.ala_budget),
      gly_budget=int(options.gly_budget),
      disabled_residues=tuple(options.disabled_residues),
      ignore_chain_mask_zeros=bool(options.ignore_chain_mask_zeros),
      repack_all=bool(options.repack_all),
      repack_only=bool(options.repack_only),
      budget_mask=_budget(features, options),
      charged_mask=_charged(features, options),
      bias=_logit_bias(self._spec, item.chain_mask),
    )
    laser_index = np.asarray(decoded.sequence)
    produced: dict[str, np.ndarray] = {
      "sequence": _canonical_sequence(laser_index),
      "seq_log_prob": _token_prob(np.asarray(decoded.sequence_logits), laser_index),
      "chi_deg": np.asarray(decoded.chi_degrees, dtype=np.float32),
      "chi_mask": np.asarray(chi_position_mask(laser_index)),
    }
    if _include_coords(options):
      produced["sidechain_coords"] = _coords(
        model,
        features,
        np.asarray(decoded.chi_degrees),
        laser_index,
        chain_mask=item.chain_mask,
        options=options,
      )
    return produced

  def _decode_tied(
    self,
    item: _Sampled,
    temperature: float | None,
    key: jax.Array,
  ) -> dict[str, np.ndarray]:
    features = item.features
    partner = item.tied
    if partner is None:
      msg = "tied sample is missing the second structure"
      raise ValueError(msg)
    options = self._options
    model = self._model
    order, seq_u, chi_u = _order_and_uniforms(
      self._spec,
      item.chain_mask,
      np.asarray(features.extra_atom_contact_mask),
      key,
      tied=True,
    )
    if chi_u is None:
      chi_u = np.zeros((int(order.shape[0]), 4, 2), dtype=np.float64)
    # ``tied_decode`` refuses seq_min_p / chi_min_p / fs temp / charged / ignore-zeros.
    decoded = tied_decode(
      model.encoder,
      model.decoder,
      self._joint,
      features.backbone_coords,
      partner.backbone_coords,
      features.ligand_coords,
      partner.ligand_coords,
      features.ligand_atomic_numbers,
      partner.ligand_atomic_numbers,
      features.ligand_subbatch_indices,
      partner.ligand_subbatch_indices,
      np.asarray(model.period_index),
      np.asarray(model.group_index),
      _graph(model),
      np.asarray(features.sequence_indices),
      np.asarray(features.chi_angles),
      np.asarray(partner.chi_angles),
      item.chain_mask,
      order,
      seq_u,
      chi_u,
      sequence_temperature=temperature,
      chi_temperature=options.chi_temp,
      lambda_=float(options.tied_interpolation_lambda),
      repack_all=bool(options.repack_all or options.repack_only),
      disabled_residues=tuple(options.disabled_residues),
      seq_min_p=float(options.seq_min_p),
      chi_min_p=float(options.chi_min_p),
      fs_sequence_temp=options.fs_sequence_temp,
      disable_charged_fs=bool(options.disable_charged_fs),
      ignore_chain_mask_zeros=bool(options.ignore_chain_mask_zeros),
      ala_budget=int(options.ala_budget),
      gly_budget=int(options.gly_budget),
      budget_mask=_budget(features, options),
      bias=_logit_bias(self._spec, item.chain_mask),
    )
    laser_index = np.asarray(decoded.sequence)
    produced: dict[str, np.ndarray] = {
      "sequence": _canonical_sequence(laser_index),
      "seq_log_prob": _token_prob(np.asarray(decoded.sequence_logits_1), laser_index),
      "chi_deg": np.asarray(decoded.chi_degrees_1, dtype=np.float32),
      "chi_mask": np.asarray(chi_position_mask(laser_index)),
      "seq_log_prob_2": _token_prob(np.asarray(decoded.sequence_logits_2), laser_index),
      "chi_deg_2": np.asarray(decoded.chi_degrees_2, dtype=np.float32),
    }
    if _include_coords(options):
      produced["sidechain_coords"] = _coords(
        model,
        features,
        np.asarray(decoded.chi_degrees_1),
        laser_index,
        chain_mask=item.chain_mask,
        options=options,
      )
      produced["sidechain_coords_2"] = _coords(
        model,
        partner,
        np.asarray(decoded.chi_degrees_2),
        laser_index,
        chain_mask=item.chain_mask,
        options=options,
      )
    if _include_tied_logits(self._spec, options):
      produced["seq_logits_2"] = np.asarray(decoded.sequence_logits_2, dtype=np.float32)
      produced["chi_logits_2"] = np.asarray(decoded.chi_logits_2, dtype=np.float32)
    return produced
