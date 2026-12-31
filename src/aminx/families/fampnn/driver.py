"""FAMPNN family driver for ``sample``, ``sidechain_pack``, ``score:nll``, ``score:logits``, ``score:all_muts``, and ``score:multi``.

``sample`` runs :func:`aminx.families.fampnn.sampler.mar_sample_upstream`, the port of upstream
``SeqDenoiser.sample`` (linear-K masked-autoregressive design with 50-step EDM sidechain packing,
psce re-masking, fixed positions, ``restrict_pos_aatype`` masking, and a final repack), across the
3 released checkpoints (``fampnn_0_0``, ``fampnn_0_3``, ``fampnn_0_3_cath``). ``sidechain_pack``
runs :func:`aminx.families.fampnn.sampler.sidechain_pack_upstream` (upstream
``SeqDenoiser.sidechain_pack``). ``score:nll`` / ``score:logits`` mask the whole sequence and all
sidechains and read the sequence head (upstream ``SeqDenoiser.score`` on a fully masked input);
``score:all_muts`` and ``score:multi`` implement upstream ``score_all_muts.py`` and
``score_multi.py``.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from alphex import Policy, convert, known, reindex
from xtrax.tiling import AxisSpec

from aminx.families.fampnn.constants import (
  AMINX_TO_FAMPNN_ARR,
  AMINX_TO_FAMPNN_PERM,
  FAMPNN_ALPHABET,
  FAMPNN_TO_AMINX_ARR,
  NON_BB_IDXS_ARR,
)
from aminx.families.fampnn.convert import convert_fampnn_state_dict
from aminx.families.fampnn.leaf_layout import (
  PUBLISHED_FILES,
  load_leaves_by_name,
  published_leaf_names,
)
from aminx.families.fampnn.model import FAMPNNModel
from aminx.families.fampnn.pdb import read_fampnn_pdb
from aminx.families.fampnn.sampler import (
  PackNoise,
  draw_pack_noise,
  draw_sampler_noise,
  mar_sample_upstream,
  parse_fixed_positions,
  restrict_pos_aatype_from_allowed,
  restrict_pos_aatype_from_omit,
  sidechain_pack_upstream,
  timestep_schedule,
)
from aminx.families.fampnn.scoring import read_mutations_csv, score_all_muts, score_multi
from aminx.host.bucketing import bucket_ladder
from aminx.host.design_options import (
  REFUSED_BY_EVERY_DRIVER,
  DesignSupport,
  Partial,
  other_family_blocks,
)
from aminx.host.family_driver import (
  FAMILY_DRIVERS,
  FamilyBatch,
  FamilyStages,
  SinkArraySpec,
  check_sample_window,
)
from aminx.host.prep import _resolve_driver_checkpoint
from aminx.io.torch_checkpoint import load_restricted_torch_checkpoint
from aminx.io.upstream_pdb import PottsInputError
from aminx.run.options import FAMPNNOptions

_HANDLED: frozenset[str] = frozenset({
  "sample",
  "sidechain_pack",
  "score:nll",
  "score:logits",
  "score:all_muts",
  "score:multi",
})


class FAMPNNPrepared(NamedTuple):
  """Prepared single-structure inputs for FAMPNN scoring and sampling.

  Attributes
  ----------
  atom37_xyz : np.ndarray
    Atom37 coordinates ``(L, 37, 3)``: every recognised atom in the file (side chains included), zero elsewhere.
  atom37_mask : np.ndarray
    Atom37 presence mask ``(L, 37)`` (1 where the file had the atom).
  mask : np.ndarray
    Valid residue mask ``(L,)`` (upstream ``seq_mask``: all ones).
  residue_idx : np.ndarray
    PDB residue numbers plus insertion-code offsets ``(L,)``.
  chain_idx : np.ndarray
    Chain order of first appearance ``(L,)``.
  aatype_aminx : np.ndarray
    Input sequence in Aminx 21-token order ``(L,)``.
  aatype_fampnn : np.ndarray
    Input sequence in FAMPNN 21-token order ``(L,)``.
  missing_atom_mask : np.ndarray | None
    ``(L, 37)``: atoms the residue type has that the file lacks (upstream ``missing_atom_mask``).
  chain_id_mapping : dict[str, int] | None
    Chain letter to ``chain_idx`` (needed to parse ``fixed_pos_seq`` / ``fixed_pos_scn``).
  """

  atom37_xyz: np.ndarray
  atom37_mask: np.ndarray
  mask: np.ndarray
  residue_idx: np.ndarray
  chain_idx: np.ndarray
  aatype_aminx: np.ndarray
  aatype_fampnn: np.ndarray
  missing_atom_mask: np.ndarray | None = None
  chain_id_mapping: dict[str, int] | None = None


def _options(spec: Any) -> FAMPNNOptions:  # noqa: ANN401
  opt = getattr(spec, "fampnn", None)
  if opt is None:
    return FAMPNNOptions()
  return cast("FAMPNNOptions", opt)


_DEFAULT_CHECKPOINT_ID = "fampnn_0_3"

# Spec fields that constrain decoding but that the FAMPNN stages never read. All generic
# SamplingSpecification constraint fields (fixed_positions, fixed_tokens, fixed_mask, bias,
# omit_aa, omit_aa_per_position) are now wired into FAMPNN sampling / scoring (#3120).
_UNSUPPORTED_CONSTRAINT_FIELDS: tuple[str, ...] = ()

_STANDARD_FAMPNN_AA: frozenset[str] = frozenset(FAMPNN_ALPHABET[:20])


def _reject_unsupported_constraints(spec: Any) -> None:  # noqa: ANN401
  """Raise ``ValueError`` if ``spec`` sets a constraint field the FAMPNN driver would drop.

  Raises
  ------
  ValueError
    If any field in ``_UNSUPPORTED_CONSTRAINT_FIELDS`` is set to a non-empty value.
  """
  present = [name for name in _UNSUPPORTED_CONSTRAINT_FIELDS if _is_set(getattr(spec, name, None))]
  if present:
    msg = (
      f"fampnn does not apply {', '.join(present)}; the run would ignore them and return "
      "unconstrained sequences. Unset these fields for fampnn."
    )
    raise ValueError(msg)


def _is_set(value: Any) -> bool:  # noqa: ANN401
  if value is None:
    return False
  if isinstance(value, (tuple, list, set, frozenset, Mapping)):
    return len(value) > 0
  if isinstance(value, (np.ndarray, jax.Array)):
    return value.size > 0
  if isinstance(value, str):
    return len(value) > 0
  return True


def _normalize_omit_aa(spec: Any) -> tuple[str, ...]:  # noqa: ANN401
  if spec is None:
    return ()
  raw = getattr(spec, "omit_aa", ())
  if raw is None:
    return ()
  if isinstance(raw, str):
    return (raw,) if raw else ()
  return tuple(str(token) for token in raw)


def _normalize_omit_aa_per_position(spec: Any) -> dict[int, str] | None:  # noqa: ANN401
  if spec is None:
    return None
  raw = getattr(spec, "omit_aa_per_position", None)
  if raw is None:
    return None
  if not isinstance(raw, Mapping):
    msg = f"omit_aa_per_position must be a Mapping[int, str], got {type(raw).__name__}"
    raise TypeError(msg)
  return {int(pos): str(letters) for pos, letters in raw.items()}


def _parse_fixed_positions_spec(raw: Any, num_l: int | None = None) -> np.ndarray | None:  # noqa: ANN401
  """Parse 0-based integer residue indices from ``spec.fixed_positions``."""
  if raw is None:
    return None
  if isinstance(raw, (str, bytes, Mapping)):
    msg = (
      "fixed_positions expects a 1D sequence of 0-based integer indices; "
      "use fampnn.fixed_pos_seq for chain-range strings like 'A1-10,B5'"
    )
    raise TypeError(msg)
  items: Any = raw
  if isinstance(raw, (set, frozenset)):
    if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in raw):
      msg = "fixed_positions expects 0-based integer residue indices; use fixed_mask for a boolean/binary mask"
      raise ValueError(msg)
    items = sorted(int(x) for x in raw)
  arr = np.asarray(items)
  if arr.ndim != 1:
    msg = f"fixed_positions must be 1D, got shape {arr.shape}"
    raise ValueError(msg)
  if arr.size == 0:
    return np.empty((0,), dtype=np.int32)
  if isinstance(raw, (list, tuple)) and any(isinstance(x, bool) for x in raw):
    msg = "fixed_positions expects 0-based integer residue indices; use fixed_mask for a boolean/binary mask"
    raise ValueError(msg)
  if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
    msg = "fixed_positions expects 0-based integer residue indices; use fixed_mask for a boolean/binary mask"
    raise ValueError(msg)
  idxs = arr.astype(np.int32)
  neg = idxs[idxs < 0]
  if neg.size > 0:
    msg = f"fixed_positions indices must be non-negative, got {neg.tolist()}"
    raise ValueError(msg)
  if num_l is not None:
    oob = idxs[idxs >= num_l]
    if oob.size > 0:
      msg = f"fixed_positions index(es) {oob.tolist()} outside 0..{num_l - 1}"
      raise ValueError(msg)
  return idxs


def _parse_fixed_mask_spec(raw: Any, num_l: int | None = None) -> np.ndarray | None:  # noqa: ANN401
  """Parse a 1D binary/boolean ``(L,)`` mask from ``spec.fixed_mask``."""
  if raw is None:
    return None
  if isinstance(raw, (str, bytes, Mapping)):
    msg = f"fixed_mask must be a 1D boolean or 0/1 array, got {type(raw).__name__}"
    raise TypeError(msg)
  arr = np.asarray(raw)
  if arr.ndim != 1:
    msg = f"fixed_mask must be 1D, got shape {arr.shape}"
    raise ValueError(msg)
  if num_l is not None and arr.shape != (num_l,):
    msg = f"fixed_mask expects shape ({num_l},), got {arr.shape}"
    raise ValueError(msg)
  if arr.dtype == np.bool_:
    return arr.astype(np.float32)
  if not np.issubdtype(arr.dtype, np.number):
    msg = f"fixed_mask must be boolean or numeric 0/1, got dtype {arr.dtype}"
    raise ValueError(msg)
  mask_f = arr.astype(np.float32)
  if not bool(np.all(np.isfinite(mask_f))):
    msg = "fixed_mask values must be finite"
    raise ValueError(msg)
  if not bool(np.all((mask_f == 0.0) | (mask_f == 1.0))):
    msg = "fixed_mask values must be binary (0 or 1)"
    raise ValueError(msg)
  return mask_f


def _parse_fixed_tokens_spec(raw: Any, num_l: int | None = None) -> np.ndarray | None:  # noqa: ANN401
  """Parse a 1D ``(L,)`` integer token array in Aminx/MPNN alphabet from ``spec.fixed_tokens``."""
  if raw is None:
    return None
  if isinstance(raw, (str, bytes, Mapping)):
    msg = f"fixed_tokens expects a 1D integer array in Aminx/MPNN alphabet (0..20), got {type(raw).__name__}"
    raise TypeError(msg)
  if isinstance(raw, (list, tuple)) and any(isinstance(x, bool) for x in raw):
    msg = "fixed_tokens expects integer amino-acid tokens in Aminx/MPNN alphabet (0..20), not booleans"
    raise ValueError(msg)
  arr = np.asarray(raw)
  if arr.ndim != 1:
    msg = f"fixed_tokens must be 1D, got shape {arr.shape}"
    raise ValueError(msg)
  if arr.size > 0 and (arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer)):
    msg = "fixed_tokens expects integer amino-acid tokens in Aminx/MPNN alphabet (0..20)"
    raise ValueError(msg)
  if num_l is not None and arr.shape != (num_l,):
    msg = f"fixed_tokens expects shape ({num_l},), got {arr.shape}"
    raise ValueError(msg)
  return arr.astype(np.int32)


def _parse_bias_aminx_to_fampnn(raw: Any, num_l: int | None = None) -> jax.Array | None:  # noqa: ANN401
  """Validate ``spec.bias`` (``(21,)`` or ``(L, 21)`` in Aminx/MPNN order) and map to FAMPNN order."""
  if raw is None:
    return None
  if isinstance(raw, (str, bytes, Mapping)):
    msg = f"bias must be a numeric array of shape (21,) or (L, 21), got {type(raw).__name__}"
    raise TypeError(msg)
  arr = np.asarray(raw)
  if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
    msg = f"bias must be a numeric array, got dtype {arr.dtype}"
    raise ValueError(msg)
  if arr.ndim not in (1, 2):
    msg = f"bias must be 1D (21,) or 2D (L, 21), got shape {arr.shape}"
    raise ValueError(msg)
  if arr.shape[-1] != 21:
    msg = f"bias last dimension must be 21 (Aminx/MPNN alphabet), got shape {arr.shape}"
    raise ValueError(msg)
  arr_f = arr.astype(np.float32)
  if not bool(np.all(np.isfinite(arr_f))):
    msg = "bias values must be finite"
    raise ValueError(msg)
  if num_l is None:
    return None
  if arr_f.ndim == 1:
    arr_2d = np.broadcast_to(arr_f[None, :], (num_l, 21))
  else:
    if arr_f.shape != (num_l, 21):
      msg = f"bias expects shape (21,) or ({num_l}, 21), got {arr_f.shape}"
      raise ValueError(msg)
    arr_2d = arr_f
  # Map Aminx/MPNN column order (ACDEFGHIKLMNPQRSTVWYX) -> FAMPNN column order (ARNDCQEGHILKMFPSTWYVX).
  return jnp.asarray(
    reindex(arr_2d, known.MPNN_X_21, known.AF_X_21, policy=Policy.RAISE, axes=-1),
    dtype=jnp.float32,
  )


def _validate_omit_aa_early(spec: Any) -> None:  # noqa: ANN401
  omit_aa = _normalize_omit_aa(spec)
  per_pos = _normalize_omit_aa_per_position(spec)
  global_letters = {ch for token in omit_aa for ch in token}
  for letter in global_letters:
    if letter not in FAMPNN_ALPHABET:
      msg = f"omit amino acid {letter!r} is not in FAMPNN_ALPHABET {FAMPNN_ALPHABET!r}"
      raise ValueError(msg)
  if _STANDARD_FAMPNN_AA.issubset(global_letters):
    msg = (
      f"omit_aa omits all 20 standard amino acids ({FAMPNN_ALPHABET[:20]}); "
      "at least one amino acid must remain allowed"
    )
    raise ValueError(msg)
  if per_pos is not None:
    for pos, token in per_pos.items():
      if pos < 0:
        msg = f"omit_aa_per_position key {pos} must be non-negative"
        raise ValueError(msg)
      pos_letters = set(token)
      for letter in pos_letters:
        if letter not in FAMPNN_ALPHABET:
          msg = f"omit amino acid {letter!r} is not in FAMPNN_ALPHABET {FAMPNN_ALPHABET!r}"
          raise ValueError(msg)
      if _STANDARD_FAMPNN_AA.issubset(global_letters | pos_letters):
        msg = (
          f"omit_aa and omit_aa_per_position omit all 20 standard amino acids at position {pos}; "
          "at least one amino acid must remain allowed"
        )
        raise ValueError(msg)


def _validate_spec_constraints_early(spec: Any) -> None:  # noqa: ANN401
  """Shape-agnostic validation of generic constraint fields on ``spec`` before loading/running."""
  _reject_unsupported_constraints(spec)
  raw_fp = getattr(spec, "fixed_positions", None)
  raw_fm = getattr(spec, "fixed_mask", None)
  raw_ft = getattr(spec, "fixed_tokens", None)
  fp_idxs = _parse_fixed_positions_spec(raw_fp, num_l=None)
  fm_mask = _parse_fixed_mask_spec(raw_fm, num_l=None)
  ft_aminx = _parse_fixed_tokens_spec(raw_ft, num_l=None)
  has_selected_pos = (fp_idxs is not None and fp_idxs.size > 0) or (
    fm_mask is not None and bool(np.any(fm_mask > 0.0))
  )
  if ft_aminx is not None and not has_selected_pos:
    msg = "fixed_tokens requires fixed_positions or fixed_mask to select at least one fixed position"
    raise ValueError(msg)
  _parse_bias_aminx_to_fampnn(getattr(spec, "bias", None), num_l=None)
  _validate_omit_aa_early(spec)


def _checkpoint_id(spec: Any) -> str:  # noqa: ANN401
  """Effective FAMPNN checkpoint id: ``spec.checkpoint_id``, else ``spec.fampnn.checkpoint_id``.

  The two fields name the same thing, so a run that sets both must set them equal. A run that sets
  neither gets ``fampnn_0_3``.

  Raises
  ------
  ValueError
    If both are set and differ.
  """
  spec_id = getattr(spec, "checkpoint_id", None)
  options_id = _options(spec).checkpoint_id
  if spec_id is not None and options_id is not None and spec_id != options_id:
    msg = (
      f"conflicting FAMPNN checkpoint ids: spec.checkpoint_id={spec_id!r} but "
      f"spec.fampnn.checkpoint_id={options_id!r}; set one of them, or make them equal"
    )
    raise ValueError(msg)
  return str(spec_id or options_id or _DEFAULT_CHECKPOINT_ID)


def _inputs(spec: Any) -> list[Any]:  # noqa: ANN401
  raw = getattr(spec, "inputs", ())
  if isinstance(raw, (str, Path)):
    return [raw]
  return list(raw)


def _prepare_structure(item: Any) -> FAMPNNPrepared:  # noqa: ANN401
  if isinstance(item, FAMPNNPrepared):
    return item
  if not isinstance(item, (str, Path)):
    raise PottsInputError("fampnn_requires_pdb_or_prepared")
  try:
    st = read_fampnn_pdb(item)
  except ValueError as exc:
    raise PottsInputError(str(exc)) from exc
  num_l = st.aatype.shape[0]
  aatype_fampnn = st.aatype.astype(np.int32)
  return FAMPNNPrepared(
    atom37_xyz=st.atom37_xyz.astype(np.float32),
    atom37_mask=st.atom37_mask.astype(np.float32),
    mask=np.ones((num_l,), dtype=np.float32),
    residue_idx=st.residue_index.astype(np.int32),
    chain_idx=st.chain_index.astype(np.int32),
    aatype_aminx=convert(aatype_fampnn, known.AF_X_21, known.MPNN_X_21, policy=Policy.RAISE),
    aatype_fampnn=aatype_fampnn,
    missing_atom_mask=st.missing_atom_mask.astype(np.float32),
    chain_id_mapping=dict(st.chain_id_mapping),
  )


class _FAMPNNStages:
  """Execution stage callable for FAMPNN scoring and MAR sampling."""

  def __init__(self, model: FAMPNNModel, spec: Any, purpose: str) -> None:  # noqa: ANN401
    """Initialize ``_FAMPNNStages``.

    Parameters
    ----------
    model : FAMPNNModel
      Loaded FAMPNN model.
    spec : Any
      Run or score specification.
    purpose : str
      Execution purpose string.

    Returns
    -------
    None
      Initializes instance state.
    """
    self._model = model
    self._spec = spec
    self._purpose = purpose
    self._options = _options(spec)

  def _run_score(
    self,
    prepared: tuple[FAMPNNPrepared, ...],
  ) -> Mapping[str, jax.Array]:
    """Run ``score:logits`` / ``score:nll`` on prepared structures.

    Conditions on fixed positions (``seq_mask = 1.0`` at positions selected by ``fixed_positions``,
    ``fixed_mask``, or ``fampnn.fixed_pos_seq``, defaulting to all-zero when unset). Positions
    mutated via ``fixed_tokens`` have stale native sidechain atoms masked out and evaluate NLL at
    the mutant token. Spec-level ``(L,)`` constraint arrays apply to single-length (``L``) batches.
    """
    logit_rows: list[jax.Array] = []
    nll_rows: list[jax.Array] = []
    for item in prepared:
      seq_mask_np, _sov, aa_fampnn, aa_aminx, atom37_mask_np, _missing = (
        _resolve_fixed_constraints(item, self._options, self._spec, mode="score")
      )
      out = self._model(
        jnp.asarray(item.atom37_xyz, dtype=jnp.float32),
        jnp.asarray(atom37_mask_np, dtype=jnp.float32),
        jnp.asarray(aa_fampnn, dtype=jnp.int32),
        jnp.asarray(seq_mask_np, dtype=jnp.float32),
        jnp.asarray(item.mask, dtype=jnp.float32),
        jnp.asarray(item.residue_idx, dtype=jnp.int32),
        jnp.asarray(item.chain_idx, dtype=jnp.int32),
      )
      log_probs = jax.nn.log_softmax(out.logits_aminx, axis=-1)
      wt_amx = jnp.asarray(aa_aminx, dtype=jnp.int32)
      picked = jnp.take_along_axis(log_probs, wt_amx[:, None], axis=-1)[:, 0]
      logit_rows.append(out.logits_aminx)
      nll_rows.append(-picked)
    if self._purpose == "score:logits":
      return {"logits": jnp.stack(logit_rows, axis=0)}
    return {"nll": jnp.stack(nll_rows, axis=0)}

  def _run_score_all_muts(
    self,
    prepared: tuple[FAMPNNPrepared, ...],
  ) -> Mapping[str, jax.Array]:
    opt = self._options
    rows: list[jax.Array] = []
    for item in prepared:
      missing = (
        item.missing_atom_mask
        if item.missing_atom_mask is not None
        else np.zeros_like(item.atom37_mask)
      )
      rows.append(
        score_all_muts(
          self._model,
          jnp.asarray(item.atom37_xyz, dtype=jnp.float32),
          jnp.asarray(item.aatype_fampnn, dtype=jnp.int32),
          jnp.asarray(item.mask, dtype=jnp.float32),
          jnp.asarray(missing, dtype=jnp.float32),
          jnp.asarray(item.residue_idx, dtype=jnp.int32),
          jnp.asarray(item.chain_idx, dtype=jnp.int32),
          seq_only=bool(opt.seq_only),
          alphabet="aminx",
        ),
      )
    return {"scores": jnp.stack(rows, axis=0)}

  def _run_score_multi(
    self,
    prepared: tuple[FAMPNNPrepared, ...],
    dropout_key: jax.Array,
    seed: int,
  ) -> Mapping[str, jax.Array]:
    mutations = _resolve_mutations(self._spec)
    opt = self._options
    rows: list[jax.Array] = []
    for idx, item in enumerate(prepared):
      missing = (
        item.missing_atom_mask
        if item.missing_atom_mask is not None
        else np.zeros_like(item.atom37_mask)
      )
      rows.append(
        score_multi(
          self._model,
          jnp.asarray(item.atom37_xyz, dtype=jnp.float32),
          jnp.asarray(item.aatype_fampnn, dtype=jnp.int32),
          jnp.asarray(item.mask, dtype=jnp.float32),
          jnp.asarray(missing, dtype=jnp.float32),
          jnp.asarray(item.residue_idx, dtype=jnp.int32),
          jnp.asarray(item.chain_idx, dtype=jnp.int32),
          mutations,
          seq_only=bool(opt.seq_only),
          num_scn_steps=opt.num_scn_steps,
          scn_timestep_mode=opt.scn_timestep_mode,
          scn_t_start=opt.scn_t_start,
          scn_t_end=opt.scn_t_end,
          step_scale=opt.step_scale,
          s_churn=opt.s_churn,
          s_noise=opt.s_noise,
          s_t_min=opt.s_t_min,
          s_t_max=opt.s_t_max,
          key=jax.random.fold_in(dropout_key, seed + idx),
        ),
      )
    return {"scores": jnp.stack(rows, axis=0)}

  def _run_sidechain_pack(
    self,
    prepared: tuple[FAMPNNPrepared, ...],
    dropout_key: jax.Array,
    seed: int,
  ) -> Mapping[str, jax.Array]:
    num_samples = _pack_num_samples(self._spec)
    opt = self._options
    seq_batches: list[jax.Array] = []
    xyz_batches: list[jax.Array] = []
    psce_batches: list[jax.Array] = []
    for idx, item in enumerate(prepared):
      inputs = _pack_inputs(item, opt, self._spec)
      s_keys = jax.random.split(jax.random.fold_in(dropout_key, seed + idx), num_samples)
      outs = [_pack_one(self._model, inputs, opt, s_key) for s_key in s_keys]
      seq_batches.append(jnp.stack([o[0] for o in outs], axis=0))
      xyz_batches.append(jnp.stack([o[1] for o in outs], axis=0))
      psce_batches.append(jnp.stack([o[2] for o in outs], axis=0))
    return {
      "sequences": jnp.stack(seq_batches, axis=0),
      "packed_atom37_xyz": jnp.stack(xyz_batches, axis=0),
      "psce": jnp.stack(psce_batches, axis=0),
    }

  def __call__(
    self,
    batch: FamilyBatch,
    *,
    chunk_start: int,
    chunk_count: int,
    scalar_dropout: bool,
    dropout_key: jax.Array,
  ) -> Mapping[str, jax.Array]:
    """Execute one FAMPNN batch stage.

    Parameters
    ----------
    batch : FamilyBatch
      Prepared structure batch.
    chunk_start : int
      Chunk start index.
    chunk_count : int
      Number of items in chunk.
    scalar_dropout : bool
      Whether scalar dropout is enabled.
    dropout_key : jax.Array
      PRNG key for sampling.

    Returns
    -------
    Mapping[str, jax.Array]
      Output arrays keyed by sink schema name.
    """
    del scalar_dropout
    prepared = cast("tuple[FAMPNNPrepared, ...]", batch.arrays["prepared"])
    seed = int(getattr(self._spec, "random_seed", 0) or 0)
    if self._purpose in ("score:logits", "score:nll"):
      return self._run_score(prepared)
    if self._purpose == "score:all_muts":
      return self._run_score_all_muts(prepared)
    if self._purpose == "score:multi":
      return self._run_score_multi(prepared, dropout_key, seed)
    if self._purpose == "sidechain_pack":
      return self._run_sidechain_pack(prepared, dropout_key, seed)

    check_sample_window(self._spec, chunk_count)
    temps = _temperatures(getattr(self._spec, "temperature", None))
    opt = self._options

    seq_batches: list[jax.Array] = []
    logit_batches: list[jax.Array] = []
    xyz_batches: list[jax.Array] = []
    psce_batches: list[jax.Array] = []

    for idx, item in enumerate(prepared):
      inputs = _sample_inputs(item, opt, self._spec)
      t_seqs: list[jax.Array] = []
      t_logits: list[jax.Array] = []
      t_xyz: list[jax.Array] = []
      t_psce: list[jax.Array] = []
      for t_idx, temp in enumerate(temps):
        # ``split`` is prefix-stable, so design i has one key however the designs are chunked.
        s_keys = jax.random.split(
          jax.random.fold_in(dropout_key, seed + idx * 100 + t_idx),
          chunk_start + chunk_count,
        )[chunk_start:]
        outs = [_sample_one(self._model, inputs, opt, temp, s_key) for s_key in s_keys]
        t_seqs.append(jnp.stack([o[0] for o in outs], axis=0))
        t_logits.append(jnp.stack([o[1] for o in outs], axis=0))
        t_xyz.append(jnp.stack([o[2] for o in outs], axis=0))
        t_psce.append(jnp.stack([o[3] for o in outs], axis=0))
      seq_batches.append(jnp.stack(t_seqs, axis=1))
      logit_batches.append(jnp.stack(t_logits, axis=1))
      xyz_batches.append(jnp.stack(t_xyz, axis=1))
      psce_batches.append(jnp.stack(t_psce, axis=1))

    return {
      "sequences": jnp.stack(seq_batches, axis=0),
      "logits": jnp.stack(logit_batches, axis=0),
      "packed_atom37_xyz": jnp.stack(xyz_batches, axis=0),
      "psce": jnp.stack(psce_batches, axis=0),
    }


_DEFAULT_TEMPERATURE = 0.1  # seq_design.yaml:20


def _temperatures(raw: Any) -> list[float]:  # noqa: ANN401
  """Sampling temperatures of the spec; upstream's ``temperature: 0.1`` when the spec leaves it unset."""
  if isinstance(raw, (int, float)) and not isinstance(raw, bool):
    return [float(raw)]
  if isinstance(raw, (list, tuple)) and raw:
    return [_DEFAULT_TEMPERATURE if t is None else float(t) for t in raw]
  return [_DEFAULT_TEMPERATURE]


def _pack_num_samples(spec: Any) -> int:  # noqa: ANN401
  raw = getattr(spec, "num_samples_per_pdb", None)
  if raw is None:
    raw = getattr(spec, "num_samples", 1)
  num = int(1 if raw is None else raw)
  if num < 1:
    msg = f"fampnn sidechain_pack requires num_samples >= 1, got {num}"
    raise ValueError(msg)
  return num


def _resolve_mutations(spec: Any) -> list[str]:  # noqa: ANN401
  opt = _options(spec)
  spec_muts = getattr(spec, "mutations", None)
  spec_path = getattr(spec, "mutations_path", None)
  opt_muts = opt.mutations
  opt_path = opt.mutations_path
  if spec_muts is not None and opt_muts is not None:
    spec_norm = (spec_muts,) if isinstance(spec_muts, str) else tuple(str(m) for m in spec_muts)
    opt_norm = (opt_muts,) if isinstance(opt_muts, str) else tuple(str(m) for m in opt_muts)
    if spec_norm != opt_norm:
      msg = (
        f"conflicting FAMPNN mutations: spec.mutations={spec_muts!r} but "
        f"spec.fampnn.mutations={opt_muts!r}; set one of them, or make them equal"
      )
      raise ValueError(msg)
  if spec_path is not None and opt_path is not None and str(spec_path) != str(opt_path):
    msg = (
      f"conflicting FAMPNN mutations_path: spec.mutations_path={spec_path!r} but "
      f"spec.fampnn.mutations_path={opt_path!r}; set one of them, or make them equal"
    )
    raise ValueError(msg)
  raw_muts = spec_muts if spec_muts is not None else opt_muts
  mut_path = spec_path if spec_path is not None else opt_path
  if raw_muts is not None and mut_path is not None:
    msg = "fampnn score:multi: set either 'mutations' or 'mutations_path', not both"
    raise ValueError(msg)
  if raw_muts is not None:
    if isinstance(raw_muts, str):
      return [raw_muts]
    return [str(m) for m in raw_muts]
  if mut_path is not None:
    return read_mutations_csv(mut_path)
  msg = "fampnn score:multi requires 'mutations' or 'mutations_path'"
  raise ValueError(msg)


def _restrict_values_equal(a: Any, b: Any) -> bool:  # noqa: ANN401
  if isinstance(a, Mapping) and isinstance(b, Mapping):
    return {
      int(k): str(v) if isinstance(v, str) else tuple(str(ch) for ch in v)
      for k, v in a.items()
    } == {
      int(k): str(v) if isinstance(v, str) else tuple(str(ch) for ch in v)
      for k, v in b.items()
    }
  if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)) and len(a) == 2 and len(b) == 2:
    return bool(
      np.array_equal(np.asarray(a[0], dtype=np.float32), np.asarray(b[0], dtype=np.float32))
      and np.array_equal(np.asarray(a[1], dtype=np.float32), np.asarray(b[1], dtype=np.float32)),
    )
  return False


def _resolve_explicit_restrict_pos_aatype(
  spec: Any,  # noqa: ANN401
  num_l: int,
) -> tuple[jax.Array, jax.Array] | None:
  spec_raw = getattr(spec, "restrict_pos_aatype", None)
  opt_raw = _options(spec).restrict_pos_aatype
  if (
    spec_raw is not None
    and opt_raw is not None
    and not _restrict_values_equal(spec_raw, opt_raw)
  ):
    msg = (
      "conflicting FAMPNN restrict_pos_aatype on spec and spec.fampnn; "
      "set one of them, or make them equal"
    )
    raise ValueError(msg)
  raw = spec_raw if spec_raw is not None else opt_raw
  if raw is None:
    return None
  if isinstance(raw, Mapping):
    return restrict_pos_aatype_from_allowed(num_l, raw)
  if not isinstance(raw, (tuple, list)) or len(raw) != 2:
    msg = (
      "restrict_pos_aatype must be a (restrict_pos_mask, allowed_aatype_mask) pair "
      "or a Mapping[int, str]"
    )
    raise ValueError(msg)
  pos_mask = np.asarray(raw[0], dtype=np.float32)
  allowed_mask = np.asarray(raw[1], dtype=np.float32)
  if pos_mask.shape != (num_l,) or allowed_mask.shape != (num_l, 21):
    msg = (
      f"restrict_pos_aatype expects shapes ({num_l},) and ({num_l}, 21), "
      f"got {pos_mask.shape} and {allowed_mask.shape}"
    )
    raise ValueError(msg)
  restricted = pos_mask == 1.0
  if np.any(restricted):
    standard_allowed = np.sum(allowed_mask[:, :20] > 0.0, axis=-1)
    bad = np.flatnonzero(restricted & (standard_allowed <= 0))
    if bad.size > 0:
      msg = (
        f"restrict_pos_aatype disallows all 20 standard amino acids at position(s) {bad.tolist()}"
      )
      raise ValueError(msg)
  return jnp.asarray(pos_mask, dtype=jnp.float32), jnp.asarray(allowed_mask, dtype=jnp.float32)


def _resolve_restrict_pos_aatype(
  spec: Any,  # noqa: ANN401
  num_l: int,
) -> tuple[jax.Array, jax.Array] | None:
  """Resolve and compose ``restrict_pos_aatype`` with ``omit_aa`` / ``omit_aa_per_position``."""
  if spec is None:
    return None
  explicit = _resolve_explicit_restrict_pos_aatype(spec, num_l)
  omit = restrict_pos_aatype_from_omit(
    num_l,
    omit_aa=_normalize_omit_aa(spec),
    omit_aa_per_position=_normalize_omit_aa_per_position(spec),
  )
  if explicit is None:
    return omit
  if omit is None:
    return explicit
  pos_e = np.asarray(explicit[0], dtype=np.float32)
  allow_e = np.asarray(explicit[1], dtype=np.float32)
  pos_o = np.asarray(omit[0], dtype=np.float32)
  allow_o = np.asarray(omit[1], dtype=np.float32)
  eff_e = np.where(pos_e[:, None] == 1.0, allow_e, 1.0)
  eff_o = np.where(pos_o[:, None] == 1.0, allow_o, 1.0)
  pos_c = np.maximum(pos_e, pos_o)
  allow_c = (eff_e * eff_o).astype(np.float32)
  restricted = pos_c == 1.0
  if np.any(restricted):
    standard_allowed = np.sum(allow_c[:, :20] > 0.0, axis=-1)
    bad = np.flatnonzero(restricted & (standard_allowed <= 0))
    if bad.size > 0:
      msg = (
        "restrict_pos_aatype combined with omit_aa/omit_aa_per_position disallows all 20 "
        f"standard amino acids at position(s) {bad.tolist()}"
      )
      raise ValueError(msg)
  return jnp.asarray(pos_c, dtype=jnp.float32), jnp.asarray(allow_c, dtype=jnp.float32)


def _parse_opt_fixed_masks(
  item: FAMPNNPrepared,
  opt: FAMPNNOptions,
) -> tuple[np.ndarray, np.ndarray]:
  num_l = int(item.atom37_xyz.shape[0])
  chain_map = item.chain_id_mapping or {}
  opt_seq_mask = np.zeros((num_l,), dtype=np.float32)
  if opt.fixed_pos_seq:
    opt_seq_mask[parse_fixed_positions(opt.fixed_pos_seq, chain_map, item.residue_idx, item.chain_idx)] = 1.0
  sov = np.zeros((num_l,), dtype=np.float32)
  if opt.fixed_pos_scn:
    sov[parse_fixed_positions(opt.fixed_pos_scn, chain_map, item.residue_idx, item.chain_idx)] = 1.0
  return opt_seq_mask, sov


def _resolve_fixed_tokens_override(
  item: FAMPNNPrepared,
  opt_seq_mask: np.ndarray,
  spec_seq_mask: np.ndarray,
  ft_aminx: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
  aa_fampnn = np.array(item.aatype_fampnn, dtype=np.int32, copy=True)
  aa_aminx = np.array(item.aatype_aminx, dtype=np.int32, copy=True)
  if ft_aminx is None:
    return aa_fampnn, aa_aminx
  spec_fixed = spec_seq_mask > 0.0
  invalid = spec_fixed & ((ft_aminx < 0) | (ft_aminx >= 21))
  if bool(np.any(invalid)):
    bad = np.flatnonzero(invalid).tolist()
    msg = f"fixed_tokens must be in [0, 20] (Aminx/MPNN alphabet) at fixed position(s) {bad}"
    raise ValueError(msg)
  ft_fampnn = np.asarray(AMINX_TO_FAMPNN_PERM, dtype=np.int32)[np.clip(ft_aminx, 0, 20)]
  overlap = (opt_seq_mask > 0.0) & spec_fixed
  if bool(np.any(overlap)):
    conflicts = np.flatnonzero(overlap & (ft_fampnn != item.aatype_fampnn))
    if conflicts.size > 0:
      msg = (
        f"conflicting fixed sequence constraints at position(s) {conflicts.tolist()}: "
        "fampnn.fixed_pos_seq holds the native residue while fixed_tokens specifies a different "
        "amino acid"
      )
      raise ValueError(msg)
  aa_fampnn[spec_fixed] = ft_fampnn[spec_fixed]
  aa_aminx[spec_fixed] = ft_aminx[spec_fixed]
  return aa_fampnn, aa_aminx


def _resolve_fixed_constraints(
  item: FAMPNNPrepared,
  opt: FAMPNNOptions,
  spec: Any,  # noqa: ANN401
  *,
  mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Resolve ``fixed_pos_seq``, ``fixed_pos_scn``, ``fixed_positions``, ``fixed_mask``, and ``fixed_tokens``.

  Notes
  -----
  - In ``mode="packing"`` (``sidechain_pack``), partial selectors restrict packing to the selected
    sequence positions and leave unfixed residues as ``X`` with empty sidechains (matching upstream
    FAMPNN ``override_masks``). An empty selector (unset, ``fixed_positions=[]``, or all-zero
    ``fixed_mask``) defaults to ``aov = 1`` so all native residues are packed.
  - In ``mode="score"``, fixed positions (including ``fixed_pos_seq``) set ``seq_mask = 1.0``
    (defaulting to all-zero when unset); mutated ``fixed_tokens`` sites zero stale native sidechain
    atoms in ``atom37_mask`` and evaluate NLL at the mutant token.
  - Spec-level ``(L,)`` / ``(L, 21)`` constraint arrays (``fixed_mask``, ``fixed_tokens``, ``bias``)
    apply to single-length (``L``) batches.

  Returns ``(aov, sov, aatype_fampnn, aatype_aminx, atom37_mask, missing_atom_mask)``.
  """
  num_l = int(item.atom37_xyz.shape[0])
  opt_seq_mask, sov = _parse_opt_fixed_masks(item, opt)

  raw_fp = None if spec is None else getattr(spec, "fixed_positions", None)
  raw_fm = None if spec is None else getattr(spec, "fixed_mask", None)
  raw_ft = None if spec is None else getattr(spec, "fixed_tokens", None)

  fp_idxs = _parse_fixed_positions_spec(raw_fp, num_l=num_l)
  fm_mask = _parse_fixed_mask_spec(raw_fm, num_l=num_l)
  ft_aminx = _parse_fixed_tokens_spec(raw_ft, num_l=num_l)

  spec_seq_mask = np.zeros((num_l,), dtype=np.float32)
  if fp_idxs is not None and fp_idxs.size > 0:
    spec_seq_mask[fp_idxs] = 1.0
  if fm_mask is not None:
    spec_seq_mask = np.maximum(spec_seq_mask, fm_mask)

  if ft_aminx is not None and not bool(np.any(spec_seq_mask > 0.0)):
    msg = "fixed_tokens requires fixed_positions or fixed_mask to select at least one fixed position"
    raise ValueError(msg)

  aa_fampnn, aa_aminx = _resolve_fixed_tokens_override(item, opt_seq_mask, spec_seq_mask, ft_aminx)

  if mode == "packing":
    has_selector = bool(opt.fixed_pos_seq) or bool(np.any(spec_seq_mask > 0.0))
    aov = np.maximum(opt_seq_mask, spec_seq_mask) if has_selector else np.ones((num_l,), dtype=np.float32)
  else:
    aov = np.maximum(opt_seq_mask, spec_seq_mask)

  mutated = (aov > 0.0) & (aa_fampnn != item.aatype_fampnn)
  if mode in ("seq_design", "packing"):
    if bool(np.any(sov > aov)):
      msg = "Sidechain cannot be fixed at any positions where sequence is not fixed (fixed_pos_scn must lie inside fixed_pos_seq)"
      raise ValueError(msg)
    mutated_scn = (sov > 0.0) & mutated
    if bool(np.any(mutated_scn)):
      msg = (
        f"Sidechain cannot be fixed at position(s) {np.flatnonzero(mutated_scn).tolist()} "
        "where fixed_tokens overrides the native residue identity"
      )
      raise ValueError(msg)

  atom37_mask_eff = np.array(item.atom37_mask, dtype=np.float32, copy=True)
  missing_base = item.missing_atom_mask if item.missing_atom_mask is not None else np.zeros_like(item.atom37_mask)
  missing_eff = np.array(missing_base, dtype=np.float32, copy=True)
  if bool(np.any(mutated)):
    mut_idx = np.flatnonzero(mutated)
    scn_idxs = np.asarray(NON_BB_IDXS_ARR)
    if mode == "score":
      atom37_mask_eff[np.ix_(mut_idx, scn_idxs)] = 0.0
    missing_eff[np.ix_(mut_idx, scn_idxs)] = 0.0

  return aov, sov, aa_fampnn, aa_aminx, atom37_mask_eff, missing_eff


def _structure_inputs(
  item: FAMPNNPrepared,
  opt: FAMPNNOptions,
  spec: Any = None,  # noqa: ANN401
  *,
  mode: str,
) -> dict[str, Any]:
  """Device arrays and override masks for one structure (``get_override_masks``)."""
  num_l = item.atom37_xyz.shape[0]
  aov, sov, aa_fampnn, _aa_aminx, _atom37_mask, missing = _resolve_fixed_constraints(
    item, opt, spec, mode=mode,
  )
  xyz = jnp.asarray(item.atom37_xyz, dtype=jnp.float32)
  return {
    "x": xyz,
    "aatype": jnp.asarray(aa_fampnn, dtype=jnp.int32),
    "valid": jnp.asarray(item.mask, dtype=jnp.float32),
    "missing": jnp.asarray(missing, dtype=jnp.float32),
    "residue_idx": jnp.asarray(item.residue_idx, dtype=jnp.int32),
    "chain_idx": jnp.asarray(item.chain_idx, dtype=jnp.int32),
    "aov": jnp.asarray(aov, dtype=jnp.float32),
    "sov": jnp.asarray(sov, dtype=jnp.float32),
    "num_l": num_l,
  }


def _sample_inputs(
  item: FAMPNNPrepared,
  opt: FAMPNNOptions,
  spec: Any = None,  # noqa: ANN401
) -> dict[str, Any]:
  """Device arrays and override masks for one structure (``get_override_masks``, ``mode="seq_design"``)."""
  inputs = _structure_inputs(item, opt, spec, mode="seq_design")
  num_l = int(inputs["num_l"])
  inputs["restrict_pos_aatype"] = _resolve_restrict_pos_aatype(spec, num_l)
  raw_bias = None if spec is None else getattr(spec, "bias", None)
  inputs["bias"] = _parse_bias_aminx_to_fampnn(raw_bias, num_l=num_l)
  return inputs


def _pack_inputs(
  item: FAMPNNPrepared,
  opt: FAMPNNOptions,
  spec: Any = None,  # noqa: ANN401
) -> dict[str, Any]:
  """Device arrays and override masks for sidechain packing (``get_override_masks``, ``mode="packing"``)."""
  return _structure_inputs(item, opt, spec, mode="packing")


@eqx.filter_jit
def _sample_core(
  model: FAMPNNModel,
  arrays: dict[str, jax.Array],
  noise: Any,  # noqa: ANN401
  timesteps: jax.Array,
  timesteps_scn: jax.Array,
  cfg: tuple,
  restrict_pos_aatype: tuple[jax.Array, jax.Array] | None,
  bias: jax.Array | None = None,
) -> Any:  # noqa: ANN401
  temperature, seq_only, repack_last, psce_threshold, step_scale, s_churn, s_noise, s_t_min, s_t_max = cfg
  return mar_sample_upstream(
    model,
    arrays["x"],
    arrays["aatype"],
    arrays["valid"],
    arrays["missing"],
    arrays["residue_idx"],
    arrays["chain_idx"],
    timesteps,
    noise,
    temperature=temperature,
    seq_only=seq_only,
    repack_last=repack_last,
    psce_threshold=psce_threshold,
    aatype_override_mask=arrays["aov"],
    scn_override_mask=arrays["sov"],
    restrict_pos_aatype=restrict_pos_aatype,
    bias=bias,
    timesteps_scn=timesteps_scn,
    step_scale=step_scale,
    s_churn=s_churn,
    s_noise=s_noise,
    s_t_min=s_t_min,
    s_t_max=s_t_max,
    conf_min_bin=model.conf_min_bin,
    conf_max_bin=model.conf_max_bin,
  )


@eqx.filter_jit
def _pack_core(
  model: FAMPNNModel,
  arrays: dict[str, jax.Array],
  noise: PackNoise,
  timesteps_scn: jax.Array,
  cfg: tuple,
) -> Any:  # noqa: ANN401
  step_scale, s_churn, s_noise, s_t_min, s_t_max = cfg
  return sidechain_pack_upstream(
    model,
    arrays["x"],
    arrays["aatype"],
    arrays["valid"],
    arrays["missing"],
    arrays["residue_idx"],
    arrays["chain_idx"],
    noise,
    aatype_override_mask=arrays["aov"],
    scn_override_mask=arrays["sov"],
    timesteps_scn=timesteps_scn,
    step_scale=step_scale,
    s_churn=s_churn,
    s_noise=s_noise,
    s_t_min=s_t_min,
    s_t_max=s_t_max,
    conf_min_bin=model.conf_min_bin,
    conf_max_bin=model.conf_max_bin,
  )


def _sample_one(
  model: FAMPNNModel,
  inputs: dict[str, Any],
  opt: FAMPNNOptions,
  temperature: float,
  key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """One designed sample: ``(sequence, log seq_probs, atom37 xyz, psce)`` in Aminx token order / Atom37 layout."""
  num_l = int(inputs["num_l"])
  noise = draw_sampler_noise(
    key,
    num_l,
    opt.num_seq_steps,
    opt.num_scn_steps,
    repack_last=opt.repack_last,
    s_churn=opt.s_churn,
  )
  ts = timestep_schedule(opt.seq_timestep_mode, opt.num_seq_steps, opt.seq_t_start, opt.seq_t_end)
  ts_scn = timestep_schedule(opt.scn_timestep_mode, opt.num_scn_steps, opt.scn_t_start, opt.scn_t_end)
  cfg = (
    float(temperature),
    bool(opt.seq_only),
    bool(opt.repack_last),
    None if opt.psce_threshold is None else float(opt.psce_threshold),
    float(opt.step_scale),
    float(opt.s_churn),
    float(opt.s_noise),
    float(opt.s_t_min),
    float(opt.s_t_max),
  )
  arrays = {k: v for k, v in inputs.items() if k not in ("num_l", "restrict_pos_aatype", "bias")}
  res = _sample_core(
    model,
    arrays,
    noise,
    ts,
    ts_scn,
    cfg,
    inputs.get("restrict_pos_aatype"),
    inputs.get("bias"),
  )
  seq_aminx = FAMPNN_TO_AMINX_ARR[jnp.clip(res.aatype_final, 0, 20)]
  # logits: log of the unscaled distribution each residue was drawn from (aux["seq_probs"], sd_model.py:252)
  probs = res.seq_probs[:, jnp.asarray(AMINX_TO_FAMPNN_ARR)]
  logits_aminx = jnp.log(jnp.maximum(probs, 1e-30))
  psce37 = jnp.zeros((num_l, 37), dtype=res.psce.dtype).at[:, NON_BB_IDXS_ARR].set(res.psce)
  return seq_aminx, logits_aminx, res.x_final, psce37


def _pack_one(
  model: FAMPNNModel,
  inputs: dict[str, Any],
  opt: FAMPNNOptions,
  key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """One packed sample: ``(sequence, atom37 xyz, psce)`` in Aminx token order / Atom37 layout."""
  num_l = int(inputs["num_l"])
  noise = draw_pack_noise(key, num_l, opt.num_scn_steps, s_churn=opt.s_churn)
  ts_scn = timestep_schedule(opt.scn_timestep_mode, opt.num_scn_steps, opt.scn_t_start, opt.scn_t_end)
  cfg = (
    float(opt.step_scale),
    float(opt.s_churn),
    float(opt.s_noise),
    float(opt.s_t_min),
    float(opt.s_t_max),
  )
  arrays = {k: v for k, v in inputs.items() if k != "num_l"}
  res = _pack_core(model, arrays, noise, ts_scn, cfg)
  seq_aminx = FAMPNN_TO_AMINX_ARR[jnp.clip(res.aatype_final, 0, 20)]
  psce37 = jnp.zeros((num_l, 37), dtype=res.psce.dtype).at[:, NON_BB_IDXS_ARR].set(res.psce)
  return seq_aminx, res.x_final, psce37


def _load_fampnn_eqx(path: Path, checkpoint_id: str) -> FAMPNNModel:
  is_cath = "cath" in checkpoint_id or "cath" in path.name
  has_conf = not is_cath
  meta: dict[str, Any] = {}
  base_path = Path(str(path).removesuffix(".zst"))
  manifest_path = base_path.with_suffix(".manifest.json")
  if manifest_path.is_file():
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    has_conf = bool(meta.get("has_confidence", has_conf))
  skeleton = FAMPNNModel(
    has_confidence=has_conf,
    num_encoder_layers=int(meta.get("num_encoder_layers", 3 if is_cath else 5)),
    num_decoder_layers=int(meta.get("num_decoder_layers", 3 if is_cath else 5)),
    use_sidechain_features=bool(meta.get("use_sidechain_features", True)),
    num_gvp_layers=int(meta.get("num_gvp_layers", 3 if is_cath else 5)),
    gvp_w_out_mode=str(meta.get("gvp_w_out_mode", "linear" if is_cath else "gvp")),
    gvp_rotate_out=bool(meta.get("gvp_rotate_out", is_cath)),
    has_w_out=bool(meta.get("has_w_out", True)),
    scn_depth=int(meta.get("scn_depth", 4)),
    has_f_embedder=bool(meta.get("has_f_embedder", True)),
    conf_num_bins=int(meta.get("conf_num_bins", 50)),
    conf_has_upstream_heads=bool(meta.get("conf_has_upstream_heads", True)),
    scn_sigma_data=float(meta.get("scn_sigma_data", 0.6399999856948853)),
    edm_s_min=float(meta.get("edm_s_min", 0.01)),
    edm_s_max=float(meta.get("edm_s_max", 80.0)),
    edm_rho=float(meta.get("edm_rho", 7.0)),
    conf_min_bin=float(meta.get("conf_min_bin", 0.0)),
    conf_max_bin=float(meta.get("conf_max_bin", 4.0)),
    key=jax.random.PRNGKey(0),
  )
  data = path.read_bytes()
  published = PUBLISHED_FILES.get(hashlib.sha256(data).hexdigest())
  if path.suffix == ".zst":
    import zstandard as zstd  # noqa: PLC0415

    data = zstd.ZstdDecompressor().decompress(data)
  if published is not None:
    return load_leaves_by_name(
      data,
      skeleton,
      published_leaf_names(published.layout),
      digest=published.digest,
    )
  if "leaf_names" in meta:
    return load_leaves_by_name(data, skeleton, meta["leaf_names"], digest=meta["leaf_digest"])
  stream = io.BytesIO(data)
  model = cast("FAMPNNModel", eqx.tree_deserialise_leaves(stream, skeleton))
  if stream.read(1):
    msg = f"{path} holds more leaves than the {checkpoint_id} model; refusing to load part of it"
    raise ValueError(msg)
  return model


def _load_fampnn_torch(path: Path) -> FAMPNNModel:
  raw = load_restricted_torch_checkpoint(path)
  return convert_fampnn_state_dict(raw)


class FAMPNNDriver:
  """FamilyDriver implementation for the FAMPNN model family."""

  name = "fampnn"
  options_type = FAMPNNOptions
  mpnn_fallback_purposes: frozenset[str] = frozenset()
  design_support = DesignSupport(
    honoured={
      "sample_start": ("sample",),
      "num_samples": ("sample", "sidechain_pack"),
      "num_samples_per_pdb": ("sidechain_pack",),
      "temperature": ("sample",),
      "bias": ("sample",),
      "fixed_positions": ("sample", "sidechain_pack", "score:nll", "score:logits"),
      "fixed_mask": ("sample", "sidechain_pack", "score:nll", "score:logits"),
      "fixed_tokens": ("sample", "sidechain_pack", "score:nll", "score:logits"),
      "omit_aa": ("sample",),
      "omit_aa_per_position": ("sample",),
      "fampnn": ("sample", "sidechain_pack", "score:*"),
    },
    partial={
      "sequences_to_score": Partial(
        ("score:*",),
        "no score purpose reads them; the driver refuses them itself",
      ),
    },
    not_relevant={"ligand_ablation": "no ligand atoms are read"},
    refused=(
      *REFUSED_BY_EVERY_DRIVER,
      "residue_numbering",
      "tied_positions",
      "backbone_noise",
      "ligand_conditioning",
      *other_family_blocks("fampnn"),
    ),
  )

  def refused_design_options(self, spec: Any, purpose: str) -> dict[str, str]:  # noqa: ANN401
    """``num_samples_per_pdb`` takes precedence over ``num_samples`` when packing."""
    per_pdb = getattr(spec, "num_samples_per_pdb", None)
    count = getattr(spec, "num_samples", 1)
    if purpose == "sidechain_pack" and per_pdb not in (None, 1) and count not in (1, per_pdb):
      return {"num_samples": "num_samples_per_pdb takes precedence; set only one of the two."}
    return {}

  def handles(self, spec: Any, purpose: str) -> bool:  # noqa: ANN401
    """Return ``True`` for ``sample``, ``sidechain_pack``, and ``score:*`` FAMPNN purposes.

    Parameters
    ----------
    spec : Any
      Run or score specification.
    purpose : str
      Execution purpose string.

    Returns
    -------
    bool
      Whether ``purpose`` is handled natively by ``FAMPNNDriver``.
    """
    del spec
    return purpose in _HANDLED

  def load(self, spec: Any) -> FAMPNNModel:  # noqa: ANN401
    """Load a converted ``FAMPNNModel`` checkpoint.

    Parameters
    ----------
    spec : Any
      Run or score specification.

    Returns
    -------
    FAMPNNModel
      Loaded ``FAMPNNModel``.
    """
    _validate_spec_constraints_early(spec)
    ckpt_id = _checkpoint_id(spec)
    local = getattr(spec, "model_local_path", None)
    if local is not None:
      path = Path(str(local))
      if path.suffix.lower() in (".pt", ".ckpt", ".pth"):
        return _load_fampnn_torch(path)
      return _load_fampnn_eqx(path, ckpt_id)
    artifact = _resolve_driver_checkpoint(spec, "fampnn", checkpoint_id=ckpt_id)
    if artifact is None:
      msg = (
        "FAMPNNDriver requires model_local_path, a checkpoint registry entry with sha256, "
        "or a checkpoint_id in the pinned family table (aminx.io.weights.family_checkpoints)"
      )
      raise ValueError(msg)
    return _load_fampnn_eqx(Path(artifact), ckpt_id)

  def mpnn_core(self, model: eqx.Module) -> Any:  # noqa: ANN401
    """FAMPNN uses a 5+5 GVP+MPNN full-atom architecture and has no stock Aminx core.

    Parameters
    ----------
    model : eqx.Module
      Loaded FAMPNN model.

    Returns
    -------
    Any
      Never returns; always raises ``ValueError``.

    Raises
    ------
    ValueError
      Always raised if a non-handled fallback purpose requests ``mpnn_core``.
    """
    del model
    msg = "fampnn does not support stock ProteinMPNN fallback purposes"
    raise ValueError(msg)

  def batches(self, spec: Any) -> Iterator[FamilyBatch]:  # noqa: ANN401
    """Return an iterator of prepared single-structure batches.

    Parameters
    ----------
    spec : Any
      Run or score specification.

    Returns
    -------
    Iterator[FamilyBatch]
      Iterator of prepared single-structure batches.
    """
    pending: list[tuple[int, str]] = []
    for index, item in enumerate(_inputs(spec)):
      try:
        prepared = _prepare_structure(item)
      except PottsInputError as exc:
        pending.append((index, str(exc)))
        continue
      yield FamilyBatch(
        input_indices=(index,),
        arrays={"prepared": (prepared,)},
        skipped=tuple(pending),
        lengths=(int(prepared.atom37_xyz.shape[0]),),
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
    """Plan tiling axes for FAMPNN execution.

    Parameters
    ----------
    spec : Any
      Run or score specification.
    purpose : str
      Execution purpose string.
    batch : FamilyBatch
      Current structure batch.

    Returns
    -------
    list[AxisSpec]
      Planned axis specifications.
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
    ]

  def stages(self, spec: Any, purpose: str, model: eqx.Module) -> FamilyStages:  # noqa: ANN401
    """Return the execution stage callable for ``purpose``.

    Parameters
    ----------
    spec : Any
      Run or score specification.
    purpose : str
      Execution purpose string.
    model : eqx.Module
      Loaded FAMPNN model.

    Returns
    -------
    FamilyStages
      Stage callable.

    Raises
    ------
    ValueError
      If ``purpose`` is ``score:nll`` or ``score:logits`` and ``sequences_to_score`` is set. Those
      purposes score the wild-type sequence only.
    """
    _validate_spec_constraints_early(spec)
    candidates = tuple(getattr(spec, "sequences_to_score", ()) or ())
    if purpose in ("score:nll", "score:logits", "score:all_muts", "score:multi") and candidates:
      msg = (
        f"fampnn {purpose} scores the wild-type sequence only and does not apply "
        "sequences_to_score; unset sequences_to_score for fampnn"
      )
      raise ValueError(msg)
    opt = _options(spec)
    if purpose != "sample" and (
      getattr(spec, "restrict_pos_aatype", None) is not None or opt.restrict_pos_aatype is not None
    ):
      msg = (
        f"fampnn {purpose} does not apply restrict_pos_aatype; "
        f"unset restrict_pos_aatype for {purpose}"
      )
      raise ValueError(msg)
    if purpose != "sample":
      omit_aa = _normalize_omit_aa(spec)
      omit_per_pos = _normalize_omit_aa_per_position(spec)
      unsupported_design: list[str] = []
      if any(token for token in omit_aa):
        unsupported_design.append("omit_aa")
      if omit_per_pos and any(letters for letters in omit_per_pos.values()):
        unsupported_design.append("omit_aa_per_position")
      if getattr(spec, "bias", None) is not None:
        unsupported_design.append("bias")
      if unsupported_design:
        msg = (
          f"fampnn {purpose} does not apply {', '.join(unsupported_design)}; "
          f"unset them for {purpose}"
        )
        raise ValueError(msg)
    if purpose in ("score:all_muts", "score:multi"):
      raw_fp = getattr(spec, "fixed_positions", None)
      raw_fm = getattr(spec, "fixed_mask", None)
      raw_ft = getattr(spec, "fixed_tokens", None)
      unsupported_fixed: list[str] = []
      if _is_set(raw_fp):
        unsupported_fixed.append("fixed_positions")
      if raw_fm is not None and bool(np.any(np.asarray(raw_fm) > 0)):
        unsupported_fixed.append("fixed_mask")
      if raw_ft is not None:
        unsupported_fixed.append("fixed_tokens")
      if unsupported_fixed:
        msg = (
          f"fampnn {purpose} does not apply {', '.join(unsupported_fixed)}; "
          f"unset them for {purpose}"
        )
        raise ValueError(msg)
    if purpose != "score:multi" and (
      getattr(spec, "mutations", None) is not None
      or getattr(spec, "mutations_path", None) is not None
      or opt.mutations is not None
      or opt.mutations_path is not None
    ):
      msg = (
        f"fampnn {purpose} does not apply mutations or mutations_path; "
        f"unset them for {purpose}"
      )
      raise ValueError(msg)
    if purpose == "score:multi":
      _resolve_mutations(spec)
    return _FAMPNNStages(cast("FAMPNNModel", model), spec, purpose)

  def result_schema(self, spec: Any, purpose: str) -> Mapping[str, SinkArraySpec]:  # noqa: ANN401
    """Return sink array schema for ``purpose``.

    Parameters
    ----------
    spec : Any
      Run or score specification.
    purpose : str
      Execution purpose string.

    Returns
    -------
    Mapping[str, SinkArraySpec]
      Output array specifications.
    """
    del spec
    if purpose == "score:logits":
      return {
        "logits": SinkArraySpec(dims=("L", "A"), dtype="float32", attrs={}),
      }
    if purpose == "score:nll":
      return {
        "nll": SinkArraySpec(dims=("L",), dtype="float32", attrs={}),
      }
    if purpose == "score:all_muts":
      return {
        "scores": SinkArraySpec(dims=("L", "A"), dtype="float32", attrs={}),
      }
    if purpose == "score:multi":
      return {
        "scores": SinkArraySpec(dims=("N_mut",), dtype="float32", attrs={}),
      }
    if purpose == "sidechain_pack":
      return {
        "sequences": SinkArraySpec(dims=("N_samples", "L"), dtype="int32", attrs={}),
        "packed_atom37_xyz": SinkArraySpec(
          dims=("N_samples", "L", "Atom37", "xyz"),
          dtype="float32",
          attrs={},
        ),
        "psce": SinkArraySpec(dims=("N_samples", "L", "Atom37"), dtype="float32", attrs={}),
      }
    if purpose == "sample":
      return {
        "sequences": SinkArraySpec(dims=("N_samples", "D_temp", "L"), dtype="int32", attrs={}),
        "logits": SinkArraySpec(dims=("N_samples", "D_temp", "L", "A"), dtype="float32", attrs={}),
        "packed_atom37_xyz": SinkArraySpec(
          dims=("N_samples", "D_temp", "L", "Atom37", "xyz"),
          dtype="float32",
          attrs={},
        ),
        "psce": SinkArraySpec(dims=("N_samples", "D_temp", "L", "Atom37"), dtype="float32", attrs={}),
      }
    msg = f"fampnn does not support purpose {purpose!r}"
    raise ValueError(msg)

  def sidechain_pack(
    self,
    model: FAMPNNModel,
    structure: str | Path | FAMPNNPrepared,
    *,
    options: FAMPNNOptions | None = None,
    num_samples: int = 1,
    key: jax.Array | None = None,
  ) -> dict[str, jax.Array]:
    """Pack sidechains for a single structure (``SeqDenoiser.sidechain_pack``)."""
    if num_samples < 1:
      msg = f"num_samples must be >= 1, got {num_samples}"
      raise ValueError(msg)
    opt = options or FAMPNNOptions()
    item = _prepare_structure(structure)
    inputs = _pack_inputs(item, opt)
    prng = jax.random.PRNGKey(0) if key is None else key
    s_keys = jax.random.split(prng, num_samples)
    outs = [_pack_one(model, inputs, opt, s_key) for s_key in s_keys]
    return {
      "sequences": jnp.stack([o[0] for o in outs], axis=0),
      "packed_atom37_xyz": jnp.stack([o[1] for o in outs], axis=0),
      "psce": jnp.stack([o[2] for o in outs], axis=0),
    }

  def score_all_muts(
    self,
    model: FAMPNNModel,
    structure: str | Path | FAMPNNPrepared,
    *,
    options: FAMPNNOptions | None = None,
    alphabet: str = "aminx",
  ) -> jax.Array:
    """Score all single mutations at every position for a single structure."""
    opt = options or FAMPNNOptions()
    item = _prepare_structure(structure)
    missing = (
      item.missing_atom_mask
      if item.missing_atom_mask is not None
      else np.zeros_like(item.atom37_mask)
    )
    return score_all_muts(
      model,
      jnp.asarray(item.atom37_xyz, dtype=jnp.float32),
      jnp.asarray(item.aatype_fampnn, dtype=jnp.int32),
      jnp.asarray(item.mask, dtype=jnp.float32),
      jnp.asarray(missing, dtype=jnp.float32),
      jnp.asarray(item.residue_idx, dtype=jnp.int32),
      jnp.asarray(item.chain_idx, dtype=jnp.int32),
      seq_only=bool(opt.seq_only),
      alphabet=alphabet,
    )

  def score_multi(
    self,
    model: FAMPNNModel,
    structure: str | Path | FAMPNNPrepared,
    mutations: Sequence[str] | str | Path,
    *,
    options: FAMPNNOptions | None = None,
    key: jax.Array | None = None,
  ) -> jax.Array:
    """Score single or multi-site mutations for a single structure."""
    opt = options or FAMPNNOptions()
    item = _prepare_structure(structure)
    if isinstance(mutations, Path):
      mut_list = read_mutations_csv(mutations)
    elif isinstance(mutations, str):
      mut_list = [mutations]
    else:
      mut_list = [str(m) for m in mutations]
    missing = (
      item.missing_atom_mask
      if item.missing_atom_mask is not None
      else np.zeros_like(item.atom37_mask)
    )
    return score_multi(
      model,
      jnp.asarray(item.atom37_xyz, dtype=jnp.float32),
      jnp.asarray(item.aatype_fampnn, dtype=jnp.int32),
      jnp.asarray(item.mask, dtype=jnp.float32),
      jnp.asarray(missing, dtype=jnp.float32),
      jnp.asarray(item.residue_idx, dtype=jnp.int32),
      jnp.asarray(item.chain_idx, dtype=jnp.int32),
      mut_list,
      seq_only=bool(opt.seq_only),
      num_scn_steps=opt.num_scn_steps,
      scn_timestep_mode=opt.scn_timestep_mode,
      scn_t_start=opt.scn_t_start,
      scn_t_end=opt.scn_t_end,
      step_scale=opt.step_scale,
      s_churn=opt.s_churn,
      s_noise=opt.s_noise,
      s_t_min=opt.s_t_min,
      s_t_max=opt.s_t_max,
      key=key,
    )


FAMILY_DRIVERS.register("fampnn")(FAMPNNDriver())
