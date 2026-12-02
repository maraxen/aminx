"""Upstream-faithful FAMPNN mutation scoring (``score_all_muts`` and ``score_multi``).

Ports ``fampnn/scoring_utils.py``, ``fampnn/inference/score_all_muts.py``,
``fampnn/inference/score_multi.py``, and ``SeqDenoiser.score`` (``sd_model.py:37-67``)
from ``richardshuai/fampnn`` (local clone ``~/repos/fampnn`` at ``aaf788b``).
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import TYPE_CHECKING, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int

from aminx.families.fampnn.constants import (
  AMINX_TO_FAMPNN_ARR,
  FAMPNN_ALPHABET,
  NON_BB_IDXS_ARR,
)
from aminx.families.fampnn.sampler import (
  NUM_SCN_ATOMS,
  X_TOKEN,
  _atom_mask_noised,
  denoiser_call,
  timestep_schedule,
)

if TYPE_CHECKING:
  from collections.abc import Sequence

  from aminx.families.fampnn.model import FAMPNNModel

_MUT_RE = re.compile(r"^([A-Za-z])(\d+)([A-Za-z])$")
_FAMPNN_INDEX: dict[str, int] = {ch: idx for idx, ch in enumerate(FAMPNN_ALPHABET)}


def score_seq_log_probs(
  model: FAMPNNModel,
  x: Float[Array, "L 37 3"],
  aatype_fampnn: Int[Array, " L"],
  valid: Float[Array, " L"],
  missing: Float[Array, "L 37"],
  scn_mlm_mask: Float[Array, " L"],
  residue_idx: Int[Array, " L"],
  chain_idx: Int[Array, " L"],
) -> Float[Array, "L 21"]:
  """Evaluate per-position log-probabilities in FAMPNN 21-token order (``SeqDenoiser.score``).

  Parameters
  ----------
  model : FAMPNNModel
    Loaded FAMPNN model.
  x : Float[Array, "L 37 3"]
    Atom37 coordinates with masked sidechain positions zeroed.
  aatype_fampnn : Int[Array, " L"]
    Sequence in FAMPNN 21-token order (``X_TOKEN = 20`` at masked positions).
  valid : Float[Array, " L"]
    Valid residue mask (``seq_mask``).
  missing : Float[Array, "L 37"]
    Missing atom mask (``1.0`` where absent/masked).
  scn_mlm_mask : Float[Array, " L"]
    Sidechain reveal mask (``1.0`` = sidechain visible, ``0.0`` = sidechain masked).
  residue_idx : Int[Array, " L"]
    Residue index array.
  chain_idx : Int[Array, " L"]
    Chain index array.

  Returns
  -------
  Float[Array, "L 21"]
    Log-probabilities ``log_softmax(logits_fampnn, axis=-1)``.
  """
  dtype = x.dtype
  amask = _atom_mask_noised(aatype_fampnn, valid, missing, scn_mlm_mask, dtype)
  out = model(x, amask, aatype_fampnn, valid, valid, residue_idx, chain_idx)
  return jax.nn.log_softmax(out.logits_fampnn.astype(dtype), axis=-1)


def parse_mutation_spec(
  mutation: str,
  aatype_fampnn: np.ndarray,
  valid: np.ndarray | None = None,
) -> tuple[tuple[int, int, int], ...]:
  """Parse one upstream mutation string (``"wt"`` or ``"N0P:N1R"``) into 0-based FAMPNN triples.

  Parameters
  ----------
  mutation : str
    Mutation specification: ``"wt"`` or colon-separated ``<wt><0-idx-pos><mut>`` terms.
  aatype_fampnn : np.ndarray
    Wild-type sequence ``(L,)`` in FAMPNN 21-token order.
  valid : np.ndarray | None, optional
    Optional valid-residue mask ``(L,)``.

  Returns
  -------
  tuple[tuple[int, int, int], ...]
    Tuple of ``(pos, wt_idx_fampnn, mut_idx_fampnn)`` triples (empty for ``"wt"``).

  Raises
  ------
  ValueError
    If the mutation syntax, residue letter, position index, or wild-type identity is invalid.
  """
  text = mutation.strip()
  if not text:
    msg = "Mutation specification string cannot be empty (use 'wt' for wild-type)"
    raise ValueError(msg)
  if text == "wt":
    return ()

  num_l = int(aatype_fampnn.shape[0])
  seen_positions: set[int] = set()
  parsed: list[tuple[int, int, int]] = []
  for part in text.split(":"):
    token = part.strip()
    match = _MUT_RE.match(token)
    if match is None:
      msg = f"Invalid mutation format {token!r}; expected '<WT><0-based-pos><MUT>' or 'wt'"
      raise ValueError(msg)
    wt_ch, pos_str, mut_ch = match.group(1).upper(), match.group(2), match.group(3).upper()
    if wt_ch not in _FAMPNN_INDEX or mut_ch not in _FAMPNN_INDEX:
      msg = f"Unknown residue code in mutation {token!r}; expected letters from {FAMPNN_ALPHABET!r}"
      raise ValueError(msg)
    pos = int(pos_str)
    if pos < 0 or pos >= num_l:
      msg = f"Mutation position {pos} in {token!r} is outside 0..{num_l - 1}"
      raise ValueError(msg)
    if valid is not None and float(valid[pos]) <= 0.0:
      msg = f"Mutation position {pos} in {token!r} is masked/invalid (valid[{pos}] == 0)"
      raise ValueError(msg)
    if pos in seen_positions:
      msg = f"Duplicate mutation position {pos} in {mutation!r}"
      raise ValueError(msg)
    seen_positions.add(pos)

    wt_idx = _FAMPNN_INDEX[wt_ch]
    mut_idx = _FAMPNN_INDEX[mut_ch]
    actual_idx = int(aatype_fampnn[pos])
    if actual_idx != wt_idx:
      ctx_start = max(0, pos - 5)
      ctx_end = min(num_l, pos + 5)
      ctx = "".join(FAMPNN_ALPHABET[int(r)] for r in aatype_fampnn[ctx_start:ctx_end])
      found_ch = FAMPNN_ALPHABET[actual_idx] if 0 <= actual_idx < 21 else "?"
      msg = (
        f"Mutation {token!r} does not match wild-type sequence at 0-based position {pos}: "
        f"expected {wt_ch}, found {found_ch} (context [{ctx_start}:{ctx_end}]: {ctx})"
      )
      raise ValueError(msg)
    parsed.append((pos, wt_idx, mut_idx))
  return tuple(parsed)


def read_mutations_csv(path: str | Path) -> list[str]:
  """Read the ``mutations`` column from an upstream ``score_multi.py`` CSV file."""
  csv_path = Path(path)
  with csv_path.open("r", encoding="utf-8", newline="") as handle:
    reader = csv.DictReader(handle)
    if reader.fieldnames is None or "mutations" not in reader.fieldnames:
      msg = f"Mutations CSV {csv_path} must contain a 'mutations' column"
      raise ValueError(msg)
    out: list[str] = []
    for row in reader:
      val = (row.get("mutations") or "").strip().rstrip(",")
      if val:
        out.append(val)
  return out


def _score_one_position(
  model: FAMPNNModel,
  x: Float[Array, "L 37 3"],
  aatype_fampnn: Int[Array, " L"],
  valid: Float[Array, " L"],
  missing: Float[Array, "L 37"],
  residue_idx: Int[Array, " L"],
  chain_idx: Int[Array, " L"],
  pos: Int[Array, ""],
  *,
  seq_only: bool,
) -> Float[Array, " 21"]:
  dtype = x.dtype
  aatype_masked = aatype_fampnn.at[pos].set(X_TOKEN)
  x_masked = x.at[pos, NON_BB_IDXS_ARR, :].set(jnp.zeros((), dtype=dtype))
  missing_masked = missing.at[pos, NON_BB_IDXS_ARR].set(jnp.ones((), dtype=missing.dtype))
  scn_mlm = (
    jnp.zeros_like(valid) if seq_only else valid.at[pos].set(jnp.zeros((), dtype=valid.dtype))
  )
  log_probs = score_seq_log_probs(
    model,
    x_masked,
    aatype_masked,
    valid,
    missing_masked,
    scn_mlm,
    residue_idx,
    chain_idx,
  )
  pos_lp = log_probs[pos]
  wt_idx = jnp.clip(aatype_fampnn[pos], 0, 20)
  return (pos_lp - pos_lp[wt_idx]) * valid[pos]


@eqx.filter_jit
def _score_all_muts_jit(
  model: FAMPNNModel,
  x: Float[Array, "L 37 3"],
  aatype_fampnn: Int[Array, " L"],
  valid: Float[Array, " L"],
  missing: Float[Array, "L 37"],
  residue_idx: Int[Array, " L"],
  chain_idx: Int[Array, " L"],
  positions: Int[Array, " L"],
  *,
  seq_only: bool,
  batch_size: int | None,
) -> Float[Array, "L 21"]:
  def body(pos: Int[Array, ""]) -> Float[Array, " 21"]:
    return _score_one_position(
      model,
      x,
      aatype_fampnn,
      valid,
      missing,
      residue_idx,
      chain_idx,
      pos,
      seq_only=seq_only,
    )

  return jax.lax.map(body, positions, batch_size=batch_size)


def score_all_muts(
  model: FAMPNNModel,
  x: Float[Array, "L 37 3"],
  aatype_fampnn: Int[Array, " L"],
  valid: Float[Array, " L"],
  missing: Float[Array, "L 37"],
  residue_idx: Int[Array, " L"],
  chain_idx: Int[Array, " L"],
  *,
  seq_only: bool = False,
  alphabet: str = "aminx",
  batch_size: int | None = None,
) -> Float[Array, "L 21"]:
  """Score all single mutations at every position (upstream ``score_all_muts.py``).

  For each position ``i``, masks only position ``i`` (its sequence token becomes ``X`` and its
  sidechain is zeroed/masked) while keeping all neighbor sequence tokens and sidechains intact,
  then returns ``log p(aa | rest) - log p(wt_i | rest)``.

  Parameters
  ----------
  model : FAMPNNModel
    Loaded FAMPNN model.
  x : Float[Array, "L 37 3"]
    Atom37 coordinates.
  aatype_fampnn : Int[Array, " L"]
    Wild-type sequence in FAMPNN 21-token order.
  valid : Float[Array, " L"]
    Valid residue mask.
  missing : Float[Array, "L 37"]
    Missing atom mask.
  residue_idx : Int[Array, " L"]
    Residue index array.
  chain_idx : Int[Array, " L"]
    Chain index array.
  seq_only : bool, default=False
    If ``True``, mask all sidechains (``scn_mlm_mask = 0``) instead of keeping neighbors' sidechains.
  alphabet : str, default="aminx"
    Output column order: ``"aminx"`` (``ACDEFGHIKLMNPQRSTVWYX``) or ``"fampnn"``.
  batch_size : int | None, optional
    Optional chunk size passed to ``jax.lax.map``.

  Returns
  -------
  Float[Array, "L 21"]
    Wild-type-normalized log-probability ratios ``(L, 21)``.
  """
  if alphabet not in ("aminx", "fampnn"):
    msg = f"alphabet must be 'aminx' or 'fampnn', got {alphabet!r}"
    raise ValueError(msg)
  num_l = int(x.shape[0])
  positions = jnp.arange(num_l, dtype=jnp.int32)
  scores_fampnn = _score_all_muts_jit(
    model,
    x,
    aatype_fampnn,
    valid,
    missing,
    residue_idx,
    chain_idx,
    positions,
    seq_only=seq_only,
    batch_size=batch_size,
  )
  if alphabet == "aminx":
    return jnp.take(scores_fampnn, AMINX_TO_FAMPNN_ARR, axis=-1)
  return scores_fampnn


@eqx.filter_jit
def _score_multi_jit(
  model: FAMPNNModel,
  x: Float[Array, "L 37 3"],
  aatype_fampnn: Int[Array, " L"],
  valid: Float[Array, " L"],
  missing: Float[Array, "L 37"],
  residue_idx: Int[Array, " L"],
  chain_idx: Int[Array, " L"],
  wt_mask: Bool[Array, " M"],
  mut_positions: Int[Array, "M K"],
  mut_res: Int[Array, "M K"],
  wt_res: Int[Array, "M K"],
  slot_valid: Bool[Array, "M K"],
  prior_z: Float[Array, "M L 33 3"],
  churn_z: Float[Array, "M T L 33 3"] | None,
  timesteps_scn: Float[Array, " T1"],
  *,
  run_pack: bool,
  seq_only: bool,
  keep_packed_mut_sidechains: bool,
  step_scale: float,
  s_churn: float,
  s_noise: float,
  s_t_min: float,
  s_t_max: float,
  batch_size: int | None,
) -> Float[Array, " M"]:
  dtype = x.dtype
  num_l = x.shape[0]
  res_range = jnp.arange(num_l, dtype=jnp.int32)
  non_bb_mask = jnp.zeros((37,), dtype=jnp.bool_).at[NON_BB_IDXS_ARR].set(True)

  def score_variant(
    xs: tuple[
      Bool[Array, ""],
      Int[Array, " K"],
      Int[Array, " K"],
      Int[Array, " K"],
      Bool[Array, " K"],
      Float[Array, "L 33 3"],
      Float[Array, "T L 33 3"] | None,
    ],
  ) -> Float[Array, ""]:
    wt_flag, pos_row, mut_aa_row, wt_aa_row, valid_slots, p_z, c_z = xs
    pos_match = (res_range[:, None] == pos_row[None, :]) & valid_slots[None, :]
    any_match = jnp.any(pos_match, axis=1)
    mut_at_l = jnp.sum(jnp.where(pos_match, mut_aa_row[None, :], 0), axis=1).astype(jnp.int32)
    aatype_mut = jnp.where(any_match, mut_at_l, aatype_fampnn)

    zero_scn = any_match[:, None] & non_bb_mask[None, :]
    zero_val = jnp.zeros((), dtype=dtype)
    one_val = jnp.ones((), dtype=missing.dtype)
    zero_miss = jnp.zeros((), dtype=missing.dtype)
    zero_valid = jnp.zeros((), dtype=valid.dtype)
    x_pack_in = jnp.where(zero_scn[..., None], zero_val, x)
    missing_pack = jnp.where(zero_scn, one_val, missing)

    if run_pack:
      scn_mlm_pack = jnp.where(any_match, zero_valid, valid)
      pack_call = denoiser_call(
        model,
        x_pack_in,
        aatype_mut,
        scn_mlm_pack,
        valid=valid,
        missing=missing_pack,
        residue_idx=residue_idx,
        chain_idx=chain_idx,
        aatype_override=aatype_mut,
        aatype_override_mask=valid,
        temperature=0.0,
        categorical_u=None,
        prior_z=p_z,
        churn_z=c_z,
        timesteps_scn=timesteps_scn,
        step_scale=step_scale,
        s_churn=s_churn,
        s_noise=s_noise,
        s_t_min=s_t_min,
        s_t_max=s_t_max,
        conf_min_bin=model.conf_min_bin,
        conf_max_bin=model.conf_max_bin,
      )
      x_mut = jnp.where(any_match[:, None, None], pack_call.x1_pred, x_pack_in)
      missing_eval_base = (
        jnp.where(zero_scn, zero_miss, missing) if keep_packed_mut_sidechains else missing_pack
      )
    else:
      x_mut = x_pack_in
      missing_eval_base = missing_pack

    def score_slot(
      slot: tuple[Int[Array, ""], Int[Array, ""], Int[Array, ""], Bool[Array, ""]],
    ) -> Float[Array, ""]:
      pos, mut_aa, wt_aa, slot_ok = slot
      aatype_masked = aatype_mut.at[pos].set(X_TOKEN)
      x_masked = x_mut.at[pos, NON_BB_IDXS_ARR, :].set(zero_val)
      missing_m = missing_eval_base.at[pos, NON_BB_IDXS_ARR].set(one_val)
      scn_mlm_m = jnp.zeros_like(valid) if seq_only else valid.at[pos].set(zero_valid)
      log_probs = score_seq_log_probs(
        model,
        x_masked,
        aatype_masked,
        valid,
        missing_m,
        scn_mlm_m,
        residue_idx,
        chain_idx,
      )
      diff = log_probs[pos, mut_aa] - log_probs[pos, wt_aa]
      return jnp.where(slot_ok, diff, zero_val)

    slot_scores = jax.lax.map(score_slot, (pos_row, mut_aa_row, wt_aa_row, valid_slots))
    total = jnp.sum(slot_scores)
    return jnp.where(wt_flag, zero_val, total)

  xs = (wt_mask, mut_positions, mut_res, wt_res, slot_valid, prior_z, churn_z)
  return jax.lax.map(score_variant, xs, batch_size=batch_size)


def score_multi(
  model: FAMPNNModel,
  x: Float[Array, "L 37 3"],
  aatype_fampnn: Int[Array, " L"],
  valid: Float[Array, " L"],
  missing: Float[Array, "L 37"],
  residue_idx: Int[Array, " L"],
  chain_idx: Int[Array, " L"],
  mutations: Sequence[str],
  *,
  seq_only: bool = False,
  num_scn_steps: int = 50,
  scn_timestep_mode: str = "linear",
  scn_t_start: float = 0.0,
  scn_t_end: float = 1.0,
  step_scale: float = 1.5,
  s_churn: float = 0.0,
  s_noise: float = 1.0,
  s_t_min: float = 0.01,
  s_t_max: float = 50.0,
  key: jax.Array | None = None,
  batch_size: int | None = None,
  keep_packed_mut_sidechains: bool = False,
) -> Float[Array, " M"]:
  """Score single or multi-site mutations (upstream ``score_multi.py`` / ``scoring_utils.score_seq``).

  For each mutation string (``"wt"`` or ``"A0C:D5E"``):

  * ``"wt"`` scores ``0.0``.
  * Multi-site mutations first pack the mutated sidechains together (unless ``seq_only=True`` or
    only single-site mutations are present, since a single site's sidechain is masked when scored),
    then sum ``log p(mut_m | mut_{-m}, X) - log p(wt_m | mut_{-m}, X)`` across mutated sites.

  Parameters
  ----------
  model : FAMPNNModel
    Loaded FAMPNN model.
  x : Float[Array, "L 37 3"]
    Atom37 coordinates.
  aatype_fampnn : Int[Array, " L"]
    Wild-type sequence in FAMPNN 21-token order.
  valid : Float[Array, " L"]
    Valid residue mask.
  missing : Float[Array, "L 37"]
    Missing atom mask.
  residue_idx : Int[Array, " L"]
    Residue index array.
  chain_idx : Int[Array, " L"]
    Chain index array.
  mutations : Sequence[str]
    Mutation strings (``"wt"`` or colon-separated ``<wt><0-idx-pos><mut>``).
  seq_only : bool, default=False
    If ``True``, mask all sidechains during both packing (skipped) and scoring.
  num_scn_steps, scn_timestep_mode, scn_t_start, scn_t_end, step_scale, s_churn, s_noise, s_t_min, s_t_max
    Sidechain EDM diffusion settings for multi-mutant sidechain packing.
  key : jax.Array | None, optional
    PRNG key for sidechain diffusion draws (default ``PRNGKey(0)``).
  batch_size : int | None, optional
    Optional chunk size passed to ``jax.lax.map``.
  keep_packed_mut_sidechains : bool, default=False
    Keep packed sidechains at the other mutated sites visible when scoring each mutated site
    (upstream ``scoring_utils.apply_multi_muts`` keeps them masked as missing when ``False``).

  Returns
  -------
  Float[Array, " M"]
    Log-likelihood ratio scores for each mutation entry.
  """
  mut_list = list(mutations)
  num_m = len(mut_list)
  if num_m == 0:
    return jnp.zeros((0,), dtype=x.dtype)

  aa_np = np.asarray(aatype_fampnn, dtype=np.int32)
  valid_np = np.asarray(valid, dtype=np.float32)
  parsed_rows = [parse_mutation_spec(item, aa_np, valid_np) for item in mut_list]
  max_muts = max((len(row) for row in parsed_rows), default=0)
  width = max(max_muts, 1)

  wt_mask_np = np.zeros((num_m,), dtype=bool)
  pos_np = np.zeros((num_m, width), dtype=np.int32)
  mut_np = np.zeros((num_m, width), dtype=np.int32)
  wt_np = np.zeros((num_m, width), dtype=np.int32)
  slot_valid_np = np.zeros((num_m, width), dtype=bool)

  for i, row in enumerate(parsed_rows):
    if not row:
      wt_mask_np[i] = True
      continue
    for k, (pos, wt_idx, mut_idx) in enumerate(row):
      pos_np[i, k] = pos
      wt_np[i, k] = wt_idx
      mut_np[i, k] = mut_idx
      slot_valid_np[i, k] = True

  num_l = int(x.shape[0])
  run_pack = (not seq_only) and (max_muts >= 2)
  prng_key = jax.random.PRNGKey(0) if key is None else key
  k_pri, k_chu = jax.random.split(prng_key, 2)
  prior_z = jax.random.normal(k_pri, (num_m, num_l, NUM_SCN_ATOMS, 3), dtype=x.dtype)
  churn_z = (
    jax.random.normal(k_chu, (num_m, num_scn_steps, num_l, NUM_SCN_ATOMS, 3), dtype=x.dtype)
    if (run_pack and s_churn != 0.0)
    else None
  )
  ts_scn = timestep_schedule(
    scn_timestep_mode,
    num_scn_steps,
    scn_t_start,
    scn_t_end,
    dtype=cast("jnp.dtype", x.dtype),
  )

  return _score_multi_jit(
    model,
    x,
    aatype_fampnn,
    valid,
    missing,
    residue_idx,
    chain_idx,
    jnp.asarray(wt_mask_np),
    jnp.asarray(pos_np),
    jnp.asarray(mut_np),
    jnp.asarray(wt_np),
    jnp.asarray(slot_valid_np),
    prior_z,
    churn_z,
    ts_scn,
    run_pack=run_pack,
    seq_only=seq_only,
    keep_packed_mut_sidechains=keep_packed_mut_sidechains,
    step_scale=float(step_scale),
    s_churn=float(s_churn),
    s_noise=float(s_noise),
    s_t_min=float(s_t_min),
    s_t_max=float(s_t_max),
    batch_size=batch_size,
  )


__all__ = [
  "parse_mutation_spec",
  "read_mutations_csv",
  "score_all_muts",
  "score_multi",
  "score_seq_log_probs",
]
