"""Multi-order causal permutation averaging for sequence scoring (Clause 4).

Implements the reference LigandMPNN multi-order score averaging protocol (clause
`score_only_multi_order_average`, score.py:280-327):
- Evaluates teacher-forced causal decoding passes over M independent random permutations.
- For each order draw m, constructs a strictly causal autoregressive DAG mask
  (ar_mask_from_decoding_order).
- Transforms conditional logits to probability space: P^(m) = exp(log_probs^(m)).
- Averages across draws in probability space:
    P_mean = (1 / M) * sum_m P^(m)
    P_std = sqrt((1 / M) * sum_m (P^(m) - P_mean)^2)
- Reports ensemble negative log-likelihood:
    NLL = -sum(log(P_mean[i, s_i]) * mask[i]) / (sum(mask) + 1e-8)
  as well as individual sample NLLs and order arrays.

Wired into ``aminx.host.runner.score`` via ``ScoringSpecification.multi_order_num_orders``
(lazy-imported inside the runner branch so top-level runner import isolation is preserved;
debt #3214).
"""

from __future__ import annotations

import numbers
from typing import TYPE_CHECKING, Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import PRNGKeyArray

from aminx.inference import score_conditional
from aminx.inference.bundle_builder import build_inference_bundle
from aminx.inference.logits import make_stage_set  # noqa: TID251
from aminx.scoring.score import _nll_from_logits
from aminx.utils.autoregression import ar_mask_from_decoding_order
from aminx.utils.decoding_order import fixed_first_decoding_order, random_decoding_order

if TYPE_CHECKING:
  from aminx.types.protocols import ModelProtocol

SCORE_EPS: float = 1e-8


class MultiOrderScoreResult(NamedTuple):
  """Container for multi-order causal score averaging outputs."""

  ensemble_nll: jax.Array
  mean_probs: jax.Array
  std_probs: jax.Array
  sample_nlls: jax.Array
  decoding_orders: jax.Array
  mean_sample_nll: jax.Array


def _resolve_num_groups(tie_group_map: jax.Array | None, num_groups: int | None) -> int | None:
  """Return the static group count for the tie draw, or None when there are no ties."""
  if tie_group_map is None:
    return None
  if num_groups is not None:
    return int(num_groups)
  try:
    return int(jnp.max(tie_group_map)) + 1
  except jax.errors.ConcretizationTypeError as exc:
    msg = (
      "score_multi_order_average: tie_group_map is traced, so num_groups must be passed "
      "explicitly (it is a static int)."
    )
    raise ValueError(msg) from exc


def _validate_num_orders(num_orders: int) -> int:
  """Validate ``num_orders`` as a positive integer."""
  if isinstance(num_orders, bool) or not isinstance(num_orders, numbers.Integral):
    msg = f"score_multi_order_average: num_orders must be an int, got {type(num_orders).__name__}."
    raise TypeError(msg)
  num_orders_int = int(num_orders)
  if num_orders_int < 1:
    msg = f"score_multi_order_average: num_orders must be >= 1, got {num_orders_int}."
    raise ValueError(msg)
  return num_orders_int


def _normalize_fixed_mask(fixed_mask: jax.Array | None, seq_len: int) -> jax.Array | None:
  """Validate and normalize an optional ``(L,)`` or ``(S, L)`` fixed-position mask to ``(L,)``."""
  if fixed_mask is None:
    return None
  fixed_arr = jnp.asarray(fixed_mask)
  if fixed_arr.ndim == 2:
    fixed_arr = fixed_arr[0]
  elif fixed_arr.ndim != 1:
    msg = (
      f"score_multi_order_average: fixed_mask must be 1D (L,) or 2D (S, L), "
      f"got shape {fixed_arr.shape}."
    )
    raise ValueError(msg)
  if fixed_arr.shape[0] != seq_len:
    msg = (
      f"score_multi_order_average: fixed_mask length {fixed_arr.shape[0]} "
      f"does not match sequence length {seq_len}."
    )
    raise ValueError(msg)
  return fixed_arr


def score_multi_order_average(
  model: ModelProtocol,
  prng_key: PRNGKeyArray,
  sequence: jax.Array,
  structure_coordinates: jax.Array,
  mask: jax.Array,
  residue_index: jax.Array,
  chain_index: jax.Array,
  num_orders: int = 16,
  *,
  backbone_noise: float | jax.Array = 0.0,
  noise_key: PRNGKeyArray | None = None,
  tie_group_map: jax.Array | None = None,
  tie_weights: jax.Array | None = None,
  num_groups: int | None = None,
  fixed_mask: jax.Array | None = None,
  ligand_coords: jax.Array | None = None,
  ligand_atom_types: jax.Array | None = None,
  ligand_mask: jax.Array | None = None,
  multi_state_strategy: str = "arithmetic_mean",
  multi_state_temperature: float = 1.0,
  inference: bool = True,
  **kwargs: Any,  # noqa: ANN401, ARG001
) -> MultiOrderScoreResult:
  """Score sequence by averaging predicted probabilities over M causal orders.

  Matches reference score.py:280-327 and model_utils.py:581-584 behavior:
  For each order:
    1. Fresh random decoding order over positions. Tied positions (``tie_group_map``) are drawn
       as units and decode at one step, the same draw the sampler uses, so the causal mask built
       from the order is tie-aware. When ``fixed_mask`` marks any fixed positions (> 0.5),
       fixed positions (and any tie group containing a fixed position) always decode strictly
       before designable positions in every draw, matching upstream LigandMPNN's fixed-first
       order (``argsort((chain_mask + 1e-4) * |randn|)``).
    2. Causal order mask (no future positions visible, zero diagonal).
    3. Forward decoder pass yielding logits and log_probs.
    4. Probabilities P^(m) = exp(log_probs).
  Averaging:
    P_mean = mean_m(P^(m))
    P_std = std_m(P^(m))
    Ensemble NLL is computed from P_mean evaluated on the true sequence tokens.

  Args:
    model: Equinox MPNN model.
    prng_key: JAX PRNG key.
    sequence: Integer sequence tokens (L,) or one-hot (L, 21).
    structure_coordinates: Backbone coordinates.
    mask: Residue validity mask (L,).
    residue_index: Residue sequence indices (L,).
    chain_index: Chain indices (L,).
    num_orders: Number of random causal permutation draws M (default: 16).
    backbone_noise: Backbone coordinate perturbation standard deviation.
    noise_key: Optional PRNG key for backbone coordinate perturbation during encoding.
      When ``None`` (default), derived from ``order_keys[0]``.
    tie_group_map: Optional (L,) tie group id per position, ids in ``[0, num_groups)``. Tied
      positions decode together and are mutually visible in each order's mask.
    tie_weights: Optional (L,) weights; when given, tied positions combine by their weighted
      mean instead of the product of experts.
    num_groups: Number of tie groups (static). Required when ``tie_group_map`` is traced, that
      is, when this function runs under ``jax.jit``/``jax.vmap`` over the map. If omitted, it is
      derived as ``max(tie_group_map) + 1``, which needs a concrete map.
    fixed_mask: Optional (L,) or (S, L) mask where values ``> 0.5`` mark fixed (context)
      positions that decode before designable positions in every order draw (tie-aware: a
      tie group with any fixed member decodes as a fixed unit). When ``None`` or all-zero,
      preserves the legacy ``random_decoding_order`` draw bit for bit.
    ligand_coords: Optional ligand coordinates.
    ligand_atom_types: Optional ligand atom types.
    ligand_mask: Optional ligand atom validity mask.
    multi_state_strategy: Multi-state aggregation strategy.
    multi_state_temperature: Multi-state temperature.
    inference: Set inference mode on model.
    **kwargs: Additional kwargs ignored for backward compatibility.

  Returns:
    MultiOrderScoreResult containing ensemble_nll, mean_probs, std_probs,
    sample_nlls, decoding_orders, and mean_sample_nll.

  Raises:
    TypeError: If ``num_orders`` is not an integer.
    ValueError: If ``num_orders < 1``, if ``fixed_mask`` has an incompatible shape, or if
      ``tie_group_map`` is traced and ``num_groups`` is not given.

  JIT: ``num_groups`` is the only static input the tie draw needs. With ``num_groups`` given,
  ``tie_group_map`` and ``fixed_mask`` may both be traced arrays. Without ``num_groups``, the
  tie map must be concrete, because ``num_groups`` is then read from its values.
  """
  if inference and isinstance(model, eqx.Module):
    model = eqx.nn.inference_mode(model, value=True)

  num_orders_int = _validate_num_orders(num_orders)
  l_len = sequence.shape[0]
  vocab_size = sequence.shape[-1] if sequence.ndim == 2 else 21

  if sequence.ndim == 1:
    seq_tokens = sequence.astype(jnp.int32)
    seq_one_hot = jax.nn.one_hot(seq_tokens, vocab_size)
  else:
    seq_one_hot = sequence
    seq_tokens = jnp.argmax(sequence, axis=-1).astype(jnp.int32)

  fixed_arr = _normalize_fixed_mask(fixed_mask, l_len)
  res_mask = mask.astype(jnp.float32)

  # Generate M random causal decoding orders with the same draw the sampler uses, so the
  # order and the mask built from it agree on ties. num_groups is static and must bound the ids.
  # When fixed_mask is provided with fixed positions (> 0.5), fixed positions (and any tie group
  # containing a fixed position) always decode before designable positions in every draw.
  order_keys = jax.random.split(prng_key, num_orders_int)
  resolved_num_groups = _resolve_num_groups(tie_group_map, num_groups)

  def _draw_order(k: PRNGKeyArray) -> jax.Array:
    if fixed_arr is not None:
      return fixed_first_decoding_order(k, l_len, tie_group_map, resolved_num_groups, fixed_arr)
    order, _ = random_decoding_order(k, l_len, tie_group_map, resolved_num_groups)
    return order

  decoding_orders = jax.vmap(_draw_order)(order_keys)  # (M, L)

  stage_set = make_stage_set(
    strategy=multi_state_strategy,
    strategy_temperature=multi_state_temperature,
  )

  # Pre-encode structure once (structure coordinates and ligand condition the encoder)
  default_enc_key, decode_base_key = jax.random.split(order_keys[0])
  enc_key = default_enc_key if noise_key is None else noise_key
  init_bundle, config = build_inference_bundle(
    coords=structure_coordinates,
    mask=mask,
    residue_index=residue_index,
    chain_index=chain_index,
    sequence=seq_tokens,
    backbone_noise=backbone_noise,
    ar_mask=ar_mask_from_decoding_order(decoding_orders[0], tie_group_map=tie_group_map),
    tie_group_map=tie_group_map,
    tie_weights=tie_weights,
    ligand_coords=ligand_coords,
    ligand_atom_types=ligand_atom_types,
    ligand_mask=ligand_mask,
    mode="score_conditional",
    inference=True,
  )
  encoding = score_conditional.encode(model, enc_key, init_bundle, config)

  # Evaluate each order m
  def _eval_single_order(
    order: jax.Array,
    k: PRNGKeyArray,
  ) -> tuple[jax.Array, jax.Array]:
    ar_mask = ar_mask_from_decoding_order(order, tie_group_map=tie_group_map)
    order_bundle, _ = build_inference_bundle(
      coords=structure_coordinates,
      mask=mask,
      residue_index=residue_index,
      chain_index=chain_index,
      sequence=seq_tokens,
      backbone_noise=backbone_noise,
      ar_mask=ar_mask,
      tie_group_map=tie_group_map,
      tie_weights=tie_weights,
      ligand_coords=ligand_coords,
      ligand_atom_types=ligand_atom_types,
      ligand_mask=ligand_mask,
      mode="score_conditional",
      inference=True,
    )
    logits = score_conditional.score_from_encoding(
      model, k, encoding, order_bundle, config, stage_set,
    )
    order_nll = _nll_from_logits(logits, seq_one_hot, res_mask)
    probs = jax.nn.softmax(logits, axis=-1)
    return order_nll, probs

  decode_keys = jax.random.split(decode_base_key, num_orders_int)
  sample_nlls, probs_stack = jax.vmap(_eval_single_order)(decoding_orders, decode_keys)

  # Probability-space mean and std over the M draws
  mean_probs = jnp.mean(probs_stack, axis=0)  # (L, 21)
  std_probs = jnp.std(probs_stack, axis=0)  # (L, 21)

  # True-token probabilities under the ensemble distribution
  p_true = jnp.sum(seq_one_hot * mean_probs, axis=-1)  # (L,)
  log_p_true = jnp.log(jnp.maximum(p_true, 1e-12))
  ensemble_nll = -jnp.sum(log_p_true * res_mask) / (jnp.sum(res_mask) + SCORE_EPS)
  mean_sample_nll = jnp.mean(sample_nlls)

  return MultiOrderScoreResult(
    ensemble_nll=ensemble_nll,
    mean_probs=mean_probs,
    std_probs=std_probs,
    sample_nlls=sample_nlls,
    decoding_orders=decoding_orders,
    mean_sample_nll=mean_sample_nll,
  )
