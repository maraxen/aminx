"""Score a given sequence on a structure using the ProteinMPNN model."""

from collections.abc import Callable
from functools import partial
from typing import Literal, NamedTuple, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike
from jaxtyping import PRNGKeyArray

from aminx.inference import score_conditional
from aminx.inference.bundle_builder import build_inference_bundle
from aminx.inference.logits import make_stage_set
from aminx.types.encodings import EncoderOutput
from aminx.types.protocols import ModelProtocol, ScoreFn
from aminx.utils.autoregression import ar_mask_from_decoding_order, full_context_ar_mask
from aminx.utils.decoding_order import DecodingOrderFn, random_decoding_order
from aminx.utils.reference_frame import (
  mean_state_lengths,
  reference_residue_mask,
  takes_presence,
)

_DEFAULT_DECODING_ORDER_FN = cast("DecodingOrderFn", random_decoding_order)

SCORE_EPS = 1e-8

SCORE_BATCH_COMPOSITION_ATOL = 1e-5
"""Equivalence floor, in logit units (nats), for one sequence scored alone vs in a batch (#3487).

A sequence's logits do not depend on WHAT else is in its batch: at a fixed batch size they are
bitwise identical whatever the partners contain or how long they are (X-padded), and duplicate
rows agree bitwise. They can depend on HOW MANY candidates are batched, because the candidate
axis is a ``jax.vmap`` (a direct call when there is one candidate), and XLA lowers the batched
program's matmuls differently from the unbatched one. That is float reassociation, not a leak.

Measured (pre-registered, ``scripts/experiments/score_batch_composition.py``, 1ubq + 1mbn,
proteinmpnn_v_48_020, batch sizes 2-32, partner content and padding varied, full-context and
causal masks): on CPU the first tensor that differs is the ``w_out`` logit projection (every
decoder activation is bitwise identical), and both lowerings are within ~1.3e-6 of the float64
result; on GPU (TITAN RTX) it starts inside the first decoder layer's MLPs. Per-position max
|delta logit| was at most 3.8e-6 in float32 on CPU and GPU, at default and highest matmul
precision, flat in batch size (largest per-C max / smallest nonzero <= 1.33 in float32); in
float64 it falls to <= 7.1e-15. bathos runs 7e50cce9, 7370b5bb, 1b3b6bf4 (CPU f32 default,
f32 highest, f64) and b6abe75f, 5f6958e3, 655d3eee (GPU), all graded reassociation_bounded.
This constant is the float32 maximum with a ~2.6x margin; NLLs (masked means of log-softmax)
move by no more. Use it as the tolerance when comparing
scores of one sequence across different batch compositions; a larger difference is not
reassociation.
"""


def decoded_last_ar_mask(
  seq_len: int,
  position: int,
  *,
  context_order: jax.Array | np.ndarray | None = None,
  dtype: DTypeLike = jnp.int8,
) -> jax.Array:
  """Build a causal ``(L, L)`` visibility mask with ``position`` decoded last (#3266).

  Matches upstream ``ProteinMPNN.conditional_probs`` (``--conditional_probs_only``):
  every other residue is decoded before ``position`` in a strictly causal order, and
  ``position`` itself is decoded last. Column ``position`` is identically zero and row
  ``position`` is all ones except the zero diagonal. Because no other residue sees
  ``s_position`` at any decoder layer, row ``position`` of the resulting logits is
  strictly independent of ``s_position`` and gives true ``log p(s_position | s_{-position}, X)``
  (up to the log-normaliser).

  By contrast, :func:`~aminx.utils.autoregression.full_context_ar_mask` (``1 - I``, the
  default when ``ar_mask=None``) is cyclic: neighbours ``j != i`` see ``s_i`` in decoder
  layer 0 and feed updated hidden states back to ``i`` in later layers (``i -> j -> i``),
  so row ``i`` still depends on ``s_i``.

  Stack masks over a set of probed positions and pass them via
  :attr:`~aminx.run.specs.ScoringSpecification.ar_masks` to score all probed positions in
  one encode-once call.

  Args:
    seq_len: Sequence length ``L`` (must be >= 1).
    position: 0-based index of the probed position to decode last (``0 <= position < L``).
    context_order: Optional 1-D permutation of ``{0, ..., L - 1} \\ {position}`` specifying
      the causal order of the remaining ``L - 1`` context positions. Defaults to ascending
      position index order.
    dtype: Output mask dtype (default ``jnp.int8``).

  Returns:
    ``(L, L)`` binary causal mask where ``mask[i, j] == 1`` iff position ``i`` sees ``j``.

  Raises:
    ValueError: If ``seq_len < 1``, ``position`` is out of range, or ``context_order`` is
      not a permutation of ``{0, ..., L - 1} \\ {position}``.
  """
  if seq_len < 1:
    msg = f"decoded_last_ar_mask: seq_len must be >= 1, got {seq_len}."
    raise ValueError(msg)
  if not (0 <= position < seq_len):
    msg = f"decoded_last_ar_mask: position must be in [0, {seq_len}), got {position}."
    raise ValueError(msg)

  if context_order is None:
    prefix = np.concatenate(
      [np.arange(position, dtype=np.int32), np.arange(position + 1, seq_len, dtype=np.int32)],
    )
  else:
    prefix = np.asarray(context_order)
    expected = [idx for idx in range(seq_len) if idx != position]
    if (
      prefix.ndim != 1
      or prefix.shape[0] != seq_len - 1
      or not np.issubdtype(prefix.dtype, np.integer)
      or sorted(int(v) for v in prefix.tolist()) != expected
    ):
      msg = (
        f"decoded_last_ar_mask: context_order must be a 1-D integer permutation of "
        f"0..{seq_len - 1} excluding position {position}."
      )
      raise ValueError(msg)
    prefix = prefix.astype(np.int32, copy=False)

  order = jnp.asarray(np.append(prefix, np.int32(position)), dtype=jnp.int32)
  return ar_mask_from_decoding_order(order, dtype=dtype)


def _residue_mask_for_scoring(mask: jax.Array) -> jax.Array:
  """Return per-residue mask (L,) for masked-average NLL scoring."""
  if mask.ndim == 1:
    return mask
  return mask[0]


def _nll_from_logits(
  logits: jax.Array,
  seq_one_hot: jax.Array,
  mask: jax.Array,
) -> jax.Array:
  """Compute negative log-likelihood from logits and one-hot sequence.

  Computes masked-average NLL over the FULL 21-token vocabulary, matching the reference
  aggregator (``data_utils.get_score``, which one-hots over all 21).

  This used to slice ``[..., :20]`` on both factors, on the stated grounds that it made
  padded positions contribute 0. **Padding is not what that slice was doing.** ``mask`` is
  already 0 at padded positions, which removes them from the numerator (``score *
  mask_flat``) AND the denominator -- verified directly: the scoring denominator is 214 for
  a 214-residue chain at both ``max_length=214`` and ``max_length=512``. The slice was
  therefore redundant for padding and had exactly one live effect: it charged 0 nats for a
  *real* ``X`` residue while still counting that position in the denominator, silently
  diluting the mean. 1LVB carries six genuine ``X`` (selenomethionines at canonical 74, 79,
  113, 116, 179, 210), so this was not hypothetical.

  Args:
    logits: Model output logits, shape (..., 21) where last axis is vocab.
    seq_one_hot: One-hot encoded sequence, shape (..., 21).
    mask: Per-residue mask for scoring. If 2-D (S, L), uses first state's mask.
      Must be 0 at padded positions -- that, not the vocabulary, is what excludes padding.

  Returns:
    Scalar NLL (negative log-likelihood), masked and averaged.
  """
  # Accept either one-hot ``(..., 21)`` or raw token indices ``(...,)``. Both callers
  # forward whatever they were handed (``host/runner.py`` one-hots first, so production was
  # always one-hot; ``make_score_fn``'s own low-level callers frequently pass indices).
  #
  # This normalization is not cosmetic. Under the previous ``[..., :20]`` slice a token-index
  # array was sliced on its ONLY axis, yielding the first 20 *positions* rather than 20 vocab
  # entries -- which then broadcast against ``(L, 20)`` log-probs whenever ``L > 20`` and
  # produced a silently meaningless number (measured on a synthetic L=76 case: 530.7 against a
  # true 3.40), while raising a shape error for ``L <= 20``. ``tests/scoring/test_score.py``
  # exercised exactly that path and passed, because it only asserted shape and dtype.
  # Discriminate on the VOCAB axis alone. Comparing ``ndim`` instead is wrong: multi-state
  # logits are ``(S, L, 21)`` while the one-hot stays ``(L, 21)``, and that legitimate
  # rank mismatch would be misread as indices. (Ambiguous only for a token array whose
  # trailing axis happens to equal the vocab size; pass one-hot explicitly in that case.)
  vocab_size = logits.shape[-1]
  if seq_one_hot.shape[-1] != vocab_size:
    seq_one_hot = jax.nn.one_hot(seq_one_hot.astype("int32"), vocab_size)

  log_probability = jax.nn.log_softmax(logits, axis=-1)
  score = -(seq_one_hot * log_probability).sum(-1)

  # Use the first state's mask when batched (S, L); use full vector when 1-D (L,).
  mask_flat = _residue_mask_for_scoring(mask)
  masked_score_sum = (score * mask_flat).sum(-1)
  mask_sum = mask_flat.sum() + SCORE_EPS

  return masked_score_sum / mask_sum


def make_score_fn(
  model: ModelProtocol,
  decoding_order_fn: DecodingOrderFn = _DEFAULT_DECODING_ORDER_FN,
  inference: bool = True,  # noqa: FBT001, FBT002
) -> ScoreFn:
  """Create a function to score a sequence on a structure using Aminx.

  Args:
    model: Protein or Ligand Equinox checkpoint.
    decoding_order_fn: Decoding order.
    inference: Use ``eqx.nn.inference_mode`` when True.

  Returns:
    JIT scoring function.

  """
  if inference and isinstance(model, eqx.Module):
    model = eqx.nn.inference_mode(model, value=True)

  n_aa = (
    int(getattr(model, "w_s_embed", None).num_embeddings) if hasattr(model, "w_s_embed") else 21
  )

  @partial(
    jax.jit, static_argnames=("multi_state_strategy", "use_rolling_state", "gap_averaging"),
  )
  def score_sequence(
    prng_key: jax.Array,
    sequence: jax.Array,
    structure_coordinates: jax.Array,
    mask: jax.Array,
    residue_index: jax.Array,
    chain_index: jax.Array,
    backbone_noise: float | None = None,
    ar_mask: jax.Array | None = None,
    structure_mapping: jax.Array | None = None,
    tie_group_map: jax.Array | None = None,
    state_position_map: jax.Array | None = None,
    multi_state_strategy: Literal[
      "arithmetic_mean",
      "geometric_mean",
      "product",
    ] = "arithmetic_mean",
    multi_state_temperature: float = 1.0,
    state_weights: jax.Array | None = None,
    bias: jax.Array | None = None,
    use_rolling_state: bool = False,
    ligand_coords: jax.Array | None = None,
    ligand_atom_types: jax.Array | None = None,
    ligand_mask: jax.Array | None = None,
    noise_key: jax.Array | None = None,
    gap_averaging: str | None = None,
    state_lengths: jax.Array | None = None,
    **kwargs,  # Accept but ignore extra kwargs (e.g., _k_neighbors for backward compat)
  ) -> tuple[jax.Array, jax.Array, jax.Array]:

    L = sequence.shape[0]
    S = structure_coordinates.shape[0] if structure_coordinates.ndim == 4 else 1

    # The decoding order is still drawn (and returned) so callers that want an
    # autoregressive factorization can pass the matching ``ar_mask`` back in, but it no
    # longer selects the default mask -- see the ``ar_mask is None`` branch below.
    decoding_order, prng_key = decoding_order_fn(prng_key, L, None, None)
    if ar_mask is None:
      # Full context minus direct self-edge (``1 - I``): single-pass, order-free scoring
      # with ``ar_mask[i, i] == 0``. NOTE (#3266): because ``1 - I`` is cyclic
      # (``ar_mask[j, i] == 1`` for every ``j != i``), neighbour ``j``'s hidden state
      # incorporates ``s_i`` in decoder layer 0 and passes it back into position ``i`` in
      # later decoder layers (``i -> j -> i``). Row ``i`` therefore STILL depends on ``s_i``,
      # so this is NOT upstream ``--conditional_probs_only`` (``p(s_i | s_{-i}, X)``). For
      # strictly self-independent per-position conditionals, decode position ``i`` last
      # (``decoded_last_ar_mask(L, i)``, column ``i`` all zero).
      #
      # Keeping ``1 - I`` as the default preserves single-pass order-free scoring and
      # replaces the old ``generate_ar_mask(decoding_order)``, which was wrong twice over:
      #
      # 1. Before the diagonal fix, its untied branch was ``(row_indices >= col_indices)`` --
      #    NON-strict -- so ``ar_mask[i, i] == 1`` under every permutation. The current
      #    function is self-excluding, but this call site was written against the old one. Because a residue is always
      #    among its own KNN neighbours, ``model/decoder.py`` gated that residue's TRUE
      #    one-hot into its own node update. Measured leak on 1LVB chain A: +0.036243
      #    nats (paired over 8 seeds, sd 0.002482, t = 41.3), i.e. the score was
      #    systematically over-confident by ~2.3x the effect sizes this is used to
      #    resolve. Every reference construction is ``1 - triu(ones)``, self-excluding.
      # 2. It made the score depend on the PRNG key even at ``backbone_noise=0``, since a
      #    fresh order means a fresh mask. That was 100% of the observed seed-to-seed
      #    variance (sd 0.0177 at L=214), and because the runner derives one key per
      #    CANDIDATE, two candidates in one call were scored under different orders --
      #    making every WT/MUT contrast unpaired for no reason.
      #
      # ``full_context_ar_mask`` is order-free, so scoring is now deterministic in the key
      # at ``backbone_noise=0``. ``sampling/conditional_logits.py`` already defaulted this
      # way; this brings the score path in line with it.
      ar_mask_single = full_context_ar_mask(L)
    else:
      ar_mask_single = ar_mask[0] if ar_mask.ndim == 3 else ar_mask

    bundle, config = build_inference_bundle(
      coords=structure_coordinates,
      mask=mask,
      residue_index=residue_index,
      chain_index=chain_index,
      sequence=sequence,
      backbone_noise=backbone_noise if backbone_noise is not None else 0.0,
      ar_mask=ar_mask_single,
      structure_mapping=structure_mapping,
      tie_group_map=tie_group_map,
      state_position_map=state_position_map,
      state_weights=state_weights,
      state_lengths=state_lengths,
      bias=bias,
      ligand_coords=ligand_coords,
      ligand_atom_types=ligand_atom_types,
      ligand_mask=ligand_mask,
      mode="score_conditional",
      inference=True,
    )
    stage_set = make_stage_set(
      strategy=multi_state_strategy,
      strategy_temperature=multi_state_temperature,
      state_weights=state_weights,
      gap_averaging=gap_averaging,
    )

    if noise_key is None:
      logits = score_conditional.kernel(model, prng_key, bundle, config, stage_set)
    else:
      # Backbone noise is drawn from ``noise_key`` (the design-shared per-structure key,
      # N-D2), NOT from the per-candidate ``prng_key``: that one only drives decoding. The
      # decode half is split exactly as ``kernel`` does it.
      _, k_dec = score_conditional.split_keys(prng_key)
      enc = score_conditional.encode(model, noise_key, bundle, config)
      logits = score_conditional.score_from_encoding(model, k_dec, enc, bundle, config, stage_set)

    # Compute score using single-source NLL formula. The logits are in reference order, so the
    # residue mask must be too (the first state's own mask is not, if it is stored elsewhere).
    scoring_mask = (
      mask
      if state_position_map is None and state_lengths is None
      else reference_residue_mask(
        bundle.geometry.mask,
        bundle.conditioning.state_position_map,
        mean_state_lengths(
          bundle.conditioning.state_lengths,
          strategy_takes_presence=takes_presence(stage_set),
          gap_averaging=gap_averaging,
        ),
      )
    )
    nll = _nll_from_logits(logits, sequence, scoring_mask)

    return nll, logits, decoding_order

  return cast("ScoreFn", score_sequence)


make_score_sequence = make_score_fn


class ScoreSplitFns(NamedTuple):
  """The encode-once / score-many halves of :func:`make_score_fn`'s core."""

  encode_structure: Callable[..., EncoderOutput]
  score_candidate: Callable[..., tuple[jax.Array, jax.Array, None]]
  score_pairs: Callable[..., tuple[jax.Array, jax.Array, None]]


def make_score_split_fns(
  model: ModelProtocol,
  decoding_order_fn: DecodingOrderFn | None = None,
  inference: bool = True,  # noqa: FBT001, FBT002
) -> ScoreSplitFns:
  """Split :func:`make_score_fn` into a per-structure encode and a per-candidate score.

  ``make_score_fn``'s jitted core runs encode -> decode for every (structure, sequence) pair,
  but the encoding depends on the structure alone. This returns the two halves separately so a
  caller scoring many candidate sequences on one structure encodes it once:

  - ``encode_structure(coords, mask, residue_index, chain_index, ligand_coords=None,
    ligand_atom_types=None, ligand_mask=None) -> EncoderOutput``. Takes the ligand tensors
    because the ligand conditions the ENCODER; ``score_candidate`` never sees them.
  - ``score_candidate(prng_key, sequence, enc, coords, mask, residue_index, chain_index, *,
    multi_state_strategy="arithmetic_mean", multi_state_temperature=1.0, ar_mask=None) ->
    (nll, logits, None)`` -- returns ``(nll, logits)`` matching ``make_score_fn`` and
    explicit ``None`` in the third slot because split-path scoring never draws a decoding
    order (#3625). ``ar_mask=None`` scores under ``full_context_ar_mask(L)`` (``1 - I``:
    direct self-edge masked, cyclic across decoder layers -- NOT upstream decoded-last
    ``conditional_probs``; see :func:`decoded_last_ar_mask`); an ``(L, L)`` array scores
    under that visibility pattern instead (``ar_mask[i, j] == 1`` iff i sees j, zero
    diagonal).
  - ``score_pairs(prng_keys, sequences, ar_masks, enc, coords, mask, residue_index,
    chain_index, ...) -> (nll, logits, None)`` -- scores all ``K * C`` ``(mask, sequence)``
    pairs in one jitted program, with ``None`` in the third slot.

  ``encode_structure`` takes an optional ``backbone_noise`` level and ``noise_key``
  (defaults ``0.0`` / ``None``, which reproduce the old noise-free encoding exactly). Sharing
  one encoding across candidates is valid because the noise is drawn from a per-STRUCTURE key
  (the same ``fold_in(base_key, structure_idx)`` design uses, N-D2), never from a
  per-candidate key; the runner encodes once per (structure, noise level).

  Args:
    model: Protein or Ligand Equinox checkpoint.
    decoding_order_fn: Deprecated and ignored; retained only for signature compatibility.
      Split-path scoring always uses ``full_context_ar_mask(L)`` or the caller-supplied
      ``ar_mask`` / ``ar_masks`` and never draws or returns a decoding order (#3625).
    inference: Use ``eqx.nn.inference_mode`` when True.

  Returns:
    A :class:`ScoreSplitFns` of functions that call process-wide jitted kernels with
    ``model`` bound, so repeated factory calls share one compile per shape (#3484).
  """
  del decoding_order_fn
  if inference and isinstance(model, eqx.Module):
    model = eqx.nn.inference_mode(model, value=True)

  # The two halves are thin wrappers that bind ``model`` into the MODULE-LEVEL jitted kernels
  # below (debt #3484). They used to be ``jax.jit`` closures defined here, over ``model``: every
  # call of this factory made two new jitted functions with empty caches, and ``runner.score``
  # calls it once per ``score()`` call (and reloads the model each time), so every score() call
  # recompiled both kernels -- about 1 s of a 2.5 s warm call at L=76 (run b25cbd4e). Taking the
  # model as an ARGUMENT keys the jit cache on its structure and array shapes, not its identity,
  # so a freshly loaded checkpoint of the same architecture reuses the compiled executables.

  def encode_structure(
    structure_coordinates: jax.Array,
    mask: jax.Array,
    residue_index: jax.Array,
    chain_index: jax.Array,
    ligand_coords: jax.Array | None = None,
    ligand_atom_types: jax.Array | None = None,
    ligand_mask: jax.Array | None = None,
    backbone_noise: float | jax.Array = 0.0,
    noise_key: jax.Array | None = None,
  ) -> EncoderOutput:
    return _encode_structure_kernel(
      model,
      structure_coordinates,
      mask,
      residue_index,
      chain_index,
      ligand_coords,
      ligand_atom_types,
      ligand_mask,
      _traced_scalar(backbone_noise),
      noise_key,
    )

  def score_candidate(
    prng_key: jax.Array,
    sequence: jax.Array,
    enc: EncoderOutput,
    structure_coordinates: jax.Array,
    mask: jax.Array,
    residue_index: jax.Array,
    chain_index: jax.Array,
    multi_state_strategy: Literal[
      "arithmetic_mean",
      "geometric_mean",
      "product",
    ] = "arithmetic_mean",
    multi_state_temperature: float = 1.0,
    ar_mask: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array, None]:
    return _score_candidate_kernel(
      model,
      prng_key,
      sequence,
      enc,
      structure_coordinates,
      mask,
      residue_index,
      chain_index,
      multi_state_strategy,
      _traced_scalar(multi_state_temperature),
      ar_mask,
    )

  def score_pairs(
    prng_keys: jax.Array,
    sequences: jax.Array,
    ar_masks: jax.Array,
    enc: EncoderOutput,
    structure_coordinates: jax.Array,
    mask: jax.Array,
    residue_index: jax.Array,
    chain_index: jax.Array,
    multi_state_strategy: Literal[
      "arithmetic_mean",
      "geometric_mean",
      "product",
    ] = "arithmetic_mean",
    multi_state_temperature: float = 1.0,
    chunk_size: int | None = None,
  ) -> tuple[jax.Array, jax.Array, None]:
    return _score_pairs_kernel(
      model,
      prng_keys,
      sequences,
      ar_masks,
      enc,
      structure_coordinates,
      mask,
      residue_index,
      chain_index,
      multi_state_strategy,
      _traced_scalar(multi_state_temperature),
      None if chunk_size is None else int(chunk_size),
    )

  return ScoreSplitFns(encode_structure, score_candidate, score_pairs)


def _traced_scalar(value: float | jax.Array) -> jax.Array:
  """A Python float as a float32 array, so ``eqx.filter_jit`` traces it instead of keying on it.

  ``jax.jit`` traced Python scalars; ``filter_jit`` treats every non-array as static, which would
  compile once per distinct noise level or temperature. Arrays and tracers pass through.
  """
  if isinstance(value, jax.Array):  # tracers are jax.Array instances too
    return value
  return jnp.asarray(value, dtype=jnp.float32)


@eqx.filter_jit
def _encode_structure_kernel(
  model: ModelProtocol,
  structure_coordinates: jax.Array,
  mask: jax.Array,
  residue_index: jax.Array,
  chain_index: jax.Array,
  ligand_coords: jax.Array | None,
  ligand_atom_types: jax.Array | None,
  ligand_mask: jax.Array | None,
  backbone_noise: jax.Array,
  noise_key: jax.Array | None,
) -> EncoderOutput:
  """Encode one structure (see :func:`make_score_split_fns`). Jitted once per process per shape."""
  # Sequence / AR mask are left at their defaults: the encoder reads only geometry, ligand
  # and backbone_noise, never the conditioning bundle.
  bundle, config = build_inference_bundle(
    coords=structure_coordinates,
    mask=mask,
    residue_index=residue_index,
    chain_index=chain_index,
    backbone_noise=backbone_noise,
    ligand_coords=ligand_coords,
    ligand_atom_types=ligand_atom_types,
    ligand_mask=ligand_mask,
    mode="score_conditional",
    inference=True,
  )
  # The key only feeds backbone-noise injection. With no noise_key (noise off) keep the
  # historical constant key so the noise-free encoding is bit-identical to before.
  if noise_key is None:
    k_enc, _ = score_conditional.split_keys(jax.random.PRNGKey(0))
  else:
    k_enc = noise_key
  return score_conditional.encode(model, k_enc, bundle, config)


@eqx.filter_jit
def _decode_unconditional_kernel(
  model: ModelProtocol,
  enc: EncoderOutput,
  structure_coordinates: jax.Array,
  mask: jax.Array,
  residue_index: jax.Array,
  chain_index: jax.Array,
  multi_state_strategy: Literal["arithmetic_mean", "geometric_mean", "product"],
  multi_state_temperature: jax.Array,
) -> jax.Array:
  """Unconditional decode from a precomputed encoding (mirrors ``UnconditionalDecode``)."""
  from xtrax.tiling import Vmap  # noqa: PLC0415

  from aminx.inference.decode.factory import make_decode_fn  # noqa: PLC0415, TID251
  from aminx.inference.decode.mode import UnconditionalMode  # noqa: PLC0415, TID251

  if isinstance(model, eqx.Module):
    model = eqx.nn.inference_mode(model, value=True)
  bundle, config = build_inference_bundle(
    coords=structure_coordinates,
    mask=mask,
    residue_index=residue_index,
    chain_index=chain_index,
    backbone_noise=0.0,
    mode="score_unconditional",
    inference=True,
  )
  stage_set = make_stage_set(
    strategy=multi_state_strategy,
    strategy_temperature=multi_state_temperature,
    state_weights=None,
  )
  decode_fn = make_decode_fn(model, mode=UnconditionalMode(), strategy=Vmap())
  return decode_fn(jax.random.PRNGKey(0), enc, bundle, config, stage_set)


def _score_unconditional_from_encoding(
  model: ModelProtocol,
  enc: EncoderOutput,
  structure_coordinates: jax.Array,
  mask: jax.Array,
  residue_index: jax.Array,
  chain_index: jax.Array,
  *,
  multi_state_strategy: Literal["arithmetic_mean", "geometric_mean", "product"] = "arithmetic_mean",
  multi_state_temperature: float = 1.0,
) -> jax.Array:
  """Compute unconditional logits ``p(s_i | X)`` from a cached encoder output."""
  return _decode_unconditional_kernel(
    model,
    enc,
    structure_coordinates,
    mask,
    residue_index,
    chain_index,
    multi_state_strategy,
    _traced_scalar(multi_state_temperature),
  )


@eqx.filter_jit
def _score_pairs_kernel(
  model: ModelProtocol,
  prng_keys: jax.Array,
  sequences: jax.Array,
  ar_masks: jax.Array,
  enc: EncoderOutput,
  structure_coordinates: jax.Array,
  mask: jax.Array,
  residue_index: jax.Array,
  chain_index: jax.Array,
  multi_state_strategy: Literal["arithmetic_mean", "geometric_mean", "product"],
  multi_state_temperature: jax.Array,
  chunk_size: int | None,
) -> tuple[jax.Array, jax.Array, None]:
  """Score every (mask, sequence) pair against one encoding in ONE program (#3485).

  ``sequences`` is ``(C, L)`` token ids, ``ar_masks`` is ``(K, L, L)`` and ``prng_keys`` is
  ``(C, 2)``. Pair ``p`` is mask ``p // C`` on sequence ``p % C`` (mask-major), gathered by index
  inside the map so K copies of either are never materialised. The pairs are mapped with xtrax
  ``chunked_map``: a vmap when ``chunk_size`` is ``None``, else a ``lax.map`` over tiles of
  ``chunk_size`` (the candidate-axis planner's choice). Module level and jitted, with the tile
  size static, so a second call with the same shapes reuses the executable; a ``lax.map`` built
  around a per-call closure recompiled on every call (2.7-3.1 s at K=64, C=7, L=512 on GPU).

  Returns ``(nll, logits, None)`` with a leading ``K * C`` pair axis (no decoding order is
  drawn or used; #3625).
  """
  from xtrax.transforms.map import chunked_map  # noqa: PLC0415

  n_seq = sequences.shape[0]

  def _one(pair: jax.Array) -> tuple[jax.Array, jax.Array, None]:
    k, n = pair // n_seq, pair % n_seq
    return _score_candidate_kernel(
      model,
      prng_keys[n],
      jax.nn.one_hot(sequences[n], 21),
      enc,
      structure_coordinates,
      mask,
      residue_index,
      chain_index,
      multi_state_strategy,
      multi_state_temperature,
      ar_masks[k],
    )

  return chunked_map(_one, jnp.arange(ar_masks.shape[0] * n_seq), batch_size=chunk_size)


@eqx.filter_jit
def _score_candidate_kernel(
  model: ModelProtocol,
  prng_key: jax.Array,
  sequence: jax.Array,
  enc: EncoderOutput,
  structure_coordinates: jax.Array,
  mask: jax.Array,
  residue_index: jax.Array,
  chain_index: jax.Array,
  multi_state_strategy: Literal["arithmetic_mean", "geometric_mean", "product"],
  multi_state_temperature: jax.Array,
  ar_mask: jax.Array | None,
) -> tuple[jax.Array, jax.Array, None]:
  """Decode + NLL for one candidate (see :func:`make_score_split_fns`). Jitted once per shape."""
  L = sequence.shape[0]
  # ``ar_mask=None`` keeps the full-context default (``1 - I``); a supplied (L, L) mask replaces
  # it -- see ScoringSpecification. No decoding order participates in scoring, so none is drawn
  # and the third return slot is ``None`` (#3625).
  bundle, config = build_inference_bundle(
    coords=structure_coordinates,
    mask=mask,
    residue_index=residue_index,
    chain_index=chain_index,
    sequence=sequence,
    backbone_noise=0.0,
    ar_mask=full_context_ar_mask(L) if ar_mask is None else ar_mask,
    mode="score_conditional",
    inference=True,
  )
  stage_set = make_stage_set(
    strategy=multi_state_strategy,
    strategy_temperature=multi_state_temperature,
    state_weights=None,
  )
  _, k_dec = score_conditional.split_keys(prng_key)
  logits = score_conditional.score_from_encoding(model, k_dec, enc, bundle, config, stage_set)
  nll = _nll_from_logits(logits, sequence, mask)
  return nll, logits, None


def score(
  prng_key: PRNGKeyArray,
  model: ModelProtocol,
  structure_coordinates: jax.Array,
  mask: jax.Array,
  residue_index: jax.Array,
  chain_index: jax.Array,
  sequence: jax.Array | None = None,
  backbone_noise: float | None = None,
  ar_mask: jax.Array | None = None,
  structure_mapping: jax.Array | None = None,
  tie_group_map: jax.Array | None = None,
  state_position_map: jax.Array | None = None,
  multi_state_strategy: Literal["arithmetic_mean", "geometric_mean", "product"] = "arithmetic_mean",
  multi_state_temperature: float = 1.0,
  state_weights: jax.Array | None = None,
  bias: jax.Array | None = None,
  use_rolling_state: bool = False,
  ligand_coords: jax.Array | None = None,
  ligand_atom_types: jax.Array | None = None,
  ligand_mask: jax.Array | None = None,
  gap_averaging: str | None = None,
  state_lengths: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Score a sequence on a structure using the default scoring function.

  This is a convenience wrapper around `make_score_fn`.

  Args:
      prng_key: JAX random key.
      model: A Aminx Equinox model instance.
      structure_coordinates: Atomic coordinates (N, 4, 3).
      mask: Alpha carbon mask indicating valid residues.
      residue_index: Residue indices.
      chain_index: Chain indices.
      sequence: Protein sequence to score.
      backbone_noise: Noise level for backbone coordinates.
      ar_mask: Optional ``(L, L)`` autoregressive visibility mask for scoring. ``None`` uses
          ``full_context_ar_mask(L)`` (``1 - I``: direct self-edges masked, cyclic across
          decoder layers, so row ``i`` still depends on ``s_i``; NOT upstream decoded-last
          ``conditional_probs``). Pass :func:`decoded_last_ar_mask` for strictly
          self-independent ``p(s_i | s_{-i}, X)`` or
          :func:`~aminx.utils.autoregression.ar_mask_from_decoding_order` for a causal
          factorisation.
      structure_mapping: Mapping between structures.
      tie_group_map: Groups of tied positions.
      state_position_map: Cross-state residue alignment for multi-state PoE fusion,
          shape (S, L); -1 marks an indel. Only meaningful when structure_coordinates
          carries a genuine leading S axis (ndim == 4).
      multi_state_strategy: How to combine multi-state logits.
      multi_state_temperature: Temperature for multi-state combination.
      state_weights: Weights for each state.
      bias: Sequence bias.
      use_rolling_state: Use rolling state scan vs vmap.
      ligand_coords: Ligand coordinates.
      ligand_atom_types: Ligand atom types.
      ligand_mask: Ligand atom mask.
      gap_averaging: What a mean does where a state lacks a position: ``"present_states"``
          (default) or ``"all_states"``.
      state_lengths: ``(S,)`` length of each state before padding. Without it a padded
          position counts as present, since the mask cannot tell it from an unresolved residue.

  Returns:
      Tuple of (masked average score, logits, decoding order).

  """
  score_fn = make_score_fn(model)
  return cast(
    "tuple[jax.Array, jax.Array, jax.Array]",
    score_fn(
      prng_key=prng_key,
      sequence=sequence,
      structure_coordinates=structure_coordinates,
      mask=mask,
      residue_index=residue_index,
      chain_index=chain_index,
      backbone_noise=backbone_noise,
      ar_mask=ar_mask,
      structure_mapping=structure_mapping,
      tie_group_map=tie_group_map,
      state_position_map=state_position_map,
      multi_state_strategy=multi_state_strategy,
      multi_state_temperature=multi_state_temperature,
      state_weights=state_weights,
      bias=bias,
      use_rolling_state=use_rolling_state,
      ligand_coords=ligand_coords,
      ligand_atom_types=ligand_atom_types,
      ligand_mask=ligand_mask,
      gap_averaging=gap_averaging,
      state_lengths=state_lengths,
    ),
  )
