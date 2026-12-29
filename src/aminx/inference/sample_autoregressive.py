"""Autoregressive sampling kernel for Aminx.

This kernel implements the core sampling loop, optimized for JIT and vmap.
It consumes a unified InferenceBundle and returns a structured SampleResult.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

if TYPE_CHECKING:
  from aminx.model.mpnn import Aminx
  from aminx.tiling.strategy import AxisStrategy
  from aminx.types.arrays import PRNGKeyArray
  from aminx.types.bundles import InferenceBundle, PackerResult
  from aminx.types.configs import InferenceConfig
  from aminx.types.encodings import EncoderOutput
  from aminx.types.stages import StageSet


class SampleResult(eqx.Module):
  """Result of an autoregressive sampling run.

  ``sequence`` MAY CONTAIN ``UNDRAWN_TOKEN`` (-1), at any position the wave schedule never
  covered. Treat it as data, not as a residue index.

  Two constructions can leave a position undecided, and both are supported features rather
  than error states:

  * a **partial wave schedule** -- a caller that schedules only the positions it needs and
    leaves the rest permanently undecided (see
    ``generate_wave_ar_mask``'s docstring and
    ``tests/utils/test_autoregression.py::test_generate_wave_ar_mask_partial_schedule_does_not_leak_omitted_positions``);
  * **bucket padding** -- ``tiling/pad.py`` extends the wave axis without adding group
    coverage for the padded tail, so padded positions are never scheduled.

  Before 2026-08-27 those positions came back as token 0, which is ALANINE -- indistinguishable
  from a real, deliberately-sampled alanine. -1 is the honest value, and callers must handle
  it rather than have a plausible lie handed to them.

  CONSUMER CONTRACT. One-hot it (``jax.nn.one_hot(-1, 21)`` is the all-zero vector, so an
  undecided position contributes no sequence signal) or test it explicitly. Do NOT use it as
  an array index without checking: -1 silently wraps to the last element, and a cast to an
  unsigned dtype turns it into a large positive value (uint8 -> 255). If your code requires a
  fully-decoded sequence, say so with an explicit check rather than assuming -- every
  in-library schedule constructor produces a full-length order today, so the assumption holds
  by accident of current callers, not by contract.
  """

  sequence: Int[Array, "L"]
  logits: Float[Array, "L 21"]
  packer_result: PackerResult | None = None


def gumbel_noise_for_key(prng_key: PRNGKeyArray, length: int) -> Float[Array, "L 21"]:
  """Gumbel noise the key path draws, one ``(21,)`` row per tie-group id.

  Row ``g`` is ``gumbel(fold_in(k_dec, g), (21,))`` in float32, where ``k_dec`` is the
  decode half of ``split(prng_key)`` — the same key ``_fuse_and_sample`` folds with the
  tie-group id before ``jax.random.categorical``. ``categorical`` is
  ``argmax(logits + gumbel)``, so passing this array as ``gumbel_noise`` reproduces the
  key path's tokens.
  """
  _, k_dec = jax.random.split(prng_key)
  group_ids = jnp.arange(length, dtype=jnp.int32)
  subkeys = jax.vmap(lambda gid: jax.random.fold_in(k_dec, gid))(group_ids)
  return jax.vmap(lambda k: jax.random.gumbel(k, (21,), dtype=jnp.float32))(subkeys)


def kernel(
  model: Aminx,
  prng_key: PRNGKeyArray,
  bundle: InferenceBundle,
  config: InferenceConfig,
  stage_set: StageSet,
  *,
  inference_only: bool = False,
  state_strategy: AxisStrategy | None = None,
  gumbel_noise: Float[Array, "L 21"] | None = None,
  max_positions_per_wave: int | None = None,
  failed_check: Literal["raise", "mark_output_caller_must_check"] = "raise",
) -> SampleResult:
  """Autoregressive sampling kernel.

  Optimized to encode features once and then iterate through the decoding waves.
  Delegates to unified driver for autoregressive decoding. Side-chain context
  (atom_37/atom_37_mask) is packaged onto the GeometryBundle by
  build_inference_bundle, not accepted as loose kernel kwargs (see #105).

  Args:
    inference_only: When True, the wave axis uses lax.while_loop instead of
      lax.scan (single XLA WhileOp -- much faster to compile, especially for
      long sequences / many wave counts). Not reverse-mode differentiable --
      never set True on a path that needs gradients through the AR loop
      (training never calls this kernel, so this is safe for any sampling use).
    state_strategy: State-axis (bundle.geometry.n_states) Vmap/SafeMap strategy.
      None (default) preserves prior behavior (Vmap -- correct for the
      num_states=1 single-structure campaign path in sampling/sample.py).
      Multi-state callers (sampling/multistate_poe.py) MUST pass a strategy
      resolved via BatchPlanner against the aminx.tiling.axes.N_STATES
      template (default_batch_size=1): an unconditional Vmap here batches
      ALL states through every decoder layer's MLPs simultaneously, and at
      production sample counts this produces a single fused GEMM XLA's
      autotuner cannot find a valid kernel config for (observed: sample_
      count=128 crashed after an 809s compile with "Autotuning failed for
      HLO: f32[128,12582912]{1,0} fusion(...)"; sample_count=512 failed
      differently, "9 out of 89 instructions" -- both against a
      hand-tuned linear activation_bytes_per_element estimate in
      multistate_poe.py that only ever fed a single-axis BatchPlanner.plan
      call for n_samples, with the state axis never resolved through
      BatchPlanner at all despite N_STATES already declaring the correct
      default_batch_size=1 SafeMap-per-state convention).
    gumbel_noise: Optional pre-drawn Gumbel noise table of shape ``(L, 21)``
      used by the export path instead of in-graph PRNG sampling.
    max_positions_per_wave: Optional static slab capacity forwarded to
      ``AutoregressiveConfig(max_positions_per_wave=...)`` so tied schedules
      (``with_decoding_order`` or ``WaveScheduleBundle.empty()``) stay on the
      incremental decoder path when tie groups have size >= 2.
    failed_check: ``"raise"`` (default), or ``"mark_output_caller_must_check"`` for
      ``jax.export``: nothing is raised, and **the caller must check** for tokens of -128 and
      NaN logits. See ``AutoregressiveDecode``.

  """
  k_enc, k_dec = jax.random.split(prng_key)
  enc = encode_for_sampling(model, bundle, k_enc, config)
  return decode_sampling(
    model,
    k_dec,
    enc,
    bundle,
    config,
    stage_set,
    state_strategy=state_strategy,
    inference_only=inference_only,
    gumbel_noise=gumbel_noise,
    max_positions_per_wave=max_positions_per_wave,
    failed_check=failed_check,
  )


def encode_for_sampling(
  model: Aminx,
  bundle: InferenceBundle,
  k_enc: PRNGKeyArray,
  config: InferenceConfig,
) -> EncoderOutput:
  """Run the structure encoder for autoregressive sampling (rolling state disabled).

  Depends on ``k_enc`` only through ``fold_in(k_enc, 0)`` in the encoder, and on
  ``backbone_noise`` through the coordinate noise draw. Callers that share one encode
  across many decoding keys must pass the same ``k_enc`` and ``backbone_noise == 0``.
  """
  from aminx.inference.encode import make_encode_fn

  encode_fn = make_encode_fn(model, use_rolling_state=False)
  return encode_fn(bundle, k_enc, config)


def decode_sampling(
  model: Aminx,
  k_dec: PRNGKeyArray,
  enc: EncoderOutput,
  bundle: InferenceBundle,
  config: InferenceConfig,
  stage_set: StageSet,
  *,
  state_strategy: AxisStrategy | None = None,
  inference_only: bool = False,
  gumbel_noise: Float[Array, "L 21"] | None = None,
  max_positions_per_wave: int | None = None,
  failed_check: Literal["raise", "mark_output_caller_must_check"] = "raise",
) -> SampleResult:
  """Autoregressive decode of an existing encoder output (see ``encode_for_sampling``)."""
  from xtrax.tiling import Vmap

  from aminx.inference.decode.factory import make_decode_fn
  from aminx.inference.decode.mode import AutoregressiveConfig, AutoregressiveMode

  decode_fn = make_decode_fn(
    model=model,
    mode=AutoregressiveMode(),
    strategy=state_strategy if state_strategy is not None else Vmap(),
    autoregressive_config=AutoregressiveConfig(
      inference_only=inference_only,
      max_positions_per_wave=max_positions_per_wave,
      failed_check=failed_check,
    ),
  )
  return decode_fn(k_dec, enc, bundle, config, stage_set, gumbel_noise=gumbel_noise)
