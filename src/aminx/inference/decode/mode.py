"""DecodeMode sealed union (app-side, Task 4).

Four frozen dataclass variants representing decode strategies:
  - ConditionalMode: condition on structure + sequence
  - UnconditionalMode: no sequence conditioning
  - AutoregressiveMode: sequential decoding with wave iteration
  - STEMode: scoring-based sequence refinement (wraps an inner mode)

Per spec (Task 4.2), AutoregressiveMode has no W-axis fields; the wave-axis
iterator is a structural invariant on AutoregressiveDecode, not a user knob.
Pass AutoregressiveConfig(inference_only=True) via
make_decode_fn(..., autoregressive_config=...) to request lax.while_loop for
the wave axis -- this dramatically reduces compilation time (single XLA
WhileOp vs. an unrolled Scan) but makes the path not reverse-mode
differentiable. Always False (the default) for training; safe for any
sampling/inference use since AR decoding is never used in a training/grad
path in aminx.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ConditionalMode:
  """Decode mode: condition on structure + sequence."""


@dataclass(frozen=True)
class UnconditionalMode:
  """Decode mode: no sequence conditioning."""


@dataclass(frozen=True)
class AutoregressiveMode:
  """Decode mode: sequential decoding with wave iteration.

  Notes
  -----
  Risk D-3 mitigation: no user-facing W-axis iterator knob. The choice of
  scan vs. while_loop is gated behind AutoregressiveConfig.inference_only
  rather than an iterator type argument.

  """


@dataclass(frozen=True)
class AutoregressiveConfig:
  """Configuration for autoregressive decoding.

  Parameters
  ----------
  inference_only : bool, default False
      When True, the wave axis uses ``jax.lax.while_loop`` instead of
      ``jax.lax.scan``.  ``while_loop`` lowers to a single XLA WhileOp and
      compiles significantly faster than a Scan op for large wave counts,
      but it is **not reverse-mode differentiable**.

      Set this to True for inference / benchmarking.  Leave False (default)
      for any path that requires gradients through the AR loop.
  incremental : {"auto", "off", "force"}, default "auto"
      Decoder work per wave. ``"off"`` re-runs the decoder over all L positions at every
      wave and keeps the wave's rows: O(L^2 k) per sequence. The incremental path decodes
      only the wave's positions against a per-layer cache of already-decoded positions
      (the reference's ``h_V_stack``): O(L k) per sequence, with identical tokens and logits
      whenever its preconditions hold (see ``AutoregressiveDecode``): schedule/mask
      consistency, an **identity** ``state_position_map`` (non-identity/gapped multistate
      alignments fall back to ``"off"`` under ``"auto"``), and a slab large enough for every
      wave's tie group. ``"auto"`` checks those preconditions on device once per sample and
      falls back to ``"off"`` when they fail; ``"force"`` skips the check (benchmarks/tests;
      the caller guarantees all preconditions, including an identity ``state_position_map``).
  max_positions_per_wave : int | None, default None
      Static capacity of the incremental path's per-wave position slab. Default
      ``G * P`` from the wave schedule's shape. A tie group can cover more positions than
      the schedule lists (both ``WaveScheduleBundle.from_decoding_order`` /
      ``with_decoding_order`` and ``WaveScheduleBundle.empty()`` have ``G * P == 1``);
      raise this to at least the largest tie-group size there, otherwise ``"auto"`` falls
      back to ``"off"``.
  intent_loop : bool, default False
      When True, the wave axis is ``xtrax.intent.loop``, which runs one ``while_loop``
      unless JAX differentiates it and then runs ``lax.scan``; ``inference_only`` is
      ignored. Experimental: needs xtrax with ``xtrax.intent`` (raises ImportError
      otherwise).
  failed_check : {"raise", "mark_output_caller_must_check"}, default "raise"
      What a failed data-dependent check does. The second value is for ``jax.export``: nothing
      is raised, tokens become -128 and logits NaN, and **the caller must check** for them.
      See ``AutoregressiveDecode``.

  """

  inference_only: bool = False
  incremental: Literal["auto", "off", "force"] = "auto"
  max_positions_per_wave: int | None = None
  intent_loop: bool = False
  failed_check: Literal["raise", "mark_output_caller_must_check"] = "raise"


@dataclass(frozen=True)
class STEMode:
  """Decode mode: scoring-based sequence refinement (STE).

  Wraps an inner decode mode (typically ConditionalMode) and applies
  iterative gradient-based refinement.

  Parameters
  ----------
  inner_mode : ConditionalMode, default=ConditionalMode()
      The inner decoding strategy used for gradient computation.
  iterations : int, default=100
      Number of STE refinement iterations.

  """

  inner_mode: ConditionalMode = ConditionalMode()
  iterations: int = 100


DecodeMode = ConditionalMode | UnconditionalMode | AutoregressiveMode | STEMode

__all__ = [
  "AutoregressiveConfig",
  "AutoregressiveMode",
  "ConditionalMode",
  "DecodeMode",
  "STEMode",
  "UnconditionalMode",
]
