"""AntiBMPNN design descriptors (upstream-derived) and aminx-only CDR-bias utilities.

UPSTREAM-DERIVED, graded against the real ``peptides`` call in scripts/parity/antibmpnn_parity_v3.py:
``compute_cdr_physicochemical_descriptors`` (PD1/PD2 means and Lehninger net charge, as in
AntiBMPNN ``helper_scripts/parsing_design_result.py:49,53``: ``physical_descriptors()`` and ``charge(pH=7.4)``).

AMINX-ONLY, NO UPSTREAM COUNTERPART (verified 261104: neither ``Running_AntiBMPNN_run.py`` nor
``protein_mpnn_utils.py`` contains any CDR, scheme or numbering logic; the real design flow selects
positions with ``make_fixed_positions_dict.py --specify_non_fixed``): ``build_cdr_region_mask``,
``CDRRegionMasks``, ``CDRFrequencyLogitTransform`` and ``make_cdr_frequency_logit_transform``. They are
kept only because other aminx code imports them; they are not an AntiBMPNN feature and nothing here
grades them against upstream (debt 3244).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from aminx.io.residue_numbering import check_declared_numbers, is_structure, printed_numbers

if TYPE_CHECKING:
  from collections.abc import Callable, Mapping

  from proxide.core.containers import Protein

  from aminx.types.arrays import ChainIndex, Logits, ProteinMask, ResidueIndex, Sequence

  BatchLogitFn = Callable[..., jax.Array]

# Standard 21-token Aminx alphabet: "ACDEFGHIKLMNPQRSTVWYX"
# Indices 0..19 are the 20 standard amino acids in alphabetical one-letter order;
# index 20 ('X') is the unknown/padding token (always neutral / 0.0).
ALPHABET_21: str = "ACDEFGHIKLMNPQRSTVWYX"

# Physical descriptors PD1 (related to residue volume) and PD2 (related to hydrophilicity),
# Barley et al. (2018) J. Chem. Inf. Model. 58(2):234-243, in Aminx 21-token alphabetical order
# (A..Y, X=0.0). These are the values of ``peptides.tables.PHYSICAL_DESCRIPTORS`` (peptides 0.5.0), the
# table behind ``peptides.Peptide.physical_descriptors()`` that AntiBMPNN's
# ``helper_scripts/parsing_design_result.py:49`` calls. An earlier hand-typed table here did not match
# it (max |delta| 1.5 on GSGSGS); scripts/parity/antibmpnn_parity_v3.py grades this against the real call.
BARLEY_PD1_VOLUME: tuple[float, ...] = (
  -2.9,  # A (0)
  -1.89,  # C (1)
  -0.92,  # D (2)
  0.16,  # E (3)
  2.22,  # F (4)
  -4.04,  # G (5)
  0.83,  # H (6)
  0.51,  # I (7)
  0.92,  # K (8)
  0.52,  # L (9)
  0.92,  # M (10)
  -0.68,  # N (11)
  -1.25,  # P (12)
  0.36,  # Q (13)
  2.41,  # R (14)
  -2.36,  # S (15)
  -1.19,  # T (16)
  -0.65,  # V (17)
  4.28,  # W (18)
  2.75,  # Y (19)
  0.0,  # X (20)
)

BARLEY_PD2_HYDRO: tuple[float, ...] = (
  -1.03,  # A (0)
  0.15,  # C (1)
  1.23,  # D (2)
  1.28,  # E (3)
  -1.47,  # F (4)
  0.01,  # G (5)
  1.15,  # H (6)
  -1.32,  # I (7)
  1.23,  # K (8)
  -1.4,  # L (9)
  -1.42,  # M (10)
  0.79,  # N (11)
  -0.64,  # P (12)
  1.09,  # Q (13)
  1.31,  # R (14)
  0.38,  # S (15)
  0.28,  # T (16)
  -1.27,  # V (17)
  -0.18,  # W (18)
  -0.18,  # Y (19)
  0.0,  # X (20)
)

# Lehninger pKa table used by peptides.Peptide.charge(pKscale="Lehninger") in AntiBMPNN
LEHNINGER_PKA: dict[str, float] = {
  "N_term": 9.69,
  "C_term": 2.34,
  "K": 10.53,
  "R": 12.48,
  "H": 6.00,
  "D": 3.65,
  "E": 4.25,
  "C": 8.18,
  "Y": 10.07,
}

# Precomputed JAX lookup tables at module import time for JIT safety
_PD1_TABLE: jax.Array = jnp.array(BARLEY_PD1_VOLUME, dtype=jnp.float32)
_PD2_TABLE: jax.Array = jnp.array(BARLEY_PD2_HYDRO, dtype=jnp.float32)

# Chothia and IMGT inclusive residue-number bounds: (start, end)
_CDR_BOUNDS: dict[str, dict[str, tuple[int, int]]] = {
  "chothia": {
    "h1": (26, 32),
    "h2": (52, 56),
    "h3": (95, 102),
    "l1": (24, 34),
    "l2": (50, 56),
    "l3": (89, 97),
  },
  "imgt": {
    "h1": (27, 38),
    "h2": (56, 65),
    "h3": (105, 117),
    "l1": (27, 38),
    "l2": (56, 65),
    "l3": (105, 117),
  },
}


class CDRRegionMasks(NamedTuple):
  """Boolean masks ``(N,)`` identifying each antibody CDR loop and union region.

  Attributes
  ----------
  h1 : jax.Array
    Boolean mask of shape ``(N,)`` for CDR-H1 residues.
  h2 : jax.Array
    Boolean mask of shape ``(N,)`` for CDR-H2 residues.
  h3 : jax.Array
    Boolean mask of shape ``(N,)`` for CDR-H3 residues.
  l1 : jax.Array
    Boolean mask of shape ``(N,)`` for CDR-L1 residues.
  l2 : jax.Array
    Boolean mask of shape ``(N,)`` for CDR-L2 residues.
  l3 : jax.Array
    Boolean mask of shape ``(N,)`` for CDR-L3 residues.
  heavy_cdr : jax.Array
    Boolean mask ``h1 | h2 | h3`` of shape ``(N,)``.
  light_cdr : jax.Array
    Boolean mask ``l1 | l2 | l3`` of shape ``(N,)``.
  any_cdr : jax.Array
    Boolean mask ``heavy_cdr | light_cdr`` of shape ``(N,)``.
  """

  h1: jax.Array
  h2: jax.Array
  h3: jax.Array
  l1: jax.Array
  l2: jax.Array
  l3: jax.Array
  heavy_cdr: jax.Array
  light_cdr: jax.Array
  any_cdr: jax.Array


def build_cdr_region_mask(
  residue_index: ResidueIndex | Protein,
  chain_index: ChainIndex | None = None,
  *,
  residue_numbers: Literal["pdb"] | None = None,
  heavy_chain_id: int | None = 0,
  light_chain_id: int | None = 1,
  scheme: str = "chothia",
  mask: ProteinMask | None = None,
  cdr_ranges: Mapping[str, tuple[int, int]] | None = None,
) -> CDRRegionMasks:
  """Construct boolean masks for CDR loops under Chothia or IMGT numbering.

  Parameters
  ----------
  residue_index : Protein | ResidueIndex
    A parsed structure (recommended: its printed numbers and chains are read from it), or the
    residue numbers **printed in the file**, shape ``(N,)``. These are not
    ``protein.residue_index`` for a file with insertion codes, which holds model positions.
  chain_index : ChainIndex | None
    Per-residue chain identifier of shape ``(N,)``. Required with an array, refused with a
    structure.
  residue_numbers : {"pdb"} | None, optional
    With an array, ``"pdb"`` declares that it holds the printed numbers. Without it a
    ``UserWarning`` is raised.
  heavy_chain_id : int | None, default=0
    Chain index corresponding to the antibody heavy chain, or ``None`` if absent.
  light_chain_id : int | None, default=1
    Chain index corresponding to the antibody light chain, or ``None`` if absent.
  scheme : str, default="chothia"
    Numbering scheme name (``"chothia"`` or ``"imgt"``).
  mask : ProteinMask | None, optional
    Optional valid-residue mask of shape ``(N,)``. Invalid positions (``mask <= 0``)
    are excluded from all CDR masks.
  cdr_ranges : Mapping[str, tuple[int, int]] | None, optional
    Optional custom inclusive ``(start, end)`` residue-number bounds keyed by loop
    name (``"h1".."l3"``, case-insensitive).

  Returns
  -------
  CDRRegionMasks
    NamedTuple of boolean masks of shape ``(N,)`` for H1..H3, L1..L3, heavy_cdr,
    light_cdr, and any_cdr.

  Raises
  ------
  ValueError
    If ``scheme`` is not ``"chothia"`` or ``"imgt"``, or ``chain_index`` is given with a
    structure or missing with an array.
  """
  if is_structure(residue_index):
    if chain_index is not None:
      msg = "chain_index is read from the structure; do not pass it as well."
      raise ValueError(msg)
    structure = residue_index
    residue_index = jnp.asarray(printed_numbers(structure))
    chain_index = jnp.asarray(structure.chain_index)
  else:
    if chain_index is None:
      msg = "chain_index is required when residue numbers are given as an array."
      raise ValueError(msg)
    check_declared_numbers(residue_numbers, "build_cdr_region_mask")
  scheme_key = scheme.lower()
  if scheme_key not in _CDR_BOUNDS:
    msg = f"Unknown CDR numbering scheme {scheme!r}; expected one of {sorted(_CDR_BOUNDS)}."
    raise ValueError(msg)

  bounds = dict(_CDR_BOUNDS[scheme_key])
  if cdr_ranges is not None:
    for k, v in cdr_ranges.items():
      bounds[k.lower()] = v
  valid = jnp.ones_like(residue_index, dtype=jnp.bool_) if mask is None else (mask > 0)

  if heavy_chain_id is not None:
    is_heavy = valid & (chain_index == heavy_chain_id)
  else:
    is_heavy = jnp.zeros_like(valid, dtype=jnp.bool_)

  if light_chain_id is not None:
    is_light = valid & (chain_index == light_chain_id)
  else:
    is_light = jnp.zeros_like(valid, dtype=jnp.bool_)

  h1_lo, h1_hi = bounds["h1"]
  h2_lo, h2_hi = bounds["h2"]
  h3_lo, h3_hi = bounds["h3"]
  l1_lo, l1_hi = bounds["l1"]
  l2_lo, l2_hi = bounds["l2"]
  l3_lo, l3_hi = bounds["l3"]

  h1 = is_heavy & (residue_index >= h1_lo) & (residue_index <= h1_hi)
  h2 = is_heavy & (residue_index >= h2_lo) & (residue_index <= h2_hi)
  h3 = is_heavy & (residue_index >= h3_lo) & (residue_index <= h3_hi)

  l1 = is_light & (residue_index >= l1_lo) & (residue_index <= l1_hi)
  l2 = is_light & (residue_index >= l2_lo) & (residue_index <= l2_hi)
  l3 = is_light & (residue_index >= l3_lo) & (residue_index <= l3_hi)

  heavy_cdr = h1 | h2 | h3
  light_cdr = l1 | l2 | l3
  any_cdr = heavy_cdr | light_cdr

  return CDRRegionMasks(
    h1=h1,
    h2=h2,
    h3=h3,
    l1=l1,
    l2=l2,
    l3=l3,
    heavy_cdr=heavy_cdr,
    light_cdr=light_cdr,
    any_cdr=any_cdr,
  )


_REGION_NAMES: tuple[str, ...] = (
  "h1",
  "h2",
  "h3",
  "l1",
  "l2",
  "l3",
  "heavy_cdr",
  "light_cdr",
  "any_cdr",
)

# Aggregate region -> the regions it contains. A weighted key and any region it contains (or that
# contains it) cover the same positions, so such a pair is refused as an overlap.
_REGION_CONTAINS: dict[str, frozenset[str]] = {
  "any_cdr": frozenset(_REGION_NAMES) - {"any_cdr"},
  "heavy_cdr": frozenset({"h1", "h2", "h3"}),
  "light_cdr": frozenset({"l1", "l2", "l3"}),
}


def _compute_region_scale(
  cdr_mask: CDRRegionMasks | jax.Array,
  region_masks: CDRRegionMasks | None = None,
  region_weights: Mapping[str, float] | None = None,
) -> jax.Array:
  """Compute per-position float32 scale from the CDR mask and optional per-region weights.

  Without ``region_weights`` the result is the CDR mask itself (1.0 inside CDRs, else 0.0).

  With ``region_weights`` the semantics are:

  - Each weighted key multiplies the positions of its region by its weight.
  - A CDR position in no weighted region keeps scale 1.0 (unspecified regions are unscaled).
  - Keys are region names, case-insensitive, from ``h1..h3``, ``l1..l3``, ``heavy_cdr``,
    ``light_cdr`` and ``any_cdr``. An unknown key raises ``ValueError``.
  - Two keys whose regions overlap (an aggregate and one of its loops, ``any_cdr`` with any
    other region, or two names that differ only by case) raise ``ValueError``: the shared
    positions would otherwise be ambiguous or double-counted.
  - Weights need loop labels: pass a :class:`CDRRegionMasks` ``cdr_mask`` or ``region_masks``.
    A plain mask array with weights raises ``ValueError`` rather than ignoring the weights.

  Overlap and unknown-key checks depend only on the key names, so they are static under ``jit``.
  """
  if isinstance(cdr_mask, CDRRegionMasks):
    base_mask = cdr_mask.any_cdr.astype(jnp.float32)
    eff_regions = cdr_mask if region_masks is None else region_masks
  else:
    base_mask = jnp.asarray(cdr_mask, dtype=jnp.float32)
    eff_regions = region_masks

  if not region_weights:
    return base_mask

  norm_weights = {k.lower(): float(v) for k, v in region_weights.items()}
  if len(norm_weights) != len(region_weights):
    msg = (
      f"region_weights keys overlap: {sorted(region_weights)} contain names that differ only "
      "by case."
    )
    raise ValueError(msg)
  unknown = sorted(set(norm_weights) - set(_REGION_NAMES))
  if unknown:
    msg = (
      f"region_weights has unknown region(s) {unknown}; expected a subset of {list(_REGION_NAMES)}."
    )
    raise ValueError(msg)
  names = sorted(norm_weights)
  for i, a in enumerate(names):
    for b in names[i + 1 :]:
      if b in _REGION_CONTAINS.get(a, frozenset()) or a in _REGION_CONTAINS.get(b, frozenset()):
        msg = (
          f"region_weights keys overlap: {a!r} and {b!r} cover the same positions; weight "
          "only one of them."
        )
        raise ValueError(msg)
  if eff_regions is None:
    msg = (
      "region_weights need region labels: pass a CDRRegionMasks cdr_mask or region_masks. "
      "A plain cdr_mask array has no loop labels, so the weights would be ignored."
    )
    raise ValueError(msg)

  scale = jnp.ones_like(base_mask, dtype=jnp.float32)
  for name, weight in norm_weights.items():
    loop_m = jnp.asarray(getattr(eff_regions, name), dtype=jnp.bool_)
    scale = jnp.where(loop_m, weight, scale)
  return base_mask * scale


class CDRFrequencyLogitTransform(eqx.Module):
  """Composable logit transform applying CDR log-odds amino-acid frequency bias.

  Supports both:
  1. Standard ``BatchLogitFn`` / ``LogitTransform`` calls ``(per_state, bias=None)``
     or ``(logits, step, mask)`` where ``cdr_mask`` was pre-bound at construction
     time and ``logits`` has shape ``(S, L, V)``, ``(L, V)``, ``(S, V)`` (single-step
     AR at ``step``), or ``(V,)`` (single-step AR at ``step``).
  2. Direct per-call masks ``(logits, *, cdr_mask=..., region_masks=None, region_weights=None)``
     where ``cdr_mask`` (a boolean/float mask of length ``L`` or ``CDRRegionMasks``) is
     keyword-only. A positional array is always a bias, never a mask.

  Attributes
  ----------
  cdr_bias : jax.Array
    Precomputed per-position ``(N, 21)`` or per-token ``(21,)`` log-odds bias.
  log_odds_21 : jax.Array
    Unmasked log-odds vector of shape ``(21,)`` or ``(N, 21)`` with token 20 = 0.0.
  base_transform : BatchLogitFn | None
    Optional inner logit transform applied prior to adding ``cdr_bias``.
  has_bound_mask : bool
    Whether a per-residue ``cdr_mask`` was bound at construction time.
  """

  cdr_bias: jax.Array
  log_odds_21: jax.Array = eqx.field(default_factory=lambda: jnp.zeros((21,), dtype=jnp.float32))
  base_transform: BatchLogitFn | None = None
  has_bound_mask: bool = eqx.field(static=True, default=True)

  def __init__(
    self,
    cdr_bias: jax.Array,
    base_transform: BatchLogitFn | None = None,
    *,
    log_odds_21: jax.Array | None = None,
    has_bound_mask: bool = True,
  ) -> None:
    """Initialize CDR frequency log-odds logit transform.

    Parameters
    ----------
    cdr_bias : jax.Array
        Precomputed per-position ``(N, 21)`` or per-token ``(21,)`` log-odds bias.
    base_transform : BatchLogitFn | None, optional
        Optional inner logit transform applied prior to adding ``cdr_bias``.
    log_odds_21 : jax.Array | None, optional
        Unmasked log-odds vector of shape ``(21,)`` or ``(N, 21)``.
    has_bound_mask : bool, default=True
        Whether a per-residue ``cdr_mask`` was bound at construction time.

    Returns
    -------
    None
        Initializes instance attributes.
    """
    self.cdr_bias = cdr_bias
    self.log_odds_21 = cdr_bias if log_odds_21 is None else log_odds_21
    self.base_transform = base_transform
    self.has_bound_mask = has_bound_mask

  def __call__(
    self,
    per_state: Logits,
    bias_or_step: jax.Array | int | None = None,
    mask: jax.Array | None = None,
    *,
    cdr_mask: jax.Array | CDRRegionMasks | None = None,
    region_masks: CDRRegionMasks | None = None,
    region_weights: Mapping[str, float] | None = None,
  ) -> Logits:
    """Apply inner logit transform (if any) followed by the CDR log-odds bias.

    The positional arguments are dispatched by position only, never by shape or dtype:

    - ``(per_state, bias)``: the second positional argument is a bias.
    - ``(per_state, step, mask)``: the 3-arg ``LogitTransform`` protocol; ``step`` is the
      decoding step index and ``mask`` is accepted for protocol compatibility.
    - ``(per_state, cdr_mask=...)``: a direct per-call mask, keyword-only.

    Parameters
    ----------
    per_state : Logits
      Input logits array.
    bias_or_step : jax.Array | int | None, optional
      Bias tensor (standard protocol) or decoding step index (3-arg protocol).
    mask : jax.Array | None, optional
      Valid-residue mask for the 3-arg protocol. Its presence selects that protocol.
    cdr_mask : jax.Array | CDRRegionMasks | None, optional
      Keyword-only per-call CDR mask of length ``N`` or :class:`CDRRegionMasks`. Cannot be
      combined with ``bias_or_step`` or ``mask``.
    region_masks : CDRRegionMasks | None, optional
      Optional per-loop CDR boolean masks for loop-specific weighting.
    region_weights : Mapping[str, float] | None, optional
      Optional per-loop scaling factors keyed by loop name.

    Returns
    -------
    Logits
      Biased logits with the same shape as ``per_state``.

    Raises
    ------
    ValueError
      If a per-residue bias is bound and the logits have no residue axis of length ``N``
      (for example a single-step ``(V,)`` vector called without a step index).
    """
    # Direct per-call mask: keyword-only, never inferred from a positional argument.
    if cdr_mask is not None:
      if bias_or_step is not None or mask is not None:
        msg = (
          "cdr_mask= is keyword-only and cannot be combined with a positional bias, step, or mask."
        )
        raise ValueError(msg)
      scale = _compute_region_scale(
        cdr_mask,
        region_masks=region_masks,
        region_weights=region_weights,
      )
      out = self.base_transform(per_state, None) if self.base_transform is not None else per_state
      return out + scale[..., None] * self.log_odds_21

    # Case 1: 3-arg LogitTransform protocol (logits, step, mask), selected by the presence of mask.
    if mask is not None:
      if bias_or_step is None:
        msg = "The 3-arg protocol (logits, step, mask) requires a decoding step index."
        raise ValueError(msg)
      step_idx = jnp.asarray(bias_or_step, dtype=jnp.int32)
      out = self.base_transform(per_state, None) if self.base_transform is not None else per_state
      if self.cdr_bias.ndim == 2:
        if out.ndim >= 2 and out.shape[-2] == self.cdr_bias.shape[0]:
          return out + self.cdr_bias
        step_bias = self.cdr_bias[step_idx]
        return out + step_bias
      return out + self.cdr_bias

    # Case 2: Standard BatchLogitFn signature (per_state, bias=None)
    bias = bias_or_step
    if self.base_transform is not None:
      out = self.base_transform(per_state, bias)
    else:
      if (
        per_state.ndim == 3
        and self.cdr_bias.ndim == 2
        and per_state.shape[1] == self.cdr_bias.shape[0]
      ):
        out = per_state.mean(axis=0)
      else:
        out = per_state
      if bias is not None:
        out = out + bias

    if region_masks is not None and region_weights:
      scale = _compute_region_scale(
        region_masks,
        region_masks=region_masks,
        region_weights=region_weights,
      )
      return out + scale[..., None] * self.log_odds_21

    if self.cdr_bias.ndim == 2:
      # A per-residue bias needs a residue axis of length N on the logits. A (V,) vector has no
      # position, and a different length cannot be aligned; neither may fall back to residue 0.
      n_res = self.cdr_bias.shape[0]
      if out.ndim < 2 or out.shape[-2] != n_res:
        msg = (
          f"CDR bias is per residue (N={n_res}) but logits of shape {tuple(out.shape)} have no "
          f"matching residue axis. For a single decoding step pass the step index with the "
          f"3-arg protocol: transform(logits, step, mask)."
        )
        raise ValueError(msg)
    return out + self.cdr_bias


def make_cdr_frequency_logit_transform(
  cdr_mask: CDRRegionMasks | jax.Array | None = None,
  *,
  target_frequencies: jax.Array | None = None,
  background_frequencies: jax.Array | None = None,
  weight: float = 1.0,
  eps: float = 1e-8,
  base_transform: BatchLogitFn | None = None,
  region_masks: CDRRegionMasks | None = None,
  region_weights: Mapping[str, float] | None = None,
) -> CDRFrequencyLogitTransform:
  """Create a :class:`CDRFrequencyLogitTransform` for CDR amino-acid log-odds biasing.

  Computes the additive logit bias:
  ``delta_bias[i, a] = weight * cdr_mask[i] * log(clip(p_target[a], eps, 1.0) / clip(p_bg[a], eps, 1.0))``
  for standard amino acids ``a in 0..19``, while leaving unknown token ``a == 20 ('X')``
  and non-CDR positions (``cdr_mask[i] == 0``) strictly unmodified (``0.0``).

  Parameters
  ----------
  cdr_mask : CDRRegionMasks | jax.Array | None, optional
    Boolean or float mask of shape ``(N,)`` (or :class:`CDRRegionMasks`) indicating
    CDR positions to bias. If ``None``, the mask can be supplied at call time.
  target_frequencies : jax.Array | None, optional
    Target amino-acid frequencies of shape ``(20,)``, ``(21,)``, ``(N, 20)``, or
    ``(N, 21)``. Defaults to uniform ``1 / 20`` across the 20 standard amino acids.
  background_frequencies : jax.Array | None, optional
    Background amino-acid frequencies of shape ``(20,)``, ``(21,)``, ``(N, 20)``, or
    ``(N, 21)``. Defaults to uniform ``1 / 20`` across the 20 standard amino acids.
  weight : float, default=1.0
    Scalar multiplier on the log-odds bias term.
  eps : float, default=1e-8
    Small positive constant preventing ``log(0)``.
  base_transform : BatchLogitFn | None, optional
    Optional inner ``BatchLogitFn`` (e.g. from ``make_logit_transform``) to run
    before adding the CDR log-odds bias.
  region_masks : CDRRegionMasks | None, optional
    Optional loop masks for per-loop weighting when ``region_weights`` is supplied.
  region_weights : Mapping[str, float] | None, optional
    Optional per-region weight multipliers keyed by region name (``"h1".."l3"``,
    ``"heavy_cdr"``, ``"light_cdr"``, ``"any_cdr"``). Unweighted CDR positions keep scale 1.0.
    Overlapping keys, unknown keys, and weights without region labels raise ``ValueError``;
    see :func:`_compute_region_scale` for the full semantics.

  Returns
  -------
  CDRFrequencyLogitTransform
    Composable ``BatchLogitFn`` module holding the precomputed bias.

  Raises
  ------
  ValueError
    If ``target_frequencies`` or ``background_frequencies`` do not have last dimension
    ``20`` or ``21``, or if ``region_weights`` is ambiguous, unknown, or cannot be applied.
  """
  def _extract_aa20(freq: jax.Array | None, name: str) -> jax.Array:
    if freq is None:
      return jnp.full((20,), 1.0 / 20.0, dtype=jnp.float32)
    arr = jnp.asarray(freq, dtype=jnp.float32)
    if arr.shape[-1] == 21:
      arr = arr[..., :20]
    elif arr.shape[-1] != 20:
      msg = f"{name} must have last dimension 20 or 21, got shape {arr.shape}."
      raise ValueError(msg)
    total = jnp.sum(arr, axis=-1, keepdims=True)
    return jnp.where(total > 0.0, arr / jnp.maximum(total, eps), 1.0 / 20.0)

  p_target = _extract_aa20(target_frequencies, "target_frequencies")
  p_bg = _extract_aa20(background_frequencies, "background_frequencies")

  log_odds_20 = jnp.asarray(weight, dtype=jnp.float32) * jnp.log(
    jnp.clip(p_target, eps, 1.0) / jnp.clip(p_bg, eps, 1.0),
  )
  zero_x_shape = (*log_odds_20.shape[:-1], 1)
  log_odds_21 = jnp.concatenate(
    [log_odds_20, jnp.zeros(zero_x_shape, dtype=jnp.float32)],
    axis=-1,
  )

  if cdr_mask is None and region_masks is None:
    return CDRFrequencyLogitTransform(
      cdr_bias=log_odds_21,
      base_transform=base_transform,
      log_odds_21=log_odds_21,
      has_bound_mask=False,
    )

  eff_mask_source = cdr_mask if cdr_mask is not None else region_masks
  if eff_mask_source is None:
    msg = "cdr_mask or region_masks must be provided"
    raise ValueError(msg)
  mask_f = _compute_region_scale(
    eff_mask_source,
    region_masks=region_masks,
    region_weights=region_weights,
  )
  n_res = mask_f.shape[0]

  if log_odds_20.ndim == 1:
    log_odds_20_b = jnp.broadcast_to(log_odds_20[None, :], (n_res, 20))
  elif log_odds_20.shape[0] != n_res:
    msg = (
      f"Per-position frequency array length {log_odds_20.shape[0]} does not match "
      f"cdr_mask length {n_res}."
    )
    raise ValueError(msg)
  else:
    log_odds_20_b = log_odds_20

  biased_20 = mask_f[:, None] * log_odds_20_b
  zero_x = jnp.zeros((n_res, 1), dtype=jnp.float32)
  cdr_bias = jnp.concatenate([biased_20, zero_x], axis=-1)
  return CDRFrequencyLogitTransform(
    cdr_bias=cdr_bias,
    base_transform=base_transform,
    log_odds_21=log_odds_21,
    has_bound_mask=True,
  )


class CDRPhysicochemicalDescriptors(NamedTuple):
  """Per-sequence physicochemical descriptors matching AntiBMPNN's evaluation pipeline.

  Attributes
  ----------
  pd1_volume : jax.Array
    Mean Barley PC1 (volume / size) descriptor per sequence.
  pd2_hydro : jax.Array
    Mean Barley PC2 (hydrophobicity / polarity) descriptor per sequence.
  pd3_charge : jax.Array
    Net Henderson-Hasselbalch charge at the target pH under the Lehninger pKa scale.
  """

  pd1_volume: jax.Array
  pd2_hydro: jax.Array
  pd3_charge: jax.Array


def compute_cdr_physicochemical_descriptors(
  sequences: Sequence,
  cdr_mask: CDRRegionMasks | jax.Array | None = None,
  *,
  ph: float = 7.4,
  include_termini: bool = True,
) -> CDRPhysicochemicalDescriptors:
  """Compute vectorized Barley PC1/PC2 and Lehninger net charge descriptors.

  Matches ``peptides.Peptide(seq).physical_descriptors()`` (PD1, PD2; the call at
  ``AntiBMPNN/helper_scripts/parsing_design_result.py:49``, NOT ``.descriptors()``) and
  ``peptides.Peptide(seq).charge(pH=7.4, pKscale="Lehninger")`` evaluation
  metrics reported in ``AntiBMPNN/README.md``.

  Parameters
  ----------
  sequences : Sequence
    Integer token array of shape ``(N,)`` or ``(B, N)`` in Aminx 21-token encoding
    (``0..19`` standard amino acids, ``20`` unknown ``'X'``).
  cdr_mask : CDRRegionMasks | jax.Array | None, optional
    Optional boolean or float mask of shape ``(N,)`` or ``(B, N)``, or a
    :class:`CDRRegionMasks` instance (automatically converted to ``cdr_mask.any_cdr``),
    selecting the residues over which to compute the descriptors. When ``None``, all
    standard amino-acid positions (``sequences < 20``) are included.
  ph : float, default=7.4
    Solution pH for the Henderson-Hasselbalch charge calculation.
  include_termini : bool, default=True
    Whether to include the N-terminal and C-terminal ionizable groups in ``pd3_charge``
    (matching ``peptides.Peptide.charge`` when a contiguous peptide/CDR segment is scored).

  Returns
  -------
  CDRPhysicochemicalDescriptors
    NamedTuple ``(pd1_volume, pd2_hydro, pd3_charge)`` of scalar arrays (when input
    is 1D ``(N,)``) or shape ``(B,)`` arrays (when input is 2D ``(B, N)``).
  """
  if isinstance(cdr_mask, CDRRegionMasks):
    cdr_mask = cdr_mask.any_cdr

  seq_clamped = jnp.clip(sequences, 0, 20)
  is_standard_aa = (sequences >= 0) & (sequences < 20)
  if cdr_mask is None:
    active = is_standard_aa.astype(jnp.float32)
  else:
    active = (jnp.asarray(cdr_mask) > 0).astype(jnp.float32) * is_standard_aa.astype(jnp.float32)

  count = jnp.sum(active, axis=-1)
  safe_count = jnp.maximum(count, 1.0)

  pd1_vals = _PD1_TABLE[seq_clamped] * active
  pd2_vals = _PD2_TABLE[seq_clamped] * active

  pd1_mean = jnp.where(count > 0.0, jnp.sum(pd1_vals, axis=-1) / safe_count, 0.0)
  pd2_mean = jnp.where(count > 0.0, jnp.sum(pd2_vals, axis=-1) / safe_count, 0.0)

  # Henderson-Hasselbalch net charge under Lehninger pKa scale:
  # Positive groups: q_pos = +1 / (1 + 10^(pH - pKa))
  # Negative groups: q_neg = -1 / (1 + 10^(pKa - pH))
  ph_f = jnp.asarray(ph, dtype=jnp.float32)

  # Build per-token sidechain charge contribution table at pH
  q_k = 1.0 / (1.0 + jnp.power(10.0, ph_f - LEHNINGER_PKA["K"]))
  q_r = 1.0 / (1.0 + jnp.power(10.0, ph_f - LEHNINGER_PKA["R"]))
  q_h = 1.0 / (1.0 + jnp.power(10.0, ph_f - LEHNINGER_PKA["H"]))
  q_d = -1.0 / (1.0 + jnp.power(10.0, LEHNINGER_PKA["D"] - ph_f))
  q_e = -1.0 / (1.0 + jnp.power(10.0, LEHNINGER_PKA["E"] - ph_f))
  q_c = -1.0 / (1.0 + jnp.power(10.0, LEHNINGER_PKA["C"] - ph_f))
  q_y = -1.0 / (1.0 + jnp.power(10.0, LEHNINGER_PKA["Y"] - ph_f))

  # Alphabet order: A(0), C(1), D(2), E(3), F(4), G(5), H(6), I(7), K(8), L(9),
  # M(10), N(11), P(12), Q(13), R(14), S(15), T(16), V(17), W(18), Y(19), X(20)
  per_res_charge = (
    jnp.where(seq_clamped == 1, q_c, 0.0)
    + jnp.where(seq_clamped == 2, q_d, 0.0)
    + jnp.where(seq_clamped == 3, q_e, 0.0)
    + jnp.where(seq_clamped == 6, q_h, 0.0)
    + jnp.where(seq_clamped == 8, q_k, 0.0)
    + jnp.where(seq_clamped == 14, q_r, 0.0)
    + jnp.where(seq_clamped == 19, q_y, 0.0)
  )
  sidechain_charge = jnp.sum(per_res_charge * active, axis=-1)

  if include_termini:
    q_nterm = 1.0 / (1.0 + jnp.power(10.0, ph_f - LEHNINGER_PKA["N_term"]))
    q_cterm = -1.0 / (1.0 + jnp.power(10.0, LEHNINGER_PKA["C_term"] - ph_f))
    termini_charge = q_nterm + q_cterm
  else:
    termini_charge = jnp.asarray(0.0, dtype=jnp.float32)

  pd3_charge = jnp.where(count > 0.0, sidechain_charge + termini_charge, 0.0)

  return CDRPhysicochemicalDescriptors(
    pd1_volume=pd1_mean,
    pd2_hydro=pd2_mean,
    pd3_charge=pd3_charge,
  )


__all__ = [
  "BARLEY_PD1_VOLUME",
  "BARLEY_PD2_HYDRO",
  "LEHNINGER_PKA",
  "CDRFrequencyLogitTransform",
  "CDRPhysicochemicalDescriptors",
  "CDRRegionMasks",
  "build_cdr_region_mask",
  "compute_cdr_physicochemical_descriptors",
  "make_cdr_frequency_logit_transform",
]

