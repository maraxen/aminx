"""Flat option dataclasses for driver-family knobs (PottsMPNN, ProtonPottsMPNN and LASErMPNN)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal


@dataclass(frozen=True)
class PottsMPNNOptions:
  """PottsMPNN inference knobs. ``None`` on the spec means family defaults."""

  optimization_mode: Literal["none", "potts", "potts_converge", "nodes"] = "potts"
  optimization_temperature: float = 0.0
  binding_energy_optimization: Literal["none", "both", "only"] = "none"
  binding_energy_json: str | None = None
  mean_norm: bool = False
  mutant_fasta: str | None = None
  mutant_csv: str | None = None
  exclude_chains: str | None = None
  pssm_json: str | None = None
  pssm_threshold: float = 0.0
  pssm_multi: float = 0.0
  pssm_log_odds_flag: bool = False
  pssm_bias_flag: bool = False
  bias_by_res_json: str | None = None
  tied_epistasis: bool = False
  skip_gaps: bool = False
  optimize_pdb: bool = False
  optimize_fasta: str | None = None
  emit_etab: bool = False
  emit_dense_hJ: bool = False  # noqa: N815 -- upstream knob name
  chain_design_mask_json: str | None = None


@dataclass(frozen=True)
class ProtonPottsOptions:
  """ProtonPottsMPNN inference knobs. ``None`` on the spec means family defaults.

  Residues are addressed as ``"<chain>:<number>"`` (``"A:42"``), or ``"<chain>:<number><insertion>"``
  where the file carries an insertion code. A token is a v6 protonation token (``"HIS-P"``), a
  one-letter standard residue, or ``"X"``.

  Attributes:
    protonation_labels_json: Path to a JSON object ``{"A:42": "HIS-P", ...}`` of pre-assigned
      protonation labels for the reference structure (aminx consumes labels; it does not assign
      them, spec §11a). ``None`` means no labels, so every residue is a standard residue.
    variants_json: Path to a JSON object ``{name: variant}``. A variant is either pins applied on
      top of the reference sequence, ``{"A:42": "HIS"}``, or a full per-residue token list whose
      length is the number of residues kept after featurisation. ``score:ddg`` requires it;
      ``score:energy`` scores the reference plus each variant.

  The ``design_*`` / pH-design fields configure ``ph_config.PHDesignConfig`` (``design_method``
  accepts ``block_descent`` or ``greedy_energy_block`` only; everything else is refused there).
  ``binder_chain=None`` means no design chain was given, which design runs reject. ``dep_map=()``
  means the family default map. ``explicit_centers`` requires ``center_types=()``.

  Nested sequences are stored as tuples (``dep_map`` as ``((type, (deprotonated, ...)), ...)``,
  ``explicit_centers`` as ``((residue_id, type), ...)``) so the options stay hashable: the spec holds
  them as a static field. ``options_from_json_value`` only converts the top-level list fields, so
  ``__post_init__`` normalises the nested lists that JSON decoding leaves behind.
  """

  protonation_labels_json: str | None = None
  variants_json: str | None = None
  binder_chain: str | None = None
  design_method: str = "block_descent"
  block_size: int = 3
  combined_lambda: float = 0.3
  temperature: float = 0.05
  samples_per_site: int = 2
  center_types: tuple[str, ...] = ("HIS-P", "ASP-P", "GLU-P")
  explicit_centers: tuple[tuple[int, str], ...] = ()
  dep_map: tuple[tuple[str, tuple[str, ...]], ...] = ()
  forbidden_tokens: tuple[str, ...] = ("HIS-A", "ASP-A", "GLU-A", "UNK")
  neighbour_k: int = 16
  max_mutations: int = 20
  infill_scope: str = "neighbourhood"
  repetitive_window_weight: float = 1.0
  repetitive_window_radius: int = 2
  repetitive_window_parents: tuple[str, ...] = ("ARG", "LYS", "HIS", "ASP", "GLU")
  block_max_rounds: int = 10
  cv_patience: int = 3
  cv_max: int = 50
  record_trajectory: bool = True
  # Block-descent knobs (debt 2621). ``sweep_order`` knn/energy are ported; the other four are
  # exposed but block_descent refuses any non-default value with NotImplementedError until ported.
  sweep_order: str = "position"
  global_weight: float = 0.0
  zscale_mode: str = "block"
  adjacent_repeat_weight: float = 0.0
  self_weight: float = 1.0

  def __post_init__(self) -> None:
    dep = self.dep_map.items() if isinstance(self.dep_map, Mapping) else self.dep_map
    object.__setattr__(self, "dep_map", tuple((str(k), tuple(str(t) for t in v)) for k, v in dep))
    object.__setattr__(
      self,
      "explicit_centers",
      tuple((int(r), str(t)) for r, t in self.explicit_centers),
    )
    # Mirrors PHDesignConfig.__post_init__ so a bad value fails at options construction too.
    if self.sweep_order not in ("position", "knn", "energy"):
      raise ValueError(
        f"Unknown sweep_order {self.sweep_order!r}. Use 'position', 'knn' or 'energy'.",
      )
    if self.zscale_mode not in ("single_mutation", "block"):
      raise ValueError(
        f"Unknown zscale_mode {self.zscale_mode!r}. Use 'single_mutation' or 'block'.",
      )
    if self.self_weight < 0:
      raise ValueError(f"self_weight must be >= 0 (got {self.self_weight}).")


@dataclass(frozen=True)
class LaserOptions:
  """LASErMPNN inference knobs. ``None`` on the spec means family defaults."""

  fs_sequence_temp: float | None = None
  chi_temp: float | None = None
  seq_min_p: float = 0.0
  chi_min_p: float = 0.0
  disabled_residues: tuple[str, ...] = ("X", "C")
  disable_charged_fs: bool = False
  repack_only: bool = False
  fix_from_bfactor: bool = False
  ignore_ligand: bool = False
  use_water: bool = False
  noncanonical_aa_ligand: bool = False
  ala_budget: int = 4
  gly_budget: int = 0
  constrain_ala_gly_to_exposed_non_ss: bool = False
  budget_residue_selection: str | None = None
  ignore_chain_mask_zeros: bool = False
  tied_second_input: str | None = None
  tied_interpolation_lambda: float = 0.0
  selection_string: str | None = None
  n_decoding_orders: int = 10
  n_dropouts: int = 10
  proofread_dropout: bool = True
  repack_all: bool = False
  strict_load: bool = True
  output_fasta: bool = False
  output_fasta_only: bool = False
  pdb_output_dir: str | None = None
  pdb_provenance: Literal["none", "sidecar"] = "none"
  keep_fixed_input_coords: bool = False

  def __post_init__(self) -> None:
    if self.pdb_output_dir is not None and self.output_fasta_only:
      msg = (
        "pdb_output_dir cannot be set when output_fasta_only is True; "
        "FASTA-only sampling does not build coordinates"
      )
      raise ValueError(msg)
    if self.pdb_provenance not in ("none", "sidecar"):
      msg = f"pdb_provenance must be 'none' or 'sidecar', got {self.pdb_provenance!r}"
      raise ValueError(msg)


@dataclass(frozen=True)
class CalibyOptions:
  """Options for Caliby Potts sequence design and EDM sidechain diffusion packing.

  Attributes
  ----------
  checkpoint_id : str | None
    Caliby checkpoint identifier (e.g. ``"caliby"``, ``"soluble_caliby"``,
    ``"soluble_caliby_v1"``, ``"caliby_distill"``, ``"caliby_packer_010"``).
    ``None`` defers to ``RunSpecification.checkpoint_id``, then to ``"caliby"``;
    when both are set they must agree. A packer identifier
    (``caliby_packer_000`` / ``010`` / ``030``) selects the sidechain packer
    (kept as a separate run from sequence design, matching upstream).
  ensemble_conformers : int
    Number of Gaussian-perturbed conformers whose Potts parameters are averaged
    (``1`` disables synthetic Gaussian conformers; when ``> 1`` and
    ``ensemble_noise_std > 0``, all conformers including conformer 0 are noised,
    matching upstream ``_generate_gaussian_conformers``).
  ensemble_noise_std : float
    Standard deviation in Angstroms of the Gaussian coordinate perturbation used
    to generate each ensemble conformer (``0.0`` disables Gaussian conformers).
  use_primary_res_type : bool
    For multi-PDB conformer-file ensembles, whether to use the residue types of
    the primary (first) conformer across all conformers (upstream ``api.py:151``).
  ensemble_ignore_res_idx_mismatch : bool
    For multi-PDB conformer-file ensembles, whether to ignore residue-index and
    chain-ID alignment mismatches across conformers (upstream ``inference.yaml:11``).
  potts_proposal : Literal["dlmc", "chromatic"]
    Potts MCMC proposal kernel: ``"dlmc"`` (Discrete Langevin Monte Carlo,
    upstream default) or ``"chromatic"`` (Chromatic Gibbs).
  potts_sweeps : int
    Number of Potts MCMC sweeps (upstream ``inference.yaml:21`` default ``500``).
  potts_temperature : float
    Terminal sampling temperature for Potts annealing (upstream
    ``inference.yaml:23`` default ``0.01``).
  temperature_init : float
    Initial temperature for linear Potts annealing schedule (upstream default ``1.0``).
  annealing_fraction : float
    Fraction of Potts MCMC iterations spent annealing from ``temperature_init``
    to ``potts_temperature`` (upstream default ``0.8``).
  regularization : Literal["LCP"] | None
    Optional sequence complexity penalty: ``"LCP"`` (Chroma Local Composition
    Perplexity, upstream ``inference.yaml:20`` default) or ``None``.
  rejection_step : bool
    Whether to apply Metropolis-Hastings accept/reject steps during Potts MCMC
    (upstream ``inference.yaml:24`` default ``False``).
  packer_num_steps : int
    Number of deterministic Euler EDM integration steps for sidechain packing
    (upstream ``inference.yaml:30`` default ``50``).
  packer_step_scale : float
    Score multiplier for the Euler sidechain diffusion step (upstream
    ``inference.yaml:31`` default ``1.5``).
  pos_constraint_csv : str | Path | None
    Optional path to an upstream Caliby 5-column positional constraint CSV
    (``pdb_key``, ``fixed_pos_seq``, ``fixed_pos_scn``, ``fixed_pos_override_seq``,
    ``pos_restrict_aatype``, ``symmetry_pos``). ``Path`` inputs are coerced to
    ``str`` for hashability and JSON serialization.
  potts_only_cond : bool
    When ``True``, zeroes model-level sequence conditioning (``seq_cond_mask``)
    in the MPNN trunk while retaining fixed-sequence conditioning inside Potts
    sampling (upstream ``inference.yaml:25``, ``atom_mpnn_denoiser.py:168-176``).
    Distilled checkpoints (``caliby_distill``, ``soluble_caliby_distill``) always
    behave as ``potts_only_cond=True``.
  """

  checkpoint_id: str | None = None
  ensemble_conformers: int = 1
  ensemble_noise_std: float = 0.0
  use_primary_res_type: bool = True
  ensemble_ignore_res_idx_mismatch: bool = False
  potts_proposal: Literal["dlmc", "chromatic"] = "dlmc"
  potts_sweeps: int = 500
  potts_temperature: float = 0.01
  temperature_init: float = 1.0
  annealing_fraction: float = 0.8
  regularization: Literal["LCP"] | None = "LCP"
  rejection_step: bool = False
  packer_num_steps: int = 50
  packer_step_scale: float = 1.5
  pos_constraint_csv: str | Path | None = None
  potts_only_cond: bool = False

  def __post_init__(self) -> None:
    """Validate Caliby inference options at construction time."""
    if self.ensemble_conformers < 1:
      msg = f"ensemble_conformers must be >= 1, got {self.ensemble_conformers}"
      raise ValueError(msg)
    if self.ensemble_noise_std < 0.0:
      msg = f"ensemble_noise_std must be >= 0.0, got {self.ensemble_noise_std}"
      raise ValueError(msg)
    if self.potts_proposal not in ("dlmc", "chromatic"):
      msg = f"Unknown potts_proposal {self.potts_proposal!r}; expected 'dlmc' or 'chromatic'"
      raise ValueError(msg)
    if self.potts_sweeps < 0:
      msg = f"potts_sweeps must be >= 0, got {self.potts_sweeps}"
      raise ValueError(msg)
    if self.potts_temperature <= 0.0:
      msg = f"potts_temperature must be > 0.0, got {self.potts_temperature}"
      raise ValueError(msg)
    if self.temperature_init <= 0.0:
      msg = f"temperature_init must be > 0.0, got {self.temperature_init}"
      raise ValueError(msg)
    if not (0.0 <= self.annealing_fraction <= 1.0):
      msg = f"annealing_fraction must be in [0.0, 1.0], got {self.annealing_fraction}"
      raise ValueError(msg)
    if self.regularization not in (None, "LCP"):
      msg = f"Unknown regularization {self.regularization!r}; expected None or 'LCP'"
      raise ValueError(msg)
    if self.packer_num_steps < 1:
      msg = f"packer_num_steps must be >= 1, got {self.packer_num_steps}"
      raise ValueError(msg)
    if self.pos_constraint_csv is not None:
      if isinstance(self.pos_constraint_csv, Path):
        coerced = str(self.pos_constraint_csv).strip()
      elif isinstance(self.pos_constraint_csv, str):
        coerced = self.pos_constraint_csv.strip()
      else:
        msg = (
          "pos_constraint_csv must be a str, Path, or None, "
          f"got {type(self.pos_constraint_csv).__name__}"
        )
        raise TypeError(msg)
      if not coerced:
        msg = "pos_constraint_csv must be a non-empty path or None"
        raise ValueError(msg)
      object.__setattr__(self, "pos_constraint_csv", coerced)
    if not isinstance(self.potts_only_cond, bool):
      msg = f"potts_only_cond must be a bool, got {type(self.potts_only_cond).__name__}"
      raise TypeError(msg)


@dataclass(frozen=True)
class FAMPNNOptions:
  """Options for Full-Atom MPNN (FAMPNN) family execution.

  Every field mirrors a key of the upstream run configs (``~/repos/fampnn/configs/seq_design.yaml``;
  ``pack.yaml`` and ``score.yaml`` share the ``scn_diffusion`` block); the line cited is
  ``seq_design.yaml``. ``temperature`` and the number of samples live on the sampling spec
  (``SamplingSpecification.temperature``, ``num_samples``), not here.

  Attributes
  ----------
  checkpoint_id : str | None
      FAMPNN checkpoint identifier. ``None`` defers to ``RunSpecification.checkpoint_id``, then to
      ``fampnn_0_3``; when both are set they must agree. aminx-only (upstream takes ``checkpoint_path``).
  num_seq_steps : int
      ``timestep_schedule.num_steps`` (:25): masked-autoregressive sequence steps.
  seq_timestep_mode : str
      ``timestep_schedule.mode`` (:26): ``linear`` | ``square`` | ``cubic`` | ``sqrt`` | ``cbrt`` | ``cosine``.
  seq_t_start, seq_t_end : float
      ``timestep_schedule.t_start`` / ``t_end`` (:27-28).
  num_scn_steps : int
      ``scn_diffusion.num_steps`` (:32): EDM sidechain steps per denoiser call.
  scn_timestep_mode : str
      ``scn_diffusion.timestep_schedule.mode`` (:35).
  scn_t_start, scn_t_end : float
      ``scn_diffusion.timestep_schedule.t_start`` / ``t_end`` (:36-37).
  step_scale : float
      ``scn_diffusion.step_scale`` (:38): multiplies the Euler drift.
  s_churn, s_noise, s_t_min, s_t_max : float
      ``scn_diffusion.churn_cfg`` (:40-43): Karras stochastic churn. ``s_t_min`` / ``s_t_max`` are in
      units of the checkpoint's ``sigma_data``; churn is off when ``s_churn == 0``.
  seq_only : bool
      ``seq_only`` (:19): reveal the sequence but not sidechains during design.
  repack_last : bool
      ``repack_last`` (:21): one final sidechain pack for the finished sequence.
  psce_threshold : float | None
      ``psce_threshold`` (:22): re-mask sidechains whose mean predicted sidechain error is above this;
      ``None`` keeps all.
  fixed_pos_seq, fixed_pos_scn : str
      The two columns of upstream's ``fixed_pos_csv`` (:14-15) in its ``"A1-100,B5"`` syntax: positions
      whose sequence (resp. sidechains) are held fixed to the input structure. aminx takes them as strings
      applying to every input; upstream picks a row per PDB name.
  mutations : Sequence[str] | str | None
      In-memory mutation specifications for ``score:multi`` (e.g. ``("wt", "A0G:R1K")``).
      Mutually exclusive with ``mutations_path``.
  mutations_path : str | Path | None
      Path to an upstream ``score_multi.py`` CSV file (``score.yaml:10``) with a ``mutations`` column.
      ``Path`` inputs are coerced to ``str`` for hashability and JSON serialization.
      Mutually exclusive with ``mutations``.
  restrict_pos_aatype : Mapping[int, str | Sequence[str]] | tuple[Any, Any] | None
      Per-position allowed amino-acid restriction for ``sample`` (upstream ``SeqDenoiser.sample``
      ``restrict_pos_aatype``): either a mapping ``{0_based_pos: allowed_letters}`` or a
      ``(restrict_pos_mask, allowed_aatype_mask)`` pair in FAMPNN 21-token order.
  """

  checkpoint_id: str | None = None
  num_seq_steps: int = 100
  seq_timestep_mode: str = "linear"
  seq_t_start: float = 0.0
  seq_t_end: float = 1.0
  num_scn_steps: int = 50
  scn_timestep_mode: str = "linear"
  scn_t_start: float = 0.0
  scn_t_end: float = 1.0
  step_scale: float = 1.5
  s_churn: float = 0.0
  s_noise: float = 1.0
  s_t_min: float = 0.01
  s_t_max: float = 50.0
  seq_only: bool = False
  repack_last: bool = True
  psce_threshold: float | None = 0.3
  fixed_pos_seq: str = ""
  fixed_pos_scn: str = ""
  mutations: Sequence[str] | str | None = None
  mutations_path: str | Path | None = None
  restrict_pos_aatype: Mapping[int, str | Sequence[str]] | tuple[Any, Any] | None = None

  def __post_init__(self) -> None:
    """Normalize and validate FAMPNN scoring and restriction options."""
    if self.mutations is not None:
      if isinstance(self.mutations, str):
        stripped = self.mutations.strip()
        if not stripped:
          msg = "mutations cannot be an empty string"
          raise ValueError(msg)
        object.__setattr__(self, "mutations", (stripped,))
      elif isinstance(self.mutations, Sequence) and not isinstance(self.mutations, bytes):
        object.__setattr__(self, "mutations", tuple(str(m) for m in self.mutations))
      else:
        msg = f"mutations must be a str, Sequence[str], or None, got {type(self.mutations).__name__}"
        raise TypeError(msg)
    if self.mutations_path is not None:
      if isinstance(self.mutations_path, Path):
        coerced = str(self.mutations_path).strip()
      elif isinstance(self.mutations_path, str):
        coerced = self.mutations_path.strip()
      else:
        msg = (
          "mutations_path must be a str, Path, or None, "
          f"got {type(self.mutations_path).__name__}"
        )
        raise TypeError(msg)
      if not coerced:
        msg = "mutations_path must be a non-empty path or None"
        raise ValueError(msg)
      object.__setattr__(self, "mutations_path", coerced)
    if self.mutations is not None and self.mutations_path is not None:
      msg = "FAMPNNOptions: set either 'mutations' or 'mutations_path', not both"
      raise ValueError(msg)
    if self.restrict_pos_aatype is not None:
      if isinstance(self.restrict_pos_aatype, Mapping):
        normalized_map = {
          int(pos): (str(letters) if isinstance(letters, str) else tuple(str(ch) for ch in letters))
          for pos, letters in self.restrict_pos_aatype.items()
        }
        object.__setattr__(self, "restrict_pos_aatype", normalized_map)
      elif isinstance(self.restrict_pos_aatype, (tuple, list)):
        if len(self.restrict_pos_aatype) != 2:
          msg = (
            "restrict_pos_aatype must be a (restrict_pos_mask, allowed_aatype_mask) pair "
            "or a Mapping[int, str]"
          )
          raise ValueError(msg)
        object.__setattr__(
          self,
          "restrict_pos_aatype",
          (self.restrict_pos_aatype[0], self.restrict_pos_aatype[1]),
        )
      else:
        msg = (
          "restrict_pos_aatype must be a (restrict_pos_mask, allowed_aatype_mask) pair "
          "or a Mapping[int, str]"
        )
        raise ValueError(msg)


_FLOAT16_REFUSAL: str = (
  "ThermoMPNN dtype='float16' fails the parity band and is refused unless you pass "
  "allow_float16=True (ThermoMPNNOptions.allow_float16, or the allow_float16 argument of "
  "ThermoMPNNDriver.score; spec files: thermompnn.allow_float16 = true). Evidence: "
  "thermo_mpnn_parity v1 runs 0d1a8493/b5486e8d on 1ubq.pdb missed 1.5e-2 with 0.0278 "
  "(thermo_mpnn_parity_v2 owner-signed off as float16_policy='reported_not_graded'); "
  "thermo_mpnn_driver_f16 v1 run f12f3209 missed 1.5e-2 with 0.048; "
  "thermo_mpnn_driver_f16_v2 v2 run 18c1d29c ho1 (1SMD.pdb, 496 res) d_ddg max-abs 0.3995 "
  "vs tolerance 0.1499."
)


@dataclass(frozen=True)
class ThermoMPNNOptions:
  """Options for ThermoMPNN and ThermoMPNN-D stability prediction.

  Attributes
  ----------
  checkpoint_id : str | None
      Checkpoint or ensemble identifier (e.g. ``"thermo_mpnn_v1_default"``,
      ``"thermo_mpnn_v2_ensemble"``, ``"thermo_mpnn_d_ensemble"``). ``None`` defers to
      ``spec.checkpoint_id``, then to ``"thermo_mpnn_v1_default"``.
  mode : Literal["single", "double"]
      Single-mutant SSM (``"single"``) or double-mutant epistatic (``"double"``) mode.
  distance_threshold : float
      C-alpha distance cutoff (Angstroms) for epistatic residue pairs in double mode.
  batch_size : int
      Pair batch chunk size for ThermoMPNN-D double-mutant scoring.
  dtype : Literal["float32", "float16"]
      Floating-point precision for trunk and head evaluation. ``"float32"`` is the default.
      ``"float16"`` is not validated for ThermoMPNN (see the driver module docstring):
      ``thermo_mpnn_parity`` v1 runs ``0d1a8493``/``b5486e8d`` on ``1ubq.pdb`` missed the
      ``1.5e-2`` band with ``0.0278`` max-abs (owner signed off ``thermo_mpnn_parity_v2`` with
      ``float16_policy == "reported_not_graded"`` and zero ``[outcomes]`` changes), driver v1 run
      ``f12f3209`` missed ``1.5e-2`` with ``0.048``, and driver v2 run ``18c1d29c`` missed on the
      496-residue held-out ``ho1`` (``1SMD.pdb``) with ``0.3995`` vs tolerance ``0.1499``. Error
      was observed to grow with system size (mechanism not established). Float16 is for screening
      or ranking only, and selecting it requires ``allow_float16=True``.
  allow_float16 : bool
      Explicit bypass for ``dtype="float16"``. Float16 fails the ThermoMPNN parity band
      (``0d1a8493``/``b5486e8d`` ``0.0278`` on ``1ubq.pdb``; ``f12f3209`` ``0.048``; ``18c1d29c``
      ``ho1`` ``d_ddg`` ``0.3995`` vs ``0.1499``), so ``dtype="float16"`` raises ``ValueError``
      unless this is ``True``. A bypassed call still emits a ``UserWarning``. Has no effect with
      ``dtype="float32"``.
  ensemble : bool
      Whether to average across all 3 v2 ensemble members when using v2/D.
  chains : tuple[str, ...] | None
      Chain IDs to load and score, in this order. ``None`` (or empty) follows the checkpoint's
      original: ThermoMPNN reads chain ``A`` (``custom_inference.py --chain``), ThermoMPNN-D and
      v2 read every chain in file order (``v2_ssm.py --chains``). Missing chains raise
      ``ValueError``. Lists are coerced to tuples
      for hashability and JSON round-trip.
  threshold : float | None
      Optional ΔΔG cutoff in kcal/mol (upstream ``v2_ssm.py --threshold``, whose CLI default is
      ``-0.5``). ``None`` (aminx default) returns all predictions unfiltered; when set, raw
      predictions strictly greater than ``threshold`` (``raw_ddg > threshold``) are masked to
      ``NaN`` before ``ss_penalty`` is added (matching upstream ``v2_ssm.py:322,348,383,508-509``)
      while keeping dense output shapes intact.
  ss_penalty : bool
      When ``True``, apply the upstream disulfide-breakage penalty (``v2_ssm.py --ss_penalty``,
      ``ssm_utils.py:disulfide_penalty``): detect disulfide-engaged cysteines via pairwise
      SG-SG distance ``0 < d < 3.0`` Å and add ``+2.0`` kcal/mol to any non-wild-type mutation
      disrupting a disulfide residue (applied once per double mutant via logical OR across both
      mutated positions). Applied after ``threshold`` filtering on raw predictions without
      re-thresholding (so entries already masked to ``NaN`` remain ``NaN``, while surviving
      disulfide mutations shift by ``+2.0`` kcal/mol).
  reading : Literal["original", "aminx"]
      How a PDB file is read. ``"original"`` (default) reads it as the original of the checkpoint
      does (:mod:`aminx.families.thermo_mpnn.pdb_reading`). ``"aminx"`` is an aminx extension:
      aminx's structure parser, one row per residue in the file, every chain, and a residue that
      lacks N, C or O kept in the graph. mmCIF files and an ``altloc`` other than ``"first"``,
      which the originals do not have, are always read this way. With weights given by
      ``model_local_path`` the network, and so the original, is read from the weights.
  include_distance_limit : bool
      Double-mutant pairs are those with ``0 < CA distance < distance_threshold``, the rule of
      ``v2_ssm.py``. ``True`` is an aminx extension: ``CA distance <= distance_threshold``.
      Distances are computed in float64. A PDB file read as the original reads it is compared
      in the file's float64 coordinates; other inputs (mmCIF, ``reading="aminx"``, another
      ``altloc``, coordinate arrays in float32) only have float32 coordinates, so a pair within
      about 1e-5 A of the limit (more for coordinates of several hundred A), including one
      written as exactly at it, can fall on the other side than in the original.
  """

  checkpoint_id: str | None = None
  mode: Literal["single", "double"] = "single"
  distance_threshold: float = 5.0
  batch_size: int = 10000
  dtype: Literal["float32", "float16"] = "float32"
  ensemble: bool = True
  allow_float16: bool = False
  chains: tuple[str, ...] | None = None
  threshold: float | None = None
  ss_penalty: bool = False
  reading: Literal["original", "aminx"] = "original"
  include_distance_limit: bool = False

  def __post_init__(self) -> None:
    """Validate and normalize ThermoMPNN options at construction time."""
    if not isinstance(self.include_distance_limit, bool):
      msg = f"include_distance_limit must be a bool, got {type(self.include_distance_limit).__name__}"
      raise TypeError(msg)
    if self.reading not in ("original", "aminx"):
      msg = f"Unknown ThermoMPNN reading {self.reading!r}. Use 'original' or 'aminx'."
      raise ValueError(msg)
    if self.mode not in ("single", "double"):
      msg = f"Unknown ThermoMPNN mode {self.mode!r}. Use 'single' or 'double'."
      raise ValueError(msg)
    if self.dtype not in ("float32", "float16"):
      msg = f"Unknown ThermoMPNN dtype {self.dtype!r}. Use 'float32' or 'float16'."
      raise ValueError(msg)
    if self.dtype == "float16" and not self.allow_float16:
      raise ValueError(_FLOAT16_REFUSAL)
    if self.chains is not None:
      if isinstance(self.chains, (str, bytes)) or not isinstance(self.chains, Sequence):
        msg = (
          "chains must be a sequence of chain ID strings (e.g. ('A',)) or None, "
          f"got {type(self.chains).__name__}"
        )
        raise TypeError(msg)
      normalized: list[str] = []
      for item in self.chains:
        if not isinstance(item, str):
          msg = f"chains entries must be str, got {type(item).__name__}"
          raise TypeError(msg)
        stripped = item.strip()
        if not stripped:
          msg = "chains entries must be non-empty chain IDs"
          raise ValueError(msg)
        normalized.append(stripped)
      object.__setattr__(self, "chains", tuple(normalized))
    if self.threshold is not None:
      if isinstance(self.threshold, bool) or not isinstance(self.threshold, (int, float)):
        msg = f"threshold must be a float or None, got {type(self.threshold).__name__}"
        raise TypeError(msg)
      threshold_val = float(self.threshold)
      if math.isnan(threshold_val):
        msg = "threshold must not be NaN"
        raise ValueError(msg)
      object.__setattr__(self, "threshold", threshold_val)
    if not isinstance(self.ss_penalty, bool):
      msg = f"ss_penalty must be a bool, got {type(self.ss_penalty).__name__}"
      raise TypeError(msg)


@dataclass(frozen=True)
class AntiBMPNNOptions:
  """Options for AntiBMPNN design post-processing (descriptor scoring of a designed segment).

  AntiBMPNN's sampling CLI (``Running_AntiBMPNN_run.py``) is the ProteinMPNN flag set and needs no
  family options: the model is a ProteinMPNN-architecture checkpoint selected through
  ``RunSpecification.checkpoint_id`` (``antibmpnn_v_48_000`` ...). The only AntiBMPNN-specific
  logic upstream is ``helper_scripts/parsing_design_result.py``, which slices each design at
  ``--start``/``--end`` (1-based, inclusive: ``seq[start-1:end]``, lines 8, 27-28) and reports the
  ``peptides`` PD1/PD2 means and the Lehninger net charge at pH 7.4 (lines 49, 53).

  Earlier revisions carried ``cdr_scheme``, ``heavy_chain_id``, ``light_chain_id``,
  ``cdr_bias_weight``, ``checkpoint_id`` and ``compute_descriptors``. None has an upstream
  counterpart (no CDR scheme, chain role or bias weight exists in the AntiBMPNN repository) and none
  was read by any code path, so they were removed rather than relabelled.

  Both fields default to ``None`` (whole sequence); upstream declares NO default for ``--start`` /
  ``--end`` (parsing_design_result.py:90-91) and crashes on ``start_r -= 1`` (:8) when ``--start`` is
  omitted, so the defaults are aminx's, not upstream's.

  Attributes
  ----------
  descriptor_start : int | None
      First residue of the scored segment, 1-based inclusive (upstream ``--start``). ``None``
      scores from the first residue.
  descriptor_end : int | None
      Last residue of the scored segment, 1-based inclusive (upstream ``--end``). ``None``
      scores to the last residue.
  """

  descriptor_start: int | None = None
  descriptor_end: int | None = None


@dataclass(frozen=True)
class FrustraMPNNOptions:
  """Options for FrustraMPNN local energetic frustration index scoring.

  Attributes
  ----------
  checkpoint_id : str | None
      Checkpoint identifier (default: "megascale_default_la-true_esm-False_split1").
  chains : str | tuple[str, ...] | None
      Target chains to evaluate (e.g. "A" or ("A", "B")). None evaluates all chains.
  positions : str | tuple[int, ...] | None
      Target residue positions (e.g. "1,2,3" or (1, 2, 3)). None evaluates all positions.
  subtract_mut : bool
      Whether to subtract the wild-type residue prediction score (default: False).
  dtype : Literal["float32", "float64"]
      Floating-point compute precision: "float32" (default) or "float64".
  """

  checkpoint_id: str | None = "megascale_default_la-true_esm-False_split1"
  chains: str | tuple[str, ...] | None = None
  positions: str | tuple[int, ...] | None = None
  subtract_mut: bool = False
  dtype: Literal["float32", "float64"] = "float32"

  def __post_init__(self) -> None:
    """Validate and normalize configuration parameters."""
    if self.dtype not in ("float32", "float64"):
      msg = f"Unknown FrustraMPNN dtype {self.dtype!r}. Use 'float32' or 'float64'."
      raise ValueError(msg)
    if isinstance(self.chains, list):
      object.__setattr__(self, "chains", tuple(self.chains))
    if isinstance(self.positions, list):
      object.__setattr__(self, "positions", tuple(self.positions))
