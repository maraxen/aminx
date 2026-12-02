"""Caliby conditional EDM sidechain diffusion packer and deterministic Euler ODE sampler.

Ports ``SidechainMLP``, ``DenoisingMLPBlock``, ``TimestepEmbedder``, ``FinalLayer``,
and ``EDM`` sidechain diffusion sampling from ``ProteinDesignLab/caliby``
(``caliby/model/seq_denoiser/denoisers/scn_diffusion_module/``).
"""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from aminx.families.caliby.features import _layer_norm, _linear
from aminx.families.caliby.model import CalibyMPNN

# 4 backbone Atom37 indices: N=0, CA=1, C=2, O=4 (caliby/data/const.py:149)
AF2_BB_IDXS: tuple[int, ...] = (0, 1, 2, 4)
_AF2_BB_IDXS_ARR: jax.Array = jnp.array(AF2_BB_IDXS, dtype=jnp.int32)
# 33 non-backbone Atom37 sidechain indices (all except N=0, CA=1, C=2, O=4)
AF2_SCN_IDXS: tuple[int, ...] = (3, *range(5, 37))
_AF2_SCN_IDXS_ARR: jax.Array = jnp.array(AF2_SCN_IDXS, dtype=jnp.int32)

# Upstream EDM interpolant & Euler ODE sampler defaults
# (scn_diffusion_module.yaml:9-11, configs/seq_des/inference.yaml:28-31)
EDM_DEFAULT_NUM_STEPS: int = 50
EDM_DEFAULT_S_MIN: float = 0.01
EDM_DEFAULT_S_MAX: float = 80.0
EDM_DEFAULT_RHO: float = 7.0
EDM_DEFAULT_STEP_SCALE: float = 1.5

# Standard AF2 Atom37 heavy-atom presence mask per residue type in AF3 order
# (0..19: ARNDCQEGHILKMFPSTWYV, 20: UNK with backbone N/CA/C/O only; OXT slot 36 = 0).
# Matches ``caliby/data/const.py::AF2_STANDARD_ATOM_MASK_WITH_X``.
_AF2_RESTYPE_ATOM37_IDXS: tuple[tuple[int, ...], ...] = (
  (0, 1, 2, 4, 3),  # 0: ALA
  (0, 1, 2, 4, 3, 5, 11, 23, 32, 29, 30),  # 1: ARG
  (0, 1, 2, 4, 3, 5, 16, 15),  # 2: ASN
  (0, 1, 2, 4, 3, 5, 16, 17),  # 3: ASP
  (0, 1, 2, 4, 3, 10),  # 4: CYS
  (0, 1, 2, 4, 3, 5, 11, 26, 25),  # 5: GLN
  (0, 1, 2, 4, 3, 5, 11, 26, 27),  # 6: GLU
  (0, 1, 2, 4),  # 7: GLY
  (0, 1, 2, 4, 3, 5, 14, 13, 20, 25),  # 8: HIS
  (0, 1, 2, 4, 3, 6, 7, 12),  # 9: ILE
  (0, 1, 2, 4, 3, 5, 12, 13),  # 10: LEU
  (0, 1, 2, 4, 3, 5, 11, 19, 35),  # 11: LYS
  (0, 1, 2, 4, 3, 5, 18, 19),  # 12: MET
  (0, 1, 2, 4, 3, 5, 12, 13, 20, 21, 32),  # 13: PHE
  (0, 1, 2, 4, 3, 5, 11),  # 14: PRO
  (0, 1, 2, 4, 3, 8),  # 15: SER
  (0, 1, 2, 4, 3, 9, 7),  # 16: THR
  (0, 1, 2, 4, 3, 5, 12, 13, 24, 21, 22, 33, 34, 28),  # 17: TRP
  (0, 1, 2, 4, 3, 5, 12, 13, 20, 21, 32, 31),  # 18: TYR
  (0, 1, 2, 4, 3, 6, 7),  # 19: VAL
  (0, 1, 2, 4),  # 20: UNK
)
AF2_STANDARD_ATOM37_MASK: jax.Array = jnp.array(
  [[1.0 if a in atoms else 0.0 for a in range(37)] for atoms in _AF2_RESTYPE_ATOM37_IDXS],
  dtype=jnp.float32,
)


def edm_timesteps(
  num_steps: int = EDM_DEFAULT_NUM_STEPS,
  *,
  dtype: jax.typing.DTypeLike = jnp.float32,
) -> Float[Array, " S1"]:
  """Return the upstream ``num_steps + 1`` uniform time grid ``linspace(0, 1, num_steps + 1)``.

  Matches ``scn_diffusion_mlp.py:117`` where ``t = 0.0`` is pure noise and ``t = 1.0``
  reaches ``sigma = s_min * sigma_data`` (no terminal drop to ``0.0``).
  """
  return jnp.linspace(0.0, 1.0, num_steps + 1, dtype=dtype)


def edm_sigma(
  t: Float[Array, "..."],
  *,
  sigma_data: float = 1.0,
  s_min: float = EDM_DEFAULT_S_MIN,
  s_max: float = EDM_DEFAULT_S_MAX,
  rho: float = EDM_DEFAULT_RHO,
) -> Float[Array, "..."]:
  """Convert interpolant time ``t in [0, 1]`` to EDM noise level ``sigma(t)``.

  Matches upstream ``EDM.sigma`` (``edm_interpolant.py:61-70``):
  ``((s_max**(1/rho) + t * (s_min**(1/rho) - s_max**(1/rho))) ** rho) * sigma_data``.
  """
  dtype = t.dtype
  inv_rho = 1.0 / rho
  term1 = jnp.asarray(s_max**inv_rho, dtype=dtype)
  term2 = t * jnp.asarray(s_min**inv_rho - s_max**inv_rho, dtype=dtype)
  return ((term1 + term2) ** rho) * jnp.asarray(sigma_data, dtype=dtype)


def edm_sigma_schedule(
  num_steps: int = EDM_DEFAULT_NUM_STEPS,
  *,
  sigma_data: float = 1.0,
  s_min: float = EDM_DEFAULT_S_MIN,
  s_max: float = EDM_DEFAULT_S_MAX,
  rho: float = EDM_DEFAULT_RHO,
  dtype: jax.typing.DTypeLike = jnp.float32,
) -> Float[Array, " S1"]:
  """Compute the ``num_steps + 1`` upstream EDM noise schedule ``sigma(linspace(0, 1, S + 1))``."""
  ts = edm_timesteps(num_steps, dtype=dtype)
  return edm_sigma(ts, sigma_data=sigma_data, s_min=s_min, s_max=s_max, rho=rho)


def _modulate(
  x: Float[Array, "... D"],
  shift: Float[Array, "... D"],
  scale: Float[Array, "... D"],
) -> Float[Array, "... D"]:
  """Apply DiT-style adaptive layer norm modulation ``x * (1 + scale) + shift``."""
  return x * (1.0 + scale) + shift


def rigid_from_3_points(
  c_xyz: Float[Array, "L 3"],
  ca_xyz: Float[Array, "L 3"],
  n_xyz: Float[Array, "L 3"],
  eps: float | None = None,
) -> tuple[Float[Array, "L 3 3"], Float[Array, "L 3"]]:
  """Construct Gram-Schmidt local rigid frames ``(R, t)`` from ``(C, CA, N)``.

  Matches ``atomworks.ml.utils.geometry.rigid_from_3_points(x1=C, x2=CA, x3=N)``
  used by upstream ``backbone_coords_to_frames``: ``e1`` along ``N - CA``,
  ``e2`` orthogonalized from ``C - CA``, ``e3 = e1 x e2``, and translation ``t = CA``.

  Parameters
  ----------
  c_xyz : Float[Array, "L 3"]
    Backbone carbonyl carbon C coordinates ``(L, 3)``.
  ca_xyz : Float[Array, "L 3"]
    Backbone alpha carbon CA coordinates ``(L, 3)``.
  n_xyz : Float[Array, "L 3"]
    Backbone amide nitrogen N coordinates ``(L, 3)``.
  eps : float | None, optional
    Small numerical constant inside ``sqrt``. Defaults to ``jnp.finfo(c_xyz.dtype).eps``.

  Returns
  -------
  tuple[Float[Array, "L 3 3"], Float[Array, "L 3"]]
    Tuple ``(rot, ca_xyz)`` where ``rot`` has columns ``[e1, e2, e3]`` of shape ``(L, 3, 3)``.
  """
  eff_eps = float(jnp.finfo(c_xyz.dtype).eps) if eps is None else eps
  v1 = n_xyz - ca_xyz
  v2 = c_xyz - ca_xyz
  e1 = v1 / jnp.sqrt(jnp.sum(v1 * v1, axis=-1, keepdims=True) + eff_eps)
  u2 = v2 - jnp.sum(e1 * v2, axis=-1, keepdims=True) * e1
  e2 = u2 / jnp.sqrt(jnp.sum(u2 * u2, axis=-1, keepdims=True) + eff_eps)
  e3 = jnp.cross(e1, e2)
  rot = jnp.stack([e1, e2, e3], axis=-1)
  return rot, ca_xyz


def _extract_scn33_mask(atom_mask: Float[Array, "L A"]) -> Float[Array, "L 33"]:
  """Extract the 33-atom sidechain mask from Atom37 ``(L, 37)`` or Atom23 ``(L, 23)`` mask."""
  num_a = atom_mask.shape[1]
  if num_a == 37:
    return jnp.take(atom_mask, _AF2_SCN_IDXS_ARR, axis=1)
  # Atom23: slots 4..22 are the 19 sidechain atoms (CB + 18 sidechain atoms), pad to 33
  sc19_mask = atom_mask[:, 4:23]
  return jnp.pad(sc19_mask, ((0, 0), (0, 33 - sc19_mask.shape[1])))


def global_to_local_scn(
  atom_xyz: Float[Array, "L A 3"],
  atom_mask: Float[Array, "L A"],
) -> Float[Array, "L 33 3"]:
  """Transform global sidechain coordinates into the local ``rigid_from_3_points(C, CA, N)`` frame.

  Matches upstream ``SidechainMLP._transform_to_local_frame(..., to_local=True)``
  operating on 33 local rigid-frame sidechain coordinates ``(L, 33, 3)``.

  Parameters
  ----------
  atom_xyz : Float[Array, "L A 3"]
    Global Atom23 ``(L, 23, 3)`` or Atom37 ``(L, 37, 3)`` coordinates.
  atom_mask : Float[Array, "L A"]
    Atom presence mask ``(L, 23)`` or ``(L, 37)``.

  Returns
  -------
  Float[Array, "L 33 3"]
    Local rigid-frame sidechain coordinates ``(L, 33, 3)``.
  """
  n_xyz = atom_xyz[:, 0, :]
  ca_xyz = atom_xyz[:, 1, :]
  c_xyz = atom_xyz[:, 2, :]
  rot, t_ca = rigid_from_3_points(c_xyz, ca_xyz, n_xyz)

  num_a = atom_xyz.shape[1]
  if num_a == 37:
    scn_global = jnp.take(atom_xyz, _AF2_SCN_IDXS_ARR, axis=1)
    scn_mask = jnp.take(atom_mask, _AF2_SCN_IDXS_ARR, axis=1)
  else:
    sc19_global = atom_xyz[:, 4:23, :]
    scn_global = jnp.pad(sc19_global, ((0, 0), (0, 33 - sc19_global.shape[1]), (0, 0)))
    scn_mask = _extract_scn33_mask(atom_mask)

  scn_local = jnp.einsum("lai,lij->laj", scn_global - t_ca[:, None, :], rot)
  return scn_local * scn_mask[..., None]


def local_to_global_scn(
  scn_local: Float[Array, "L 33 3"],
  atom_xyz: Float[Array, "L A 3"],
  atom_mask: Float[Array, "L A"],
) -> Float[Array, "L A 3"]:
  """Transform 33 local rigid-frame sidechain coordinates back to global coordinates.

  Matches upstream ``SidechainMLP._transform_to_local_frame(..., to_local=False)``.

  Parameters
  ----------
  scn_local : Float[Array, "L 33 3"]
    Local rigid-frame sidechain coordinates ``(L, 33, 3)``.
  atom_xyz : Float[Array, "L A 3"]
    Reference Atom23 ``(L, 23, 3)`` or Atom37 ``(L, 37, 3)`` carrying backbone N, CA, C, O.
  atom_mask : Float[Array, "L A"]
    Atom presence mask ``(L, 23)`` or ``(L, 37)``.

  Returns
  -------
  Float[Array, "L A 3"]
    Reconstructed global coordinates ``(L, 23, 3)`` or ``(L, 37, 3)``.
    Ghost atoms (mask 0) are the origin in the local frame and CA in the global frame.
    Backbone atoms N, CA, C, O stay the input coordinates.
  """
  n_xyz = atom_xyz[:, 0, :]
  ca_xyz = atom_xyz[:, 1, :]
  c_xyz = atom_xyz[:, 2, :]
  rot, t_ca = rigid_from_3_points(c_xyz, ca_xyz, n_xyz)
  scn_mask = _extract_scn33_mask(atom_mask)
  transformed = jnp.einsum("laj,lij->lai", scn_local, rot) + t_ca[:, None, :]
  scn_global = jnp.where(scn_mask[..., None] > 0, transformed, t_ca[:, None, :])

  num_a = atom_xyz.shape[1]
  if num_a == 37:
    return atom_xyz.at[:, _AF2_SCN_IDXS_ARR, :].set(scn_global)
  return jnp.concatenate([atom_xyz[:, :4, :], scn_global[:, :19, :]], axis=1)


def local_to_global_scn_atom37(
  scn_local: Float[Array, "L 33 3"],
  bb_xyz: Float[Array, "L A 3"],
  bb_mask: Float[Array, "L A"],
  scn_atom_mask: Float[Array, "L 33"] | None = None,
  *,
  aatype: Int[Array, " L"] | None = None,
) -> Float[Array, "L 37 3"]:
  """Transform all 33 local rigid-frame sidechain coordinates into full global Atom37 ``(L, 37, 3)``.

  Matches upstream ``transform_sidechain_frame(..., to_local=False)`` and Atom37 assembly
  in ``scn_diffusion_mlp.py:136-155``:
  - Backbone ``[N, CA, C, O]`` is placed at ``AF2_BB_IDXS = (0, 1, 2, 4)``.
  - All 33 sidechain slots (``CB`` at index 3 plus heavy sidechain atoms ``5..36``) are placed
    at ``AF2_SCN_IDXS = (3, 5..36)`` without truncating slots ``19..32`` (Atom37 indices ``23..36``).
  - Ghost/absent sidechain atoms and residues missing a complete ``(N, CA, C)`` backbone frame
    are placed at ``CA``.

  Parameters
  ----------
  scn_local : Float[Array, "L 33 3"]
    Local rigid-frame sidechain coordinates ``(L, 33, 3)`` in ``AF2_SCN_IDXS`` order.
  bb_xyz : Float[Array, "L A 3"]
    Reference coordinates carrying backbone ``N, CA, C, O``: either Atom37 ``(L, 37, 3)``
    (backbone at ``0, 1, 2, 4``) or Atom23/backbone-4 ``(L, 23, 3)`` / ``(L, 4, 3)``
    (backbone at ``0, 1, 2, 3``).
  bb_mask : Float[Array, "L A"]
    Atom presence mask matching ``bb_xyz`` shape.
  scn_atom_mask : Float[Array, "L 33"] | None, optional
    Optional per-slot sidechain validity mask ``(L, 33)`` (or Atom37 ``(L, 37)``). When ``None``
    and ``aatype`` is provided, uses ``AF2_STANDARD_ATOM37_MASK[aatype, AF2_SCN_IDXS]``
    (matching upstream ``encoded_standard_atom_mask``). When both are ``None``, keeps all 33
    slots wherever the backbone frame exists.
  aatype : Int[Array, " L"] | None, optional
    Residue types in AF3 32-token order (``0..19`` standard AAs, ``20`` UNK).

  Returns
  -------
  Float[Array, "L 37 3"]
    Full global Atom37 coordinates ``(L, 37, 3)``.
  """
  dtype = scn_local.dtype
  num_l = scn_local.shape[0]
  num_a = bb_xyz.shape[1]
  if num_a == 37:
    n_xyz, ca_xyz, c_xyz, o_xyz = (
      bb_xyz[:, 0, :],
      bb_xyz[:, 1, :],
      bb_xyz[:, 2, :],
      bb_xyz[:, 4, :],
    )
    bb4_mask = jnp.take(bb_mask, _AF2_BB_IDXS_ARR, axis=1)
  else:
    n_xyz, ca_xyz, c_xyz, o_xyz = (
      bb_xyz[:, 0, :],
      bb_xyz[:, 1, :],
      bb_xyz[:, 2, :],
      bb_xyz[:, 3, :],
    )
    bb4_mask = bb_mask[:, :4]

  rot, t_ca = rigid_from_3_points(c_xyz.astype(dtype), ca_xyz.astype(dtype), n_xyz.astype(dtype))
  bb_frames_exists = jnp.min(bb4_mask[:, :3], axis=-1) > 0

  if scn_atom_mask is not None:
    scn_mask_33 = (
      jnp.take(scn_atom_mask, _AF2_SCN_IDXS_ARR, axis=1)
      if scn_atom_mask.shape[1] == 37
      else scn_atom_mask
    )
  elif aatype is not None:
    aa_clamped = jnp.clip(aatype, 0, 20)
    scn_mask_33 = jnp.take(AF2_STANDARD_ATOM37_MASK[aa_clamped], _AF2_SCN_IDXS_ARR, axis=1)
  else:
    scn_mask_33 = jnp.ones((num_l, 33), dtype=dtype)

  transformed = jnp.einsum("laj,lij->lai", scn_local, rot) + t_ca[:, None, :]
  valid_scn = (scn_mask_33 > 0) & bb_frames_exists[:, None]
  scn_global = jnp.where(valid_scn[..., None], transformed, t_ca[:, None, :])

  atom37 = jnp.zeros((num_l, 37, 3), dtype=dtype)
  atom37 = atom37.at[:, 0, :].set(n_xyz.astype(dtype))
  atom37 = atom37.at[:, 1, :].set(ca_xyz.astype(dtype))
  atom37 = atom37.at[:, 2, :].set(c_xyz.astype(dtype))
  atom37 = atom37.at[:, 4, :].set(o_xyz.astype(dtype))
  return atom37.at[:, _AF2_SCN_IDXS_ARR, :].set(scn_global)


class TimestepEmbedder(eqx.Module):
  """Sinusoidal diffusion timestep embedder followed by a 2-layer SiLU MLP.

  Attributes
  ----------
  mlp_0 : eqx.nn.Linear
    First linear projection ``frequency_embedding_size -> hidden_size``.
  mlp_2 : eqx.nn.Linear
    Second linear projection ``hidden_size -> hidden_size``.
  frequency_embedding_size : int
    Sinusoidal frequency embedding dimension (default ``256``).
  """

  mlp_0: eqx.nn.Linear
  mlp_2: eqx.nn.Linear
  frequency_embedding_size: int = eqx.field(static=True, default=256)

  def __init__(
    self,
    hidden_size: int = 256,
    frequency_embedding_size: int = 256,
    *,
    key: jax.Array | None = None,
  ) -> None:
    """Initialize ``TimestepEmbedder``.

    Parameters
    ----------
    hidden_size : int, default=256
      Output conditioning dimension.
    frequency_embedding_size : int, default=256
      Sinusoidal embedding dimension.
    key : jax.Array | None, optional
      PRNG key for weight initialization.

    Returns
    -------
    None
      Initializes instance state.
    """
    if key is None:
      key = jax.random.PRNGKey(0)
    k1, k2 = jax.random.split(key, 2)
    self.mlp_0 = eqx.nn.Linear(frequency_embedding_size, hidden_size, key=k1)
    self.mlp_2 = eqx.nn.Linear(hidden_size, hidden_size, key=k2)
    self.frequency_embedding_size = frequency_embedding_size

  def __call__(self, t: Float[Array, " L"]) -> Float[Array, "L D"]:
    """Embed scalar or per-token timesteps ``t`` into ``(L, hidden_size)``.

    Parameters
    ----------
    t : Float[Array, " L"]
      Timestep values ``c_noise(sigma)`` of shape ``(L,)``.

    Returns
    -------
    Float[Array, "L D"]
      Embedded timestep features ``(L, hidden_size)``.
    """
    dtype = self.mlp_0.weight.dtype
    half = self.frequency_embedding_size // 2
    freqs = jnp.exp(
      -math.log(10000.0) * jnp.arange(0, half, dtype=dtype) / half,
    )
    args = t.astype(dtype)[:, None] * freqs[None, :]
    emb = jnp.concatenate([jnp.cos(args), jnp.sin(args)], axis=-1)
    return _linear(self.mlp_2, jax.nn.silu(_linear(self.mlp_0, emb)))


class DenoisingMLPBlock(eqx.Module):
  """AdaLN-Zero modulated denoising MLP block for Caliby sidechain diffusion.

  Attributes
  ----------
  norm : eqx.nn.LayerNorm
    Unparameterized LayerNorm (``use_weight=False, use_bias=False, eps=1e-6``).
  mlp_fc1 : eqx.nn.Linear
    First FFN linear ``hidden_size -> 4 * hidden_size``.
  mlp_fc2 : eqx.nn.Linear
    Second FFN linear ``4 * hidden_size -> hidden_size``.
  adaLN_modulation : eqx.nn.Linear
    Conditioning projection ``hidden_size -> 3 * hidden_size`` producing ``(shift, scale, gate)``.
  """

  norm: eqx.nn.LayerNorm
  mlp_fc1: eqx.nn.Linear
  mlp_fc2: eqx.nn.Linear
  adaLN_modulation: eqx.nn.Linear  # noqa: N815

  def __init__(
    self,
    hidden_size: int = 256,
    *,
    mlp_ratio: int = 4,
    key: jax.Array | None = None,
  ) -> None:
    """Initialize ``DenoisingMLPBlock``.

    Parameters
    ----------
    hidden_size : int, default=256
      Block hidden dimension.
    mlp_ratio : int, default=4
      Expansion factor for the inner FFN layer.
    key : jax.Array | None, optional
      PRNG key for weight initialization.

    Returns
    -------
    None
      Initializes instance state.
    """
    if key is None:
      key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)
    self.norm = eqx.nn.LayerNorm(hidden_size, use_weight=False, use_bias=False, eps=1e-6)
    self.mlp_fc1 = eqx.nn.Linear(hidden_size, hidden_size * mlp_ratio, key=k1)
    self.mlp_fc2 = eqx.nn.Linear(hidden_size * mlp_ratio, hidden_size, key=k2)
    self.adaLN_modulation = eqx.nn.Linear(hidden_size, 3 * hidden_size, key=k3)

  def __call__(
    self,
    x: Float[Array, "L D"],
    c: Float[Array, "L D"],
  ) -> Float[Array, "L D"]:
    """Apply AdaLN-modulated residual MLP step.

    Parameters
    ----------
    x : Float[Array, "L D"]
      Token sidechain state ``(L, hidden_size)``.
    c : Float[Array, "L D"]
      Conditioning vector ``(L, hidden_size)``.

    Returns
    -------
    Float[Array, "L D"]
      Updated state ``x + gate * MLP(modulate(norm(x), shift, scale))``.
    """
    mod = _linear(self.adaLN_modulation, jax.nn.silu(c))
    shift, scale, gate = jnp.split(mod, 3, axis=-1)
    h = _modulate(_layer_norm(self.norm, x), shift, scale)
    h = _linear(
      self.mlp_fc2,
      jax.nn.gelu(_linear(self.mlp_fc1, h), approximate=True),
    )
    return x + gate * h


class FinalLayer(eqx.Module):
  """AdaLN-modulated output projection layer for Caliby sidechain denoising.

  Attributes
  ----------
  norm_final : eqx.nn.LayerNorm
    Unparameterized LayerNorm (``use_weight=False, use_bias=False, eps=1e-6``).
  linear : eqx.nn.Linear
    Output projection ``hidden_size -> out_channels`` (``256 -> 99``).
  adaLN_modulation : eqx.nn.Linear
    Conditioning projection ``hidden_size -> 2 * hidden_size`` producing ``(shift, scale)``.
  """

  norm_final: eqx.nn.LayerNorm
  linear: eqx.nn.Linear
  adaLN_modulation: eqx.nn.Linear  # noqa: N815

  def __init__(
    self,
    hidden_size: int = 256,
    out_channels: int = 99,
    *,
    key: jax.Array | None = None,
  ) -> None:
    """Initialize ``FinalLayer``.

    Parameters
    ----------
    hidden_size : int, default=256
      Hidden state dimension.
    out_channels : int, default=99
      Flattened sidechain coordinate dimension (``33 * 3 = 99``).
    key : jax.Array | None, optional
      PRNG key for weight initialization.

    Returns
    -------
    None
      Initializes instance state.
    """
    if key is None:
      key = jax.random.PRNGKey(0)
    k1, k2 = jax.random.split(key, 2)
    self.norm_final = eqx.nn.LayerNorm(hidden_size, use_weight=False, use_bias=False, eps=1e-6)
    self.linear = eqx.nn.Linear(hidden_size, out_channels, key=k1)
    self.adaLN_modulation = eqx.nn.Linear(hidden_size, 2 * hidden_size, key=k2)

  def __call__(
    self,
    x: Float[Array, "L D"],
    c: Float[Array, "L D"],
  ) -> Float[Array, "L O"]:
    """Project modulated hidden state to denoised coordinate update.

    Parameters
    ----------
    x : Float[Array, "L D"]
      Hidden state ``(L, hidden_size)``.
    c : Float[Array, "L D"]
      Conditioning vector ``(L, hidden_size)``.

    Returns
    -------
    Float[Array, "L O"]
      Output projection of shape ``(L, out_channels)``.
    """
    mod = _linear(self.adaLN_modulation, jax.nn.silu(c))
    shift, scale = jnp.split(mod, 2, axis=-1)
    h = _modulate(_layer_norm(self.norm_final, x), shift, scale)
    return _linear(self.linear, h)


class CalibySidechainMLP(eqx.Module):
  """Caliby sidechain denoiser combining a sequence-conditioned MPNN and AdaLN MLP blocks.

  Matches upstream ``caliby_packer_{000,010,030}.ckpt`` where ``denoiser.atom_mpnn.*``
  (normalized to ``mpnn.*``) computes trunk node embeddings and ``x_embedder``,
  ``t_embedder``, ``c_embedder``, ``blocks``, and ``final_layer`` denoise the
  33 local rigid-frame Atom37 sidechain coordinates with ``230`` input channels:
  per atom the noisy and self-conditioning coordinates are interleaved as
  ``[x, y, z, cx, cy, cz]`` (33 * 6 = 198 channels, matching upstream
  ``scn_diffusion_mlp.py`` where the self-conditioning is concatenated on the
  coordinate axis before the ``(atom xyz)`` flatten), followed by the 32-way
  sequence one-hot.

  Attributes
  ----------
  mpnn : CalibyMPNN
    Sequence-conditioned MPNN trunk (``use_sequence=True``).
  x_embedder : eqx.nn.Linear
    Input projection ``in_channels -> hidden_size`` (``230 -> 256``).
  t_embedder : TimestepEmbedder
    Sinusoidal timestep embedder (``256 -> 256``).
  c_embedder : eqx.nn.Linear
    Trunk conditioning projection ``mpnn_hidden -> hidden_size`` (``128 -> 256``).
  blocks : tuple[DenoisingMLPBlock, ...]
    Stack of ``depth`` (default ``3``) AdaLN denoising MLP blocks.
  final_layer : FinalLayer
    Final AdaLN output layer (``256 -> 99``).
  in_channels : int
    Input feature dimension (default ``230``).
  out_channels : int
    Output coordinate dimension (default ``99``).
  sigma_data : float
    EDM data standard deviation (default ``1.0``).
  s_min : float
    EDM interpolant minimum noise level (checkpoint constant, default ``0.01``).
  s_max : float
    EDM interpolant maximum noise level (checkpoint constant, default ``80.0``).
  rho : float
    EDM interpolant noise schedule curvature exponent (checkpoint constant, default ``7.0``).
  """

  mpnn: CalibyMPNN
  x_embedder: eqx.nn.Linear
  t_embedder: TimestepEmbedder
  c_embedder: eqx.nn.Linear
  blocks: tuple[DenoisingMLPBlock, ...]
  final_layer: FinalLayer
  in_channels: int = eqx.field(static=True, default=230)
  out_channels: int = eqx.field(static=True, default=99)
  sigma_data: float = eqx.field(static=True, default=1.0)
  s_min: float = eqx.field(static=True, default=EDM_DEFAULT_S_MIN)
  s_max: float = eqx.field(static=True, default=EDM_DEFAULT_S_MAX)
  rho: float = eqx.field(static=True, default=EDM_DEFAULT_RHO)

  def __init__(
    self,
    in_channels: int = 230,
    hidden_size: int = 256,
    out_channels: int = 99,
    depth: int = 3,
    mpnn_hidden: int = 128,
    *,
    num_encoder_layers: int = 3,
    num_decoder_layers: int = 3,
    model_version: int = 0,
    update_decoder_edges: bool = False,
    has_w_out: bool = False,
    sigma_data: float = 1.0,
    s_min: float = EDM_DEFAULT_S_MIN,
    s_max: float = EDM_DEFAULT_S_MAX,
    rho: float = EDM_DEFAULT_RHO,
    key: jax.Array | None = None,
  ) -> None:
    """Initialize ``CalibySidechainMLP``.

    Parameters
    ----------
    in_channels : int, default=230
      Input feature channels (``33 * 6 + 32 = 230``: per-atom interleaved
      noisy/self-conditioning coordinates, then the sequence one-hot).
    hidden_size : int, default=256
      Denoising MLP hidden dimension.
    out_channels : int, default=99
      Output sidechain coordinate channels (``33 * 3 = 99``).
    depth : int, default=3
      Number of ``DenoisingMLPBlock`` layers.
    mpnn_hidden : int, default=128
      Trunk MPNN hidden dimension.
    num_encoder_layers : int, default=3
      Number of MPNN encoder layers.
    num_decoder_layers : int, default=3
      Number of MPNN decoder layers.
    model_version : int, default=0
      Feature layout version (``0`` or ``1``).
    update_decoder_edges : bool, default=False
      Whether decoder layers update edge features.
    has_w_out : bool, default=False
      Whether the MPNN trunk includes ``W_out``.
    sigma_data : float, default=1.0
      EDM data standard deviation.
    key : jax.Array | None, optional
      PRNG key for weight initialization.

    Returns
    -------
    None
      Initializes instance state.
    """
    if key is None:
      key = jax.random.PRNGKey(0)
    keys = jax.random.split(key, 5 + depth)
    self.mpnn = CalibyMPNN(
      node_features=mpnn_hidden,
      edge_features=mpnn_hidden,
      hidden_dim=mpnn_hidden,
      num_encoder_layers=num_encoder_layers,
      num_decoder_layers=num_decoder_layers,
      k_neighbors=48,
      num_positional_embeddings=16,
      num_rbf=16,
      model_version=model_version,
      use_sequence=True,
      update_decoder_edges=update_decoder_edges,
      update_last_decoder_edge=False,
      return_decoder_edges=False,
      has_w_out=has_w_out,
      vocab=32,
      key=keys[0],
    )
    self.x_embedder = eqx.nn.Linear(in_channels, hidden_size, key=keys[1])
    self.t_embedder = TimestepEmbedder(hidden_size=hidden_size, key=keys[2])
    self.c_embedder = eqx.nn.Linear(mpnn_hidden, hidden_size, key=keys[3])
    self.blocks = tuple(
      DenoisingMLPBlock(hidden_size=hidden_size, key=k) for k in keys[4 : 4 + depth]
    )
    self.final_layer = FinalLayer(hidden_size=hidden_size, out_channels=out_channels, key=keys[-1])
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.sigma_data = sigma_data
    self.s_min = s_min
    self.s_max = s_max
    self.rho = rho

  def denoise_from_trunk(
    self,
    x_noisy: Float[Array, "L 33 3"],
    sigma: Float[Array, " L"],
    h_v: Float[Array, "L H"],
    scn_mask: Float[Array, "L 33"],
    x_cond: Float[Array, "L 33 3"] | None = None,
    aatype: Int[Array, " L"] | None = None,
  ) -> Float[Array, "L 33 3"]:
    """Run EDM-preconditioned denoising step ``D_theta(x_noisy, sigma)`` on 33 local sidechain atoms.

    Parameters
    ----------
    x_noisy : Float[Array, "L 33 3"]
      Noisy local rigid-frame sidechain coordinates ``(L, 33, 3)``.
    sigma : Float[Array, " L"]
      Per-token noise levels ``(L,)``.
    h_v : Float[Array, "L H"]
      Cached MPNN trunk node representations ``(L, 128)``.
    scn_mask : Float[Array, "L 33"]
      Sidechain atom validity mask ``(L, 33)``.
    x_cond : Float[Array, "L 33 3"] | None, optional
      Self-conditioning sidechain coordinate estimate ``(L, 33, 3)``.
    aatype : Int[Array, " L"] | None, optional
      Residue type indices in AF3 32-token order ``0..31``.

    Returns
    -------
    Float[Array, "L 33 3"]
      Denoised local rigid-frame sidechain coordinates ``(L, 33, 3)``.
    """
    dtype = self.x_embedder.weight.dtype
    num_l = x_noisy.shape[0]
    sigma_f = sigma.astype(dtype)
    sd2 = self.sigma_data * self.sigma_data
    sig2 = sigma_f * sigma_f

    c_skip = sd2 / (sig2 + sd2)
    c_out = sigma_f * self.sigma_data / jnp.sqrt(sig2 + sd2)
    c_in = 1.0 / jnp.sqrt(sd2 + sig2)
    c_noise = 0.25 * jnp.log(jnp.maximum(sigma_f, 1e-8))

    mask_f = scn_mask.astype(dtype)
    x_scaled = (c_in[:, None, None] * x_noisy.astype(dtype)) * mask_f[..., None]
    cond_scaled = (
      jnp.zeros_like(x_scaled)
      if x_cond is None
      else (x_cond.astype(dtype) / self.sigma_data) * mask_f[..., None]
    )
    x_scn = jnp.concatenate([x_scaled, cond_scaled], axis=-1).reshape(num_l, 33 * 6)
    seq_tokens = jnp.zeros((num_l,), dtype=jnp.int32) if aatype is None else jnp.clip(aatype, 0, 31)
    seq_oh = jax.nn.one_hot(seq_tokens, 32, dtype=dtype)

    in_feat = jnp.concatenate([x_scn, seq_oh], axis=-1)
    h_v_emb = _linear(self.c_embedder, h_v.astype(dtype))
    h = _linear(self.x_embedder, in_feat) + h_v_emb
    c = self.t_embedder(c_noise) + h_v_emb
    for block in self.blocks:
      h = block(h, c)
    f_x = self.final_layer(h, c).reshape(num_l, 33, 3)

    d_x = c_skip[:, None, None] * x_noisy.astype(dtype) + c_out[:, None, None] * f_x
    return d_x * mask_f[..., None]


def edm_sidechain_sample(
  packer: CalibySidechainMLP,
  atom23_xyz: Float[Array, "L 23 3"],
  atom23_mask: Float[Array, "L 23"],
  token_mask: Float[Array, " L"],
  residue_idx: Int[Array, " L"],
  token_idx: Int[Array, " L"],
  asym_id: Int[Array, " L"],
  entity_id: Int[Array, " L"],
  sym_id: Int[Array, " L"],
  aatype: Int[Array, " L"],
  *,
  num_steps: int = EDM_DEFAULT_NUM_STEPS,
  s_min: float | None = None,
  s_max: float | None = None,
  rho: float | None = None,
  step_scale: float = EDM_DEFAULT_STEP_SCALE,
  use_self_conditioning: bool = True,
  prior_z: Float[Array, "L 33 3"] | None = None,
  key: jax.Array | None = None,
  molecule_type_encoding: Float[Array, "L 5"] | None = None,
  is_ligand: Bool[Array, " L"] | None = None,
  output_format: str = "atom23",
  scn_atom_mask: Float[Array, "L 33"] | None = None,
  # Transitional Wave 1 compatibility kwargs (removed once Wave 2 migrates driver.py & options.py):
  sigma_min: float | None = None,
  sigma_max: float | None = None,
  s_churn: float | None = None,
  s_noise: float | None = None,
  use_heun: bool | None = None,
) -> Float[Array, "L A_out 3"]:
  """Sample all-atom sidechain coordinates via upstream Caliby's deterministic Euler EDM ODE.

  Ports ``SidechainDiffusionModule.sidechain_diffusion`` (``scn_diffusion_mlp.py:110-155``) and
  ``EDM.euler_step`` (``edm_interpolant.py:128-158``):
  - Time grid ``t = linspace(0.0, 1.0, num_steps + 1)`` (default ``num_steps = 50``) with
    ``sigma(t) = ((s_max**(1/rho) + t * (s_min**(1/rho) - s_max**(1/rho))) ** rho) * sigma_data``
    (defaults ``s_min=0.01, s_max=80.0, rho=7.0, step_scale=1.5``; no terminal ``sigma=0.0`` drop,
    no stochastic ``s_churn``, no Heun correction).
  - Self-conditioning: step 0 uses zeros; step ``i >= 1`` feeds the previous ``x1_pred``.
  - Denoises all 33 ``AF2_SCN_IDXS`` sidechain slots under ``token_mask`` (fixing the 14-atom
    Atom23 truncation bug that previously zeroed slots ``19..32`` during diffusion).
  - Uses ``jax.lax.scan`` (registered in ``tests/lint/l_drv_allowlist.toml`` with
    ``reason = "sequential_dependency"``).

  Parameters
  ----------
  packer : CalibySidechainMLP
    Loaded Caliby sidechain diffusion model.
  atom23_xyz : Float[Array, "L 23 3"]
    Input Atom23 coordinates (with backbone slots ``0..3`` populated).
  atom23_mask : Float[Array, "L 23"]
    Atom23 validity mask for the backbone input.
  token_mask : Float[Array, " L"]
    Token validity mask (``token_pad_mask``).
  residue_idx : Int[Array, " L"]
    Residue sequence numbers.
  token_idx : Int[Array, " L"]
    Token indices.
  asym_id : Int[Array, " L"]
    Chain IDs.
  entity_id : Int[Array, " L"]
    Entity IDs.
  sym_id : Int[Array, " L"]
    Symmetry IDs.
  aatype : Int[Array, " L"]
    Sequence amino-acid indices in AF3 token order ``0..31``.
  num_steps : int, default=50
    Number of deterministic Euler integration steps (upstream ``inference.yaml:30``).
  s_min : float, default=0.01
    Minimum EDM interpolant noise level (upstream ``scn_diffusion_module.yaml:10``).
  s_max : float, default=80.0
    Maximum EDM interpolant noise level (upstream ``scn_diffusion_module.yaml:11``).
  rho : float, default=7.0
    EDM noise schedule curvature exponent (upstream ``scn_diffusion_module.yaml:9``).
  step_scale : float, default=1.5
    Step-size multiplier on score ``(x_cur - x1_pred) / sigma(t)`` (upstream ``inference.yaml:31``).
  use_self_conditioning : bool, default=True
    Whether to feed ``x1_pred`` from step ``i - 1`` as ``x_scn_self_cond`` for step ``i >= 1``.
  prior_z : Float[Array, "L 33 3"] | None, optional
    Optional injected unit-normal prior noise ``(L, 33, 3)`` (scaled by ``sigma(0)``). When set,
    ``key`` is unused so the full 50-step ODE trajectory is deterministic for parity grading.
  key : jax.Array | None, optional
    PRNG key for drawing the initial prior sample when ``prior_z`` is ``None``.
  molecule_type_encoding : Float[Array, "L 5"] | None, optional
    Optional molecule type encoding.
  is_ligand : Bool[Array, " L"] | None, optional
    Optional ligand token mask.
  output_format : str, default="atom23"
    Output coordinate layout: ``"atom37"`` (full ``(L, 37, 3)`` via
    :func:`local_to_global_scn_atom37`, recommended via :func:`sample_sidechains_atom37`) or
    transitional Wave 1 ``"atom23"`` (``(L, 23, 3)``).
  scn_atom_mask : Float[Array, "L 33"] | None, optional
    Optional finalization sidechain mask for ``output_format="atom37"``; defaults to
    ``AF2_STANDARD_ATOM37_MASK[aatype, AF2_SCN_IDXS]``.
  sigma_min : float | None, optional
    Deprecated Wave 1 alias for ``s_min``.
  sigma_max : float | None, optional
    Deprecated Wave 1 alias for ``s_max``.
  s_churn : float | None, optional
    Deprecated Wave 1 parameter; ignored (upstream Caliby uses deterministic Euler ODE).
  s_noise : float | None, optional
    Deprecated Wave 1 parameter; ignored.
  use_heun : bool | None, optional
    Deprecated Wave 1 parameter; ignored (upstream Caliby uses first-order Euler ODE).

  Returns
  -------
  Float[Array, "L A_out 3"]
    Global packed coordinates of shape ``(L, 37, 3)`` when ``output_format="atom37"`` or
    ``(L, 23, 3)`` when ``output_format="atom23"``.
  """
  del s_churn, s_noise, use_heun
  if output_format not in ("atom37", "atom23"):
    msg = f"Unsupported output_format: {output_format!r}; expected 'atom37' or 'atom23'"
    raise ValueError(msg)

  dtype = packer.x_embedder.weight.dtype
  num_l = atom23_xyz.shape[0]
  eff_s_min = sigma_min if sigma_min is not None else (packer.s_min if s_min is None else s_min)
  eff_s_max = sigma_max if sigma_max is not None else (packer.s_max if s_max is None else s_max)
  eff_rho = packer.rho if rho is None else rho

  # Denoise all 33 AF2_SCN_IDXS slots under token_mask (matching upstream seq_mask=token_pad_mask).
  scn_mask = jnp.broadcast_to(token_mask.astype(dtype)[:, None], (num_l, 33))

  # Run backbone MPNN trunk once
  bb_only_mask = jnp.concatenate(
    [atom23_mask[:, :5], jnp.zeros((num_l, 18), dtype=atom23_mask.dtype)],
    axis=1,
  )
  bb_only_xyz = atom23_xyz * bb_only_mask[..., None]
  h_v, _, _, _ = packer.mpnn(
    atom23_xyz=bb_only_xyz,
    atom23_mask=bb_only_mask,
    token_mask=token_mask,
    residue_idx=residue_idx,
    token_idx=token_idx,
    asym_id=asym_id,
    entity_id=entity_id,
    sym_id=sym_id,
    aatype=aatype,
    molecule_type_encoding=molecule_type_encoding,
    is_ligand=is_ligand,
  )

  # Upstream schedule: t = linspace(0, 1, num_steps + 1), sigma(0) = s_max*sd -> sigma(1) = s_min*sd
  sigmas = edm_sigma_schedule(
    num_steps,
    sigma_data=packer.sigma_data,
    s_min=eff_s_min,
    s_max=eff_s_max,
    rho=eff_rho,
    dtype=dtype,
  )

  if prior_z is not None:
    z_init = prior_z.astype(dtype)
  else:
    if key is None:
      key = jax.random.PRNGKey(0)
    z_init = jax.random.normal(key, (num_l, 33, 3), dtype=dtype)

  x_init = z_init * sigmas[0] * scn_mask[..., None]
  x_cond_init = jnp.zeros_like(x_init)

  def _scan_step(
    carry: tuple[Float[Array, "L 33 3"], Float[Array, "L 33 3"]],
    inputs: tuple[Float[Array, ""], Float[Array, ""]],
  ) -> tuple[tuple[Float[Array, "L 33 3"], Float[Array, "L 33 3"]], None]:
    x_cur, x_cond_cur = carry
    sig_cur, sig_next = inputs
    sigma_vec = jnp.broadcast_to(sig_cur, (num_l,))
    x1_pred = packer.denoise_from_trunk(
      x_cur,
      sigma_vec,
      h_v,
      scn_mask,
      x_cond=x_cond_cur if use_self_conditioning else None,
      aatype=aatype,
    )
    score = (x_cur - x1_pred) / sig_cur * step_scale
    x_next = x_cur + (sig_next - sig_cur) * score
    x_cond_next = x1_pred if use_self_conditioning else x_cond_cur
    return (x_next * scn_mask[..., None], x_cond_next * scn_mask[..., None]), None

  (x_final, _), _ = jax.lax.scan(
    _scan_step,
    (x_init, x_cond_init),
    (sigmas[:-1], sigmas[1:]),
  )

  if output_format == "atom37":
    return local_to_global_scn_atom37(
      x_final,
      atom23_xyz,
      atom23_mask,
      scn_atom_mask=scn_atom_mask,
      aatype=aatype,
    )

  # Transitional Wave 1 Atom23 projection (all 33 slots were denoised above; Wave 2 switches
  # driver.py to sample_sidechains_atom37 / packed_atom37_xyz).
  gen_mask = atom23_mask.at[:, 4:].set(atom23_mask[:, 1:2])
  return local_to_global_scn(x_final, atom23_xyz, gen_mask)


def sample_sidechains_atom37(
  packer: CalibySidechainMLP,
  atom23_xyz: Float[Array, "L 23 3"],
  atom23_mask: Float[Array, "L 23"],
  token_mask: Float[Array, " L"],
  residue_idx: Int[Array, " L"],
  token_idx: Int[Array, " L"],
  asym_id: Int[Array, " L"],
  entity_id: Int[Array, " L"],
  sym_id: Int[Array, " L"],
  aatype: Int[Array, " L"],
  *,
  num_steps: int = EDM_DEFAULT_NUM_STEPS,
  step_scale: float = EDM_DEFAULT_STEP_SCALE,
  s_min: float | None = None,
  s_max: float | None = None,
  rho: float | None = None,
  use_self_conditioning: bool = True,
  prior_z: Float[Array, "L 33 3"] | None = None,
  scn_atom_mask: Float[Array, "L 33"] | None = None,
  key: jax.Array | None = None,
  molecule_type_encoding: Float[Array, "L 5"] | None = None,
  is_ligand: Bool[Array, " L"] | None = None,
) -> Float[Array, "L 37 3"]:
  """Sample full Atom37 ``(L, 37, 3)`` sidechain coordinates via upstream Caliby's Euler EDM ODE.

  Clean Wave 2 entry point wrapping :func:`edm_sidechain_sample` with ``output_format="atom37"``
  and upstream defaults (``num_steps=50``, ``step_scale=1.5``, ``s_min=0.01``, ``s_max=80.0``,
  ``rho=7.0``, self-conditioning enabled, all 33 ``AF2_SCN_IDXS`` slots denoised).
  """
  return edm_sidechain_sample(
    packer,
    atom23_xyz,
    atom23_mask,
    token_mask,
    residue_idx,
    token_idx,
    asym_id,
    entity_id,
    sym_id,
    aatype,
    num_steps=num_steps,
    s_min=s_min,
    s_max=s_max,
    rho=rho,
    step_scale=step_scale,
    use_self_conditioning=use_self_conditioning,
    prior_z=prior_z,
    scn_atom_mask=scn_atom_mask,
    key=key,
    molecule_type_encoding=molecule_type_encoding,
    is_ligand=is_ligand,
    output_format="atom37",
  )
