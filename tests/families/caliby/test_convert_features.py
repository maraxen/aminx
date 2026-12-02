"""Tests for Caliby v0 chunked RBF featurization (#3121(3)) and strict converter (#3121(4))."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.families.caliby.convert import (
  CALIBY_ALLOWED_NON_WEIGHT_KEYS,
  convert_caliby_checkpoint,
  convert_caliby_packer_state_dict,
  convert_caliby_potts_state_dict,
  extract_caliby_hyperparameters,
  infer_caliby_checkpoint_kind,
  normalize_caliby_state_dict,
)
from aminx.families.caliby.driver import _load_caliby_eqx
from aminx.families.caliby.features import (
  CalibyTokenFeatures,
  _layer_norm,
  _linear,
  compute_caliby_knn,
  compute_rbf_grid,
)
from aminx.families.caliby.model import CalibyModel
from aminx.families.caliby.sidechain_diffusion import CalibySidechainMLP
from aminx.io.torch_checkpoint import load_restricted_torch_checkpoint

_CALIBY_CKPT_DIR = Path("/home/marielle/repos/caliby_weights/caliby")
_EXPECTED_USE_MULTICHAIN: dict[str, bool] = {
  "caliby": False,
  "soluble_caliby": False,
  "caliby_distill": False,
  "soluble_caliby_distill": False,
  "soluble_caliby_v1": True,
  "caliby_packer_000": True,
  "caliby_packer_010": True,
  "caliby_packer_030": True,
}


@eqx.filter_jit
def _reference_v0_edges(
  feat: CalibyTokenFeatures,
  atom23_xyz: jax.Array,
  atom23_mask: jax.Array,
  residue_idx: jax.Array,
  token_idx: jax.Array,
  asym_id: jax.Array,
  entity_id: jax.Array,
  sym_id: jax.Array,
  is_ligand: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Explicit unchunked 5D broadcast reference for ``CalibyTokenFeatures(model_version=0)``."""
  dtype = feat.edge_embedding.weight.dtype
  num_tokens = atom23_xyz.shape[0]
  xyz = jnp.nan_to_num(atom23_xyz.astype(dtype), nan=0.0)
  mask23 = atom23_mask.astype(dtype)
  lig_bool = (
    jnp.zeros((num_tokens,), dtype=jnp.bool_)
    if is_ligand is None
    else is_ligand.astype(jnp.bool_)
  )
  ca_xyz = jnp.where(lig_bool[:, None], xyz[:, 0, :], xyz[:, 1, :])
  ca_mask = jnp.where(lig_bool, mask23[:, 0], mask23[:, 1])
  _, e_idx = compute_caliby_knn(ca_xyz, ca_mask, feat.top_k)
  num_k = e_idx.shape[1]

  xyz_ca_filled = jnp.where(mask23[..., None] > 0, xyz, xyz[:, 1:2, :])
  e_pos = feat.embeddings(
    residue_idx=residue_idx,
    token_idx=token_idx,
    asym_id=asym_id,
    entity_id=entity_id,
    sym_id=sym_id,
    e_idx=e_idx,
  )
  edge_lig = (lig_bool[:, None] | lig_bool[e_idx]).astype(dtype)[..., None]

  xyz_i = xyz_ca_filled[:, None, :, None, :]
  xyz_j = xyz_ca_filled[e_idx][:, :, None, :, :]
  diff_all = xyz_i - xyz_j
  dist_all = jnp.sqrt(jnp.sum(diff_all * diff_all, axis=-1) + 1e-6)
  rbf_all = compute_rbf_grid(dist_all, d_count=feat.num_rbf)
  rbf_flat = rbf_all.reshape(num_tokens, num_k, 23 * 23 * feat.num_rbf)
  raw_edges = jnp.concatenate([e_pos, rbf_flat, edge_lig], axis=-1)
  edges = _layer_norm(feat.norm_edges, _linear(feat.edge_embedding, raw_edges))
  return edges, e_idx


@pytest.mark.parametrize(
  ("num_l", "top_k"),
  [
    (6, 4),
    (12, 12),
    (18, 48),
    (25, 9),
  ],
)
def test_v0_chunked_rbf_matches_explicit_reference(num_l: int, top_k: int) -> None:
  """Chunked ``lax.map`` v0 edge projection matches explicit 5D reference within ``1e-6``."""
  key = jax.random.PRNGKey(100 + num_l + top_k)
  k_m, k_x, k_mask, k_mol = jax.random.split(key, 4)
  feat = CalibyTokenFeatures(top_k=top_k, model_version=0, key=k_m)

  xyz = jax.random.normal(k_x, (num_l, 23, 3)) * 8.0
  mask23 = (jax.random.uniform(k_mask, (num_l, 23)) > 0.25).astype(jnp.float32)
  mask23 = mask23.at[:, :4].set(1.0)
  res_idx = jnp.arange(1, num_l + 1, dtype=jnp.int32)
  tok_idx = jnp.arange(num_l, dtype=jnp.int32)
  asym_id = (jnp.arange(num_l, dtype=jnp.int32) >= (num_l // 2)).astype(jnp.int32)
  zeros = jnp.zeros((num_l,), dtype=jnp.int32)
  is_lig = jnp.zeros((num_l,), dtype=jnp.bool_).at[-1].set(True)
  mol_enc = jax.random.normal(k_mol, (num_l, 5))

  nodes, edges, e_idx = feat(
    xyz,
    mask23,
    res_idx,
    tok_idx,
    asym_id,
    zeros,
    zeros,
    molecule_type_encoding=mol_enc,
    is_ligand=is_lig,
  )
  ref_edges, ref_e_idx = _reference_v0_edges(
    feat,
    xyz,
    mask23,
    res_idx,
    tok_idx,
    asym_id,
    zeros,
    zeros,
    is_ligand=is_lig,
  )

  k_eff = min(top_k, num_l)
  assert nodes.shape == (num_l, 128)
  assert edges.shape == (num_l, k_eff, 128)
  assert jnp.array_equal(e_idx, ref_e_idx)
  max_diff = float(jnp.max(jnp.abs(edges - ref_edges)))
  assert max_diff < 1e-6, f"Chunked RBF diverged from reference: max_diff={max_diff}"

  # Verify JIT compilation preserves exact parity
  jit_fn = eqx.filter_jit(feat)
  _, jit_edges, jit_e_idx = jit_fn(
    xyz,
    mask23,
    res_idx,
    tok_idx,
    asym_id,
    zeros,
    zeros,
    molecule_type_encoding=mol_enc,
    is_ligand=is_lig,
  )
  assert jnp.array_equal(jit_e_idx, ref_e_idx)
  assert float(jnp.max(jnp.abs(jit_edges - ref_edges))) < 1e-6


def test_features_uses_lax_map_and_no_vmap() -> None:
  """Verify ``features.py`` chunks v0 RBF via ``jax.lax.map`` with zero ``vmap`` calls."""
  feat_path = (
    Path(__file__).resolve().parents[3] / "src" / "aminx" / "families" / "caliby" / "features.py"
  )
  tree = ast.parse(feat_path.read_text(encoding="utf-8"))
  found_lax_map = False
  for node in ast.walk(tree):
    if isinstance(node, ast.Call):
      func = node.func
      if isinstance(func, ast.Attribute):
        assert func.attr not in {"vmap", "pmap", "filter_vmap", "shard_map"}
        if func.attr == "map":
          found_lax_map = True
      elif isinstance(func, ast.Name):
        assert func.id not in {"vmap", "pmap", "filter_vmap", "shard_map"}
  assert found_lax_map, "Expected jax.lax.map in CalibyTokenFeatures v0 path"


def _put_lin(sd: dict[str, np.ndarray], lin: Any, prefix: str) -> None:  # noqa: ANN401
  sd[f"{prefix}.weight"] = np.asarray(lin.weight, dtype=np.float32)
  if lin.bias is not None:
    sd[f"{prefix}.bias"] = np.asarray(lin.bias, dtype=np.float32)


def _put_ln(sd: dict[str, np.ndarray], ln: Any, prefix: str) -> None:  # noqa: ANN401
  if ln.weight is not None:
    sd[f"{prefix}.weight"] = np.asarray(ln.weight, dtype=np.float32)
  if ln.bias is not None:
    sd[f"{prefix}.bias"] = np.asarray(ln.bias, dtype=np.float32)


def _build_synthetic_potts_sd(
  *,
  parameterization: str = "factor",
  model_version: int = 1,
  key: jax.Array,
) -> dict[str, np.ndarray]:
  model = CalibyModel(
    k_neighbors=6,
    model_version=model_version,
    parameterization=parameterization,
    has_bg=(parameterization == "factor"),
    bg_dim=1,
    key=key,
  )
  sd: dict[str, np.ndarray] = {}
  base = "model.denoiser.atom_mpnn"
  _put_lin(sd, model.mpnn.features.embeddings.linear, f"{base}.token_features.embeddings.linear")
  _put_lin(sd, model.mpnn.features.edge_embedding, f"{base}.token_features.edge_embedding")
  _put_ln(sd, model.mpnn.features.norm_edges, f"{base}.token_features.norm_edges")
  _put_lin(sd, model.mpnn.W_e, f"{base}.W_e")
  if model.mpnn.W_s is not None:
    sd[f"{base}.W_s.weight"] = np.asarray(model.mpnn.W_s.weight, dtype=np.float32)
  for i, enc in enumerate(model.mpnn.encoder_layers):
    for w in ("W1", "W2", "W3", "W11", "W12", "W13"):
      _put_lin(sd, getattr(enc, w), f"{base}.encoder_layers.{i}.{w}")
    for n in ("norm1", "norm2", "norm3"):
      _put_ln(sd, getattr(enc, n), f"{base}.encoder_layers.{i}.{n}")
    _put_lin(sd, enc.dense.W_in, f"{base}.encoder_layers.{i}.dense.W_in")
    _put_lin(sd, enc.dense.W_out, f"{base}.encoder_layers.{i}.dense.W_out")
  for i, dec in enumerate(model.mpnn.decoder_layers):
    for w in ("W1", "W2", "W3"):
      _put_lin(sd, getattr(dec, w), f"{base}.decoder_layers.{i}.{w}")
    for n in ("norm1", "norm2"):
      _put_ln(sd, getattr(dec, n), f"{base}.decoder_layers.{i}.{n}")
    if dec.update_edges:
      for w in ("W11", "W12", "W13"):
        _put_lin(sd, getattr(dec, w), f"{base}.decoder_layers.{i}.{w}")
      _put_ln(sd, dec.norm3, f"{base}.decoder_layers.{i}.norm3")
    _put_lin(sd, dec.dense.W_in, f"{base}.decoder_layers.{i}.dense.W_in")
    _put_lin(sd, dec.dense.W_out, f"{base}.decoder_layers.{i}.dense.W_out")
  pbase = f"{base}.decoder_S_potts"
  if parameterization == "factor":
    assert model.potts_decoder.log_scale is not None
    sd[f"{pbase}.log_scale"] = np.asarray(model.potts_decoder.log_scale, dtype=np.float32)
    for fn in ("W_h", "W_J_left", "W_J_right", "W_h_bg", "W_J_bg"):
      lyr = getattr(model.potts_decoder, fn)
      if lyr is not None:
        _put_lin(sd, lyr, f"{pbase}.{fn}")
  else:
    for fn in ("node_Wait_i", "node_Wait_j", "edge_Wait", "node_to_h"):
      _put_lin(sd, getattr(model.potts_decoder, fn), f"{pbase}.{fn}")
    for nn in ("norm_J_i", "norm_J_j", "norm_h"):
      _put_ln(sd, getattr(model.potts_decoder, nn), f"{pbase}.{nn}")
  return sd


def _build_synthetic_packer_sd(key: jax.Array) -> dict[str, np.ndarray]:
  packer = CalibySidechainMLP(
    depth=2,
    num_encoder_layers=3,
    num_decoder_layers=3,
    model_version=1,
    update_decoder_edges=True,
    has_w_out=True,
    sigma_data=0.64,
    key=key,
  )
  sd: dict[str, np.ndarray] = {}
  base = "model.denoiser.atom_mpnn"
  _put_lin(sd, packer.mpnn.features.embeddings.linear, f"{base}.token_features.embeddings.linear")
  _put_lin(sd, packer.mpnn.features.edge_embedding, f"{base}.token_features.edge_embedding")
  _put_ln(sd, packer.mpnn.features.norm_edges, f"{base}.token_features.norm_edges")
  _put_lin(sd, packer.mpnn.W_e, f"{base}.W_e")
  assert packer.mpnn.W_s is not None
  sd[f"{base}.W_s.weight"] = np.asarray(packer.mpnn.W_s.weight, dtype=np.float32)
  assert packer.mpnn.W_out is not None
  _put_lin(sd, packer.mpnn.W_out, f"{base}.W_out")
  for i, enc in enumerate(packer.mpnn.encoder_layers):
    for w in ("W1", "W2", "W3", "W11", "W12", "W13"):
      _put_lin(sd, getattr(enc, w), f"{base}.encoder_layers.{i}.{w}")
    for n in ("norm1", "norm2", "norm3"):
      _put_ln(sd, getattr(enc, n), f"{base}.encoder_layers.{i}.{n}")
    _put_lin(sd, enc.dense.W_in, f"{base}.encoder_layers.{i}.dense.W_in")
    _put_lin(sd, enc.dense.W_out, f"{base}.encoder_layers.{i}.dense.W_out")
  for i, dec in enumerate(packer.mpnn.decoder_layers):
    for w in ("W1", "W2", "W3"):
      _put_lin(sd, getattr(dec, w), f"{base}.decoder_layers.{i}.{w}")
    for n in ("norm1", "norm2"):
      _put_ln(sd, getattr(dec, n), f"{base}.decoder_layers.{i}.{n}")
    if dec.update_edges:
      for w in ("W11", "W12", "W13"):
        _put_lin(sd, getattr(dec, w), f"{base}.decoder_layers.{i}.{w}")
      _put_ln(sd, dec.norm3, f"{base}.decoder_layers.{i}.norm3")
    _put_lin(sd, dec.dense.W_in, f"{base}.decoder_layers.{i}.dense.W_in")
    _put_lin(sd, dec.dense.W_out, f"{base}.decoder_layers.{i}.dense.W_out")

  sbase = "model.scn_diffusion_module.scn_denoiser"
  _put_lin(sd, packer.x_embedder, f"{sbase}.x_embedder")
  _put_lin(sd, packer.c_embedder, f"{sbase}.h_V_embedder")
  _put_lin(sd, packer.t_embedder.mlp_0, f"{sbase}.timestep_embedder.mlp.0")
  _put_lin(sd, packer.t_embedder.mlp_2, f"{sbase}.timestep_embedder.mlp.2")
  for i, blk in enumerate(packer.blocks):
    _put_lin(sd, blk.mlp_fc1, f"{sbase}.blocks.{i}.mlp.fc1")
    _put_lin(sd, blk.mlp_fc2, f"{sbase}.blocks.{i}.mlp.fc2")
    _put_lin(sd, blk.adaLN_modulation, f"{sbase}.blocks.{i}.adaLN_modulation.1")
  _put_lin(sd, packer.final_layer.linear, f"{sbase}.final_layer.linear")
  _put_lin(sd, packer.final_layer.adaLN_modulation, f"{sbase}.final_layer.adaLN_modulation.1")
  sd["model.scn_diffusion_module.scn_interpolant.sigma_data"] = np.asarray(0.64, dtype=np.float32)
  sd[f"{sbase}.scn_interpolant.sigma_data"] = np.asarray(0.64, dtype=np.float32)
  return sd


@pytest.mark.parametrize("parameterization", ["factor", "factorized"])
def test_potts_converter_rejects_unexpected_keys(parameterization: str) -> None:
  """Potts converter succeeds on clean dicts and raises ``ValueError`` on unexpected keys."""
  clean_sd = _build_synthetic_potts_sd(
    parameterization=parameterization,
    key=jax.random.PRNGKey(201),
  )
  # Allowlisted non-weight metadata buffers are accepted
  with_meta = {
    **clean_sd,
    "model.bb_mean": np.asarray(0.0, dtype=np.float32),
    "model.bb_std": np.asarray(9.6, dtype=np.float32),
    "model.scn_mean": np.asarray(0.0, dtype=np.float32),
    "model.scn_std": np.asarray(0.64, dtype=np.float32),
  }
  model = convert_caliby_potts_state_dict(with_meta)
  assert isinstance(model, CalibyModel)

  # Unexpected/extra keys are rejected with a clear ValueError listing them
  for extra_key, expected_norm in (
    ("model.denoiser.atom_mpnn.bogus_head.weight", "mpnn.bogus_head.weight"),
    ("model.denoiser.atom_mpnn.token_features.edge_embedding.bias", "mpnn.features.edge_embedding.bias"),
    ("model.unexpected_extra_tensor", "unexpected_extra_tensor"),
  ):
    bad_sd = {**clean_sd, extra_key: np.zeros((4,), dtype=np.float32)}
    with pytest.raises(ValueError, match=re.escape(expected_norm)):
      convert_caliby_potts_state_dict(bad_sd)


def test_packer_converter_rejects_unexpected_keys_and_inconsistent_sigma_data() -> None:
  """Packer converter succeeds on clean dicts and raises ``ValueError`` on unexpected keys."""
  clean_sd = _build_synthetic_packer_sd(jax.random.PRNGKey(202))
  with_meta = {
    **clean_sd,
    "model.bb_mean": np.asarray(0.0, dtype=np.float32),
    "model.bb_std": np.asarray(9.6, dtype=np.float32),
    "model.scn_mean": np.asarray(0.0, dtype=np.float32),
    "model.scn_std": np.asarray(0.64, dtype=np.float32),
  }
  packer = convert_caliby_packer_state_dict(with_meta)
  assert isinstance(packer, CalibySidechainMLP)
  assert packer.sigma_data == pytest.approx(0.64, abs=1e-6)

  for extra_key, expected_norm in (
    ("model.scn_diffusion_module.scn_denoiser.extra_proj.weight", "extra_proj.weight"),
    ("model.denoiser.atom_mpnn.unexpected_buf", "mpnn.unexpected_buf"),
    ("model.random_leftover_key", "random_leftover_key"),
  ):
    bad_sd = {**clean_sd, extra_key: np.zeros((3,), dtype=np.float32)}
    with pytest.raises(ValueError, match=re.escape(expected_norm)):
      convert_caliby_packer_state_dict(bad_sd)

  # Conflicting sigma_data alias must also raise ValueError
  bad_sigma = {
    **clean_sd,
    "model.scn_diffusion_module.scn_denoiser.scn_interpolant.sigma_data": np.asarray(
      1.23, dtype=np.float32
    ),
  }
  with pytest.raises(ValueError, match="Inconsistent Caliby packer sigma_data"):
    convert_caliby_packer_state_dict(bad_sigma)


def test_hyperparameters_extracted_and_persisted_in_manifest(tmp_path: Path) -> None:
  """``convert_caliby_checkpoint`` persists hyperparameters cleanly without breaking loaders."""
  raw_sd = _build_synthetic_potts_sd(parameterization="factor", key=jax.random.PRNGKey(203))
  ckpt = {
    "state_dict": raw_sd,
    "hyper_parameters": {
      "cfg": {
        "denoiser": {
          "mpnn": {"token_features": {"use_multichain_encoding": True}},
          "interpolant": {"s_min": 0.01, "s_max": 80.0, "rho": 7.0},
        }
      }
    },
  }
  hp = extract_caliby_hyperparameters(ckpt)
  assert hp == {
    "use_multichain_encoding": True,
    "s_min": 0.01,
    "s_max": 80.0,
    "rho": 7.0,
  }

  eqx_path = tmp_path / "soluble_caliby_v1.eqx"
  model, manifest = convert_caliby_checkpoint(ckpt, eqx_path, checkpoint_id="soluble_caliby_v1")
  assert isinstance(model, CalibyModel)
  assert model.mpnn.features.embeddings.use_multichain_encoding is True
  assert manifest["use_multichain_encoding"] is True
  assert manifest["s_min"] == 0.01
  assert manifest["s_max"] == 80.0
  assert manifest["rho"] == 7.0

  # Existing manifest loader (_load_caliby_eqx) loads cleanly with the extra metadata keys
  eqx_path.with_suffix(".manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
  reloaded = _load_caliby_eqx(eqx_path, "soluble_caliby_v1")
  assert isinstance(reloaded, CalibyModel)
  assert jnp.allclose(reloaded.mpnn.W_e.weight, model.mpnn.W_e.weight)


@pytest.mark.skipif(
  not _CALIBY_CKPT_DIR.is_dir(),
  reason="Local official Caliby .ckpt weights not present",
)
def test_all_8_official_checkpoints_strict_key_coverage_and_hparams() -> None:
  """Verify strict key coverage and hyperparameter extraction across all 8 official ``.ckpt``s."""
  ckpt_files = sorted(_CALIBY_CKPT_DIR.rglob("*.ckpt"))
  stems = {p.stem for p in ckpt_files}
  assert stems == set(_EXPECTED_USE_MULTICHAIN), f"Expected all 8 ckpts, found {sorted(stems)}"

  for ckpt_path in ckpt_files:
    raw = load_restricted_torch_checkpoint(ckpt_path)
    sd = normalize_caliby_state_dict(raw)
    kind, _ = infer_caliby_checkpoint_kind(sd)

    # All 4 allowlisted non-weight buffers are present; no unexpected keys exist
    assert CALIBY_ALLOWED_NON_WEIGHT_KEYS.issubset(sd.keys())

    hparams = extract_caliby_hyperparameters(raw)
    assert hparams["s_min"] == pytest.approx(0.01)
    assert hparams["s_max"] == pytest.approx(80.0)
    assert hparams["rho"] == pytest.approx(7.0)
    expected_mc = _EXPECTED_USE_MULTICHAIN[ckpt_path.stem]
    assert hparams["use_multichain_encoding"] is expected_mc

    if kind == "potts":
      model = convert_caliby_potts_state_dict(raw)
      assert model.mpnn.features.embeddings.use_multichain_encoding is expected_mc
    else:
      packer = convert_caliby_packer_state_dict(raw)
      assert packer.mpnn.features.embeddings.use_multichain_encoding is expected_mc

    # Negative control: injecting one extra unexpected key into the real ckpt state_dict fails
    tampered = {
      **raw,
      "state_dict": {
        **raw["state_dict"],
        "model.injected_unexpected_tensor": np.ones((2,), dtype=np.float32),
      },
    }
    with pytest.raises(ValueError, match="injected_unexpected_tensor"):
      if kind == "potts":
        convert_caliby_potts_state_dict(tampered)
      else:
        convert_caliby_packer_state_dict(tampered)
