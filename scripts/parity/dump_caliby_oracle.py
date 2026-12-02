"""Sealed upstream oracle dump for Caliby (ProteinDesignLab/caliby), real code and real weights.

Runs INSIDE a torch environment that can import the upstream repo (torch, lightning, omegaconf,
hydra, einops, biotite, atomworks, torchtyping); it imports no JAX and no aminx code. It loads a
released Caliby checkpoint through the upstream ``load_from_checkpoint(LitSeqDenoiser, ...)``, builds
the batch through the upstream ``get_sd_batch`` / ``initialize_sampling_masks`` (the same calls as
``caliby.api.CalibyModel.score``), and records every stage through forward hooks and PRNG shims
(``scripts/parity/oracle_shims/caliby.py``) so no upstream file is edited:

  feat        atom14 coordinates and conditioning masks the model sees (add_atom14_feats)
  tf          TokenFeatures output (edge features E, E_idx, D_neighbors)
  enc / dec   per-layer encoder (h_V, h_E) and decoder (h_V, h_ESV)
  potts       raw GraphPotts output (32 AF3 states) and the reduced (22 state) aux the sampler consumes
  score       ``SeqDenoiser.score_samples`` U and U_i for the wild type, plus compute_potts_energy for
              seeded alternative sequences
  ens         Gaussian-conformer ensemble: ``_generate_gaussian_conformers`` with injected Gaussian
              noise (``atom_mpnn_denoiser.py:571``, ``#3242``), per-conformer atom14 coordinates,
              and tied-aggregate Potts parameters
  potts_traj  Phase 1 shimmed Potts DLMC+LCP trajectory (stored tie-free ``u_init``, ``u_prop``,
              ``u_mh``, per-step ``U``, ``U_i``, ``logP_ij``, ``S`` over 20-50 steps, plus optional
              500-sweep summary ``potts_traj500``)
  potts_dist  Phase 1 un-shimmed ``N=64`` distributional reference stats (``U``, native recovery,
              LCP mean/std and per-sample arrays) on ``1ubq.pdb``
  mc          Multi-chain featurizer dump verifying ``use_multichain_encoding=False`` shifted-index
              parity (``#3124``)
  pk          Phase 2 full 50-step Euler Packer trajectory dump (``--scn-steps 50``, single injected
              ``prior_z``, intermediate ``xt_traj``, ``x1_pred_traj``, first 2 denoiser calls, and
              full Atom37 ``(L, 37, 3)`` ``encoded_xyz_packed``)

The dump is written as one uncompressed ``.npz`` plus ``<name>.manifest.json`` holding sha256 of the
dump, of the checkpoint, of the shim module, the upstream commit and porcelain status, library
versions, dtype, seed, and every injection site. Float64 mode sets the torch default dtype before the
model is built and asserts every captured floating tensor is float64.

Usage (titanix)::

  # 1) Phase 1 Potts (float64 + float32) on 1ubq.pdb
  PYTHONPATH=<pylib-with-torchtyping> <venv>/bin/python \\
    scripts/parity/dump_caliby_oracle.py --caliby-root /home/solab/repos/caliby \\
    --ckpt /home/solab/repos/caliby_weights/caliby/caliby.ckpt --pdb tests/data/1ubq.pdb \\
    --dtype float64 --potts-traj-steps 30 --potts-dist-samples 64 --out-dir <dir>

  # 2) Phase 2 50-step Euler Packer (float32) on 1ubq.pdb
  PYTHONPATH=<pylib-with-torchtyping> <venv>/bin/python \\
    scripts/parity/dump_caliby_oracle.py --caliby-root /home/solab/repos/caliby \\
    --ckpt /home/solab/repos/caliby_weights/caliby/caliby_packer_010.ckpt --pdb tests/data/1ubq.pdb \\
    --dtype float32 --scn-steps 50 --out-dir <dir>
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

os.environ.setdefault("PDB_MIRROR_PATH", "")
os.environ.setdefault("CCD_MIRROR_PATH", "")
os.environ.setdefault("MODEL_PARAMS_DIR", "model_params")

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
  sys.path.insert(0, str(_SCRIPT_DIR))

log = logging.getLogger("dump_caliby_oracle")

# Injection sites, file:line verified at upstream commit 41d31560c3c73d7980d94f40f3c852b90bfab5c0.
INJECTION_SITES = {
  "potts_init_categorical": "caliby/model/seq_denoiser/denoisers/seq_design/potts.py:856 Categorical(logits=logits_init_masked).sample()",
  "potts_step_categorical": "caliby/model/seq_denoiser/denoisers/seq_design/potts.py:742 Categorical(logits=logp).sample()",
  "potts_mh_bernoulli": "caliby/model/seq_denoiser/denoisers/seq_design/potts.py:765 torch.bernoulli(acc_ratio)",
  "potts_color_graph": "caliby/model/seq_denoiser/denoisers/seq_design/potts.py:554,571 torch.randint / Categorical.sample",
  "gaussian_conformers": "caliby/model/seq_denoiser/denoisers/atom_mpnn_denoiser.py:571 torch.randn_like(batch['coords'])",
  "scn_prior": "caliby/model/seq_denoiser/denoisers/scn_diffusion_module/edm_interpolant.py:119 torch.randn(*shape)",
  "scn_diffusion_sample_prior": "caliby/model/seq_denoiser/denoisers/scn_diffusion_module/scn_diffusion_mlp.py:111 self.scn_interpolant.sample_prior",
  "eval_training_noise": "caliby/model/seq_denoiser/denoisers/atom_mpnn_denoiser.py:132-139 (eval mode: noise = zeros)",
}


def _sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


def _git(root: Path, *args: str) -> str:
  return subprocess.run(
    ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
  ).stdout.strip()


def _np(x: Any, want_float: str) -> Any:  # noqa: ANN401
  """Detach a tensor to numpy; assert floating tensors have the requested precision."""
  import numpy as np  # noqa: PLC0415
  import torch  # noqa: PLC0415

  arr = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
  if arr.dtype.kind == "f" and str(arr.dtype) != want_float:
    if not bool(np.all((arr == 0) | (arr == 1))):
      msg = (
        f"captured float tensor is {arr.dtype}, expected {want_float}, and is not an exact 0/1 mask"
      )
      raise AssertionError(msg)
    arr = arr.astype(want_float)
  return arr


@contextlib.contextmanager
def _preserve_torch_dtype(torch_dtype: Any) -> Iterator[None]:  # noqa: ANN401
  """Prevent hardcoded ``.float()`` casts in upstream Chroma ``complexity_lcp`` under float64."""
  import torch  # noqa: PLC0415

  if torch_dtype != torch.float64:
    yield
    return
  orig_float = torch.Tensor.float
  torch.Tensor.float = lambda self: self.to(torch_dtype)  # type: ignore[method-assign]
  try:
    yield
  finally:
    torch.Tensor.float = orig_float  # type: ignore[method-assign]


def _build_potts_sampling_setup(
  batch_after: dict[str, Any],
  pd_aux: dict[str, Any],
  const: Any,  # noqa: ANN401
  potts_mod: Any,  # noqa: ANN401
  complexity_mod: Any,  # noqa: ANN401
  torch_dtype: Any,  # noqa: ANN401
) -> tuple[Any, Any, Any, Any]:
  """Build upstream-identical ``mask_sample``, ``S_init``, ``C_complexity``, and ``penalty_func``."""
  import torch  # noqa: PLC0415

  b_sz, n_tok, _ = batch_after["restype"].shape
  device = batch_after["restype"].device
  logits_init = torch.zeros(
    (b_sz, n_tok, const.AF3_ENCODING.n_tokens), device=device, dtype=torch_dtype
  )
  ban_s = const.AF3_ENCODING.encode_aa_seq({"X"})
  ban_s = ban_s + const.AF3_ENCODING.encode(const.AF3_ENCODING.non_protein_tokens)
  mask_sample_2d = (1 - batch_after["seq_cond_mask"]) * batch_after["token_pad_mask"]
  mask_sample_3d, _, s_init = potts_mod.init_sampling_masks(
    logits_init,
    mask_sample=mask_sample_2d,
    S=batch_after["restype"].argmax(dim=-1),
    ban_S=ban_s,
  )
  c_complexity = batch_after["asym_id"] - torch.min(batch_after["asym_id"]) + 1
  c_complexity = c_complexity * pd_aux["mask_i"]

  def penalty_func(s_oh: Any) -> Any:  # noqa: ANN401
    # Exact 0/1 upcast + preserve float64 through Chroma complexity.py's hardcoded .float() casts.
    with _preserve_torch_dtype(torch_dtype):
      return complexity_mod.complexity_lcp(s_oh.to(torch_dtype), c_complexity)

  return mask_sample_3d, s_init, c_complexity, penalty_func


def _dump_potts_trajectory(
  *,
  out: dict[str, Any],
  prefix: str,
  pd_aux: dict[str, Any],
  mask_sample_3d: Any,  # noqa: ANN401
  s_init_in: Any,  # noqa: ANN401
  c_complexity: Any,  # noqa: ANN401
  penalty_func: Any,  # noqa: ANN401
  potts_mod: Any,  # noqa: ANN401
  complexity_mod: Any,  # noqa: ANN401
  num_sweeps: int,
  temperature: float,
  temperature_init: float,
  annealing_fraction: float,
  seed: int,
  want: str,
  torch_dtype: Any,  # noqa: ANN401
  record_full_steps: bool,
) -> None:
  """Run shimmed upstream ``sample_potts`` (DLMC+LCP) and record trajectory + tie-free uniforms."""
  import numpy as np  # noqa: PLC0415
  import torch  # noqa: PLC0415
  from oracle_shims.caliby import injected_potts_sampling  # noqa: PLC0415

  step_u_i: list[np.ndarray] = []
  step_logp_ij: list[np.ndarray] = []
  step_s_in: list[np.ndarray] = []

  orig_dlmc = potts_mod._potts_proposal_dlmc  # noqa: SLF001

  def _recording_dlmc(
    s_cur: Any,  # noqa: ANN401
    h: Any,  # noqa: ANN401
    j: Any,  # noqa: ANN401
    edge_idx: Any,  # noqa: ANN401
    mask_i: Any,  # noqa: ANN401
    mask_ij: Any,  # noqa: ANN401
    *a: Any,  # noqa: ANN401
    **kw: Any,  # noqa: ANN401
  ) -> tuple[Any, Any]:
    if record_full_steps:
      _, u_i_raw = potts_mod._compute_potts_energy_reduced(  # noqa: SLF001
        S=s_cur, h=h, J=j, edge_idx=edge_idx, mask_i=mask_i, mask_ij=mask_ij
      )
      step_u_i.append(_np(u_i_raw[0], want))
      step_s_in.append(s_cur[0].detach().cpu().numpy().astype(np.int64))
    u_step, logp_step = orig_dlmc(s_cur, h, j, edge_idx, mask_i, mask_ij, *a, **kw)
    if record_full_steps:
      step_logp_ij.append(_np(logp_step[0], want))
    return u_step, logp_step

  potts_mod._potts_proposal_dlmc = _recording_dlmc  # noqa: SLF001
  try:
    with _preserve_torch_dtype(torch_dtype), injected_potts_sampling(seed=seed, nudge_cdf_ties=True) as cursors:
      s_final, u_final, s_traj, u_traj = potts_mod.sample_potts(
        pd_aux["h"],
        pd_aux["J"],
        pd_aux["edge_idx"],
        pd_aux["mask_i"],
        pd_aux["mask_ij"],
        S=s_init_in,
        mask_sample=mask_sample_3d,
        num_sweeps=num_sweeps,
        temperature=temperature,
        temperature_init=temperature_init,
        annealing_fraction=annealing_fraction,
        penalty_func=penalty_func,
        differentiable_penalty=True,
        rejection_step=False,
        proposal="dlmc",
        verbose=False,
        return_trajectory=True,
        thin_sweeps=1,
      )
  finally:
    potts_mod._potts_proposal_dlmc = orig_dlmc  # noqa: SLF001

  cat_uniforms = cursors["categorical"].recorded_uniforms
  u_init_rec = np.asarray(cat_uniforms[0][0], dtype=np.float64)
  u_prop_rec = np.stack([u[0] for u in cat_uniforms[1:]], axis=0).astype(np.float64)
  u_mh_rng = np.random.default_rng(seed + 1)
  u_mh_rec = u_mh_rng.uniform(1e-5, 1.0 - 1e-5, size=(num_sweeps,)).astype(np.float64)

  s_final_oh = torch.nn.functional.one_hot(s_final, pd_aux["h"].shape[-1]).to(torch_dtype)
  with _preserve_torch_dtype(torch_dtype):
    lcp_final = complexity_mod.complexity_lcp(s_final_oh, c_complexity)

  out[f"{prefix}/num_sweeps"] = np.asarray(num_sweeps, dtype=np.int64)
  out[f"{prefix}/temperature"] = np.asarray(temperature, dtype=want)
  out[f"{prefix}/temperature_init"] = np.asarray(temperature_init, dtype=want)
  out[f"{prefix}/annealing_fraction"] = np.asarray(annealing_fraction, dtype=want)
  out[f"{prefix}/u_init"] = u_init_rec
  out[f"{prefix}/u_prop"] = u_prop_rec
  out[f"{prefix}/u_mh"] = u_mh_rec
  out[f"{prefix}/S_final"] = s_final[0].detach().cpu().numpy().astype(np.int64)
  out[f"{prefix}/U_final"] = _np(u_final[0], want)
  out[f"{prefix}/lcp_final"] = _np(lcp_final[0], want)

  if record_full_steps:
    out[f"{prefix}/S_init"] = step_s_in[0]
    out[f"{prefix}/S"] = np.stack(
      [s[0].detach().cpu().numpy().astype(np.int64) for s in s_traj], axis=0
    )
    out[f"{prefix}/U"] = np.stack([_np(u[0], want) for u in u_traj], axis=0)
    out[f"{prefix}/U_i"] = np.stack(step_u_i, axis=0)
    out[f"{prefix}/logP_ij"] = np.stack(step_logp_ij, axis=0)


def _dump_potts_distributional(
  *,
  out: dict[str, Any],
  pd_aux: dict[str, Any],
  mask_sample_3d: Any,  # noqa: ANN401
  s_init_in: Any,  # noqa: ANN401
  s_wt: Any,  # noqa: ANN401
  c_complexity: Any,  # noqa: ANN401
  potts_mod: Any,  # noqa: ANN401
  complexity_mod: Any,  # noqa: ANN401
  n_samples: int,
  num_sweeps: int,
  temperature: float,
  temperature_init: float,
  annealing_fraction: float,
  seed: int,
  want: str,
  torch_dtype: Any,  # noqa: ANN401
) -> None:
  """Run un-shimmed ``N``-sample Potts DLMC+LCP to record distributional reference statistics."""
  import numpy as np  # noqa: PLC0415
  import torch  # noqa: PLC0415

  torch.manual_seed(seed + 1000)
  h_b = pd_aux["h"].expand(n_samples, -1, -1).contiguous()
  j_b = pd_aux["J"].expand(n_samples, -1, -1, -1, -1).contiguous()
  e_b = pd_aux["edge_idx"].expand(n_samples, -1, -1).contiguous()
  mi_b = pd_aux["mask_i"].expand(n_samples, -1).contiguous()
  mij_b = pd_aux["mask_ij"].expand(n_samples, -1, -1).contiguous()
  s_in_b = s_init_in.expand(n_samples, -1).contiguous()
  ms_b = mask_sample_3d.expand(n_samples, -1, -1).contiguous()
  c_b = c_complexity.expand(n_samples, -1).contiguous()

  def penalty_b(s_oh: Any) -> Any:  # noqa: ANN401
    return complexity_mod.complexity_lcp(s_oh.to(torch_dtype), c_b)

  s_dist, u_dist = potts_mod.sample_potts(
    h_b,
    j_b,
    e_b,
    mi_b,
    mij_b,
    S=s_in_b,
    mask_sample=ms_b,
    num_sweeps=num_sweeps,
    temperature=temperature,
    temperature_init=temperature_init,
    annealing_fraction=annealing_fraction,
    penalty_func=penalty_b,
    differentiable_penalty=True,
    rejection_step=False,
    proposal="dlmc",
    verbose=False,
    return_trajectory=False,
  )
  s_np = s_dist.detach().cpu().numpy().astype(np.int64)
  u_np = _np(u_dist, want)
  wt_np = s_wt[0].detach().cpu().numpy().astype(np.int64)
  mask_np = pd_aux["mask_i"][0].detach().cpu().numpy() > 0
  rec_np = np.mean((s_np[:, mask_np] == wt_np[None, mask_np]), axis=-1).astype(want)

  s_oh_b = torch.nn.functional.one_hot(s_dist, pd_aux["h"].shape[-1]).to(torch_dtype)
  lcp_np = _np(complexity_mod.complexity_lcp(s_oh_b, c_b), want)

  out["potts_dist/n_samples"] = np.asarray(n_samples, dtype=np.int64)
  out["potts_dist/num_sweeps"] = np.asarray(num_sweeps, dtype=np.int64)
  out["potts_dist/S"] = s_np
  out["potts_dist/U"] = u_np
  out["potts_dist/U_mean"] = np.asarray(float(np.mean(u_np)), dtype=want)
  out["potts_dist/U_std"] = np.asarray(
    float(np.std(u_np, ddof=1 if n_samples > 1 else 0)), dtype=want
  )
  out["potts_dist/native_recovery_per_sample"] = rec_np
  out["potts_dist/native_recovery_mean"] = np.asarray(float(np.mean(rec_np)), dtype=want)
  out["potts_dist/native_recovery_std"] = np.asarray(
    float(np.std(rec_np, ddof=1 if n_samples > 1 else 0)), dtype=want
  )
  out["potts_dist/lcp_per_sample"] = lcp_np
  out["potts_dist/lcp_mean"] = np.asarray(float(np.mean(lcp_np)), dtype=want)
  out["potts_dist/lcp_std"] = np.asarray(
    float(np.std(lcp_np, ddof=1 if n_samples > 1 else 0)), dtype=want
  )


def _dump_multichain_featurizer(
  *,
  out: dict[str, Any],
  mpnn: Any,  # noqa: ANN401
  denoiser: Any,  # noqa: ANN401
  fresh_batch_fn: Any,  # noqa: ANN401
  multichain_pdb: Path | None,
  data_cfg: Any,  # noqa: ANN401
  get_sd_batch: Any,  # noqa: ANN401
  initialize_sampling_masks: Any,  # noqa: ANN401
  add_atom14_feats_fn: Any,  # noqa: ANN401
  cast_fn: Any,  # noqa: ANN401
  want: str,
  torch_dtype: Any,  # noqa: ANN401
) -> str:
  """Capture multi-chain ``TokenFeatures`` verifying ``use_multichain_encoding=False`` (#3124)."""
  import numpy as np  # noqa: PLC0415
  import torch  # noqa: PLC0415

  if multichain_pdb is not None:
    mc_batch = cast_fn(
      initialize_sampling_masks(
        get_sd_batch([str(multichain_pdb)], data_cfg=data_cfg, device="cpu")
      )
    )
    mc_source = str(multichain_pdb)
  else:
    mc_batch = fresh_batch_fn()
    n_tok = int(mc_batch["restype"].shape[1])
    split = max(1, n_tok // 2)
    asym = torch.zeros((1, n_tok), dtype=mc_batch["asym_id"].dtype)
    asym[:, split:] = 1
    res_idx = torch.cat(
      [
        torch.arange(split, dtype=mc_batch["residue_index"].dtype),
        torch.arange(n_tok - split, dtype=mc_batch["residue_index"].dtype),
      ]
    )[None, :]
    mc_batch["asym_id"] = asym
    mc_batch["residue_index"] = res_idx
    mc_source = "synthetic_2chain_split"

  mc_batch = denoiser.build_masks(mc_batch)
  add_atom14_feats_fn(mc_batch)
  mc_batch = cast_fn(mc_batch)
  mc_batch["noise"] = torch.zeros_like(mc_batch["atom14_coords"], dtype=torch_dtype)
  with torch.no_grad():
    mc_e, mc_e_idx, mc_d = mpnn.token_features(mc_batch)

  out["mc/atom14_coords"] = _np(mc_batch["atom14_coords"][0], want)
  out["mc/atom14_cond_mask"] = _np(mc_batch["atom14_cond_mask"][0], want)
  out["mc/residue_index"] = _np(mc_batch["residue_index"][0], want)
  out["mc/asym_id"] = _np(mc_batch["asym_id"][0], want)
  out["mc/token_pad_mask"] = _np(mc_batch["token_pad_mask"][0], want)
  out["mc/E"] = _np(mc_e[0], want)
  out["mc/E_idx"] = _np(mc_e_idx[0], want)
  out["mc/D_neighbors"] = _np(mc_d[0], want)
  out["mc/use_multichain_encoding"] = np.asarray(
    bool(getattr(mpnn.token_features, "use_multichain_encoding", False))
  )
  return mc_source


def main() -> None:  # noqa: C901, PLR0915
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--caliby-root", type=Path, required=True)
  parser.add_argument("--ckpt", type=Path, required=True)
  parser.add_argument("--pdb", type=Path, required=True)
  parser.add_argument("--multichain-pdb", type=Path, default=None)
  parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
  parser.add_argument("--out-dir", type=Path, required=True)
  parser.add_argument("--seed", type=int, default=20261104)
  parser.add_argument("--noise-std", type=float, default=0.5)
  parser.add_argument("--n-conformers", type=int, default=3)
  parser.add_argument("--n-alt-seqs", type=int, default=4)
  parser.add_argument("--scn-steps", type=int, default=50)
  parser.add_argument("--potts-traj-steps", type=int, default=30)
  parser.add_argument("--potts-summary-sweeps", type=int, default=0)
  parser.add_argument("--potts-dist-samples", type=int, default=64)
  parser.add_argument("--potts-dist-sweeps", type=int, default=500)
  parser.add_argument("--potts-temperature", type=float, default=0.01)
  parser.add_argument("--potts-temperature-init", type=float, default=1.0)
  parser.add_argument("--potts-annealing-fraction", type=float, default=0.8)
  args = parser.parse_args()
  logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

  sys.path.insert(0, str(args.caliby_root))
  import numpy as np  # noqa: PLC0415
  import torch  # noqa: PLC0415
  from oracle_shims.caliby import (  # noqa: PLC0415
    enforce_single_threaded,
    injected_gaussian_conformer_noise,
    injected_packer_prior,
    shim_sha256,
  )

  enforce_single_threaded()
  want = args.dtype
  torch_dtype = torch.float64 if want == "float64" else torch.float32
  torch.set_default_dtype(torch_dtype)

  import hydra  # noqa: PLC0415
  from chroma.layers import complexity as chroma_complexity  # noqa: PLC0415
  from omegaconf import OmegaConf  # noqa: PLC0415

  import caliby.data.const as const  # noqa: PLC0415
  from caliby.checkpoint_utils import get_cfg_from_ckpt, load_from_checkpoint  # noqa: PLC0415
  from caliby.data.data import to  # noqa: PLC0415
  from caliby.eval.eval_utils.inference_dataloader import _InferenceDataset  # noqa: F401, PLC0415
  from caliby.eval.eval_utils.seq_des_utils import get_sd_batch, initialize_sampling_masks  # noqa: PLC0415
  from caliby.model.seq_denoiser.denoisers import atom_mpnn_denoiser as amd  # noqa: PLC0415
  from caliby.model.seq_denoiser.denoisers.seq_design.atom_mpnn import add_atom14_feats  # noqa: PLC0415
  from caliby.model.seq_denoiser.denoisers.seq_design import potts as potts_mod  # noqa: PLC0415
  from caliby.model.seq_denoiser.denoisers.seq_design.potts import compute_potts_energy  # noqa: PLC0415
  from caliby.model.seq_denoiser.lit_sd_model import LitSeqDenoiser  # noqa: PLC0415

  cfg, _ = get_cfg_from_ckpt(str(args.ckpt))
  task = str(cfg.model.task)
  model_version = int(cfg.model.denoiser.get("model_version", 0) or 0)
  lit = load_from_checkpoint(LitSeqDenoiser, str(args.ckpt)).eval()
  model = lit.model
  compiled = hasattr(model, "_orig_mod")
  if compiled:
    model = model._orig_mod  # noqa: SLF001
  model = model.to(torch_dtype).eval()
  data_cfg = hydra.utils.instantiate(cfg.data)
  denoiser = model.denoiser
  mpnn = denoiser.mpnn

  def cast(batch: dict[str, Any]) -> dict[str, Any]:
    return {
      key: value.to(torch_dtype)
      if isinstance(value, torch.Tensor) and value.is_floating_point()
      else value
      for key, value in batch.items()
    }

  # ---- hooks -------------------------------------------------------------------------------------
  rec: dict[str, Any] = {}
  calls: dict[str, int] = {}

  def keyed(name: str) -> str:
    calls[name] = calls.get(name, 0) + 1
    return f"{name}#{calls[name]}"

  def hook_tf(_m: Any, inp: Any, out: Any) -> None:  # noqa: ANN401
    batch = inp[0]
    rec[keyed("tf_in")] = {
      "atom14_coords": batch["atom14_coords"],
      "atom14_cond_mask": batch["atom14_cond_mask"],
    }
    rec[keyed("tf")] = {"E": out[0], "E_idx": out[1], "D_neighbors": out[2]}

  def hook_ws(_m: Any, _i: Any, out: Any) -> None:  # noqa: ANN401
    rec[keyed("W_s")] = {"h_S": out}

  def hook_we(_m: Any, _i: Any, out: Any) -> None:  # noqa: ANN401
    rec[keyed("W_e")] = {"h_E": out}

  def make_layer_hook(tag: str):  # noqa: ANN202
    def _hook(_m: Any, _i: Any, out: Any) -> None:  # noqa: ANN401
      rec[keyed(tag)] = {"h_V": out[0], "h_E": out[1]}

    return _hook

  def hook_potts(_m: Any, inp: Any, out: Any) -> None:  # noqa: ANN401
    rec[keyed("potts")] = {
      "h": out[0],
      "J": out[1],
      "edge_idx": inp[2],
      "mask_i": inp[3],
      "mask_ij": inp[4],
    }

  upcast_log: dict[str, int] = {}

  def make_upcast(name: str):  # noqa: ANN202
    def _pre(_m: Any, inp: Any) -> tuple[Any, ...]:  # noqa: ANN401
      x = inp[0]
      if x.is_floating_point() and x.dtype != torch_dtype:
        if not bool(((x == 0) | (x == 1)).all()):
          msg = f"{name}: non-one-hot {x.dtype} input into a {torch_dtype} Linear"
          raise AssertionError(msg)
        upcast_log[name] = upcast_log.get(name, 0) + 1
        x = x.to(torch_dtype)
      return (x, *inp[1:])

    return _pre

  for mod_name, mod in model.named_modules():
    if isinstance(mod, torch.nn.Linear):
      mod.register_forward_pre_hook(make_upcast(mod_name))
  mpnn.token_features.register_forward_hook(hook_tf)
  mpnn.W_s.register_forward_hook(hook_ws)
  mpnn.W_e.register_forward_hook(hook_we)
  for i, layer in enumerate(mpnn.encoder_layers):
    layer.register_forward_hook(make_layer_hook(f"enc{i}"))
  for i, layer in enumerate(mpnn.decoder_layers):
    layer.register_forward_hook(make_layer_hook(f"dec{i}"))
  if getattr(mpnn, "use_potts", False):
    mpnn.decoder_S_potts.register_forward_hook(hook_potts)
  if task == "scn_pack":
    sdm = denoiser.scn_diffusion_module

    def hook_pk(_m: Any, args_: Any, kwargs_: Any, out_: Any) -> None:  # noqa: ANN401
      rec[keyed("pk_call")] = {
        "x_scn": args_[0],
        "aatype": kwargs_["aatype"],
        "t": kwargs_["t"],
        "h_V": kwargs_["h_V"],
        "x_self_cond": kwargs_.get("x_scn_self_cond"),
        "x_out": out_[0],
      }

    sdm.scn_denoiser.register_forward_hook(hook_pk, with_kwargs=True)

  # ---- batch -------------------------------------------------------------------------------------
  def fresh_batch() -> dict[str, Any]:
    batch = get_sd_batch([str(args.pdb)], data_cfg=data_cfg, device="cpu")
    return cast(initialize_sampling_masks(batch))

  out: dict[str, Any] = {}
  gap_idx = int(const.AF3_ENCODING.token_to_idx["<G>"])
  base = fresh_batch()
  n_tok = int(base["restype"].shape[1])
  s_wt = base["restype"].argmax(-1)
  out["feat/restype_idx"] = _np(s_wt[0], want)
  out["feat/residue_index"] = _np(base["residue_index"][0], want)
  out["feat/asym_id"] = _np(base["asym_id"][0], want)
  out["feat/token_pad_mask"] = _np(base["token_pad_mask"][0], want)
  out["feat/seq_cond_mask"] = _np(base["seq_cond_mask"][0], want)
  out["feat/atom_cond_mask_atoms"] = _np(base["atom_cond_mask"][0], want)
  out["feat/coords_atoms"] = _np(base["coords"][0], want)
  out["feat/atom_to_token_map"] = _np(base["atom_to_token_map"][0], want)
  out["feat/atom_pad_mask"] = _np(base["atom_pad_mask"][0], want)

  sampling_inputs = OmegaConf.to_container(
    OmegaConf.load(args.caliby_root / "caliby/configs/seq_des/inference.yaml"), resolve=True
  )

  def take(prefix: str, key: str, store: str) -> None:
    for field, tensor in rec[key].items():
      out[f"{store}/{prefix}{field}"] = _np(tensor[0] if tensor.shape[0] == 1 else tensor, want)

  if task != "scn_pack":
    # ---- score path (caliby.api.CalibyModel.score -> SeqDenoiser.score_samples) -----------------
    calls.clear()
    rec.clear()
    scored = model.score_samples(fresh_batch(), sampling_inputs=sampling_inputs)
    aux = next(iter(scored.values()))
    out["score/U"] = np.asarray(aux["U"], dtype=want)
    out["score/U_i"] = _np(aux["U_i"], want)
    for key, name in (("tf#1", "tf"), ("W_s#1", "ws"), ("W_e#1", "we")):
      take("", key, name)
    out["feat/atom14_coords"] = _np(rec["tf_in#1"]["atom14_coords"][0], want)
    out["feat/atom14_cond_mask"] = _np(rec["tf_in#1"]["atom14_cond_mask"][0], want)
    for i in range(len(mpnn.encoder_layers)):
      take("", f"enc{i}#1", f"enc{i}")
    for i in range(len(mpnn.decoder_layers)):
      take("", f"dec{i}#1", f"dec{i}")
    p = rec["potts#1"]
    out["potts/h_full"] = _np(p["h"][0], want)
    out["potts/J_full"] = _np(p["J"][0], want)
    out["potts/edge_idx"] = _np(p["edge_idx"][0], want)
    out["potts/mask_i"] = _np(p["mask_i"][0], want)
    out["potts/mask_ij"] = _np(p["mask_ij"][0], want)

    # Reduced-space aux exactly as the sampler consumes it, and alternative-sequence energies.
    pd_aux, batch_after, _ = denoiser.compute_potts_params(fresh_batch(), dict(sampling_inputs))
    out["potts/h_red"] = _np(pd_aux["h"][0], want)
    out["potts/J_red"] = _np(pd_aux["J"][0], want)
    rng = np.random.default_rng(args.seed)
    aa_idx = np.asarray(
      const.AF3_ENCODING.encode_aa_seq(list("ARNDCQEGHILKMFPSTWYV")), dtype=np.int64
    )
    alt = aa_idx[rng.integers(0, 20, size=(args.n_alt_seqs, n_tok))]
    out["score/alt_S"] = alt
    alt_u = []
    for row in alt:
      u, _ = compute_potts_energy(
        S=torch.as_tensor(row)[None],
        h=pd_aux["h"],
        J=pd_aux["J"],
        edge_idx=pd_aux["edge_idx"],
        mask_i=pd_aux["mask_i"],
        mask_ij=pd_aux["mask_ij"],
      )
      alt_u.append(float(u[0]))
    out["score/alt_U"] = np.asarray(alt_u, dtype=want)

    # ---- Gaussian-conformer ensemble with injected noise (#3242) --------------------------------
    calls.clear()
    rec.clear()
    ens_batch = fresh_batch()
    conf_rng = np.random.default_rng(args.seed + 42)
    coords_shape = tuple(ens_batch["coords"].shape)
    conf_noise = conf_rng.standard_normal((args.n_conformers * coords_shape[0], *coords_shape[1:]))
    with injected_gaussian_conformer_noise(conf_noise):
      amd._generate_gaussian_conformers(  # noqa: SLF001
        batch=ens_batch, noise_std=args.noise_std, n_gaussian_conformers=args.n_conformers
      )
    sampling_ens = dict(sampling_inputs)
    sampling_ens["batch_size"] = args.n_conformers
    pd_ens, _, _ = denoiser.compute_potts_params(ens_batch, sampling_ens)
    out["ens/conformer_noise"] = np.asarray(conf_noise, dtype=want)
    out["ens/atom14_coords"] = _np(rec["tf_in#1"]["atom14_coords"], want)
    out["ens/atom14_cond_mask"] = _np(rec["tf_in#1"]["atom14_cond_mask"], want)
    out["ens/h"] = _np(pd_ens["h"][0], want)
    out["ens/J"] = _np(pd_ens["J"][0], want)
    out["ens/edge_idx"] = _np(pd_ens["edge_idx"][0], want)
    out["ens/mask_i"] = _np(pd_ens["mask_i"][0], want)
    out["ens/mask_ij"] = _np(pd_ens["mask_ij"][0], want)
    u_ens, _ = compute_potts_energy(
      S=s_wt.cpu(),
      h=pd_ens["h"],
      J=pd_ens["J"],
      edge_idx=pd_ens["edge_idx"],
      mask_i=pd_ens["mask_i"],
      mask_ij=pd_ens["mask_ij"],
    )
    out["ens/U"] = np.asarray(float(u_ens[0]), dtype=want)

    # ---- Phase 1: Potts DLMC+LCP trajectory + optional 500-sweep summary -----------------------
    mask_sample_3d, s_init_in, c_complexity, penalty_func = _build_potts_sampling_setup(
      batch_after, pd_aux, const, potts_mod, chroma_complexity, torch_dtype
    )
    _dump_potts_trajectory(
      out=out,
      prefix="potts_traj",
      pd_aux=pd_aux,
      mask_sample_3d=mask_sample_3d,
      s_init_in=s_init_in,
      c_complexity=c_complexity,
      penalty_func=penalty_func,
      potts_mod=potts_mod,
      complexity_mod=chroma_complexity,
      num_sweeps=args.potts_traj_steps,
      temperature=args.potts_temperature,
      temperature_init=args.potts_temperature_init,
      annealing_fraction=args.potts_annealing_fraction,
      seed=args.seed + 100,
      want=want,
      torch_dtype=torch_dtype,
      record_full_steps=True,
    )
    if args.potts_summary_sweeps > 0:
      _dump_potts_trajectory(
        out=out,
        prefix="potts_traj500",
        pd_aux=pd_aux,
        mask_sample_3d=mask_sample_3d,
        s_init_in=s_init_in,
        c_complexity=c_complexity,
        penalty_func=penalty_func,
        potts_mod=potts_mod,
        complexity_mod=chroma_complexity,
        num_sweeps=args.potts_summary_sweeps,
        temperature=args.potts_temperature,
        temperature_init=args.potts_temperature_init,
        annealing_fraction=args.potts_annealing_fraction,
        seed=args.seed + 500,
        want=want,
        torch_dtype=torch_dtype,
        record_full_steps=False,
      )

    # ---- Phase 1: un-shimmed N=64 distributional reference stats -------------------------------
    if args.potts_dist_samples > 0:
      _dump_potts_distributional(
        out=out,
        pd_aux=pd_aux,
        mask_sample_3d=mask_sample_3d,
        s_init_in=s_init_in,
        s_wt=s_wt,
        c_complexity=c_complexity,
        potts_mod=potts_mod,
        complexity_mod=chroma_complexity,
        n_samples=args.potts_dist_samples,
        num_sweeps=args.potts_dist_sweeps,
        temperature=args.potts_temperature,
        temperature_init=args.potts_temperature_init,
        annealing_fraction=args.potts_annealing_fraction,
        seed=args.seed,
        want=want,
        torch_dtype=torch_dtype,
      )
  else:
    # ---- Phase 2: full 50-step Euler Packer trajectory + Atom37 encoded_xyz_packed --------------
    calls.clear()
    rec.clear()
    step_scale = float(sampling_inputs["scn_packing_cfg"]["step_scale"])
    pk_inputs = dict(sampling_inputs)
    pk_inputs["scn_packing_cfg"] = {"num_steps": args.scn_steps, "step_scale": step_scale}
    batch = fresh_batch()
    # run_sidechain_packing (seq_des_utils.py:343): pack with the full sequence conditioned.
    batch["seq_cond_mask"] = batch["token_resolved_mask"].clone()

    prior_rng = np.random.default_rng(args.seed)
    prior_z = prior_rng.standard_normal((1, n_tok, len(const.AF2_SCN_IDXS), 3))

    xt_traj: list[np.ndarray] = []
    x1_pred_traj: list[np.ndarray] = []
    orig_euler_step = sdm.scn_interpolant.euler_step

    def _recording_euler_step(
      f: Any,  # noqa: ANN401
      xt: Any,  # noqa: ANN401
      t: Any,  # noqa: ANN401
      t_next: Any,  # noqa: ANN401
      step_scale: float,
    ) -> tuple[Any, dict[str, Any]]:
      if not xt_traj:
        xt_traj.append(_np(xt[0], want))
      xt_next, aux_step = orig_euler_step(f, xt, t=t, t_next=t_next, step_scale=step_scale)
      xt_traj.append(_np(xt_next[0], want))
      x1_pred_traj.append(_np(aux_step["x1_pred"][0], want))
      return xt_next, aux_step

    sdm.scn_interpolant.euler_step = _recording_euler_step
    try:
      with injected_packer_prior(sdm.scn_interpolant, prior_z) as prior_rec:
        _, aux_preds = denoiser(batch, is_sampling=True, sampling_inputs=pk_inputs)
    finally:
      sdm.scn_interpolant.euler_step = orig_euler_step

    scn_aux = aux_preds["scn_diffusion_aux"]
    out["pk/prior_z"] = np.asarray(prior_z[0], dtype=want)
    out["pk/prior_x0"] = np.asarray(prior_rec["x0"][0], dtype=want)
    out["pk/num_steps"] = np.asarray(args.scn_steps, dtype=np.int64)
    out["pk/step_scale"] = np.asarray(step_scale, dtype=want)
    out["pk/xt_traj"] = np.stack(xt_traj, axis=0)
    out["pk/x1_pred_traj"] = np.stack(x1_pred_traj, axis=0)
    out["pk/encoded_xyz_packed"] = _np(scn_aux["encoded_xyz_packed"][0], want)
    out["pk/encoded_mask_packed"] = _np(scn_aux["encoded_mask_packed"][0], want)
    out["pk/encoded_xyz_input"] = _np(batch["encoded_xyz"][0], want)
    out["pk/encoded_standard_atom_mask"] = _np(batch["encoded_standard_atom_mask"][0], want)
    out["feat/atom14_coords"] = _np(rec["tf_in#1"]["atom14_coords"][0], want)
    out["feat/atom14_cond_mask"] = _np(rec["tf_in#1"]["atom14_cond_mask"][0], want)
    take("", "tf#1", "tf")
    for i in range(len(mpnn.encoder_layers)):
      take("", f"enc{i}#1", f"enc{i}")
    for i in range(len(mpnn.decoder_layers)):
      take("", f"dec{i}#1", f"dec{i}")
    for call in range(1, min(args.scn_steps, 2) + 1):
      for field, tensor in rec[f"pk_call#{call}"].items():
        if tensor is not None:
          out[f"pk/call{call}_{field}"] = _np(tensor[0], want)
    out["pk/sigma_data"] = np.asarray(float(sdm.scn_interpolant.sigma_data), dtype=want)
    for name in ("s_min", "s_max", "rho"):
      out[f"pk/{name}"] = np.asarray(float(getattr(sdm.scn_interpolant, name)), dtype=want)

  # ---- Multi-chain featurizer dump verifying use_multichain_encoding=False (#3124) --------------
  mc_source = _dump_multichain_featurizer(
    out=out,
    mpnn=mpnn,
    denoiser=denoiser,
    fresh_batch_fn=fresh_batch,
    multichain_pdb=args.multichain_pdb,
    data_cfg=data_cfg,
    get_sd_batch=get_sd_batch,
    initialize_sampling_masks=initialize_sampling_masks,
    add_atom14_feats_fn=add_atom14_feats,
    cast_fn=cast,
    want=want,
    torch_dtype=torch_dtype,
  )

  # ---- seal --------------------------------------------------------------------------------------
  args.out_dir.mkdir(parents=True, exist_ok=True)
  stem = f"{args.ckpt.stem}_{Path(args.pdb).stem}_{want}"
  dump = args.out_dir / f"{stem}.npz"
  np.savez(dump, **out)
  import biotite  # noqa: PLC0415

  manifest = {
    "dump": dump.name,
    "dump_sha256": _sha256(dump),
    "checkpoint": str(args.ckpt),
    "checkpoint_sha256": _sha256(args.ckpt),
    "shim_sha256": shim_sha256(),
    "task": task,
    "model_version": model_version,
    "dtype": want,
    "seed": args.seed,
    "noise_std": args.noise_std,
    "n_conformers": args.n_conformers,
    "scn_steps": args.scn_steps,
    "potts_traj_steps": args.potts_traj_steps,
    "potts_summary_sweeps": args.potts_summary_sweeps,
    "potts_dist_samples": args.potts_dist_samples,
    "potts_dist_sweeps": args.potts_dist_sweeps,
    "multichain_source": mc_source,
    "torch_compile_unwrapped": compiled,
    "pdb": str(args.pdb),
    "pdb_sha256": _sha256(args.pdb),
    "gap_token_idx": gap_idx,
    "n_tokens": n_tok,
    "injection_sites": INJECTION_SITES,
    "dtype_intervention": "Linear forward_pre_hooks upcast exact 0/1 float32 one-hot inputs (atom_mpnn.py:105-107, :331); float64 complexity_lcp and sample_potts calls keep torch.Tensor.float at float64 against Chroma/Caliby hardcoded .float() casts (complexity.py:45,60,68,180; potts.py:903,922); any other float32 input aborts the run",
    "upcast_log": upcast_log,
    "upstream_commit": _git(args.caliby_root, "rev-parse", "HEAD"),
    "upstream_porcelain": _git(args.caliby_root, "status", "--porcelain"),
    "torch": torch.__version__,
    "numpy": np.__version__,
    "biotite": biotite.__version__,
    "atomworks_note": "venv atomworks is 2.2.1; upstream pins the atomworks-caliby fork (featurization provenance caveat)",
    "keys": sorted(out),
  }
  (args.out_dir / f"{stem}.manifest.json").write_text(
    json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
  )
  log.info("wrote %s sha256=%s keys=%d", dump, manifest["dump_sha256"], len(out))
  del to


if __name__ == "__main__":
  main()
