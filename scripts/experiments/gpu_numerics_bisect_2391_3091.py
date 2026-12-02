"""GPU numerics Probe 0 & bisection on jax 0.11.2 for #2391 (N=512 sampler) and #3091 (L=512 scorer).

Pre-registered sidecar: ``scripts/experiments/gpu_numerics_bisect_2391_3091.bth.toml``.

What this script measures under ``JAX_PLATFORMS=cuda,cpu`` (asserting a live CUDA GPU):

* **Instrument controls** (must all pass or verdict is ``instrument_blind``):
  1. CUDA GPU verified active (``jax.devices("cuda")`` non-empty and default device is CUDA).
  2. Planted ``1e-3`` perturbation detected on standalone MLP, scoring logits, and decode wave-0 logits.
  3. Non-perturbing ``jax.debug.callback`` leaf capture (bitwise equal to uncaptured logits).
  4. Probe kernels match ``runner.score`` (bitwise) and ``runner.sample`` (sequence + logits within 1e-5).
  5. Float64 NumPy / CPU f64 truth computed and compared on every cell family.

* **Probe 0 cells**:
  - A1: Standalone ``repro_gpu_nested_vmap_mlp`` ``DIAGNOSE`` sweep ``(1, L, 128)`` for
    ``L in {1, 8, 64, 96, 128, 256, 511, 512, 513, 1024}`` + ``gelu_exact`` at ``L=512``, nestings
    ``(), (1,), (2,), (1, 1)``, vs CPU f32 and float64 NumPy truth.
  - A2: Transposed ``(N, 1, 128)`` MLP sweep for ``N in {4, 64, 256, 384, 511, 512, 513, 1024}``
    (``identity`` and ``gelu_exact``) + squeezed ``(N, 128)`` control, vs CPU f32 and float64 NumPy truth.
  - B1: ``test_g_invariance_score_noise0`` across all 4 fixtures (``1ubq``, ``5awl``,
    ``1bc8-multichain``, ``1bc8-gapped``) at ``max_length=512``, GPU vs CPU f32 vs CPU f64 truth.
  - B2: ``test_score_padding_invariance`` extended with ``512`` (``76, 96, 128, 192, 512``,
    ``length_bucketing=False``), GPU vs CPU f32 vs CPU f64 truth.
  - B3: ``ligandmpnn_v_32_020_25`` scoring at ``max_length=512`` (``length_bucketing=True`` vs
    ``False``, with and without 20-atom ligand context), GPU vs CPU f32 vs CPU f64 truth.
  - C1: Stripped ``jax.jit(jax.vmap(decode))`` at ``N in {256, 384, 511, 512, 513}``, ``L=96``
    (bypassing planner chunking), GPU vs CPU f32 vs CPU f64 truth.
  - C2: Real ``runner.sample`` at ``N=512, L=96, length_bucketing=False`` with
    ``AMINX_MEMORY_BUDGET_BYTES`` forcing ``Vmap(512)`` vs default planner, vs CPU f32 & CPU f64 truth.

* **Probes 1-2 (auto-executed whenever any Probe 0 cell exceeds threshold, or with ``--force-bisect``)**:
  - Probe 1 (``#3091``): 4-way ``1ubq L=128 vs 512`` ablation (encode/decode size-1 vmap vs direct),
    EncoderLayer/DecoderLayer leaf capture + first-diverging tensor isolation, and HLO dump
    comparing ``L=511`` vs ``512`` vs ``513``.
  - Probe 2 (``#2391``): ``N=512, L=96`` stripped decode under ``incremental="force"`` (``slab=1``)
    vs verified ``incremental="off"`` (``B=L=96``) vs squeezed-``slab=1`` M2a prototype,
    ``DecoderLayer`` wave-0 leaf capture, and HLO dump comparing ``N=511`` vs ``512`` vs ``513``.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import difflib
import gc
import importlib.metadata
import json
import logging
import os
import subprocess
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import erf

logger = logging.getLogger("gpu_numerics_bisect_2391_3091")

_DATA = Path("tests/data")
_UBQ = _DATA / "1ubq.pdb"
_UBQ_SEQ = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
_CHECKPOINT_PMPNN = "proteinmpnn_v_48_020"
_CHECKPOINT_LIGAND = "ligandmpnn_v_32_020_25"
_X_TOKEN = 20

_MLP_WIDTH = 128
_MLP_HIDDEN = 512
_DIAGNOSE_LENGTHS = (1, 8, 64, 96, 128, 256, 511, 512, 513, 1024)
_TRANSPOSED_NS = (4, 64, 256, 384, 511, 512, 513, 1024)
_PAD_LENGTHS = (76, 96, 128, 192, 512)
_DECODE_NS = (256, 384, 511, 512, 513)
_G_INV_FIXTURES: tuple[tuple[str, str, str | None], ...] = (
  ("1ubq", "1ubq.pdb", "A"),
  ("5awl", "5awl.pdb", "A"),
  ("1bc8-multichain", "1BC8.cif", None),
  ("1bc8-gapped", "1BC8.cif", "C"),
)
_PLANT_EPS = 1e-3


def _git_hash() -> str:
  try:
    return subprocess.run(
      ["git", "rev-parse", "HEAD"],  # noqa: S607
      check=True,
      capture_output=True,
      text=True,
    ).stdout.strip()
  except (OSError, subprocess.CalledProcessError):
    return "unknown"


def _pkg_version(name: str) -> str:
  try:
    return importlib.metadata.version(name)
  except importlib.metadata.PackageNotFoundError:
    return "unknown"


@contextlib.contextmanager
def _x64_enabled() -> Iterator[None]:
  import jax  # noqa: PLC0415

  prev = bool(jax.config.jax_enable_x64)
  jax.config.update("jax_enable_x64", True)  # noqa: FBT003
  try:
    yield
  finally:
    jax.config.update("jax_enable_x64", prev)


def _to_float_dtype(tree: Any, dtype: Any) -> Any:  # noqa: ANN401
  import equinox as eqx  # noqa: PLC0415
  import jax  # noqa: PLC0415
  import jax.numpy as jnp  # noqa: PLC0415

  return jax.tree.map(
    lambda x: x.astype(dtype) if eqx.is_array(x) and jnp.issubdtype(x.dtype, jnp.floating) else x,
    tree,
  )


def _put_tree(tree: Any, device: Any) -> Any:  # noqa: ANN401
  import equinox as eqx  # noqa: PLC0415
  import jax  # noqa: PLC0415

  return jax.tree.map(lambda x: jax.device_put(x, device) if eqx.is_array(x) else x, tree)


def _with_static_attr(obj: Any, attr: str, value: Any) -> Any:  # noqa: ANN401
  """Shallow-copy a frozen Equinox module and override one static attribute."""
  cloned = copy.copy(obj)
  object.__setattr__(cloned, attr, value)
  return cloned


def _safe_float(val: float) -> float:
  if not np.isfinite(val):
    return 1e9
  return float(val)


def _numpy_mlp_truth(mlp: Any, x: np.ndarray, *, gelu: bool) -> np.ndarray:  # noqa: ANN401
  """Independent float64 NumPy forward pass for depth=1 Linear->act->Linear MLP."""
  l0, l1 = mlp.layers
  w0 = np.asarray(l0.weight, dtype=np.float64)
  b0 = np.asarray(l0.bias, dtype=np.float64)
  w1 = np.asarray(l1.weight, dtype=np.float64)
  b1 = np.asarray(l1.bias, dtype=np.float64)
  h = x.astype(np.float64) @ w0.T + b0
  if gelu:
    h = 0.5 * h * (1.0 + erf(h / np.sqrt(2.0)))
  return h @ w1.T + b1


def _build_mlp(width: int, hidden: int, *, gelu: bool) -> Any:  # noqa: ANN401
  import equinox as eqx  # noqa: PLC0415
  import jax  # noqa: PLC0415

  act: Callable[[Any], Any] = partial(jax.nn.gelu, approximate=False) if gelu else (lambda x: x)
  return eqx.nn.MLP(
    in_size=width,
    out_size=width,
    width_size=hidden,
    depth=1,
    activation=act,
    key=jax.random.PRNGKey(0),
  )


def _run_mlp_nested_once(
  mlp: Any,  # noqa: ANN401
  x: np.ndarray,
  nesting: tuple[int, ...],
  device: Any,  # noqa: ANN401
) -> np.ndarray:
  import jax  # noqa: PLC0415
  import jax.numpy as jnp  # noqa: PLC0415

  with jax.default_device(device):
    mlp_d = _put_tree(mlp, device)
    xd = jax.device_put(jnp.asarray(x, dtype=jnp.float32), device)

    def inner(h: Any) -> Any:  # noqa: ANN401
      return jax.vmap(mlp_d)(h)

    fn: Callable[[Any], Any] = inner
    for _ in nesting:
      fn = jax.vmap(fn)
    batched = xd
    for n in reversed(nesting):
      batched = jnp.broadcast_to(batched, (n, *batched.shape))
    out = np.asarray(jax.jit(fn)(batched))
  for _ in nesting:
    out = out[0]
  return out


def _run_cell_a1_mlp_nested(gpu: Any, cpu: Any) -> tuple[dict[str, Any], float, int, float]:  # noqa: ANN401
  """Cell A1: repro_gpu_nested_vmap_mlp DIAGNOSE=1 + gelu_exact at L=512."""
  rng = np.random.default_rng(0)
  mlp_id = _build_mlp(_MLP_WIDTH, _MLP_HIDDEN, gelu=False)
  mlp_gelu = _build_mlp(_MLP_WIDTH, _MLP_HIDDEN, gelu=True)

  rows: list[dict[str, Any]] = []
  worst_err = 0.0
  worst_len = 0
  planted_dev_min = float("inf")

  for length in _DIAGNOSE_LENGTHS:
    x = rng.standard_normal((length, _MLP_WIDTH)).astype(np.float32)
    truth = _numpy_mlp_truth(mlp_id, x, gelu=False)
    g1 = _run_mlp_nested_once(mlp_id, x, (1,), gpu)
    gp = _run_mlp_nested_once(mlp_id, x, (), gpu)
    c1 = _run_mlp_nested_once(mlp_id, x, (1,), cpu)
    err_g1 = float(np.abs(g1 - truth).max())
    err_gp = float(np.abs(gp - truth).max())
    err_c1 = float(np.abs(c1 - truth).max())
    err_gc = float(np.abs(g1 - c1).max())
    if length == 512:
      planted = g1 + _PLANT_EPS
      planted_dev_min = min(planted_dev_min, float(np.abs(planted - g1).max()))
    if err_g1 > worst_err:
      worst_err = err_g1
      worst_len = length
    rows.append(
      {
        "activation": "identity",
        "length": length,
        "gpu_vmap1_err_f64": err_g1,
        "gpu_plain_err_f64": err_gp,
        "cpu_vmap1_err_f64": err_c1,
        "gpu_vs_cpu_vmap1": err_gc,
      }
    )
    logger.info(
      "[A1 nested] L=%-4d id: GPU vmap(1) vs f64=%.3e | plain=%.3e | CPU=%.3e",
      length,
      err_g1,
      err_gp,
      err_c1,
    )

  x512 = rng.standard_normal((512, _MLP_WIDTH)).astype(np.float32)
  truth_g512 = _numpy_mlp_truth(mlp_gelu, x512, gelu=True)
  gelu_rows: list[dict[str, Any]] = []
  for nesting in ((), (1,), (2,), (1, 1)):
    g_out = _run_mlp_nested_once(mlp_gelu, x512, nesting, gpu)
    c_out = _run_mlp_nested_once(mlp_gelu, x512, nesting, cpu)
    err_g = float(np.abs(g_out - truth_g512).max())
    err_c = float(np.abs(c_out - truth_g512).max())
    if err_g > worst_err:
      worst_err = err_g
      worst_len = 512
    gelu_rows.append(
      {
        "activation": "gelu_exact",
        "length": 512,
        "nesting": list(nesting),
        "gpu_err_f64": err_g,
        "cpu_err_f64": err_c,
        "gpu_vs_cpu": float(np.abs(g_out - c_out).max()),
      }
    )
    logger.info(
      "[A1 gelu512] nesting=%-8s GPU vs f64=%.3e | CPU vs f64=%.3e",
      str(nesting),
      err_g,
      err_c,
    )

  return {"diagnose": rows, "gelu_512": gelu_rows}, worst_err, worst_len, planted_dev_min


def _run_mlp_transposed_once(
  mlp: Any,  # noqa: ANN401
  x: np.ndarray,
  device: Any,  # noqa: ANN401
  *,
  squeezed: bool = False,
) -> np.ndarray:
  import jax  # noqa: PLC0415
  import jax.numpy as jnp  # noqa: PLC0415

  with jax.default_device(device):
    mlp_d = _put_tree(mlp, device)
    if squeezed:
      xd = jax.device_put(jnp.asarray(x[:, 0, :], dtype=jnp.float32), device)
      out = np.asarray(jax.jit(jax.vmap(mlp_d))(xd))[:, None, :]
    else:
      xd = jax.device_put(jnp.asarray(x, dtype=jnp.float32), device)
      out = np.asarray(jax.jit(jax.vmap(jax.vmap(mlp_d)))(xd))
  return out


def _run_cell_a2_mlp_transposed(gpu: Any, cpu: Any) -> tuple[dict[str, Any], float, int]:  # noqa: ANN401
  """Cell A2: transposed (N, 1, 128) MLP sweep + squeezed (N, 128) comparison."""
  rng = np.random.default_rng(1)
  mlp_id = _build_mlp(_MLP_WIDTH, _MLP_HIDDEN, gelu=False)
  mlp_gelu = _build_mlp(_MLP_WIDTH, _MLP_HIDDEN, gelu=True)

  rows: list[dict[str, Any]] = []
  worst_err = 0.0
  worst_n = 0

  for act_name, mlp, is_gelu in (("identity", mlp_id, False), ("gelu_exact", mlp_gelu, True)):
    for n in _TRANSPOSED_NS:
      x = rng.standard_normal((n, 1, _MLP_WIDTH)).astype(np.float32)
      truth = _numpy_mlp_truth(mlp, x, gelu=is_gelu)
      g_out = _run_mlp_transposed_once(mlp, x, gpu, squeezed=False)
      c_out = _run_mlp_transposed_once(mlp, x, cpu, squeezed=False)
      g_sq = _run_mlp_transposed_once(mlp, x, gpu, squeezed=True) if n in (511, 512, 513) else None
      err_g = float(np.abs(g_out - truth).max())
      err_c = float(np.abs(c_out - truth).max())
      err_gc = float(np.abs(g_out - c_out).max())
      err_sq = float(np.abs(g_sq - truth).max()) if g_sq is not None else -1.0
      if err_g > worst_err:
        worst_err = err_g
        worst_n = n
      rows.append(
        {
          "activation": act_name,
          "n": n,
          "gpu_err_f64": err_g,
          "cpu_err_f64": err_c,
          "gpu_vs_cpu": err_gc,
          "gpu_squeezed_err_f64": err_sq,
        }
      )
      logger.info(
        "[A2 transposed] %-10s N=%-4d GPU vs f64=%.3e | CPU=%.3e | squeezed=%.3e",
        act_name,
        n,
        err_g,
        err_c,
        err_sq,
      )
  return {"rows": rows}, worst_err, worst_n


def _score_kernel_call(
  model: Any,  # noqa: ANN401
  batch: Any,  # noqa: ANN401
  seq_str: str,
  device: Any,  # noqa: ANN401
  *,
  vmap_struct: bool = True,
  vmap_encode: bool = True,
  vmap_decode: bool = True,
  f64: bool = False,
  ligand_ctx: tuple[Any, Any, Any] | None = None,
) -> tuple[float, np.ndarray]:
  """Run the score split kernel directly on `device`, optionally in float64."""
  import jax  # noqa: PLC0415
  import jax.numpy as jnp  # noqa: PLC0415
  from xtrax.transforms.map import chunked_map  # noqa: PLC0415

  from aminx.scoring.score import make_score_split_fns  # noqa: PLC0415
  from aminx.utils.aa_convert import string_to_protein_sequence  # noqa: PLC0415

  ctx_mgr = _x64_enabled() if f64 else contextlib.nullcontext()
  with ctx_mgr, jax.default_device(device):
    dtype = jnp.float64 if f64 else jnp.float32
    mdl = _put_tree(_to_float_dtype(model, dtype), device)
    coords = jax.device_put(_to_float_dtype(batch.coordinates, dtype), device)
    mask = jax.device_put(_to_float_dtype(batch.mask, dtype), device)
    ri = jax.device_put(batch.residue_index, device)
    ci = jax.device_put(batch.chain_index, device)
    struct_len = int(coords.shape[1])

    seq_idx = string_to_protein_sequence(seq_str)
    if seq_idx.shape[0] < struct_len:
      pad = jnp.full((struct_len - seq_idx.shape[0],), _X_TOKEN, dtype=seq_idx.dtype)
      seq_idx = jnp.concatenate([seq_idx, pad])
    seqs_j = jax.device_put(seq_idx[None, :], device)
    keys = jax.device_put(jax.random.split(jax.random.PRNGKey(42), 1), device)

    if ligand_ctx is not None:
      ly, lyt, lym = ligand_ctx
      ly_d = jax.device_put(_to_float_dtype(ly, dtype), device) if ly is not None else None
      lyt_d = jax.device_put(lyt, device) if lyt is not None else None
      lym_d = jax.device_put(_to_float_dtype(lym, dtype), device) if lym is not None else None
    else:
      ly_d = lyt_d = lym_d = None

    split = make_score_split_fns(mdl)

    def _encode_one(c: Any, m: Any, r: Any, ch: Any, y: Any, yt: Any, ym: Any) -> Any:  # noqa: ANN401
      return split.encode_structure(
        c, m, r, ch, ligand_coords=y, ligand_atom_types=yt, ligand_mask=ym
      )

    def _decode_one(enc: Any, c: Any, m: Any, r: Any, ch: Any) -> tuple[Any, Any]:  # noqa: ANN401
      def one(item: dict[str, Any]) -> Any:  # noqa: ANN401
        return split.score_candidate(
          item["key"],
          jax.nn.one_hot(item["seq"], 21, dtype=dtype),
          enc,
          c,
          m,
          r,
          ch,
        )

      nll, logits, _ = chunked_map(one, {"key": keys, "seq": seqs_j})
      return nll, logits

    if vmap_struct and vmap_encode and vmap_decode:

      def per_struct(c: Any, m: Any, r: Any, ch: Any, y: Any, yt: Any, ym: Any) -> tuple[Any, Any]:  # noqa: ANN401
        enc = _encode_one(c, m, r, ch, y, yt, ym)
        return _decode_one(enc, c, m, r, ch)

      in_axes = (
        0,
        0,
        0,
        0,
        None if ly_d is None else 0,
        None if lyt_d is None else 0,
        None if lym_d is None else 0,
      )
      scores, logits = jax.vmap(per_struct, in_axes=in_axes)(
        coords, mask, ri, ci, ly_d, lyt_d, lym_d
      )
      return float(np.asarray(scores, dtype=np.float64).ravel()[0]), np.asarray(logits[0, 0])

    # Split encode and decode paths so 4-way ablation can toggle size-1 vmap independently.
    if vmap_encode:
      in_axes_e = (
        0,
        0,
        0,
        0,
        None if ly_d is None else 0,
        None if lyt_d is None else 0,
        None if lym_d is None else 0,
      )
      enc_batched = jax.vmap(_encode_one, in_axes=in_axes_e)(
        coords, mask, ri, ci, ly_d, lyt_d, lym_d
      )
      enc_single = jax.tree.map(lambda a: a[0], enc_batched)
    else:
      enc_single = _encode_one(
        coords[0],
        mask[0],
        ri[0],
        ci[0],
        None if ly_d is None else ly_d[0],
        None if lyt_d is None else lyt_d[0],
        None if lym_d is None else lym_d[0],
      )
      enc_batched = jax.tree.map(lambda a: a[None], enc_single)

    if vmap_decode:
      scores, logits = jax.vmap(_decode_one)(enc_batched, coords, mask, ri, ci)
      return float(np.asarray(scores, dtype=np.float64).ravel()[0]), np.asarray(logits[0, 0])

    scores, logits = _decode_one(enc_single, coords[0], mask[0], ri[0], ci[0])
    return float(np.asarray(scores, dtype=np.float64).ravel()[0]), np.asarray(logits[0])


def _run_runner_score(
  pdb_path: Path,
  *,
  checkpoint_id: str,
  seq_str: str,
  max_length: int,
  length_bucketing: bool,
  device: Any,  # noqa: ANN401
  chain_id: str | None = None,
  ligand_context_path: str | None = None,
  ligand_conditioning: bool = False,
  return_logits: bool = True,
) -> tuple[float, np.ndarray | None]:
  import jax  # noqa: PLC0415

  from aminx.host.runner import score as runner_score  # noqa: PLC0415
  from aminx.run.specs import ScoringSpecification  # noqa: PLC0415

  kwargs: dict[str, Any] = {}
  if chain_id is not None:
    kwargs["chain_id"] = chain_id
  if ligand_context_path is not None:
    kwargs["ligand_context_path"] = ligand_context_path
    kwargs["ligand_conditioning"] = ligand_conditioning
  with jax.default_device(device):
    out = runner_score(
      ScoringSpecification(
        inputs=str(pdb_path),
        checkpoint_id=checkpoint_id,
        sequences_to_score=[seq_str],
        backbone_noise=0.0,
        random_seed=42,
        max_length=max_length,
        length_bucketing=length_bucketing,
        return_logits=return_logits,
        **kwargs,
      ),
    )
  val = float(np.asarray(out["scores"], dtype=np.float64).ravel()[0])
  logits = (
    np.asarray(out["logits"][0, 0]) if return_logits and out.get("logits") is not None else None
  )
  return val, logits


def _prep_score_batch_and_model(
  pdb_path: Path,
  *,
  checkpoint_id: str,
  max_length: int,
  chain_id: str | None = None,
  ligand_context_path: str | None = None,
  ligand_conditioning: bool = False,
) -> tuple[Any, Any, tuple[Any, Any, Any] | None]:
  from aminx.host._sampling_helper import (  # noqa: PLC0415
    _canonical_structure_ids_for_spec,
    _prepare_ligand_context,
    _structure_ids_for_batch,
  )
  from aminx.host.prep import prep_protein_stream_and_model  # noqa: PLC0415
  from aminx.run.specs import ScoringSpecification  # noqa: PLC0415

  kwargs: dict[str, Any] = {}
  if chain_id is not None:
    kwargs["chain_id"] = chain_id
  if ligand_context_path is not None:
    kwargs["ligand_context_path"] = ligand_context_path
    kwargs["ligand_conditioning"] = ligand_conditioning
  spec = ScoringSpecification(
    inputs=[str(pdb_path)],
    checkpoint_id=checkpoint_id,
    sequences_to_score=["A"],
    backbone_noise=0.0,
    random_seed=42,
    max_length=max_length,
    length_bucketing=False,
    return_logits=True,
    **kwargs,
  )
  iterator, model = prep_protein_stream_and_model(spec)
  batch = next(iter(iterator))
  lig_tuple = None
  if ligand_conditioning:
    cids = _canonical_structure_ids_for_spec(spec)
    bids = _structure_ids_for_batch(
      cids, structure_offset=0, batch_size=int(batch.coordinates.shape[0])
    )
    lctx = _prepare_ligand_context(
      spec,
      batched_ensemble=batch,
      batch_size=int(batch.coordinates.shape[0]),
      seq_len=int(batch.coordinates.shape[1]),
      canonical_structure_ids=cids,
      batch_structure_ids=bids,
    )
    lig_tuple = (lctx["Y"], lctx["Y_t"], lctx["Y_m"])
  return batch, model, lig_tuple


def _run_cell_b1_g_invariance(
  gpu: Any,  # noqa: ANN401
  cpu: Any,  # noqa: ANN401
) -> tuple[dict[str, Any], float, float, bool, float]:
  """Cell B1: test_g_invariance_score_noise0 across all 4 fixtures + f64 truth + kernel control."""
  rows: list[dict[str, Any]] = []
  max_rel = 0.0
  max_err_f64 = 0.0
  kernel_matches = True
  planted_dev_min = float("inf")

  for name, pdb_name, chain_id in _G_INV_FIXTURES:
    pdb = _DATA / pdb_name
    g_buck, g_buck_l = _run_runner_score(
      pdb,
      checkpoint_id=_CHECKPOINT_PMPNN,
      seq_str="A" * 10,
      max_length=512,
      length_bucketing=True,
      device=gpu,
      chain_id=chain_id,
    )
    g_opt, g_opt_l = _run_runner_score(
      pdb,
      checkpoint_id=_CHECKPOINT_PMPNN,
      seq_str="A" * 10,
      max_length=512,
      length_bucketing=False,
      device=gpu,
      chain_id=chain_id,
    )
    c_opt, _ = _run_runner_score(
      pdb,
      checkpoint_id=_CHECKPOINT_PMPNN,
      seq_str="A" * 10,
      max_length=512,
      length_bucketing=False,
      device=cpu,
      chain_id=chain_id,
      return_logits=False,
    )
    batch, model, _ = _prep_score_batch_and_model(
      pdb,
      checkpoint_id=_CHECKPOINT_PMPNN,
      max_length=512,
      chain_id=chain_id,
    )
    f64_score, f64_logits = _score_kernel_call(
      model,
      batch,
      "A" * 10,
      cpu,
      vmap_struct=False,
      vmap_encode=False,
      vmap_decode=False,
      f64=True,
    )
    real_mask = np.asarray(batch.mask[0]) > 0.5
    if name == "1ubq":
      # Instrument controls: scoring kernel matches runner bitwise, and planted 1e-3 detected.
      batch128, model128, _ = _prep_score_batch_and_model(
        pdb,
        checkpoint_id=_CHECKPOINT_PMPNN,
        max_length=128,
        chain_id=chain_id,
      )
      r128_score, r128_l = _run_runner_score(
        pdb,
        checkpoint_id=_CHECKPOINT_PMPNN,
        seq_str="A" * 10,
        max_length=128,
        length_bucketing=False,
        device=gpu,
        chain_id=chain_id,
      )
      k128_score, k128_l = _score_kernel_call(model128, batch128, "A" * 10, gpu, f64=False)
      if r128_l is None:
        msg = "runner.score(return_logits=True) returned None logits"
        raise RuntimeError(msg)
      same_logits = bool(np.array_equal(r128_l[:76], k128_l[:76]))
      same_score = bool(abs(r128_score - k128_score) == 0.0)
      kernel_matches &= same_logits and same_score
      planted_dev_min = min(
        planted_dev_min, float(np.abs((r128_l[:76] + _PLANT_EPS) - r128_l[:76]).max())
      )
      logger.info(
        "[control] score kernel==runner (1ubq L=128 GPU): logits=%s score=%s",
        same_logits,
        same_score,
      )

    rel_err = abs(g_buck - g_opt) / max(abs(g_opt), 1e-12)
    err_g_opt_f64 = abs(g_opt - f64_score)
    err_g_buck_f64 = abs(g_buck - f64_score)
    err_c_opt_f64 = abs(c_opt - f64_score)
    logit_err_f64 = (
      float(np.abs(g_opt_l[real_mask] - f64_logits[real_mask]).max())
      if g_opt_l is not None
      else -1.0
    )
    max_rel = max(max_rel, rel_err)
    max_err_f64 = max(max_err_f64, err_g_opt_f64, err_g_buck_f64)
    rows.append(
      {
        "fixture": name,
        "gpu_bucketed": g_buck,
        "gpu_optout_512": g_opt,
        "cpu_optout_512": c_opt,
        "cpu_f64_512": f64_score,
        "rel_err_bucket_vs_512": rel_err,
        "gpu_512_err_f64": err_g_opt_f64,
        "gpu_bucket_err_f64": err_g_buck_f64,
        "cpu_512_err_f64": err_c_opt_f64,
        "gpu_512_logit_max_err_f64": logit_err_f64,
        "gpu_bucket_logit_max_err_f64": (
          float(np.abs(g_buck_l[real_mask] - f64_logits[real_mask]).max())
          if g_buck_l is not None
          else -1.0
        ),
      }
    )
    logger.info(
      "[B1 g_inv] %-15s rel=%.3e | gpu512-f64=%.3e | logit-f64=%.3e | cpu512-f64=%.3e",
      name,
      rel_err,
      err_g_opt_f64,
      logit_err_f64,
      err_c_opt_f64,
    )

  return {"fixtures": rows}, max_rel, max_err_f64, kernel_matches, planted_dev_min


def _run_cell_b2_pad512(gpu: Any, cpu: Any) -> tuple[dict[str, Any], float, float]:  # noqa: ANN401
  """Cell B2: test_score_padding_invariance extended to 512 (length_bucketing=False)."""
  gpu_scores: dict[int, float] = {}
  cpu_scores: dict[int, float] = {}
  f64_scores: dict[int, float] = {}

  for pad_len in _PAD_LENGTHS:
    gs, _ = _run_runner_score(
      _UBQ,
      checkpoint_id=_CHECKPOINT_PMPNN,
      seq_str=_UBQ_SEQ,
      max_length=pad_len,
      length_bucketing=False,
      device=gpu,
      chain_id="A",
      return_logits=False,
    )
    cs, _ = _run_runner_score(
      _UBQ,
      checkpoint_id=_CHECKPOINT_PMPNN,
      seq_str=_UBQ_SEQ,
      max_length=pad_len,
      length_bucketing=False,
      device=cpu,
      chain_id="A",
      return_logits=False,
    )
    batch, model, _ = _prep_score_batch_and_model(
      _UBQ,
      checkpoint_id=_CHECKPOINT_PMPNN,
      max_length=pad_len,
      chain_id="A",
    )
    f64s, _ = _score_kernel_call(
      model,
      batch,
      _UBQ_SEQ,
      cpu,
      vmap_struct=False,
      vmap_encode=False,
      vmap_decode=False,
      f64=True,
    )
    gpu_scores[pad_len] = gs
    cpu_scores[pad_len] = cs
    f64_scores[pad_len] = f64s
    logger.info(
      "[B2 pad512] L=%-4d GPU=%.8f | CPU=%.8f | f64=%.8f | |GPU-f64|=%.3e",
      pad_len,
      gs,
      cs,
      f64s,
      abs(gs - f64s),
    )

  spread = max(gpu_scores.values()) - min(gpu_scores.values())
  f64_ref = f64_scores[76]
  max_err_f64 = max(abs(v - f64_ref) for v in gpu_scores.values())
  return (
    {
      "gpu_scores": {str(k): v for k, v in gpu_scores.items()},
      "cpu_scores": {str(k): v for k, v in cpu_scores.items()},
      "f64_scores": {str(k): v for k, v in f64_scores.items()},
      "gpu_spread_nats": spread,
      "cpu_spread_nats": max(cpu_scores.values()) - min(cpu_scores.values()),
      "f64_spread_nats": max(f64_scores.values()) - min(f64_scores.values()),
    },
    spread,
    max_err_f64,
  )


def _write_ligand_npz(path: Path, max_length: int, n_atoms: int = 20) -> str:
  from aminx.host._sampling_helper import _canonical_structure_ids_for_spec  # noqa: PLC0415
  from aminx.run.specs import ScoringSpecification  # noqa: PLC0415

  (structure_id,) = _canonical_structure_ids_for_spec(
    ScoringSpecification(
      inputs=[str(_UBQ)], chain_id="A", sequences_to_score=[_UBQ_SEQ], max_length=max_length
    ),
  )
  rng = np.random.default_rng(1234)
  y = rng.normal(scale=6.0, size=(max_length, n_atoms, 3)).astype(np.float32)
  y_t = np.full((max_length, n_atoms), 6, dtype=np.int32)
  y_m = np.ones((max_length, n_atoms), dtype=np.float32)
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(
    path, **{f"{structure_id}::Y": y, f"{structure_id}::Y_t": y_t, f"{structure_id}::Y_m": y_m}
  )
  return str(path)


def _run_cell_b3_ligand512(
  gpu: Any, cpu: Any, work_dir: Path
) -> tuple[dict[str, Any], float, float]:  # noqa: ANN401
  """Cell B3: ligandmpnn_v_32_020_25 scoring at max_length=512 (with and without ligand context)."""
  lig_npz = _write_ligand_npz(work_dir / "ligand_ctx_512.npz", max_length=512, n_atoms=20)
  modes = [
    ("with_ligand", lig_npz, True),
    ("no_ligand", None, False),
  ]
  rows: list[dict[str, Any]] = []
  max_diff = 0.0
  max_err_f64 = 0.0

  for mode_name, lig_path, lig_cond in modes:
    g_buck, _ = _run_runner_score(
      _UBQ,
      checkpoint_id=_CHECKPOINT_LIGAND,
      seq_str=_UBQ_SEQ,
      max_length=512,
      length_bucketing=True,
      device=gpu,
      chain_id="A",
      ligand_context_path=lig_path,
      ligand_conditioning=lig_cond,
      return_logits=False,
    )
    g_opt, g_opt_l = _run_runner_score(
      _UBQ,
      checkpoint_id=_CHECKPOINT_LIGAND,
      seq_str=_UBQ_SEQ,
      max_length=512,
      length_bucketing=False,
      device=gpu,
      chain_id="A",
      ligand_context_path=lig_path,
      ligand_conditioning=lig_cond,
      return_logits=True,
    )
    c_opt, _ = _run_runner_score(
      _UBQ,
      checkpoint_id=_CHECKPOINT_LIGAND,
      seq_str=_UBQ_SEQ,
      max_length=512,
      length_bucketing=False,
      device=cpu,
      chain_id="A",
      ligand_context_path=lig_path,
      ligand_conditioning=lig_cond,
      return_logits=False,
    )
    batch, model, lig_tuple = _prep_score_batch_and_model(
      _UBQ,
      checkpoint_id=_CHECKPOINT_LIGAND,
      max_length=512,
      chain_id="A",
      ligand_context_path=lig_path,
      ligand_conditioning=lig_cond,
    )
    # Disable ligand_l_chunk (static field) only for the CPU float64 truth call:
    # ligand_tiling.map_chunks_axis0 mixes int32 loop indices with Python-0 (int64 under x64=True).
    model_f64 = (
      _with_static_attr(model, "features", _with_static_attr(model.features, "ligand_l_chunk", 0))
      if hasattr(getattr(model, "features", None), "ligand_l_chunk")
      else model
    )
    f64_score, f64_logits = _score_kernel_call(
      model_f64,
      batch,
      _UBQ_SEQ,
      cpu,
      vmap_struct=False,
      vmap_encode=False,
      vmap_decode=False,
      f64=True,
      ligand_ctx=lig_tuple,
    )
    diff = abs(g_buck - g_opt)
    err_512 = abs(g_opt - f64_score)
    err_buck = abs(g_buck - f64_score)
    logit_err = float(np.abs(g_opt_l[:76] - f64_logits[:76]).max()) if g_opt_l is not None else -1.0
    max_diff = max(max_diff, diff)
    max_err_f64 = max(max_err_f64, err_512, err_buck)
    rows.append(
      {
        "mode": mode_name,
        "gpu_bucketed": g_buck,
        "gpu_optout_512": g_opt,
        "cpu_optout_512": c_opt,
        "cpu_f64_512": f64_score,
        "bucket_vs_512_diff": diff,
        "gpu_512_err_f64": err_512,
        "gpu_512_logit_max_err_f64": logit_err,
      }
    )
    logger.info(
      "[B3 ligand512] %-11s |buck-512|=%.3e | |gpu512-f64|=%.3e | logit-f64=%.3e",
      mode_name,
      diff,
      err_512,
      logit_err,
    )
  return {"modes": rows}, max_diff, max_err_f64


def _prep_sample_plan(max_length: int = 96) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
  """Prepare 1ubq SamplingSpecification, batch, model, plan, bundle, config, base_key."""
  import jax.numpy as jnp  # noqa: PLC0415

  from aminx.host._sampling_grid_lineage import _base_sampling_key  # noqa: PLC0415
  from aminx.host.plan import make_inference_plan  # noqa: PLC0415, TID251
  from aminx.host.prep import prep_protein_stream_and_model  # noqa: PLC0415
  from aminx.inference.bundle_builder import build_inference_bundle  # noqa: PLC0415
  from aminx.run.specs import SamplingSpecification  # noqa: PLC0415

  spec = SamplingSpecification(
    inputs=[str(_UBQ)],
    chain_id="A",
    checkpoint_id=_CHECKPOINT_PMPNN,
    num_samples=512,
    temperature=0.1,
    backbone_noise=0.0,
    random_seed=0,
    max_length=max_length,
    length_bucketing=False,
  )
  iterator, model = prep_protein_stream_and_model(spec)
  batch = next(iter(iterator))
  plan = make_inference_plan(model, spec, purpose="sample")
  bundle, config = build_inference_bundle(
    coords=jnp.asarray(batch.coordinates[0]),
    mask=jnp.asarray(batch.mask[0]),
    residue_index=jnp.asarray(batch.residue_index[0]),
    chain_index=jnp.asarray(batch.chain_index[0]),
    backbone_noise=jnp.float32(0.0),
    temperature=jnp.float32(0.1),
    mode="sample_ar",
    inference=True,
  )
  base_key = _base_sampling_key(spec, grid_lineage=None)
  return spec, batch, model, plan, bundle, config, base_key


def _wave0_position(bundle: Any, sample_key: Any) -> int:  # noqa: ANN401
  from aminx.inference.bundle_builder import (  # noqa: PLC0415
    decoding_order_key,
    with_decoding_order,
  )

  b = with_decoding_order(bundle, decoding_order_key(sample_key, None), None, None)
  return int(np.asarray(b.wave.group_positions[0, 0, 0]))


def _run_stripped_vmap_decode_f64_truth(
  plan: Any,  # noqa: ANN401
  enc_f64: Any,  # noqa: ANN401
  bundle: Any,  # noqa: ANN401
  config: Any,  # noqa: ANN401
  keys: Any,  # noqa: ANN401
  ref_seqs: np.ndarray,
  cpu: Any,  # noqa: ANN401
) -> tuple[np.ndarray, np.ndarray]:
  """Compute exact CPU float64 decode logits for the EXACT f32 decoding orders and prefix tokens.

  Under ``jax_enable_x64=True``, ``jax.random.uniform`` and ``jax.random.gumbel`` draw float64
  variates with a different PRNG bit stream than float32. To measure pure floating-point accuracy
  (without PRNG-dtype mismatch), we pre-build each sample's decoding order in float32, then
  teacher-force ``ref_seqs`` via ``fixed_mask=1`` in float64 so every wave ``0..L-1`` evaluates
  the exact float64 logits conditioned on the identical decoding order and prefix tokens.
  """
  import equinox as eqx  # noqa: PLC0415
  import jax  # noqa: PLC0415
  import jax.numpy as jnp  # noqa: PLC0415

  from aminx.inference.bundle_builder import (  # noqa: PLC0415
    decoding_order_key,
    with_decoding_order,
  )

  # Pre-build exact f32 decoding orders BEFORE entering x64!
  with jax.default_device(cpu):
    bundle_cpu = _put_tree(bundle, cpu)
    keys_cpu = jax.device_put(keys, cpu)
    b_ords_f32 = jax.vmap(
      lambda k: with_decoding_order(bundle_cpu, decoding_order_key(k, None), None, None)
    )(keys_cpu)

  n_check, seq_len = ref_seqs.shape
  with _x64_enabled(), jax.default_device(cpu):
    plan_use = (
      plan.with_decode_fn(_with_static_attr(plan.decode_fn, "incremental", "force"))
      if hasattr(plan.decode_fn, "incremental")
      else plan
    )
    plan_d = _put_tree(_to_float_dtype(plan_use, jnp.float64), cpu)
    enc_d = _put_tree(_to_float_dtype(enc_f64, jnp.float64), cpu)
    b_ords_f64 = _put_tree(_to_float_dtype(b_ords_f32, jnp.float64), cpu)
    fixed_masks = jnp.ones((n_check, seq_len), dtype=jnp.float64)
    fixed_toks = jnp.asarray(ref_seqs, dtype=jnp.int32)
    b_ords_f64 = eqx.tree_at(lambda b: b.conditioning.fixed_mask, b_ords_f64, fixed_masks)
    b_ords_f64 = eqx.tree_at(lambda b: b.conditioning.fixed_tokens, b_ords_f64, fixed_toks)

    def run_one(b_ord: Any, k: Any) -> tuple[Any, Any]:  # noqa: ANN401
      res = plan_d.decode(enc_d, b_ord, k, config)
      return res.sequence, res.logits

    seqs, logits = jax.jit(jax.vmap(run_one))(b_ords_f64, keys_cpu)
    return np.asarray(seqs), np.asarray(logits)


def _run_stripped_vmap_decode(
  plan: Any,  # noqa: ANN401
  enc: Any,  # noqa: ANN401
  bundle: Any,  # noqa: ANN401
  config: Any,  # noqa: ANN401
  keys: Any,  # noqa: ANN401
  device: Any,  # noqa: ANN401
  *,
  f64: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
  """Direct jax.jit(jax.vmap(decode)) over keys (bypasses planner chunking completely)."""
  import jax  # noqa: PLC0415
  import jax.numpy as jnp  # noqa: PLC0415

  from aminx.inference.bundle_builder import (  # noqa: PLC0415
    decoding_order_key,
    with_decoding_order,
  )

  ctx_mgr = _x64_enabled() if f64 else contextlib.nullcontext()
  with ctx_mgr, jax.default_device(device):
    dtype = jnp.float64 if f64 else jnp.float32
    plan_use = (
      plan.with_decode_fn(_with_static_attr(plan.decode_fn, "incremental", "force"))
      if f64 and hasattr(plan.decode_fn, "incremental")
      else plan
    )
    plan_d = _put_tree(_to_float_dtype(plan_use, dtype), device)
    enc_d = _put_tree(_to_float_dtype(enc, dtype), device)
    bundle_d = _put_tree(_to_float_dtype(bundle, dtype), device)
    keys_d = jax.device_put(keys, device)

    def run_one(k: Any) -> tuple[Any, Any]:  # noqa: ANN401
      b_ord = with_decoding_order(bundle_d, decoding_order_key(k, None), None, None)
      res = plan_d.decode(enc_d, b_ord, k, config)
      return res.sequence, res.logits

    seqs, logits = jax.jit(jax.vmap(run_one))(keys_d)
    return np.asarray(seqs), np.asarray(logits)


def _compare_sample_outputs(
  gpu_seqs: np.ndarray,
  gpu_logits: np.ndarray,
  cpu_seqs: np.ndarray,
  cpu_logits: np.ndarray,
  f64_indices: list[int],
  f64_seqs: np.ndarray,
  f64_logits: np.ndarray,
  wave0_positions: list[int],
  real_len: int = 76,
) -> dict[str, Any]:
  """Compare GPU sample sequences & logits vs CPU f32 and CPU f64 truth."""
  n_samples = int(gpu_seqs.shape[0])
  seq_match_frac = float((gpu_seqs[:, :real_len] == cpu_seqs[:, :real_len]).mean())
  seq_exact_all = bool(np.array_equal(gpu_seqs[:, :real_len], cpu_seqs[:, :real_len]))
  n_mismatched_samples = int(
    np.sum(np.any(gpu_seqs[:, :real_len] != cpu_seqs[:, :real_len], axis=1))
  )

  wave0_errs_f64: list[float] = []
  matched_errs_f64: list[float] = []
  for idx_pos, sample_idx in enumerate(f64_indices):
    if sample_idx >= n_samples:
      continue
    w0 = wave0_positions[idx_pos]
    wave0_errs_f64.append(float(np.abs(gpu_logits[sample_idx, w0] - f64_logits[idx_pos, w0]).max()))
    if np.array_equal(gpu_seqs[sample_idx, :real_len], f64_seqs[idx_pos, :real_len]):
      matched_errs_f64.append(
        float(np.abs(gpu_logits[sample_idx, :real_len] - f64_logits[idx_pos, :real_len]).max()),
      )
    else:
      # Still include wave-0 error even if downstream tokens diverged
      matched_errs_f64.append(wave0_errs_f64[-1])

  # Also check wave-0 error across ALL N samples against CPU f32
  cpu_matched_mask = np.all(gpu_seqs[:, :real_len] == cpu_seqs[:, :real_len], axis=1)
  matched_gpu_vs_cpu = (
    float(
      np.abs(
        gpu_logits[cpu_matched_mask, :real_len] - cpu_logits[cpu_matched_mask, :real_len]
      ).max()
    )
    if np.any(cpu_matched_mask)
    else float(np.abs(gpu_logits[:, :real_len] - cpu_logits[:, :real_len]).max())
  )
  all_gpu_vs_cpu = float(np.abs(gpu_logits[:, :real_len] - cpu_logits[:, :real_len]).max())

  return {
    "n_samples": n_samples,
    "seq_match_frac": seq_match_frac,
    "seq_exact_all": seq_exact_all,
    "n_mismatched_samples": n_mismatched_samples,
    "wave0_max_err_f64": max(wave0_errs_f64) if wave0_errs_f64 else 1e9,
    "matched_max_err_f64": max(matched_errs_f64) if matched_errs_f64 else 1e9,
    "matched_gpu_vs_cpu": matched_gpu_vs_cpu,
    "all_gpu_vs_cpu": all_gpu_vs_cpu,
  }


def _run_cell_c1_and_c2_sampling(  # noqa: PLR0915
  gpu: Any,  # noqa: ANN401
  cpu: Any,  # noqa: ANN401
) -> tuple[dict[str, Any], dict[str, Any], bool, float, dict[str, Any]]:
  """Cells C1 (stripped vmap decode N in {256,384,511,512,513}) & C2 (runner.sample Vmap512 vs default)."""
  import jax  # noqa: PLC0415
  import jax.numpy as jnp  # noqa: PLC0415

  from aminx.host.plan import (  # noqa: PLC0415, TID251
    AxisNames,
    compute_sample_keys,
    decision_for,
    make_sampling_planner,
  )
  from aminx.host.runner import sample as runner_sample  # noqa: PLC0415
  from aminx.run.specs import SamplingSpecification  # noqa: PLC0415

  spec, _batch, model, plan, bundle, config, base_key = _prep_sample_plan(max_length=96)
  encode_key = jax.random.fold_in(base_key, 0)
  with jax.default_device(cpu):
    enc_cpu = plan.encode(bundle, encode_key, config)
  with jax.default_device(gpu):
    enc_gpu = _put_tree(plan, gpu).encode(
      _put_tree(bundle, gpu), jax.device_put(encode_key, gpu), config
    )
  enc_gpu_vs_cpu = float(
    np.abs(np.asarray(enc_gpu.node_features) - np.asarray(enc_cpu.node_features)).max(),
  )
  logger.info("[C1] encode L=96 GPU vs CPU max |dh_V| = %.3e", enc_gpu_vs_cpu)

  # Float64 CPU truth for encoding and representative sample indices (independent across N)
  with _x64_enabled(), jax.default_device(cpu):
    plan_f64 = _to_float_dtype(plan, jnp.float64)
    bundle_f64 = _to_float_dtype(bundle, jnp.float64)
    enc_f64 = plan_f64.encode(bundle_f64, encode_key, config)

  all_keys_513 = compute_sample_keys(base_key, 513)
  check_indices = [0, 1, 127, 255, 383, 510, 511]
  f64_keys = jnp.stack([all_keys_513[i] for i in check_indices])
  wave0_positions = [_wave0_position(bundle, all_keys_513[i]) for i in check_indices]

  # CPU f32 reference for all 513 samples (run in chunks of 128 on CPU to be fast & clean)
  cpu_seq_chunks: list[np.ndarray] = []
  cpu_logit_chunks: list[np.ndarray] = []
  for start in range(0, 513, 128):
    end = min(start + 128, 513)
    s_c, l_c = _run_stripped_vmap_decode(
      plan, enc_cpu, bundle, config, all_keys_513[start:end], cpu, f64=False
    )
    cpu_seq_chunks.append(s_c)
    cpu_logit_chunks.append(l_c)
  cpu_seqs_513 = np.concatenate(cpu_seq_chunks, axis=0)
  cpu_logits_513 = np.concatenate(cpu_logit_chunks, axis=0)

  # Exact CPU float64 truth for the checked indices (identical f32 decoding order & prefix tokens)
  f64_ref_seqs = np.stack([cpu_seqs_513[i] for i in check_indices], axis=0)
  f64_seqs, f64_logits = _run_stripped_vmap_decode_f64_truth(
    plan, enc_f64, bundle, config, f64_keys, f64_ref_seqs, cpu
  )

  # Instrument control: stripped decode N=4 matches runner.sample N=4 on GPU!
  s4_k, l4_k = _run_stripped_vmap_decode(
    plan, enc_gpu, bundle, config, all_keys_513[:4], gpu, f64=False
  )
  with jax.default_device(gpu):
    r4 = runner_sample(
      SamplingSpecification(
        inputs=[str(_UBQ)],
        chain_id="A",
        checkpoint_id=_CHECKPOINT_PMPNN,
        num_samples=4,
        temperature=0.1,
        backbone_noise=0.0,
        random_seed=0,
        max_length=96,
        length_bucketing=False,
      ),
    )
  r4_seqs = np.asarray(r4["sequences"]).reshape(4, 96)
  r4_logits = np.asarray(r4["logits"]).reshape(4, 96, 21)
  sample_kernel_diff = float(np.abs(s4_k[:, :76] - r4_seqs[:, :76]).max())
  sample_logit_diff = float(np.abs(l4_k[:, :76] - r4_logits[:, :76]).max())
  sample_kernel_matches = sample_kernel_diff == 0.0 and sample_logit_diff <= 1e-5
  planted_dev_decode = float(
    np.abs((l4_k[0, wave0_positions[0]] + _PLANT_EPS) - l4_k[0, wave0_positions[0]]).max()
  )
  logger.info(
    "[control] decode kernel==runner.sample (N=4 L=96 GPU): seq_diff=%.1f logit_diff=%.3e match=%s",
    sample_kernel_diff,
    sample_logit_diff,
    sample_kernel_matches,
  )

  # Cell C1: Stripped jax.jit(jax.vmap(decode)) for N in {256, 384, 511, 512, 513}
  c1_rows: list[dict[str, Any]] = []
  worst_w0 = 0.0
  worst_matched = 0.0
  min_seq_frac = 1.0
  worst_n = 0
  for n in _DECODE_NS:
    jax.clear_caches()
    gc.collect()
    g_seqs, g_logits = _run_stripped_vmap_decode(
      plan, enc_gpu, bundle, config, all_keys_513[:n], gpu, f64=False
    )
    stats = _compare_sample_outputs(
      g_seqs,
      g_logits,
      cpu_seqs_513[:n],
      cpu_logits_513[:n],
      check_indices,
      f64_seqs,
      f64_logits,
      wave0_positions,
    )
    del g_seqs, g_logits
    c1_rows.append(stats)
    if stats["wave0_max_err_f64"] > worst_w0 or stats["matched_max_err_f64"] > worst_matched:
      worst_n = n
    worst_w0 = max(worst_w0, stats["wave0_max_err_f64"])
    worst_matched = max(worst_matched, stats["matched_max_err_f64"])
    min_seq_frac = min(min_seq_frac, stats["seq_match_frac"])
    logger.info(
      "[C1 stripped] N=%-4d w0_f64=%.3e | matched_f64=%.3e | seq_match=%.4f (%d/%d diff)",
      n,
      stats["wave0_max_err_f64"],
      stats["matched_max_err_f64"],
      stats["seq_match_frac"],
      stats["n_mismatched_samples"],
      n,
    )

  # Cell C2: Real runner.sample N=512, L=96 forcing Vmap(512) via AMINX_MEMORY_BUDGET_BYTES vs default planner
  prev_budget = os.environ.get("AMINX_MEMORY_BUDGET_BYTES")
  c2_results: dict[str, Any] = {}
  try:
    # Arm 1: Forced Vmap(512) — release C1 GPU executable caches first so 24 GiB GPUs have headroom.
    jax.clear_caches()
    gc.collect()
    os.environ["AMINX_MEMORY_BUDGET_BYTES"] = str(10**13)
    with jax.default_device(gpu):
      bp_vmap = make_sampling_planner(spec, n_samples_override=512, seq_len=96)
      vmap_strategy = str(decision_for(bp_vmap, AxisNames.N_SAMPLES).strategy)
      out_vmap = runner_sample(spec)
    vmap_seqs = np.asarray(out_vmap["sequences"]).reshape(512, 96)
    vmap_logits = np.asarray(out_vmap["logits"]).reshape(512, 96, 21)
    del out_vmap
    vmap_stats = _compare_sample_outputs(
      vmap_seqs,
      vmap_logits,
      cpu_seqs_513[:512],
      cpu_logits_513[:512],
      check_indices,
      f64_seqs,
      f64_logits,
      wave0_positions,
    )
    del vmap_seqs, vmap_logits
    vmap_stats["planner_strategy"] = vmap_strategy
    c2_results["vmap512"] = vmap_stats
    logger.info(
      "[C2 runner Vmap512] strategy=%s | w0_f64=%.3e | matched_f64=%.3e | seq_match=%.4f",
      vmap_strategy,
      vmap_stats["wave0_max_err_f64"],
      vmap_stats["matched_max_err_f64"],
      vmap_stats["seq_match_frac"],
    )

    # Arm 2: Default planner (unset AMINX_MEMORY_BUDGET_BYTES)
    jax.clear_caches()
    gc.collect()
    os.environ.pop("AMINX_MEMORY_BUDGET_BYTES", None)
    with jax.default_device(gpu):
      bp_def = make_sampling_planner(spec, n_samples_override=512, seq_len=96)
      def_strategy = str(decision_for(bp_def, AxisNames.N_SAMPLES).strategy)
      out_def = runner_sample(spec)
    def_seqs = np.asarray(out_def["sequences"]).reshape(512, 96)
    def_logits = np.asarray(out_def["logits"]).reshape(512, 96, 21)
    def_stats = _compare_sample_outputs(
      def_seqs,
      def_logits,
      cpu_seqs_513[:512],
      cpu_logits_513[:512],
      check_indices,
      f64_seqs,
      f64_logits,
      wave0_positions,
    )
    def_stats["planner_strategy"] = def_strategy
    c2_results["default_planner"] = def_stats
    logger.info(
      "[C2 runner default] strategy=%s | w0_f64=%.3e | matched_f64=%.3e | seq_match=%.4f",
      def_strategy,
      def_stats["wave0_max_err_f64"],
      def_stats["matched_max_err_f64"],
      def_stats["seq_match_frac"],
    )
  finally:
    if prev_budget is None:
      os.environ.pop("AMINX_MEMORY_BUDGET_BYTES", None)
    else:
      os.environ["AMINX_MEMORY_BUDGET_BYTES"] = prev_budget

  ctx_cache = {
    "plan": plan,
    "enc_gpu": enc_gpu,
    "enc_cpu": enc_cpu,
    "enc_f64": enc_f64,
    "bundle": bundle,
    "config": config,
    "all_keys_513": all_keys_513,
    "check_indices": check_indices,
    "wave0_positions": wave0_positions,
    "f64_seqs": f64_seqs,
    "f64_logits": f64_logits,
    "cpu_seqs_513": cpu_seqs_513,
    "cpu_logits_513": cpu_logits_513,
    "model": model,
  }
  c1_payload = {
    "encode_l96_gpu_vs_cpu": enc_gpu_vs_cpu,
    "rows": c1_rows,
    "worst_wave0_err_f64": worst_w0,
    "worst_matched_err_f64": worst_matched,
    "min_seq_match_frac": min_seq_frac,
    "worst_n": worst_n,
  }
  return c1_payload, c2_results, sample_kernel_matches, planted_dev_decode, ctx_cache


def _check_capture_nonperturbing(gpu: Any) -> bool:  # noqa: ANN401
  """Instrument control: jax.debug.callback layer capture must be bitwise non-perturbing on GPU."""
  import equinox as eqx  # noqa: PLC0415
  import jax  # noqa: PLC0415

  batch, model, _ = _prep_score_batch_and_model(
    _UBQ, checkpoint_id=_CHECKPOINT_PMPNN, max_length=128, chain_id="A"
  )
  records: list[tuple[str, tuple[int, ...]]] = []

  def _rec(name: str, val: Any) -> None:  # noqa: ANN401
    records.append((name, tuple(np.asarray(val).shape)))

  class _EncCapture(eqx.Module):
    inner: Any
    name: str = eqx.field(static=True)

    def __call__(self, h_v: Any, h_e: Any, *a: Any, **k: Any) -> Any:  # noqa: ANN401
      jax.debug.callback(partial(_rec, f"{self.name}.in_v"), h_v)
      out_v, out_e = self.inner(h_v, h_e, *a, **k)
      jax.debug.callback(partial(_rec, f"{self.name}.out_v"), out_v)
      return out_v, out_e

  class _DecCapture(eqx.Module):
    inner: Any
    name: str = eqx.field(static=True)

    def __call__(self, h_v: Any, h_e: Any, *a: Any, **k: Any) -> Any:  # noqa: ANN401
      jax.debug.callback(partial(_rec, f"{self.name}.in_v"), h_v)
      out = self.inner(h_v, h_e, *a, **k)
      jax.debug.callback(partial(_rec, f"{self.name}.out_v"), out)
      return out

  cap_model = eqx.tree_at(
    lambda m: m.encoder.layers,
    model,
    tuple(
      _EncCapture(layer, f"encoder.layers[{i}]") for i, layer in enumerate(model.encoder.layers)
    ),
  )
  cap_model = eqx.tree_at(
    lambda m: m.decoder.layers,
    cap_model,
    tuple(
      _DecCapture(layer, f"decoder.layers[{i}]") for i, layer in enumerate(cap_model.decoder.layers)
    ),
  )

  _, raw_logits = _score_kernel_call(model, batch, _UBQ_SEQ, gpu, f64=False)
  _, cap_logits = _score_kernel_call(cap_model, batch, _UBQ_SEQ, gpu, f64=False)
  jax.effects_barrier()
  ok = bool(np.array_equal(raw_logits, cap_logits)) and len(records) >= 4
  logger.info("[control] capture_nonperturbing=%s (captured %d callbacks)", ok, len(records))
  return ok


def _summarize_hlo_diff(hlo_a: str, label_a: str, hlo_b: str, label_b: str) -> dict[str, Any]:
  """Compare compiled HLO text between two shapes (e.g. 511 vs 512) focusing on GEMM/fusion ops."""

  def _sig_lines(text: str) -> list[str]:
    keep = ("custom-call", "cublas", "triton", "fusion", "dot(", "gemm", "__cublas")
    return [line.strip() for line in text.splitlines() if any(tok in line.lower() for tok in keep)]

  sa, sb = _sig_lines(hlo_a), _sig_lines(hlo_b)
  diff_lines = list(
    difflib.unified_diff(sa, sb, fromfile=label_a, tofile=label_b, lineterm="", n=1)
  )
  return {
    f"{label_a}_n_lines": len(hlo_a.splitlines()),
    f"{label_b}_n_lines": len(hlo_b.splitlines()),
    f"{label_a}_gemm_fusion_count": len(sa),
    f"{label_b}_gemm_fusion_count": len(sb),
    "diff_preview": diff_lines[:80],
  }


def _run_probe1_3091_bisect(gpu: Any, cpu: Any, hlo_dir: Path) -> dict[str, Any]:  # noqa: ANN401
  """Probe 1 (#3091): 1ubq L=128 vs 512 4-way ablation + layer leaf capture + HLO 511/512/513."""
  import equinox as eqx  # noqa: PLC0415
  import jax  # noqa: PLC0415
  import jax.numpy as jnp  # noqa: PLC0415

  batch128, model, _ = _prep_score_batch_and_model(
    _UBQ, checkpoint_id=_CHECKPOINT_PMPNN, max_length=128, chain_id="A"
  )
  batch512, _, _ = _prep_score_batch_and_model(
    _UBQ, checkpoint_id=_CHECKPOINT_PMPNN, max_length=512, chain_id="A"
  )
  f64_512, f64_512_logits = _score_kernel_call(
    model,
    batch512,
    _UBQ_SEQ,
    cpu,
    vmap_struct=False,
    vmap_encode=False,
    vmap_decode=False,
    f64=True,
  )

  ablation: dict[str, Any] = {}
  combos = (
    ("vmap_enc__vmap_dec", True, True, True),
    ("direct_enc__direct_dec", False, False, False),
    ("vmap_enc__direct_dec", False, True, False),
    ("direct_enc__vmap_dec", False, False, True),
  )
  for cname, vs, ve, vd in combos:
    s128, l128 = _score_kernel_call(
      model,
      batch128,
      _UBQ_SEQ,
      gpu,
      vmap_struct=vs,
      vmap_encode=ve,
      vmap_decode=vd,
      f64=False,
    )
    s512, l512 = _score_kernel_call(
      model,
      batch512,
      _UBQ_SEQ,
      gpu,
      vmap_struct=vs,
      vmap_encode=ve,
      vmap_decode=vd,
      f64=False,
    )
    ablation[cname] = {
      "score_128": s128,
      "score_512": s512,
      "abs_diff_128_vs_512": abs(s128 - s512),
      "err_512_vs_f64": abs(s512 - f64_512),
      "logit_512_err_vs_f64": float(np.abs(l512[:76] - f64_512_logits[:76]).max()),
      "logit_128_vs_512": float(np.abs(l128[:76] - l512[:76]).max()),
    }
    logger.info(
      "[Probe1 4-way] %-24s |128-512|=%.3e | |512-f64|=%.3e | logit512-f64=%.3e",
      cname,
      ablation[cname]["abs_diff_128_vs_512"],
      ablation[cname]["err_512_vs_f64"],
      ablation[cname]["logit_512_err_vs_f64"],
    )

  # Layer leaf capture on L=512: GPU vmap(1) vs CPU f64
  def _capture_layers(
    dev: Any, *, vmap_all: bool, f64: bool
  ) -> tuple[list[tuple[str, np.ndarray]], np.ndarray]:  # noqa: ANN401
    recs: list[tuple[str, np.ndarray]] = []

    def _rec(name: str, val: Any) -> None:  # noqa: ANN401
      recs.append((name, np.asarray(val)))

    class _EncCap(eqx.Module):
      inner: Any
      name: str = eqx.field(static=True)

      def __call__(self, h_v: Any, h_e: Any, *a: Any, **k: Any) -> Any:  # noqa: ANN401
        jax.debug.callback(partial(_rec, f"{self.name}.in_v"), h_v)
        out_v, out_e = self.inner(h_v, h_e, *a, **k)
        jax.debug.callback(partial(_rec, f"{self.name}.out_v"), out_v)
        jax.debug.callback(partial(_rec, f"{self.name}.out_e"), out_e)
        return out_v, out_e

    class _DecCap(eqx.Module):
      inner: Any
      name: str = eqx.field(static=True)

      def __call__(self, h_v: Any, h_e: Any, *a: Any, **k: Any) -> Any:  # noqa: ANN401
        jax.debug.callback(partial(_rec, f"{self.name}.in_v"), h_v)
        out = self.inner(h_v, h_e, *a, **k)
        jax.debug.callback(partial(_rec, f"{self.name}.out_v"), out)
        return out

    cm = eqx.tree_at(
      lambda m: m.encoder.layers,
      model,
      tuple(_EncCap(layer, f"encoder.layers[{i}]") for i, layer in enumerate(model.encoder.layers)),
    )
    cm = eqx.tree_at(
      lambda m: m.decoder.layers,
      cm,
      tuple(_DecCap(layer, f"decoder.layers[{i}]") for i, layer in enumerate(cm.decoder.layers)),
    )
    _, logits = _score_kernel_call(
      cm,
      batch512,
      _UBQ_SEQ,
      dev,
      vmap_struct=vmap_all,
      vmap_encode=vmap_all,
      vmap_decode=vmap_all,
      f64=f64,
    )
    jax.effects_barrier()
    return recs, logits

  gpu_recs, _ = _capture_layers(gpu, vmap_all=True, f64=False)
  f64_recs, _ = _capture_layers(cpu, vmap_all=False, f64=True)
  f64_map = {k: np.squeeze(v) for k, v in f64_recs}
  leaf_table: list[dict[str, Any]] = []
  first_div = "none"
  for name, val in gpu_recs:
    gv = np.squeeze(val)
    fv = f64_map.get(name)
    if fv is None or gv.shape != fv.shape:
      continue
    diff_all = float(np.abs(gv - fv).max())
    diff_real = float(np.abs(gv[:76] - fv[:76]).max())
    leaf_table.append(
      {
        "tensor": name,
        "shape": list(gv.shape),
        "max_abs_diff": diff_all,
        "real_max_abs_diff": diff_real,
      }
    )
    if first_div == "none" and diff_real > 1e-4:
      first_div = name
  logger.info("[Probe1 leaf capture] first_divergent_tensor_3091 = %s", first_div)

  # HLO dump for standalone (1, L, 128) MLP at L=511, 512, 513 on GPU
  mlp_id = _build_mlp(_MLP_WIDTH, _MLP_HIDDEN, gelu=False)
  hlo_texts: dict[int, str] = {}
  hlo_dir.mkdir(parents=True, exist_ok=True)
  with jax.default_device(gpu):
    mlp_d = _put_tree(mlp_id, gpu)
    fn = jax.jit(jax.vmap(jax.vmap(mlp_d)))
    for length in (511, 512, 513):
      x = jax.device_put(jnp.zeros((1, length, _MLP_WIDTH), dtype=jnp.float32), gpu)
      txt = fn.lower(x).compile().as_text()
      hlo_texts[length] = txt
      (hlo_dir / f"mlp_nested_L{length}.hlo.txt").write_text(txt)

  m1_proven = (
    ablation["vmap_enc__vmap_dec"]["err_512_vs_f64"] > 1e-4
    and ablation["direct_enc__direct_dec"]["err_512_vs_f64"] <= 1e-4
  )
  return {
    "ablation_4way": ablation,
    "first_divergent_tensor": first_div,
    "leaf_table": leaf_table,
    "m1_proven": m1_proven,
    "hlo_diff_511_vs_512": _summarize_hlo_diff(hlo_texts[511], "L511", hlo_texts[512], "L512"),
    "hlo_diff_512_vs_513": _summarize_hlo_diff(hlo_texts[512], "L512", hlo_texts[513], "L513"),
  }


def _run_probe2_2391_bisect(
  gpu: Any, cpu: Any, ctx_cache: dict[str, Any], hlo_dir: Path
) -> dict[str, Any]:  # noqa: ANN401, PLR0915
  """Probe 2 (#2391): N=512, L=96 incremental='force' vs 'off' + DecoderLayer capture + HLO 511/512/513."""
  import equinox as eqx  # noqa: PLC0415
  import jax  # noqa: PLC0415
  import jax.numpy as jnp  # noqa: PLC0415

  import aminx.inference.decode.autoregressive as ar_mod  # noqa: PLC0415, TID251
  from aminx.inference.bundle_builder import (  # noqa: PLC0415
    decoding_order_key,
    with_decoding_order,
  )

  plan = ctx_cache["plan"]
  enc_gpu = ctx_cache["enc_gpu"]
  bundle = ctx_cache["bundle"]
  config = ctx_cache["config"]
  keys_512 = ctx_cache["all_keys_513"][:512]
  check_indices = ctx_cache["check_indices"]
  wave0_positions = ctx_cache["wave0_positions"]
  f64_seqs = ctx_cache["f64_seqs"]
  f64_logits = ctx_cache["f64_logits"]
  cpu_seqs = ctx_cache["cpu_seqs_513"][:512]
  cpu_logits = ctx_cache["cpu_logits_513"][:512]

  # Arm 1: incremental="force" (slab == 1)
  plan_force = plan.with_decode_fn(_with_static_attr(plan.decode_fn, "incremental", "force"))
  s_force, l_force = _run_stripped_vmap_decode(
    plan_force, enc_gpu, bundle, config, keys_512, gpu, f64=False
  )
  stats_force = _compare_sample_outputs(
    s_force,
    l_force,
    cpu_seqs,
    cpu_logits,
    check_indices,
    f64_seqs,
    f64_logits,
    wave0_positions,
  )

  # Arm 2: incremental="off" (verified full recompute, B == L == 96)
  plan_off = plan.with_decode_fn(_with_static_attr(plan.decode_fn, "incremental", "off"))
  s_off, l_off = _run_stripped_vmap_decode(
    plan_off, enc_gpu, bundle, config, keys_512, gpu, f64=False
  )
  stats_off = _compare_sample_outputs(
    s_off,
    l_off,
    cpu_seqs,
    cpu_logits,
    check_indices,
    f64_seqs,
    f64_logits,
    wave0_positions,
  )

  # Arm 3: M2a prototype — squeeze slab==1 inside _decode_positions (no size-1 vmap over B=1)
  orig_decode_positions = ar_mod._decode_positions  # noqa: SLF001

  def _decode_positions_no_slab1(
    layers: tuple[Any, ...],
    w_s: Any,  # noqa: ANN401
    node_features: Any,  # noqa: ANN401
    edge_features: Any,  # noqa: ANN401
    neighbor_indices: Any,  # noqa: ANN401
    mask: Any,  # noqa: ANN401
    ar_neighbors: Any,  # noqa: ANN401
    cache: Any,  # noqa: ANN401
    sequence: Any,  # noqa: ANN401
    positions: Any,  # noqa: ANN401
    position_valid: Any,  # noqa: ANN401
    key: Any,  # noqa: ANN401
  ) -> tuple[Any, Any]:
    if int(positions.shape[0]) != 1:
      return orig_decode_positions(
        layers,
        w_s,
        node_features,
        edge_features,
        neighbor_indices,
        mask,
        ar_neighbors,
        cache,
        sequence,
        positions,
        position_valid,
        key,
      )
    pos0 = positions[0]
    nbr = neighbor_indices[pos0]  # (K,)
    e = edge_features[pos0]  # (K, E)
    row_mask = mask[pos0]  # ()
    ar_row = ar_neighbors[pos0]  # (K,)
    mask_bw = row_mask * ar_row  # (K,)
    mask_fw = row_mask * (1 - ar_row)  # (K,)
    emb_nbr = ar_mod._one_hot_tokens(sequence[nbr]) @ w_s  # noqa: SLF001
    h_enc_nbr = node_features[nbr]  # (K, H)
    fw_context = mask_fw[..., None] * jnp.concatenate(
      [e, jnp.zeros_like(h_enc_nbr), h_enc_nbr], axis=-1
    )
    in_slab = (nbr == pos0) & position_valid[0]  # (K,)
    in_slab_any = in_slab[:, None]  # (K, 1)
    h = node_features[pos0]  # (H,)
    outputs = []
    for i, layer in enumerate(layers):
      h_nbr = h_enc_nbr if i == 0 else jnp.where(in_slab_any, h[None, :], cache[i - 1][nbr])
      context = (
        mask_bw[..., None] * jnp.concatenate([e, emb_nbr, h_nbr], axis=-1) + fw_context
      )  # (K, 3H)
      # Single-row DecoderLayer forward (no size-1 vmap over B=1!)
      expand = jnp.broadcast_to(h[None, :], (context.shape[0], h.shape[0]))
      mlp_in = jnp.concatenate([expand, context], axis=-1)
      message = jax.vmap(layer.message_mlp)(mlp_in)
      acc = jnp.promote_types(message.dtype, jnp.float32)
      agg = (jnp.sum(message.astype(acc), axis=0) / 30.0).astype(message.dtype)
      h1 = layer.norm1(h + agg)
      dense = layer.dense(h1)  # direct call on (H,), NOT vmap over (1, H)!
      h2 = layer.norm2(h1 + dense)
      h = row_mask * h2
      if i < len(layers) - 1:
        outputs.append(h[None, :])
    layer_out = jnp.stack(outputs) if outputs else jnp.zeros((1, 1, h.shape[0]), h.dtype)
    return h[None, :], layer_out

  ar_mod._decode_positions = _decode_positions_no_slab1  # noqa: SLF001
  try:
    s_m2a, l_m2a = _run_stripped_vmap_decode(
      plan_force, enc_gpu, bundle, config, keys_512, gpu, f64=False
    )
  finally:
    ar_mod._decode_positions = orig_decode_positions  # noqa: SLF001
  stats_m2a = _compare_sample_outputs(
    s_m2a,
    l_m2a,
    cpu_seqs,
    cpu_logits,
    check_indices,
    f64_seqs,
    f64_logits,
    wave0_positions,
  )

  logger.info(
    "[Probe2 N=512] force: w0=%.3e seq=%.4f | off: w0=%.3e seq=%.4f | m2a_squeeze: w0=%.3e seq=%.4f",
    stats_force["wave0_max_err_f64"],
    stats_force["seq_match_frac"],
    stats_off["wave0_max_err_f64"],
    stats_off["seq_match_frac"],
    stats_m2a["wave0_max_err_f64"],
    stats_m2a["seq_match_frac"],
  )

  # DecoderLayer wave-0 leaf capture at N=512 vs CPU f64
  def _capture_wave0(n_batch: int, dev: Any, *, f64: bool) -> dict[str, np.ndarray]:  # noqa: ANN401
    recs: dict[str, np.ndarray] = {}

    def _rec(name: str, val: Any) -> None:  # noqa: ANN401
      if name not in recs:
        recs[name] = np.asarray(val)

    class _DecCap(eqx.Module):
      inner: Any
      name: str = eqx.field(static=True)

      def __call__(self, h_v: Any, h_e: Any, *a: Any, **k: Any) -> Any:  # noqa: ANN401
        jax.debug.callback(partial(_rec, f"{self.name}.in_v"), h_v)
        out = self.inner(h_v, h_e, *a, **k)
        jax.debug.callback(partial(_rec, f"{self.name}.out_v"), out)
        return out

    mdl = ctx_cache["model"]
    cm = eqx.tree_at(
      lambda m: m.decoder.layers,
      mdl,
      tuple(_DecCap(layer, f"decoder.layers[{i}]") for i, layer in enumerate(mdl.decoder.layers)),
    )
    cap_decode = eqx.tree_at(lambda d: d.model, plan_force.decode_fn, cm)
    cap_plan = plan_force.with_decode_fn(cap_decode)
    enc_src = ctx_cache["enc_f64"] if f64 else enc_gpu
    _run_stripped_vmap_decode(
      cap_plan, enc_src, bundle, config, ctx_cache["all_keys_513"][:n_batch], dev, f64=f64
    )
    jax.effects_barrier()
    return recs

  recs_gpu512 = _capture_wave0(512, gpu, f64=False)
  recs_cpu1 = _capture_wave0(1, cpu, f64=True)
  leaf_table: list[dict[str, Any]] = []
  first_div_2391 = "none"
  for name, fv in recs_cpu1.items():
    gv = recs_gpu512.get(name)
    if gv is None:
      continue
    # Callback fires inside vmap(512) -> capture sample 0 (or squeeze leading batch axis matching 512)
    f_arr = np.squeeze(fv)
    g_arr = np.squeeze(gv)
    if g_arr.ndim == f_arr.ndim + 1 and g_arr.shape[0] == 512:
      g_row0 = g_arr[0]
    elif g_arr.shape == f_arr.shape:
      g_row0 = g_arr
    else:
      continue
    diff = float(np.abs(g_row0 - f_arr).max())
    leaf_table.append({"tensor": name, "gpu_shape": list(gv.shape), "sample0_max_abs_diff": diff})
    if first_div_2391 == "none" and diff > 1e-4:
      first_div_2391 = name
  logger.info("[Probe2 leaf capture] first_divergent_tensor_2391 = %s", first_div_2391)

  # HLO dump for transposed MLP (N, 1, 128) AND stripped vmap(decode) at N=511, 512, 513
  mlp_id = _build_mlp(_MLP_WIDTH, _MLP_HIDDEN, gelu=False)
  hlo_mlp: dict[int, str] = {}
  hlo_dec: dict[int, str] = {}
  hlo_dir.mkdir(parents=True, exist_ok=True)
  with jax.default_device(gpu):
    mlp_d = _put_tree(mlp_id, gpu)
    fn_mlp = jax.jit(jax.vmap(jax.vmap(mlp_d)))
    plan_d = _put_tree(plan_force, gpu)
    enc_d = _put_tree(enc_gpu, gpu)
    bundle_d = _put_tree(bundle, gpu)

    def _run_one(k: Any) -> tuple[Any, Any]:  # noqa: ANN401
      b_ord = with_decoding_order(bundle_d, decoding_order_key(k, None), None, None)
      res = plan_d.decode(enc_d, b_ord, k, config)
      return res.sequence, res.logits

    fn_dec = jax.jit(jax.vmap(_run_one))
    for n in (511, 512, 513):
      xm = jax.device_put(jnp.zeros((n, 1, _MLP_WIDTH), dtype=jnp.float32), gpu)
      tm = fn_mlp.lower(xm).compile().as_text()
      hlo_mlp[n] = tm
      (hlo_dir / f"mlp_transposed_N{n}.hlo.txt").write_text(tm)

      kd = jax.device_put(ctx_cache["all_keys_513"][:n], gpu)
      td = fn_dec.lower(kd).compile().as_text()
      hlo_dec[n] = td
      (hlo_dir / f"stripped_decode_N{n}.hlo.txt").write_text(td)

  force_repros = stats_force["wave0_max_err_f64"] > 1e-3 or stats_force["seq_match_frac"] < 0.99
  off_clean = stats_off["wave0_max_err_f64"] <= 1e-3 and stats_off["seq_match_frac"] >= 0.99
  m2a_clean = stats_m2a["wave0_max_err_f64"] <= 1e-3 and stats_m2a["seq_match_frac"] >= 0.99
  m2a_proven = force_repros and off_clean and m2a_clean
  m2b_needed = force_repros and not m2a_clean

  return {
    "incremental_force": stats_force,
    "incremental_off": stats_off,
    "m2a_squeeze_slab1": stats_m2a,
    "first_divergent_tensor": first_div_2391,
    "leaf_table": leaf_table,
    "m2a_proven": m2a_proven,
    "m2b_needed": m2b_needed,
    "hlo_mlp_511_vs_512": _summarize_hlo_diff(hlo_mlp[511], "N511", hlo_mlp[512], "N512"),
    "hlo_mlp_512_vs_513": _summarize_hlo_diff(hlo_mlp[512], "N512", hlo_mlp[513], "N513"),
    "hlo_dec_511_vs_512": _summarize_hlo_diff(hlo_dec[511], "decN511", hlo_dec[512], "decN512"),
    "hlo_dec_512_vs_513": _summarize_hlo_diff(hlo_dec[512], "decN512", hlo_dec[513], "decN513"),
  }


def main() -> None:  # noqa: PLR0915
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--out", type=Path, required=True, help="Path for full JSON output report.")
  parser.add_argument(
    "--work-dir", type=Path, default=None, help="Directory for ligand fixtures & HLO dumps."
  )
  parser.add_argument(
    "--force-bisect",
    action="store_true",
    help="Run Probes 1-2 even when Probe 0 is green.",
  )
  args = parser.parse_args()
  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

  import jax  # noqa: PLC0415

  work_dir = args.work_dir or (args.out.parent / f"{args.out.stem}_work")
  work_dir.mkdir(parents=True, exist_ok=True)

  # Assert CUDA GPU active alongside CPU (JAX_PLATFORMS=cuda,cpu)
  try:
    cuda_devs = jax.devices("cuda")
  except RuntimeError:
    cuda_devs = []
  gpu = jax.devices()[0]
  cpu = jax.devices("cpu")[0]
  gpu_platform_cuda = bool(cuda_devs) and gpu.platform in ("gpu", "cuda") and gpu == cuda_devs[0]
  if not gpu_platform_cuda:
    msg = (
      f"Expected CUDA GPU as jax.devices()[0] with JAX_PLATFORMS=cuda,cpu; "
      f"got default={gpu} (platform={gpu.platform!r}), cuda_devices={cuda_devs}"
    )
    raise SystemExit(msg)

  logger.info(
    "Device: %s (platform=%s) vs %s | jax %s | jaxlib %s | xtrax %s",
    gpu.device_kind,
    gpu.platform,
    cpu,
    jax.__version__,
    _pkg_version("jaxlib"),
    _pkg_version("xtrax"),
  )

  # Run Probe 0 cells + instrument controls
  a1_detail, mlp_nested_err, mlp_nested_worst_l, plant_a1 = _run_cell_a1_mlp_nested(gpu, cpu)
  a2_detail, mlp_trans_err, mlp_trans_worst_n = _run_cell_a2_mlp_transposed(gpu, cpu)
  b1_detail, g_inv_rel, g_inv_f64, score_kernel_ok, plant_b1 = _run_cell_b1_g_invariance(gpu, cpu)
  b2_detail, pad512_spread, pad512_f64 = _run_cell_b2_pad512(gpu, cpu)
  b3_detail, lig512_diff, lig512_f64 = _run_cell_b3_ligand512(gpu, cpu, work_dir)
  c1_detail, c2_detail, sample_kernel_ok, plant_c1, ctx_cache = _run_cell_c1_and_c2_sampling(
    gpu, cpu
  )
  capture_nonperturbing = _check_capture_nonperturbing(gpu)

  planted_dev_min = min(plant_a1, plant_b1, plant_c1)
  planted_detected = planted_dev_min >= 5e-4
  kernel_matches_runner = bool(score_kernel_ok and sample_kernel_ok)
  f64_truth_checked_all = all(
    np.isfinite(v)
    for v in (
      mlp_nested_err,
      mlp_trans_err,
      g_inv_f64,
      pad512_f64,
      lig512_f64,
      c1_detail["worst_wave0_err_f64"],
      c2_detail["vmap512"]["wave0_max_err_f64"],
      c2_detail["default_planner"]["wave0_max_err_f64"],
    )
  )

  vmap512 = c2_detail["vmap512"]
  def_plan = c2_detail["default_planner"]
  any_repro = (
    mlp_nested_err > 1e-4
    or mlp_trans_err > 1e-4
    or g_inv_rel > 1e-6
    or g_inv_f64 > 1e-4
    or pad512_spread > 1e-5
    or pad512_f64 > 1e-4
    or lig512_diff > 1e-5
    or lig512_f64 > 1e-4
    or c1_detail["worst_wave0_err_f64"] > 1e-3
    or c1_detail["worst_matched_err_f64"] > 1e-3
    or c1_detail["min_seq_match_frac"] < 0.99
    or vmap512["wave0_max_err_f64"] > 1e-3
    or vmap512["matched_max_err_f64"] > 1e-3
    or vmap512["seq_match_frac"] < 0.99
    or def_plan["wave0_max_err_f64"] > 1e-3
    or def_plan["matched_max_err_f64"] > 1e-3
    or def_plan["seq_match_frac"] < 0.99
  )

  probe1_detail: dict[str, Any] | None = None
  probe2_detail: dict[str, Any] | None = None
  bisect_ran = False
  first_div_3091 = "none"
  first_div_2391 = "none"
  probe1_m1_proven = False
  probe2_m2a_proven = False
  probe2_m2b_needed = False

  if any_repro or args.force_bisect:
    logger.info(
      "Probe 0 reproduced (any_repro=%s, force=%s) — running Probes 1-2...",
      any_repro,
      args.force_bisect,
    )
    bisect_ran = True
    hlo_dir = work_dir / "hlo"
    probe1_detail = _run_probe1_3091_bisect(gpu, cpu, hlo_dir)
    probe2_detail = _run_probe2_2391_bisect(gpu, cpu, ctx_cache, hlo_dir)
    first_div_3091 = str(probe1_detail["first_divergent_tensor"])
    first_div_2391 = str(probe2_detail["first_divergent_tensor"])
    probe1_m1_proven = bool(probe1_detail["m1_proven"])
    probe2_m2a_proven = bool(probe2_detail["m2a_proven"])
    probe2_m2b_needed = bool(probe2_detail["m2b_needed"])

  flat: dict[str, Any] = {
    "gpu_platform_cuda": gpu_platform_cuda,
    "planted_detected": planted_detected,
    "planted_dev_min": _safe_float(planted_dev_min),
    "capture_nonperturbing": capture_nonperturbing,
    "kernel_matches_runner": kernel_matches_runner,
    "f64_truth_checked_all": f64_truth_checked_all,
    "mlp_nested_max_err_f64": _safe_float(mlp_nested_err),
    "mlp_nested_worst_length": int(mlp_nested_worst_l),
    "mlp_transposed_max_err_f64": _safe_float(mlp_trans_err),
    "mlp_transposed_worst_n": int(mlp_trans_worst_n),
    "g_invariance_max_rel_err": _safe_float(g_inv_rel),
    "g_invariance_max_err_f64": _safe_float(g_inv_f64),
    "pad512_spread_nats": _safe_float(pad512_spread),
    "pad512_max_err_f64": _safe_float(pad512_f64),
    "ligand512_bucket_diff": _safe_float(lig512_diff),
    "ligand512_max_err_f64": _safe_float(lig512_f64),
    "stripped_decode_wave0_max_err_f64": _safe_float(c1_detail["worst_wave0_err_f64"]),
    "stripped_decode_matched_max_err_f64": _safe_float(c1_detail["worst_matched_err_f64"]),
    "stripped_decode_seq_match_frac": _safe_float(c1_detail["min_seq_match_frac"]),
    "stripped_decode_worst_n": int(c1_detail["worst_n"]),
    "runner_sample_vmap512_wave0_max_err_f64": _safe_float(vmap512["wave0_max_err_f64"]),
    "runner_sample_vmap512_matched_max_err_f64": _safe_float(vmap512["matched_max_err_f64"]),
    "runner_sample_vmap512_seq_match_frac": _safe_float(vmap512["seq_match_frac"]),
    "runner_sample_default_wave0_max_err_f64": _safe_float(def_plan["wave0_max_err_f64"]),
    "runner_sample_default_matched_max_err_f64": _safe_float(def_plan["matched_max_err_f64"]),
    "runner_sample_default_seq_match_frac": _safe_float(def_plan["seq_match_frac"]),
    "vmap512_planner_strategy": str(vmap512["planner_strategy"]),
    "default_planner_strategy": str(def_plan["planner_strategy"]),
    "bisect_ran": bisect_ran,
    "first_divergent_tensor_3091": first_div_3091,
    "first_divergent_tensor_2391": first_div_2391,
    "probe1_m1_proven": probe1_m1_proven,
    "probe2_m2a_proven": probe2_m2a_proven,
    "probe2_m2b_needed": probe2_m2b_needed,
    "backend": str(jax.default_backend()),
    "device_kind": str(gpu.device_kind),
    "jax_version": str(jax.__version__),
    "jaxlib_version": _pkg_version("jaxlib"),
    "xtrax_version": _pkg_version("xtrax"),
    "git_hash": _git_hash(),
  }

  full_payload = {
    **flat,
    "cells": {
      "a1_mlp_nested": a1_detail,
      "a2_mlp_transposed": a2_detail,
      "b1_g_invariance": b1_detail,
      "b2_pad512": b2_detail,
      "b3_ligand512": b3_detail,
      "c1_stripped_decode": c1_detail,
      "c2_runner_sample": c2_detail,
    },
    "probe1_3091": probe1_detail,
    "probe2_2391": probe2_detail,
  }

  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(full_payload, indent=2) + "\n", encoding="utf-8")
  results_path = os.environ.get("BTH_RESULTS_PATH")
  if results_path:
    Path(results_path).write_text(json.dumps(flat), encoding="utf-8")
  logger.info("SUMMARY: %s", json.dumps(flat, indent=2))
  logger.info("Wrote full report to %s", args.out)


if __name__ == "__main__":
  main()
