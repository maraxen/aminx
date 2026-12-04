#!/usr/bin/env python3
"""Pre-registered LigandMPNN multichain cross-chain positional encoding parity harness.

Compares ``aminx.host.runner.score`` against Dauparas's pristine PyTorch LigandMPNN/ProteinMPNN
reference on frozen Wave-1 multichain contexts (``ligand_reac1_reac``, ``ligand_1LVB_A``,
``protein_reac1_reac``), plus a ``ligand_off`` negative control on ligand strata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

MPNN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
DEFAULT_STRATA = ("ligand_reac1_reac", "ligand_1LVB_A", "protein_reac1_reac")
DEFAULT_PLAN_DIR = Path(
  "/home/solab/scratch/wave1_parity055_261203/repo/outputs/wave1_aminx055_reference_parity/plan",
)
DEFAULT_REFERENCE_ROOT = Path("/home/solab/bv/ref/LigandMPNN")

PINNED_SHA256: dict[str, str] = {
  "model_utils.py": "5ad8f6992f83cdd1c97103e19c80833afff2bff201662a23bcb06eae669f0f95",
  "data_utils.py": "a39c4674977786f9fa697f962d4e91ec79989ede30a79ad389d698291d0484c8",
  "model_params/ligandmpnn_v_32_020_25.pt": (
    "42caaa5cdb380867d2b31c30de4ab53ea89171279b3a0732ddf94bc4d3cb6981"
  ),
  "model_params/proteinmpnn_v_48_020.pt": (
    "c9cb4a671d79604111231f8dbfc7c590e06f1197453b7a6854ac6661a642f5bd"
  ),
}

SCORE_MAX_ABS_BAR = 0.10
SCORE_MEDIAN_ABS_BAR = 0.01
SCORE_PEARSON_MIN_BAR = 0.999


def sha256_file(path: Path) -> str:
  """Return hex SHA-256 digest of a file."""
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for block in iter(lambda: handle.read(1 << 20), b""):
      digest.update(block)
  return digest.hexdigest()


def verify_reference_pins(reference_root: Path) -> None:
  """Verify pinned SHA-256 digests of the Dauparas reference source and weights."""
  for rel_path, expected in PINNED_SHA256.items():
    target = reference_root / rel_path
    if not target.exists():
      raise SystemExit(f"Pinned reference file missing: {target}")
    actual = sha256_file(target)
    if actual != expected:
      raise SystemExit(
        f"Reference file sha256 mismatch for {target}: got {actual}, expected {expected}",
      )


def order_to_ar_mask(order: np.ndarray) -> np.ndarray:
  """Build causal AR mask where mask[i, j] = 1 iff j is decoded strictly before i."""
  length = len(order)
  rank = np.empty(length, dtype=np.int64)
  rank[order] = np.arange(length)
  return (rank[None, :] < rank[:, None]).astype(np.float32)


def log_softmax(logits: np.ndarray) -> np.ndarray:
  """Compute stable log-softmax along the last axis in float64, returned as float32."""
  x = logits.astype(np.float64)
  x = x - x.max(axis=-1, keepdims=True)
  return (x - np.log(np.exp(x).sum(axis=-1, keepdims=True))).astype(np.float32)


def _check_gpu_allowed(device_mode: str, gpu_index: int) -> None:
  if device_mode == "gpu" and gpu_index == 3:
    raise SystemExit("Refusing --gpu-index 3: GPU 3 is reserved for another user.")


def _subprocess_env(device_mode: str, gpu_index: int) -> dict[str, str]:
  _check_gpu_allowed(device_mode, gpu_index)
  env = dict(os.environ)
  if device_mode == "gpu":
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    env["JAX_PLATFORMS"] = "cuda"
  else:
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
  return env


def _worker_ref(payload_path: Path, out_dir: Path) -> int:
  """Run PyTorch reference scoring for all selected units inside the ref Python env."""
  import torch

  payload = json.loads(payload_path.read_text())
  reference_root = Path(payload["reference_root"])
  plan_dir = Path(payload["plan_dir"])
  units = payload["units"]
  verify_reference_pins(reference_root)

  sys.path.insert(0, str(reference_root))
  import data_utils
  import model_utils

  results_meta: dict[str, str] = {}
  for unit in units:
    ctx = np.load(plan_dir / unit["ctx"])
    orders = np.load(plan_dir / unit["orders_npz"])
    length = int(unit["length"])
    ckpt = torch.load(
      reference_root / "model_params" / unit["ckpt_file"],
      map_location="cpu",
      weights_only=False,
    )
    atom_context_num = int(ckpt["atom_context_num"]) if unit["model_type"] == "ligand_mpnn" else 1
    model = model_utils.ProteinMPNN(
      node_features=128,
      edge_features=128,
      hidden_dim=128,
      num_encoder_layers=3,
      num_decoder_layers=3,
      k_neighbors=int(ckpt["num_edges"]),
      device="cpu",
      atom_context_num=atom_context_num,
      model_type=unit["model_type"],
      ligand_mpnn_use_side_chain_context=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to("cpu").eval()

    lp_by_order: dict[str, list[np.ndarray]] = {"order1": [], "order2": []}
    for k, seq in enumerate(unit["sequences"]):
      tokens = np.array([MPNN_ALPHABET.index(c) for c in seq], dtype=np.int64)
      for name, key in (("order1", "orders"), ("order2", "orders2")):
        order = orders[key][k].astype(np.int64)
        randn = np.zeros((1, length), dtype=np.float32)
        randn[0, order] = np.arange(1, length + 1, dtype=np.float32)
        inp = {
          "X": torch.tensor(np.asarray(ctx["X"]), dtype=torch.float32),
          "mask": torch.tensor(np.asarray(ctx["mask"]), dtype=torch.float32),
          "S": torch.tensor(tokens, dtype=torch.long),
          "R_idx": torch.tensor(np.asarray(ctx["R_idx"]), dtype=torch.long),
          "chain_labels": torch.tensor(np.asarray(ctx["chain_labels"]), dtype=torch.long),
          "chain_mask": torch.ones((length,), dtype=torch.float32),
        }
        if unit["model_type"] == "ligand_mpnn":
          inp.update(
            {
              "Y": torch.tensor(np.asarray(ctx["Y"]), dtype=torch.float32),
              "Y_t": torch.tensor(np.asarray(ctx["Y_t"]), dtype=torch.long),
              "Y_m": torch.tensor(np.asarray(ctx["Y_m"]), dtype=torch.float32),
            },
          )
        fd = data_utils.featurize(
          inp,
          cutoff_for_score=8.0,
          use_atom_context=True,
          number_of_ligand_atoms=atom_context_num,
          model_type=unit["model_type"],
        )
        fd.update(
          {
            "batch_size": 1,
            "randn": torch.tensor(randn),
            "symmetry_residues": [[]],
            "symmetry_weights": [[]],
          },
        )
        with torch.no_grad():
          res = model.score(fd, use_sequence=True)
        if not np.array_equal(res["decoding_order"][0].numpy(), order):
          raise SystemExit(
            f"Reference decoding order mismatch in {unit['stratum']} seq {k} ({name})",
          )
        lp_by_order[name].append(res["log_probs"][0].numpy())

    out_npz = out_dir / f"ref_{unit['stratum']}.npz"
    np.savez_compressed(
      out_npz,
      logp_order1=np.stack(lp_by_order["order1"]).astype(np.float32),
      logp_order2=np.stack(lp_by_order["order2"]).astype(np.float32),
    )
    results_meta[unit["stratum"]] = str(out_npz)

  (out_dir / "ref_manifest.json").write_text(json.dumps(results_meta, indent=2))
  return 0


def _worker_aminx(payload_path: Path, out_dir: Path) -> int:
  """Run aminx.host.runner.score for all selected units inside the aminx Python env."""
  import importlib.metadata as md

  import jax

  from aminx.host import runner
  from aminx.run.specs import ScoringSpecification

  payload = json.loads(payload_path.read_text())
  plan_dir = Path(payload["plan_dir"])
  units = payload["units"]
  expected_version = payload.get("expected_aminx_version")

  aminx_version = md.version("aminx")
  if expected_version and aminx_version != expected_version:
    raise SystemExit(
      f"aminx version mismatch: got {aminx_version!r}, expected {expected_version!r}",
    )
  jax_backend = jax.default_backend()

  unit_files: dict[str, dict[str, str]] = {}
  for unit in units:
    orders = np.load(plan_dir / unit["orders_npz"])["orders"].astype(np.int64)
    n_seq = len(unit["sequences"])
    length = int(unit["length"])
    masks = np.stack([order_to_ar_mask(o) for o in orders])
    seqs = list(unit["sequences"])

    variants = ["main"] + (["ligand_off"] if unit["ligand_on"] else [])
    variant_paths: dict[str, str] = {}
    for variant in variants:
      lig = bool(unit["ligand_on"]) and (variant != "ligand_off")
      spec = ScoringSpecification(
        inputs=[unit["structure"]],
        sequences_to_score=seqs,
        checkpoint_id=unit["checkpoint"],
        max_length=512,
        ar_masks=masks,
        return_logits=True,
        backbone_noise=0.0,
        ligand_conditioning=lig,
        ligand_context_path=unit["ligand_npz"] if lig else None,
      )
      res = runner.score(spec)
      lg = np.asarray(res["logits"])
      if lg.shape[:3] != (1, n_seq, n_seq) or lg.shape[-1] != 21:
        raise SystemExit(f"Unexpected logits shape {lg.shape} for {unit['stratum']} ({variant})")
      diag = np.stack([lg[0, k, k, :length, :] for k in range(n_seq)])
      out_npz = out_dir / f"aminx_{unit['stratum']}__{variant}.npz"
      np.savez_compressed(out_npz, logp=log_softmax(diag))
      variant_paths[variant] = str(out_npz)
    unit_files[unit["stratum"]] = variant_paths

  manifest = {
    "aminx_version": aminx_version,
    "jax_backend": jax_backend,
    "units": unit_files,
  }
  (out_dir / "aminx_manifest.json").write_text(json.dumps(manifest, indent=2))
  return 0


def _pick_actual_token_logp(logp: np.ndarray, tokens: np.ndarray) -> np.ndarray:
  return np.take_along_axis(logp, tokens[..., None], axis=-1)[..., 0]


def _compute_stratum_metrics(
  aminx_lp: np.ndarray,
  ref_lp1: np.ndarray,
  ref_lp2: np.ndarray,
  tokens: np.ndarray,
  fixed_idx: np.ndarray,
  designable_idx: np.ndarray,
  ctl_ligand_off_lp: np.ndarray | None,
) -> dict[str, float | bool | None]:
  a = _pick_actual_token_logp(aminx_lp, tokens)
  r1 = _pick_actual_token_logp(ref_lp1, tokens)
  r2 = _pick_actual_token_logp(ref_lp2, tokens)
  diff = np.abs(a - r1)
  metrics: dict[str, float | bool | None] = {
    "max_abs_all": float(diff.max()),
    "max_abs_fixed": float(diff[:, fixed_idx].max()),
    "max_abs_designable": float(diff[:, designable_idx].max()),
    "median_abs_all": float(np.median(diff)),
    "pearson_all": float(np.corrcoef(a.ravel(), r1.ravel())[0, 1]),
    "order_null_median": float(np.median(np.abs(r1 - r2))),
    "order_null_median_designable": float(np.median(np.abs(r1 - r2)[:, designable_idx])),
    "ctl_ligand_off_max_abs": None,
    "ctl_ligand_off_detected": None,
  }
  if ctl_ligand_off_lp is not None:
    ctl = _pick_actual_token_logp(ctl_ligand_off_lp, tokens)
    ctl_diff = np.abs(ctl - r1)
    ctl_max_all = float(ctl_diff.max())
    ctl_max_des = float(ctl_diff[:, designable_idx].max())
    ctl_med_des = float(np.median(ctl_diff[:, designable_idx]))
    ctl_pearson_des = float(
      np.corrcoef(ctl[:, designable_idx].ravel(), r1[:, designable_idx].ravel())[0, 1],
    )
    metrics["ctl_ligand_off_max_abs"] = ctl_max_all
    metrics["ctl_ligand_off_max_abs_designable"] = ctl_max_des
    metrics["ctl_ligand_off_detected"] = bool(
      ctl_max_des > SCORE_MAX_ABS_BAR
      or ctl_med_des > SCORE_MEDIAN_ABS_BAR
      or ctl_pearson_des < SCORE_PEARSON_MIN_BAR,
    )
  return metrics


def _run_local(args: argparse.Namespace) -> dict:
  _check_gpu_allowed(args.device_mode, args.gpu_index)
  verify_reference_pins(args.reference_root)

  units_doc = json.loads((args.plan_dir / "units.json").read_text())
  wanted = [s.strip() for s in args.strata.split(",") if s.strip()]
  by_stratum = {u["stratum"]: u for u in units_doc["units"] if u.get("leg") == "score"}
  missing = [s for s in wanted if s not in by_stratum]
  if missing:
    raise SystemExit(f"Requested strata missing from {args.plan_dir / 'units.json'}: {missing}")
  selected_units = [by_stratum[s] for s in wanted]

  args.out_dir.mkdir(parents=True, exist_ok=True)
  env = _subprocess_env(args.device_mode, args.gpu_index)
  script_path = Path(__file__).resolve()

  with tempfile.TemporaryDirectory(dir=args.out_dir, prefix="work_") as tmp:
    tmp_dir = Path(tmp)
    payload_path = tmp_dir / "payload.json"
    payload_path.write_text(
      json.dumps(
        {
          "plan_dir": str(args.plan_dir),
          "reference_root": str(args.reference_root),
          "expected_aminx_version": args.expected_aminx_version,
          "units": selected_units,
        },
      ),
    )
    subprocess.run(
      [
        args.ref_python,
        str(script_path),
        "--worker",
        "ref",
        "--payload",
        str(payload_path),
        "--work-dir",
        str(tmp_dir),
      ],
      check=True,
      env=env,
    )
    subprocess.run(
      [
        args.aminx_python,
        str(script_path),
        "--worker",
        "aminx",
        "--payload",
        str(payload_path),
        "--work-dir",
        str(tmp_dir),
      ],
      check=True,
      env=env,
    )

    ref_manifest = json.loads((tmp_dir / "ref_manifest.json").read_text())
    aminx_manifest = json.loads((tmp_dir / "aminx_manifest.json").read_text())

    per_stratum: dict[str, dict] = {}
    for unit in selected_units:
      stratum = unit["stratum"]
      ref_npz = np.load(ref_manifest[stratum])
      am_main = np.load(aminx_manifest["units"][stratum]["main"])
      ctl_off_path = aminx_manifest["units"][stratum].get("ligand_off")
      am_ctl = np.load(ctl_off_path) if ctl_off_path else None

      tokens = np.array(
        [[MPNN_ALPHABET.index(c) for c in seq] for seq in unit["sequences"]],
        dtype=np.int64,
      )
      fixed_idx = np.array(unit["fixed_idx"], dtype=np.int64)
      designable_idx = np.array(unit["designable_idx"], dtype=np.int64)

      per_stratum[stratum] = _compute_stratum_metrics(
        am_main["logp"],
        ref_npz["logp_order1"],
        ref_npz["logp_order2"],
        tokens,
        fixed_idx,
        designable_idx,
        am_ctl["logp"] if am_ctl is not None else None,
      )

  ligand_rows = {s: m for s, m in per_stratum.items() if s.startswith("ligand")}
  bth = {
    "jax_backend": str(aminx_manifest["jax_backend"]),
    "aminx_version": str(aminx_manifest["aminx_version"]),
    "n_strata": len(per_stratum),
    "ligand_reac1_max_abs_all": float(
      per_stratum.get("ligand_reac1_reac", {}).get("max_abs_all", -1.0),
    ),
    "ligand_1lvb_max_abs_all": float(per_stratum.get("ligand_1LVB_A", {}).get("max_abs_all", -1.0)),
    "protein_reac1_max_abs_all": float(
      per_stratum.get("protein_reac1_reac", {}).get("max_abs_all", -1.0),
    ),
    "ligand_max_abs_all_worst": float(
      max((m["max_abs_all"] for m in ligand_rows.values()), default=-1.0),
    ),
    "ligand_max_abs_fixed_worst": float(
      max((m["max_abs_fixed"] for m in ligand_rows.values()), default=-1.0),
    ),
    "ligand_max_abs_designable_worst": float(
      max((m["max_abs_designable"] for m in ligand_rows.values()), default=-1.0),
    ),
    "ligand_pearson_min": float(
      min((m["pearson_all"] for m in ligand_rows.values()), default=-1.0),
    ),
    "order_null_median_min": float(
      min((m["order_null_median"] for m in per_stratum.values()), default=-1.0),
    ),
    "ctl_ligand_off_detected": int(
      sum(1 for m in ligand_rows.values() if m["ctl_ligand_off_detected"] is True),
    ),
  }
  summary = {"bth": bth, "strata": per_stratum}
  (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
  return summary


def _run_titanix(args: argparse.Namespace) -> dict:
  _check_gpu_allowed(args.device_mode, args.gpu_index)
  remote_dir = args.remote_out_dir or (
    str(args.out_dir)
    if str(args.out_dir).startswith("/home/solab/")
    else f"/tmp/ligandmpnn_multichain_parity_{int(time.time())}_{os.getpid()}"
  )
  script_path = Path(__file__).resolve()
  subprocess.run(["ssh", args.ssh_host, f"mkdir -p {shlex.quote(remote_dir)}"], check=True)
  remote_script = f"{remote_dir}/run_parity.py"
  subprocess.run(["scp", str(script_path), f"{args.ssh_host}:{remote_script}"], check=True)

  remote_cmd_parts = [
    args.aminx_python,
    remote_script,
    "--mode",
    "local",
    "--plan-dir",
    str(args.plan_dir),
    "--out-dir",
    remote_dir,
    "--strata",
    args.strata,
    "--reference-root",
    str(args.reference_root),
    "--ref-python",
    args.ref_python,
    "--aminx-python",
    args.aminx_python,
    "--device-mode",
    args.device_mode,
    "--gpu-index",
    str(args.gpu_index),
  ]
  if args.expected_aminx_version:
    remote_cmd_parts.extend(["--expected-aminx-version", args.expected_aminx_version])

  env_prefix = (
    f"CUDA_VISIBLE_DEVICES={args.gpu_index} JAX_PLATFORMS=cuda"
    if args.device_mode == "gpu"
    else "CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu"
  )
  remote_shell = f"{env_prefix} {shlex.join(remote_cmd_parts)}"
  proc = subprocess.run(
    ["ssh", args.ssh_host, remote_shell],
    check=True,
    text=True,
    capture_output=True,
  )
  args.out_dir.mkdir(parents=True, exist_ok=True)
  local_summary = args.out_dir / "summary.json"
  subprocess.run(
    ["scp", f"{args.ssh_host}:{remote_dir}/summary.json", str(local_summary)],
    check=True,
  )
  summary = json.loads(local_summary.read_text())
  if not summary and proc.stdout:
    for line in proc.stdout.splitlines():
      if line.startswith("BTH_SUMMARY_JSON:"):
        summary = json.loads(line.removeprefix("BTH_SUMMARY_JSON:"))
        local_summary.write_text(json.dumps(summary, indent=2))
        break
  return summary


def main() -> int:
  """CLI entrypoint."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--worker", choices=("ref", "aminx"), default=None)
  parser.add_argument("--payload", type=Path, default=None)
  parser.add_argument("--work-dir", type=Path, default=None)
  parser.add_argument("--mode", choices=("local", "titanix"), default="local")
  parser.add_argument("--plan-dir", type=Path, default=DEFAULT_PLAN_DIR)
  parser.add_argument("--out-dir", type=Path, default=Path("outputs/ligandmpnn_multichain_parity"))
  parser.add_argument("--remote-out-dir", default=None)
  parser.add_argument("--ssh-host", default="titanix")
  parser.add_argument("--strata", default=",".join(DEFAULT_STRATA))
  parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT)
  parser.add_argument("--ref-python", default=sys.executable)
  parser.add_argument("--aminx-python", default=sys.executable)
  parser.add_argument("--expected-aminx-version", default=None)
  parser.add_argument("--device-mode", choices=("gpu", "cpu"), default="gpu")
  parser.add_argument("--gpu-index", type=int, default=0)
  args = parser.parse_args()

  if args.worker == "ref":
    if args.payload is None or args.work_dir is None:
      raise SystemExit("--worker ref requires --payload and --work-dir")
    return _worker_ref(args.payload, args.work_dir)
  if args.worker == "aminx":
    if args.payload is None or args.work_dir is None:
      raise SystemExit("--worker aminx requires --payload and --work-dir")
    return _worker_aminx(args.payload, args.work_dir)

  summary = _run_titanix(args) if args.mode == "titanix" else _run_local(args)
  bth_payload = summary["bth"]
  print(f"BTH_SUMMARY_JSON:{json.dumps(summary)}")
  bth_results_path = os.environ.get("BTH_RESULTS_PATH")
  if bth_results_path:
    Path(bth_results_path).write_text(json.dumps(bth_payload))
  return 0


if __name__ == "__main__":
  sys.exit(main())
