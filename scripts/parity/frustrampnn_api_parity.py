"""API-layer parity of ``aminx.host.runner.score`` for FrustraMPNN on 1ubq.

Governed by scripts/parity/frustrampnn_api_parity.bth.toml and the declaration
scripts/parity/frustrampnn_1ubq_api.parity.bth.toml. The owner-stated float32
band (atol=1e-4, rtol=1e-4) is fixed here and is not fit to a measurement.

The clean arm calls ``runner.score`` on the default registry checkpoint and
reads ``FrustraMPNNDriver.weight_provenance`` from the registered driver. The
negative control deserialises that pinned archive, scales one output-layer
weight by 1.01, and scores the unpinned override. A pass requires the entry
point to have run, the provenance to be the registry pin, the clean scores to
lie inside the band, and the control to fall outside it.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

# Force float32 before JAX is imported. frustrampnn_parity_v2 enables x64 at
# import; callers re-assert x64 off after that import.
os.environ["JAX_ENABLE_X64"] = "0"

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "src", Path(__file__).resolve().parent):
  if str(_p) not in sys.path:
    sys.path.insert(0, str(_p))

log = logging.getLogger("frustrampnn_api_parity")

ATOL = 1e-4
RTOL = 1e-4
OUTPUT_WEIGHT_SCALE = 1.01
ORACLE_ARRAY = "frustration_scores"

PASS_KEYS = (
  "s8_ran",
  "provenance_pinned",
  "provenance_sha_matches",
  "in_band",
  "control_failed",
)


def max_abs_diff(ours: np.ndarray, reference: np.ndarray) -> float:
  """Largest absolute elementwise difference, computed in float64."""
  diff = np.abs(np.asarray(ours, dtype=np.float64) - np.asarray(reference, dtype=np.float64))
  return float(np.max(diff))


def within_owner_band(
  ours: np.ndarray,
  reference: np.ndarray,
  *,
  atol: float = ATOL,
  rtol: float = RTOL,
) -> bool:
  """Return whether every element satisfies ``abs(a-b) <= atol + rtol * abs(b)``."""
  ours64 = np.asarray(ours, dtype=np.float64)
  ref64 = np.asarray(reference, dtype=np.float64)
  if ours64.shape != ref64.shape:
    return False
  diff = np.abs(ours64 - ref64)
  return bool(np.all(diff <= (atol + rtol * np.abs(ref64))))


def scale_output_weight(model: Any, scale: float = OUTPUT_WEIGHT_SCALE) -> Any:  # noqa: ANN401
  """Scale ``both_out.layers[2].weight`` by ``scale`` and return the new tree."""
  import equinox as eqx  # noqa: PLC0415
  import jax.numpy as jnp  # noqa: PLC0415

  weight = model.both_out.layers[2].weight
  scaled = weight * jnp.asarray(scale, dtype=weight.dtype)
  return eqx.tree_at(lambda m: m.both_out.layers[2].weight, model, scaled)


def write_eqx_zst(model: Any, dest: Path, manifest: dict[str, Any]) -> None:  # noqa: ANN401
  """Serialise ``model`` to ``dest`` and write a sibling manifest whose sha matches."""
  import equinox as eqx  # noqa: PLC0415
  import zstandard as zstd  # noqa: PLC0415

  buffer = io.BytesIO()
  eqx.tree_serialise_leaves(buffer, model)
  payload = zstd.ZstdCompressor().compress(buffer.getvalue())
  dest.parent.mkdir(parents=True, exist_ok=True)
  dest.write_bytes(payload)
  updated = dict(manifest)
  updated["artifact_sha256"] = hashlib.sha256(payload).hexdigest()
  manifest_path = dest.with_name(dest.name.removesuffix(".eqx.zst") + ".manifest.json")
  manifest_path.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")


def build_perturbed_archive(
  archive: Path,
  dest_dir: Path,
  *,
  scale: float = OUTPUT_WEIGHT_SCALE,
) -> Path:
  """Deserialise a pinned ``.eqx.zst``, scale one output weight, and rewrite it.

  The sibling manifest is copied and its ``artifact_sha256`` is replaced with the
  digest of the new archive, which is what ``load_frustra_mpnn_eqx`` checks.
  """
  from aminx.families.frustra_mpnn.weights import load_frustra_mpnn_eqx  # noqa: PLC0415

  model = load_frustra_mpnn_eqx(archive, dtype="float32")
  perturbed = scale_output_weight(model, scale)
  source_manifest_path = archive.with_name(archive.name.removesuffix(".eqx.zst") + ".manifest.json")
  manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
  dest_name = archive.name.removesuffix(".eqx.zst") + ".perturbed.eqx.zst"
  dest = dest_dir / dest_name
  write_eqx_zst(perturbed, dest, manifest)
  return dest


def _force_float32() -> None:
  """Turn JAX x64 off. Safe to call again after a module import that turned it on."""
  os.environ["JAX_ENABLE_X64"] = "0"
  import jax  # noqa: PLC0415

  jax.config.update("jax_enable_x64", val=False)


def _vehicle() -> Any:  # noqa: ANN401
  """Import the v1 vehicle and put JAX back into float32."""
  import frustrampnn_parity_v2 as vehicle  # noqa: PLC0415

  _force_float32()
  return vehicle


def verify_oracle_fixture(oracle_dir: Path, pinned_dumps_path: Path) -> tuple[str, Path]:
  """Check the oracle npz against the pinned dumps record the way v1 does.

  The checkpoint-file half of ``verify_anti_self_trust`` belongs to the model-layer
  record. This check keeps that function's oracle half: the stem must be in the
  pinned dumps file, the checkpoint registry must carry the same digest, and the
  npz bytes must hash to it.
  """
  vehicle = _vehicle()
  stem = vehicle.ORACLE_STEM
  if not pinned_dumps_path.is_file():
    msg = f"Pinned dumps file not found: {pinned_dumps_path} (refusing to self-trust)"
    raise RuntimeError(msg)
  pinned = json.loads(pinned_dumps_path.read_text(encoding="utf-8"))
  if stem not in pinned and f"{stem}.npz" not in pinned:
    msg = f"{stem}: missing from pinned-dumps file {pinned_dumps_path} (refusing to self-trust)"
    raise RuntimeError(msg)
  expected = pinned.get(stem) or pinned.get(f"{stem}.npz")

  registry_path = _REPO_ROOT / "tests" / "knob_gate" / "checkpoint_registry.json"
  if not registry_path.is_file():
    msg = f"Checkpoint registry not found: {registry_path} (refusing to self-trust)"
    raise RuntimeError(msg)
  registry = json.loads(registry_path.read_text(encoding="utf-8"))
  entries = registry.get("entries")
  if not entries:
    msg = f"Checkpoint registry {registry_path} contains no entries (refusing to self-trust)"
    raise RuntimeError(msg)
  reg_oracle_sha = next(
    (entry.get("sha256") for entry in entries if stem in entry.get("artifact_path", "")),
    None,
  )
  if reg_oracle_sha is None:
    msg = f"Oracle dump {stem} missing from checkpoint registry {registry_path} (refusing to self-trust)"
    raise RuntimeError(msg)
  if reg_oracle_sha != expected:
    msg = (
      f"Checkpoint registry sha256 ({reg_oracle_sha}) does not match "
      f"pinned dumps sha256 ({expected}) (refusing to self-trust)"
    )
    raise RuntimeError(msg)

  candidates = [
    oracle_dir / f"{stem}.npz",
    _REPO_ROOT / "tests" / "data" / "fixtures" / f"{stem}.npz",
  ]
  npz_file = next((path for path in candidates if path.is_file()), None)
  if npz_file is None:
    msg = f"Oracle dump {stem}.npz not found in candidate paths (refusing to self-trust)"
    raise RuntimeError(msg)
  oracle_sha = vehicle.sha256_file(npz_file)
  if oracle_sha != expected:
    msg = (
      f"Oracle dump SHA256 mismatch for {npz_file}: "
      f"computed {oracle_sha} != pinned {expected} (refusing to self-trust)"
    )
    raise RuntimeError(msg)
  return str(oracle_sha), npz_file


def _load_oracle_array(npz_file: Path) -> np.ndarray:
  with np.load(npz_file) as dump:
    if ORACLE_ARRAY not in dump.files:
      msg = f"{npz_file} has no {ORACLE_ARRAY} array"
      raise RuntimeError(msg)
    return np.asarray(dump[ORACLE_ARRAY])


def _frustration_scores(result: dict[str, Any]) -> np.ndarray:
  structures = result.get("structures")
  if not isinstance(structures, dict) or "0" not in structures:
    msg = "runner.score result has no structures['0']"
    raise KeyError(msg)
  arrays = structures["0"].get("arrays")
  if not isinstance(arrays, dict) or ORACLE_ARRAY not in arrays:
    msg = f"runner.score result has no structures['0']['arrays'][{ORACLE_ARRAY!r}]"
    raise KeyError(msg)
  return np.asarray(arrays[ORACLE_ARRAY])


def _read_provenance() -> dict[str, Any]:
  """Read the registered FrustraMPNN driver's last weight provenance."""
  from aminx.families.frustra_mpnn.options import DEFAULT_CHECKPOINT_ID  # noqa: PLC0415
  from aminx.host.family_driver import FAMILY_DRIVERS  # noqa: PLC0415
  from aminx.io.weights import family_checkpoints  # noqa: PLC0415

  registry_sha = family_checkpoints()[DEFAULT_CHECKPOINT_ID].sha256
  driver = FAMILY_DRIVERS.get("frustrampnn")
  provenance = None if driver is None else getattr(driver, "weight_provenance", None)
  source = "" if provenance is None else str(provenance.source)
  hub_revision = ""
  sha256 = ""
  path = ""
  if provenance is not None:
    hub_revision = "" if provenance.hub_revision is None else str(provenance.hub_revision)
    sha256 = str(provenance.sha256)
    path = str(provenance.path)
  return {
    "source": source,
    "hub_revision": hub_revision,
    "sha256": sha256,
    "path": path,
    "registry_sha256": registry_sha,
    "provenance_pinned": provenance is not None and source != "unpinned",
    "provenance_sha_matches": sha256 == registry_sha and sha256 != "",
  }


def _score(
  pdb_path: Path,
  model_local_path: Path | None,
  compared_session: Any | None = None,  # noqa: ANN401
) -> dict[str, Any]:
  from aminx.host.runner import score as runner_score  # noqa: PLC0415

  kwargs: dict[str, Any] = {
    "inputs": str(pdb_path),
    "model_family": "frustrampnn",
    "output_kind": "frustration",
  }
  if model_local_path is not None:
    kwargs["model_local_path"] = model_local_path
  if compared_session is not None:
    # The entry is the aminx package function itself, so the code key has package scope.
    return compared_session.call(runner_score, **kwargs)
  return runner_score(**kwargs)


def _default_run_id() -> str:
  if env_id := os.environ.get("BTH_RUN_ID"):
    return env_id
  if bth_results := os.environ.get("BTH_RESULTS_PATH"):
    name = Path(bth_results).name
    if name.endswith(".bth-results.json"):
      stem = name.removesuffix(".bth-results.json")
      if stem:
        return stem
  return "frustrampnn-api-parity"


def parse_args() -> argparse.Namespace:
  """Parse command line arguments."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--oracle-dir",
    type=Path,
    default=_REPO_ROOT / "tests" / "data" / "fixtures",
    help="Directory containing the sealed oracle dump .npz.",
  )
  parser.add_argument(
    "--pinned-dumps",
    type=Path,
    default=_REPO_ROOT / "tests" / "knob_gate" / "frustrampnn_oracle_dumps.sha256.json",
    help="Path to the pinned sha256 JSON file.",
  )
  parser.add_argument(
    "--pdb",
    type=Path,
    default=_REPO_ROOT / "tests" / "data" / "1ubq.pdb",
    help="Structure passed to runner.score.",
  )
  parser.add_argument(
    "--out",
    type=Path,
    required=True,
    help="Destination path for the summary JSON.",
  )
  parser.add_argument(
    "--parity-store",
    type=Path,
    default=None,
    help="Optional bathos parity store directory for emitting cell_evidence.v1 bundles.",
  )
  parser.add_argument(
    "--parity-record",
    type=Path,
    default=None,
    help="Optional *.parity.bth.toml declaration paired with --parity-store.",
  )
  parser.add_argument(
    "--run-id",
    type=str,
    default=_default_run_id(),
    help="Run identifier recorded into cell_evidence.v1 manifests.",
  )
  return parser.parse_args()


def _emit_api_cell_evidence(
  *,
  parity_store: Path | None,
  parity_record: Path,
  run_id: str,
  oracle_npz_path: Path,
  pinned_dumps_path: Path,
  pdb_path: Path,
  scores: np.ndarray,
  compared_records: list[dict[str, Any]] | None,
) -> None:
  """Emit cell evidence for the api declaration through the v1 writer."""
  if compared_records is None:
    msg = "refusing to emit cell evidence: no compared-call records for the clean score"
    raise RuntimeError(msg)
  vehicle = _vehicle()
  vehicle._emit_ring0_cell_evidence(  # noqa: SLF001
    parity_store=parity_store,
    parity_record=parity_record,
    run_id=run_id,
    oracle_npz_path=oracle_npz_path,
    pinned_dumps_path=pinned_dumps_path,
    pdb_path=pdb_path,
    clean_outputs={"float32": {ORACLE_ARRAY: scores}},
    clean_compared_calls={"float32": compared_records},
  )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _compare(ours: np.ndarray, reference: np.ndarray) -> tuple[float, bool]:
  """Return ``(max_abs_diff, in_band)``. A shape mismatch is out of band."""
  if ours.shape != reference.shape:
    return 0.0, False
  return max_abs_diff(ours, reference), within_owner_band(ours, reference)


def run_checks(
  pdb_path: Path,
  reference: np.ndarray,
  compared_session: Any | None = None,  # noqa: ANN401
) -> dict[str, Any]:
  """Score the pinned checkpoint and the perturbed-archive control."""
  _force_float32()
  s8_ran = False
  score_error = ""
  clean_scores: np.ndarray | None = None
  try:
    clean_scores = _frustration_scores(_score(pdb_path, None, compared_session=compared_session))
    s8_ran = True
  except Exception as exc:
    score_error = f"{type(exc).__name__}: {exc}"
    log.exception("runner.score did not return frustration_scores")

  provenance = _read_provenance()
  log.info(
    "provenance: source=%s hub_revision=%s sha256=%s pinned=%s sha_matches=%s",
    provenance["source"],
    provenance["hub_revision"],
    provenance["sha256"],
    provenance["provenance_pinned"],
    provenance["provenance_sha_matches"],
  )

  if clean_scores is None:
    clean_diff, in_band = 0.0, False
  else:
    clean_diff, in_band = _compare(clean_scores, reference)
  log.info("s8_ran: %s", s8_ran)
  log.info("in_band: max_abs_diff=%.6e in_band=%s atol=%s rtol=%s", clean_diff, in_band, ATOL, RTOL)

  control_failed = False
  control_crashed = False
  control_error = ""
  control_diff = 0.0
  archive = provenance["path"]
  try:
    if not archive:
      msg = "no pinned archive path on the driver; refusing to invent a control"
      raise RuntimeError(msg)  # noqa: TRY301
    with tempfile.TemporaryDirectory(prefix="frustrampnn-api-control-") as tmp:
      perturbed = build_perturbed_archive(Path(archive), Path(tmp))
      _force_float32()
      control_scores = _frustration_scores(_score(pdb_path, perturbed))
    control_diff, control_in_band = _compare(control_scores, reference)
    control_failed = not control_in_band
  except Exception as exc:
    control_crashed = True
    control_error = f"{type(exc).__name__}: {exc}"
    log.exception("perturbed-archive control crashed")
  log.info(
    "control_failed: max_abs_diff=%.6e control_failed=%s crashed=%s",
    control_diff,
    control_failed,
    control_crashed,
  )

  passed = all(
    (
      s8_ran,
      provenance["provenance_pinned"],
      provenance["provenance_sha_matches"],
      in_band,
      control_failed,
    ),
  )
  return {
    "s8_ran": s8_ran,
    "provenance_source": provenance["source"],
    "provenance_hub_revision": provenance["hub_revision"],
    "provenance_sha256": provenance["sha256"],
    "registry_sha256": provenance["registry_sha256"],
    "provenance_pinned": provenance["provenance_pinned"],
    "provenance_sha_matches": provenance["provenance_sha_matches"],
    "max_abs_diff": clean_diff,
    "in_band": in_band,
    "atol": ATOL,
    "rtol": RTOL,
    "control_max_abs_diff": control_diff,
    "control_failed": control_failed,
    "control_crashed": control_crashed,
    "control_error": control_error,
    "score_error": score_error,
    "passed": passed,
    "_clean_scores": clean_scores,
  }


def main() -> int:
  """Score 1ubq through runner.score and record the api-layer parity payload."""
  args = parse_args()
  logging.basicConfig(level=logging.INFO, format="%(message)s")
  bth_results = os.environ.get("BTH_RESULTS_PATH")
  if not bth_results:
    log.error("BTH_RESULTS_PATH is unset; refusing to run without a bathos results path")
    return 2

  _force_float32()
  oracle_sha, npz_file = verify_oracle_fixture(args.oracle_dir, args.pinned_dumps)
  log.info("oracle_sha: pass sha256=%s path=%s", oracle_sha, npz_file)
  reference = _load_oracle_array(npz_file)

  # Compared calls wrap only the clean score, and only when evidence will be emitted.
  compared_call_cls: Any = None
  ours_frameworks: list[str] | None = None
  if args.parity_record is not None:
    vehicle = _vehicle()
    compared_call_cls = vehicle._require_bathos_compared_call()  # noqa: SLF001
    ours_frameworks = vehicle._ours_frameworks(args.parity_record)  # noqa: SLF001
  session_cm: Any = (
    compared_call_cls(side="ours", frameworks=ours_frameworks)
    if compared_call_cls is not None
    else contextlib.nullcontext(None)
  )
  with session_cm as session:
    outcome = run_checks(args.pdb, reference, compared_session=session)
  clean_compared_records = session.records if session is not None else None
  clean_scores = outcome.pop("_clean_scores")
  payload = {**outcome, "oracle_sha256": oracle_sha}
  passed = bool(payload["passed"])
  log.info(
    "summary: passed=%s s8_ran=%s provenance_pinned=%s provenance_sha_matches=%s in_band=%s control_failed=%s",
    passed,
    payload["s8_ran"],
    payload["provenance_pinned"],
    payload["provenance_sha_matches"],
    payload["in_band"],
    payload["control_failed"],
  )

  _write_json(args.out, payload)
  log.info("Wrote summary to %s", args.out)
  _write_json(Path(bth_results), payload)
  log.info("Wrote BTH results payload to %s", bth_results)

  if args.parity_store is not None or args.parity_record is not None:
    if args.parity_record is None:
      msg = "--parity-record is required when --parity-store is set"
      raise RuntimeError(msg)
    if not s8_arrays_ready(clean_scores, payload["s8_ran"]):
      msg = "refusing to emit cell evidence: runner.score did not return frustration_scores"
      raise RuntimeError(msg)
    _emit_api_cell_evidence(
      parity_store=args.parity_store,
      parity_record=args.parity_record,
      run_id=args.run_id,
      oracle_npz_path=npz_file,
      pinned_dumps_path=args.pinned_dumps,
      pdb_path=args.pdb,
      scores=clean_scores,
      compared_records=clean_compared_records,
    )

  return 0 if passed else 1


def s8_arrays_ready(scores: np.ndarray | None, s8_ran: bool) -> bool:  # noqa: FBT001
  """Return whether the public entry point produced an array worth emitting."""
  return s8_ran and scores is not None


if __name__ == "__main__":
  sys.exit(main())
