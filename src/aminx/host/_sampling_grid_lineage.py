import hashlib
import json
from typing import Any, Final

import jax
import numpy as np

from aminx.host.family_driver import refuse_driver_family
from aminx.host.schema_versions import GRID_SCHEMA_VERSION
from aminx.run.spec import mpnn_temperatures
from aminx.run.specs import SamplingSpecification

# GRID_SCHEMA_VERSION is now defined in schema_versions.py (single source of truth).
# See that module's docstring for rationale and coupling warnings.

# FROZEN FOREVER. Feeds `_grid_job_seed_hash` -> `_seed_words_from_manifest_hash` ->
# `_base_sampling_key`'s `jax.random.fold_in` chain, i.e. it is load-bearing for every
# grid-mode run's sampled sequences and logits. Deliberately NOT `GRID_SCHEMA_VERSION`:
# that constant exists to label stores for readers and is expected to keep bumping over
# time, and coupling the two means every future schema bump silently reseeds every
# existing store's worth of designs. Changing this literal is equivalent to deliberately
# breaking reproducibility of every stored grid-mode run to date -- do not do it as part
# of a routine schema bump. If the seed-derivation payload genuinely must change, that is
# its own explicit, documented, reproducibility-breaking decision, not a side effect of
# relabelling stores.
_SEED_HASH_SCHEMA_PIN: Final[str] = "grid_v1"

# FROZEN FOR `seed_scope_key`-SCOPED RUNS. Used by `_grid_job_seed_hash` whenever
# `spec.seed_scope_key is not None` so paired arms sharing a `seed_scope_key` derive
# identical base PRNG keys regardless of `job_id` or conditioning labels. Kept strictly
# separate from `_SEED_HASH_SCHEMA_PIN` ("grid_v1") so legacy `seed_scope_key=None`
# runs stay byte-identical forever.
_SEED_SCOPE_SCHEMA_PIN: Final[str] = "seed_scope_v1"


def _resolve_grid_lineage(spec: SamplingSpecification) -> dict[str, int | str] | None:
  if not spec.grid_mode:
    return None
  refuse_driver_family(spec, surface="grid lineage")
  sample_count = int(
    spec.sample_count if spec.sample_count is not None else spec.run_spec.sampling.num_samples,
  )
  if sample_count <= 0:
    msg = "sample_count must be positive when grid_mode=True."
    raise ValueError(msg)
  sample_start = int(spec.sample_start if spec.sample_start is not None else 0)
  if sample_start < 0:
    msg = "sample_start must be non-negative when grid_mode=True."
    raise ValueError(msg)
  chunk_id = int(spec.chunk_id if spec.chunk_id is not None else 0)
  if chunk_id < 0:
    msg = "chunk_id must be non-negative when grid_mode=True."
    raise ValueError(msg)
  job_id = spec.job_id or f"grid_{spec.run_spec.sampling.random_seed}"
  return {
    "job_id": job_id,
    "chunk_id": chunk_id,
    "sample_start": sample_start,
    "sample_count": sample_count,
  }


def _grid_sample_indices(lineage: dict[str, int | str]) -> np.ndarray:
  sample_start = int(lineage["sample_start"])
  sample_count = int(lineage["sample_count"])
  return np.arange(sample_start, sample_start + sample_count, dtype=np.int64)


def _grid_iteration_arrays(
  lineage: dict[str, int | str],
  *,
  chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  sample_start = int(lineage["sample_start"])
  sample_count = int(lineage["sample_count"])
  if chunk_size <= 0:
    msg = "samples_chunk_size must be positive when provided."
    raise ValueError(msg)
  iteration_ids: list[int] = []
  iteration_starts: list[int] = []
  iteration_counts: list[int] = []
  local_offset = 0
  while local_offset < sample_count:
    count = min(chunk_size, sample_count - local_offset)
    iteration_ids.append(len(iteration_ids))
    iteration_starts.append(sample_start + local_offset)
    iteration_counts.append(count)
    local_offset += count
  return (
    np.asarray(iteration_ids, dtype=np.int64),
    np.asarray(iteration_starts, dtype=np.int64),
    np.asarray(iteration_counts, dtype=np.int64),
  )


def _canonical_float_strings(values: Any) -> list[str]:  # noqa: ANN401
  return [format(float(value), ".17g") for value in values]


def _canonical_json_bytes(payload: dict[str, Any]) -> bytes:
  return json.dumps(
    payload,
    sort_keys=True,
    separators=(",", ":"),
    ensure_ascii=False,
    allow_nan=False,
  ).encode("utf-8")


def _grid_manifest_row_hash(
  spec: SamplingSpecification,
  lineage: dict[str, int | str],
) -> str:
  """Identify/dedupe a grid-mode Zarr store row -- NOT part of the PRNG seed derivation.

  This hash feeds ONLY Zarr ``root_attrs["manifest_row_hash"]`` (store-level grid
  bookkeeping written by ``host/streaming.py`` and ``sampling/multistate_poe.py``) -- it is
  never passed to ``_base_sampling_key`` or any other randomness-consuming call, and it is
  NOT what ``campaign.py`` uses for manifest row hashes, output paths, or done-marker
  matching (those are keyed by ``campaign.py::build_manifest_row``, which uses
  ``MANIFEST_ROW_SCHEMA_VERSION = "campaign_manifest_row_v1"``).

  It is therefore safe, and intentional, for this hash to keep tracking
  ``GRID_SCHEMA_VERSION`` (unlike ``_grid_job_seed_hash`` below, which must NOT).
  ``seed_scope_key`` is folded into the payload only when non-``None`` so legacy
  ``seed_scope_key=None`` digests remain byte-identical.
  """
  refuse_driver_family(spec, surface="grid lineage")
  payload: dict[str, Any] = {
    "schema_version": GRID_SCHEMA_VERSION,
    "job_id": str(lineage["job_id"]),
    "chunk_id": int(lineage["chunk_id"]),
    "sample_start": int(lineage["sample_start"]),
    "sample_count": int(lineage["sample_count"]),
    "model_family": spec.model_family,
    "ligand_conditioning": bool(spec.ligand_conditioning),
    "sidechain_conditioning": bool(spec.sidechain_conditioning),
    "multi_state_strategy": spec.multi_state_strategy,
    "temperature": _canonical_float_strings(mpnn_temperatures(spec.run_spec)),
    "backbone_noise": _canonical_float_strings(spec.run_spec.sampling.backbone_noise),
  }
  seed_scope_key = getattr(spec, "seed_scope_key", None)
  if seed_scope_key is not None:
    payload["seed_scope_key"] = seed_scope_key
  if getattr(spec, "gap_averaging", None) is not None:
    payload["gap_averaging"] = spec.gap_averaging
  if getattr(spec, "tie_combination", None) is not None:
    payload["tie_combination"] = spec.tie_combination
    if spec.tie_weights is not None:
      payload["tie_weights"] = _canonical_float_strings(spec.tie_weights.tolist())
  return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _grid_job_seed_hash(
  spec: SamplingSpecification,
  lineage: dict[str, int | str],
) -> str:
  """PRNG-seed-feeding hash -- payload MUST use a frozen pin, never ``GRID_SCHEMA_VERSION``.

  When ``spec.seed_scope_key is not None``, hashes ``{"schema_version": _SEED_SCOPE_SCHEMA_PIN,
  "seed_scope_key": spec.seed_scope_key}`` so runs sharing a scope key draw from the same
  base PRNG key independent of ``job_id`` or conditioning fields. When ``seed_scope_key`` is
  ``None``, uses the frozen ``_SEED_HASH_SCHEMA_PIN`` (``"grid_v1"``) payload byte-identically.
  """
  refuse_driver_family(spec, surface="grid lineage")
  seed_scope_key = getattr(spec, "seed_scope_key", None)
  if seed_scope_key is not None:
    scoped_payload: dict[str, Any] = {
      "schema_version": _SEED_SCOPE_SCHEMA_PIN,
      "seed_scope_key": seed_scope_key,
    }
    return hashlib.sha256(_canonical_json_bytes(scoped_payload)).hexdigest()
  payload = {
    "schema_version": _SEED_HASH_SCHEMA_PIN,
    "job_id": str(lineage["job_id"]),
    "model_family": spec.model_family,
    "ligand_conditioning": bool(spec.ligand_conditioning),
    "sidechain_conditioning": bool(spec.sidechain_conditioning),
    "multi_state_strategy": spec.multi_state_strategy,
    "temperature": _canonical_float_strings(mpnn_temperatures(spec.run_spec)),
    "backbone_noise": _canonical_float_strings(spec.run_spec.sampling.backbone_noise),
  }
  return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _seed_words_from_manifest_hash(manifest_row_hash: str) -> tuple[int, int, int, int]:
  digest = bytes.fromhex(manifest_row_hash)
  words = [
    int.from_bytes(digest[offset : offset + 4], byteorder="big", signed=False)
    for offset in range(0, 16, 4)
  ]
  return (words[0], words[1], words[2], words[3])


def _base_sampling_key(
  spec: SamplingSpecification,
  *,
  grid_lineage: dict[str, int | str] | None,
) -> jax.Array:
  key = jax.random.key(spec.run_spec.sampling.random_seed)
  if grid_lineage is None:
    if getattr(spec, "seed_scope_key", None) is not None:
      msg = (
        "seed_scope_key requires grid_mode=True (non-None grid_lineage); "
        "refusing to silently ignore seed_scope_key on a non-grid run."
      )
      raise ValueError(msg)
    return key
  seed_hash = _grid_job_seed_hash(spec, grid_lineage)
  for seed_word in _seed_words_from_manifest_hash(seed_hash):
    key = jax.random.fold_in(key, seed_word)
  return key
