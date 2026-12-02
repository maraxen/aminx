# ruff: noqa: S101
"""Checkpoint-family parity audit for converted model assets."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import equinox as eqx
import jax
import pytest

from aminx.io.weights import (
  HF_REVISION,
  REVISION_ENV,
  WEIGHTS_DIR_ENV,
  WeightProvenance,
  load_weights,
  verify_pinned_file,
  weight_provenance,
)
from aminx.model.ligand_mpnn import PrxteinLigandMPNN
from aminx.model.mpnn import Aminx
from aminx.model.packer import Packer
from tests.parity.reference_utils import project_root

PARITY_AUDIT_TIER = "parity_audit"
CHECKPOINT_AUDIT_STRATEGY = "checkpoint-family-load"
EXPECTED_FAMILIES = {"protein", "soluble", "ligand", "membrane", "sc"}
REPO_ROOT = project_root()
MODEL_PARAMS_DIR = REPO_ROOT / "model_params"
ASSET_MANIFEST_PATH = REPO_ROOT / "tests/parity/parity_assets.json"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
pytestmark = pytest.mark.parity_audit


@dataclass(frozen=True, slots=True)
class FamilyCheckpointCase:
  """A converted checkpoint declared for family-level parity audit."""

  asset_id: str
  family: str
  checkpoint_path: Path
  validation: dict[str, object]
  sha256: str | None = None
  checkpoint_id: str | None = None


def _require_string(*, value: object, field: str, asset_id: str) -> str:
  if isinstance(value, str) and value:
    return value
  msg = f"{asset_id}: expected non-empty string for {field}."
  raise TypeError(msg)


def _require_int(*, value: object, field: str, asset_id: str) -> int:
  if isinstance(value, int):
    return value
  msg = f"{asset_id}: expected integer for {field}."
  raise TypeError(msg)


def _load_family_checkpoint_cases() -> tuple[FamilyCheckpointCase, ...]:
  payload = json.loads(ASSET_MANIFEST_PATH.read_text(encoding="utf-8"))
  assets = payload.get("assets")
  if not isinstance(assets, list):
    msg = "Parity asset manifest must contain an 'assets' list."
    raise TypeError(msg)

  cases: list[FamilyCheckpointCase] = []
  for asset in assets:
    if not isinstance(asset, dict):
      msg = "Parity asset entries must be objects."
      raise TypeError(msg)

    required_for = asset.get("required_for")
    if not isinstance(required_for, list) or not all(isinstance(item, str) for item in required_for):
      msg = f"Parity asset {asset.get('id', '<unknown>')} has invalid required_for."
      raise TypeError(msg)

    if PARITY_AUDIT_TIER not in required_for:
      continue
    if asset.get("asset_kind") != "converted_checkpoint":
      continue

    asset_id = _require_string(value=asset.get("id"), field="id", asset_id="<unknown>")
    family = _require_string(value=asset.get("family"), field="family", asset_id=asset_id)
    relative_path = _require_string(value=asset.get("path"), field="path", asset_id=asset_id)
    sha256 = asset.get("sha256")
    if sha256 is not None and not isinstance(sha256, str):
      msg = f"{asset_id}: expected string or null for sha256."
      raise TypeError(msg)
    validation = asset.get("validation")
    if not isinstance(validation, dict):
      msg = f"{asset_id}: expected validation object for converted checkpoint assets."
      raise TypeError(msg)

    strategy = _require_string(
      value=validation.get("strategy"),
      field="validation.strategy",
      asset_id=asset_id,
    )
    if strategy != CHECKPOINT_AUDIT_STRATEGY:
      msg = f"{asset_id}: unsupported validation strategy {strategy!r}."
      raise TypeError(msg)

    checkpoint_id = validation.get("checkpoint_id")
    if checkpoint_id is not None and (not isinstance(checkpoint_id, str) or not checkpoint_id):
      msg = f"{asset_id}: expected non-empty string for validation.checkpoint_id."
      raise TypeError(msg)

    cases.append(
      FamilyCheckpointCase(
        asset_id=asset_id,
        family=family,
        checkpoint_path=REPO_ROOT / relative_path,
        validation=validation,
        sha256=sha256,
        checkpoint_id=checkpoint_id,
      ),
    )

  return tuple(cases)


FAMILY_CHECKPOINT_CASES = _load_family_checkpoint_cases()


def _get_validation_int(case: FamilyCheckpointCase, field: str) -> int:
  return _require_int(
    value=case.validation.get(field),
    field=f"validation.{field}",
    asset_id=case.asset_id,
  )


def _get_num_positional_candidates(case: FamilyCheckpointCase) -> tuple[int, ...]:
  raw = case.validation.get("num_positional_embeddings_candidates", [32, 16])
  if not isinstance(raw, list) or not raw:
    msg = (
      f"{case.asset_id}: expected non-empty list for "
      "validation.num_positional_embeddings_candidates."
    )
    raise TypeError(msg)

  values: list[int] = []
  for item in raw:
    value = _require_int(
      value=item,
      field="validation.num_positional_embeddings_candidates[]",
      asset_id=case.asset_id,
    )
    if value not in values:
      values.append(value)
  return tuple(values)


def _build_template(
  case: FamilyCheckpointCase,
  *,
  key: jax.Array,
  num_positional_embeddings: int,
) -> eqx.Module:
  model_class = _require_string(
    value=case.validation.get("model_class"),
    field="validation.model_class",
    asset_id=case.asset_id,
  )

  if model_class == "Aminx":
    physics_feature_dim = case.validation.get("physics_feature_dim")
    if physics_feature_dim is not None and not isinstance(physics_feature_dim, int):
      msg = f"{case.asset_id}: validation.physics_feature_dim must be null or integer."
      raise TypeError(msg)

    return Aminx(
      node_features=_get_validation_int(case, "node_features"),
      edge_features=_get_validation_int(case, "edge_features"),
      hidden_features=_get_validation_int(case, "hidden_features"),
      num_encoder_layers=_get_validation_int(case, "num_encoder_layers"),
      num_decoder_layers=_get_validation_int(case, "num_decoder_layers"),
      k_neighbors=_get_validation_int(case, "k_neighbors"),
      num_positional_embeddings=num_positional_embeddings,
      physics_feature_dim=physics_feature_dim,
      key=key,
    )

  if model_class == "PrxteinLigandMPNN":
    atom_context_num = case.validation.get("atom_context_num")
    if atom_context_num is not None and not isinstance(atom_context_num, int):
      msg = f"{case.asset_id}: validation.atom_context_num must be null or integer."
      raise TypeError(msg)

    return PrxteinLigandMPNN(
      node_features=_get_validation_int(case, "node_features"),
      edge_features=_get_validation_int(case, "edge_features"),
      hidden_features=_get_validation_int(case, "hidden_features"),
      num_encoder_layers=_get_validation_int(case, "num_encoder_layers"),
      num_decoder_layers=_get_validation_int(case, "num_decoder_layers"),
      k_neighbors=_get_validation_int(case, "k_neighbors"),
      num_positional_embeddings=num_positional_embeddings,
      atom_context_num=atom_context_num if atom_context_num is not None else 16,
      key=key,
    )

  if model_class == "Packer":
    return Packer(
      edge_features=_get_validation_int(case, "edge_features"),
      node_features=_get_validation_int(case, "node_features"),
      num_positional_embeddings=num_positional_embeddings,
      num_rbf=_get_validation_int(case, "num_rbf"),
      top_k=_get_validation_int(case, "top_k"),
      atom_context_num=_get_validation_int(case, "atom_context_num"),
      hidden_dim=_get_validation_int(case, "hidden_dim"),
      num_encoder_layers=_get_validation_int(case, "num_encoder_layers"),
      num_decoder_layers=_get_validation_int(case, "num_decoder_layers"),
      num_mix=_get_validation_int(case, "num_mix"),
      key=key,
    )

  msg = f"{case.asset_id}: unsupported validation.model_class {model_class!r}."
  raise ValueError(msg)


def _resolve_ligand_checkpoint_id(case: FamilyCheckpointCase) -> str:
  """Validate and return the pinned registry checkpoint id for a ligand audit case."""
  filename = case.checkpoint_path.name
  if filename.endswith("_converted.eqx") or not filename.endswith(".eqx.zst"):
    msg = (
      f"{case.asset_id}: ligand parity cases must resolve pinned registry '.eqx.zst' weights, "
      f"not local converted checkpoint {case.checkpoint_path!s}."
    )
    raise ValueError(msg)
  if not case.checkpoint_id:
    msg = f"{case.asset_id}: ligand parity case must declare validation.checkpoint_id."
    raise ValueError(msg)
  expected_filename = f"{case.checkpoint_id}.eqx.zst"
  if filename != expected_filename:
    msg = (
      f"{case.asset_id}: checkpoint path filename {filename!r} disagrees with "
      f"validation.checkpoint_id {case.checkpoint_id!r} (expected {expected_filename!r})."
    )
    raise ValueError(msg)
  if not case.sha256 or not _SHA256_RE.fullmatch(case.sha256):
    msg = f"{case.asset_id}: ligand parity case must pin a 64-hex sha256 digest."
    raise ValueError(msg)
  return case.checkpoint_id


def _verify_ligand_registry_provenance(
  case: FamilyCheckpointCase,
  checkpoint_id: str,
) -> WeightProvenance:
  """Resolve a ligand checkpoint through ``aminx.io.weights`` and verify its pinned digest."""
  provenance = weight_provenance(checkpoint_id)
  if provenance.source not in {"explicit_dir", "packaged", "hub"}:
    msg = f"{case.asset_id}: unexpected weight source {provenance.source!r}."
    raise ValueError(msg)
  if Path(provenance.path).name.endswith("_converted.eqx"):
    msg = (
      f"{case.asset_id}: resolved untracked converted checkpoint {provenance.path!r} "
      "instead of pinned registry weights."
    )
    raise ValueError(msg)
  expected_filename = f"{checkpoint_id}.eqx.zst"
  if provenance.filename != expected_filename:
    msg = (
      f"{case.asset_id}: resolved filename {provenance.filename!r}, "
      f"expected {expected_filename!r}."
    )
    raise ValueError(msg)
  if (
    provenance.source == "hub"
    and provenance.hub_revision is not None
    and not os.environ.get(REVISION_ENV)
    and provenance.hub_revision != HF_REVISION
  ):
    msg = (
      f"{case.asset_id}: Hub revision {provenance.hub_revision!r} does not match "
      f"pinned HF_REVISION {HF_REVISION!r}."
    )
    raise ValueError(msg)
  assert case.sha256 is not None
  verify_pinned_file(provenance.path, case.sha256, what=case.asset_id)
  if provenance.sha256 != case.sha256:
    msg = (
      f"{case.asset_id}: provenance sha256 {provenance.sha256} does not match "
      f"manifest pin {case.sha256}."
    )
    raise ValueError(msg)
  return provenance


def _load_with_positional_fallback(
  case: FamilyCheckpointCase,
  *,
  key: jax.Array,
  checkpoint_id: str | None = None,
) -> eqx.Module:
  failures: list[str] = []

  for num_positional_embeddings in _get_num_positional_candidates(case):
    template = _build_template(
      case,
      key=key,
      num_positional_embeddings=num_positional_embeddings,
    )
    try:
      if checkpoint_id is not None:
        return load_weights(checkpoint_id=checkpoint_id, skeleton=template)
      return load_weights(local_path=str(case.checkpoint_path), skeleton=template)
    except Exception as e:  # noqa: BLE001
      failures.append(f"num_pos={num_positional_embeddings}: {e}")

  details = " | ".join(failures)
  msg = f"{case.asset_id}: failed to load checkpoint with positional embedding fallbacks. {details}"
  raise RuntimeError(msg)


def _load_ligand_case(
  case: FamilyCheckpointCase,
  *,
  key: jax.Array,
) -> tuple[WeightProvenance, eqx.Module]:
  """Resolve and load a ligand parity checkpoint exclusively via the pinned registry."""
  checkpoint_id = _resolve_ligand_checkpoint_id(case)
  provenance = _verify_ligand_registry_provenance(case, checkpoint_id)
  loaded = _load_with_positional_fallback(case, key=key, checkpoint_id=checkpoint_id)
  return provenance, loaded


def _family_cases(family: str) -> tuple[FamilyCheckpointCase, ...]:
  return tuple(case for case in FAMILY_CHECKPOINT_CASES if case.family == family)


def test_checkpoint_family_manifest_declares_all_families() -> None:
  """Ensure the parity manifest declares all checkpoint families for audit."""
  families = {case.family for case in FAMILY_CHECKPOINT_CASES}
  if families != EXPECTED_FAMILIES:
    msg = f"Expected families {EXPECTED_FAMILIES}, got {families}"
    pytest.fail(msg)
  if not all(case.checkpoint_path.parent == MODEL_PARAMS_DIR for case in FAMILY_CHECKPOINT_CASES):
    pytest.fail("All converted checkpoint paths must be under model_params/")


def test_ligand_manifest_cases_pin_registry_weights_not_converted_eqx() -> None:
  """Ensure all ligand parity-audit cases pin registry .eqx.zst weights (#3506)."""
  ligand_cases = _family_cases("ligand")
  assert len(ligand_cases) == 4
  for case in ligand_cases:
    checkpoint_id = _resolve_ligand_checkpoint_id(case)
    assert checkpoint_id.startswith("ligandmpnn_v_32_")
    assert not case.checkpoint_path.name.endswith("_converted.eqx")
    assert case.validation.get("atom_context_num") == 25


def test_ligand_case_resolves_pinned_registry_and_ignores_untracked_converted_eqx(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Ligand parity loading uses pinned registry weights even if untracked *_converted.eqx exists."""
  fake_model_params = tmp_path / "model_params"
  fake_model_params.mkdir()
  stale_converted = fake_model_params / "ligandmpnn_v_32_020_25_converted.eqx"
  stale_converted.write_bytes(b"stale-untracked-converted-eqx-payload")

  registry_dir = tmp_path / "registry"
  registry_dir.mkdir()
  pinned_bytes = b"pinned-registry-ligand-weights"
  pinned_file = registry_dir / "ligandmpnn_v_32_020_25.eqx.zst"
  pinned_file.write_bytes(pinned_bytes)
  pinned_sha = hashlib.sha256(pinned_bytes).hexdigest()

  monkeypatch.setenv(WEIGHTS_DIR_ENV, str(registry_dir))
  monkeypatch.delenv(REVISION_ENV, raising=False)

  recorded_calls: list[tuple[str | None, str | None]] = []

  def _stub_load_weights(
    checkpoint_id: str | None = None,
    skeleton: eqx.Module | None = None,
    key: jax.Array | None = None,
    local_path: str | None = None,
  ) -> eqx.Module:
    del key
    recorded_calls.append((checkpoint_id, local_path))
    assert skeleton is not None
    return skeleton

  monkeypatch.setattr(sys.modules[__name__], "load_weights", _stub_load_weights)

  base_case = next(
    case for case in _family_cases("ligand") if case.checkpoint_id == "ligandmpnn_v_32_020_25"
  )
  case = FamilyCheckpointCase(
    asset_id=base_case.asset_id,
    family=base_case.family,
    checkpoint_path=fake_model_params / "ligandmpnn_v_32_020_25.eqx.zst",
    validation=base_case.validation,
    sha256=pinned_sha,
    checkpoint_id="ligandmpnn_v_32_020_25",
  )

  provenance, loaded = _load_ligand_case(case, key=jax.random.PRNGKey(0))
  assert provenance.source == "explicit_dir"
  assert provenance.path == str(pinned_file)
  assert provenance.sha256 == pinned_sha
  assert recorded_calls == [("ligandmpnn_v_32_020_25", None)]
  assert isinstance(loaded, PrxteinLigandMPNN)
  assert loaded.features.atom_context_num == 25


def test_ligand_case_refuses_converted_eqx_fallback_on_missing_registry_file(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Missing registry weights must fail closed rather than falling back to *_converted.eqx."""
  fake_model_params = tmp_path / "model_params"
  fake_model_params.mkdir()
  (fake_model_params / "ligandmpnn_v_32_020_25_converted.eqx").write_bytes(
    b"stale-untracked-converted-eqx-payload",
  )

  empty_registry = tmp_path / "empty_registry"
  empty_registry.mkdir()
  monkeypatch.setenv(WEIGHTS_DIR_ENV, str(empty_registry))
  monkeypatch.delenv(REVISION_ENV, raising=False)

  base_case = next(
    case for case in _family_cases("ligand") if case.checkpoint_id == "ligandmpnn_v_32_020_25"
  )
  with pytest.raises(FileNotFoundError, match="Refusing to fall back"):
    _load_ligand_case(base_case, key=jax.random.PRNGKey(0))


def test_ligand_case_rejects_converted_eqx_manifest_path_and_checksum_mismatch(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Ligand loader refuses *_converted.eqx paths and registry checksum mismatches."""
  base_case = next(
    case for case in _family_cases("ligand") if case.checkpoint_id == "ligandmpnn_v_32_020_25"
  )

  legacy_case = FamilyCheckpointCase(
    asset_id=base_case.asset_id,
    family="ligand",
    checkpoint_path=tmp_path / "model_params" / "ligandmpnn_v_32_020_25_converted.eqx",
    validation=base_case.validation,
    sha256=base_case.sha256,
    checkpoint_id="ligandmpnn_v_32_020_25",
  )
  with pytest.raises(ValueError, match="pinned registry"):
    _load_ligand_case(legacy_case, key=jax.random.PRNGKey(0))

  registry_dir = tmp_path / "registry"
  registry_dir.mkdir()
  (registry_dir / "ligandmpnn_v_32_020_25.eqx.zst").write_bytes(b"corrupted-or-stale-bytes")
  monkeypatch.setenv(WEIGHTS_DIR_ENV, str(registry_dir))
  monkeypatch.delenv(REVISION_ENV, raising=False)

  with pytest.raises(ValueError, match="sha256"):
    _load_ligand_case(base_case, key=jax.random.PRNGKey(0))


@pytest.mark.requires_weights
@pytest.mark.parametrize("family", sorted(EXPECTED_FAMILIES))
def test_load_available_converted_family_checkpoints(family: str) -> None:
  """Load available converted checkpoints for each parity-audit family."""
  family_cases = _family_cases(family)
  if not family_cases:
    pytest.fail(f"Manifest declared no converted parity-audit cases for family '{family}'.")

  base_key = jax.random.PRNGKey(0)
  if family == "ligand":
    for index, case in enumerate(family_cases):
      checkpoint_key = jax.random.fold_in(base_key, index)
      provenance, loaded = _load_ligand_case(case, key=checkpoint_key)
      if not isinstance(loaded, PrxteinLigandMPNN):
        msg = f"{case.asset_id}: loaded unexpected model type {type(loaded).__name__}"
        pytest.fail(msg)
      expected_atom_ctx = case.validation.get("atom_context_num")
      if expected_atom_ctx is not None and loaded.features.atom_context_num != expected_atom_ctx:
        msg = (
          f"{case.asset_id}: expected atom_context_num={expected_atom_ctx}, "
          f"got {loaded.features.atom_context_num}"
        )
        pytest.fail(msg)
      assert not Path(provenance.path).name.endswith("_converted.eqx")
    return

  available_cases = [case for case in family_cases if case.checkpoint_path.exists()]
  if not available_cases:
    expected_paths = ", ".join(case.checkpoint_path.name for case in family_cases)
    pytest.skip(
      f"No converted checkpoints available for family '{family}'. "
      f"Expected one of: {expected_paths}",
    )

  for index, case in enumerate(available_cases):
    checkpoint_key = jax.random.fold_in(base_key, index)
    loaded = _load_with_positional_fallback(case, key=checkpoint_key)
    if type(loaded).__name__ not in {"Aminx", "PrxteinLigandMPNN", "Packer"}:
      msg = f"{case.asset_id}: loaded unexpected model type {type(loaded).__name__}"
      pytest.fail(msg)
