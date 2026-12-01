"""End-to-end runner.jacobian and runner.inspect tests on PrxteinLigandMPNN (#2096)."""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aminx.host.runner as runner
from aminx.host._sampling_helper import _canonical_structure_ids_for_spec
from aminx.model.ligand_mpnn import PrxteinLigandMPNN
from aminx.run.specs import InspectionSpecification, JacobianSpecification

_SEQ_LEN = 8
_ATOM_CTX = 6
_LIG_ATOMS = 4
_LIGAND_CKPT = "ligandmpnn_v_32_020_25"
_PROTEIN_CKPT = "proteinmpnn_v_48_020"


def _make_ligand_model(
  *,
  seed: int = 0,
  use_side_chain_context: bool = False,
) -> PrxteinLigandMPNN:
  model = PrxteinLigandMPNN(
    node_features=32,
    edge_features=32,
    hidden_features=32,
    num_encoder_layers=1,
    num_decoder_layers=2,
    k_neighbors=6,
    num_context_layers=1,
    dropout_rate=0.0,
    ligand_l_chunk=0,
    atom_context_num=_ATOM_CTX,
    ligand_mpnn_use_side_chain_context=use_side_chain_context,
    key=jax.random.PRNGKey(seed),
  )
  # Scale w_out/w_s_embed so the random-init decoder Jacobian (suppressed by 1/30 neighbor
  # averaging) has O(0.1) trained-checkpoint scale rather than O(1e-3).
  model = eqx.tree_at(
    lambda m: (m.w_out.weight, m.w_s_embed.weight),
    model,
    (model.w_out.weight * 8.0, model.w_s_embed.weight * 8.0),
  )
  return eqx.tree_inference(model, value=True)


def _make_batch(
  *,
  seed: int = 1,
  with_ligand: bool = False,
) -> tuple[Any, dict[str, np.ndarray]]:
  rng = np.random.default_rng(seed)
  coords = rng.normal(scale=4.0, size=(1, _SEQ_LEN, 37, 3)).astype(np.float32)
  ca = coords[0, :, 1, :]
  lig_offset = rng.normal(scale=2.5, size=(_SEQ_LEN, _LIG_ATOMS, 3)).astype(np.float32)
  lig_tensors = {
    "Y": (ca[:, None, :] + lig_offset).astype(np.float32),
    "Y_t": rng.choice([6, 7, 8, 16], size=(_SEQ_LEN, _LIG_ATOMS)).astype(np.int32),
    "Y_m": np.ones((_SEQ_LEN, _LIG_ATOMS), dtype=np.float32),
  }
  batch = types.SimpleNamespace(
    coordinates=jnp.asarray(coords),
    mask=jnp.ones((1, _SEQ_LEN), dtype=jnp.float32),
    residue_index=jnp.arange(_SEQ_LEN, dtype=jnp.int32)[None],
    chain_index=jnp.zeros((1, _SEQ_LEN), dtype=jnp.int32),
    aatype=jnp.asarray(rng.integers(0, 20, size=(1, _SEQ_LEN), dtype=np.int32)),
    atom_mask=jnp.ones((1, _SEQ_LEN, 37), dtype=jnp.float32),
    full_atom_mask=jnp.ones((1, _SEQ_LEN, 37), dtype=jnp.float32),
    Y=jnp.asarray(lig_tensors["Y"])[None] if with_ligand else None,
    Y_t=jnp.asarray(lig_tensors["Y_t"])[None] if with_ligand else None,
    Y_m=jnp.asarray(lig_tensors["Y_m"])[None] if with_ligand else None,
  )
  return batch, lig_tensors


def _write_ligand_npz(path: Path, structure_id: str, lig: dict[str, np.ndarray]) -> None:
  np.savez(
    path,
    **{
      f"{structure_id}::Y": lig["Y"],
      f"{structure_id}::Y_t": lig["Y_t"],
      f"{structure_id}::Y_m": lig["Y_m"],
    },
  )


def test_specs_carry_ligand_fields_and_coerce_path() -> None:
  """Both JacobianSpecification and InspectionSpecification accept ligand fields."""
  jac_spec = JacobianSpecification(
    inputs=["struct.pdb"],
    checkpoint_id=_LIGAND_CKPT,
    ligand_conditioning=True,
    ligand_context_path="/tmp/lig.npz",
  )
  assert jac_spec.ligand_conditioning is True
  assert isinstance(jac_spec.ligand_context_path, Path)
  assert jac_spec.run_spec.ligand.ligand_conditioning is True
  assert jac_spec.run_spec.ligand.context_path == Path("/tmp/lig.npz")

  ins_spec = InspectionSpecification(
    inputs=["struct.pdb"],
    checkpoint_id=_LIGAND_CKPT,
    ligand_conditioning=False,
    ligand_context_path="/tmp/lig2.npz",
  )
  assert ins_spec.ligand_conditioning is False
  assert isinstance(ins_spec.ligand_context_path, Path)
  assert ins_spec.run_spec.ligand.ligand_conditioning is False
  assert ins_spec.run_spec.ligand.context_path == Path("/tmp/lig2.npz")


def test_runner_jacobian_categorical_ligandmpnn(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
  """runner.jacobian (categorical): ligand-free works, ligand perturbs > 1e-3, missing raises."""
  model = _make_ligand_model(seed=100)
  batch_free, lig = _make_batch(seed=101, with_ligand=False)

  base_spec = JacobianSpecification(
    inputs=["struct.pdb"],
    checkpoint_id=_LIGAND_CKPT,
    jacobian_mode="categorical",
    compute_apc=True,
  )
  (structure_id,) = _canonical_structure_ids_for_spec(base_spec)
  lig_path = tmp_path / "ligand.npz"
  _write_ligand_npz(lig_path, structure_id, lig)

  monkeypatch.setattr(
    runner, "prep_protein_stream_and_model", lambda spec: (iter([batch_free]), model),
  )

  # (a) Ligand-free succeeds with finite non-zero (L, 21, L, 21) and APC (L, L).
  out_free = runner.jacobian(base_spec)
  jac_free = np.asarray(out_free["categorical_jacobians"][0])
  apc_free = np.asarray(out_free["apc_frobenius_norm"][0])
  assert jac_free.shape == (_SEQ_LEN, 21, _SEQ_LEN, 21)
  assert apc_free.shape == (_SEQ_LEN, _SEQ_LEN)
  assert np.all(np.isfinite(jac_free)) and float(np.max(np.abs(jac_free))) > 0.0
  assert np.all(np.isfinite(apc_free))

  # (b) Ligand-present via ligand_context_path perturbs Jacobian > 1e-3.
  lig_spec = JacobianSpecification(
    inputs=["struct.pdb"],
    checkpoint_id=_LIGAND_CKPT,
    jacobian_mode="categorical",
    compute_apc=True,
    ligand_conditioning=True,
    ligand_context_path=lig_path,
  )
  out_lig = runner.jacobian(lig_spec)
  jac_lig = np.asarray(out_lig["categorical_jacobians"][0])
  assert jac_lig.shape == (_SEQ_LEN, 21, _SEQ_LEN, 21)
  assert np.all(np.isfinite(jac_lig))
  assert float(np.max(np.abs(jac_lig - jac_free))) > 1e-3

  # (c) ligand_conditioning=True without context raises ValueError.
  missing_spec = JacobianSpecification(
    inputs=["struct.pdb"],
    checkpoint_id=_LIGAND_CKPT,
    jacobian_mode="categorical",
    ligand_conditioning=True,
  )
  with pytest.raises(ValueError, match="requires ligand context"):
    runner.jacobian(missing_spec)

  # ProteinMPNN checkpoint refuses ligand_conditioning=True loudly.
  protein_spec = JacobianSpecification(
    inputs=["struct.pdb"],
    checkpoint_id=_PROTEIN_CKPT,
    ligand_conditioning=True,
  )
  with pytest.raises(ValueError, match="no ligand channel"):
    runner.jacobian(protein_spec)


def test_runner_jacobian_reverse_ligandmpnn(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
  """runner.jacobian (reverse): ligand-free works, ligand perturbs > 1e-3, missing raises."""
  model = _make_ligand_model(seed=110)
  batch_free, lig = _make_batch(seed=111, with_ligand=False)

  base_spec = JacobianSpecification(
    inputs=["struct.pdb"],
    checkpoint_id=_LIGAND_CKPT,
    jacobian_mode="reverse",
    compute_apc=False,
  )
  (structure_id,) = _canonical_structure_ids_for_spec(base_spec)
  lig_path = tmp_path / "ligand_rev.npz"
  _write_ligand_npz(lig_path, structure_id, lig)

  monkeypatch.setattr(
    runner, "prep_protein_stream_and_model", lambda spec: (iter([batch_free]), model),
  )

  # (a) Ligand-free succeeds with finite non-zero (L, 21).
  out_free = runner.jacobian(base_spec)
  grad_free = np.asarray(out_free["score_gradients"][0])
  assert grad_free.shape == (_SEQ_LEN, 21)
  assert np.all(np.isfinite(grad_free)) and float(np.max(np.abs(grad_free))) > 0.0

  # (b) Ligand-present perturbs reverse gradient > 1e-3.
  lig_spec = JacobianSpecification(
    inputs=["struct.pdb"],
    checkpoint_id=_LIGAND_CKPT,
    jacobian_mode="reverse",
    compute_apc=False,
    ligand_conditioning=True,
    ligand_context_path=lig_path,
  )
  out_lig = runner.jacobian(lig_spec)
  grad_lig = np.asarray(out_lig["score_gradients"][0])
  assert grad_lig.shape == (_SEQ_LEN, 21)
  assert np.all(np.isfinite(grad_lig))
  assert float(np.max(np.abs(grad_lig - grad_free))) > 1e-3

  # (c) ligand_conditioning=True without context raises ValueError.
  missing_spec = JacobianSpecification(
    inputs=["struct.pdb"],
    checkpoint_id=_LIGAND_CKPT,
    jacobian_mode="reverse",
    compute_apc=False,
    ligand_conditioning=True,
  )
  with pytest.raises(ValueError, match="requires ligand context"):
    runner.jacobian(missing_spec)


def test_runner_jacobian_keeps_fixed_mask_refusal_on_ligandmpnn() -> None:
  """runner.jacobian preserves the existing fixed_mask NotImplementedError guard."""
  fixed_mask = np.zeros((_SEQ_LEN,), dtype=np.float32)
  fixed_mask[0] = 1.0
  spec = JacobianSpecification(
    inputs=["struct.pdb"],
    checkpoint_id=_LIGAND_CKPT,
    fixed_mask=fixed_mask,
  )
  with pytest.raises(NotImplementedError, match="fixed_mask"):
    runner.jacobian(spec)


def test_runner_inspect_ligandmpnn_all_features(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
  """runner.inspect on LigandMPNN: all features work ligand-free, ligand perturbs > 1e-3, missing raises."""
  model = _make_ligand_model(seed=120)
  batch_free, lig = _make_batch(seed=121, with_ligand=False)
  all_features = (
    "unconditional_logits",
    "conditional_logits",
    "batched_conditional_logits",
    "decoded_node_features",
    "encoded_node_features",
    "edge_features",
  )
  candidates = ("A" * _SEQ_LEN, "G" * _SEQ_LEN)

  base_spec = InspectionSpecification(
    inputs=["struct.pdb"],
    checkpoint_id=_LIGAND_CKPT,
    inspection_features=all_features,
    candidate_sequences=candidates,
    n_replicates=1,
  )
  (structure_id,) = _canonical_structure_ids_for_spec(base_spec)
  lig_path = tmp_path / "ligand_ins.npz"
  _write_ligand_npz(lig_path, structure_id, lig)

  monkeypatch.setattr(
    runner, "prep_protein_stream_and_model", lambda spec: (iter([batch_free]), model),
  )

  # (a) Ligand-free succeeds with finite non-zero arrays of expected shapes.
  out_free = runner.inspect(base_spec)
  assert np.asarray(out_free["unconditional_logits"][0]).shape == (_SEQ_LEN, 21)
  assert np.asarray(out_free["conditional_logits"][0]).shape == (_SEQ_LEN, 21)
  assert np.asarray(out_free["batched_conditional_logits"][0]).shape == (1, 2, _SEQ_LEN, 21)
  assert np.asarray(out_free["decoded_node_features"][0]).shape == (_SEQ_LEN, 32)
  assert np.asarray(out_free["encoded_node_features"][0]).shape == (_SEQ_LEN, 32)
  assert np.asarray(out_free["edge_features"][0]).shape == (_SEQ_LEN, 6, 32)
  for feat in all_features:
    arr = np.asarray(out_free[feat][0])
    assert np.all(np.isfinite(arr)), f"{feat} contains non-finite values"
    assert float(np.max(np.abs(arr))) > 0.0, f"{feat} is identically zero"

  # (b) Ligand-present perturbs ligand-sensitive inspect outputs > 1e-3.
  lig_spec = InspectionSpecification(
    inputs=["struct.pdb"],
    checkpoint_id=_LIGAND_CKPT,
    inspection_features=all_features,
    candidate_sequences=candidates,
    n_replicates=1,
    ligand_conditioning=True,
    ligand_context_path=lig_path,
  )
  out_lig = runner.inspect(lig_spec)
  for feat in (
    "unconditional_logits",
    "conditional_logits",
    "batched_conditional_logits",
    "decoded_node_features",
    "encoded_node_features",
  ):
    arr_free = np.asarray(out_free[feat][0])
    arr_lig = np.asarray(out_lig[feat][0])
    assert np.all(np.isfinite(arr_lig))
    assert float(np.max(np.abs(arr_lig - arr_free))) > 1e-3, (
      f"ligand context did not perturb runner.inspect[{feat!r}]"
    )

  # ligand_conditioning=False ablates a declared ligand_context_path back to ligand-free.
  ablate_spec = InspectionSpecification(
    inputs=["struct.pdb"],
    checkpoint_id=_LIGAND_CKPT,
    inspection_features=("encoded_node_features", "batched_conditional_logits"),
    candidate_sequences=candidates,
    n_replicates=1,
    ligand_conditioning=False,
    ligand_context_path=lig_path,
  )
  out_ablate = runner.inspect(ablate_spec)
  np.testing.assert_allclose(
    np.asarray(out_ablate["encoded_node_features"][0]),
    np.asarray(out_free["encoded_node_features"][0]),
    rtol=1e-6,
    atol=1e-6,
  )
  np.testing.assert_allclose(
    np.asarray(out_ablate["batched_conditional_logits"][0]),
    np.asarray(out_free["batched_conditional_logits"][0]),
    rtol=1e-6,
    atol=1e-6,
  )

  # (c) ligand_conditioning=True without context raises ValueError.
  missing_spec = InspectionSpecification(
    inputs=["struct.pdb"],
    checkpoint_id=_LIGAND_CKPT,
    inspection_features=("encoded_node_features",),
    ligand_conditioning=True,
  )
  with pytest.raises(ValueError, match="requires ligand context"):
    runner.inspect(missing_spec)

  # ProteinMPNN checkpoint refuses ligand_conditioning=True loudly.
  protein_spec = InspectionSpecification(
    inputs=["struct.pdb"],
    checkpoint_id=_PROTEIN_CKPT,
    inspection_features=("encoded_node_features",),
    ligand_conditioning=True,
  )
  with pytest.raises(ValueError, match="no ligand channel"):
    runner.inspect(protein_spec)


def test_runner_inspect_sidechain_conditioning_fixed_mask_on_ligandmpnn(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """runner.inspect with SC-enabled LigandMPNN + fixed_mask moves features > 1e-3 vs fixed_mask=0."""
  model = _make_ligand_model(seed=130, use_side_chain_context=True)
  batch, _ = _make_batch(seed=131, with_ligand=False)
  monkeypatch.setattr(
    runner, "prep_protein_stream_and_model", lambda spec: (iter([batch]), model),
  )

  spec_0 = InspectionSpecification(
    inputs=["struct.pdb"],
    checkpoint_id=_LIGAND_CKPT,
    inspection_features=("encoded_node_features", "conditional_logits"),
    sidechain_conditioning=True,
    fixed_mask=np.zeros((_SEQ_LEN,), dtype=np.float32),
  )
  spec_1 = InspectionSpecification(
    inputs=["struct.pdb"],
    checkpoint_id=_LIGAND_CKPT,
    inspection_features=("encoded_node_features", "conditional_logits"),
    sidechain_conditioning=True,
    fixed_mask=np.ones((_SEQ_LEN,), dtype=np.float32),
  )

  out_0 = runner.inspect(spec_0)
  out_1 = runner.inspect(spec_1)
  for feat in ("encoded_node_features", "conditional_logits"):
    diff = float(np.max(np.abs(np.asarray(out_1[feat][0]) - np.asarray(out_0[feat][0]))))
    assert diff > 1e-3, f"sidechain conditioning + fixed_mask did not perturb {feat!r}"
