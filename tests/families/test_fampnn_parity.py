"""Unit and parity tests for the FAMPNN family port (src/aminx/families/fampnn)."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from helpers.published import resolve_published

from aminx.families.fampnn.convert import convert_fampnn_checkpoint
from aminx.families.fampnn.leaf_layout import leaf_digest, load_leaves_by_name, named_leaves
from aminx.families.fampnn import (
  AMINX_TO_FAMPNN_PERM,
  FAMPNN_ALL_CHECKPOINTS,
  FAMPNN_TO_AMINX_PERM,
  FAMPNNDriver,
  FAMPNNModel,
  FAMPNNPrepared,
  FAMPNNProteinFeatures,
  GVPGraphEmbedding,
  SidechainProteinFeatures,
  atom14_to_atom37,
  atom37_to_atom14,
  convert_fampnn_state_dict,
  get_rotation_frames,
  has_fampnn_confidence_head,
  normalize_fampnn_state_dict,
)
from aminx.host.family_driver import DRIVER_BACKED_FAMILY_MODULES, FAMILY_DRIVERS, FamilyBatch
from aminx.io.torch_checkpoint import load_restricted_torch_checkpoint
from aminx.io.weights import family_checkpoints
from aminx.run.options import FAMPNNOptions
from aminx.run.specs import SamplingSpecification

def test_alphabet_permutation_bijection() -> None:
  """Verify FAMPNN <-> Aminx 21-token alphabet permutations are exact inverses."""
  ident_a = np.asarray(FAMPNN_TO_AMINX_PERM)[np.asarray(AMINX_TO_FAMPNN_PERM)]
  ident_f = np.asarray(AMINX_TO_FAMPNN_PERM)[np.asarray(FAMPNN_TO_AMINX_PERM)]
  np.testing.assert_array_equal(ident_a, np.arange(21))
  np.testing.assert_array_equal(ident_f, np.arange(21))
  assert int(FAMPNN_TO_AMINX_PERM[20]) == 20
  assert int(AMINX_TO_FAMPNN_PERM[20]) == 20


def test_atom37_atom14_roundtrip() -> None:
  """Verify atom37_to_atom14 and atom14_to_atom37 preserve all populated heavy atoms."""
  L = 20
  aatype = jnp.arange(L, dtype=jnp.int32)
  coords37 = jax.random.normal(jax.random.PRNGKey(0), (L, 37, 3))
  mask37 = jnp.ones((L, 37), dtype=jnp.float32)
  coords14, mask14 = atom37_to_atom14(coords37, mask37, aatype)
  assert coords14.shape == (L, 14, 3)
  assert mask14.shape == (L, 14)
  rt37, rt_mask37 = atom14_to_atom37(coords14, mask14, aatype)
  assert rt37.shape == (L, 37, 3)
  coords14_rt, mask14_rt = atom37_to_atom14(rt37, rt_mask37, aatype)
  np.testing.assert_allclose(coords14, coords14_rt, atol=1e-6)
  np.testing.assert_allclose(mask14, mask14_rt, atol=1e-6)


def test_atom37_indices_and_reference_match_upstream_order() -> None:
  """Present Atom14 slots use AlphaFold atom37 indices, and sidechains are not at the origin."""
  from aminx.families.fampnn.constants import (
    RESTYPE_ATOM14_TO_ATOM37,
    RESTYPE_ATOM37_MASK,
    RESTYPE_REF_POS_ATOM37,
  )

  # HIS ND1/CD2 and ARG NE/CZ follow atom_order, not the previous swapped columns.
  his = np.asarray(RESTYPE_ATOM14_TO_ATOM37[8])
  arg = np.asarray(RESTYPE_ATOM14_TO_ATOM37[1])
  assert his[6:10].tolist() == [14, 13, 20, 25]
  assert arg[7:11].tolist() == [23, 32, 29, 30]
  # Empty slots are CA. GLY has no CB.
  assert int(RESTYPE_ATOM14_TO_ATOM37[7, 4]) == 1
  ref = np.asarray(RESTYPE_REF_POS_ATOM37)
  mask = np.asarray(RESTYPE_ATOM37_MASK)
  # ARG sidechain atoms past CB are present and not the CA origin.
  arg_side = ref[1, 5:][mask[1, 5:] > 0]
  assert arg_side.shape[0] > 0
  assert float(np.max(np.abs(arg_side))) > 0.5


def test_rotation_frames_so3_orthogonality() -> None:
  """Verify get_rotation_frames produces orthogonal SO(3) matrices with det == +1."""
  key = jax.random.PRNGKey(1)
  bb = jax.random.normal(key, (12, 3, 3))
  R = get_rotation_frames(bb[:, 0, :], bb[:, 1, :], bb[:, 2, :])
  assert R.shape == (12, 3, 3)
  eye = jnp.broadcast_to(jnp.eye(3), (12, 3, 3))
  np.testing.assert_allclose(jnp.matmul(R, jnp.swapaxes(R, -1, -2)), eye, atol=1e-5)
  dets = jnp.linalg.det(R)
  np.testing.assert_allclose(dets, jnp.ones((12,)), atol=1e-5)


def test_gvp_virtual_cb_fallback_in_embedding() -> None:
  """Verify GVPGraphEmbedding substitutes virtual Cb when atom14 index 4 is masked."""
  key = jax.random.PRNGKey(2)
  L = 8
  coords14 = jax.random.normal(key, (L, 14, 3))
  mask14 = jnp.ones((L, 14), dtype=jnp.float32).at[:4, 4].set(0.0)
  aatype_oh = jax.nn.one_hot(jnp.zeros((L,), dtype=jnp.int32), 21)
  mask = jnp.ones((L,), dtype=jnp.float32)
  res_idx = jnp.arange(L, dtype=jnp.int32)
  chain_idx = jnp.zeros((L,), dtype=jnp.int32)

  emb = GVPGraphEmbedding(node_h_dim=(16, 4), edge_h_dim=(8, 1), top_k=4, key=key)
  h_V, h_E, E_idx = emb(coords14, mask14, aatype_oh, mask, res_idx, chain_idx)
  assert h_V[0].shape == (L, 16)
  assert h_V[1].shape == (L, 4, 3)
  assert h_E[0].shape == (L, 4, 8)
  assert h_E[1].shape == (L, 4, 1, 3)
  assert E_idx.shape == (L, 4)
  assert bool(jnp.all(jnp.isfinite(h_V[0])))
  assert bool(jnp.all(jnp.isfinite(h_V[1])))


def test_fa_encoder_and_fampnn_model_forward_variants() -> None:
  """Verify FAMPNNModel forward pass and SidechainConfidenceModule for 0_3 and 0_3_cath."""
  key = jax.random.PRNGKey(3)
  L = 6
  coords37 = jax.random.normal(key, (L, 37, 3))
  mask37 = jnp.ones((L, 37), dtype=jnp.float32)
  aatype = jnp.zeros((L,), dtype=jnp.int32)
  seq_mask = jnp.ones((L,), dtype=jnp.float32)
  mask = jnp.ones((L,), dtype=jnp.float32)
  res_idx = jnp.arange(L, dtype=jnp.int32)
  chain_idx = jnp.zeros((L,), dtype=jnp.int32)

  pf = FAMPNNProteinFeatures(edge_features=32, top_k=4, key=key)
  e_bb, e_idx = pf(coords37, mask, res_idx, chain_idx)
  assert e_bb.shape == (L, 4, 32)
  assert e_idx.shape == (L, 4)

  coords14, mask14 = atom37_to_atom14(coords37, mask37, aatype)
  spf = SidechainProteinFeatures(edge_features=32, top_k=4, key=key)
  e_sc, _ = spf(coords14, mask14, mask, res_idx, chain_idx, e_idx=e_idx)
  assert e_sc.shape == (L, 4, 32)

  model = FAMPNNModel(has_confidence=True, key=key)
  out = model(coords37, mask37, aatype, seq_mask, mask, res_idx, chain_idx)
  assert out.logits_fampnn.shape == (L, 21)
  assert out.logits_aminx.shape == (L, 21)
  assert out.h_v.shape == (L, 128)
  assert model.scn_confidence is not None

  psce = model.scn_confidence(
    coords37, mask37, out.h_v, aatype, mask, res_idx, chain_idx, h_esv=out.h_e, e_idx=out.e_idx,
  )
  assert psce.shape == (L, 37)

  model_cath = FAMPNNModel(has_confidence=False, key=key)
  assert model_cath.scn_confidence is None


def test_driver_score_and_upstream_sampler_shapes() -> None:
  """Verify FAMPNNDriver score:logits, score:nll, and the upstream-faithful MAR+EDM sample path run end to end."""
  key = jax.random.PRNGKey(4)
  L = 6
  coords37 = np.zeros((L, 37, 3), dtype=np.float32)
  coords37[:, 1, 0] = np.arange(L, dtype=np.float32) * 3.8
  coords37[:, 0, 0] = coords37[:, 1, 0] - 1.4
  coords37[:, 2, 0] = coords37[:, 1, 0] + 1.5
  mask37 = np.ones((L, 37), dtype=np.float32)
  mask = np.ones((L,), dtype=np.float32)
  res_idx = np.arange(L, dtype=np.int32)
  chain_idx = np.zeros((L,), dtype=np.int32)
  aatype = np.zeros((L,), dtype=np.int32)

  prep = FAMPNNPrepared(
    atom37_xyz=coords37,
    atom37_mask=mask37,
    mask=mask,
    residue_idx=res_idx,
    chain_idx=chain_idx,
    aatype_aminx=aatype,
    aatype_fampnn=aatype,
  )
  batch = FamilyBatch(input_indices=(0,), arrays={"prepared": (prep,)}, skipped=(), lengths=(L,))

  model = FAMPNNModel(has_confidence=False, has_f_embedder=True, key=key)
  spec = SamplingSpecification(
    inputs=(),
    model_family="fampnn",
    fampnn=FAMPNNOptions(
      checkpoint_id="fampnn_0_3_cath",
      num_seq_steps=1,
      num_scn_steps=2,
      repack_last=False,
      psce_threshold=None,
    ),
    num_samples=1,
    temperature=0.1,
  )
  drv = FAMPNNDriver()
  assert drv.handles(spec, "sample")
  assert drv.handles(spec, "score:logits")
  assert drv.handles(spec, "score:nll")

  logits_res = drv.stages(spec, "score:logits", model)(
    batch, chunk_start=0, chunk_count=1, scalar_dropout=False, dropout_key=key,
  )
  assert logits_res["logits"].shape == (1, L, 21)

  nll_res = drv.stages(spec, "score:nll", model)(
    batch, chunk_start=0, chunk_count=1, scalar_dropout=False, dropout_key=key,
  )
  assert nll_res["nll"].shape == (1, L)

  sample_res = drv.stages(spec, "sample", model)(
    batch, chunk_start=0, chunk_count=1, scalar_dropout=False, dropout_key=key,
  )
  assert sample_res["sequences"].shape == (1, 1, 1, L)
  assert sample_res["packed_atom37_xyz"].shape == (1, 1, 1, L, 37, 3)


def test_checkpoint_conversion_and_host_registration(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify FAMPNN host registration and state_dict converter."""
  _allow_partial_state_dict(monkeypatch)
  assert "fampnn" in DRIVER_BACKED_FAMILY_MODULES
  drv = FAMILY_DRIVERS.get("fampnn")
  assert isinstance(drv, FAMPNNDriver)
  table = family_checkpoints()
  for cid in FAMPNN_ALL_CHECKPOINTS:
    assert cid in table
    assert table[cid].family == "fampnn"
    assert not table[cid].sha256.startswith("fa3000")

  raw = {
    "model.mlp_seq.0.weight": np.ones((128, 128), dtype=np.float32),
    "model.mlp_seq.0.bias": np.zeros((128,), dtype=np.float32),
    "model.mlp_seq.2.weight": np.ones((20, 128), dtype=np.float32),
    "model.mlp_seq.2.bias": np.zeros((20,), dtype=np.float32),
    "scn_std": np.float32(0.64),
  }
  norm = normalize_fampnn_state_dict(raw)
  assert not has_fampnn_confidence_head(norm)
  conv = convert_fampnn_state_dict(raw)
  assert isinstance(conv, FAMPNNModel)
  assert conv.scn_confidence is None


@pytest.mark.parametrize("cid", sorted(FAMPNN_ALL_CHECKPOINTS))
def test_fampnn_published_checkpoints_load_and_forward(cid: str) -> None:
  """Each published FAMPNN file loads through the driver's loader and gives finite logits."""
  from aminx.families.fampnn.driver import _load_fampnn_eqx

  model = _load_fampnn_eqx(resolve_published(cid, "fampnn"), cid)

  length = 6
  coords37 = jax.random.normal(jax.random.PRNGKey(0), (length, 37, 3)) * 3.0
  ones = jnp.ones((length,), dtype=jnp.float32)
  out = model(
    coords37,
    jnp.ones((length, 37), dtype=jnp.float32),
    jnp.zeros((length,), dtype=jnp.int32),
    ones,
    ones,
    jnp.arange(length, dtype=jnp.int32),
    jnp.zeros((length,), dtype=jnp.int32),
  )
  logits = np.asarray(out.logits_fampnn)
  assert logits.shape == (length, 21)
  assert np.isfinite(logits).all()


def test_converted_checkpoint_records_leaf_names_and_loads(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A converted ``.eqx`` loads by the names in its manifest; a longer file is refused."""
  from aminx.families.fampnn.driver import _load_fampnn_eqx

  _allow_partial_state_dict(monkeypatch)

  raw = {
    "model.mlp_seq.0.weight": np.ones((128, 128), dtype=np.float32),
    "scn_std": np.float32(0.64),
  }
  path = tmp_path / "local.eqx"
  model, manifest = convert_fampnn_checkpoint(raw, path, checkpoint_id="fampnn_0_3_cath")
  manifest_path = tmp_path / "local.manifest.json"
  manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

  loaded = _load_fampnn_eqx(path, "fampnn_0_3_cath")
  assert leaf_digest(named_leaves(loaded)) == leaf_digest(named_leaves(model))

  path.write_bytes(path.read_bytes() + _serialised(_A))
  with pytest.raises(ValueError, match="more than"):
    _load_fampnn_eqx(path, "fampnn_0_3_cath")

  del manifest["leaf_names"]
  manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
  with pytest.raises(ValueError, match="more leaves"):
    _load_fampnn_eqx(path, "fampnn_0_3_cath")


class _Toy(eqx.Module):
  first: jax.Array
  second: jax.Array


def _serialised(*arrays: np.ndarray) -> bytes:
  stream = io.BytesIO()
  for array in arrays:
    np.save(stream, array)
  return stream.getvalue()


_A = np.arange(4, dtype=np.float32)
_B = np.arange(4, 8, dtype=np.float32)
_TOY_NAMES = [".first", ".second"]
_TOY_DIGEST = leaf_digest({".first": _A, ".second": _B})


def _load_toy(data: bytes, names: list[str] = _TOY_NAMES, digest: str = _TOY_DIGEST) -> _Toy:
  skeleton = _Toy(jnp.zeros(4, dtype=jnp.float32), jnp.zeros(4, dtype=jnp.float32))
  return load_leaves_by_name(data, skeleton, names, digest=digest)


def test_load_by_name_follows_names_not_file_order() -> None:
  """A file written in another leaf order loads right, and a removed, never-trained norm is skipped."""
  norm = ".embed_graph.W_v_norm0.scalar_norm.weight"
  loaded = _load_toy(
    _serialised(_B, np.ones(3, np.float32), _A), [".second", norm, ".first"]
  )
  np.testing.assert_array_equal(np.asarray(loaded.first), _A)
  np.testing.assert_array_equal(np.asarray(loaded.second), _B)


@pytest.mark.parametrize(
  ("data", "names", "match"),
  [
    (_serialised(_B, _A), _TOY_NAMES, "check value"),
    (_serialised(_A), _TOY_NAMES, "ends or is damaged"),
    (_serialised(_A, _B, _A), _TOY_NAMES, "more than"),
    (_serialised(_A, np.full(4, np.nan, np.float32)), _TOY_NAMES, "non-finite"),
    (_serialised(_A, np.zeros(0, np.float32)), _TOY_NAMES, "model needs"),
    (_serialised(_A, _B[:3]), _TOY_NAMES, "model needs"),
    (_serialised(_A, _B.astype(np.float64)), _TOY_NAMES, "model needs"),
    (_serialised(_A), [".first"], "lacks"),
    (_serialised(_A, _B, _A), [*_TOY_NAMES, ".third"], "no place for"),
    (
      _serialised(_A, _B, np.zeros(3, np.float32)),
      [*_TOY_NAMES, ".embed_graph.W_v_norm0.scalar_norm.weight"],
      "does not hold its initial value",
    ),
  ],
  ids=[
    "swapped", "truncated", "extra", "nan", "empty", "shape", "dtype", "missing", "unknown",
    "trained-norm",
  ],
)
def test_load_by_name_refuses(data: bytes, names: list[str], match: str) -> None:
  """Every way a file can disagree with the model raises instead of loading."""
  with pytest.raises(ValueError, match=match):
    _load_toy(data, names)


# Removed 261104: ``test_fampnn_live_pytorch_vs_jax_graded_parity`` and its helper ``_extract_raw_fampnn_sd``.
# They rebuilt an "upstream-keyed" state dict from the aminx model and restated the upstream equations in torch
# (including the aminx-side formulas for the virtual CB, the GVP LayerNorm epsilon and the sinusoid tables), so they
# checked internal consistency and not upstream output, and they began to fail once aminx was corrected to the real
# upstream code. Parity against the real code and weights is scripts/parity/fampnn_parity.py (sealed oracle dumps
# from scripts/parity/dump_fampnn_oracle.py).


def test_converter_refuses_a_checkpoint_lacking_tensors(tmp_path: Path) -> None:
  """A tensor the file lacks would keep its random value. The message names the tensors."""
  raw = {"model.mlp_seq.0.weight": np.ones((128, 128), dtype=np.float32)}
  path = tmp_path / "partial.eqx"
  with pytest.raises(ValueError, match=r"lacks \d+ tensors.*fa_encoder"):
    convert_fampnn_checkpoint(raw, path, checkpoint_id="fampnn_0_3_cath")
  assert not path.exists()


@pytest.mark.parametrize("cid", sorted(FAMPNN_ALL_CHECKPOINTS))
def test_original_checkpoint_supplies_every_tensor(cid: str) -> None:
  """Each released ``.pt`` loads; with one tensor removed it is refused."""
  pytest.importorskip("torch")
  root = Path(os.environ.get("AMINX_UPSTREAM_REPOS_DIR") or Path.home() / "repos")
  source = root / "fampnn" / "weights" / f"{cid}.pt"
  if not source.is_file():
    pytest.skip(f"original checkpoint not found: {source} (set AMINX_UPSTREAM_REPOS_DIR)")
  state = dict(normalize_fampnn_state_dict(load_restricted_torch_checkpoint(source)))
  convert_fampnn_state_dict(state)
  def _last(prefix: str, leaf: str) -> str:
    depth = max(int(k[len(prefix) :].split(".")[0]) for k in state if k.startswith(prefix))
    return f"{prefix}{depth}.{leaf}"

  # The last layer of each stack by the key its depth could be counted from, a single tensor of
  # each kind, and the whole of the confidence heads.
  removed = [
    ["W_out.weight"],
    ["fa_encoder.W_e.bias"],
    ["scn_std"],
    [_last("fa_encoder.encoder_layers.", "W1.weight")],
    [_last("fa_encoder.decoder_layers.", "W1.weight")],
    [_last("fa_encoder.gvp_encoder.encoder_layers.", "conv.message_func.0.ws.weight")],
    [_last("scn_diffusion.denoiser.blocks.", "mlp.fc1.weight")],
    [k for k in state if k.startswith("scn_confidence.mlp.")],
  ]
  for names in removed:
    assert names and all(name in state for name in names), names
    partial = {key: value for key, value in state.items() if key not in names}
    # Without the ``mlp`` heads the confidence decoder has other shapes, so that drop is refused
    # by shape.
    with pytest.raises(ValueError, match="lacks|no place for|Shape mismatch"):
      convert_fampnn_state_dict(partial)


def _allow_partial_state_dict(monkeypatch: pytest.MonkeyPatch) -> None:
  """Let a test convert a few tensors: it is about something other than completeness."""
  from aminx.families.fampnn import convert

  monkeypatch.setattr(convert, "mark_unsupplied", lambda model: model)

