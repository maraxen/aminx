"""LASErMPNN chi-offset heads come from a file, never from a seed.

The heads turn a chi bin into an angle, and later residues see that angle, so the designed
sequence depends on them. A weight file without them must refuse the calls that use them.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import equinox as eqx
import jax
import numpy as np
import pytest

pytest.importorskip("prody", reason="LASErMPNN needs the `laser` extra")

from helpers.published import resolve_published  # noqa: E402

from aminx.families.laser_mpnn import driver as laser_driver  # noqa: E402
from aminx.families.laser_mpnn.driver import LASErMPNN, load_joint_decode  # noqa: E402
from aminx.model.laser.joint_decode import LaserJointDecode  # noqa: E402
from aminx.run import sample, score  # noqa: E402
from aminx.run.specs import SamplingSpecification, ScoringSpecification  # noqa: E402

_REPO = Path(__file__).resolve().parents[3]
_PDB = _REPO / "tests/data/1ubq.pdb"
_PUBLISHED = (
  "lasermpnn_nothing_heldout",
  "lasermpnn_noise_ligandmpnn_split",
  "lasermpnn_soluble_65000",
)


def _score_spec(**kwargs: object) -> ScoringSpecification:
  return ScoringSpecification(inputs=str(_PDB), model_family="lasermpnn", **kwargs)


@pytest.fixture
def bare_file(tmp_path: Path) -> Path:
  """A weight file as published up to 0.6.2: the model only."""
  path = tmp_path / "bare.eqx"
  eqx.tree_serialise_leaves(path, LASErMPNN(key=jax.random.PRNGKey(0)))
  return path


def test_file_without_heads_refuses_to_sample(bare_file: Path) -> None:
  """Sampling raises; it does not draw heads from the seed."""
  spec = SamplingSpecification(
    inputs=str(_PDB), model_family="lasermpnn", model_local_path=bare_file, num_samples=1
  )
  with pytest.raises(ValueError, match="chi-offset heads"):
    sample(spec)


def test_file_without_heads_refuses_conditional_proofreading(bare_file: Path) -> None:
  """Conditional proofreading decodes side chains, so it refuses too."""
  spec = _score_spec(model_local_path=bare_file, output_kind="proofread_conditional")
  with pytest.raises(ValueError, match="chi-offset heads"):
    score(spec)


@pytest.mark.requires_weights
@pytest.mark.parametrize("cid", _PUBLISHED)
def test_published_checkpoint_from_an_empty_cache_draws_with_its_heads(
  cid: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Resolve by ``checkpoint_id`` with nothing cached, then sample. Needs the Hub."""
  from huggingface_hub import constants

  cache = tmp_path / "hub"
  monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
  monkeypatch.delenv("AMINX_WEIGHTS_DIR", raising=False)
  monkeypatch.delenv("AMINX_WEIGHTS_REVISION", raising=False)

  path = resolve_published(cid, "lasermpnn")
  assert path.is_relative_to(cache)

  _, in_file = laser_driver._read_eqx(path)  # noqa: SLF001
  assert in_file is not None
  want = jax.tree_util.tree_leaves(eqx.filter(in_file, eqx.is_array))
  for seed in (1, 2):
    spec = SamplingSpecification(
      inputs=str(_PDB),
      model_family="lasermpnn",
      checkpoint_id=cid,
      num_samples=1,
      random_seed=seed,
    )
    got = jax.tree_util.tree_leaves(eqx.filter(load_joint_decode(spec), eqx.is_array))
    assert len(got) == len(want) > 0
    for have, expected in zip(got, want, strict=True):
      np.testing.assert_array_equal(np.asarray(have), np.asarray(expected))
      assert np.isfinite(np.asarray(have)).all()
  arrays = sample(spec)["structures"]["0"]["arrays"]
  coords = np.asarray(arrays["sidechain_coords"])
  assert coords.shape[-2:] == (24, 3)
  assert np.isfinite(np.asarray(arrays["chi_deg"])[np.asarray(arrays["chi_mask"]) > 0]).all()


def _write_torch_checkpoint(path: Path) -> None:
  """A torch checkpoint in the original layout, holding a random hydrogen-building model."""
  torch = pytest.importorskip("torch")
  model = LASErMPNN(key=jax.random.PRNGKey(3), build_hydrogens=True)
  joint = LaserJointDecode(key=jax.random.PRNGKey(4))
  state = {}
  for tree, prefixes in (
    (model.encoder, laser_driver._ENCODER_PREFIXES),  # noqa: SLF001
    (model.decoder, laser_driver._DECODER_PREFIXES),  # noqa: SLF001
    (joint, ("chi_offset_prediction_layers.",)),
  ):
    for key, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
      name = jax.tree_util.keystr(key).replace("[", ".").replace("]", "").lstrip(".")
      if eqx.is_array(leaf) and name.startswith(prefixes):
        state[name] = torch.from_numpy(np.array(leaf))
  for suffix, table in (("period", model.period_index), ("group", model.group_index)):
    state[f"ligand_featurizer.atomic_number_idx_to_{suffix}_idx"] = torch.from_numpy(
      np.array(table)
    )
  structure = {
    "pr_pr_knn_graph_k": int(model.pr_pr_knn_graph_k),
    "lig_pr_knn_graph_k": int(model.lig_pr_knn_graph_k),
    "lig_lig_knn_graph_k": int(model.lig_lig_knn_graph_k),
    "lig_pr_distance_cutoff": float(model.lig_pr_distance_cutoff),
  }
  params = {"model_params": {"graph_structure": structure, "build_hydrogens": True}}
  torch.save({"model_state_dict": state, "params": params}, path)


def _original_checkpoint() -> Path:
  root = Path(os.environ.get("AMINX_UPSTREAM_REPOS_DIR") or Path.home() / "repos")
  return root / "LASErMPNN/model_weights/laser_weights_0p1A_nothing_heldout.pt"


@pytest.mark.parametrize("which", ["synthetic", "original"])
def test_converted_file_designs_like_the_torch_checkpoint(tmp_path: Path, which: str) -> None:
  """``convert_torch_to_eqx`` writes what loading needs: same sample arrays, hydrogens too."""
  if which == "synthetic":
    source = tmp_path / "model.pt"
    _write_torch_checkpoint(source)
  else:
    pytest.importorskip("torch")
    source = _original_checkpoint()
    if not source.is_file():
      pytest.skip(f"original checkpoint not found: {source} (set AMINX_UPSTREAM_REPOS_DIR)")
  converted = tmp_path / "converted.eqx"
  laser_driver.convert_torch_to_eqx(source, converted)

  def _sample(weights: Path) -> dict[str, np.ndarray]:
    spec = SamplingSpecification(
      inputs=str(_PDB),
      model_family="lasermpnn",
      model_local_path=weights,
      num_samples=1,
      random_seed=3,
    )
    return {k: np.asarray(v) for k, v in sample(spec)["structures"]["0"]["arrays"].items()}

  want, got = _sample(source), _sample(converted)
  assert want.keys() == got.keys()
  for name, value in want.items():
    assert value.size, name
    np.testing.assert_array_equal(got[name], value, err_msg=name, strict=True)


def test_heads_are_the_ones_in_the_file(tmp_path: Path) -> None:
  """A file with heads gives exactly them, whatever the run's seed."""
  model = LASErMPNN(key=jax.random.PRNGKey(0))
  joint = LaserJointDecode(key=jax.random.PRNGKey(5))
  path = tmp_path / "with_heads.eqx"
  eqx.tree_serialise_leaves(path, (model, joint))
  for seed in (1, 2):
    spec = SamplingSpecification(
      inputs=str(_PDB), model_family="lasermpnn", model_local_path=path, random_seed=seed
    )
    loaded = load_joint_decode(spec)
    for got, want in zip(
      jax.tree_util.tree_leaves(eqx.filter(loaded, eqx.is_array)),
      jax.tree_util.tree_leaves(eqx.filter(joint, eqx.is_array)),
      strict=True,
    ):
      np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.parametrize("extra", [0, 3], ids=["no-heads", "trailing-bytes"])
def test_file_without_whole_heads_is_refused(tmp_path: Path, extra: int) -> None:
  """No heads, or a damaged tail, raises."""
  path = tmp_path / "bare.eqx"
  eqx.tree_serialise_leaves(path, LASErMPNN(key=jax.random.PRNGKey(0)))
  path.write_bytes(path.read_bytes() + b"abc"[:extra])
  spec = SamplingSpecification(inputs=str(_PDB), model_family="lasermpnn", model_local_path=path)
  with pytest.raises(ValueError, match="chi-offset heads"):
    load_joint_decode(spec)


def test_torch_checkpoint_missing_a_head_tensor_is_refused(tmp_path: Path) -> None:
  """A ``.pt`` must supply every head tensor."""
  torch = pytest.importorskip("torch")
  joint = LaserJointDecode(key=jax.random.PRNGKey(0))
  state = {
    jax.tree_util.keystr(key).lstrip(".").replace("[", ".").replace("]", ""): torch.from_numpy(
      np.array(leaf)
    )
    for key, leaf in jax.tree_util.tree_flatten_with_path(joint)[0]
    if eqx.is_array(leaf)
  }
  assert len(state) == 24
  del state[next(iter(state))]
  path = tmp_path / "partial.pt"
  torch.save({"model_state_dict": state}, path)
  spec = SamplingSpecification(inputs=str(_PDB), model_family="lasermpnn", model_local_path=path)
  with pytest.raises(ValueError, match="chi-offset"):
    load_joint_decode(spec)


def test_no_family_module_is_built_from_a_run_seed() -> None:
  """A module keyed by ``random_seed`` is weights made up at run time."""
  offenders = []
  for path in sorted((_REPO / "src/aminx/families").rglob("*.py")):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
      if not isinstance(node, ast.Call):
        continue
      name = getattr(node.func, "id", getattr(node.func, "attr", ""))
      if not name[:1].isupper():
        continue
      for keyword in node.keywords:
        if keyword.arg == "key" and "seed" in ast.unparse(keyword.value):
          offenders.append(f"{path.name}:{node.lineno} {name}")
  assert not offenders, offenders
