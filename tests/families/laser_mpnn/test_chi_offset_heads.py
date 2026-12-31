"""LASErMPNN chi-offset heads come from a file, never from a seed.

The heads turn a chi bin into an angle, and later residues see that angle, so the designed
sequence depends on them. A weight file without them must refuse the calls that use them.
"""

from __future__ import annotations

import ast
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


@pytest.mark.parametrize("cid", _PUBLISHED)
def test_published_file_without_heads_refuses_to_sample(cid: str) -> None:
  """Sampling a published file raises; it does not draw heads from the seed."""
  resolve_published(cid, "lasermpnn")
  spec = SamplingSpecification(
    inputs=str(_PDB), model_family="lasermpnn", checkpoint_id=cid, num_samples=1
  )
  with pytest.raises(ValueError, match="chi-offset heads"):
    sample(spec)


def test_published_file_without_heads_refuses_conditional_proofreading() -> None:
  """Conditional proofreading decodes side chains, so it refuses too."""
  resolve_published(_PUBLISHED[0], "lasermpnn")
  spec = _score_spec(checkpoint_id=_PUBLISHED[0], output_kind="proofread_conditional")
  with pytest.raises(ValueError, match="chi-offset heads"):
    score(spec)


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
