# ruff: noqa: S101
"""LaserDriver seam: registration, alphabet boundary, and nll versus logits."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("prody", reason="needs the laser extra")

from aminx.model.laser.joint_decode import LaserJointDecode  # noqa: E402
from aminx.families.laser_mpnn.driver import (
  ALPHABET,
  CANONICAL_OF_LASER,
  LASER_ALPHABET,
  LASER_OF_CANONICAL,
  LASErMPNN,
  LaserDriver,
)
from aminx.host.family_driver import FAMILY_DRIVERS
from aminx.host.runner import score
from aminx.run.options import LaserOptions
from aminx.run.specs import ScoringSpecification
import ast
import os
from helpers.published import resolve_published
from aminx.families.laser_mpnn import driver as laser_driver
from aminx.families.laser_mpnn.driver import load_joint_decode
from aminx.run import sample
from aminx.run.specs import SamplingSpecification


def _atom(
  serial: int,
  name: str,
  resname: str,
  chain: str,
  resseq: int,
  x: float,
  y: float,
  z: float,
  *,
  element: str,
  het: bool = False,
) -> str:
  record = "HETATM" if het else "ATOM  "
  return (
    f"{record}{serial:5d} {name:>4} {resname:>3} {chain}"
    f"{resseq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{0.00:6.2f}          {element:>2}"
  )


def _write_pdb(path: Path) -> str:
  """Two alanines plus one ligand carbon so the ligand kNN is non-empty."""
  lines = [
    _atom(1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0, element="N"),
    _atom(2, "CA", "ALA", "A", 1, 1.5, 0.0, 0.0, element="C"),
    _atom(3, "C", "ALA", "A", 1, 2.5, 1.0, 0.0, element="C"),
    _atom(4, "O", "ALA", "A", 1, 2.2, 2.2, 0.0, element="O"),
    _atom(5, "CB", "ALA", "A", 1, 1.5, -1.4, 0.5, element="C"),
    _atom(6, "N", "ALA", "A", 2, 3.8, 1.2, 0.0, element="N"),
    _atom(7, "CA", "ALA", "A", 2, 5.0, 2.0, 0.0, element="C"),
    _atom(8, "C", "ALA", "A", 2, 6.2, 1.2, 0.4, element="C"),
    _atom(9, "O", "ALA", "A", 2, 6.4, 0.0, 0.2, element="O"),
    _atom(10, "CB", "ALA", "A", 2, 5.2, 3.2, 0.8, element="C"),
    _atom(11, "C1", "LIG", "B", 1, 8.0, 2.0, 1.0, element="C", het=True),
  ]
  path.write_text("\n".join(lines) + "\n", encoding="utf-8")
  return "AA"


@pytest.fixture
def registered() -> Iterator[LaserDriver]:
  driver = LaserDriver()
  FAMILY_DRIVERS.register("lasermpnn")(driver)
  yield driver
  FAMILY_DRIVERS.discard("lasermpnn")


@pytest.fixture
def model_path(tmp_path: Path) -> Path:
  path = tmp_path / "tiny.eqx"
  eqx.tree_serialise_leaves(
    path, (LASErMPNN(key=jax.random.PRNGKey(0)), LaserJointDecode(key=jax.random.PRNGKey(0)))
  )
  return path


def test_registration_and_handles(registered: LaserDriver, tmp_path: Path) -> None:
  import aminx.families.laser_mpnn as laser_mpnn

  driver = FAMILY_DRIVERS.get("lasermpnn")
  assert driver is registered
  assert driver is not None
  assert driver.name == "lasermpnn"
  assert driver.options_type is LaserOptions
  assert driver.mpnn_fallback_purposes == frozenset()
  assert laser_mpnn.LaserDriver is LaserDriver
  assert driver.handles(None, "sample")
  assert driver.handles(None, "score:nll")
  assert driver.handles(None, "score:logits")
  assert driver.handles(None, "score:proofread_unconditional")
  assert driver.handles(None, "score:proofread_conditional")
  for purpose in (
    "score:energy",
    "score:ddg",
    "jacobian",
    "inspect",
  ):
    assert not driver.handles(None, purpose)
  model = LASErMPNN(key=jax.random.PRNGKey(1))
  assert driver.mpnn_core(model) is None
  weights = tmp_path / "roundtrip.eqx"
  eqx.tree_serialise_leaves(weights, model)
  loaded = driver.load(
    ScoringSpecification(
      inputs="unused.pdb",
      model_family="lasermpnn",
      checkpoint_id="lasermpnn_test",
      model_local_path=weights,
      output_kind="nll",
      sequences_to_score=["A"],
    ),
  )
  assert isinstance(loaded, LASErMPNN)


def test_alphabet_boundary_is_a_bijection() -> None:
  laser_of = [int(index) for index in np.asarray(LASER_OF_CANONICAL)]
  canonical_of = [int(index) for index in np.asarray(CANONICAL_OF_LASER)]
  assert len(laser_of) == 21
  assert sorted(laser_of) == list(range(21))
  assert [canonical_of[index] for index in laser_of] == list(range(21))
  for canonical, laser in enumerate(laser_of):
    assert LASER_ALPHABET[laser] == ALPHABET[canonical]
    assert ALPHABET[canonical_of[laser]] == LASER_ALPHABET[laser]
  # E and Q are the letters whose LASEr slots are not the AlphaFold slots.
  assert LASER_ALPHABET.index("E") != ALPHABET.index("E")


def test_nll_matches_gathered_log_softmax(registered: LaserDriver, tmp_path: Path, model_path: Path) -> None:
  del registered
  pdb = tmp_path / "complex.pdb"
  native = _write_pdb(pdb)
  mutant = "AG"
  spec_kwargs = {
    "inputs": str(pdb),
    "model_family": "lasermpnn",
    "checkpoint_id": "lasermpnn_test",
    "model_local_path": model_path,
    "sequences_to_score": [native, mutant],
    "random_seed": 3,
  }
  nll = score(ScoringSpecification(output_kind="nll", **spec_kwargs))
  logits = score(ScoringSpecification(output_kind="logits", **spec_kwargs))
  nll_rows = np.asarray(nll["structures"]["0"]["arrays"]["nll"])
  logit_rows = np.asarray(logits["structures"]["0"]["arrays"]["logits"])
  assert nll_rows.shape[0] == 2
  assert logit_rows.shape == (2, nll_rows.shape[1], 21)
  log_prob = np.asarray(jax.nn.log_softmax(jnp.asarray(logit_rows), axis=-1))
  for row, sequence in enumerate((native, mutant)):
    index = np.asarray([ALPHABET.index(letter) for letter in sequence], dtype=np.int32)
    gathered = -log_prob[row, np.arange(index.shape[0]), index]
    np.testing.assert_allclose(nll_rows[row], gathered, rtol=0, atol=0)


def _proofread(model_path: Path, pdb: Path, *, dropout: bool, seed: int = 3) -> np.ndarray:
  """``proofread_mean`` for one tiny complex. Two orders, two reps."""
  result = score(
    ScoringSpecification(
      inputs=str(pdb),
      model_family="lasermpnn",
      checkpoint_id="lasermpnn_test",
      model_local_path=model_path,
      output_kind="proofread_conditional",
      sequences_to_score=["AA"],
      random_seed=seed,
      laser=LaserOptions(
        n_decoding_orders=2,
        n_dropouts=2,
        proofread_dropout=dropout,
      ),
    ),
  )
  return np.asarray(result["structures"]["0"]["arrays"]["proofread_mean"])


def test_proofread_conditional_runs_without_an_injected_mask_catalog(
  registered: LaserDriver,
  tmp_path: Path,
  model_path: Path,
) -> None:
  """Production proofreading injects no masks and must still run.

  Regression for debt #2422. The parity vehicle replays a recorded catalog, so
  a mask miss there is a broken replay and raises; production records nothing,
  so every call is a miss and the same raise took the whole purpose down. No
  test drove this path, which is why a raise on the default options survived.
  """
  del registered
  pdb = tmp_path / "complex.pdb"
  _write_pdb(pdb)
  mean = _proofread(model_path, pdb, dropout=True)
  assert mean.ndim >= 2
  assert np.isfinite(mean).all()


def test_proofread_dropout_actually_perturbs_the_ensemble(
  registered: LaserDriver,
  tmp_path: Path,
  model_path: Path,
) -> None:
  """Dropout on and off must disagree at one seed.

  The seed fixes the decoding orders and the inverse-CDF draws, so the only
  thing left to differ is the keep-masks. An all-ones keep -- the shape a
  missing mask used to take -- would make these two runs identical, which is
  the silent failure a bare does-it-crash check cannot see.
  """
  del registered
  pdb = tmp_path / "complex.pdb"
  _write_pdb(pdb)
  live = _proofread(model_path, pdb, dropout=True)
  off = _proofread(model_path, pdb, dropout=False)
  assert live.shape == off.shape
  assert not np.allclose(live, off)
  # Same seed twice is the same answer: the draws are keyed, not ambient.
  np.testing.assert_array_equal(live, _proofread(model_path, pdb, dropout=True))


def test_proofread_unconditional_matches_its_declared_schema(
  registered: LaserDriver,
  tmp_path: Path,
  model_path: Path,
) -> None:
  """The cheaper proofread purpose carried the same stray candidate axis.

  One forward pass, no dropout ensemble, so this fails on the result-schema
  mismatch alone rather than on anything to do with mask replay.
  """
  del registered
  pdb = tmp_path / "complex.pdb"
  _write_pdb(pdb)
  result = score(
    ScoringSpecification(
      inputs=str(pdb),
      model_family="lasermpnn",
      checkpoint_id="lasermpnn_test",
      model_local_path=model_path,
      output_kind="proofread_unconditional",
      sequences_to_score=["AA"],
      random_seed=3,
    ),
  )
  arrays = result["structures"]["0"]["arrays"]
  mean = np.asarray(arrays["proofread_mean"])
  ids = np.asarray(arrays["residue_ids"])
  assert mean.ndim == 2
  assert mean.shape[-1] == 21
  assert ids.shape == (mean.shape[0],)
  assert np.isfinite(mean).all()
  # Softmax rows, so each focus row sums to one.
  np.testing.assert_allclose(mean.sum(axis=-1), np.ones(mean.shape[0]), atol=1e-5)


# --- chi-offset heads --------------------------------------------------------------------------
# LASErMPNN chi-offset heads come from a file, never from a seed.
#
# The heads turn a chi bin into an angle, and later residues see that angle, so the designed
# sequence depends on them. A weight file without them must refuse the calls that use them.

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


@pytest.mark.usefixtures("registered")
def test_file_without_heads_refuses_to_sample(bare_file: Path) -> None:
  """Sampling raises; it does not draw heads from the seed."""
  spec = SamplingSpecification(
    inputs=str(_PDB), model_family="lasermpnn", model_local_path=bare_file, num_samples=1
  )
  with pytest.raises(ValueError, match="chi-offset heads"):
    sample(spec)
@pytest.mark.usefixtures("registered")
def test_file_without_heads_refuses_conditional_proofreading(bare_file: Path) -> None:
  """Conditional proofreading decodes side chains, so it refuses too."""
  spec = _score_spec(model_local_path=bare_file, output_kind="proofread_conditional")
  with pytest.raises(ValueError, match="chi-offset heads"):
    score(spec)


@pytest.mark.usefixtures("registered")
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


@pytest.mark.usefixtures("registered")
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


_ORIGINALS = (
  "laser_weights_0p1A_nothing_heldout.pt",
  "laser_weights_0p1A_noise_ligandmpnn_split.pt",
  "soluble_weights_no_heldout_drop_clusters_optstep_65000.pt",
)
_DECODER_TENSOR = "protein_decoder_layers.0.hetgat.subgats.0.gatW.weight"


@pytest.mark.parametrize("name", _ORIGINALS)
def test_original_checkpoint_supplies_every_tensor(name: str) -> None:
  """Each released ``.pt`` loads: no tensor of the model or the heads is lacking."""
  pytest.importorskip("torch")
  source = _original_checkpoint().with_name(name)
  if not source.is_file():
    pytest.skip(f"original checkpoint not found: {source} (set AMINX_UPSTREAM_REPOS_DIR)")
  laser_driver._load_torch(source, strict=True)  # noqa: SLF001
  laser_driver._joint_from_torch(laser_driver._torch_blob(source), source)  # noqa: SLF001


def _edit_torch_checkpoint(path: Path, *, drop: str | None = None, nan: str | None = None) -> None:
  torch = pytest.importorskip("torch")
  _write_torch_checkpoint(path)
  blob = torch.load(path, weights_only=False)
  if drop is not None:
    del blob["model_state_dict"][drop]
  if nan is not None:
    name = next(key for key in blob["model_state_dict"] if key.startswith(nan))
    blob["model_state_dict"][name].view(-1)[0] = float("nan")
  torch.save(blob, path)


def test_torch_checkpoint_lacking_a_model_tensor_is_refused(tmp_path: Path) -> None:
  """It would keep a random value. The loader and the converter both name it."""
  source = tmp_path / "partial.pt"
  _edit_torch_checkpoint(source, drop=_DECODER_TENSOR)
  for strict in (True, False):
    with pytest.raises(ValueError, match=r"lacks 1 tensors.*gatW"):
      laser_driver._load_torch(source, strict=strict)  # noqa: SLF001
  with pytest.raises(ValueError, match=r"lacks 1 tensors.*gatW"):
    laser_driver.convert_torch_to_eqx(source, tmp_path / "out.eqx")
  assert not (tmp_path / "out.eqx").exists()


@pytest.mark.parametrize("prefix", [_DECODER_TENSOR, "chi_offset_prediction_layers."])
def test_torch_checkpoint_with_a_nan_is_refused(tmp_path: Path, prefix: str) -> None:
  """Non-finite values are refused, in the model and in the heads."""
  source = tmp_path / "nan.pt"
  _edit_torch_checkpoint(source, nan=prefix)
  with pytest.raises(ValueError, match="non-finite"):
    laser_driver.convert_torch_to_eqx(source, tmp_path / "out.eqx")


@pytest.mark.parametrize("where", ["model", "heads"])
def test_eqx_file_with_a_nan_is_refused(tmp_path: Path, where: str) -> None:
  """A serialised file with NaN in the model or in the heads does not load."""
  model = LASErMPNN(key=jax.random.PRNGKey(0))
  joint = LaserJointDecode(key=jax.random.PRNGKey(0))

  def _poison(tree: eqx.Module) -> eqx.Module:
    index = next(
      i for i, leaf in enumerate(jax.tree_util.tree_leaves(tree)) if eqx.is_inexact_array(leaf)
    )
    leaf = jax.tree_util.tree_leaves(tree)[index]
    return eqx.tree_at(
      lambda t: jax.tree_util.tree_leaves(t)[index], tree, jnp.full_like(leaf, jnp.nan)
    )

  trees = (_poison(model), joint) if where == "model" else (model, _poison(joint))
  path = tmp_path / "nan.eqx"
  eqx.tree_serialise_leaves(path, trees)
  spec = SamplingSpecification(inputs=str(_PDB), model_family="lasermpnn", model_local_path=path)
  with pytest.raises(ValueError, match="non-finite"):
    load_joint_decode(spec)


def test_published_file_without_its_manifest_is_refused(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Loading it so would drop the hydrogens. The message names both ways out."""
  path = tmp_path / "copied.eqx"
  eqx.tree_serialise_leaves(path, LASErMPNN(key=jax.random.PRNGKey(0)))
  entry = SimpleNamespace(family="lasermpnn", sha256=hashlib.sha256(path.read_bytes()).hexdigest())
  monkeypatch.setattr(laser_driver, "family_checkpoints", lambda: {"lasermpnn_unit": entry})
  spec = SamplingSpecification(inputs=str(_PDB), model_family="lasermpnn", model_local_path=path)
  with pytest.raises(ValueError, match=r"copied\.json.*checkpoint_id='lasermpnn_unit'"):
    load_joint_decode(spec)

