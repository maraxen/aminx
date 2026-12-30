"""Campaign rows of a multi-design driver arm: each draws its own share of one design set."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from aminx.host import campaign
from aminx.run.options import CalibyOptions, FAMPNNOptions, PottsMPNNOptions
from aminx.run.specs import SamplingSpecification

PDB = str(Path(__file__).resolve().parents[1] / "data" / "1ubq.pdb")


def _plan(tmp_path: Path, family: str, designs: int, chunk: int, **extra: object) -> list[dict]:
  # A driver family reaches a campaign as a backend arm of an MPNN base specification.
  spec = SamplingSpecification(inputs=PDB, **extra)
  return campaign.plan_campaign_manifest(
    base_spec=spec,
    campaign_id="chunks",
    designs_per_library_type=designs,
    samples_chunk_size=chunk,
    output_root=tmp_path,
    backends=[family],
  )


@pytest.mark.parametrize("family", ["pottsmpnn", "lasermpnn", "caliby", "fampnn"])
def test_each_row_asks_for_its_own_share(family: str, tmp_path: Path) -> None:
  rows = _plan(tmp_path, family, 5, 2)
  payloads = [row["sampling_spec"] for row in rows]
  assert [p["num_samples"] for p in payloads] == [2, 2, 1]
  assert [p["sample_count"] for p in payloads] == [2, 2, 1]
  assert [p["sample_start"] for p in payloads] == [0, 2, 4]


def test_a_family_with_one_design_per_call_is_refused_at_planning(tmp_path: Path) -> None:
  with pytest.raises(ValueError, match="designs_per_library_type=1"):
    _plan(tmp_path, "protonpottsmpnn", 3, 1)
  assert len(_plan(tmp_path, "protonpottsmpnn", 1, 1)) == 1


def test_an_optimize_path_refuses_a_later_chunk(tmp_path: Path) -> None:
  from aminx.host.runner import sample  # noqa: PLC0415

  fasta = tmp_path / "in.fasta"
  fasta.write_text(">a\nMQIF\n")
  spec = SamplingSpecification(
    inputs=PDB,
    model_family="pottsmpnn",
    sample_start=2,
    potts_mpnn=PottsMPNNOptions(optimize_fasta=str(fasta)),
  )
  with pytest.raises(ValueError, match="one result per input sequence"):
    sample(spec)


def _weights(family: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
  """Spec keywords that load a small random model for ``family``."""
  import equinox as eqx  # noqa: PLC0415
  import jax  # noqa: PLC0415


  if family == "pottsmpnn":
    from aminx.families.potts_mpnn.model import PottsMPNN  # noqa: PLC0415

    path = tmp_path / "potts.eqx"
    eqx.tree_serialise_leaves(path, PottsMPNN(key=jax.random.PRNGKey(0)))
    return {"model_local_path": str(path), "temperature": 1.0}
  if family == "lasermpnn":
    from aminx.families.laser_mpnn.driver import LASErMPNN  # noqa: PLC0415

    path = tmp_path / "laser.eqx"
    eqx.tree_serialise_leaves(path, LASErMPNN(key=jax.random.PRNGKey(0)))
    return {"model_local_path": str(path), "temperature": 1.0}
  if family == "fampnn":
    from aminx.families.fampnn import driver  # noqa: PLC0415
    from tests.host.test_campaign_pack import _tiny_fampnn_model  # noqa: PLC0415

    model = _tiny_fampnn_model()
    monkeypatch.setattr(driver, "_resolve_driver_checkpoint", lambda *_a, **_k: tmp_path / "x.eqx")
    monkeypatch.setattr(driver, "_load_fampnn_eqx", lambda *_a, **_k: model)
    return {"temperature": 1.0}
  if family == "caliby":
    from aminx.families.caliby.driver import CalibyDriver  # noqa: PLC0415
    from tests.families.caliby.test_omit_aa import _toy_potts_model  # noqa: PLC0415

    model = _toy_potts_model()
    monkeypatch.setattr(CalibyDriver, "load", lambda *_a, **_k: model)
    return {"temperature": 1.0}
  msg = family
  raise AssertionError(msg)


def _run(row: dict) -> dict[str, np.ndarray]:
  unsaved = {"output_path": None, "output_zarr_path": None, "output_h5_path": None}
  spec = SamplingSpecification(**{**row["sampling_spec"], **unsaved})
  return _sampled(spec)


def _sampled(spec: SamplingSpecification) -> dict[str, np.ndarray]:
  from aminx.host.runner import sample  # noqa: PLC0415

  # Few sampler steps: the key scheme under test does not depend on the step count.
  if spec.model_family == "fampnn":
    spec = replace(spec, fampnn=FAMPNNOptions(num_seq_steps=2, num_scn_steps=2))
  if spec.model_family == "caliby":
    spec = replace(spec, caliby=CalibyOptions(potts_sweeps=8))
  (structure,) = sample(spec)["structures"].values()
  return {name: np.asarray(value) for name, value in structure["arrays"].items()}


@pytest.mark.parametrize("family", ["pottsmpnn", "lasermpnn", "caliby", "fampnn"])
def test_chunks_differ_and_join_into_the_one_piece_run(
  family: str,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  extra = _weights(family, tmp_path, monkeypatch)
  (whole,) = _plan(tmp_path, family, 4, 4, **extra)
  parts = [_run(row) for row in _plan(tmp_path, family, 4, 2, **extra)]
  one = _run(whole)

  key = "sequences" if family in ("caliby", "fampnn") else "sequence"
  assert not np.array_equal(parts[0][key], parts[1][key])
  axis = 0
  for name, value in one.items():
    if name == "sample_rank" or value.ndim == 0:
      continue  # a rank among the designs of one call
    if value.shape[axis] != 4:
      continue
    joined = np.concatenate([part[name] for part in parts], axis=axis)
    if np.issubdtype(value.dtype, np.integer):
      np.testing.assert_array_equal(joined, value, err_msg=name)
    else:
      np.testing.assert_allclose(joined, value, rtol=0, atol=1e-5, err_msg=name)


@pytest.mark.parametrize("family", ["pottsmpnn", "lasermpnn", "caliby", "fampnn"])
def test_a_memory_chunk_inside_one_call_draws_the_same_designs(
  family: str,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  extra = _weights(family, tmp_path, monkeypatch)
  key = "sequences" if family in ("caliby", "fampnn") else "sequence"
  results = [
    _sampled(
      SamplingSpecification(
        inputs=PDB,
        model_family=family,
        num_samples=4,
        samples_chunk_size=size,
        **extra,
      )
    )[key]
    for size in (None, 2)
  ]
  np.testing.assert_array_equal(results[0], results[1])


def test_a_negative_sample_start_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  from aminx.host.runner import sample  # noqa: PLC0415

  extra = _weights("pottsmpnn", tmp_path, monkeypatch)
  spec = SamplingSpecification(inputs=PDB, model_family="pottsmpnn", sample_start=-2, **extra)
  with pytest.raises(ValueError, match="non-negative"):
    sample(spec)


def test_laser_rows_state_that_the_ligand_is_read(tmp_path: Path) -> None:
  rows = _plan(tmp_path, "lasermpnn", 1, 1)
  assert [row["ligand_conditioning"] for row in rows] == [True]
  assert [row["sampling_spec"]["ligand_conditioning"] for row in rows] == [True]
  other = _plan(tmp_path, "pottsmpnn", 1, 1)
  assert [row["ligand_conditioning"] for row in other] == [False]


def test_a_laser_arm_refuses_ligand_conditioning_false_at_planning(tmp_path: Path) -> None:
  with pytest.raises(ValueError, match="ignore_ligand"):
    _plan(tmp_path, "lasermpnn", 1, 1, ligand_conditioning=False)
  assert _plan(tmp_path, "pottsmpnn", 1, 1, ligand_conditioning=False)


def test_a_laser_row_with_false_is_refused_when_run(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A row planned by an earlier version says False and would have read the ligand."""
  extra = _weights("lasermpnn", tmp_path, monkeypatch)
  (row,) = _plan(tmp_path, "lasermpnn", 1, 1, **extra)
  old = {**row, "sampling_spec": {**row["sampling_spec"], "ligand_conditioning": False}}
  with pytest.raises(ValueError, match="ligand_ablation"):
    _run(old)


def test_a_planned_laser_row_samples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  extra = _weights("lasermpnn", tmp_path, monkeypatch)
  (row,) = _plan(tmp_path, "lasermpnn", 1, 1, **extra)
  assert _run(row)["sequence"].shape[0] == 1


def _stored(row: dict) -> dict[str, np.ndarray]:
  """The arrays a row wrote, by their path in its store without the structure and chunk keys."""
  import zarr  # noqa: PLC0415

  root = zarr.open_group(row["sampling_spec"]["output_zarr_path"], mode="r")
  found: dict[str, np.ndarray] = {}
  for path, node in root.members(max_depth=None):
    if isinstance(node, zarr.Array):
      name = path.rsplit("/", 1)[-1]
      assert name not in found, sorted(path for path, _ in root.members(max_depth=None))
      found[name] = np.asarray(node[:])
  return found


def test_two_rows_run_and_their_stores_join(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  extra = _weights("pottsmpnn", tmp_path, monkeypatch)
  rows = _plan(tmp_path / "parts", "pottsmpnn", 4, 2, **extra)
  whole = _plan(tmp_path / "whole", "pottsmpnn", 4, 4, **extra)
  for index in range(len(rows)):
    campaign.run_manifest_row(rows, row_index=index)
  campaign.run_manifest_row(whole, row_index=0)

  first, second = (_stored(row) for row in rows)
  one = _stored(whole[0])
  assert not np.array_equal(first["sequence"], second["sequence"])
  for name in ("sequence", "refined_sequence"):
    np.testing.assert_array_equal(np.concatenate([first[name], second[name]]), one[name])


def test_a_remainder_of_one_design_keeps_its_sequence(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """``refined_sequence`` of a one-design row is not compared: upstream refines it in another order."""
  extra = _weights("pottsmpnn", tmp_path, monkeypatch)
  parts = [_run(row) for row in _plan(tmp_path, "pottsmpnn", 3, 2, **extra)]
  (whole,) = _plan(tmp_path, "pottsmpnn", 3, 3, **extra)
  one = _run(whole)
  np.testing.assert_array_equal(np.concatenate([p["sequence"] for p in parts]), one["sequence"])
  np.testing.assert_array_equal(parts[0]["refined_sequence"], one["refined_sequence"][:2])
