"""Campaign rows of a multi-design driver arm: each draws its own share of one design set."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from aminx.host import campaign, family_runner
from aminx.run.options import CalibyOptions, FAMPNNOptions, LaserOptions, PottsMPNNOptions
from aminx.run.specs import SamplingSpecification
from tests.host._strict_compare import assert_differs, assert_same
from tests.host.test_ligand_context_refusal import bound_structure

PDB = str(Path(__file__).resolve().parents[1] / "data" / "1ubq.pdb")
# Arrays that hold NaN by design; both sides must have it at the same places. LASErMPNN writes NaN
# for a side chain angle (``chi_deg``) or atom (``sidechain_coords``) that a residue does not have.
NONFINITE = {"chi_deg", "sidechain_coords"}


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
    from aminx.model.laser.joint_decode import LaserJointDecode  # noqa: PLC0415

    path = tmp_path / "laser.eqx"
    # The model, then the chi-offset heads, as a published file holds them.
    key = jax.random.PRNGKey(0)
    eqx.tree_serialise_leaves(path, (LASErMPNN(key=key), LaserJointDecode(key=key)))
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
  assert_differs(parts[0][key], parts[1][key], key)
  compared = []
  for name, value in one.items():
    if name == "sample_rank" or value.ndim == 0 or value.shape[0] != 4:
      continue  # not one entry per design
    for part in parts:
      assert part[name].shape == (2, *value.shape[1:]), name
    joined = np.concatenate([part[name] for part in parts])
    assert_same(joined, value, name, atol=1e-5, nonfinite_allowed=name in NONFINITE)
    compared.append(value.dtype.kind)
  assert "f" in compared, sorted(one)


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
  assert results[0].shape[0] == 4
  assert_same(results[0], results[1], key)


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
  (planned,) = _plan(tmp_path, "lasermpnn", 1, 1, **extra)
  bound = str(bound_structure(tmp_path))
  row = {**planned, "sampling_spec": {**planned["sampling_spec"], "inputs": bound}}
  old = {**row, "sampling_spec": {**row["sampling_spec"], "ligand_conditioning": False}}
  with pytest.raises(ValueError, match="Remove the ligand_conditioning key, or plan the campaign"):
    _run(old)
  # Following the advice: an earlier version read the ligand, as a row without the key does.
  followed = {
    **old,
    "sampling_spec": {
      name: value for name, value in old["sampling_spec"].items() if name != "ligand_conditioning"
    },
  }
  with monkeypatch.context() as patch:
    patch.setattr(family_runner, "refuse_unhonoured_options", lambda *_args: None)
    before = _run(old)["sequence"]  # what the old row gave before it was refused
  assert_same(_run(followed)["sequence"], before, "sequence")
  # Control: on this structure, leaving the ligand out changes what is compared.
  unsaved = {"output_path": None, "output_zarr_path": None, "output_h5_path": None}
  spec = SamplingSpecification(**{**followed["sampling_spec"], **unsaved})
  left_out = _sampled(replace(spec, laser=LaserOptions(ignore_ligand=True)))
  assert_differs(left_out["sequence"], before, "sequence")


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
  assert_differs(first["sequence"], second["sequence"], "sequence")
  for name in ("sequence", "refined_sequence"):
    assert_same(np.concatenate([first[name], second[name]]), one[name], name)


def test_a_remainder_of_one_design_keeps_its_sequence(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """``refined_sequence`` of a one-design row is not compared: upstream refines it in another order."""
  extra = _weights("pottsmpnn", tmp_path, monkeypatch)
  parts = [_run(row) for row in _plan(tmp_path, "pottsmpnn", 3, 2, **extra)]
  (whole,) = _plan(tmp_path, "pottsmpnn", 3, 3, **extra)
  one = _run(whole)
  assert_same(np.concatenate([p["sequence"] for p in parts]), one["sequence"], "sequence")
  assert_same(parts[0]["refined_sequence"], one["refined_sequence"][:2], "refined_sequence")


@pytest.mark.parametrize(
  ("got", "want"),
  [
    ([1.0, np.nan], [1.0, np.nan]),
    ([1.0, np.inf], [1.0, np.inf]),
    ([], []),
    ([1.0, 2.0], [[1.0, 2.0]]),
    ([1.0], [1.0, 1.0]),
    ([1.0, 2.0], [1.0, 3.0]),
  ],
)
def test_the_comparison_fails_on_a_bad_pair(got: list, want: list) -> None:
  with pytest.raises(AssertionError):
    assert_same(np.asarray(got), np.asarray(want))
  if np.asarray(want).shape != np.asarray(got).shape or not np.isfinite(got).all() or not got:
    with pytest.raises(AssertionError):
      assert_differs(np.asarray(got), np.asarray(want))


def test_the_comparison_fails_on_a_moved_nan() -> None:
  with pytest.raises(AssertionError):
    assert_same([np.nan, 1.0], [1.0, np.nan], nonfinite_allowed=True)
  with pytest.raises(AssertionError):
    assert_same([np.nan], [np.nan], nonfinite_allowed=True)
  assert_same([np.nan, 1.0], [np.nan, 1.0], nonfinite_allowed=True)
