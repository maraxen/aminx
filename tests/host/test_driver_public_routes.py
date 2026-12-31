# ruff: noqa: S101, SLF001
"""Every public route to a sampling family driver returns the number of designs asked for."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from aminx.cli import app
from aminx.host import campaign, pack_shim
from aminx.host.runner import _family_driver_for, sample, sidechain_pack
from aminx.run.specs import SamplingSpecification, SidechainPackSpecification
from tests.host.test_driver_campaign_chunks import PDB, _plan, _stored, _weights

FAMILIES = ("pottsmpnn", "lasermpnn", "caliby", "fampnn")
CHECKPOINTS = {"caliby": "caliby", "fampnn": "fampnn_0_3"}


def _kwargs(family: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
  kwargs = {"model_family": family, **_weights(family, tmp_path, monkeypatch)}
  if family in CHECKPOINTS:
    kwargs["checkpoint_id"] = CHECKPOINTS[family]
  return kwargs


def _designs(arrays: Any) -> int:  # noqa: ANN401
  return np.asarray(arrays["sequences" if "sequences" in arrays else "sequence"]).shape[0]


def _designs_in_store(store: Path) -> int:
  """The designs in a store, over all chunk groups of one structure."""
  import zarr  # noqa: PLC0415

  root = zarr.open_group(str(store), mode="r")
  return sum(
    node.shape[0]
    for path, node in root.members(max_depth=None)
    if isinstance(node, zarr.Array) and path.rsplit("/", 1)[-1] in ("sequence", "sequences")
  )


@pytest.mark.parametrize("chunk", [None, 1, 2])
@pytest.mark.parametrize("family", FAMILIES)
def test_python_sample_returns_every_design(
  family: str,
  chunk: int | None,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  spec = SamplingSpecification(
    inputs=[PDB, PDB],
    num_samples=3,
    samples_chunk_size=chunk,
    **_kwargs(family, tmp_path, monkeypatch),
  )
  structures = sample(spec)["structures"]
  assert [_designs(item["arrays"]) for item in structures.values()] == [3, 3]


@pytest.mark.parametrize("family", FAMILIES)
def test_python_sample_writes_every_design(
  family: str,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  store = tmp_path / "out.zarr"
  sample(
    SamplingSpecification(
      inputs=PDB,
      num_samples=3,
      samples_chunk_size=2,
      output_h5_path=store,
      **_kwargs(family, tmp_path, monkeypatch),
    ),
  )
  assert _designs_in_store(store) == 3


@pytest.mark.parametrize("family", FAMILIES)
def test_command_line_writes_every_design(
  family: str,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  extra = _weights(family, tmp_path, monkeypatch)
  store = tmp_path / "cli.zarr"
  args = ["run", "--model-family", family]
  if family in CHECKPOINTS:
    args += ["--checkpoint-id", CHECKPOINTS[family]]
  if "model_local_path" in extra:
    args += ["--model-local-path", str(extra["model_local_path"])]
  args += ["sample", "--inputs", PDB, "--num-samples", "3", "--output-h5-path", str(store)]
  result = CliRunner().invoke(app, args)
  assert result.exit_code == 0, (result.output, result.exception)
  assert _designs_in_store(store) == 3


@pytest.mark.parametrize("route", ["manifest", "pack"])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_campaign_row_returns_every_design(
  family: str,
  route: str,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  rows = _plan(tmp_path, family, 3, 3, **_weights(family, tmp_path, monkeypatch))
  if route == "manifest":
    campaign.run_manifest_row(rows, row_index=0)
    assert _designs(_stored(rows[0])) == 3
    return
  seen: list[Any] = []

  def recording(spec: Any) -> Any:  # noqa: ANN401
    seen.append(sample(spec))
    return seen[-1]

  monkeypatch.setattr(pack_shim, "sample", recording)
  unsaved = {"output_path": None, "output_zarr_path": None, "output_h5_path": None}
  pack_shim._run_worker(
    SamplingSpecification(**{**rows[0]["sampling_spec"], **unsaved}),
    tmp_path / "partial",
    is_multistate=False,
  )
  (result,) = seen
  (structure,) = result["structures"].values()
  assert _designs(structure["arrays"]) == 3


def test_sidechain_pack_returns_every_packing(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  extra = _kwargs("fampnn", tmp_path, monkeypatch)
  extra.pop("temperature")
  for count in ("num_samples", "num_samples_per_pdb"):
    spec = SidechainPackSpecification(inputs=PDB, **{count: 3}, **extra)
    (structure,) = sidechain_pack(spec)["structures"].values()
    assert _designs(structure["arrays"]) == 3, count


@pytest.mark.parametrize("family", FAMILIES)
def test_a_direct_stage_call_cannot_return_fewer_designs(
  family: str,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  import jax  # noqa: PLC0415

  spec = SamplingSpecification(inputs=PDB, num_samples=3, **_kwargs(family, tmp_path, monkeypatch))
  driver = _family_driver_for(spec)
  stage = driver.stages(spec, "sample", driver.load(spec))
  batch = next(iter(driver.batches(spec)))
  with pytest.raises(ValueError, match="fewer designs than num_samples=3"):
    stage(
      batch,
      chunk_start=0,
      chunk_count=1,
      scalar_dropout=False,
      dropout_key=jax.random.PRNGKey(0),
    )


def test_rows_of_an_earlier_numerics_epoch_are_computed_again(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  extra = _weights("pottsmpnn", tmp_path, monkeypatch)
  with monkeypatch.context() as patch:
    patch.setattr(campaign, "SAMPLING_NUMERICS_EPOCH", 8)
    earlier = _plan(tmp_path, "pottsmpnn", 2, 2, **extra)
    campaign.run_manifest_row(earlier, row_index=0)
    assert campaign.run_manifest_row(earlier, row_index=0)["status"] == "already_done"
  rows = _plan(tmp_path, "pottsmpnn", 2, 2, **extra)
  assert campaign.run_manifest_row(rows, row_index=0)["status"] != "already_done"


def test_sidechain_pack_applies_fixed_positions(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """The same positions given as ``fixed_mask`` give the same packing."""
  extra = _kwargs("fampnn", tmp_path, monkeypatch)
  extra.pop("temperature")

  def packed(**fields: Any) -> np.ndarray:  # noqa: ANN401
    spec = SamplingSpecification(inputs=PDB, **extra, **fields)
    (structure,) = sidechain_pack(spec)["structures"].values()
    return np.asarray(structure["arrays"]["packed_atom37_xyz"])

  mask = np.zeros((76,), np.float32)
  mask[[1, 2]] = 1.0
  positions = packed(fixed_positions=[1, 2])
  np.testing.assert_array_equal(positions, packed(fixed_mask=mask))
  assert not np.array_equal(positions, packed())
