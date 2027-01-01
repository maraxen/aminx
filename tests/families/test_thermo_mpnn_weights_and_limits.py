"""Which original reads a file when weights are given by path, the pair limit, and mmCIF MSE.

The networks are told apart by what their converters produce: ThermoMPNN's light attention has
kernel 9 and its decoder mask ignores the chain mask; ThermoMPNN-D's v2 single-mutant network has
kernel 1 and applies it. Pair selection is ``dmat < distance`` in every double-mutant path of
Kuhlman-Lab/ThermoMPNN-D ``v2_ssm.py`` (lines 41 and 349, df9a75a). A later filter there takes
``<=`` (``ssm_utils.py`` line 409), which adds none, so the rule is ``<``.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import equinox as eqx
import jax
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_thermo_mpnn_original_reading import _cif, _file, _letters, _read, _residue
from test_thermo_mpnn_parity import (
  _build_synthetic_v1_state_dict,
  _build_synthetic_v2_double_state_dict,
  _build_synthetic_v2_single_state_dict,
)

from aminx.families.thermo_mpnn.driver import ThermoMPNNDriver, _ThermoScoreStages
from aminx.families.thermo_mpnn.model import ThermoMPNN
from aminx.host.campaign import plan_campaign_manifest, run_manifest_row
from aminx.host.pack_shim import run_packed_manifest_row
from aminx.run.options import ThermoMPNNOptions
from aminx.run.specs import SamplingSpecification


def _weights(tmp_path: Path, state: dict[str, np.ndarray]) -> Path:
  path = tmp_path / "weights.npz"
  np.savez(path, **state)
  return path


def _chains_read(tmp_path: Path, weights: Path, checkpoint_id: str | None = None) -> tuple[str, ...]:
  path = _file(tmp_path, _residue("TRP", 1, chain="B"), _residue("ALA", 1))
  spec = SimpleNamespace(
    inputs=str(path),
    checkpoint_id=checkpoint_id,
    thermompnn=ThermoMPNNOptions(),
    model_local_path=str(weights),
  )
  (batch,) = ThermoMPNNDriver().batches(spec)
  assert not batch.skipped, batch.skipped
  return batch.arrays["prepared"][0]["chain_ids"]


@pytest.mark.parametrize(
  ("build", "checkpoint_id", "chains"),
  [
    (_build_synthetic_v2_single_state_dict, None, ("B", "A")),
    (_build_synthetic_v1_state_dict, None, ("A",)),
    (_build_synthetic_v1_state_dict, "thermo_mpnn_v2_ensemble", ("A",)),
  ],
)
def test_weights_given_by_path_decide_the_reading(
  build: Any,  # noqa: ANN401
  checkpoint_id: str | None,
  chains: tuple[str, ...],
  tmp_path: Path,
) -> None:
  weights = _weights(tmp_path, build())
  with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    assert _chains_read(tmp_path, weights, checkpoint_id) == chains
  assert any("is ignored" in str(w.message) for w in caught) == (checkpoint_id is not None)


@pytest.mark.parametrize(
  ("build", "checkpoint_id", "recognized"),
  [
    (_build_synthetic_v1_state_dict, "thermo_mpnn_v2_ensemble", "ThermoMPNN v1"),
    (_build_synthetic_v2_single_state_dict, "thermo_mpnn_v1_default", r"ThermoMPNN v2 \(single"),
  ],
)
def test_a_wrong_id_for_torch_weights_warns(
  build: Any,  # noqa: ANN401
  checkpoint_id: str,
  recognized: str,
  tmp_path: Path,
) -> None:
  weights = _weights(tmp_path, build())
  with pytest.warns(UserWarning, match=f"is ignored for these weights, which are {recognized}"):
    ThermoMPNNDriver().load_model(checkpoint_id, local_path=weights)


def test_serialized_weights_of_another_network_ask_for_the_id(tmp_path: Path) -> None:
  path = tmp_path / "v2.eqx"
  model = ThermoMPNN(
    light_attention_kernel_size=1,
    has_ddg_out_scale=False,
    apply_chain_mask_to_order=True,
    key=jax.random.PRNGKey(0),
  )
  eqx.tree_serialise_leaves(path, model)
  with pytest.raises(ValueError, match="checkpoint_id"):
    ThermoMPNNDriver().load_model(local_path=path)


def test_unrecognised_weights_without_an_id_are_refused(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  odd = ThermoMPNN(light_attention_kernel_size=3, key=jax.random.PRNGKey(0))
  monkeypatch.setattr(ThermoMPNNDriver, "load", lambda _self, _spec: odd)
  with pytest.raises(ValueError, match="Set checkpoint_id"):
    _chains_read(tmp_path, tmp_path / "odd.pt")
  assert _chains_read(tmp_path, tmp_path / "odd.pt", "thermo_mpnn_v2_ensemble") == ("B", "A")
  with pytest.raises(ValueError, match="Set checkpoint_id"):
    _chains_read(tmp_path, tmp_path / "odd.pt", "my_model")


def test_double_weights_with_no_id_ask_for_it(tmp_path: Path) -> None:
  weights = _weights(tmp_path, _build_synthetic_v2_double_state_dict())
  with pytest.raises(ValueError, match="Set checkpoint_id|checkpoint_id to the network"):
    _chains_read(tmp_path, weights)


def test_a_parser_without_residue_names_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  parsed = SimpleNamespace(
    coordinates=np.ones((1, 37, 3), np.float32),
    mask=np.ones(1),
    residue_index=np.arange(1),
    chain_index=np.zeros(1, int),
    aatype=np.asarray([20]),
  )
  monkeypatch.setattr("aminx.io.parsing.parse_structure", lambda *_a, **_k: parsed)
  path = tmp_path / "x.cif"
  path.write_text("data_x\n# MSE\n")
  with pytest.warns(UserWarning, match="may be read as unknown"):
    ThermoMPNNDriver().prepare_structure(path)


@pytest.mark.parametrize(("include", "pairs"), [(False, [[0, 1]]), (True, [[0, 1], [0, 2]])])
def test_a_pair_at_exactly_the_distance_limit(include: bool, pairs: list[list[int]]) -> None:
  coords = np.zeros((3, 4, 3), np.float32)
  coords[:, :, 0] = np.asarray([0.0, 3.0, 5.0])[:, None]
  coords[:, 0, 1] = 1.0
  coords[:, 2, 2] = 1.0
  coords[:, 3, 1] = -1.0
  out = ThermoMPNNDriver().score(
    ThermoMPNN(key=jax.random.PRNGKey(0)),
    coords,
    np.ones(3, np.float32),
    np.arange(3),
    np.zeros(3, np.int32),
    np.zeros(3, np.int32),
    options=ThermoMPNNOptions(mode="double", include_distance_limit=include),
  )
  # Rows 1 and 2 are 2 A apart.
  assert np.asarray(out["pair_indices"]).tolist() == [*pairs, [1, 2]]


# Two CA positions, as printed, about 5 A apart. ThermoMPNN-D chooses with
# ``(dmat < 5.0) and (dmat != 0)`` on the float64 ``cdist`` of the parsed text (ssm_utils.py
# ``get_dmat``, v2_ssm.py:41). In float32 each of these falls on the other side of the limit.
_AT_THE_LIMIT = [
  ((8.995, -12.542, -18.484), (11.011, -8.702, -15.996), False),
  ((-17.055, -1.985, -5.039), (-14.175, 1.927, -3.855), True),
  ((-4.625, 11.321, 8.841), (-4.583, 12.349, 13.734), True),
  ((5.901, 16.686, 8.163), (5.929, 21.567, 9.247), False),
  ((-9.508, -19.208, 10.014), (-6.508, -15.208, 10.014), True),
  ((10.14, 13.515, 1.525), (13.14, 17.515, 1.525), False),
]


def _two_residues(tmp_path: Path, first: tuple[float, ...], second: tuple[float, ...]) -> Path:
  lines = []
  for number, ca in enumerate((first, second), start=1):
    for shift, atom in enumerate(("N", "CA", "C", "O")):
      x, y, z = (v + (0.0 if atom == "CA" else 0.5 * (shift + 1)) for v in ca)
      lines.append(
        f"ATOM  {1:>5}  {atom:<3} ALA A{number:>4}    {x:8.3f}{y:8.3f}{z:8.3f}\n",
      )
  return _file(tmp_path, *lines)


@pytest.mark.parametrize(("first", "second", "chosen"), _AT_THE_LIMIT)
@pytest.mark.parametrize("checkpoint", ["thermo_mpnn_v1_default", "thermo_mpnn_d_ensemble"])
def test_pairs_at_the_limit_are_chosen_as_the_original_chooses(
  checkpoint: str,
  first: tuple[float, ...],
  second: tuple[float, ...],
  chosen: bool,
  tmp_path: Path,
) -> None:
  parsed = np.asarray([first, second], np.float64)
  distance = float(np.sqrt(((parsed[0] - parsed[1]) ** 2).sum()))
  assert (0 < distance < 5.0) == chosen
  driver = ThermoMPNNDriver()
  prepared = driver.prepare_structure(
    _two_residues(tmp_path, first, second),
    checkpoint_id=checkpoint,
  )
  # The scoring stage, which is the route of a run: it casts the network inputs to float32.
  stage = _ThermoScoreStages(
    driver,
    ThermoMPNN(key=jax.random.PRNGKey(0)),
    double_mutant=True,
    opts=ThermoMPNNOptions(mode="double"),
  )
  out = stage(
    driver.collate_batch((prepared,)),
    chunk_start=0,
    chunk_count=1,
    scalar_dropout=False,
    dropout_key=jax.random.PRNGKey(0),
  )
  assert np.asarray(out["pair_indices"]).tolist() == ([[0, 1]] if chosen else [])


def test_replaced_coordinates_choose_their_own_pairs(tmp_path: Path) -> None:
  driver = ThermoMPNNDriver()
  prepared = driver.prepare_structure(_two_residues(tmp_path, (0.0, 0.0, 0.0), (3.0, 0.0, 0.0)))
  prepared["coords"] = prepared["coords"] * 10.0
  stage = _ThermoScoreStages(
    driver,
    ThermoMPNN(key=jax.random.PRNGKey(0)),
    double_mutant=True,
    opts=ThermoMPNNOptions(mode="double"),
  )
  out = stage(
    driver.collate_batch((prepared,)),
    chunk_start=0,
    chunk_count=1,
    scalar_dropout=False,
    dropout_key=jax.random.PRNGKey(0),
  )
  assert np.asarray(out["pair_indices"]).tolist() == []


@pytest.mark.parametrize("route", ["manifest", "pack"])
@pytest.mark.parametrize(
  ("backend", "warns"),
  [("thermompnn", False), ("thermo_mpnn_v1_default", True)],
)
def test_a_campaign_arm_warns_only_for_an_id_that_was_given(
  backend: str,
  warns: bool,
  route: str,
  tmp_path: Path,
) -> None:
  weights = _weights(tmp_path, _build_synthetic_v2_single_state_dict())
  rows = plan_campaign_manifest(
    base_spec=SamplingSpecification(
      inputs=str(_file(tmp_path, _residue("ALA", 1), _residue("GLY", 2))),
      model_local_path=str(weights),
    ),
    campaign_id="t",
    designs_per_library_type=1,
    samples_chunk_size=1,
    output_root=tmp_path / "out",
    backends=[backend],
  )
  with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    if route == "manifest":
      run_manifest_row(rows, row_index=0)
    else:
      run_packed_manifest_row(rows, row_index=0)
  assert any("is ignored" in str(w.message) for w in caught) == warns


def test_mmcif_selenomethionine_reads_as_methionine(tmp_path: Path) -> None:
  path = _cif(tmp_path, 1)
  lines = path.read_text().replace(" GLY ", " MSE ").splitlines(keepends=True)
  path.write_text(
    "".join(f"HETATM{line[4:]}" if " MSE " in line else line for line in lines),
  )
  assert _letters(_read(path)) == "AM"
  assert _letters(_read(path, reading="aminx")) == "AX"
