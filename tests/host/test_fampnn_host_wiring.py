"""End-to-end host wiring tests for FAMPNN (#3252, #3253, #3254)."""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np
import pytest
import zarr

import aminx
import aminx.families.fampnn.driver as fampnn_driver_mod
from aminx.families.fampnn.constants import AMINX_ALPHABET, NON_BB_IDXS_ARR
from aminx.families.fampnn.model import FAMPNNModel
from aminx.host.runner import sample, score, sidechain_pack
from aminx.run import (
  SidechainPackSpecification,
  run_specification_from_json_dict,
  run_specification_to_json_dict,
)
from aminx.run import sidechain_pack as run_sidechain_pack
from aminx.run.options import FAMPNNOptions
from aminx.run.specs import SamplingSpecification, ScoringSpecification

_NUM_L = 6
_AA_SEQ = "ACDEFG"
_RESNAMES = ("ALA", "CYS", "ASP", "GLU", "PHE", "GLY")


def _write_mini_pdb(path: Path) -> Path:
  lines: list[str] = []
  serial = 1
  for idx, resname in enumerate(_RESNAMES, start=1):
    x0 = idx * 3.8
    atoms: list[tuple[str, tuple[float, float, float]]] = [
      ("N", (x0 - 1.2, 0.5, 0.0)),
      ("CA", (x0, 0.0, 0.0)),
      ("C", (x0 + 1.3, 0.4, 0.1)),
      ("O", (x0 + 1.8, 1.4, 0.2)),
    ]
    if resname != "GLY":
      atoms.append(("CB", (x0 + 0.1, -1.1, 0.9)))
    for name, (ax, ay, az) in atoms:
      atom_field = f" {name:<3s}"
      lines.append(
        f"ATOM  {serial:5d} {atom_field} {resname:>3s} A{idx:4d}    "
        f"{ax:8.3f}{ay:8.3f}{az:8.3f}  1.00 10.00           {name[0]:>1s}"
      )
      serial += 1
  lines.append("TER\nEND\n")
  path.write_text("\n".join(lines), encoding="utf-8")
  return path


def _tiny_fampnn_model() -> FAMPNNModel:
  return FAMPNNModel(
    num_encoder_layers=1,
    num_decoder_layers=1,
    use_sidechain_features=True,
    num_gvp_layers=1,
    gvp_w_out_mode="gvp",
    gvp_rotate_out=False,
    has_w_out=True,
    scn_depth=1,
    has_f_embedder=True,
    has_confidence=True,
    conf_has_upstream_heads=True,
    conf_num_bins=33,
    scn_sigma_data=0.64,
    key=jax.random.PRNGKey(13),
  )


@pytest.fixture
def patched_fampnn_load(monkeypatch: pytest.MonkeyPatch) -> FAMPNNModel:
  model = _tiny_fampnn_model()
  monkeypatch.setattr(
    fampnn_driver_mod,
    "_resolve_driver_checkpoint",
    lambda spec, family, checkpoint_id=None: "/nowhere/fampnn.eqx.zst",
  )
  monkeypatch.setattr(
    fampnn_driver_mod,
    "_load_fampnn_eqx",
    lambda path, checkpoint_id: model,
  )
  return model


def test_sidechain_pack_spec_validation_and_json_roundtrip(tmp_path: Path) -> None:
  pdb_path = _write_mini_pdb(tmp_path / "mini.pdb")
  spec = SidechainPackSpecification(
    inputs=str(pdb_path),
    model_family="fampnn",
    num_samples_per_pdb=3,
    fampnn=FAMPNNOptions(num_scn_steps=4, fixed_pos_scn="A1"),
  )
  assert spec.num_samples == 3
  assert spec.num_samples_per_pdb == 3
  assert spec.run_spec.sampling.num_samples == 3

  payload = run_specification_to_json_dict(spec)
  assert payload["_spec_class"] == "SidechainPackSpecification"
  restored = run_specification_from_json_dict(payload)
  assert restored == spec

  with pytest.raises(ValueError, match="num_samples_per_pdb must be >= 1"):
    SidechainPackSpecification(inputs=str(pdb_path), num_samples_per_pdb=0)
  with pytest.raises(ValueError, match="Conflicting num_samples"):
    SidechainPackSpecification(inputs=str(pdb_path), num_samples=2, num_samples_per_pdb=3)


def test_fampnn_options_json_roundtrip_with_mutations_and_restrict(tmp_path: Path) -> None:
  pdb_path = _write_mini_pdb(tmp_path / "mini.pdb")
  csv_path = tmp_path / "muts.csv"
  csv_path.write_text("mutations\nwt\nA0G\n", encoding="utf-8")

  score_spec = ScoringSpecification(
    inputs=str(pdb_path),
    model_family="fampnn",
    output_kind="multi",
    sequences_to_score=[],
    fampnn=FAMPNNOptions(mutations_path=csv_path, num_scn_steps=4),
  )
  restored_score = run_specification_from_json_dict(run_specification_to_json_dict(score_spec))
  assert restored_score == score_spec

  mut_spec = ScoringSpecification(
    inputs=str(pdb_path),
    model_family="fampnn",
    output_kind="multi",
    sequences_to_score=[],
    fampnn=FAMPNNOptions(mutations=("wt", "A0G:C1D"), num_scn_steps=4),
  )
  restored_mut = run_specification_from_json_dict(run_specification_to_json_dict(mut_spec))
  assert restored_mut == mut_spec

  sample_spec = SamplingSpecification(
    inputs=str(pdb_path),
    model_family="fampnn",
    fampnn=FAMPNNOptions(restrict_pos_aatype={1: "W", 4: "DE"}, num_seq_steps=3, num_scn_steps=4),
  )
  restored_sample = run_specification_from_json_dict(run_specification_to_json_dict(sample_spec))
  assert restored_sample == sample_spec

  with pytest.raises(ValueError, match="either 'mutations' or 'mutations_path'"):
    FAMPNNOptions(mutations=("wt",), mutations_path=csv_path)


def test_runner_sidechain_pack_in_memory_and_zarr(
  tmp_path: Path,
  patched_fampnn_load: FAMPNNModel,
) -> None:
  del patched_fampnn_load
  pdb_path = _write_mini_pdb(tmp_path / "mini.pdb")
  opt = FAMPNNOptions(num_scn_steps=3, fixed_pos_seq="", fixed_pos_scn="A1")

  res = run_sidechain_pack(
    SidechainPackSpecification(
      inputs=str(pdb_path),
      model_family="fampnn",
      num_samples_per_pdb=2,
      random_seed=7,
      fampnn=opt,
    ),
  )
  assert res["purpose"] == "sidechain_pack"
  assert res["model_family"] == "fampnn"
  arrays = res["structures"]["0"]["arrays"]
  assert arrays["sequences"].shape == (2, _NUM_L)
  assert arrays["packed_atom37_xyz"].shape == (2, _NUM_L, 37, 3)
  assert arrays["psce"].shape == (2, _NUM_L, 37)
  assert not np.allclose(arrays["packed_atom37_xyz"][0], arrays["packed_atom37_xyz"][1], atol=1e-4)
  # Fixed sidechain at A1 keeps input coordinates across samples.
  expected_seq = [AMINX_ALPHABET.index(ch) for ch in _AA_SEQ]
  assert arrays["sequences"][0].tolist() == expected_seq
  np.testing.assert_allclose(
    arrays["packed_atom37_xyz"][0, 0, np.asarray(NON_BB_IDXS_ARR)],
    arrays["packed_atom37_xyz"][1, 0, np.asarray(NON_BB_IDXS_ARR)],
    atol=1e-5,
  )

  # Exported top-level symbol and Zarr sink write
  assert aminx.SidechainPackSpecification is SidechainPackSpecification
  zarr_out = tmp_path / "pack.zarr"
  sidechain_pack(
    inputs=str(pdb_path),
    model_family="fampnn",
    num_samples_per_pdb=2,
    random_seed=7,
    fampnn=opt,
    output_path=zarr_out,
  )
  root = zarr.open_group(str(zarr_out), mode="r")
  assert root.attrs["purpose"] == "sidechain_pack"
  assert np.asarray(root["structure_0"]["0"]["packed_atom37_xyz"]).shape == (2, _NUM_L, 37, 3)


def test_runner_score_all_muts_and_multi(
  tmp_path: Path,
  patched_fampnn_load: FAMPNNModel,
) -> None:
  del patched_fampnn_load
  pdb_path = _write_mini_pdb(tmp_path / "mini.pdb")
  opt_all = FAMPNNOptions(num_scn_steps=3)

  all_res = score(
    ScoringSpecification(
      inputs=str(pdb_path),
      model_family="fampnn",
      output_kind="all_muts",
      fampnn=opt_all,
    ),
  )
  assert all_res["purpose"] == "score:all_muts"
  assert all_res["output_kind"] == "all_muts"
  all_scores = all_res["structures"]["0"]["arrays"]["scores"]
  assert all_scores.shape == (_NUM_L, 21)

  csv_path = tmp_path / "muts.csv"
  csv_path.write_text("mutations\nwt\nA0G\nA0G:C1D\n", encoding="utf-8")
  multi_csv_res = score(
    ScoringSpecification(
      inputs=str(pdb_path),
      model_family="fampnn",
      output_kind="multi",
      fampnn=FAMPNNOptions(num_scn_steps=3, mutations_path=csv_path),
    ),
  )
  assert multi_csv_res["purpose"] == "score:multi"
  assert multi_csv_res["output_kind"] == "multi"
  csv_scores = multi_csv_res["structures"]["0"]["arrays"]["scores"]
  assert csv_scores.shape == (3,)
  assert float(csv_scores[0]) == pytest.approx(0.0, abs=1e-6)
  assert float(csv_scores[1]) == pytest.approx(
    float(all_scores[0, AMINX_ALPHABET.index("G")]),
    abs=1e-5,
  )

  multi_inline_res = score(
    ScoringSpecification(
      inputs=str(pdb_path),
      model_family="fampnn",
      output_kind="multi",
      fampnn=FAMPNNOptions(num_scn_steps=3, mutations=("wt", "A0G", "A0G:C1D")),
    ),
  )
  np.testing.assert_allclose(
    multi_inline_res["structures"]["0"]["arrays"]["scores"],
    csv_scores,
    atol=1e-6,
  )


def test_runner_sample_honours_options_restrict_pos_aatype(
  tmp_path: Path,
  patched_fampnn_load: FAMPNNModel,
) -> None:
  del patched_fampnn_load
  pdb_path = _write_mini_pdb(tmp_path / "mini.pdb")
  spec = SamplingSpecification(
    inputs=str(pdb_path),
    model_family="fampnn",
    num_samples=2,
    temperature=1.0,
    fampnn=FAMPNNOptions(
      num_seq_steps=3,
      num_scn_steps=3,
      repack_last=False,
      psce_threshold=None,
      restrict_pos_aatype={1: "W", 4: "DE"},
    ),
  )
  res = sample(spec)
  seqs = np.asarray(res["structures"]["0"]["arrays"]["sequences"])[:, 0, :]
  assert seqs.shape == (2, _NUM_L)
  assert np.all(seqs[:, 1] == AMINX_ALPHABET.index("W"))
  assert np.all(np.isin(seqs[:, 4], [AMINX_ALPHABET.index("D"), AMINX_ALPHABET.index("E")]))


def test_non_fampnn_families_reject_sidechain_pack_and_mutation_output_kinds(
  tmp_path: Path,
) -> None:
  pdb_path = _write_mini_pdb(tmp_path / "mini.pdb")
  with pytest.raises(ValueError, match="does not support sidechain_pack"):
    sidechain_pack(inputs=str(pdb_path), model_family="proteinmpnn")
  for kind in ("all_muts", "multi"):
    with pytest.raises(ValueError, match="output_kind"):
      ScoringSpecification(inputs=str(pdb_path), model_family="proteinmpnn", output_kind=kind)  # type: ignore[arg-type]
