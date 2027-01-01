"""ThermoMPNN reads a PDB file as the original of each checkpoint reads it.

Expected values follow from the originals' code: ``alt_parse_PDB_biounits`` in
Kuhlman-Lab/ThermoMPNN ``protein_mpnn_utils.py`` (370f76e, "v1" below), ``custom_parse_PDB_biounits``
in Kuhlman-Lab/ThermoMPNN-D ``thermompnn/ssm_utils.py`` (df9a75a, "D" below), and their
featurizers' mask, ``isfinite`` of the sum over N, CA, C and O.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from aminx.families.thermo_mpnn.driver import ThermoMPNNDriver
from aminx.families.thermo_mpnn.model import THERMO_ALPHABET, ThermoMPNN, ThermoMPNNDouble

V1 = "thermo_mpnn_v1_default"
D = "thermo_mpnn_d_ensemble"
V2 = "thermo_mpnn_v2_ensemble"

_ATOMS = {"N": (0.0, 0.0, 0.0), "CA": (1.45, 0.0, 0.0), "C": (2.0, 1.4, 0.0), "O": (1.3, 2.4, 0.0)}


def _residue(
  name: str,
  number: int | str,
  *,
  chain: str = "A",
  record: str = "ATOM",
  atoms: tuple[str, ...] = ("N", "CA", "C", "O"),
) -> str:
  label = str(number)
  code = label[-1] if label[-1].isalpha() else " "
  digits = int(label.removesuffix(code.strip()))
  shift = 3.8 * digits + (1.9 if code.strip() else 0.0)
  lines = []
  for atom in atoms:
    x, y, z = _ATOMS[atom]
    lines.append(
      f"{record:<6}{1:>5}  {atom:<3} {name:>3} {chain}{digits:>4}{code}   "
      f"{x + shift:8.3f}{y + 5.0:8.3f}{z:8.3f}  1.00  0.00           {atom[0]}\n",
    )
  return "".join(lines)


def _file(tmp_path: Path, *parts: str, name: str = "x.pdb") -> Path:
  path = tmp_path / name
  path.write_text("".join(parts) + "END\n", encoding="utf-8")
  return path


def _read(path: Path, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
  with warnings.catch_warnings():
    warnings.simplefilter("error")
    return ThermoMPNNDriver().prepare_structure(path, **kwargs)


def _letters(prepared: dict[str, Any]) -> str:
  return "".join(THERMO_ALPHABET[i] for i in prepared["sequence"])


@pytest.mark.parametrize("checkpoint", [V1, D, V2])
def test_hetatm_selenomethionine_reads_as_methionine(checkpoint: str, tmp_path: Path) -> None:
  # v1 protein_mpnn_utils.py:218-220; D ssm_utils.py:146-148.
  path = _file(tmp_path, _residue("ALA", 1), _residue("MSE", 2, record="HETATM"), _residue("GLY", 3))
  got = _read(path, checkpoint_id=checkpoint)
  assert _letters(got) == "AMG"
  assert got["mask"].tolist() == [1.0, 1.0, 1.0]


def test_other_hetatm_residues_are_skipped(tmp_path: Path) -> None:
  # Only "ATOM" lines are read (v1:222, D:154): between numbers they leave a gap row.
  path = _file(
    tmp_path,
    _residue("ALA", 1),
    _residue("SEP", 2, record="HETATM"),
    _residue("GLY", 3),
    _residue("NME", 4, record="HETATM"),
  )
  got = _read(path)
  assert _letters(got) == "AXG"
  assert got["mask"].tolist() == [1.0, 0.0, 1.0]


@pytest.mark.parametrize("name", ["HIE", "HID", "HSD", "HSE", "CYX", "ASH", "GLH", "LYN"])
def test_other_protonation_names_are_unknown(name: str, tmp_path: Path) -> None:
  # alpha_3 holds the 20 standard names; aa_3_N.get(name, 20) is unknown (v1:189-190, D:111-116).
  got = _read(_file(tmp_path, _residue("ALA", 1), _residue(name, 2)))
  assert _letters(got) == "AX"
  assert got["mask"].tolist() == [1.0, 1.0]


@pytest.mark.parametrize(("checkpoint", "expected"), [(V1, "XX"), (D, "MC"), (V2, "MC")])
def test_selenium_residues_on_atom_records(checkpoint: str, expected: str, tmp_path: Path) -> None:
  # D ssm_utils.py:149-152 renames MSE and SEC on every line; v1 renames only HETATM MSE.
  got = _read(_file(tmp_path, _residue("MSE", 1), _residue("SEC", 2)), checkpoint_id=checkpoint)
  assert _letters(got) == expected


def test_a_number_with_no_residue_is_an_unknown_row(tmp_path: Path) -> None:
  # range(min_resn, max_resn + 1) with NaN atoms (v1:253-268, D:195-212).
  got = _read(_file(tmp_path, _residue("ALA", -1), _residue("GLY", 2)))
  assert _letters(got) == "AXXG"
  assert got["mask"].tolist() == [1.0, 0.0, 0.0, 1.0]
  assert np.diff(got["residue_index"]).tolist() == [1, 1, 1]
  assert np.isnan(got["coords"][1:3]).all()


@pytest.mark.parametrize("checkpoint", [V1, D])
def test_a_residue_without_a_backbone_atom_is_masked(checkpoint: str, tmp_path: Path) -> None:
  # mask = isfinite(sum over the four atoms) (v1:575-577; D v2_datasets.py:268-274).
  path = _file(tmp_path, _residue("ALA", 1), _residue("GLY", 2, atoms=("N", "C", "O")))
  got = _read(path, checkpoint_id=checkpoint)
  assert got["mask"].tolist() == [1.0, 0.0]
  assert np.isnan(got["coords"][1, 1]).all()
  assert not np.isnan(got["coords"][1, 0]).any()


def test_several_models_read_as_the_first(tmp_path: Path) -> None:
  # The first position of an atom wins (v1:247-248, D:190-191).
  first = _residue("ALA", 1) + _residue("GLY", 2)
  second = first.replace("   5.000", "   9.000")
  path = _file(tmp_path, "MODEL        1\n", first, "ENDMDL\nMODEL        2\n", second, "ENDMDL\n")
  for checkpoint in (V1, D):
    got = _read(path, checkpoint_id=checkpoint)
    assert _letters(got) == "AG"
    assert got["coords"][:, 1, 1].tolist() == [5.0, 5.0]


def test_default_chains_and_their_order_follow_each_original(tmp_path: Path) -> None:
  # v1 analysis/custom_inference.py: --chain defaults to "A". D ssm_utils.get_chains: file order.
  path = _file(tmp_path, _residue("TRP", 1, chain="B"), _residue("ALA", 1))
  assert _read(path, checkpoint_id=V1)["chain_ids"] == ("A",)
  assert _letters(_read(path, checkpoint_id=V1)) == "A"
  assert _letters(_read(path, checkpoint_id=D)) == "WA"
  assert _letters(_read(path, checkpoint_id=V1, chains=("B", "A"))) == "WA"


def test_v1_without_a_chain_a_raises(tmp_path: Path) -> None:
  path = _file(tmp_path, _residue("TRP", 1, chain="B"))
  with pytest.raises(ValueError, match=r"absent.*\['B'\].*chain A unless"):
    _read(path)


def test_the_aminx_reading_is_available(tmp_path: Path) -> None:
  path = _file(tmp_path, _residue("HIE", 1, chain="B"), _residue("ALA", 3, chain="B"))
  got = _read(path, reading="aminx")
  assert _letters(got) == "HA"  # one row per residue in the file, every chain


def _score(
  path: Path,
  checkpoint: str,
  *,
  double: bool = False,
  additive: bool = False,
) -> dict[str, np.ndarray]:
  driver = ThermoMPNNDriver()
  prepared = _read(path, checkpoint_id=checkpoint)
  model_type = ThermoMPNNDouble if double else ThermoMPNN
  out = driver.score(
    model_type(key=jax.random.PRNGKey(0)),
    prepared["coords"],
    prepared["mask"],
    prepared["residue_index"],
    prepared["chain_index"],
    prepared["sequence"],
    double_mutant=double or additive,
    distance_threshold=100.0,
    no_value=prepared.get("no_value"),
    no_pair_value=prepared.get("no_pair_value"),
    pair_candidates=prepared.get("pair_candidates"),
  )
  return {name: np.asarray(value) for name, value in out.items()}


def _rows_file(tmp_path: Path) -> Path:
  # ALA, a gap, HIE (unknown), GLY without O, SER without CA, LEU.
  return _file(
    tmp_path,
    _residue("ALA", 1),
    _residue("HIE", 3),
    _residue("GLY", 4, atoms=("N", "CA", "C")),
    _residue("SER", 5, atoms=("N", "C", "O")),
    _residue("LEU", 6),
  )


def test_v1_gives_no_value_for_unknown_rows_and_a_value_for_masked_ones(tmp_path: Path) -> None:
  # analysis/SSM.py get_ssm_mutations skips only rows whose letter is "-".
  ddg = _score(_rows_file(tmp_path), V1)["ddg"]
  assert np.isnan(ddg[1:3]).all()
  assert np.isfinite(ddg[[0, 3, 4, 5]]).all()
  assert (np.abs(ddg[[3, 4]]).max(axis=1) > 0).all()


def test_d_single_gives_every_row_a_value(tmp_path: Path) -> None:
  # D v2_ssm.py run_single_ssm applies no mask.
  ddg = _score(_rows_file(tmp_path), V2)["ddg"]
  assert np.isfinite(ddg).all()
  assert (np.abs(ddg).max(axis=1) > 0).all()


def test_d_pairs_follow_ca_atoms_and_unknown_wild_types_have_no_value(tmp_path: Path) -> None:
  # D v2_ssm.py get_ssm_mutations_double selects pairs by CA distance; ALPHABET.index("-") stops it.
  out = _score(_rows_file(tmp_path), D, double=True)
  pairs = [tuple(pair) for pair in out["pair_indices"].tolist()]
  # Rows 1 (gap) and 4 (no CA) have no CA; row 3 lacks only O.
  assert pairs == [(0, 2), (0, 3), (0, 5), (2, 3), (2, 5), (3, 5)]
  for pair, values in zip(pairs, out["ddg_double"], strict=True):
    assert np.isnan(values).all() if 2 in pair else np.isfinite(values).all()


def _cif(tmp_path: Path, models: int) -> Path:
  keys = (
    "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id "
    "label_entity_id label_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy "
    "B_iso_or_equiv auth_seq_id auth_comp_id auth_asym_id auth_atom_id pdbx_PDB_model_num"
  ).split()
  rows = [
    f"ATOM {serial} {atom[0]} {atom} . {name} A 1 {number} ? {3.8 * number + x:.3f} "
    f"{5.0 * model + y:.3f} {z:.3f} 1.0 0.0 {number} {name} A {atom} {model}\n"
    for model in range(1, models + 1)
    for number, name in ((1, "ALA"), (2, "GLY"))
    for serial, (atom, (x, y, z)) in enumerate(_ATOMS.items(), start=1)
  ]
  path = tmp_path / "x.cif"
  path.write_text("data_x\nloop_\n" + "".join(f"_atom_site.{k}\n" for k in keys) + "".join(rows))
  return path


@pytest.mark.parametrize("kind", ["cif", "aminx"])
def test_the_parser_route_reads_the_first_model(kind: str, tmp_path: Path) -> None:
  if kind == "cif":
    got = _read(_cif(tmp_path, 2))
  else:
    first = _residue("ALA", 1) + _residue("GLY", 2)
    second = first.replace("   5.000", "   9.000")
    parts = ("MODEL        1\n", first, "ENDMDL\nMODEL        2\n", second, "ENDMDL\n")
    got = ThermoMPNNDriver().prepare_structure(_file(tmp_path, *parts), reading="aminx")
  assert _letters(got) == "AG"
  assert got["mask"].tolist() == [1.0, 1.0]
  assert got["coords"].shape == (2, 4, 3)


def test_additive_pairs_keep_a_value_for_an_unknown_wild_type(tmp_path: Path) -> None:
  # D v2_ssm.py format_output_double names wild types with ALPHABET[S[...]], which has "X".
  out = _score(_rows_file(tmp_path), V2, double=False, additive=True)
  assert any(2 in pair for pair in out["pair_indices"].tolist())
  assert np.isfinite(out["ddg_double"]).all()
