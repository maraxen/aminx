# ruff: noqa: S101
"""LASEr sample PDB sink: vectorised full-atom build and proxide round trip."""

from __future__ import annotations

import tomllib
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax
import numpy as np
import pytest
import zarr

pytest.importorskip("prody", reason="needs the laser extra")

from aminx.model.laser.joint_decode import LaserJointDecode  # noqa: E402
from aminx.families.laser_mpnn.featurize import (  # noqa: E402
  LASER_ALPHABET,
  MAX_ATOMS,
  MAX_PROTONATED_ATOMS,
  featurize,
  residue_atom_names,
)

proxide = pytest.importorskip("proxide")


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
  icode: str = " ",
  het: bool = False,
) -> str:
  record = "HETATM" if het else "ATOM  "
  return (
    f"{record}{serial:5d} {name:>4} {resname:>3} {chain}"
    f"{resseq:4d}{icode}   {x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{0.00:6.2f}          {element:>2}"
  )


def _coords_for(letters: str, *, protonated: bool) -> np.ndarray:
  width = MAX_PROTONATED_ATOMS if protonated else MAX_ATOMS
  coords = np.full((len(letters), width, 3), np.nan, dtype=np.float32)
  for row, letter in enumerate(letters):
    count = len(residue_atom_names(letter, protonated=protonated))
    slots = np.arange(count, dtype=np.float32)
    coords[row, :count, 0] = slots
    coords[row, :count, 1] = float(row)
    coords[row, :count, 2] = 0.5
  return coords


def _columns(line: str) -> dict[str, object]:
  return {
    "record": line[0:6].strip(),
    "name": line[12:16].strip(),
    "resname": line[17:20].strip(),
    "chain": line[21],
    "resnum": int(line[22:26]),
    "icode": line[26],
    "xyz": (float(line[30:38]), float(line[38:46]), float(line[46:54])),
    "b": float(line[60:66]),
    "element": line[76:78].strip(),
  }


def _expected_atom_names(letter: str, *, protonated: bool, phi_finite: bool) -> list[str]:
  """Dataset names after cleanup, plus backbone H when the protonated sink places it.

  Histidine loses HD1 at both widths. A lone cysteine keeps HG. Backbone H is
  only appended for protonated output with a finite phi, and never for proline.
  """
  names = list(residue_atom_names(letter, protonated=protonated))
  if letter == "H":
    names.remove("HD1")
  if protonated and phi_finite and letter != "P":
    names.append("H")
  return names


def test_builder_names_drop_nan_slots(tmp_path: Path) -> None:
  """Finite slots keep their dataset names; cleanup drops His HD1; one extra NaN drops one atom."""
  from aminx.families.laser_mpnn.pdb_sink import build_full_protein

  path = tmp_path / "one.pdb"
  path.write_text(
    _atom(1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0, element="N")
    + "\n"
    + _atom(2, "CA", "ALA", "A", 1, 1.5, 0.0, 0.0, element="C")
    + "\n"
    + _atom(3, "C", "ALA", "A", 1, 2.5, 1.0, 0.0, element="C")
    + "\n"
    + _atom(4, "O", "ALA", "A", 1, 2.2, 2.2, 0.0, element="O")
    + "\n",
  )
  features = featurize(path)
  phi_finite = bool(np.isfinite(np.asarray(features.phi_psi_angles)[0, 0]))
  for protonated in (False, True):
    width = MAX_PROTONATED_ATOMS if protonated else MAX_ATOMS
    for letter in LASER_ALPHABET:
      coords = _coords_for(letter, protonated=protonated)
      named = len(residue_atom_names(letter, protonated=protonated))
      expected = _expected_atom_names(letter, protonated=protonated, phi_finite=phi_finite)
      index = np.array([LASER_ALPHABET.index(letter)], dtype=np.int64)
      built = build_full_protein(features, index, coords, np.array([0.5], dtype=np.float32))
      atom_names = [str(name) for name in built.atom_names]
      assert atom_names == expected
      assert "" not in atom_names
      assert [str(element) for element in built.elements] == [name[0] for name in atom_names]
      if letter == "H":
        assert "HD1" not in atom_names
        assert [str(name) for name in built.res_names] == ["HIS"] * len(atom_names)
      punched = np.array(coords, copy=True)
      punched[0, named - 1] = np.nan
      shorter = build_full_protein(features, index, punched, np.array([0.5], dtype=np.float32))
      dropped = residue_atom_names(letter, protonated=protonated)[-1]
      assert [str(name) for name in shorter.atom_names] == [
        name for name in expected if name != dropped
      ]
      assert int(np.isfinite(coords).all(-1).sum()) == named
      assert width == coords.shape[1]


def test_unk_protonated_hydrogens_are_ha2_ha3(tmp_path: Path) -> None:
  """OD12: a written protonated UNK residue carries HA2 and HA3, both element H, and no CB."""
  from aminx.families.laser_mpnn.pdb_sink import write_sample_pdb

  assert residue_atom_names("X", protonated=True) == ("N", "CA", "C", "O", "HA2", "HA3")
  path = tmp_path / "one.pdb"
  path.write_text(
    _atom(1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0, element="N")
    + "\n"
    + _atom(2, "CA", "ALA", "A", 1, 1.5, 0.0, 0.0, element="C")
    + "\n"
    + _atom(3, "C", "ALA", "A", 1, 2.5, 1.0, 0.0, element="C")
    + "\n"
    + _atom(4, "O", "ALA", "A", 1, 2.2, 2.2, 0.0, element="O")
    + "\n",
  )
  features = featurize(path)
  features = replace(features, phi_psi_angles=np.full((1, 2), np.nan, dtype=np.float64))
  index = np.array([LASER_ALPHABET.index("X")], dtype=np.int64)
  coords = _coords_for("X", protonated=True)
  out = tmp_path / "unk.pdb"
  write_sample_pdb(
    features,
    index,
    coords,
    np.array([0.5], dtype=np.float32),
    out,
    structure_id="unk",
    provenance="none",
  )
  rows = [_columns(line) for line in out.read_text().splitlines() if line.startswith("ATOM")]
  names = [str(row["name"]) for row in rows]
  assert names == ["N", "CA", "C", "O", "HA2", "HA3"]
  assert "CB" not in names
  assert [str(row["resname"]) for row in rows] == ["UNK"] * len(names)
  hydrogens = [row for row in rows if str(row["name"]) in {"HA2", "HA3"}]
  assert [str(row["element"]) for row in hydrogens] == ["H", "H"]


def test_builder_broadcasts_probability_hetero_and_resnum(tmp_path: Path) -> None:
  """B-factors, HETATM flags, insertion codes and residue numbers follow the residue."""
  from aminx.families.laser_mpnn.pdb_sink import build_full_protein

  lines = [
    _atom(1, "N", "ALA", "A", 7, 0.0, 0.0, 0.0, element="N", icode="A"),
    _atom(2, "CA", "ALA", "A", 7, 1.5, 0.0, 0.0, element="C", icode="A"),
    _atom(3, "C", "ALA", "A", 7, 2.5, 1.0, 0.0, element="C", icode="A"),
    _atom(4, "O", "ALA", "A", 7, 2.2, 2.2, 0.0, element="O", icode="A"),
    _atom(5, "CB", "ALA", "A", 7, 1.5, -1.4, 0.5, element="C", icode="A"),
    _atom(6, "N", "HIS", "A", 9, 4.0, 1.0, 0.0, element="N"),
    _atom(7, "CA", "HIS", "A", 9, 5.2, 1.2, 0.0, element="C"),
    _atom(8, "C", "HIS", "A", 9, 6.0, 0.2, 0.0, element="C"),
    _atom(9, "O", "HIS", "A", 9, 5.8, -1.0, 0.0, element="O"),
    _atom(10, "C1", "LIG", "B", 1, 12.0, 0.0, 0.0, element="C", het=True),
  ]
  path = tmp_path / "pair.pdb"
  path.write_text("\n".join(lines) + "\n")
  features = featurize(path)
  letters = "AH"
  coords = _coords_for(letters, protonated=False)
  prob = np.array([0.25, 0.873], dtype=np.float32)
  index = np.array([LASER_ALPHABET.index(letter) for letter in letters], dtype=np.int64)
  built = build_full_protein(features, index, coords, prob)
  counts = np.isfinite(coords).all(-1).sum(1).astype(np.int64)
  counts = np.array(counts, copy=True)
  counts[letters.index("H")] -= 1
  assert "HD1" not in [str(name) for name in built.atom_names]
  assert built.res_names[int(counts[0])] == "HIS"
  expected_b = np.repeat(prob, counts)
  ligand = int((~features.ligand_synthetic).sum())
  protein_atoms = int(counts.sum())
  assert built.b_factors.shape == (protein_atoms + ligand,)
  assert np.allclose(built.b_factors[:protein_atoms], expected_b)
  assert np.all(built.b_factors[protein_atoms:] == 0.0)
  assert built.hetero.dtype == np.bool_
  assert built.hetero.tolist() == [False] * protein_atoms + [True] * ligand
  assert all(len(code) == 1 for code in built.insertion_codes)
  assert np.asarray(built.atom_res_index).tolist() == np.repeat(features.pdb_resnums, counts).tolist() + [
    int(features.ligand_resnums[0]),
  ]


def test_round_trip_through_proxide(tmp_path: Path) -> None:
  """Written columns and a Full parse agree with the built atoms."""
  from aminx.families.laser_mpnn.pdb_sink import build_full_protein, write_sample_pdb

  lines = [
    _atom(1, "N", "HIS", "A", 4, 0.0, 0.0, 0.0, element="N", icode="B"),
    _atom(2, "CA", "HIS", "A", 4, 1.5, 0.0, 0.0, element="C", icode="B"),
    _atom(3, "C", "HIS", "A", 4, 2.5, 1.0, 0.0, element="C", icode="B"),
    _atom(4, "O", "HIS", "A", 4, 2.2, 2.2, 0.0, element="O", icode="B"),
    _atom(5, "C1", "GOL", "B", 3, 8.0, 1.0, 0.0, element="C", het=True),
  ]
  path = tmp_path / "his.pdb"
  path.write_text("\n".join(lines) + "\n")
  features = featurize(path)
  coords = _coords_for("H", protonated=True)
  prob = np.array([0.873], dtype=np.float32)
  index = np.array([LASER_ALPHABET.index("H")], dtype=np.int64)
  built = build_full_protein(features, index, coords, prob)
  out = tmp_path / "sample.pdb"
  write_sample_pdb(
    features,
    index,
    coords,
    prob,
    out,
    structure_id="his",
    provenance="none",
  )
  rows = [_columns(line) for line in out.read_text().splitlines() if line[:6].strip() in {"ATOM", "HETATM"}]
  assert [row["name"] for row in rows] == [str(name) for name in built.atom_names]
  assert [row["resname"] for row in rows if row["record"] == "ATOM"] == ["HIS"] * sum(
    row["record"] == "ATOM" for row in rows
  )
  parsed = proxide.parse_structure(
    out,
    proxide.OutputSpec(coord_format=proxide.CoordFormat.Full),
    use_jax=False,
  )
  parsed_names = [str(name) for name in parsed.atom_names]
  # proxide infers the histidine protonation name from the H atoms present.
  # The written residue is HIS, and with HD1 removed the reader returns HIE
  # (HIP and HID are the other protonation names it can infer).
  parsed_res = [
    "HIS" if str(name) in {"HIP", "HIE", "HID"} else str(name) for name in parsed.res_names
  ]
  assert parsed_names == [str(name) for name in built.atom_names]
  assert parsed_res == [str(name) for name in built.res_names]
  assert np.allclose(np.asarray(parsed.full_coordinates), np.asarray(built.full_coordinates), atol=5e-4)
  assert np.asarray(parsed.hetero).tolist() == np.asarray(built.hetero).tolist()
  assert [row["chain"] for row in rows] == [str(chain) for chain in built.atom_chain_ids]
  assert [row["resnum"] for row in rows] == [int(num) for num in np.asarray(built.atom_res_index)]
  assert [row["icode"] for row in rows] == list(built.insertion_codes)
  assert all(abs(float(row["b"]) - float(factor)) < 0.005 for row, factor in zip(rows, built.b_factors, strict=True))
  assert sum(row["record"] == "HETATM" for row in rows) == int(features.ligand_coords.shape[0])


def _guard_features(tmp_path: Path):
  """One alanine plus one real ligand atom, the inputs the builder guards read."""
  lines = [
    _atom(1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0, element="N"),
    _atom(2, "CA", "ALA", "A", 1, 1.5, 0.0, 0.0, element="C"),
    _atom(3, "C", "ALA", "A", 1, 2.5, 1.0, 0.0, element="C"),
    _atom(4, "O", "ALA", "A", 1, 2.2, 2.2, 0.0, element="O"),
    _atom(5, "CB", "ALA", "A", 1, 1.5, -1.4, 0.5, element="C"),
    _atom(6, "C1", "LIG", "B", 1, 12.0, 0.0, 0.0, element="C", het=True),
  ]
  path = tmp_path / "guard.pdb"
  path.write_text("\n".join(lines) + "\n")
  return featurize(path)


def _ala_sample() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  index = np.array([LASER_ALPHABET.index("A")], dtype=np.int64)
  coords = _coords_for("A", protonated=False)
  probability = np.array([0.5], dtype=np.float32)
  return index, coords, probability


def test_builder_rejects_pdb_resnums_length_mismatch(tmp_path: Path) -> None:
  """``pdb_resnums`` length is the field checked; a matching length is written."""
  from aminx.families.laser_mpnn.pdb_sink import build_full_protein

  features = _guard_features(tmp_path)
  index, coords, probability = _ala_sample()
  built = build_full_protein(features, index, coords, probability)
  counts = np.isfinite(coords).all(-1).sum(1)
  assert np.asarray(built.atom_res_index).tolist()[: int(counts.sum())] == np.repeat(
    features.pdb_resnums,
    counts,
  ).tolist()

  short = replace(features, pdb_resnums=np.zeros((0,), dtype=np.int64))
  with pytest.raises(ValueError, match=r"pdb_resnums length 0 does not match sequence length 1"):
    build_full_protein(short, index, coords, probability)


def test_builder_rejects_placed_atom_without_a_name(tmp_path: Path) -> None:
  """A finite coordinate in an unnamed slot raises; a NaN in that slot is dropped."""
  from aminx.families.laser_mpnn.pdb_sink import build_full_protein

  features = _guard_features(tmp_path)
  index, coords, probability = _ala_sample()
  named = len(residue_atom_names("A", protonated=False))
  assert named < coords.shape[1]
  kept = build_full_protein(features, index, coords, probability)
  assert len(kept.atom_names) == named + int((~features.ligand_synthetic).sum())

  placed = np.array(coords, copy=True)
  placed[0, named] = np.array([1.0, 2.0, 3.0], dtype=np.float32)
  assert bool(np.isfinite(placed[0, named]).all())
  with pytest.raises(ValueError, match="a placed atom has no dataset name"):
    build_full_protein(features, index, placed, probability)


def test_builder_rejects_ligand_synthetic_length_mismatch(tmp_path: Path) -> None:
  """A real ligand is written; a synthetic mask of the wrong length raises."""
  from aminx.families.laser_mpnn.pdb_sink import build_full_protein

  features = _guard_features(tmp_path)
  index, coords, probability = _ala_sample()
  assert features.ligand_coords.shape[0] == features.ligand_synthetic.shape[0] > 0
  built = build_full_protein(features, index, coords, probability)
  assert int(np.asarray(built.hetero).sum()) == int(features.ligand_coords.shape[0])

  empty = replace(features, ligand_synthetic=np.zeros((0,), dtype=np.bool_))
  with pytest.raises(ValueError, match="ligand_synthetic does not match ligand_coords"):
    build_full_protein(empty, index, coords, probability)


def test_builder_rejects_ligand_atom_missing_its_name(tmp_path: Path) -> None:
  """A named real ligand atom is written; a blank name raises."""
  from aminx.families.laser_mpnn.pdb_sink import build_full_protein

  features = _guard_features(tmp_path)
  index, coords, probability = _ala_sample()
  assert features.ligand_atom_names[0] != ""
  assert not bool(features.ligand_synthetic[0])
  built = build_full_protein(features, index, coords, probability)
  assert features.ligand_atom_names[0] in [str(name) for name in built.atom_names]

  blank = replace(features, ligand_atom_names=("",))
  with pytest.raises(ValueError, match="a ligand atom is missing its name or element"):
    build_full_protein(blank, index, coords, probability)


def test_builder_omits_synthetic_methyl_caps(tmp_path: Path) -> None:
  """ncAA methyl caps are in the features and absent from the built protein."""
  from aminx.families.laser_mpnn.pdb_sink import build_full_protein

  lines = [
    _atom(1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0, element="N"),
    _atom(2, "CA", "ALA", "A", 1, 1.5, 0.0, 0.0, element="C"),
    _atom(3, "C", "ALA", "A", 1, 2.5, 1.0, 0.0, element="C"),
    _atom(4, "O", "ALA", "A", 1, 2.2, 2.2, 0.0, element="O"),
    _atom(5, "CB", "ALA", "A", 1, 1.5, -1.4, 0.5, element="C"),
    _atom(6, "N", "UNK", "B", 4, 20.0, 0.0, 0.0, element="N"),
    _atom(7, "CA", "UNK", "B", 4, 21.5, 0.0, 0.0, element="C"),
    _atom(8, "C", "UNK", "B", 4, 22.5, 1.0, 0.0, element="C"),
    _atom(9, "O", "UNK", "B", 4, 22.2, 2.2, 0.0, element="O"),
    _atom(10, "CB", "UNK", "B", 4, 21.5, -1.4, 0.5, element="C"),
  ]
  path = tmp_path / "ncaa.pdb"
  path.write_text("\n".join(lines) + "\n")
  features = featurize(path, noncanonical_aa_ligand=True)
  real_names = {"N", "CA", "C", "O", "CB"}
  caps = [
    str(name)
    for name, flag in zip(features.ligand_atom_names, features.ligand_synthetic, strict=True)
    if flag
  ]
  assert caps
  assert set(caps).isdisjoint(real_names)
  index, coords, probability = _ala_sample()
  built = build_full_protein(features, index, coords, probability)
  written = [str(name) for name in built.atom_names]
  assert set(caps).isdisjoint(written)
  hetero = [name for name, flag in zip(written, built.hetero, strict=True) if flag]
  assert real_names <= set(hetero)
  real = int((~np.asarray(features.ligand_synthetic)).sum())
  assert len(written) == int(np.isfinite(coords).all(-1).sum()) + real


from aminx.families.laser_mpnn.driver import LASErMPNN, LaserDriver  # noqa: E402
from aminx.host.family_driver import FAMILY_DRIVERS  # noqa: E402
from aminx.host.runner import sample  # noqa: E402
from aminx.run.options import LaserOptions  # noqa: E402
from aminx.run.spec_json import (  # noqa: E402
  run_specification_from_json,
  run_specification_to_json,
)
from aminx.run.specs import SamplingSpecification  # noqa: E402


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


def _spec(pdb: Path, model: Path, **kwargs: object) -> SamplingSpecification:
  laser = kwargs.pop("laser", LaserOptions())
  kwargs.setdefault("num_samples", 2)
  kwargs.setdefault("temperature", (0.2, 0.7))
  kwargs.setdefault("random_seed", 3)
  return SamplingSpecification(
    inputs=str(pdb),
    model_family="lasermpnn",
    checkpoint_id="lasermpnn_test",
    model_local_path=model,
    laser=laser,  # type: ignore[arg-type]
    **kwargs,  # type: ignore[arg-type]
  )


def _alanine_chain(path: Path, count: int) -> None:
  lines: list[str] = []
  serial = 1
  # Five or more residues reach the alpha-hull, which needs a non-flat point set.
  corners = ((0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))
  for index in range(count):
    origin = corners[index] if index < len(corners) else (float(index), 1.0, float(index))
    for name, element, delta in (
      ("N", "N", 0.0),
      ("CA", "C", 1.5),
      ("C", "C", 2.5),
      ("O", "O", 2.2),
    ):
      lines.append(
        _atom(
          serial,
          name,
          "ALA",
          "A",
          index + 1,
          origin[0] + delta,
          origin[1],
          origin[2],
          element=element,
        ),
      )
      serial += 1
  path.write_text("\n".join(lines) + "\n")


def _b_factors(path: Path) -> list[float]:
  return [
    float(_columns(line)["b"])
    for line in path.read_text().splitlines()
    if line.startswith("ATOM")
  ]


def _identity_columns(path: Path) -> list[tuple[object, object, object]]:
  return [
    (row["chain"], row["resnum"], row["icode"])
    for line in path.read_text().splitlines()
    if line[:6].strip() in {"ATOM", "HETATM"}
    for row in (_columns(line),)
  ]


def _backbone_xyz(path: Path) -> np.ndarray:
  rows = [
    _columns(line)["xyz"]
    for line in path.read_text().splitlines()
    if line.startswith("ATOM") and _columns(line)["name"] in {"N", "CA", "C"}
  ]
  return np.asarray(rows, dtype=np.float64)


def _zarr_arrays(path: Path) -> dict[str, bytes]:
  root = zarr.open_group(path, mode="r")
  found: dict[str, bytes] = {}

  def _walk(node: object, prefix: str) -> None:
    names = list(node.array_keys()) + list(node.group_keys())  # type: ignore[attr-defined]
    for name in names:
      child = node[name]  # type: ignore[index]
      key = f"{prefix}/{name}"
      if hasattr(child, "shape"):
        found[key] = np.ascontiguousarray(np.asarray(child)).tobytes()
      else:
        _walk(child, key)

  _walk(root, "")
  return found


def test_pdb_dir_writes_global_rows_and_default_writes_nothing(
  registered: LaserDriver,
  tmp_path: Path,
  model_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Two samples and two temperatures write four row-indexed PDBs; the default writes none."""
  del registered
  pdb = tmp_path / "complex.pdb"
  _alanine_chain(pdb, 4)
  out = tmp_path / "pdbs"
  result = sample(_spec(pdb, model_path, laser=LaserOptions(pdb_output_dir=str(out))))
  names = sorted(path.name for path in out.glob("*.pdb"))
  assert names == [f"complex_n{row:05d}.pdb" for row in range(4)]
  assert len(set(_b_factors(out / names[0]))) > 1
  assert result["structures"]["0"]["arrays"]["sequence"].shape[0] == 4

  def _refuse_write(*_args: object, **_kwargs: object) -> None:
    msg = "pdb sink ran with pdb_output_dir unset"
    raise RuntimeError(msg)

  monkeypatch.setattr("aminx.families.laser_mpnn.pdb_sink.write_sample_pdb", _refuse_write)
  bare = tmp_path / "bare"
  bare.mkdir()
  sample(_spec(pdb, model_path, output_dir=str(bare)))
  assert list(bare.glob("**/*.pdb")) == []


def test_fasta_only_rejects_pdb_dir_and_fasta_composes(
  registered: LaserDriver,
  tmp_path: Path,
  model_path: Path,
) -> None:
  """FASTA-only plus a PDB directory fails at construction; FASTA composes with PDBs."""
  del registered
  pdb = tmp_path / "complex.pdb"
  _alanine_chain(pdb, 2)
  with pytest.raises(ValueError, match="output_fasta_only"):
    LaserOptions(pdb_output_dir=str(tmp_path / "pdbs"), output_fasta_only=True)
  out = tmp_path / "with_fasta"
  both = sample(
    _spec(pdb, model_path, laser=LaserOptions(pdb_output_dir=str(out), output_fasta=True)),
  )
  assert sorted(out.glob("*.pdb"))
  assert "fasta" in both["structures"]["0"]["arrays"]
  neither = sample(_spec(pdb, model_path))
  assert "fasta" not in neither["structures"]["0"]["arrays"]


def test_sink_does_not_change_zarr_arrays(
  registered: LaserDriver,
  tmp_path: Path,
  model_path: Path,
) -> None:
  """The zarr arrays are bit-equal with and without the PDB sink."""
  del registered
  pdb = tmp_path / "complex.pdb"
  _alanine_chain(pdb, 2)
  off_path = tmp_path / "off.zarr"
  on_path = tmp_path / "on.zarr"
  sample(_spec(pdb, model_path, output_h5_path=off_path))
  sample(
    _spec(
      pdb,
      model_path,
      output_h5_path=on_path,
      laser=LaserOptions(pdb_output_dir=str(tmp_path / "pdbs")),
    ),
  )
  off = _zarr_arrays(off_path)
  on = _zarr_arrays(on_path)
  wanted = [
    key
    for key in off
    if key.endswith(("sequence", "seq_log_prob", "chi_deg", "sidechain_coords"))
  ]
  assert wanted
  for key in wanted:
    assert off[key] == on[key]


def test_noise_axis_writes_level_suffixes(
  registered: LaserDriver,
  tmp_path: Path,
  model_path: Path,
) -> None:
  """Two noise levels get ``_d00`` and ``_d01`` files with shared identity and different backbones."""
  del registered
  pdb = tmp_path / "complex.pdb"
  _alanine_chain(pdb, 2)
  out = tmp_path / "pdbs"
  sample(
    _spec(
      pdb,
      model_path,
      num_samples=1,
      temperature=(0.2,),
      backbone_noise=(0.0, 0.5),
      laser=LaserOptions(pdb_output_dir=str(out)),
    ),
  )
  quiet = out / "complex_n00000_d00.pdb"
  noised = out / "complex_n00000_d01.pdb"
  assert quiet.is_file() and noised.is_file()
  assert _identity_columns(quiet) == _identity_columns(noised)
  assert not np.allclose(_backbone_xyz(quiet), _backbone_xyz(noised))


def test_provenance_sidecar_follows_the_option(
  registered: LaserDriver,
  tmp_path: Path,
  model_path: Path,
) -> None:
  """``sidecar`` records the written PDB path; ``none`` writes no sidecar."""
  del registered
  pdb = tmp_path / "complex.pdb"
  _alanine_chain(pdb, 2)

  def _run(provenance: str, folder: str) -> Path:
    out = tmp_path / folder
    sample(
      _spec(
        pdb,
        model_path,
        num_samples=1,
        temperature=(0.2,),
        laser=LaserOptions(pdb_output_dir=str(out), pdb_provenance=provenance),  # type: ignore[arg-type]
      ),
    )
    return out / "complex_n00000.pdb"

  with_side = _run("sidecar", "side")
  sidecar = Path(str(with_side) + ".prov.toml")
  assert sidecar.is_file()
  assert with_side.is_file()
  recorded = tomllib.loads(sidecar.read_text())["provenance"]["output_path"]
  assert recorded == str(with_side.resolve())
  without = _run("none", "plain")
  assert not Path(str(without) + ".prov.toml").exists()


def test_over_limit_is_skipped_and_disabled_sink_ignores_the_cap(
  registered: LaserDriver,
  tmp_path: Path,
  model_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Over the patched cap the input is skipped; under the real cap the PDB is written."""
  del registered
  pdb = tmp_path / "five.pdb"
  _alanine_chain(pdb, 5)
  monkeypatch.setattr("aminx.families.laser_mpnn.pdb_sink._MAX_PDB_ATOMS", 100)
  skipped = sample(
    _spec(
      pdb,
      model_path,
      num_samples=1,
      temperature=(0.2,),
      laser=LaserOptions(pdb_output_dir=str(tmp_path / "pdbs")),
    ),
  )
  reasons = [item["reason"] for item in skipped["skipped_inputs"]]
  assert any(str(reason).startswith("pdb_sink:") for reason in reasons)
  assert skipped["structures"] == {}

  monkeypatch.undo()
  kept_dir = tmp_path / "kept"
  kept = sample(
    _spec(
      pdb,
      model_path,
      num_samples=1,
      temperature=(0.2,),
      laser=LaserOptions(pdb_output_dir=str(kept_dir)),
    ),
  )
  assert kept["structures"]["0"]["arrays"]["sequence"].shape[1] == 5
  assert kept["skipped_inputs"] == []
  assert (kept_dir / "five_n00000.pdb").is_file()

  monkeypatch.setattr("aminx.families.laser_mpnn.pdb_sink._MAX_PDB_ATOMS", 100)
  untouched = sample(_spec(pdb, model_path, num_samples=1, temperature=(0.2,)))
  assert untouched["structures"]["0"]["arrays"]["sequence"].shape[1] == 5
  assert untouched["skipped_inputs"] == []


def test_pdb_options_round_trip_through_spec_json() -> None:
  """``pdb_output_dir`` and ``pdb_provenance`` survive the spec JSON loader."""
  spec = SamplingSpecification(
    inputs="a.pdb",
    model_family="lasermpnn",
    laser=LaserOptions(pdb_output_dir="x", pdb_provenance="sidecar"),
  )
  loaded = run_specification_from_json(run_specification_to_json(spec))
  assert loaded.laser == spec.laser


def _protonated_from_builder(tmp_path: Path):
  """Features plus coordinates from the hydrogen builder.

  The atom width is the array ``build_rotamers`` returns with
  ``add_nonrotatable_hydrogens=True``, not a literal. Chain identity is
  expanded to that length; the coordinates themselves are the builder output.
  """
  from aminx.families.laser_mpnn.featurize import build_rotamers

  golden_path = Path(__file__).with_name("rotamer_heavy_golden.npz")
  with np.load(golden_path) as golden:
    sequence = np.asarray(golden["sequence"], dtype=np.int64)
    coords = build_rotamers(
      np.asarray(golden["backbone"], dtype=np.float32),
      np.asarray(golden["chi"], dtype=np.float32),
      sequence,
      np.float32,
      add_nonrotatable_hydrogens=True,
    )
  features = _guard_features(tmp_path)
  length = int(sequence.shape[0])
  features = replace(
    features,
    pdb_chain_ids=tuple("A" for _ in range(length)),
    pdb_resnums=np.arange(1, length + 1, dtype=np.int64),
    pdb_icodes=tuple(" " for _ in range(length)),
    phi_psi_angles=np.full((length, 2), np.nan, dtype=np.float64),
  )
  probability = np.full((length,), 0.5, dtype=np.float32)
  return features, sequence, coords, probability


def test_builder_writes_hydrogens_from_the_protonated_axis(tmp_path: Path) -> None:
  """The hydrogen builder's padded axis writes hydrogen ATOM records."""
  from aminx.families.laser_mpnn.pdb_sink import write_sample_pdb

  features, sequence, coords, probability = _protonated_from_builder(tmp_path)
  width = int(coords.shape[1])
  assert coords.shape == (sequence.shape[0], width, 3)
  assert width == MAX_PROTONATED_ATOMS + 1
  assert width not in {MAX_ATOMS, MAX_PROTONATED_ATOMS}
  assert not bool(np.isfinite(coords[:, -1, :]).any())
  out = tmp_path / "protonated.pdb"
  write_sample_pdb(
    features,
    sequence,
    coords,
    probability,
    out,
    structure_id="rot",
    provenance="none",
  )
  rows = [_columns(line) for line in out.read_text().splitlines() if line.startswith("ATOM")]
  written = {str(row["name"]) for row in rows}
  hydrogens: set[str] = set()
  for index in sequence:
    letter = LASER_ALPHABET[int(index)]
    heavy = set(residue_atom_names(letter, protonated=False))
    protonated = set(residue_atom_names(letter, protonated=True))
    hydrogens |= protonated - heavy
  assert hydrogens
  assert written & hydrogens
  # HD1 is histidine's titratable hydrogen and also a non-rotatable ring H on
  # PHE, TYR and TRP. Histidine rows lose it; those ring residues keep it.
  atoms_by_residue: dict[tuple[str, int], set[str]] = {}
  for row in rows:
    key = (str(row["resname"]), int(row["resnum"]))
    atoms_by_residue.setdefault(key, set()).add(str(row["name"]))
  ring_resnames = {"F": "PHE", "Y": "TYR", "W": "TRP"}
  for offset, index in enumerate(sequence):
    letter = LASER_ALPHABET[int(index)]
    resseq = int(features.pdb_resnums[offset])
    if letter == "H":
      assert "HD1" not in atoms_by_residue[("HIS", resseq)]
    if letter in ring_resnames:
      assert "HD1" in atoms_by_residue[(ring_resnames[letter], resseq)]
  # Holds only because ``_protonated_from_builder`` sets every phi to NaN.
  # A finite phi on a non-proline residue would write backbone H.
  assert "H" not in written
  assert any(str(row["element"]) == "H" for row in rows)
  assert all(str(row["resname"]) != "HIE" for row in rows)
  his_rows = [row for row in rows if LASER_ALPHABET[int(sequence[int(row["resnum"]) - 1])] == "H"]
  assert his_rows
  assert {str(row["resname"]) for row in his_rows} == {"HIS"}


def test_finite_sentinel_column_raises(tmp_path: Path) -> None:
  """A finite value in the hydrogen builder's trailing column is rejected."""
  from aminx.families.laser_mpnn.pdb_sink import build_full_protein

  features, sequence, coords, probability = _protonated_from_builder(tmp_path)
  poisoned = np.array(coords, copy=True)
  poisoned[0, -1, 0] = np.float32(1.0)
  with pytest.raises(ValueError, match="sentinel column holds a finite coordinate"):
    build_full_protein(features, sequence, poisoned, probability)


def test_repeated_stem_suffix_does_not_clobber_another_input() -> None:
  """``a/foo.pdb``, ``b/foo.pdb`` and ``c/foo_s0.pdb`` get three distinct stems."""
  from types import SimpleNamespace

  from aminx.families.laser_mpnn.sample_host import _pdb_structure_ids

  collided = _pdb_structure_ids(
    SimpleNamespace(inputs=("a/foo.pdb", "b/foo.pdb", "c/foo_s0.pdb")),
  )
  assert collided == ("foo_s0", "foo_s1", "foo_s0_s1")
  plain = _pdb_structure_ids(SimpleNamespace(inputs=("a/bar.pdb", "b/baz.pdb")))
  assert plain == ("bar", "baz")
  repeated = _pdb_structure_ids(SimpleNamespace(inputs=("a/foo.pdb", "b/foo.pdb")))
  assert repeated == ("foo_s0", "foo_s1")
