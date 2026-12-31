"""Write ``expected.json``: the positions the original parsers give each residue.

Runs the parsers of the two reference repositories, not anything of aminx's. The tests read the
JSON only. Run when a structure or a case changes::

    python -B make_expected.py --proteinmpnn <ProteinMPNN clone> --ligandmpnn <LigandMPNN clone>

The LigandMPNN clone needs ``prody``; both need ``torch``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ANTIBODIES = ("fab_1hil", "nanobody_5fwo", "fab_3hi1")

#: name -> residues in file order, as (chain, number, insertion code).
SYNTHETIC: dict[str, list[tuple[str, int, str]]] = {
  "ascending": [("A", n, c) for n, c in [(81, ""), (82, ""), (82, "A"), (82, "B"), (83, "")]],
  "descending": [("A", n, c) for n, c in [(111, ""), (112, "B"), (112, "A"), (112, ""), (113, "")]],
  "no_base": [("A", n, c) for n, c in [(51, ""), (52, "A"), (52, "B"), (53, "")]],
  "gaps": [("A", n, c) for n, c in [(1, ""), (2, ""), (7, ""), (7, "A"), (20, "")]],
  "negative": [("A", n, c) for n, c in [(-3, ""), (-2, ""), (-1, ""), (-1, "A"), (0, ""), (1, "")]],
  "two_chains": [
    (chain, n, c) for chain in "AB" for n, c in [(1, ""), (2, ""), (2, "A"), (3, "")]
  ],
  "restart": [("A", n, "") for n in (1, 2, 3, 1, 2)],
}


def synthetic_pdb(residues: list[tuple[str, int, str]]) -> str:
  """Backbone-only PDB text with every atom somewhere else."""
  lines = []
  serial = 0
  for i, (chain, number, code) in enumerate(residues):
    for j, (atom, element) in enumerate((("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"))):
      serial += 1
      x, y, z = 3.8 * i + 0.4 * j, 1.1 * j + 0.2 * (i % 3), 0.3 * (i % 5)
      lines.append(
        f"ATOM  {serial:5d}  {atom:<3s} ALA {chain}{number:4d}{code or ' '}   "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {element}",
      )
  return "\n".join(lines) + "\nEND\n"


def _residues_in_file(text: str) -> dict[tuple[float, ...], str]:
  """CA coordinates -> ``chain:number+code``."""
  found = {}
  for line in text.splitlines():
    if line.startswith("ATOM") and line[12:16].strip() == "CA":
      key = tuple(round(float(line[a : a + 8]) * 1000) for a in (30, 38, 46))
      found.setdefault(key, f"{line[21]}:{line[22:27].strip()}")
  return found


def _named(ca: np.ndarray, positions: np.ndarray, names: dict) -> list[list]:
  """[[residue name, position], ...] for the rows that are residues of the file."""
  out = []
  for xyz, position in zip(ca, positions, strict=True):
    if np.isfinite(xyz).all():
      name = names.get(tuple(round(float(v) * 1000) for v in xyz))
      if name is not None:
        out.append([name, int(position)])
  return out


def proteinmpnn(path: Path, names: dict) -> list[list]:
  import protein_mpnn_utils as original

  parsed = original.parse_PDB(str(path))
  featurized = original.tied_featurize(parsed, "cpu", None)
  x, mask, residue_idx = featurized[0], featurized[2], featurized[12]
  length = int(featurized[3][0])
  ca = x[0, :length, 1].numpy().copy()
  # tied_featurize zeroes what was NaN: gap rows are masked.
  ca[mask[0, :length].numpy() == 0] = np.nan
  return _named(ca, residue_idx[0, :length].numpy(), names)


def ligandmpnn(path: Path, names: dict) -> list[list] | str:
  import data_utils as original
  import torch

  try:
    parsed = original.parse_PDB(str(path))[0]
    length = parsed["X"].shape[0]
    parsed["chain_mask"] = torch.ones(length, dtype=torch.int32)
    out = original.featurize(parsed, model_type="protein_mpnn")
  except Exception as error:  # noqa: BLE001 - what the original does is the finding
    return f"the original fails: {type(error).__name__}"
  return _named(out["X"][0, :, 1].numpy(), out["R_idx"][0].numpy(), names)


def _commit(repo: Path) -> str:
  return subprocess.run(
    ["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
  ).stdout.strip()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--proteinmpnn", type=Path, required=True)
  parser.add_argument("--ligandmpnn", type=Path, required=True)
  args = parser.parse_args()
  sys.path[:0] = [str(args.proteinmpnn), str(args.ligandmpnn)]
  result = {
    "commits": {"ProteinMPNN": _commit(args.proteinmpnn), "LigandMPNN": _commit(args.ligandmpnn)},
    "cases": {},
  }
  with tempfile.TemporaryDirectory() as scratch:
    texts = {name: (HERE / f"{name}.pdb").read_text() for name in ANTIBODIES}
    texts.update({name: synthetic_pdb(residues) for name, residues in SYNTHETIC.items()})
    for name, text in texts.items():
      path = Path(scratch) / f"{name}.pdb"
      path.write_text(text)
      names = _residues_in_file(text)
      result["cases"][name] = {
        "proteinmpnn": proteinmpnn(path, names),
        "ligandmpnn": ligandmpnn(path, names),
      }
  (HERE / "expected.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
  main()
