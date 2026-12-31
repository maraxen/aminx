# ruff: noqa: S101
"""Each driver's declarations agree with what the driver does.

The check by behaviour for the families below; LASErMPNN and FAMPNN have files of their own. By
reading the source, for every driver and option: one that a driver applies in no purpose has no
``spec`` read in the driver's modules. That check sees reads written as ``spec.name`` or
``getattr(spec, "name")`` only.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from aminx.families.caliby.driver import CalibyDriver
from aminx.families.fampnn.driver import FAMPNNDriver
from aminx.families.frustra_mpnn.driver import FrustraMPNNDriver
from aminx.families.laser_mpnn.driver import LaserDriver
from aminx.families.potts_mpnn.driver import PottsMPNNDriver
from aminx.families.protonpotts_mpnn.driver import ProtonPottsDriver
from aminx.families.thermo_mpnn.driver import ThermoMPNNDriver
from aminx.host import design_options as design
from aminx.host import family_driver
from aminx.host.runner import _family_driver_for, sample, score, sidechain_pack
from tests.host.design_support_cases import cases, check_declarations


@pytest.mark.parametrize(("family", "purpose"), cases("pottsmpnn", "caliby", "protonpottsmpnn", "thermompnn", "frustrampnn"))
def test_declarations_match_what_the_driver_does(
  family: str,
  purpose: str,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  check_declarations(family, purpose, tmp_path, monkeypatch)


PACKAGES = {
  "pottsmpnn": ("potts_mpnn", PottsMPNNDriver),
  "lasermpnn": ("laser_mpnn", LaserDriver),
  "caliby": ("caliby", CalibyDriver),
  "protonpottsmpnn": ("protonpotts_mpnn", ProtonPottsDriver),
  "thermompnn": ("thermo_mpnn", ThermoMPNNDriver),
  "frustrampnn": ("frustra_mpnn", FrustraMPNNDriver),
  "fampnn": ("fampnn", FAMPNNDriver),
}
# (option, field) reads that are not reads of the option.
SHARED_FIELDS = {
  ("backbone_noise_mode", "noise"): "drivers read the backbone levels in spec.noise, not the mode",
  ("electrostatic_noise", "noise"): "as above",
  ("vdw_noise", "noise"): "as above",
  ("emit_dense_hJ", "potts_mpnn"): "the block is read; its emit_dense_hJ field is checked below",
}


def _modules(package: str) -> list[Path]:
  """The family's source files and the helper files of other families that they import."""
  root = Path(family_driver.__file__).parents[1] / "families"
  files = sorted((root / package).glob("*.py"))
  for path in list(files):
    for node in ast.walk(ast.parse(path.read_text())):
      if not isinstance(node, ast.ImportFrom) or not node.module:
        continue
      if not node.module.startswith("aminx.families.") or f".{package}" in node.module:
        continue
      names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
      for name in names:
        other = root.joinpath(*name.split(".")[2:]).with_suffix(".py")
        # A family imports helpers, not the entry points, from another family's driver.py.
        if other.is_file() and other.name != "driver.py" and other not in files:
          files.append(other)
  return files


def _spec_reads(files: list[Path]) -> set[str]:
  found: set[str] = set()
  for path in files:
    for node in ast.walk(ast.parse(path.read_text())):
      if isinstance(node, ast.Attribute) and ast.unparse(node.value).lower().endswith("spec"):
        found.add(node.attr)
      elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("getattr", "hasattr")
        and len(node.args) > 1
        and isinstance(node.args[1], ast.Constant)
        and ast.unparse(node.args[0]).lower().endswith("spec")
      ):
        found.add(str(node.args[1].value))
  return found


@pytest.mark.parametrize("family", list(PACKAGES))
def test_an_option_a_driver_never_applies_has_no_reader(family: str) -> None:
  package, driver = PACKAGES[family]
  support = driver.design_support
  applied = set(support.honoured) | set(support.partial)
  assert set(design.OPTIONS) == applied | set(support.refused) | set(support.not_relevant)
  files = _modules(package)
  reads = _spec_reads(files)
  assert "model_local_path" in reads or "random_seed" in reads, "the scan finds spec reads"
  wrong = [
    f"{name}: applied nowhere, but spec.{field} is read"
    for name in design.OPTIONS
    if name not in applied
    for field in design.OPTIONS[name].fields
    if field in reads and (name, field) not in SHARED_FIELDS
  ]
  assert wrong == []
  if "emit_dense_hJ" not in applied:
    assert not any(".emit_dense_hJ" in path.read_text() for path in files)
