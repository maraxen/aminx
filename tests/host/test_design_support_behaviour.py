# ruff: noqa: S101
"""Each driver's declarations agree with what the driver does.

Two checks. By behaviour, for the options in ``VALUES``: the refusal is switched off, so the option
reaches the driver; declared applied for a purpose, it must change the output or raise, and declared
not applied, it must leave the output as it was, or raise. By reading the source, for every option:
one that a driver applies in no purpose has no ``spec`` read in the driver's modules. The second
check sees reads written as ``spec.name`` or ``getattr(spec, "name")`` only.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aminx.families.caliby.driver import CalibyDriver
from aminx.families.fampnn.driver import FAMPNNDriver
from aminx.families.frustra_mpnn.driver import FrustraMPNNDriver
from aminx.families.frustra_mpnn.model import FrustraMPNN
from aminx.families.laser_mpnn.driver import LaserDriver
from aminx.families.potts_mpnn.driver import PottsMPNNDriver
from aminx.families.potts_mpnn.model import PottsMPNN
from aminx.families.protonpotts_mpnn.driver import ProtonPottsDriver
from aminx.families.protonpotts_mpnn.vocab import PROTONPOTTS_V6
from aminx.families.thermo_mpnn.driver import ThermoMPNNDriver
from aminx.families.thermo_mpnn.model import ThermoMPNN
from aminx.host import design_options as design
from aminx.host import family_driver, family_runner
from aminx.host.runner import _family_driver_for, sample, score, sidechain_pack
from aminx.run.options import ProtonPottsOptions
from aminx.run.specs import SamplingSpecification, ScoringSpecification, SidechainPackSpecification
from tests.families.test_potts_protonpotts_omit_aa_per_position import _write_toy_pdb
from tests.host.test_driver_campaign_chunks import PDB, _weights

CHECKPOINTS = {"caliby": "caliby", "fampnn": "fampnn_0_3"}
LENGTH = 76
SOME = list(range(40))
MASK = np.isin(np.arange(LENGTH), SOME).astype(np.float32)
BIAS = np.eye(21, dtype=np.float32)[7] * 50.0

PURPOSES = {
  "pottsmpnn": ("sample", "score:energy"),
  "lasermpnn": ("sample", "score:nll", "score:logits"),
  "caliby": ("sample", "score:energy", "score:nll", "score:logits"),
  "protonpottsmpnn": ("sample", "score:energy"),
  "thermompnn": ("score:ddg",),
  "frustrampnn": ("score:frustration",),
  "fampnn": ("sample", "sidechain_pack", "sidechain_pack/sampling", "score:nll", "score:logits", "score:all_muts"),
}

# option name -> (fields set on top of the baseline, fields both runs need)
VALUES: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
  "sample_start": ({"sample_start": 4}, {}),
  "num_samples": ({"num_samples": 3}, {}),
  "num_samples_per_pdb": ({"num_samples_per_pdb": 3}, {}),
  "temperature": ({"temperature": 5.0}, {}),
  "bias": ({"bias": BIAS}, {}),
  "fixed_positions": ({"fixed_positions": SOME}, {}),
  "fixed_mask": ({"fixed_mask": MASK}, {}),
  "fixed_tokens": ({"fixed_tokens": np.full((LENGTH,), 7, np.int32)}, {"fixed_mask": MASK}),
  "omit_aa": ({"omit_aa": "ACDEFGHIKL"}, {}),
  "omit_aa_per_position": ({"omit_aa_per_position": dict.fromkeys(SOME, "ACDEFGHIKLMNPQ")}, {}),
  "tied_positions": ({"tied_positions": [(i, i + 38) for i in range(20)]}, {}),
  "backbone_noise": ({"backbone_noise": 1.0}, {}),
  "state_weights": ({"state_weights": [0.5, 0.5]}, {}),
  "pssm_multi": ({"pssm_multi": 0.5}, {}),
}
ENTRY = {
  "sample": (sample, SamplingSpecification),
  "sidechain_pack": (sidechain_pack, SidechainPackSpecification),
}


def _cases() -> list[Any]:
  return [
    pytest.param(family, purpose, id=f"{family}-{purpose}")
    for family, purposes in PURPOSES.items()
    for purpose in purposes
  ]


def _build(cls: type, family: str, purpose: str, **fields: Any) -> Any:  # noqa: ANN401
  spec = cls(**fields)
  # ScoringSpecification requires sequences for nll and logits, and these two drivers refuse them
  # there. Clear them after construction so the stages can be reached.
  if family in ("caliby", "fampnn") and purpose in ("score:nll", "score:logits", "score:all_muts"):
    object.__setattr__(spec, "sequences_to_score", None)
  return spec


def _toy(family: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
  """Spec fields that load a small random model for ``family``."""
  import equinox as eqx  # noqa: PLC0415
  import jax  # noqa: PLC0415

  key = jax.random.PRNGKey(0)
  if family == "protonpottsmpnn":
    path = tmp_path / "proton.eqx"
    eqx.tree_serialise_leaves(path, PottsMPNN(key=key, alphabet=PROTONPOTTS_V6))
    block = ProtonPottsOptions(
      binder_chain="A",
      center_types=(),
      explicit_centers=((1, "HIS-P"),),
      infill_scope="chain",
      block_size=2,
      samples_per_site=8,
      block_max_rounds=2,
    )
    return {"model_local_path": str(path), "protonpotts": block}
  if family == "thermompnn":
    model = ThermoMPNN(key=key)
    monkeypatch.setattr(ThermoMPNNDriver, "load", lambda *_a, **_k: model)
    return {}
  if family == "frustrampnn":
    frustra = FrustraMPNN(key=key)
    monkeypatch.setattr(FrustraMPNNDriver, "load", lambda *_a, **_k: frustra)
    return {}
  return _weights(family, tmp_path, monkeypatch)


def _arrays(result: dict[str, Any]) -> dict[str, np.ndarray]:
  (structure,) = result["structures"].values()
  return {name: np.asarray(value) for name, value in structure["arrays"].items()}


def _same(one: dict[str, np.ndarray], two: dict[str, np.ndarray]) -> bool:
  return one.keys() == two.keys() and all(
    one[name].shape == two[name].shape
    and np.array_equal(one[name], two[name], equal_nan=one[name].dtype.kind == "f")
    for name in one
  )


@pytest.mark.parametrize(("family", "purpose"), _cases())
def test_declarations_match_what_the_driver_does(
  family: str,
  purpose: str,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  extra = _toy(family, tmp_path, monkeypatch)
  extra.pop("temperature", None)
  pdb = str(_write_toy_pdb(tmp_path / "toy.pdb")) if family == "protonpottsmpnn" else PDB
  common: dict[str, Any] = {"inputs": pdb, "model_family": family, **extra}
  if family in CHECKPOINTS:
    common["checkpoint_id"] = CHECKPOINTS[family]
  # sidechain_pack takes either specification class; the sampling one has more options.
  run, cls = ENTRY.get(purpose, (score, ScoringSpecification))
  if purpose == "sidechain_pack/sampling":
    run, cls, purpose = sidechain_pack, SamplingSpecification, "sidechain_pack"
  if purpose.startswith("score:"):
    common["output_kind"] = purpose.removeprefix("score:")
    if family in ("thermompnn", "frustrampnn"):
      pass
    elif family == "protonpottsmpnn":
      common["sequences_to_score"] = ["AHDEGK"]
    else:
      common["sequences_to_score"] = ["ACDEFGHIKLMNPQRSTVWY" * 3 + "ACDEFGHIKLMNPQRS"]
  if purpose == "sample" and family != "protonpottsmpnn":
    common["num_samples"] = 2
    if family in ("pottsmpnn", "lasermpnn", "fampnn"):
      common["temperature"] = 1.0
  driver = _family_driver_for(_build(cls, family, purpose, **common))
  monkeypatch.setattr(family_runner, "refuse_unhonoured_options", lambda *_args: None)
  baseline = _arrays(run(_build(cls, family, purpose, **common)))
  again = _arrays(run(_build(cls, family, purpose, **common)))
  assert _same(baseline, again), "the baseline must repeat"

  wrong: list[str] = []
  for name, (values, needs) in VALUES.items():
    if not set(values) <= set(cls.__dataclass_fields__):
      continue
    try:
      changed_spec = _build(cls, family, purpose, **{**common, **needs, **values})
    except ValueError:
      continue  # the specification refuses the value itself
    reported = name in [found for found, _ in design.unhonoured_options(driver, changed_spec, purpose)]
    before = (
      _arrays(run(_build(cls, family, purpose, **{**common, **needs}))) if needs else baseline
    )
    try:
      changed = not _same(before, _arrays(run(changed_spec)))
      raised = None
    except Exception as error:  # noqa: BLE001
      changed, raised = False, f"{type(error).__name__}: {error}"
    if reported and changed:
      wrong.append(f"{name}: refused, but it changes the output")
    if not reported and not changed and raised is None:
      wrong.append(f"{name}: accepted, but it changes nothing")
  assert wrong == []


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
