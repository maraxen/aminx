"""Guards on the leaves of every published checkpoint.

``test_published_checkpoint_leaves``: a ``.eqx`` file stores arrays by position, so swapping
two module fields of equal shape would load it without any error and put each array in the
other's place. The digest covers leaf name, dtype, shape and bytes of the loaded model.

A digest says a load is **unchanged since it was recorded**. It does not say the values equal
the original model's. For that, compared by value with the original checkpoints in December
2026 (floating-point arrays; names read for one file per architecture): equal for
proteinmpnn, ligandmpnn (incl. the side-chain packer), solublempnn, both membrane, abmpnn,
cyclicmpnn, hypermpnn, antibmpnn, the CA models, pottsmpnn, thermompnn, caliby (``W_s``
transposed), and for protonpottsmpnn after the converter's token permutations. LASErMPNN:
encoder and decoder equal. The LASErMPNN digest covers the model only. The chi-offset heads are
loaded apart from it and are not in the digest; the files published for 0.6.2 and earlier did not
hold them, and the pinned files do (``families/laser_mpnn/test_chi_offset_heads.py``).
FrustraMPNN megascale: equal to the converted
``.ckpt`` and trunk whose sha256 its manifest records. FAMPNN is guarded in ``families/fampnn`` at load time.

``test_no_leaf_keeps_its_initial_value``: a converter that lacks a tensor leaves the module's
random initialisation in the file.

A change that renames a module field also changes a digest. Update the entry only after
checking that every array still lands where it did.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import equinox as eqx
import numpy as np
import pytest

from aminx.families.fampnn.leaf_layout import leaf_digest, named_leaves
from aminx.io import weights
from aminx.run.specs import SamplingSpecification

_DIGESTS: dict[str, str] = json.loads(
  (Path(__file__).resolve().parents[1] / "data" / "published_leaf_digests.json").read_text("utf-8")
)
_PDB = Path(__file__).resolve().parents[1] / "data" / "1ubq.pdb"
_MPNN = sorted(
  {name.removesuffix(".eqx.zst") for name in weights.LEGACY_ALIAS_MAP.values()}
  | {f"ligandmpnn_v_32_{noise}_25" for noise in ("005", "010", "020", "030")}
  | {
    "ligandmpnn_sc_v_32_002_16",
    "global_label_membrane_mpnn_v_48_020",
    "per_residue_label_membrane_mpnn_v_48_020",
  }
)
_FAMPNN = tuple(c for c, e in weights.family_checkpoints().items() if e.family == "fampnn")
_FAMILY = {
  cid: entry.family
  for cid, entry in weights.family_checkpoints().items()
  if entry.family != "fampnn"
}

# Leaves known to be at their initial value in a published file because the forward pass of
# that checkpoint never reads them. Each entry is a leaf-name prefix.
_UNREAD = {
  # Modules the upstream sidechain checkpoints do not have. Replacing all of them with noise
  # changes no sample or pack output.
  "fampnn": (
    ".fa_encoder.W_v.",
    ".mlp_seq_0.",
    ".mlp_seq_2.",
    ".scn_diffusion.mlp_s_c_lin.",
    ".scn_confidence.features.",
    ".scn_confidence.gvp_encoder.",
    ".scn_confidence.W_v.",
    ".scn_confidence.W_e.",
    ".scn_confidence.W_s.",
    ".scn_confidence.encoder_layers",
    ".scn_confidence.W_out_0.",
    ".scn_confidence.W_out_2.",
    ".scn_confidence.W_out_4.",
  ),
  # The "factor" Potts parameterisation reads W_h, W_J_left and W_J_right, none of these.
  "caliby": (
    ".potts_decoder.node_to_h.",
    ".potts_decoder.node_Wait_i.",
    ".potts_decoder.node_Wait_j.",
    ".potts_decoder.edge_Wait.",
  ),
}


def load_published(checkpoint_id: str) -> object:
  """Load a checkpoint the way a user's call does, skipping only if it cannot be obtained."""
  family = "fampnn" if checkpoint_id in _FAMPNN else _FAMILY.get(checkpoint_id)
  try:
    if family is None:
      weights._resolve_weight_path(f"{checkpoint_id}.eqx.zst", normalise=False)  # noqa: SLF001
    else:
      weights.resolve_family_checkpoint(checkpoint_id, family=family)
  except FileNotFoundError as exc:
    pytest.skip(f"published checkpoint {checkpoint_id!r} is not available: {exc}")

  # Outside the ``try``: a published file that does not load fails.
  if family is None:
    return weights.load_model(checkpoint_id=checkpoint_id)
  if family == "fampnn":
    from aminx.families.fampnn.driver import _load_fampnn_eqx

    provenance = weights.resolve_family_checkpoint(checkpoint_id, family=family)
    return _load_fampnn_eqx(Path(provenance.path), checkpoint_id)
  from aminx.host.family_driver import DRIVER_BACKED_FAMILY_MODULES, FAMILY_DRIVERS

  if family == "lasermpnn":
    pytest.importorskip("prody", reason="LASErMPNN needs the `laser` extra")
  importlib.import_module(DRIVER_BACKED_FAMILY_MODULES[family])
  spec = SamplingSpecification(
    inputs=[str(_PDB)], checkpoint_id=checkpoint_id, model_family=family, num_samples=1
  )
  driver = FAMILY_DRIVERS.get(family)
  if hasattr(driver, "_cache"):
    driver._cache = None  # noqa: SLF001 -- a cached model would hide the load from the tests
  return driver.load(spec)


def test_every_published_checkpoint_has_a_digest() -> None:
  """A new checkpoint needs an entry; a removed one leaves none behind."""
  assert set(_DIGESTS) == set(_MPNN) | set(_FAMILY)


@pytest.mark.parametrize("checkpoint_id", [*_MPNN, *_FAMILY])
def test_published_checkpoint_leaves(checkpoint_id: str) -> None:
  """Loaded leaves match the recorded name, dtype, shape and value digest."""
  leaves = named_leaves(load_published(checkpoint_id))
  assert leaves
  assert leaf_digest(leaves) == _DIGESTS[checkpoint_id]


@pytest.mark.parametrize("checkpoint_id", [*_MPNN, *_FAMILY, *_FAMPNN])
def test_no_leaf_keeps_its_initial_value(
  checkpoint_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
  """No array of a loaded model is bit-equal to the random array its skeleton started with."""
  from aminx.families.fampnn import driver as fampnn_driver

  seen: list[tuple[object, object]] = []

  def _recording(load):  # noqa: ANN001, ANN202
    def _load(source, skeleton, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
      loaded = load(source, skeleton, *args, **kwargs)
      seen.append((skeleton, loaded))
      return loaded

    return _load

  monkeypatch.setattr(eqx, "tree_deserialise_leaves", _recording(eqx.tree_deserialise_leaves))
  monkeypatch.setattr(
    fampnn_driver, "load_leaves_by_name", _recording(fampnn_driver.load_leaves_by_name)
  )
  load_published(checkpoint_id)
  assert seen, "no load was observed, so nothing was checked"

  family = "fampnn" if checkpoint_id in _FAMPNN else _FAMILY.get(checkpoint_id)
  initial = []
  for skeleton, loaded in seen:
    start = named_leaves(skeleton)
    for name, leaf in named_leaves(loaded).items():
      random_start = leaf.size > 1 and np.ptp(start[name].astype(float)) > 0
      if random_start and np.array_equal(start[name], leaf):
        initial.append(name)
  unread = _UNREAD.get(family, ())
  assert not [name for name in initial if not name.startswith(unread)]
