#!/usr/bin/env python
"""How far multi-state results move between two source trees, by kind of ``state_position_map``.

One structure is used as two states, padded by a tenth of its length. The second state differs:

* ``same_order``: identity map (control);
* ``offset``: stored after the padding, so every residue sits at a shifted index;
* ``reordered``: stored in a shuffled order;
* ``interior_gap``: stored as the first, with ``-1`` for a block of aligned positions whose
  residues it still has;
* ``deleted_block``: lacks a block of residues, so later ones shift down;
* ``padding_only``: ``-1`` over the padding, identity elsewhere.

Record once under each tree, then compare::

  PYTHONPATH=<base>/src   python diag_state_order_shift.py record --out base.npz
  PYTHONPATH=<branch>/src python diag_state_order_shift.py record --out branch.npz
  python diag_state_order_shift.py compare base.npz branch.npz

``compare`` exits non-zero if ``same_order`` or ``padding_only`` moved. That expectation needs a
structure with more residues than the model has neighbours (48). It refuses a recording with NaN
or infinite logits (``record`` does not write one), and two recordings of the same source code,
which it recognises by a hash of the imported ``aminx`` files.

Weights are random (from ``--seed``) unless ``--checkpoint`` names a public checkpoint. This is
a diagnostic for one structure: a number that is going to be quoted needs a pre-registered run.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger("state_order_shift")

SCENARIOS = (
  "same_order", "offset", "reordered", "interior_gap", "deleted_block", "padding_only",
)
_MUST_NOT_MOVE = ("same_order", "padding_only")
_MUST_MATCH = ("structure_sha256", "weights", "seed", "samples", "temperature", "residues")


def _source_sha256(package: Path) -> str:
  """Hash every Python file of the imported package, by relative path and content."""
  digest = hashlib.sha256()
  for path in sorted(package.rglob("*.py")):
    digest.update(path.relative_to(package).as_posix().encode() + b"\0")
    digest.update(hashlib.sha256(path.read_bytes()).digest())
  return digest.hexdigest()


def _require_finite(recording, label: str) -> None:  # noqa: ANN001
  """Refuse NaN or infinite logits: they compare as neither moved nor unmoved."""
  bad = [
    name for name in recording
    if name.endswith("logits") and not np.isfinite(recording[name]).all()
  ]
  if bad:
    msg = f"{label} has non-finite values in {', '.join(bad)}"
    raise SystemExit(msg)


def _states(protein, scenario: str, rng: np.random.Generator):  # noqa: ANN001, ANN202
  """Stack the two states and their maps; ``spm[s, i]`` is where reference residue i is stored."""
  n_residues = protein.mask.shape[0]
  pad = max(n_residues // 10, 1)
  length = n_residues + pad
  identity = np.arange(length)
  block = slice(n_residues // 2, n_residues // 2 + pad)
  stored = identity.copy()  # stored[j]: the reference index of the residue at j in state two
  if scenario == "offset":
    stored = np.roll(identity, pad)
  elif scenario == "reordered":
    stored[:n_residues] = rng.permutation(n_residues)
  elif scenario == "deleted_block":
    gone = np.zeros(length, bool)
    gone[block] = True
    stored = np.concatenate([identity[~gone], identity[gone]])
  second_map = np.empty(length, np.int32)
  second_map[stored] = identity
  present = np.ones(length, np.float32)  # in reference indices
  present[n_residues:] = 0.0
  if scenario in ("offset", "padding_only"):
    second_map[n_residues:] = -1
  if scenario == "interior_gap":
    second_map[block] = -1
  second_present = present.copy()
  if scenario == "deleted_block":
    second_present[block] = 0.0
    second_map[block] = -1

  def padded(value: np.ndarray) -> np.ndarray:
    return np.concatenate([value, np.zeros((pad, *value.shape[1:]), value.dtype)])

  def stack(value: np.ndarray) -> np.ndarray:
    value = padded(value)
    return np.stack([value, value[stored]])

  mask = padded(np.asarray(protein.mask, np.float32))
  residue_index = np.asarray(protein.residue_index, np.int32)
  residue_index = np.concatenate([residue_index, residue_index[-1] + 1 + np.arange(pad)])
  return {
    "coords": stack(np.asarray(protein.coordinates, np.float32)),
    "mask": np.stack([mask, (mask * second_present)[stored]]),
    "residue_index": np.stack([residue_index, residue_index[stored]]).astype(np.int32),
    "chain_index": stack(np.asarray(protein.chain_index, np.int32)),
    "state_position_map": np.stack([identity, second_map]).astype(np.int32),
  }


def _record(args: argparse.Namespace) -> None:
  import equinox as eqx
  import jax
  import jax.numpy as jnp

  import aminx
  from aminx.inference.bundle_builder import (
    build_inference_bundle,
    decoding_order_key,
    with_decoding_order,
  )
  from aminx.inference.decode.conditional import ConditionalDecode
  from aminx.inference.encode import make_encode_fn
  from aminx.inference.logits import make_stage_set
  from aminx.inference.sample_autoregressive import kernel
  from aminx.io.parsing.dispatch import parse_input
  from aminx.io.weights import load_model
  from aminx.model import Aminx
  from xtrax.tiling import VmapIterator

  logger.info("aminx from %s", aminx.__file__)
  structure = Path(args.pdb)
  protein = next(iter(parse_input(structure)))
  length = protein.mask.shape[0]
  if args.checkpoint:
    model = load_model(args.checkpoint)
  else:
    model = Aminx(
      node_features=128, edge_features=128, hidden_features=128, num_encoder_layers=3,
      num_decoder_layers=3, k_neighbors=48, dropout_rate=0.0, key=jax.random.PRNGKey(args.seed),
    )
  model = eqx.tree_inference(model, value=True)
  padded_length = length + max(length // 10, 1)
  sequence = np.random.default_rng(args.seed).integers(0, 20, padded_length).astype(np.int32)
  out: dict[str, object] = {
    "structure_sha256": hashlib.sha256(structure.read_bytes()).hexdigest(),
    "weights": args.checkpoint or "random",
    "seed": args.seed,
    "samples": args.samples,
    "temperature": args.temperature,
    "residues": length,
    "source_sha256": _source_sha256(Path(aminx.__file__).parent),
    "source_path": str(Path(aminx.__file__).parent),
  }
  weights = jnp.ones(2) / 2
  for scenario in SCENARIOS:
    arrays = {
      name: jnp.asarray(value)
      for name, value in _states(protein, scenario, np.random.default_rng(args.seed + 1)).items()
    }
    stage_set = make_stage_set("geometric_mean", state_weights=weights)

    bundle, config = build_inference_bundle(
      **arrays, state_weights=weights, sequence=jnp.asarray(sequence), mode="score_conditional",
    )
    encoded = make_encode_fn(model, use_rolling_state=False)(
      bundle, jax.random.PRNGKey(args.seed), config,
    )
    decode = ConditionalDecode(model=model, state_iterator=VmapIterator())
    scored = decode(jax.random.PRNGKey(args.seed), encoded, bundle, config, stage_set=stage_set)
    out[f"{scenario}/conditional_logits"] = np.asarray(scored)

    bundle, config = build_inference_bundle(
      **arrays, state_weights=weights, temperature=args.temperature, mode="sample_ar",
    )
    tokens, logits = [], []
    for index in range(args.samples):
      key = jax.random.fold_in(jax.random.PRNGKey(args.seed), index)
      ordered = with_decoding_order(bundle, decoding_order_key(key))
      result = kernel(model, key, ordered, config, stage_set)
      tokens.append(np.asarray(result.sequence))
      logits.append(np.asarray(result.logits))
    out[f"{scenario}/tokens"] = np.stack(tokens)
    out[f"{scenario}/sample_logits"] = np.stack(logits)
  _require_finite(out, "this run")
  np.savez(args.out, **out)
  logger.info("wrote %s (%d residues)", args.out, length)


def _compare(args: argparse.Namespace) -> None:
  base, branch = np.load(args.base), np.load(args.branch)
  for name in _MUST_MATCH:
    if base[name] != branch[name]:
      msg = f"the recordings differ in {name}: {base[name]} and {branch[name]}"
      raise SystemExit(msg)

  for label, recording in (("base", base), ("branch", branch)):
    if "source_sha256" not in recording:
      msg = f"{label} records no source hash; record it again"
      raise SystemExit(msg)
    _require_finite(recording, label)
  if base["source_sha256"] == branch["source_sha256"]:
    msg = f"both recordings are of the same source code ({base['source_path']})"
    raise SystemExit(msg)

  real = slice(None, int(base["residues"]))

  def moved(first, second, scenario_a: str, scenario_b: str) -> float:  # noqa: ANN001
    """Log how far two recorded scenarios are apart over the real residues; return the max."""
    largest = 0.0
    for name, axis in (("conditional_logits", 0), ("sample_logits", 1), ("tokens", 1)):
      a = np.take(first[f"{scenario_a}/{name}"], range(real.stop), axis=axis)
      b = np.take(second[f"{scenario_b}/{name}"], range(real.stop), axis=axis)
      if name == "tokens":
        difference = (a != b).astype(float)
        logger.info("  %-20s %.4f of positions differ", name, difference.mean())
      else:
        difference = np.abs(a - b)
        logger.info("  %-20s max %.4g  mean %.4g", name, difference.max(), difference.mean())
      largest = max(largest, float(difference.max()))
    return largest

  failed = []
  for scenario in SCENARIOS:
    logger.info("%s: base against branch", scenario)
    if moved(base, branch, scenario, scenario) > 0.0 and scenario in _MUST_NOT_MOVE:
      failed.append(scenario)
  # The second state is the same structure, so these should agree with the control.
  for label, recording in (("base", base), ("branch", branch)):
    for scenario in ("offset", "reordered"):
      logger.info("%s against same_order, within %s", scenario, label)
      moved(recording, recording, "same_order", scenario)
  if failed:
    msg = f"moved between the trees although it must not: {', '.join(failed)}"
    raise SystemExit(msg)


def main() -> None:
  logging.basicConfig(level=logging.INFO, format="%(message)s")
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  commands = parser.add_subparsers(dest="command", required=True)
  record = commands.add_parser("record", help="run every scenario under the imported aminx")
  record.add_argument("--out", required=True)
  record.add_argument(
    "--pdb", default=str(Path(__file__).resolve().parents[1] / "tests/data/1ubq.pdb"),
  )
  record.add_argument("--checkpoint", help="public checkpoint id; random weights when omitted")
  record.add_argument("--seed", type=int, default=0)
  record.add_argument("--samples", type=int, default=4)
  record.add_argument("--temperature", type=float, default=0.1)
  record.set_defaults(run=_record)
  compare = commands.add_parser("compare", help="report how far two recordings are apart")
  compare.add_argument("base")
  compare.add_argument("branch")
  compare.set_defaults(run=_compare)
  args = parser.parse_args()
  args.run(args)


if __name__ == "__main__":
  main()
