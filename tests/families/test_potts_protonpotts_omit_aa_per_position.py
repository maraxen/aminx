"""End-to-end and unit tests for ``omit_aa_per_position`` in PottsMPNN and ProtonPotts (#3819)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aminx.families.potts_mpnn.alphabet import POTTS_MPNN
from aminx.families.potts_mpnn.decode import pssm_mix
from aminx.families.potts_mpnn.driver import PottsMPNNDriver
from aminx.families.potts_mpnn.featurize import parse_pdb_upstream, tied_featurize_port
from aminx.families.potts_mpnn.model import PottsMPNN
from aminx.families.potts_mpnn.sample_host import prepare_sample
from aminx.families.protonpotts_mpnn import ProtonPottsDriver
from aminx.families.protonpotts_mpnn.decode import ProtonPottsARDecode
from aminx.families.protonpotts_mpnn.ph_plan import (
  apply_omit_to_valid_mask,
  compile_omit_mask,
  plan_from_center_types,
  valid_token_mask,
)
from aminx.families.protonpotts_mpnn.vocab import (
  PROTONPOTTS_V6,
  STANDARD_LETTERS,
  canonical_letter,
  token_index,
)
from aminx.host import family_runner
from aminx.host.campaign import plan_campaign_manifest
from aminx.host.family_driver import FAMILY_DRIVERS
from aminx.host.runner import sample
from aminx.run.options import PottsMPNNOptions, ProtonPottsOptions
from aminx.run.specs import SamplingSpecification
from aminx.utils.aa_convert import MPNN_ALPHABET
from tests.host._strict_compare import assert_differs, assert_same

_ALL_20 = STANDARD_LETTERS
_RESIDUES = ["ALA", "HIS", "ASP", "GLU", "GLY", "LYS"]


def _omit_all_except(keep: str) -> str:
  return "".join(letter for letter in _ALL_20 if letter != keep)


def _atom_line(
  serial: int,
  name: str,
  resname: str,
  chain: str,
  number: int,
  xyz: tuple[float, float, float],
) -> str:
  padded = f" {name:<3}"
  return (
    f"ATOM  {serial:>5} {padded} {resname:>3} {chain}{number:>4}    "
    f"{xyz[0]:>8.3f}{xyz[1]:>8.3f}{xyz[2]:>8.3f}{1.0:>6.2f}{20.0:>6.2f}          {name[0]:>2}"
  )


def _write_toy_pdb(path: Path, resnames: list[str] | None = None) -> Path:
  names = _RESIDUES if resnames is None else resnames
  rng = np.random.default_rng(0)
  lines: list[str] = []
  for i, resname in enumerate(names, start=1):
    centre = np.array([3.8 * i, 2.0 * np.sin(i), 2.0 * np.cos(i)])
    for k, atom in enumerate(("N", "CA", "C", "O")):
      xyz = centre + rng.normal(scale=0.4, size=3) + np.array([0.6 * k, 0.0, 0.0])
      lines.append(_atom_line(len(lines) + 1, atom, resname, "A", i, (xyz[0], xyz[1], xyz[2])))
  path.write_text("\n".join(lines) + "\n", encoding="utf-8")
  return path


@pytest.fixture(scope="module")
def toy_pdb(tmp_path_factory: pytest.TempPathFactory) -> Path:
  return _write_toy_pdb(tmp_path_factory.mktemp("potts_omit_pdb") / "toy.pdb")


@pytest.fixture(scope="module")
def potts_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
  path = tmp_path_factory.mktemp("potts_omit_model") / "potts_tiny.eqx"
  eqx.tree_serialise_leaves(path, PottsMPNN(key=jax.random.PRNGKey(0)))
  return path


@pytest.fixture(scope="module")
def protonpotts_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
  path = tmp_path_factory.mktemp("protonpotts_omit_model") / "protonpotts_tiny.eqx"
  eqx.tree_serialise_leaves(path, PottsMPNN(key=jax.random.PRNGKey(0), alphabet=PROTONPOTTS_V6))
  return path


@pytest.fixture
def registered_drivers() -> Iterator[None]:
  FAMILY_DRIVERS.register("pottsmpnn")(PottsMPNNDriver())
  FAMILY_DRIVERS.register("protonpottsmpnn")(ProtonPottsDriver())
  yield
  FAMILY_DRIVERS.discard("pottsmpnn")
  FAMILY_DRIVERS.discard("protonpottsmpnn")


# =============================================================================================
# 1. PottsMPNN unit tests (host preparation + probability masking + tied propagation)
# =============================================================================================


def test_potts_prepare_sample_masks_only_targeted_position_with_neg_inf_and_zero_prob(
  toy_pdb: Path,
) -> None:
  parsed = parse_pdb_upstream(toy_pdb, skip_gaps=False)[0]
  features = tied_featurize_port([parsed], None)[0]
  chains = tuple((letter, str(parsed[f"seq_chain_{letter}"])) for letter in features.letter_list)
  options = PottsMPNNOptions(optimization_mode="none")

  base_ready = prepare_sample(features, chains, options, SimpleNamespace(omit_aa=()))
  omit_ready = prepare_sample(
    features,
    chains,
    options,
    SimpleNamespace(omit_aa=(), omit_aa_per_position={2: "CW"}),
  )

  c_idx = MPNN_ALPHABET.index("C")
  w_idx = MPNN_ALPHABET.index("W")

  # Targeted position receives -inf bias and 1.0 omit mask on C and W only.
  assert omit_ready.omit_aa_mask[2, c_idx] == 1.0
  assert omit_ready.omit_aa_mask[2, w_idx] == 1.0
  assert np.isneginf(omit_ready.bias_by_res[2, c_idx])
  assert np.isneginf(omit_ready.bias_by_res[2, w_idx])
  other_aas = [i for i in range(len(POTTS_MPNN.symbols)) if i not in (c_idx, w_idx)]
  assert np.all(omit_ready.omit_aa_mask[2, other_aas] == 0.0)
  assert np.all(omit_ready.bias_by_res[2, other_aas] == 0.0)

  # Non-targeted positions are bit-identical to baseline.
  for pos in range(features.L_total):
    if pos == 2:
      continue
    np.testing.assert_array_equal(omit_ready.omit_aa_mask[pos], base_ready.omit_aa_mask[pos])
    np.testing.assert_array_equal(omit_ready.bias_by_res[pos], base_ready.bias_by_res[pos])

  # Planted control at temperature=1e-6 (optimization_temperature=0.0 floor):
  # logits peaked strongly on C must draw C without omit, and give exact 0.0 prob (no NaN!) with omit.
  logits_over_t = (
    jnp.zeros((len(POTTS_MPNN.symbols),), dtype=jnp.float32).at[c_idx].set(10.0) / 1e-6
  )
  zero_v = jnp.zeros((len(POTTS_MPNN.symbols),), dtype=jnp.float32)
  pssm_force_c = jnp.zeros((len(POTTS_MPNN.symbols),), dtype=jnp.float32).at[c_idx].set(1.0)
  flag_off = jnp.bool_(0)
  flag_on = jnp.bool_(1)
  base_probs = pssm_mix(
    logits_over_t,
    jnp.float32(1e-6),
    jnp.asarray(base_ready.omit),
    jnp.asarray(base_ready.bias),
    jnp.asarray(base_ready.bias_by_res[2]),
    jnp.float32(0.0),
    zero_v,
    jnp.float32(0.0),
    jnp.ones_like(zero_v),
    jnp.asarray(base_ready.omit_aa_mask[2]),
    apply_pssm_bias=flag_off,
    apply_log_odds=flag_off,
    apply_omit_aa=flag_on,
  )
  assert float(base_probs[c_idx]) > 0.99

  omit_probs = pssm_mix(
    logits_over_t,
    jnp.float32(1e-6),
    jnp.asarray(omit_ready.omit),
    jnp.asarray(omit_ready.bias),
    jnp.asarray(omit_ready.bias_by_res[2]),
    jnp.float32(0.5),
    pssm_force_c,
    jnp.float32(0.5),
    jnp.ones_like(zero_v),
    jnp.asarray(omit_ready.omit_aa_mask[2]),
    apply_pssm_bias=flag_on,
    apply_log_odds=flag_off,
    apply_omit_aa=flag_on,
  )
  assert np.all(np.isfinite(np.asarray(omit_probs)))
  assert float(omit_probs[c_idx]) == 0.0
  assert float(omit_probs[w_idx]) == 0.0
  assert float(jnp.sum(omit_probs)) == pytest.approx(1.0, abs=1e-5)


def test_potts_prepare_sample_propagates_per_position_omit_across_tied_group(
  toy_pdb: Path,
) -> None:
  parsed = parse_pdb_upstream(toy_pdb, skip_gaps=False)[0]
  name = str(parsed["name"])
  features = tied_featurize_port(
    [parsed],
    None,
    tied_positions_dict={name: [{"A": [1, 4]}]},  # 0-based group (0, 3)
  )[0]
  chains = tuple((letter, str(parsed[f"seq_chain_{letter}"])) for letter in features.letter_list)
  ready = prepare_sample(
    features,
    chains,
    PottsMPNNOptions(optimization_mode="none"),
    SimpleNamespace(omit_aa=(), omit_aa_per_position={0: "C"}),
  )
  c_idx = MPNN_ALPHABET.index("C")
  assert ready.omit_aa_mask[0, c_idx] == 1.0
  assert ready.omit_aa_mask[3, c_idx] == 1.0
  assert np.isneginf(ready.bias_by_res[3, c_idx])
  assert ready.omit_aa_mask[1, c_idx] == 0.0


# =============================================================================================
# 2. PottsMPNN end-to-end sampling (direct SamplingSpecification + planted controls + refusal)
# =============================================================================================


def _potts_sample(
  pdb: Path,
  model_path: Path,
  *,
  opt_mode: str,
  num_samples: int = 4,
  omit_aa: tuple[str, ...] = (),
  omit_aa_per_position: dict[int, str] | None = None,
  tied_positions: list[tuple[int, int]] | None = None,
) -> np.ndarray:
  spec = SamplingSpecification(
    inputs=str(pdb),
    model_family="pottsmpnn",
    model_local_path=model_path,
    num_samples=num_samples,
    samples_chunk_size=num_samples,
    temperature=0.5,
    random_seed=17,
    return_logits=False,
    omit_aa=omit_aa,
    omit_aa_per_position=omit_aa_per_position,
    tied_positions=tied_positions,
    potts_mpnn=PottsMPNNOptions(optimization_mode=opt_mode, optimization_temperature=0.0),
  )
  arrays = sample(spec)["structures"]["0"]["arrays"]
  key = "refined_sequence" if opt_mode != "none" else "sequence"
  return np.asarray(arrays[key])


def test_potts_ar_decode_omit_aa_per_position_planted_control_and_union(
  registered_drivers: None,
  toy_pdb: Path,
  potts_model_path: Path,
) -> None:
  del registered_drivers
  target_pos = 1

  baseline = _potts_sample(toy_pdb, potts_model_path, opt_mode="none")
  dom_idx = int(np.bincount(baseline[:, target_pos]).argmax())
  dom_letter = MPNN_ALPHABET[dom_idx]

  # Omitting the baseline's dominant residue removes it across all draws (planted control).
  omitted_dom = _potts_sample(
    toy_pdb,
    potts_model_path,
    opt_mode="none",
    omit_aa_per_position={target_pos: dom_letter},
  )
  assert dom_idx not in set(omitted_dom[:, target_pos].tolist())
  assert not np.array_equal(omitted_dom[:, target_pos], baseline[:, target_pos])

  # Forcing W at target_pos pins only target_pos while non-targeted positions remain free.
  keep_w = _omit_all_except("W") + "X"
  w_idx = MPNN_ALPHABET.index("W")
  forced_w = _potts_sample(
    toy_pdb,
    potts_model_path,
    opt_mode="none",
    omit_aa_per_position={target_pos: keep_w},
  )
  assert set(forced_w[:, target_pos].tolist()) == {w_idx}
  assert set(np.delete(forced_w, target_pos, axis=1).reshape(-1).tolist()) != {w_idx}

  # Union of global omit_aa=("A",) + omit_aa_per_position={2: all except W, A}.
  a_idx = MPNN_ALPHABET.index("A")
  keep_wa = "".join(letter for letter in _ALL_20 if letter not in ("W", "A")) + "X"
  unioned = _potts_sample(
    toy_pdb,
    potts_model_path,
    opt_mode="none",
    omit_aa=("A",),
    omit_aa_per_position={2: keep_wa},
  )
  assert a_idx not in set(unioned.reshape(-1).tolist())
  assert set(unioned[:, 2].tolist()) == {w_idx}


@pytest.mark.parametrize("opt_mode", ["potts", "nodes"])
def test_potts_refine_modes_omit_aa_per_position_and_planted_control(
  registered_drivers: None,
  toy_pdb: Path,
  potts_model_path: Path,
  opt_mode: str,
) -> None:
  del registered_drivers
  target_pos = 1
  w_idx = MPNN_ALPHABET.index("W")
  keep_w = _omit_all_except("W") + "X"

  baseline = _potts_sample(toy_pdb, potts_model_path, opt_mode=opt_mode, num_samples=3)
  forced_w = _potts_sample(
    toy_pdb,
    potts_model_path,
    opt_mode=opt_mode,
    num_samples=3,
    omit_aa_per_position={target_pos: keep_w},
  )
  assert set(forced_w[:, target_pos].tolist()) == {w_idx}
  # Planted control: baseline did not trivially draw W everywhere at target_pos.
  assert set(baseline[:, target_pos].tolist()) != {w_idx}
  # Non-targeted positions are not restricted to W.
  assert set(np.delete(forced_w, target_pos, axis=1).reshape(-1).tolist()) != {w_idx}


def test_potts_direct_spec_tied_positions_honours_omit_on_first_member(
  registered_drivers: None,
  toy_pdb: Path,
  potts_model_path: Path,
) -> None:
  del registered_drivers
  w_idx = MPNN_ALPHABET.index("W")
  keep_w = _omit_all_except("W") + "X"
  refined = _potts_sample(
    toy_pdb,
    potts_model_path,
    opt_mode="potts",
    num_samples=3,
    tied_positions=[(0, 3)],
    omit_aa_per_position={0: keep_w},
  )
  assert set(refined[:, 0].tolist()) == {w_idx}
  assert set(refined[:, 3].tolist()) == {w_idx}


@pytest.mark.parametrize(
  ("omit_aa", "omit_per_pos", "match"),
  [
    ((), {-1: "C"}, "outside 0..5"),
    ((), {len(_RESIDUES): "C"}, "outside 0..5"),
    ((), {len(_RESIDUES): ""}, "outside 0..5"),
    ((), {0: "Z"}, "MPNN alphabet"),
    ((), {0: "c"}, "MPNN alphabet"),
    ((), {0: _ALL_20}, "all 20 standard amino acids"),
    (("A",), {0: _omit_all_except("A")}, "all 20 standard amino acids"),
  ],
)
def test_potts_direct_spec_refuses_invalid_omit_aa_per_position(
  registered_drivers: None,
  toy_pdb: Path,
  potts_model_path: Path,
  omit_aa: tuple[str, ...],
  omit_per_pos: dict[int, str],
  match: str,
) -> None:
  del registered_drivers
  with pytest.raises(ValueError, match=match):
    _potts_sample(
      toy_pdb,
      potts_model_path,
      opt_mode="none",
      num_samples=2,
      omit_aa=omit_aa,
      omit_aa_per_position=omit_per_pos,
    )


def test_potts_prepare_sample_refuses_bool_float_key_and_non_string_value(toy_pdb: Path) -> None:
  parsed = parse_pdb_upstream(toy_pdb, skip_gaps=False)[0]
  features = tied_featurize_port([parsed], None)[0]
  chains = tuple((letter, str(parsed[f"seq_chain_{letter}"])) for letter in features.letter_list)
  options = PottsMPNNOptions(optimization_mode="none")
  with pytest.raises(ValueError, match="integer"):
    prepare_sample(features, chains, options, SimpleNamespace(omit_aa_per_position={True: "C"}))
  with pytest.raises(ValueError, match="integer"):
    prepare_sample(features, chains, options, SimpleNamespace(omit_aa_per_position={1.5: "C"}))
  with pytest.raises(ValueError, match="string of amino acid letters"):
    prepare_sample(features, chains, options, SimpleNamespace(omit_aa_per_position={0: 123}))


# =============================================================================================
# 3. ProtonPottsMPNN unit + end-to-end sampling across all design methods
# =============================================================================================


def test_protonpotts_compile_omit_mask_bans_all_protonation_variants_and_isolates_position() -> (
  None
):
  omit_mask = compile_omit_mask(6, omit_aa=("C",), omit_aa_per_position={2: "H"})
  assert omit_mask is not None
  assert omit_mask.shape == (6, PROTONPOTTS_V6.size)

  c_idx = token_index("C")
  his_tokens = [token_index(tok) for tok in ("H", "HIS-P", "HIS-S", "HIS-A")]
  assert np.all(omit_mask[:, c_idx])
  for tok in his_tokens:
    assert bool(omit_mask[2, tok])
    assert not bool(omit_mask[1, tok])
    assert not bool(omit_mask[3, tok])

  valid = apply_omit_to_valid_mask(valid_token_mask(("HIS-A", "ASP-A", "GLU-A", "UNK")), omit_mask)
  assert valid.shape == (6, PROTONPOTTS_V6.size)
  assert not np.any(valid[2, his_tokens])
  assert bool(valid[1, token_index("H")])
  assert bool(valid[1, token_index("HIS-P")])


def test_protonpotts_ar_decode_receives_neg_inf_log_probs_and_zero_prob_only_at_target() -> None:
  model = PottsMPNN(key=jax.random.PRNGKey(0), alphabet=PROTONPOTTS_V6)
  length = 4
  vocab = PROTONPOTTS_V6.size
  h_v = jax.random.normal(jax.random.PRNGKey(1), (length, 128), dtype=jnp.float32)
  h_e = jax.random.normal(jax.random.PRNGKey(2), (length, length, 128), dtype=jnp.float32)
  e_idx = jnp.broadcast_to(jnp.arange(length, dtype=jnp.int32)[None, :], (length, length))
  present = jnp.ones((length,), dtype=jnp.float32)
  pad_valid = jnp.ones((length,), dtype=jnp.bool_)
  s_true = jnp.zeros((length,), dtype=jnp.int32)
  designed = jnp.ones((length,), dtype=jnp.bool_)
  temperature = jnp.full((length,), 0.5, dtype=jnp.float32)
  uniforms = jnp.full((length,), 0.3, dtype=jnp.float32)
  order = jnp.arange(length, dtype=jnp.int32)

  decoder = ProtonPottsARDecode(
    layers=model.mpnn.decoder.layers,
    w_s_embed=model.mpnn.w_s_embed,
    w_out=model.mpnn.w_out,
  )
  omit_mask = compile_omit_mask(length, omit_aa_per_position={1: "H"})
  assert omit_mask is not None
  bias = jnp.asarray(np.where(omit_mask, -np.inf, 0.0), dtype=jnp.float32)

  base_res = decoder(
    h_v,
    h_e,
    e_idx,
    present,
    pad_valid,
    s_true,
    designed,
    temperature,
    jnp.zeros((length, vocab), dtype=jnp.float32),
    uniforms,
    decoding_order=order,
  )
  omit_res = decoder(
    h_v,
    h_e,
    e_idx,
    present,
    pad_valid,
    s_true,
    designed,
    temperature,
    bias,
    uniforms,
    decoding_order=order,
  )

  # Position 0 is decoded before position 1 -> identical probabilities (non-targeted unaffected).
  np.testing.assert_allclose(
    np.asarray(omit_res.probs_sample[0]),
    np.asarray(base_res.probs_sample[0]),
    atol=1e-6,
  )
  # Position 1 has -inf log_probs and exact 0.0 probs_sample on H/HIS-P/HIS-S/HIS-A.
  for tok in ("H", "HIS-P", "HIS-S", "HIS-A"):
    idx = token_index(tok)
    assert np.isneginf(float(omit_res.log_probs[1, idx]))
    assert float(omit_res.probs_sample[1, idx]) == 0.0
  # Planted control: baseline had strictly positive probability on H at position 1.
  assert float(base_res.probs_sample[1, token_index("H")]) > 0.0


def _protonpotts_sample(
  pdb: Path,
  model_path: Path,
  options: ProtonPottsOptions,
  *,
  omit_aa: tuple[str, ...] = (),
  omit_aa_per_position: dict[int, str] | None = None,
  seed: int = 11,
) -> dict[str, np.ndarray]:
  spec = SamplingSpecification(
    inputs=str(pdb),
    model_family="protonpottsmpnn",
    model_local_path=model_path,
    random_seed=seed,
    omit_aa=omit_aa,
    omit_aa_per_position=omit_aa_per_position,
    protonpotts=options,
  )
  return {k: np.asarray(v) for k, v in sample(spec)["structures"]["0"]["arrays"].items()}


def test_protonpotts_block_descent_omit_aa_per_position_and_planted_control(
  registered_drivers: None,
  toy_pdb: Path,
  protonpotts_model_path: Path,
) -> None:
  del registered_drivers
  # Pin residue 1 (index 0) explicitly as HIS-P so indices 1..5 are designable.
  opts = ProtonPottsOptions(
    binder_chain="A",
    center_types=(),
    explicit_centers=((1, "HIS-P"),),
    infill_scope="chain",
    block_size=2,
    samples_per_site=4,
    block_max_rounds=3,
    temperature=0.2,
  )
  target_pos = 2
  baseline = _protonpotts_sample(toy_pdb, protonpotts_model_path, opts)["sequence"]
  dom_tok = int(np.bincount(baseline[:, target_pos]).argmax())
  dom_letter = canonical_letter(dom_tok)

  omitted_dom = _protonpotts_sample(
    toy_pdb,
    protonpotts_model_path,
    opts,
    omit_aa_per_position={target_pos: dom_letter},
  )["sequence"]
  for tok in omitted_dom[:, target_pos].tolist():
    assert canonical_letter(int(tok)) != dom_letter
  assert not np.array_equal(omitted_dom[:, target_pos], baseline[:, target_pos])

  # Omit 19 of 20 standard AAs at target_pos -> forces W there while other positions vary.
  w_idx = token_index("W")
  forced_w = _protonpotts_sample(
    toy_pdb,
    protonpotts_model_path,
    opts,
    omit_aa_per_position={target_pos: _omit_all_except("W")},
  )["sequence"]
  assert set(forced_w[:, target_pos].tolist()) == {w_idx}
  assert set(forced_w[:, 0].tolist()) == {token_index("HIS-P")}  # pinned centre untouched
  other_designable = forced_w[:, [1, 3, 4, 5]]
  assert set(other_designable.reshape(-1).tolist()) != {w_idx}

  # Omit H at target_pos -> none of H / HIS-P / HIS-S / HIS-A sampled there; global omit_aa union works.
  c_idx = token_index("C")
  his_set = {token_index(t) for t in ("H", "HIS-P", "HIS-S", "HIS-A")}
  unioned = _protonpotts_sample(
    toy_pdb,
    protonpotts_model_path,
    opts,
    omit_aa=("C",),
    omit_aa_per_position={target_pos: "H"},
  )["sequence"]
  assert c_idx not in set(unioned[:, 1:].reshape(-1).tolist())
  assert his_set.isdisjoint(set(unioned[:, target_pos].tolist()))


@pytest.mark.parametrize(
  "method_overrides",
  [
    {"design_method": "mpnn_sample", "samples_per_site": 3},
    {
      "design_method": "greedy_energy_block",
      "center_types": (),
      "explicit_centers": (),
      "infill_scope": "chain",
      "block_size": 1,
      "samples_per_site": 2,
      "cv_max": 4,
      "temperature": 0.0,
    },
    {
      "design_method": "gibbs",
      "samples_per_site": 2,
      "temperature": 0.3,
    },
    {
      "design_method": "converged_mcmc",
      "center_types": (),
      "explicit_centers": ((1, "HIS-P"),),
      "infill_scope": "chain",
      "samples_per_site": 2,
      "cv_patience": 2,
      "cv_max": 4,
      "temperature": 0.2,
    },
  ],
)
def test_protonpotts_other_methods_honour_omit_aa_per_position(
  registered_drivers: None,
  toy_pdb: Path,
  protonpotts_model_path: Path,
  method_overrides: dict[str, Any],
) -> None:
  del registered_drivers
  target_pos = 2  # native is ASP -> exercises moving off an omitted native residue too
  w_idx = token_index("W")
  opts = ProtonPottsOptions(binder_chain="A", **method_overrides)

  baseline = _protonpotts_sample(toy_pdb, protonpotts_model_path, opts)["sequence"]
  forced = _protonpotts_sample(
    toy_pdb,
    protonpotts_model_path,
    opts,
    omit_aa_per_position={target_pos: _omit_all_except("W")},
  )["sequence"]
  assert set(forced[:, target_pos].tolist()) == {w_idx}
  # Planted control: baseline wasn't trivially all W at target_pos.
  assert set(baseline[:, target_pos].tolist()) != {w_idx}
  other_cols = np.delete(forced, target_pos, axis=1)
  assert set(other_cols.reshape(-1).tolist()) != {w_idx}


@pytest.mark.parametrize("method", ["block_descent", "mpnn_sample", "gibbs"])
@pytest.mark.parametrize(
  ("omit_aa", "omit_per_pos", "match"),
  [
    ((), {-1: "C"}, "outside 0..5"),
    ((), {len(_RESIDUES): "C"}, "outside 0..5"),
    ((), {len(_RESIDUES): ""}, "outside 0..5"),
    ((), {0: "Z"}, "MPNN alphabet"),
    ((), {0: "c"}, "MPNN alphabet"),
    ((), {0: _ALL_20}, "no valid"),
    (("W",), {0: _omit_all_except("W")}, "no valid"),
  ],
)
def test_protonpotts_direct_spec_refuses_invalid_omit_aa_per_position(
  registered_drivers: None,
  toy_pdb: Path,
  protonpotts_model_path: Path,
  method: str,
  omit_aa: tuple[str, ...],
  omit_per_pos: dict[int, str],
  match: str,
) -> None:
  del registered_drivers
  opts = ProtonPottsOptions(
    binder_chain="A",
    design_method=method,
    center_types=(),
    explicit_centers=((1, "HIS-P"),),
    infill_scope="chain",
    block_size=2,
    samples_per_site=1,
  )
  with pytest.raises(ValueError, match=match):
    _protonpotts_sample(
      toy_pdb,
      protonpotts_model_path,
      opts,
      omit_aa=omit_aa,
      omit_aa_per_position=omit_per_pos,
    )


def test_protonpotts_auto_center_types_relocates_away_from_omitted_centre_aa(
  registered_drivers: None,
  toy_pdb: Path,
  protonpotts_model_path: Path,
) -> None:
  """Automatic ``center_types`` placement must respect ``omit_aa`` / ``omit_aa_per_position``."""
  del registered_drivers
  his_set = {token_index(t) for t in ("H", "HIS-P", "HIS-S", "HIS-A")}
  opts = ProtonPottsOptions(
    binder_chain="A",
    center_types=("HIS-P",),
    explicit_centers=(),
    infill_scope="chain",
    block_size=2,
    samples_per_site=2,
    block_max_rounds=2,
    temperature=0.0,
  )
  baseline = _protonpotts_sample(toy_pdb, protonpotts_model_path, opts)
  chosen_centre = int(baseline["center_positions"][0, 0])
  # Planted control: baseline places HIS-P at chosen_centre.
  assert set(baseline["sequence"][:, chosen_centre].tolist()) == {token_index("HIS-P")}

  # Omitting "H" at chosen_centre forces automatic placement off chosen_centre and bans H/HIS-* there.
  relocated = _protonpotts_sample(
    toy_pdb,
    protonpotts_model_path,
    opts,
    omit_aa_per_position={chosen_centre: "H"},
  )
  new_centre = int(relocated["center_positions"][0, 0])
  assert new_centre != chosen_centre
  assert set(relocated["sequence"][:, new_centre].tolist()) == {token_index("HIS-P")}
  assert his_set.isdisjoint(set(relocated["sequence"][:, chosen_centre].tolist()))

  # Unit check: global omit_aa=("H",) leaves no eligible HIS-P centre -> plan_from_center_types returns None.
  length = 4
  field = np.zeros((length, PROTONPOTTS_V6.size), dtype=np.float32)
  e_idx = np.broadcast_to(np.arange(length, dtype=np.int32)[None, :], (length, length))
  binder = np.ones((length,), dtype=bool)
  res_id = np.arange(1, length + 1, dtype=np.int32)
  omit_h = compile_omit_mask(length, omit_aa=("H",))
  assert (
    plan_from_center_types(
      field,
      e_idx,
      binder,
      res_id,
      ("HIS-P",),
      {"HIS-P": ("HIS-S",)},
      infill_scope="chain",
      neighbour_k=0,
      max_mutations=0,
      omit_mask=omit_h,
    )
    is None
  )


def test_protonpotts_compile_omit_mask_refuses_bool_float_key_and_non_string_value() -> None:
  with pytest.raises(ValueError, match="integer"):
    compile_omit_mask(4, omit_aa_per_position={True: "C"})
  with pytest.raises(ValueError, match="integer"):
    compile_omit_mask(4, omit_aa_per_position={1.5: "C"})
  with pytest.raises(ValueError, match="string of amino acid letters"):
    compile_omit_mask(4, omit_aa_per_position={0: 123})


# =============================================================================================
# 4. Campaign manifest -> SamplingSpecification -> sample() end-to-end round-trip
# =============================================================================================


def test_campaign_manifest_roundtrip_applies_omit_aa_per_position_for_both_families(
  registered_drivers: None,
  toy_pdb: Path,
  potts_model_path: Path,
  protonpotts_model_path: Path,
  tmp_path: Path,
) -> None:
  del registered_drivers
  target_pos = 2
  w_idx_potts = MPNN_ALPHABET.index("W")
  w_idx_proton = token_index("W")
  keep_w_all = _omit_all_except("W")

  base = SamplingSpecification(inputs=[str(toy_pdb)], max_length=len(_RESIDUES))
  rows = plan_campaign_manifest(
    base_spec=base,
    campaign_id="omit-3819",
    designs_per_library_type=1,
    samples_chunk_size=1,
    output_root=str(tmp_path / "campaign"),
    git_sha="0" * 40,
    git_provenance_source="explicit",
    backends=["pottsmpnn", "protonpottsmpnn"],
    omit_aa_per_position={target_pos: keep_w_all + "X"},
  )
  by_family = {row["sampling_spec"]["model_family"]: row["sampling_spec"] for row in rows}
  assert set(by_family) == {"pottsmpnn", "protonpottsmpnn"}

  # PottsMPNN campaign row -> sample() honours omit_aa_per_position.
  potts_spec = replace(
    SamplingSpecification(**by_family["pottsmpnn"]),
    model_local_path=potts_model_path,
    output_path=None,
    output_h5_path=None,
    output_zarr_path=None,
    num_samples=2,
    sample_count=2,
    samples_chunk_size=2,
    potts_mpnn=PottsMPNNOptions(optimization_mode="potts", optimization_temperature=0.0),
  )
  potts_seq = np.asarray(sample(potts_spec)["structures"]["0"]["arrays"]["refined_sequence"])
  assert set(potts_seq[:, target_pos].tolist()) == {w_idx_potts}

  # ProtonPotts campaign row -> sample() honours omit_aa_per_position.
  proton_spec = replace(
    SamplingSpecification(**by_family["protonpottsmpnn"]),
    model_local_path=protonpotts_model_path,
    output_path=None,
    output_h5_path=None,
    output_zarr_path=None,
    num_samples=1,
    # The row holds the temperature it was planned with, so a new one is stated in both places.
    temperature=0.0,
    protonpotts=ProtonPottsOptions(
      binder_chain="A",
      center_types=(),
      explicit_centers=((1, "HIS-P"),),
      infill_scope="chain",
      block_size=2,
      samples_per_site=2,
      block_max_rounds=2,
      temperature=0.0,
    ),
  )
  proton_seq = np.asarray(sample(proton_spec)["structures"]["0"]["arrays"]["sequence"])
  assert set(proton_seq[:, target_pos].tolist()) == {w_idx_proton}


def test_the_protonpotts_block_temperature_changes_the_design(
  registered_drivers: None,
  toy_pdb: Path,
  protonpotts_model_path: Path,
) -> None:
  """Why a ``temperature`` the sampler would not use is refused: the number it uses matters."""
  del registered_drivers

  def designs(temperature: float) -> np.ndarray:
    spec = SamplingSpecification(
      inputs=[str(toy_pdb)],
      max_length=len(_RESIDUES),
      model_family="protonpottsmpnn",
      model_local_path=protonpotts_model_path,
      num_samples=1,
      protonpotts=ProtonPottsOptions(
        binder_chain="A",
        center_types=(),
        explicit_centers=((1, "HIS-P"),),
        infill_scope="chain",
        block_size=2,
        samples_per_site=8,
        block_max_rounds=2,
        temperature=temperature,
      ),
    )
    return np.asarray(sample(spec)["structures"]["0"]["arrays"]["sequence"])

  cold, hot = designs(0.05), designs(100.0)
  assert cold.size > 0
  assert cold.shape == hot.shape
  assert not np.array_equal(cold, hot)


def test_following_the_advice_for_an_old_protonpotts_specification_keeps_its_result(
  registered_drivers: None,
  toy_pdb: Path,
  protonpotts_model_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Earlier versions stored ``[0.1]`` for an unset temperature and ran at the block's value."""
  del registered_drivers
  common = {
    "inputs": [str(toy_pdb)],
    "max_length": len(_RESIDUES),
    "model_family": "protonpottsmpnn",
    "model_local_path": protonpotts_model_path,
    "num_samples": 1,
    "protonpotts": ProtonPottsOptions(
      binder_chain="A",
      center_types=(),
      explicit_centers=((1, "HIS-P"),),
      infill_scope="chain",
      block_size=2,
      samples_per_site=8,
      block_max_rounds=2,
    ),
  }

  def designs(**extra: object) -> np.ndarray:
    arrays = sample(SamplingSpecification(**{**common, **extra}))["structures"]["0"]["arrays"]
    return np.asarray(arrays["sequence"])

  with pytest.raises(ValueError, match="Remove the temperature key, or plan the campaign again"):
    designs(temperature=0.1)
  followed = designs()
  # What the old specification gave before it was refused.
  with monkeypatch.context() as patch:
    patch.setattr(family_runner, "refuse_unhonoured_options", lambda *_args: None)
    before = designs(temperature=0.1)
  assert_same(followed, before, "sequence")
  hot = designs(protonpotts=replace(common["protonpotts"], temperature=50.0))
  assert_differs(hot, followed, "sequence")
