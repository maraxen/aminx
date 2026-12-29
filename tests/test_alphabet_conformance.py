"""Conformance: aminx's alphabets, permutations, and crossings are backed by ``alphex``.

Debts #4187 + #2145: ``alphex`` is a runtime dependency of ``aminx``; every AF-vs-MPNN
alphabet string, permutation table, and crossing in ``src/`` derives from ``alphex.known``,
``alphex.perm``, ``alphex.convert``, and ``alphex.reindex`` rather than hand-typed arrays.

If a test here fails, do NOT edit it to match. One of the two sides is wrong, and which one is
the finding.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alphex import (
  Policy,
  RelationKind,
  SpecialKind,
  convert,
  known,
  perm,
  reindex,
  relation,
)


def test_aa_convert_declares_both_base_orderings() -> None:
  from aminx.utils.aa_convert import AF_ALPHABET, MPNN_ALPHABET

  assert MPNN_ALPHABET[:20] == known.MPNN_X_21.symbols
  assert MPNN_ALPHABET[20] == "X"
  assert AF_ALPHABET[:20] == known.AF_X_21.symbols
  assert AF_ALPHABET[20] == "X"
  assert known.MPNN_X_21.specials[SpecialKind.UNKNOWN] == 20
  assert known.AF_X_21.specials[SpecialKind.UNKNOWN] == 20


def test_the_two_orderings_are_not_interchangeable() -> None:
  """17 of 20 positions differ. This is the premise of the whole census."""
  from aminx.utils.aa_convert import AF_ALPHABET, MPNN_ALPHABET

  differ = [i for i in range(20) if MPNN_ALPHABET[i] != AF_ALPHABET[i]]
  assert len(differ) == 17

  rel = relation(known.AF_X_21, known.MPNN_X_21)
  assert rel.kind is RelationKind.PERMUTATION
  assert not rel.lossy
  assert len(rel.moved) == 17
  assert set(known.AF_20.symbols) - rel.moved == {"A", "S", "T"}


def test_potts_alphabet_matches_the_mpnn_declaration() -> None:
  from aminx.potts.model import POTTS_ALPHABET, POTTS_TO_MPNN_ALPHABET_MAP

  assert POTTS_ALPHABET[:20] == known.MPNN_X_21.symbols
  assert POTTS_ALPHABET[20] == "X"
  expected_ident = perm(known.MPNN_X_21, known.MPNN_X_21, policy=Policy.RAISE, dtype=np.int32)
  np.testing.assert_array_equal(np.asarray(POTTS_TO_MPNN_ALPHABET_MAP), expected_ident)


def test_aa_convert_crossings_match_alphex() -> None:
  """``aa_convert`` permutations, converters, and ``training_labels`` match ``alphex``."""
  from aminx.utils.aa_convert import (
    _AF_TO_MPNN_PERM,
    _MPNN_TO_AF_PERM,
    af_to_mpnn,
    mpnn_to_af,
    training_labels,
  )

  expected_af_to_mpnn = perm(known.AF_X_21, known.MPNN_X_21, policy=Policy.RAISE, dtype=np.int32)
  expected_mpnn_to_af = perm(known.MPNN_X_21, known.AF_X_21, policy=Policy.RAISE, dtype=np.int32)
  np.testing.assert_array_equal(np.asarray(_AF_TO_MPNN_PERM), expected_af_to_mpnn)
  np.testing.assert_array_equal(np.asarray(_MPNN_TO_AF_PERM), expected_mpnn_to_af)

  all_tokens = np.arange(21, dtype=np.int32)
  np.testing.assert_array_equal(
    np.asarray(af_to_mpnn(jnp.asarray(all_tokens))),
    convert(all_tokens, known.AF_X_21, known.MPNN_X_21, policy=Policy.RAISE),
  )
  np.testing.assert_array_equal(
    np.asarray(mpnn_to_af(jnp.asarray(all_tokens))),
    convert(all_tokens, known.MPNN_X_21, known.AF_X_21, policy=Policy.RAISE),
  )

  padded_af = jnp.array([-1, 0, 12, 20, -99], dtype=jnp.int32)
  labels = np.asarray(training_labels(padded_af))
  assert labels[0] == -1
  assert labels[4] == -99
  np.testing.assert_array_equal(
    labels[1:4],
    convert(
      np.array([0, 12, 20], dtype=np.int32), known.AF_X_21, known.MPNN_X_21, policy=Policy.RAISE
    ),
  )


def test_fampnn_constants_and_crossings_match_alphex() -> None:
  """FAMPNN alphabets, permutation tables, and bias reindexing match ``alphex``."""
  from aminx.families.fampnn.constants import (
    AMINX_ALPHABET,
    AMINX_TO_FAMPNN_ARR,
    AMINX_TO_FAMPNN_PERM,
    FAMPNN_ALPHABET,
    FAMPNN_TO_AMINX_ARR,
    FAMPNN_TO_AMINX_PERM,
  )
  from aminx.families.fampnn.driver import _parse_bias_aminx_to_fampnn
  from aminx.families.fampnn.pdb import _X

  assert FAMPNN_ALPHABET[:20] == known.AF_X_21.symbols
  assert FAMPNN_ALPHABET[20] == "X"
  assert AMINX_ALPHABET[:20] == known.MPNN_X_21.symbols
  assert AMINX_ALPHABET[20] == "X"
  assert _X == known.AF_X_21.specials[SpecialKind.UNKNOWN]

  expected_amx_to_fam = perm(known.MPNN_X_21, known.AF_X_21, policy=Policy.RAISE, dtype=np.int32)
  expected_fam_to_amx = perm(known.AF_X_21, known.MPNN_X_21, policy=Policy.RAISE, dtype=np.int32)
  assert tuple(int(i) for i in expected_amx_to_fam) == AMINX_TO_FAMPNN_PERM
  assert tuple(int(i) for i in expected_fam_to_amx) == FAMPNN_TO_AMINX_PERM
  np.testing.assert_array_equal(np.asarray(AMINX_TO_FAMPNN_ARR), expected_amx_to_fam)
  np.testing.assert_array_equal(np.asarray(FAMPNN_TO_AMINX_ARR), expected_fam_to_amx)

  bias_mpnn = np.arange(42, dtype=np.float32).reshape(2, 21)
  bias_fampnn = _parse_bias_aminx_to_fampnn(bias_mpnn, num_l=2)
  assert bias_fampnn is not None
  expected_bias = reindex(bias_mpnn, known.MPNN_X_21, known.AF_X_21, policy=Policy.RAISE, axes=-1)
  np.testing.assert_array_equal(np.asarray(bias_fampnn), expected_bias)


def test_caliby_alphabets_and_potts_slicing_match_alphex() -> None:
  """Caliby 21-token alphabets, permutations, and ``slice_potts_params`` match ``alphex``."""
  from aminx.families.caliby.potts import (
    AMINX21_ALPHABET,
    AMINX21_TO_CALIBY21_IDXS,
    CALIBY21_ALPHABET,
    CALIBY21_TO_AMINX21_IDXS,
    slice_potts_params,
  )

  assert CALIBY21_ALPHABET[:20] == known.AF_X_21.symbols
  assert CALIBY21_ALPHABET[20] == "X"
  assert AMINX21_ALPHABET[:20] == known.MPNN_X_21.symbols
  assert AMINX21_ALPHABET[20] == "X"

  expected_amx_to_cal = perm(known.MPNN_X_21, known.AF_X_21, policy=Policy.RAISE, dtype=np.int32)
  expected_cal_to_amx = perm(known.AF_X_21, known.MPNN_X_21, policy=Policy.RAISE, dtype=np.int32)
  assert tuple(int(i) for i in expected_amx_to_cal) == AMINX21_TO_CALIBY21_IDXS
  assert tuple(int(i) for i in expected_cal_to_amx) == CALIBY21_TO_AMINX21_IDXS

  key = jax.random.PRNGKey(7)
  h_32 = jax.random.normal(key, (4, 32))
  j_32 = jax.random.normal(key, (4, 4, 32, 32))
  h_cal, j_cal = slice_potts_params(h_32, j_32, to_aminx_alphabet=False)
  h_amx, j_amx = slice_potts_params(h_32, j_32, to_aminx_alphabet=True)

  np.testing.assert_allclose(
    np.asarray(h_amx),
    reindex(np.asarray(h_cal), known.AF_X_21, known.MPNN_X_21, policy=Policy.RAISE, axes=-1),
    atol=1e-6,
  )
  np.testing.assert_allclose(
    np.asarray(j_amx),
    reindex(np.asarray(j_cal), known.AF_X_21, known.MPNN_X_21, policy=Policy.RAISE, axes=(-2, -1)),
    atol=1e-6,
  )


def test_eda_plugin_and_potts_mpnn_match_alphex() -> None:
  """``eda.plugin`` and ``potts_mpnn.alphabet`` declarations align with ``alphex``."""
  from aminx.eda.plugin import AF2_ALPHABET, AF2_TO_MPNN, MPNN_ALPHABET, MPNN_TO_AF2
  from aminx.families.potts_mpnn.alphabet import POTTS_MPNN

  assert MPNN_ALPHABET[:20] == known.MPNN_X_21.symbols
  assert MPNN_ALPHABET[20] == "X"
  assert AF2_ALPHABET[:20] == known.AF_X_21.symbols
  assert AF2_ALPHABET[20] == "X"
  np.testing.assert_array_equal(
    AF2_TO_MPNN,
    perm(known.AF_X_21, known.MPNN_X_21, policy=Policy.RAISE, dtype=np.int64),
  )
  np.testing.assert_array_equal(
    MPNN_TO_AF2,
    perm(known.MPNN_X_21, known.AF_X_21, policy=Policy.RAISE, dtype=np.int64),
  )

  assert "".join(POTTS_MPNN.standard_symbols) == known.MPNN_X_21.symbols
  assert "".join(POTTS_MPNN.symbols) == f"{known.MPNN_X_21.symbols}X"
  assert POTTS_MPNN.x_index == known.MPNN_X_21.specials[SpecialKind.UNKNOWN]


def test_aa_convert_duplicates_proxide_exactly() -> None:
  """``aa_convert`` and ``proxide.chem.conversion`` agree on alphabets and permutations."""
  from aminx.utils.aa_convert import AF_ALPHABET as AMINX_AF
  from aminx.utils.aa_convert import MPNN_ALPHABET as AMINX_MPNN
  from aminx.utils.aa_convert import _AF_TO_MPNN_PERM, _MPNN_TO_AF_PERM

  proxide_conversion = pytest.importorskip(
    "proxide.chem.conversion",
    reason="proxide not importable in this environment",
  )
  assert AMINX_MPNN == proxide_conversion.MPNN_ALPHABET
  assert AMINX_AF == proxide_conversion.AF_ALPHABET
  np.testing.assert_array_equal(
    np.asarray(_AF_TO_MPNN_PERM),
    np.asarray(proxide_conversion._AF_TO_MPNN_PERM),
  )
  np.testing.assert_array_equal(
    np.asarray(_MPNN_TO_AF_PERM),
    np.asarray(proxide_conversion._MPNN_TO_AF_PERM),
  )
