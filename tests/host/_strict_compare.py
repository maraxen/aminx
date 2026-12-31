"""Array comparisons that fail on a missing key, a wrong shape, an empty array or NaN."""

from __future__ import annotations

from typing import Any

import numpy as np


def _checked(value: Any, name: str, nonfinite_allowed: bool) -> np.ndarray:  # noqa: ANN401
  array = np.asarray(value)
  assert array.size > 0, f"{name}: empty array"
  if array.dtype.kind in "fc" and not nonfinite_allowed:
    assert np.isfinite(array).all(), f"{name}: NaN or infinity"
  return array


def assert_same(
  got: Any,  # noqa: ANN401
  want: Any,  # noqa: ANN401
  name: str = "array",
  *,
  atol: float = 0.0,
  nonfinite_allowed: bool = False,
) -> None:
  """Equal shapes and values. ``nonfinite_allowed`` also requires them at the same places."""
  left = _checked(got, name, nonfinite_allowed)
  right = _checked(want, name, nonfinite_allowed)
  assert left.shape == right.shape, f"{name}: shape {left.shape} != {right.shape}"
  if left.dtype.kind not in "fc":
    np.testing.assert_array_equal(left, right, err_msg=name)
    return
  finite = np.isfinite(right)
  assert finite.any(), f"{name}: no finite value"
  np.testing.assert_array_equal(left[~finite], right[~finite], err_msg=name)
  np.testing.assert_array_equal(np.isfinite(left), finite, err_msg=name)
  np.testing.assert_allclose(left[finite], right[finite], rtol=0, atol=atol, err_msg=name)


def assert_differs(got: Any, other: Any, name: str = "array") -> None:  # noqa: ANN401
  """Two well-formed arrays of one shape whose values differ somewhere."""
  left = _checked(got, name, False)
  right = _checked(other, name, False)
  assert left.shape == right.shape, f"{name}: shape {left.shape} != {right.shape}"
  assert not np.array_equal(left, right), f"{name}: the two are equal"
