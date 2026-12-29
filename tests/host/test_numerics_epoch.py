"""Results for reordered states and for alternate atom locations both invalidate earlier stamps."""

from __future__ import annotations

import importlib.util

import pytest

from aminx.host.campaign import SAMPLING_NUMERICS_EPOCH


def test_the_joined_changes_share_a_new_numerics_epoch() -> None:
  if importlib.util.find_spec("aminx.io.altloc") is None:
    pytest.skip("alternate-location reading is not in this tree; the epoch moves when it is joined")
  # Rows with a non-identity state_position_map change too, so 5 must not come back in a merge.
  assert SAMPLING_NUMERICS_EPOCH >= 6
