"""Property tests of the scene boundary checks (skipped without hypothesis)."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("hypothesis")

from hypothesis import given
from hypothesis import strategies as st

from raywarp.scene.model import checks


@given(value=st.floats(allow_nan=True, allow_infinity=True), low=st.floats(-10.0, 10.0), span=st.floats(0.0, 10.0))
def test_in_range_accepts_exactly_finite_values_in_range(value, low, span):
  """`checks.in_range` accepts a value iff it is finite and in [low, low + span]."""
  high = low + span
  if math.isfinite(value) and low <= value <= high:
    assert checks.in_range("v", value, "test", low=low, high=high) == value
  else:
    with pytest.raises(ValueError, match="must be in"):
      checks.in_range("v", value, "test", low=low, high=high)
