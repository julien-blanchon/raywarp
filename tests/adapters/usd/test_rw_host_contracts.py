"""The conformance measure rejects invalid images; string tables index like lists."""

import math

import numpy as np
import pytest
from fixtures.conformance import Tolerance, ViewRender, measure

from raywarp.scene.model.table import StringTable


def _view(height: int = 2, width: int = 3, *, depth: float = 1.0, albedo: float = 0.0) -> ViewRender[int, int]:
  """A uniform view whose first pixel has the given depth and albedo."""
  view = np.ones((height, width), np.float32), np.zeros((height, width, 3), np.float32)
  view[0][:1, :1], view[1][:1, :1] = depth, albedo
  return view


@pytest.mark.parametrize(
  ("a", "b", "match"),
  [
    (_view(albedo=math.nan), _view(), "albedo must be finite"),
    (_view(), _view(albedo=math.inf), "albedo must be finite"),
    (_view(depth=math.nan), _view(depth=math.nan), "depth must be nonnegative"),
    (_view(depth=-1.0), _view(depth=-1.0), "depth must be nonnegative"),
    (_view(0, 3), _view(0, 3), "nonempty"),
    (_view(2, 1), _view(2, 3), "shapes must match"),  # they would broadcast
    ((_view(2, 3)[0], _view(3, 2)[1]), _view(), "albedo"),
  ],
)
def test_measure_rejects_images_that_would_pass_by_accident(a, b, match) -> None:
  with pytest.raises(ValueError, match=match):
    measure(a, b)


def test_measure_reports_the_differences() -> None:
  miss, inf = (np.zeros((2, 3), np.float32), _view()[1] * math.nan), _view()[1] * math.nan
  result = measure(miss, (np.full((2, 3), math.inf, np.float32), inf))  # both misses; no albedo there
  assert (result.coverage, result.depth, result.albedo) == (1.0, 0.0, 0.0) and not result.failures
  result = measure(_view(), (np.full((2, 3), 1.25, np.float32), np.full((2, 3, 3), 0.5, np.float32)))
  assert (result.coverage, result.depth, result.albedo) == (1.0, 0.25, 0.5) and len(result.failures) == 2
  for bad in ({"coverage": 1.01}, {"coverage": math.nan}, {"depth": -1.0}, {"albedo": math.inf}):
    with pytest.raises(ValueError, match=next(iter(bad))):
      Tolerance(**bad)


@pytest.mark.parametrize("strings", [[], [""], ["alpha", "", "bé"]])
def test_string_table_indexes_like_a_list(strings: list[str]) -> None:
  table = StringTable.from_list(strings)
  for index in range(-len(strings), len(strings)):
    assert table[index] == strings[index]
  for index in (-len(strings) - 1, len(strings)):
    with pytest.raises(IndexError):
      table[index]
