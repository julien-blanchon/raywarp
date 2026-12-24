"""The Newton binding's tables: world order when parts are joined, and no hidden retained copies."""

import numpy as np
import pytest

from raywarp.integrations.newton.binding import BindingTables, NewtonBinding


def _tables(rows: int, count: int = 3) -> BindingTables:
  local = np.zeros((rows, count, 7), dtype=np.float32)
  local[:, :, 6] = 1
  return BindingTables(
    body=np.full((rows, count), -1, np.int32),
    local=local,
    world=np.full((rows, count), -1, np.int32),
    shape=np.full((rows, count), -1, np.int32),
  )


def _owned_bytes(array: np.ndarray) -> int:
  while isinstance(array.base, np.ndarray):
    array = array.base
  return array.nbytes


def test_a_binding_retains_only_the_rows_it_uses() -> None:
  """World 0's row and the moving columns are own compact copies, not views that keep the source
  tables of every world alive."""
  source = _tables(64, 32)
  source.body[:, 1] = 7
  binding = NewtonBinding(tables=source, nsource=64, device="cpu", shape_transform=None)
  for kept, shape in ((binding._row0, (1, 32)), (binding._rows, (64, 1))):
    for array in (kept.body, kept.local, kept.world, kept.shape):
      assert array.shape[:2] == shape
      assert _owned_bytes(array) == array.nbytes
  np.testing.assert_array_equal(binding._rows.body, 7)


def test_concat_and_merged_preserve_world_order_and_independence() -> None:
  shared, worlds = _tables(1, 1), _tables(3, 2)
  shared.body[:] = 10
  worlds.body[:] = [[20, 21], [30, 31], [40, 41]]
  worlds.local[:, :, 0] = [[2, 3], [4, 5], [6, 7]]
  combined = BindingTables.concat((shared, worlds, _tables(1, 0)))
  merged = combined.merged()
  np.testing.assert_array_equal(combined.body, [[10, 20, 21], [10, 30, 31], [10, 40, 41]])
  np.testing.assert_array_equal(merged.body, [[10, 20, 21, 10, 30, 31, 10, 40, 41]])
  shared.body[:] = 99
  worlds.local[:] = 99
  assert combined.body[0, 0] == 10 and combined.local[0, 1, 0] == 2


@pytest.mark.parametrize("rows", [(2, 4), (2, 3), (0, 3)])
def test_concat_rejects_other_world_counts(rows: tuple[int, int]) -> None:
  with pytest.raises(ValueError, match="rows"):
    BindingTables.concat([_tables(n) for n in rows])
