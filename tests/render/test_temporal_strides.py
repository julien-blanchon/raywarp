"""The temporal arrays of large images keep strides that fit the int32 of a Warp array
descriptor."""

from __future__ import annotations

import pytest
import warp as wp


@pytest.mark.parametrize("resolution", [512, 1024])
def test_production_temporal_allocations_export_safe_large_strides(monkeypatch: pytest.MonkeyPatch, resolution: int) -> None:
  """512 worlds of 4 cameras: every exported stride is exact and positive. Nothing is allocated."""
  from raywarp._base.dims import AnyDeviceArray
  from raywarp.core.post.temporal import history

  with wp.ScopedDevice("cpu"):
    owner = wp.zeros(1, dtype=wp.uint8, device="cpu")

    def zeros(shape: int | tuple[int, ...], dtype: type, *, device: wp.Device) -> AnyDeviceArray:
      """Record exactly the production shape/dtype in a real exported Warp descriptor."""
      return wp.array(ptr=owner.ptr, shape=shape, dtype=dtype, device=device)

    with monkeypatch.context() as patch:
      patch.setattr(wp, "zeros", zeros)
      temporal = history._temporal(None, status=True, shape=(512, 4, 4 * resolution**2), device=wp.get_device("cpu"))
    assert temporal.gz.shape == (512, 2, 4 * resolution**2)
    for array in (temporal.frame, temporal.count, temporal.gz, temporal.prev_camera):
      native = tuple(array.__ctype__().strides)[: array.ndim]
      assert native == array.strides
      assert all(0 < stride < 2**31 for stride in native)
    assert owner.capacity == 1
