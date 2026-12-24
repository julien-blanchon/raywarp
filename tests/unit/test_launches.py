"""Recorded launches follow every argument."""

from typing import Final

import numpy as np
import pytest
import warp as wp

from raywarp.core.pipeline.platform.launches import CachedLaunch

_DEVICES: Final = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]


@wp.struct
class _Offset:
  value: float


@wp.kernel(module="unique", enable_backward=False)
def _affine(
  # In:
  x: wp.array[float],
  scale: float,
  offset: _Offset,
  # Out:
  y_out: wp.array[float],
):
  """y = scale x + offset."""
  i = wp.tid()
  y_out[i] = scale * x[i] + offset.value


@pytest.mark.parametrize("device", _DEVICES)
def test_cached_launch_follows_every_argument(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
  """Equal arguments replay; each change records anew and shows in the output."""
  with wp.ScopedDevice(device):
    x, y = wp.array([1.0, 2.0], dtype=float), wp.zeros(2, dtype=float)
    offset = _Offset()
    offset.value = 0.5
    calls = []
    launch = wp.launch

    def counted(*args: object, **kwargs: object) -> object:
      calls.append(1)
      return launch(*args, **kwargs)  # pyrefly: ignore[no-matching-overload]  # forwards any call

    monkeypatch.setattr(wp, "launch", counted)
    site = CachedLaunch()

    def run(scale: float, x: wp.array, offset: _Offset, y: wp.array) -> np.ndarray:
      site.launch(_affine, (2,), inputs=[x, scale, offset], outputs=[y], device=device)
      return y.numpy()

    np.testing.assert_allclose(run(2.0, x, offset, y), [2.5, 4.5])
    x.assign([3.0, 4.0])  # contents change in place: the same array, replayed
    np.testing.assert_allclose(run(2.0, x, offset, y), [6.5, 8.5])
    assert len(calls) == 1
    swapped = wp.array([10.0, 20.0], dtype=float)  # a swapped array
    np.testing.assert_allclose(run(2.0, swapped, offset, y), [20.5, 40.5])
    assert len(calls) == 2
    offset.value = -1.0  # the struct edited in place
    np.testing.assert_allclose(run(2.0, swapped, offset, y), [19.0, 39.0])
    assert len(calls) == 3
    np.testing.assert_allclose(run(3.0, swapped, offset, y), [29.0, 59.0])  # a changed scalar
    assert len(calls) == 4
    other = wp.zeros(2, dtype=float)  # a swapped output
    np.testing.assert_allclose(run(3.0, swapped, offset, other), [29.0, 59.0])
    assert len(calls) == 5
    np.testing.assert_allclose(run(3.0, swapped, offset, other), [29.0, 59.0])
    assert len(calls) == 5  # unchanged again: replayed
