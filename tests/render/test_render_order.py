"""The order in which threads take the pixels of cameras of different sizes (`thread_pixel`)."""

from __future__ import annotations

import pytest
import warp as wp

from raywarp.core.trace.rays import camera

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _pixels(
  # In:
  width: int,
  height: int,
  # Out:
  out: wp.array1d[wp.vec2i],
):
  """(px, py) of every thread index of one camera image."""
  t = wp.tid()
  out[t] = camera.thread_pixel(t, width, height)


@pytest.mark.parametrize(("width", "height"), [(16, 8), (37, 21)])
def test_every_pixel_has_one_thread_and_a_warp_is_a_tile(width: int, height: int) -> None:
  out = wp.empty(width * height, dtype=wp.vec2i, device="cpu")
  wp.launch(_pixels, dim=width * height, inputs=[width, height], outputs=[out], device="cpu")
  p = out.numpy()
  assert sorted((p[:, 1] * width + p[:, 0]).tolist()) == list(range(width * height))
  rows = camera.TILE_ROWS
  assert set(map(tuple, p[:32].tolist())) == {(x, y) for x in range(32 // rows) for y in range(rows)}
