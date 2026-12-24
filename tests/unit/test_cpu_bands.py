"""A frame drawn in bands over the CPU's cores is the frame drawn in one launch."""

from __future__ import annotations

import numpy as np
import pytest

import raywarp as rw
from raywarp._base import threads
from raywarp.core.post.display import bloom
from raywarp.core.post.sensor import effects
from tests.unit.test_wavefront import _rich_scene


def test_bands_draw_the_frame_of_one_launch(monkeypatch: pytest.MonkeyPatch) -> None:
  """The pixels, bloom and the lens effects on 4 cores and in one launch."""
  gpu = rw.upload(_rich_scene(), device="cpu")
  settings = rw.RenderSettings(
    performance=rw.settings.Performance(traversal="software"),
    gi=rw.settings.GI(enabled=False),
    sensor=rw.settings.Sensor(vignette=(-0.2, 0.0, 0.0)),
    post=rw.settings.Post(bloom_strength=0.2),
    outputs=rw.Outputs.of("rgb", "depth"),
  )
  monkeypatch.setattr(effects, "_SENSOR_BAND", 256)
  monkeypatch.setattr(bloom, "_BLOOM_ROW_BAND", 4)

  def frame(cores: int) -> tuple[np.ndarray, np.ndarray]:
    """(rgb, depth) with that many cores (0: one launch)."""
    monkeypatch.setattr(threads, "process_cores", lambda: cores)
    with rw.Renderer(gpu, nworld=1, resolution=(64, 64), settings=settings) as r:
      out = r.render()
      assert out.rgb is not None and out.depth is not None
      return out.rgb.numpy().copy(), out.depth.numpy().copy()

  (rgb, depth), (rgb_one, depth_one) = frame(4), frame(0)
  assert depth_one.max() > 0.0
  np.testing.assert_array_equal(depth, depth_one)
  np.testing.assert_array_equal(rgb, rgb_one)
