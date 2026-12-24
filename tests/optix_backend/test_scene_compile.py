"""`performance.scene_compile`: programs compiled for one scene render what the shared ones do."""

from __future__ import annotations

from typing import Final

import numpy as np
import pytest
import warp as wp
from conftest import optix_build

import raywarp as rw
from raywarp.core.pipeline.platform.device import device_caps
from raywarp.core.trace.optix_backend import OptixBackend

pytestmark = pytest.mark.skipif(
  not wp.is_cuda_available() or OptixBackend.device_reason(device_caps("cuda:0")) is not None, reason="needs OptiX"
)

_XML: Final = """
  <mujoco>
    <asset>
      <material name="floor" rgba="0.6 0.6 0.6 1" roughness="{roughness}"/>
      <material name="pane" rgba="0.3 0.6 0.9 {alpha}"/>
    </asset>
    <worldbody>
      <light pos="0 0 3" dir="0 0 -1"/>
      <light type="directional" dir="0.3 0.2 -1"/>
      <geom type="plane" size="3 3 0.1" material="floor"/>
      <geom type="sphere" pos="0 0 0.4" size="0.3" rgba="0.8 0.2 0.1 1"/>
      <geom type="box" pos="0.5 -0.6 0.4" size="0.3 0.02 0.3" material="pane"/>
      <camera name="cam" pos="0 -2.5 1.2" xyaxes="1 0 0 0 0.45 0.9"/>
    </worldbody>
  </mujoco>
"""


@pytest.mark.parametrize(("roughness", "alpha"), [(1.0, 1.0), (0.1, 1.0), (0.1, 0.4)], ids=["plain", "reflections", "glass"])
def test_the_image_is_the_same(scene, roughness: float, alpha: float) -> None:
  """Two worlds, and a frame after a switch, which compiles again."""
  images = []
  for scene_compile in (False, True):
    performance = rw.settings.Performance(traversal="optix", scene_compile=scene_compile)
    s = scene(_XML.format(roughness=roughness, alpha=alpha), nworld=2, cam_res=(64, 48), performance=performance)
    first = s.render().out.rgb.numpy()
    assert optix_build(s.r) is not None
    s.r.update_settings(**{"shadows.enabled": False})
    images.append((first, s.render().out.rgb.numpy()))
  for shared, own in zip(*images, strict=True):
    np.testing.assert_array_equal(shared, own)
  assert not np.array_equal(*images[1])
