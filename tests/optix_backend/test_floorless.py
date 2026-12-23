"""Scenes of moving parts alone (no floor, no static geometry): OptiX traces their per-world tree
and nothing else. The rich program's shadow rays ended in an illegal memory access there, which
broke the CUDA context."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.trace.optix import api

pytestmark = pytest.mark.skipif(
  not wp.is_cuda_available() or api.unavailable_reason() is not None, reason="needs CUDA and the driver's OptiX"
)

_FREE = '<body pos="0 0 0.5"><freejoint/><geom type="{}" size="{}" rgba="0.2 0.7 0.3 1"/></body>'
_PARTS = {
  "box": _FREE.format("box", "0.3 0.3 0.05"),
  "sphere": _FREE.format("sphere", "0.3"),
  "ellipsoid": _FREE.format("ellipsoid", "0.3 0.2 0.1"),
  "cloth": """
    <flexcomp name="cloth" type="grid" count="5 5 1" spacing="0.15 0.15 0.15" pos="0 0 0.5" radius="0.02" dim="2"
      rgba="0.2 0.7 0.3 1"/>""",
  "robot": """
    <body pos="0 0 0.2"><freejoint/>
      <geom type="cylinder" size="0.15 0.05"/>
      <body pos="0 0 0.1"><joint axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.2 0 0.4" size="0.05"/>
        <body pos="0.2 0 0.4"><joint axis="0 1 0"/>
          <geom type="mesh" mesh="link"/>
          <geom type="sphere" size="0.07" pos="-0.4 0 0.1"/>
        </body>
      </body>
    </body>""",
}
_XML = """
  <mujoco>
    <asset><mesh name="link" vertex="0 -.05 0  0 .05 0  -.4 -.05 .05  -.4 .05 .05  0 0 .1  -.4 0 .15"/></asset>
    <worldbody>
      <light type="directional" dir="0.2 0.3 -1"/>
      {}
      <camera name="cam" pos="0 -1.1 1.6" xyaxes="1 0 0 0 0.7 0.7" fovy="45"/>
    </worldbody>
  </mujoco>
"""


def _assert_as_on_software(scene, parts: str, nworld: int, res: int, **settings: object) -> None:
  """OptiX renders the segmentation and the colors of the software traversal."""
  images = {}
  for traversal in ("optix", "software"):
    s = scene(
      _XML.format(_PARTS[parts]),
      nworld=nworld,
      cam_res=(res, res),
      outputs=rw.Outputs.of("rgb", "seg"),
      **settings,
      **{"performance.traversal": traversal},
    ).render()
    images[traversal] = s.seg().copy(), s.rgb().astype(np.float64)
    s.r.close()
  (seg, rgb), (software_seg, software_rgb) = images["optix"], images["software"]
  assert (software_seg >= 0).mean() > 0.05
  assert (seg != software_seg).mean() < 0.01
  assert np.abs(rgb - software_rgb).mean() < 1.0


@pytest.mark.parametrize("preset", ["fast", "balanced", "quality"])
@pytest.mark.parametrize("parts", list(_PARTS))
def test_moving_parts_without_a_floor_render_as_on_software(scene, parts: str, preset: str) -> None:
  _assert_as_on_software(scene, parts, 2, 64, **getattr(rw, preset.upper()))


def test_floorless_robot_in_64_worlds(scene) -> None:
  _assert_as_on_software(scene, "robot", 64, 32, **rw.BALANCED)


def test_floorless_robot_with_indirect_light(scene) -> None:
  """Probe light, updated every frame."""
  gi = rw.settings.GI(
    enabled=True,
    bounds=((-1.0, -1.0, 0.0), (1.0, 1.0, 1.5)),
    spacing=0.5,
    max_probes=128,
    rays=32,
    bake_updates=2,
    update_every=1,
  )
  _assert_as_on_software(scene, "robot", 2, 64, **rw.BALANCED, gi=gi)
