"""A MuJoCo scene has reflection rays only when some material can be smooth enough to send one."""

from __future__ import annotations

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp

import raywarp as rw
import raywarp.integrations.mujoco
from raywarp.core.trace.optix import dispatch

XML = """<mujoco><asset><material name="used" shininess="{used}"/><material name="spare" shininess="{spare}"/></asset>
<worldbody><light pos="0 0 3"/><geom size="1 1 0.1" type="plane" material="used"/><geom size="0.2"/></worldbody></mujoco>"""


@pytest.mark.parametrize(
  ("used", "spare", "batched", "reflective"),
  [
    (0.5, 0.5, None, False),  # every roughness at the limit: no ray
    (0.5, 0.9, None, True),  # a geom may take the smooth material in any frame
    (0.5, 0.5, 0.9, True),  # one world's shininess, in no scene table
  ],
)
def test_only_a_smooth_material_brings_reflection_rays(used, spare, batched, reflective) -> None:
  """`instance.material` is live in MuJoCo: the lowest roughness of the whole table decides."""
  mjm = mujoco.MjModel.from_xml_string(XML.format(used=used, spare=spare))
  with wp.ScopedDevice("cpu"):
    m, d = mjw.put_model(mjm), mjw.make_data(mjm, nworld=2)
    if batched is not None:
      m.mat_shininess = wp.array(np.array([[used, spare], [batched, spare]], np.float32), dtype=float)
    gpu = rw.integrations.mujoco.scene(mjm, m, d)
    settings = rw.RenderSettings().replace(rw.BALANCED)
    with rw.Renderer(gpu, nworld=2, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=settings) as r:
      ctx = r.context()
      assert "instance.material" in gpu.binding.slots(None)
      caps = dispatch._derive_scene_caps(ctx, dispatch._cached_static_scene_caps(ctx))
      assert caps.has_reflective is reflective
