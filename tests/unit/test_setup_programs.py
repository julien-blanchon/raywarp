"""The OptiX programs a renderer compiles at setup are those its frames launch."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.trace.optix import launch, wavefront
from raywarp.core.trace.optix.device.thin_fast_programs import FastPrograms
from raywarp.core.trace.optix.device.thin_fast_rich_programs import RICH_BOUNCE, RICH_GLASS_BOUNCE, RichPrograms
from raywarp.scene.model.types import AlphaMode


@pytest.mark.parametrize(("taa", "see_through", "smooth"), list(itertools.product((False, True), repeat=3)))
def test_setup_and_frame_choose_the_same_programs(monkeypatch, taa: bool, see_through: bool, smooth: bool) -> None:
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), specular_roughness=0.1 if smooth else 0.9))
  film = b.add_material(
    rw.Material(
      base_color=(0.5, 0.5, 0.5),
      specular_roughness=0.9,
      geometry_opacity=0.5 if see_through else 1.0,
      ext=rw.scene.RaywarpExt(alpha_mode=AlphaMode.BLEND),
    )
  )
  for y, material in ((0.5, wall), (0.0, film)):
    b.add_instance("box", size=(1.0, 0.01, 1.0), xform=np.c_[np.eye(3), [0.0, y, 0.0]], material=material)
  settings = rw.RenderSettings().replace(
    **{"aa.mode": "taa" if taa else "none", "gi.enabled": False, "performance.traversal": "software"}
  )
  chosen = []
  choose = wavefront.inline_fast_tier

  def spy(*args, **kwargs):
    chosen.append(choose(*args, **kwargs))
    return chosen[-1]

  with wp.ScopedDevice("cpu"):
    scene = rw.upload(b.build())
    with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=settings) as r:
      setup = launch._frame_programs(r.context())
      monkeypatch.setattr(wavefront, "inline_fast_tier", spy)
      r.render()
      r.update_settings({"reflections.max_roughness": 0.95})  # now every surface sends a ray
      raised = launch._frame_programs(r.context())
  kinds = {"fast": FastPrograms, "rich": RichPrograms}
  assert chosen
  assert any(isinstance(source, kinds[chosen[-1]]) for source in setup)
  assert not any(isinstance(source, kinds["rich" if chosen[-1] == "fast" else "fast"]) for source in setup)
  bounces = {RICH_BOUNCE, RICH_GLASS_BOUNCE} & {getattr(source, "program", "") for source in setup}
  assert bool(bounces) == (chosen[-1] == "rich")
  if chosen[-1] == "rich":
    assert set(raised) == set(setup)
  # Without TAA only see-through shadows and reflections need the rich programs.
  assert chosen[-1] == ("rich" if taa or see_through or smooth else "fast")
