"""A many-light scene warms up the programs its first frame uses, not the wavefront shaders
(minutes, never launched)."""

from __future__ import annotations

import dataclasses

import raywarp as rw
from raywarp.core.trace.optix import wavefront


def test_many_lights_do_not_warm_up_the_wavefront_shaders() -> None:
  b = rw.SceneBuilder()
  b.add_instance("box", material=b.add_material(rw.Material()), size=(1.0, 1.0, 1.0))
  for i in range(200):
    b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=1.0 + i))
  settings = rw.RenderSettings().replace(**rw.FAST)
  with rw.Renderer(
    rw.upload(b.build(), "cpu"), nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(8, 8), settings=settings
  ) as r:
    ctx = r.context()
    assert ctx.light_grid is None  # no frame yet
    ctx = dataclasses.replace(ctx, features=dataclasses.replace(ctx.features, traversal="optix"))
    names = {k.key for k in wavefront.active_kernels(ctx, gi=False, culling=False, need_relight=False)}
  assert not [n for n in names if "shade_primary" in n or "shade_layer" in n]
