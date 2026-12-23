"""The shadow rays of a sun cut out of an environment map: its size is in no light table."""

from __future__ import annotations

import numpy as np

import raywarp as rw
from raywarp.core.trace.optix import dispatch
from raywarp.scene.lighting.rig import add_environment


def test_an_environment_sun_is_a_soft_caster() -> None:
  """`shadows.samples` 2 and no other light: the sun sends 2 rays, and the shadow queue has room."""
  sky = np.ones((64, 128, 3), np.float32)
  sky[20:22, 64:66] = 2e4
  b = rw.SceneBuilder()
  b.add_instance("box", size=(1, 1, 1), material=b.add_material(rw.Material(specular_roughness=1.0)))
  add_environment(b, sky, intensity=1.0, rotation=0.0)
  gpu = rw.upload(b.build(), device="cpu")
  assert len(gpu.environment.suns) == 1 and gpu.environment.suns.angle[0] > 0.0
  settings = rw.RenderSettings().replace(rw.QUALITY)
  assert settings.shadows.samples == 2
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=settings) as r:
    ctx = r.context()
    assert ctx.effective.sun_disc
    caps = dispatch._derive_scene_caps(ctx, dispatch._cached_static_scene_caps(ctx))
    assert caps.max_rays_per_caster == 2 and caps.has_soft_casters
