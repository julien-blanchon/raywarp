"""`Renderer.set_decals` projects decals onto the rendered image."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from conftest import required
from fixtures.poses import at

import raywarp as rw
from raywarp.core.post.decals import Decal
from raywarp.scene import Camera, InstanceKind, Light, Material, SceneBuilder
from raywarp.settings.fields import OutputKind

_CENTRE = (0, 16, 16)


def _decal(red: float, green: float, blue: float) -> Decal:
  """A 1 m square decal at the origin."""
  return rw.make_decal(pos=(0.0, 0.0, 0.0), size=(1.0, 1.0, 0.5), color=(red, green, blue, 1.0), fade_edge=0.05)


@pytest.mark.parametrize("outputs", [("rgb",), ("rgb", "hdr", "position", "normal")], ids=["rgb", "all"])
def test_decals_show_change_per_world_and_go(outputs: tuple[OutputKind, ...]) -> None:
  """A decal colors the floor inside its box only, in every world or one, and leaves no trace."""
  b = SceneBuilder()
  floor = b.add_material(Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.9))
  b.add_instance(InstanceKind.PLANE, size=(10.0, 10.0, 0.1), material=floor)
  b.add_light(Light.sun((0.0, 0.0, -1.0), illuminance=4.0, color=(1.0, 1.0, 1.0)))
  b.add_camera("main", Camera(xform=at((0.0, 0.0, 3.0)), focal_length=24.0))
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of(*outputs),
    shadows=rw.settings.Shadows(enabled=False),
    reflections=rw.settings.Reflections(enabled=False),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )
  red, green, blue = _decal(2.0, 0.0, 0.0), _decal(0.0, 2.0, 0.0), _decal(0.0, 0.0, 2.0)
  with rw.Renderer(rw.upload(b.build(), device="cpu"), nworld=2, resolution=(32, 32), settings=settings) as r:

    def images() -> list[np.ndarray]:
      out = r.render()
      return [required(getattr(out, name)).numpy()[..., :3].copy() for name in ("rgb", "hdr") if name in outputs]

    plain = images()
    for decals, channels in (
      ([red], (0, 0)),
      ([blue], (2, 2)),
      (wp.array([red, green], dtype=Decal, device=r.device).reshape((2, 1)), (0, 1)),
    ):
      r.set_decals(decals)
      shown = images()
      for world, channel in enumerate(channels):
        center = shown[0][world][_CENTRE].astype(int)
        assert center[channel] > np.delete(center, channel).max() + 100
        if "hdr" in outputs:
          value = shown[1][world][_CENTRE]
          assert value[channel] > 1.5 and np.delete(value, channel).max() < 0.05
          np.testing.assert_allclose(shown[1][world, 0, 0, 0], plain[1][world, 0, 0, 0], atol=1e-5)
    r.set_decals(None)
    for before, after in zip(plain, images(), strict=True):
      np.testing.assert_allclose(after, before, rtol=0.0, atol=0.0 if before.dtype == np.uint8 else 1e-5)
