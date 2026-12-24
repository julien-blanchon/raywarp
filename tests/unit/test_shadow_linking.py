"""Indirect light and shadow linking: the bake traces no links, so the two together raise."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import warp as wp
from conftest import required

import raywarp as rw
from raywarp.core.shade.lights.grid import Grid
from raywarp.scene import InstanceKind, Light, LightExt, LightKind, SceneBuilder

_ALL = 0xFFFFFFFFFFFFFFFF
_LAMP = (0.0, 0.0, 2.0)


def _at(x: float, y: float, z: float) -> np.ndarray:
  """The transform of a place."""
  m = np.eye(4)[:3]
  m[:, 3] = x, y, z
  return m


def _scene(shadow_link: list[int]) -> rw.scene.Scene:
  """Two boxes (groups 1 and 2) under one lamp casting the shadows of groups `shadow_link`."""
  b = SceneBuilder()
  for _ in range(2):
    b.add_instance(InstanceKind.BOX, size=(0.5, 0.5, 0.5))
  b.add_light(Light(kind=LightKind.SPHERE, intensity=100.0, radius=0.05))
  b.set_light_linking(light_link=[_ALL], shadow_link=shadow_link, inst_light_link=[_ALL] * 2, inst_shadow_link=[1, 2])
  return b.build()


def _renderer(shadow_link: list[int], *, gi: bool = True) -> rw.Renderer:
  settings = rw.RenderSettings().replace({"performance.traversal": "software", "gi.enabled": gi})
  gpu = rw.upload(_scene(shadow_link), device="cpu")
  return rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(8, 8), settings=settings)


def test_a_light_that_leaves_an_object_out_of_its_shadows_needs_indirect_light_off() -> None:
  """The bake would shadow the lamp with the object it leaves out, which the image does not."""
  with pytest.raises(ValueError, match="does not support shadow linking"):
    _renderer([1])
  with _renderer([1], gi=False) as r:
    with pytest.raises(ValueError, match=r"gi\.enabled=False"):
      r.update_settings({"gi.enabled": True})
    assert not r.settings.gi.enabled


def test_links_that_leave_nothing_out_keep_indirect_light() -> None:
  """A stage that only links which objects a light reaches has shadow masks too: all linked."""
  with _renderer([3]) as r:
    assert r.features.gi


def _lamp_in_a_case(reach: float | None = None) -> rw.scene.Scene:
  """A strong lamp (`reach`: its range [m]) in a closed case it casts no shadow of, among 19 weak
  ones: the light grid is for 17 lights or more."""
  b = SceneBuilder()
  b.add_instance(InstanceKind.BOX, size=(4.0, 4.0, 0.1))
  b.add_instance(InstanceKind.BOX, xform=_at(*_LAMP), size=(0.3, 0.3, 0.3))
  b.add_light(Light(kind=LightKind.SPHERE, intensity=20000.0, radius=0.05, xform=_at(*_LAMP), ext=LightExt(range=reach)))
  weak = 19
  for i in range(weak):
    b.add_light(Light(kind=LightKind.SPHERE, intensity=10.0, radius=0.05, xform=_at(-3.0 + 0.3 * i, 3.0, 1.0)))
  b.set_light_linking(
    light_link=[_ALL] * (weak + 1), shadow_link=[1] + [_ALL] * weak, inst_light_link=[_ALL] * 2, inst_shadow_link=[1, 2]
  )
  return b.build()


def _render(scene: rw.scene.Scene, *, grid: bool) -> tuple[np.ndarray, Grid | None]:
  """The image from above, and the light grid."""
  settings = rw.RenderSettings(outputs=rw.Outputs.of("hdr")).replace(
    {"performance.traversal": "software", "gi.enabled": False, "lighting.light_grid": grid, "aa.mode": "none"}
  )
  gpu = rw.upload(scene, device="cpu")
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(16, 16), settings=settings) as r:
    r.camera_pose.fill_(wp.transformf((0.0, 0.0, 6.0), wp.quat_identity()))
    return required(r.render().hdr).numpy()[0, 0, ..., :3], r._baked.grid  # noqa: SLF001


def test_the_light_grid_keeps_a_lamp_whose_shadow_links_leave_out_what_hides_it() -> None:
  """The grid's rays met the case and the lamp was in no cell, so the floor lost its light."""
  scene = _lamp_in_a_case()
  every, (image, _) = _render(scene, grid=False)[0], _render(scene, grid=True)
  assert every[2, 2].min() > 1.0  # the floor, lit by the strong lamp
  np.testing.assert_allclose(image, every, rtol=1e-3, atol=1e-3)


def test_such_a_lamp_is_listed_in_the_cells_in_its_range_only() -> None:
  """Every cell the lamp's range touches lists it, and none beyond."""
  reach = 2.5
  scene = _lamp_in_a_case(reach)
  image, built = _render(scene, grid=True)
  grid = required(built)
  start, listed = grid.start.numpy(), grid.lights.numpy()
  has = np.array([bool((listed[a:b] == 0).any()) for a, b in itertools.pairwise(start[: math.prod(grid.dims) + 1])])
  z, y, x = np.indices(tuple(grid.dims)[::-1]).reshape(3, -1)
  offset = np.array(grid.origin) + (np.stack([x, y, z], axis=1) + 0.5) * grid.cell - np.array(_LAMP)
  nearest = np.linalg.norm(np.maximum(np.abs(offset) - 0.5 * grid.cell, 0.0), axis=1)
  beyond = np.linalg.norm(offset, axis=1) > reach + 1.1 * grid.cell
  assert has[nearest < reach].all() and beyond.any() and not has[beyond].any()
  np.testing.assert_allclose(image, _render(scene, grid=False)[0], rtol=1e-3, atol=1e-3)
