"""`transparency.enabled=False`: clear glass is not there, for any ray or output; colored liquids
are solids of their color, and alpha-blended and cut-out surfaces stay."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest
import warp as wp
from conftest import required, traversal_device

import raywarp as rw

type Traversal = Literal["software", "optix"]
BOTH = pytest.mark.parametrize("traversal", ["software", "optix"])
SIZE = (48, 32)
OFF: dict[str, object] = {"transparency.enabled": False}
FLOOR, BALL, MIRROR, BLEND, CUT, LIQUID, DARK = range(7)  # the instances that stay
LIQUID_COLOR, DARK_COLOR = (0.1, 0.4, 0.9), (0.5, 0.17, 0.03)


def _at(x: float, y: float, z: float) -> np.ndarray:
  return np.c_[np.eye(3), [x, y, z]]


def _scene(*, glass: bool = True, lamps: int = 2) -> rw.Scene:
  """What stays, and last, with `glass`, clear glass in front of all of it."""
  b = rw.SceneBuilder()
  holes = np.full((4, 4, 4), 255, np.uint8)
  holes[::2, :, 3] = 0
  mask = rw.scene.TextureRef(b.add_texture(holes))
  clear = {"transmission_weight": 1.0, "specular_roughness": 0.0}
  volume = rw.scene.OpenPbrExtras(transmission_depth=0.05)
  materials = [
    rw.Material(base_color=(0.6, 0.6, 0.6)),
    rw.Material(base_color=(0.8, 0.1, 0.1)),
    rw.Material(base_metalness=1.0, specular_roughness=0.05),
    rw.Material(base_color=(0.2, 0.7, 0.2), geometry_opacity=0.3, ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND)),
    rw.Material(
      ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.MASK, alpha_cutoff=0.5),
      textures=((rw.scene.Slot.GEOMETRY_OPACITY, mask),),
    ),
    rw.Material(transmission_color=LIQUID_COLOR, extras=volume, **clear),
    rw.Material(transmission_color=DARK_COLOR, **clear),
  ]
  ids = [b.add_material(m) for m in materials]
  b.add_instance("box", size=(3.0, 3.0, 0.1), xform=_at(0.0, 0.0, -0.1), material=ids[FLOOR])
  b.add_instance("sphere", size=(0.3, 0.0, 0.0), xform=_at(0.0, 0.0, 0.3), material=ids[BALL])
  b.add_instance("box", size=(0.4, 0.4, 0.4), xform=_at(1.1, 0.0, 0.4), material=ids[MIRROR])
  b.add_instance("box", size=(0.3, 0.3, 0.02), xform=_at(-1.1, 0.7, 0.6), material=ids[BLEND])
  square = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * 0.3
  sheet = b.add_mesh(square, [[0, 1, 2], [0, 2, 3]], uvs=[[0, 0], [1, 0], [1, 1], [0, 1]])
  b.add_instance("mesh", mesh=sheet, xform=_at(-1.1, -0.6, 0.6), material=ids[CUT])
  b.add_instance("box", size=(0.2, 0.2, 0.2), xform=_at(0.5, 0.6, 0.2), material=ids[LIQUID])
  b.add_instance("box", size=(0.2, 0.2, 0.2), xform=_at(0.5, -0.6, 0.2), material=ids[DARK])
  if glass:
    pane = b.add_material(rw.Material(transmission_color=(0.86, 0.95, 0.92), extras=volume, **clear))
    b.add_instance("box", size=(1.8, 1.4, 0.02), xform=_at(0.0, 0.0, 1.3), material=pane)
    ball = b.add_material(rw.Material(**clear))
    b.add_instance("sphere", size=(0.4, 0.0, 0.0), xform=_at(0.0, 0.0, 0.35), material=ball)
    b.add_instance("cylinder", size=(0.3, 0.3, 0.3), xform=_at(0.5, 0.6, 0.3), material=ball)
    b.add_instance("box", size=(0.5, 0.05, 0.5), xform=_at(0.0, -0.7, 0.5), material=ball)
  for i in range(lamps):
    a = 2.0 * np.pi * i / lamps
    b.add_light(rw.Light.point((1.5 * np.cos(a), 1.5 * np.sin(a), 2.2), intensity=20.0))
  b.add_camera("cam", rw.scene.Camera(xform=_at(0.0, 0.0, 4.5)))
  return b.build()


def _settings(traversal: Traversal, changes: dict[str, object]) -> rw.RenderSettings:
  outputs = rw.Outputs.of("rgb", "hdr", "depth", "seg", "normal", "albedo", "shadow")
  base = {"performance.traversal": traversal, "gi.enabled": False, "aa.mode": "none", "outputs": outputs}
  return rw.RenderSettings().replace(base | changes)


def _renderer(
  scene: rw.GpuScene, traversal: Traversal, changes: dict[str, object], per_world: rw.PerWorld | None = None
) -> rw.Renderer:
  return rw.Renderer(scene, nworld=2, resolution=SIZE, settings=_settings(traversal, changes), per_world=per_world)


def _images(r: rw.Renderer, frames: int = 1) -> dict[str, np.ndarray]:
  """The outputs after a restart and `frames` frames."""
  r.reset_worlds()
  for _ in range(frames):
    r.render()
  wp.synchronize()
  o = r.outputs
  return {n: required(getattr(o, n)).numpy().copy() for n in ("rgb", "hdr", "depth", "seg", "normal", "albedo", "shadow")}


def _assert_same(a: dict[str, np.ndarray], b: dict[str, np.ndarray], note: object = "", rtol: float = 0.0) -> None:
  for name, image in a.items():
    np.testing.assert_allclose(image, b[name], rtol=rtol if name == "hdr" else 0.0, atol=0.0, err_msg=f"{name} {note}")


@BOTH
def test_clear_glass_is_not_there(traversal: Traversal) -> None:
  """Every output is the scene's without the glass: seen directly, mirrored, by shadow rays."""
  device = traversal_device(traversal)
  images = []
  for glass in (True, False):
    with _renderer(rw.upload(_scene(glass=glass), device), traversal, OFF) as r:
      images.append(_images(r))
  _assert_same(images[0], images[1])
  seg, albedo = images[0]["seg"], images[0]["albedo"]
  assert {FLOOR, BALL, MIRROR, BLEND, CUT, LIQUID, DARK} == set(np.unique(seg)) - {-1}
  for instance, color in ((LIQUID, LIQUID_COLOR), (DARK, DARK_COLOR)):
    np.testing.assert_allclose(
      albedo[seg == instance], np.broadcast_to(np.square(color), (int((seg == instance).sum()), 3)), atol=1e-3
    )


@BOTH
@pytest.mark.parametrize("randomised", [False, True])
def test_switching_equals_a_fresh_renderer(traversal: Traversal, randomised: bool, request: pytest.FixtureRequest) -> None:
  """Off, on and off again, with probes, a light grid and per-world colors: each time the images of
  a new renderer, and those of another renderer of the scene stay."""
  device = traversal_device(traversal)
  scene = rw.upload(_scene(lamps=12), device)
  per_world = rw.PerWorld(material=["base_color"]) if randomised else None
  gi: dict[str, object] = {"gi.enabled": True, "gi.max_probes": 64, "gi.rays": 32}

  def paint(r: rw.Renderer) -> None:
    if randomised:
      table = r.per_world["material.base_color"]
      assert isinstance(table, wp.array)
      table.assign(table.numpy() * np.array([[[1.0] * 4], [[0.5, 1.0, 0.8, 1.0]]], np.float32))

  # Two new renderers differ in the last bit too, with the glass on (the GPU adds a pixel's
  # reflections in any order) or with per-world colors.
  rtol = {"auto": 1e-6, False: 1e-6 if randomised else 0.0}
  fresh = {}
  for glass in ("auto", False):
    with _renderer(scene, traversal, {**gi, "transparency.enabled": glass}, per_world) as r:
      paint(r)
      fresh[glass] = _images(r, 2)
  assert (fresh["auto"]["seg"] != fresh[False]["seg"]).mean() > 0.2
  with _renderer(scene, traversal, gi, per_world) as r, _renderer(scene, traversal, gi, per_world) as other:
    paint(r)
    paint(other)
    switched = []
    for glass in (False, "auto", False):
      r.update_settings({"transparency.enabled": glass})
      switched.append((glass, _images(r, 2)))
    untouched = _images(other, 2)
  for glass, images in switched:
    if glass is False:
      _assert_same(images, fresh[glass], glass, rtol[glass])
  if traversal == "optix" and randomised:  # from here on: the glass-on images only
    bug = "bug 66: with glass and per-world colors, two new OptiX renderers differ by 3.4e-5, 1 run in 16"
    request.node.add_marker(pytest.mark.xfail(reason=bug, raises=AssertionError, strict=False))
  _assert_same(switched[1][1], fresh["auto"], "auto", rtol["auto"])
  _assert_same(untouched, fresh["auto"], "other", rtol["auto"])
