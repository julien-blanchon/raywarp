"""The pixel programs on both tracers: many lamps without a grid, many shadow samples, cameras
given their own rays."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, Literal

import numpy as np
import pytest
from conftest import NO_GI, required, traversal_device

import raywarp as rw

type Traversal = Literal["software", "optix"]
TRAVERSALS: Final = ("software", "optix")
_DOWN: Final = (0.0, 0.0, 0.0, 1.0)


def _at(*pos: float) -> np.ndarray:
  """A translation as a 3 x 4 host transform."""
  return np.c_[np.eye(3), np.asarray(pos)]


def _image(
  host: rw.Scene,
  traversal: Traversal,
  settings: Mapping[str, object],
  *,
  height: float = 5.0,
  fovy: float = 55.0,
  res: int = 48,
  rays: np.ndarray | None = None,
) -> np.ndarray:
  """(res, res, 3) linear image of `host` from `height` above, without environment light. `rays`:
  the camera's own rays. With temporal anti-aliasing: the third frame."""
  rs = rw.RenderSettings(
    gi=NO_GI,
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal=traversal),
    environment=rw.settings.Environment(enabled=False),
  ).replace({"exposure.mode": "manual", "exposure.ev100": 0.0, "lighting.contact_ao": 0.0, **settings})
  scene = rw.upload(host, traversal_device(traversal))
  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=fovy, rays=rays)], resolution=(res, res), settings=rs) as r:
    r.camera_pose.assign(np.array([[[0.0, 0.0, height, *_DOWN]]], np.float32))
    for _ in range(3 if rs.aa.mode == "taa" else 1):
      r.render(seed=0)
    return required(r.outputs.hdr).numpy()[0, 0, ..., :3].copy()


def _lamp_scene(lamps: range, radius: float = 0.05) -> rw.Scene:
  """A box and a ball on a floor, inside a ring of 24 lamps, of which `lamps` are there."""
  b = rw.SceneBuilder()
  m = b.add_material(rw.Material(base_color=(0.7, 0.6, 0.5), specular_roughness=0.3))
  b.add_instance("box", material=m, size=(4.0, 4.0, 0.1), xform=_at(0.0, 0.0, -0.1))
  b.add_instance("box", material=m, size=(0.3, 0.3, 0.4), xform=_at(0.0, 0.0, 0.4))
  b.add_instance("sphere", material=m, size=(0.3, 0.3, 0.3), xform=_at(1.0, 0.5, 0.3))
  for i in lamps:
    a = 2.0 * np.pi * i / 24 + 0.04  # no shadow runs exactly along the box's corner to a pixel
    color = (1.0, 0.5 + 0.5 * (i % 2), 0.6 + 0.1 * (i % 4))
    at = _at(2.2 * np.cos(a), 2.2 * np.sin(a), 1.5 + 0.1 * (i % 3))
    b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=60.0 + 30.0 * (i % 5), color=color, radius=radius, xform=at))
  return b.build()


_ALL_LAMPS: Final[dict[str, object]] = {
  "lighting.light_grid": False,
  "lighting.max_exact": None,
  "reflections.max_exact": None,
  "shadows.max_casters": None,
}


@pytest.mark.parametrize("traversal", TRAVERSALS)
def test_lamps_without_a_light_grid_add_up(traversal: Traversal) -> None:
  """24 lamps without a grid: each lights and casts its shadow, as when they are split in two."""
  halves = [_image(_lamp_scene(part), traversal, _ALL_LAMPS) for part in (range(12), range(12, 24))]
  both = _image(_lamp_scene(range(24)), traversal, _ALL_LAMPS)
  assert both.mean() > 0.0
  np.testing.assert_allclose(both, halves[0] + halves[1], rtol=2e-3, atol=1e-4)


@pytest.mark.parametrize("traversal", TRAVERSALS)
def test_lamps_too_dim_for_the_display_cast_their_shadows(traversal: Traversal) -> None:
  """`hdr` is in physical units: at an exposure that shows the same lamps black, it is the same."""
  scene = _lamp_scene(range(0, 24, 6))
  bright = _image(scene, traversal, _ALL_LAMPS)
  dark = _image(scene, traversal, {**_ALL_LAMPS, "exposure.ev100": 24.0})
  assert bright.min() < 0.2 * bright.max()  # the shadows
  np.testing.assert_allclose(dark, bright, rtol=2e-3, atol=1e-4)


@pytest.mark.parametrize("traversal", TRAVERSALS)
def test_the_shadow_filter_leaves_lamps_too_dim_for_the_display(traversal: Traversal) -> None:
  """The soft shadows of lamps too dim to show keep their noise, around the same light."""
  scene = _lamp_scene(range(0, 24, 6), radius=0.3)
  soft = {**_ALL_LAMPS, "shadows.samples": 2}
  smooth = _image(scene, traversal, {**soft, "shadows.filter": "penumbra"})
  dark = _image(scene, traversal, {**soft, "shadows.filter": "penumbra", "exposure.ev100": 24.0})
  exact = _image(scene, traversal, {**soft, "shadows.samples": 256})
  assert np.abs(dark - exact).mean() > 1.2 * np.abs(smooth - exact).mean()
  np.testing.assert_allclose(dark.mean(), exact.mean(), rtol=0.01)


@pytest.mark.parametrize("lamps", [1, 2, 4, 5, 6, 8])
@pytest.mark.parametrize("traversal", TRAVERSALS)
def test_a_shadow_budget_of_every_lamp_is_exact(traversal: Traversal, lamps: int) -> None:
  """`shadows.max_casters` lamps get a shadow of their own: with one for each lamp, the image is the
  one without a limit."""
  scene = _lamp_scene(range(0, 3 * lamps, 3))
  budget = _image(scene, traversal, {**_ALL_LAMPS, "shadows.max_casters": lamps})
  np.testing.assert_allclose(budget, _image(scene, traversal, _ALL_LAMPS), rtol=2e-3, atol=1e-4)


@pytest.mark.parametrize("traversal", TRAVERSALS)
def test_a_larger_shadow_budget_is_closer(traversal: Traversal) -> None:
  """24 lamps, of which a few get a shadow of their own: the more, the closer to all of them."""
  scene = _lamp_scene(range(24))
  exact = _image(scene, traversal, _ALL_LAMPS)
  off = [
    np.abs(_image(scene, traversal, {**_ALL_LAMPS, "shadows.max_casters": n}) - exact).mean() / exact.mean()
    for n in (1, 4, 6, 8)
  ]
  assert off == sorted(off, reverse=True)
  assert off[-1] < 0.05


def _sun_beside_a_slab(slab: bool) -> rw.Scene:
  """A floor under a 4 degree sun, half of it below an opaque slab 2 m up (x < 0)."""
  b = rw.SceneBuilder()
  m = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=1.0))
  b.add_instance("box", size=(20.0, 20.0, 0.05), material=m, xform=_at(0.0, 0.0, -0.05))
  if slab:
    b.add_instance("box", size=(5.0, 5.0, 0.01), material=m, xform=_at(-5.0, 0.0, 2.0))
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=10.0, angle=4.0, xform=_at(0.0, 0.0, 0.0)))
  return b.build()


@pytest.mark.parametrize("samples", [16, 64, 256])
@pytest.mark.parametrize("traversal", TRAVERSALS)
def test_shadow_samples_converge(traversal: Traversal, samples: int) -> None:
  """Every sample is taken: half-way into a penumbra the pixels scatter around one half less and
  less."""
  settings = {"shadows.samples": samples}
  seen = {"height": 0.5, "fovy": 0.05, "res": 16}
  lit = _image(_sun_beside_a_slab(False), traversal, settings, **seen)
  share = _image(_sun_beside_a_slab(True), traversal, settings, **seen) / lit
  assert abs(share.mean() - 0.5) < 0.02
  assert share.std() < 1.5 / samples**0.75


@pytest.mark.parametrize(
  "settings",
  [
    {"aa.mode": "none"},
    {"aa.mode": "none", "aa.spp": 2},
    {"aa.mode": "taa"},
    {"aa.mode": "none", "post.dof_aperture": 0.05, "post.dof_focus_distance": 3.0},
  ],
  ids=["one", "supersampled", "temporal", "lens"],
)
@pytest.mark.parametrize("traversal", TRAVERSALS)
def test_own_rays_of_a_pinhole_are_the_pinhole(traversal: Traversal, settings: dict[str, object]) -> None:
  """A camera given the rays of a pinhole draws what the pinhole draws."""
  settings = {**_ALL_LAMPS, **settings}
  scene, res = _lamp_scene(range(0, 24, 4)), 48
  edge = np.tan(np.radians(55.0) / 2)
  at = ((np.arange(res) + 0.5) / res * 2.0 - 1.0) * edge
  toward = np.stack([*np.meshgrid(at, -at), np.full((res, res), -1.0)], -1)
  toward /= np.linalg.norm(toward, axis=-1, keepdims=True)
  rays = np.stack([np.zeros_like(toward), toward], 2).astype(np.float32)
  own, pinhole = (_image(scene, traversal, settings, rays=r) for r in (rays, None))
  assert own.mean() > 0.0
  off = np.abs(own - pinhole) > 0.01 * pinhole.mean()
  assert off.mean() < 0.01  # a ray through an edge may fall on either side
