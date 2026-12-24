"""Shadows: soft samples, the ray budget, translucent and colored casters, scene scale, the penumbra
filter."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Final, Literal

import numpy as np
import pytest
from conftest import caster_transmittance, disc_visible_fraction, render_host, required

import raywarp as rw


def _xform(pos: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
  """A translation as a 3 x 4 host transform."""
  return np.c_[np.eye(3), np.asarray(pos, np.float64)]


def _render(
  host: rw.Scene, eye: tuple[float, float, float], settings: Mapping[str, object], res: int = 4, seed: int = 0
) -> np.ndarray:
  """(res, res, 3) HDR radiance of a narrow camera at `eye` looking straight down."""
  r = render_host(host, eye, fovy=0.05, res=res, settings=settings, seed=seed)
  return required(r.outputs.hdr).numpy()[0, 0, ..., :3].copy()


def _ceiling_panel_scene() -> rw.Scene:
  """A floor and a ceiling slab (underside at z = 2) with a 0.5 m rect light 5 mm below it."""
  b = rw.SceneBuilder()
  m = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), base_metalness=0.0, specular_roughness=1.0))
  b.add_instance("box", size=(6.0, 6.0, 0.05), material=m, xform=_xform((0.0, 0.0, -0.05)))
  b.add_instance("box", size=(6.0, 6.0, 0.05), material=m, xform=_xform((0.0, 0.0, 2.05)))
  b.add_light(rw.Light(kind=rw.scene.LightKind.RECT, intensity=50.0, width=0.5, height=0.5, xform=_xform((0.0, 0.0, 1.995))))
  return b.build()


def test_point_form_rect_soft_shadows_do_not_hit_the_ceiling():
  """Soft shadow rays to a rect light just under the ceiling stay in its plane: open floor is fully
  lit."""
  host = _ceiling_panel_scene()
  for x in (0.0, 1.0, 2.0):
    hard = _render(
      host, (x, 0.0, 0.5), {"lighting": rw.settings.Lights(area_lights="point"), "shadows": rw.settings.Shadows(samples=1)}
    )
    soft = _render(
      host, (x, 0.0, 0.5), {"lighting": rw.settings.Lights(area_lights="point"), "shadows": rw.settings.Shadows(samples=8)}
    )
    assert hard.mean() > 0.0
    np.testing.assert_allclose(soft, hard, rtol=1e-4, err_msg=f"x={x}")


def test_fixed_sun_samples_are_shifted_per_pixel():
  """4 fixed samples differ per pixel, average to the disc's visible fraction, and depend on the
  seed only."""
  host = _slab(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=10.0, angle=4.0, xform=_xform()))
  fixed = {"shadows": rw.settings.Shadows(samples=4)}
  lit = _render(host, (5.0, 0.0, 0.5), fixed).mean()
  half = math.radians(2.0)
  for t in (-0.5, 0.0, 0.5):
    x = t * 2.0 * math.tan(half)  # the floor point whose disc centre is t radii past the edge
    v = _render(host, (x, 0.0, 0.5), fixed, res=24) / lit
    truth = disc_visible_fraction(t)
    # Not one stacked set everywhere: the pixels differ, or each is the visible fraction itself.
    assert v.std() > 0.05 or float(np.abs(v - truth).mean()) < 0.03, (t, v.std())
    assert abs(v.mean() - truth) < 0.04, (t, v.mean(), truth)
  a, b = (_render(host, (0.0, 0.0, 0.5), fixed, res=8, seed=1) for _ in range(2))
  np.testing.assert_array_equal(a, b)


ZERO_RADIUS_XML = """
<mujoco>
  <visual><headlight active="0" ambient="0 0 0"/></visual>
  <worldbody>
    <light type="point" pos="0 0 2" intensity="20" range="10" bulbradius="0" castshadow="true"/>
    <geom type="plane" size="3 3 0.1" rgba="0.8 0.8 0.8 1"/>
    <geom type="sphere" pos="0 0 0.3" size="0.2"/>
    <geom type="box" pos="0.6 0.3 0.3" size="0.08 0.08 0.3"/>
    <camera name="cam" pos="0 -3 2.5" xyaxes="1 0 0 0 0.64 0.77"/>
  </worldbody>
</mujoco>
"""


def test_zero_radius_light_matches_single_shadow_sample(scene):
  """A lamp without a radius has the same hard shadow with 1 and 16 samples."""
  hard, soft = (
    scene(ZERO_RADIUS_XML, **{"shadows.samples": n}, outputs=rw.Outputs.of("hdr")).render().hdr().copy() for n in (1, 16)
  )
  np.testing.assert_allclose(soft, hard, atol=1e-6)


def _floor_row(host: rw.Scene, shadows: rw.settings.Shadows, res: int = 64) -> np.ndarray:
  """Floor luminance along x in [-0.5, 0.5] (y = 0), seen straight down from 2 m."""
  fovy = 2.0 * math.degrees(math.atan(0.25))  # 1 m wide at 2 m
  settings = {"lighting": rw.settings.Lights(area_lights="point"), "shadows": shadows}
  r = render_host(host, (0.0, 0.0, 2.0), fovy=fovy, res=res, settings=settings)
  return required(r.outputs.hdr).numpy()[0, 0, res // 2, :, :3].mean(axis=-1)


@pytest.mark.parametrize(
  ("lamps", "casters", "step"),
  [(((-1.0, 5.0e4), (1.0, 5.0e4)), 1, 0.3), (((-1.0, 5.0e4), (1.0, 5.0e4), (0.0, 3.0e4)), 2, 0.03)],
)
def test_shadow_budget_is_continuous_where_the_traced_light_changes(
  lamps: tuple[tuple[float, float], ...], casters: int, step: float
):
  """A post shadows the right lamp around x = 0, where the lamps swap ranks: where every lamp traced
  is smooth the budget is too, and with a second ray it is close to it."""
  b = rw.SceneBuilder()
  m = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), base_metalness=0.0, specular_roughness=1.0))
  b.add_instance("box", size=(3.0, 3.0, 0.05), material=m, xform=_xform((0.0, 0.0, -0.05)))
  b.add_instance("box", size=(0.1, 0.5, 0.1), material=m, xform=_xform((0.5, 0.0, 0.6)))
  for x, s in lamps:
    b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=s, radius=0.05, xform=_xform((x, 0.0, 1.2))))
  host = b.build()
  budget = _floor_row(host, rw.settings.Shadows(samples=1, max_casters=casters))
  every = _floor_row(host, rw.settings.Shadows(samples=1, max_casters=None))
  smooth = np.abs(np.diff(every)) < 0.05 * every.mean()
  assert np.abs(np.diff(budget))[smooth].max() < step * every.mean()
  if casters == 2:
    assert np.abs(budget - every).mean() < 0.07 * every.mean()


def _pane_shadow(count: int) -> float:
  """Sunlit floor radiance under `count` stacked glass panes (boxes of opacity 0.2) over the open
  floor's."""
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), base_metalness=0.0, specular_roughness=1.0))
  glass = b.add_material(
    rw.Material(
      base_color=(1.0, 1.0, 1.0),
      base_metalness=0.0,
      specular_roughness=0.5,
      geometry_opacity=0.2,
      ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND),
    )
  )
  b.add_instance("box", size=(6.0, 6.0, 0.05), material=floor, xform=_xform((0.0, 0.0, -0.05)))
  for k in range(count):
    b.add_instance("box", size=(1.0, 1.0, 0.02), material=glass, xform=_xform((-2.0, 0.0, 1.0 + 0.2 * k)))
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=3.0, angle=0.0))
  host = b.build()
  settings = {"shadows": rw.settings.Shadows(translucent="transmittance")}
  return float(_render(host, (-2.0, 0.0, 0.5), settings).mean() / _render(host, (2.0, 0.0, 0.5), settings).mean())


def test_translucent_shadows_count_entering_faces():
  """A closed glass pane attenuates once (0.8), two panes twice."""
  assert abs(_pane_shadow(1) - 0.8) < 0.01
  assert abs(_pane_shadow(2) - 0.8**2) < 0.01


def _curtain_shadow(light: rw.Light, translucent: str) -> float:
  """Floor radiance under a 0.5-opacity curtain (a sheet of blended material) between the floor and
  `light` above it, over the floor's without the curtain (the same point, the curtain hidden by
  placing it far away)."""

  def scene(curtain_z: float) -> rw.Scene:
    b = rw.SceneBuilder()
    floor = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), base_metalness=0.0, specular_roughness=1.0))
    cloth = b.add_material(
      rw.Material(
        base_color=(1.0, 1.0, 1.0),
        specular_roughness=1.0,
        geometry_opacity=0.5,
        ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND),
      )
    )
    b.add_instance("box", size=(6.0, 6.0, 0.05), material=floor, xform=_xform((0.0, 0.0, -0.05)))
    b.add_instance("box", size=(2.0, 2.0, 0.005), material=cloth, xform=_xform((0.0, 0.0, curtain_z)))
    b.add_light(light)
    return b.build()

  settings = {
    "shadows": rw.settings.Shadows(translucent=translucent, samples=1),  # pyrefly: ignore[bad-argument-type]
    "lighting.area_lights": "ltc",  # a rect light as an area light (its samples pass translucent casters)
  }
  under = _render(scene(1.0), (0.0, 0.0, 0.5), settings).mean()
  open_ = _render(scene(100.0), (0.0, 0.0, 0.5), settings).mean()
  return float(under / open_)


def test_local_lights_pass_translucent_casters():
  """A lamp behind a half-open curtain lights the floor at 0.5; with translucent="off" not at
  all."""
  point = rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=50.0, radius=0.0, xform=_xform((0.0, 0.0, 2.0)))
  rect = rw.Light(kind=rw.scene.LightKind.RECT, intensity=50.0, width=0.2, height=0.2, xform=_xform((0.0, 0.0, 2.0)))
  assert abs(_curtain_shadow(rect, "transmittance") - 0.5) < 0.03
  assert _curtain_shadow(rect, "off") < 0.02
  assert abs(_curtain_shadow(point, "transmittance") - 0.5) < 0.03
  assert _curtain_shadow(point, "off") < 0.02


@pytest.mark.parametrize("caster", ["pane", "sheet", "cylinder"])
def test_a_translucent_caster_attenuates_once(caster):
  """A closed pane, a two-sided sheet and a solid cylinder all let 0.6 through (OptiX:
  test_optix.py)."""
  assert caster_transmittance(caster, "software") == pytest.approx(0.6, rel=0.02)


@pytest.mark.parametrize("half", [1.0e2, 1.0e4])
def test_a_huge_ground_quad_has_no_shadow_acne(half: float):
  """A ground quad of 100 m and 10 km is lit in every pixel."""
  b = rw.SceneBuilder()
  m = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=1.0))
  quad = b.add_mesh([[-half, -half, 0], [half, -half, 0], [half, half, 0], [-half, half, 0]], [[0, 1, 2], [0, 2, 3]])
  b.add_instance("mesh", mesh=quad, material=m, xform=_xform())
  b.add_light(rw.Light.point((0.0, 0.0, 1.0), intensity=10.0))
  r = render_host(b.build(), (0.0, 0.0, 2.0), fovy=60.0, res=16)
  hdr = required(r.outputs.hdr).numpy()[0, 0, ..., :3]
  assert (hdr.max(axis=-1) > 0.0).all(), int((hdr.max(axis=-1) <= 0.0).sum())


def _scaled_room(s: float) -> rw.Scene:
  """A floor, a cube and a post at length scale `s` (1: metres) under a sun and a point light of
  intensity scaled by s^2 (the same irradiance at the scaled distances)."""
  b = rw.SceneBuilder()
  m = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.6))
  b.add_instance("box", size=(2.0 * s, 2.0 * s, 0.05 * s), material=m, xform=_xform((0.0, 0.0, -0.05 * s)))
  b.add_instance("box", size=(0.2 * s, 0.2 * s, 0.2 * s), material=m, xform=_xform((0.3 * s, 0.0, 0.2 * s)))
  b.add_instance("box", size=(0.02 * s, 0.02 * s, 0.4 * s), material=m, xform=_xform((-0.4 * s, 0.3 * s, 0.4 * s)))
  b.add_light(rw.Light.sun((0.3, 0.2, -0.9), illuminance=2.0))
  b.add_light(rw.Light.point((-0.2 * s, -0.3 * s, 0.6 * s), intensity=0.5 * s * s))
  return b.build()


@pytest.mark.parametrize("area_lights", ["point", "ltc"])
def test_a_millimetre_and_a_kilometre_scene_render_as_the_metre_one(area_lights: Literal["point", "ltc"]):
  """The same room at 1 mm, 1 m and 1 km gives the same image within 1 %."""
  out = {}
  for s in (1.0e-3, 1.0, 1.0e3):
    settings = {"lighting": rw.settings.Lights(area_lights=area_lights)}
    r = render_host(_scaled_room(s), (0.0, -1.5 * s, 1.2 * s), (0.383, 0.0, 0.0, 0.924), fovy=50.0, res=32, settings=settings)
    out[s] = required(r.outputs.hdr).numpy()[0, 0, ..., :3].mean(-1)
  base = out[1.0]
  for s in (1.0e-3, 1.0e3):
    rel = float(np.abs(out[s] - base).mean() / base.mean())
    assert rel < 0.01, (s, rel)


def _slab(light: rw.Light, *, casts: bool = True) -> rw.Scene:
  """A floor under an opaque slab (x < 0) 2 m up (casting shadows or not: USD
  `primvars:doNotCastShadows`), lit by `light`."""
  b = rw.SceneBuilder()
  m = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), base_metalness=0.0, specular_roughness=1.0))
  b.add_instance("box", size=(20.0, 20.0, 0.05), material=m, xform=_xform((0.0, 0.0, -0.05)))
  flags = rw.scene.InstanceFlags.DEFAULT
  if not casts:
    flags &= ~rw.scene.InstanceFlags.CAST_SHADOW
  b.add_instance("box", size=(5.0, 5.0, 0.01), material=m, xform=_xform((-5.0, 0.0, 2.0)), flags=flags)
  b.add_light(light)
  return b.build()


def _rect(*, shadows: bool = True) -> rw.Light:
  """A 1 m rect light 3 m up, casting shadows or not (UsdLux ShadowAPI `shadow:enable`)."""
  return rw.Light(
    kind=rw.scene.LightKind.RECT, intensity=50.0, width=1.0, height=1.0, shadow_enable=shadows, xform=_xform((0.0, 0.0, 3.0))
  )


@pytest.mark.parametrize("samples", [2, 4])
def test_soft_shadow_error_is_blue_noise(samples: int):
  """A few shadow rays are unbiased, and neighbours sample complementary parts of the light: 2 x 2
  blocks err far less than white noise would."""
  ltc = {"lighting": rw.settings.Lights(area_lights="ltc")}
  c, s = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
  turn = np.array([[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 3.0]])  # the slab's edge crosses it diagonally
  host = _slab(rw.Light(kind=rw.scene.LightKind.RECT, intensity=50.0, width=1.0, height=1.0, xform=turn))
  open_ = _render(host, (0.0, 0.0, 0.5), {**ltc, "shadows.enabled": False}).mean()
  v = _render(host, (0.0, 0.0, 0.5), {**ltc, "shadows": rw.settings.Shadows(samples=samples)}, res=32).mean(-1) / open_
  ref = _render(host, (0.0, 0.0, 0.5), {**ltc, "shadows": rw.settings.Shadows(samples=256)}, res=32).mean(-1) / open_
  assert abs(v.mean() - ref.mean()) < 0.03, (v.mean(), ref.mean())
  pixel = float((v - ref).std())
  blocks = (v - ref).reshape(16, 2, 16, 2).mean(axis=(1, 3))
  assert pixel > 0.05, pixel  # a penumbra, a few rays: per-pixel noise
  assert float(blocks.std()) < 0.3 * pixel, (float(blocks.std()), pixel)


def test_bulb_soft_shadow_samples_are_stratified():
  """Across the penumbra of a bulb, 4 samples average to 256."""
  bulb = rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=50.0, radius=0.5, xform=_xform((0.0, 0.0, 3.0)))
  host = _slab(bulb)
  point = {"lighting": rw.settings.Lights(area_lights="point")}
  for x in (-0.6, 0.0, 0.6):
    v = _render(host, (x, 0.0, 0.5), {**point, "shadows": rw.settings.Shadows(samples=4)}, res=24).mean()
    want = _render(host, (x, 0.0, 0.5), {**point, "shadows": rw.settings.Shadows(samples=256)}, res=24).mean()
    assert abs(v - want) < 0.05 * want, (x, v, want)


@pytest.mark.parametrize("translucent", ["transmittance", "off"])
@pytest.mark.parametrize("area_lights", ["point", "ltc"])
def test_an_instance_that_casts_no_shadow_lets_the_light_through(translucent: str, area_lights: str):
  """USD doNotCastShadows: no shadow, hard or soft, in every translucent mode; a casting slab
  blocks."""
  for samples in (1, 4):
    s = {
      "lighting": rw.settings.Lights(area_lights=area_lights),  # pyrefly: ignore[bad-argument-type]
      "shadows": rw.settings.Shadows(samples=samples, translucent=translucent),  # pyrefly: ignore[bad-argument-type]
    }
    lit = _render(_slab(_rect()), (-1.5, 0.0, 0.5), {**s, "shadows.enabled": False}).mean()
    under = _render(_slab(_rect(), casts=False), (-1.5, 0.0, 0.5), s).mean()
    blocked = _render(_slab(_rect()), (-1.5, 0.0, 0.5), s).mean()
    assert under == pytest.approx(lit, rel=0.03), (samples, under, lit)
    assert blocked < 0.02 * lit, (samples, blocked, lit)


def test_a_light_without_shadows_is_not_blocked():
  """UsdLux `shadow:enable = 0`: unshadowed under the slab, hard or soft."""
  for samples in (1, 4):
    s = {"lighting": rw.settings.Lights(area_lights="ltc"), "shadows": rw.settings.Shadows(samples=samples)}
    lit = _render(_slab(_rect()), (-1.5, 0.0, 0.5), {**s, "shadows.enabled": False}).mean()
    under = _render(_slab(_rect(shadows=False)), (-1.5, 0.0, 0.5), s).mean()
    assert under == pytest.approx(lit, rel=0.03), (samples, under, lit)


@pytest.mark.parametrize("area_lights", ["point", "ltc"])
def test_tinted_glass_casts_colored_soft_and_area_shadows(area_lights: str):
  """Soft and area-light shadows of red glass are red."""
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), base_metalness=0.0, specular_roughness=1.0))
  red_glass = b.add_material(
    rw.Material(
      base_color=(1.0, 0.05, 0.05),
      specular_roughness=0.1,
      geometry_opacity=0.2,
      ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND),
    )
  )
  b.add_instance("box", size=(6.0, 6.0, 0.05), material=floor, xform=_xform((0.0, 0.0, -0.05)))
  b.add_instance("box", size=(4.0, 4.0, 0.01), material=red_glass, xform=_xform((0.0, 0.0, 1.0)))
  b.add_light(rw.Light(kind=rw.scene.LightKind.RECT, intensity=50.0, width=0.6, height=0.6, xform=_xform((0.0, 0.0, 2.5))))
  s = {
    "lighting": rw.settings.Lights(area_lights=area_lights),  # pyrefly: ignore[bad-argument-type]
    "shadows": rw.settings.Shadows(samples=4, translucent="transmittance"),
  }
  rgb = _render(b.build(), (0.0, 0.0, 0.5), s, res=8).reshape(-1, 3).mean(0)
  assert rgb[0] > 3.0 * rgb[1] and rgb[0] > 3.0 * rgb[2], (area_lights, rgb)


# An exposure at which every lamp shows: the filter leaves the others.
_LAMPS_SHOW: Final[dict[str, object]] = {"exposure.mode": "manual", "exposure.ev100": 0.0}


def _lamp_ring(n: int) -> rw.Scene:
  """A floor and a box above it, under a ring of `n` large rect lights of unequal strength."""
  b = rw.SceneBuilder()
  m = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), base_metalness=0.0, specular_roughness=1.0))
  b.add_instance("box", size=(6.0, 6.0, 0.05), material=m, xform=_xform((0.0, 0.0, -0.05)))
  b.add_instance("box", size=(0.35, 0.35, 0.35), material=m, xform=_xform((0.0, 0.0, 0.6)))
  for i in range(n):
    a = 2.0 * math.pi * i / n
    where = _xform((1.2 * math.cos(a), 1.2 * math.sin(a), 2.6))
    b.add_light(rw.Light(kind=rw.scene.LightKind.RECT, intensity=30.0 + 9.0 * i, width=0.6, height=0.6, xform=where))
  return b.build()


@pytest.mark.parametrize("casters", [2, 4, 8])
@pytest.mark.parametrize("samples", [1, 2])
def test_penumbra_filter_softens_the_shadow_of_every_traced_light(samples: int, casters: int):
  """Six lamps, some traced: the filter brings the image closer to 8 rays per lamp."""
  scene = _lamp_ring(6)

  def image(shadows: rw.settings.Shadows) -> np.ndarray:
    r = render_host(scene, (0.0, 0.0, 2.4), fovy=80.0, res=192, settings={"shadows": shadows, **_LAMPS_SHOW})
    return required(r.outputs.hdr).numpy()[0, 0, ..., :3].copy()

  many = image(rw.settings.Shadows(max_casters=casters, samples=8))
  hard = np.abs(image(rw.settings.Shadows(max_casters=casters, samples=1)) - many).mean()
  filtered = np.abs(image(rw.settings.Shadows(max_casters=casters, samples=samples, filter="penumbra")) - many).mean()
  assert filtered < 0.75 * hard, (filtered, hard)


@pytest.mark.parametrize("casters", [5, 8])
@pytest.mark.parametrize("samples", [1, 2])
def test_penumbra_filter_smooths_a_budget_above_four(samples: int, casters: int):
  """Forty lamps, 5 or 8 traced: the filter brings the image closer to 64 rays per lamp and adds no
  grain."""
  scene = _lamp_ring(40)

  def image(shadows: rw.settings.Shadows) -> np.ndarray:
    settings = {"shadows": shadows, "lighting.max_exact": None, **_LAMPS_SHOW}
    r = render_host(scene, (0.0, 0.0, 2.4), fovy=80.0, res=160, settings=settings)
    assert r.features.budget == casters
    return required(r.outputs.hdr).numpy()[0, 0, ..., :3].copy()

  def grain(error: np.ndarray) -> float:
    around = sum(np.roll(error, step, axis) for step in (1, -1) for axis in (0, 1)) / 4.0
    return float(np.abs(error - around)[2:-2, 2:-2].mean())

  many = image(rw.settings.Shadows(max_casters=casters, samples=64))
  hard = image(rw.settings.Shadows(max_casters=casters, samples=1)) - many
  filtered = image(rw.settings.Shadows(max_casters=casters, samples=samples, filter="penumbra")) - many
  assert np.abs(filtered).mean() < 0.75 * np.abs(hard).mean()
  assert grain(filtered) < grain(hard)
