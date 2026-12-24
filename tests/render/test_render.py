"""Radiance against closed forms, hits against MuJoCo Warp, and light culling and budgets."""

import mujoco_warp as mjw
import numpy as np
import pytest
from conftest import MjScene, required, srgb
from fixtures.display_helpers import apply_display_transform

import raywarp as rw
from raywarp._base.types import ToneMapper
from raywarp.core.post.grading import color
from raywarp.settings.fields import OutputKind

_HDR = {"outputs": rw.Outputs.of("rgb", "hdr")}

# A camera looking straight down at a plane through a narrow frustum: every pixel sees the plane
# at (nearly) normal incidence.
_TOP_CAMERA = '<camera name="top" pos="0 0 2" xyaxes="1 0 0 0 1 0" fovy="10"/>'
_NO_HEADLIGHT = '<visual><headlight active="0"/></visual>'


def _plane_xml(material: str, light: str) -> str:
  return f"""
    <mujoco>
      {_NO_HEADLIGHT}
      <asset><material name="mat" {material}/></asset>
      <worldbody>
        {light}
        <geom type="plane" size="5 5 0.1" material="mat"/>
        {_TOP_CAMERA}
      </worldbody>
    </mujoco>
  """


def test_lambertian_plane_point_light(scene):
  """Radiance of a white Lambertian plane under a point light: (albedo / π) · I / d²."""
  intensity, height, albedo = 3.0, 1.5, 0.8
  xml = _plane_xml(
    f'rgba="{albedo} {albedo} {albedo} 1" metallic="0" roughness="1" specular="0"',
    f'<light type="point" pos="0 0 {height}" intensity="{intensity}" diffuse="1 1 1" range="1000" castshadow="false"/>',
  )
  s = scene(xml, **_HDR, post=rw.settings.Post(tone_mapper="clamp")).render()
  hdr = s.hdr()[0]
  center = hdr[16, 16]
  expected = albedo / np.pi * intensity / height**2
  np.testing.assert_allclose(center, expected, rtol=2e-3)


def test_one_candela_point_light_is_exposure_not_range(scene):
  """1 cd at 1.5 m gives 1 / (pi 1.5^2) nits at any exposure: 8-bit black at EV100 15, grey at 0."""
  xml = _plane_xml(
    'rgba="1 1 1 1" metallic="0" roughness="1" specular="0"',
    '<light type="point" pos="0 0 1.5" intensity="1" diffuse="1 1 1" castshadow="false"/>',
  )
  for ev100, black in ((14.97, True), (0.0, False)):
    s = scene(xml, **_HDR, exposure=rw.settings.Exposure(mode="manual", ev100=ev100)).render()
    np.testing.assert_allclose(s.hdr()[0, 16, 16], 1.0 / np.pi / 1.5**2, rtol=3e-3)
    assert (s.rgb()[0, 16, 16].max() == 0.0) == black


def test_hdr_holds_physical_radiance(scene):
  """Sunlight-level radiance (beyond float16 range) is stored exactly in the HDR output."""
  illuminance = 1.0e6
  xml = _plane_xml(
    'rgba="1 1 1 1" metallic="0" roughness="1" specular="0"',
    f'<light type="directional" dir="0 0 -1" intensity="{illuminance}" diffuse="1 1 1" castshadow="false"/>',
  )
  hdr = scene(xml, **_HDR).render().hdr()[0]
  np.testing.assert_allclose(hdr[16, 16], illuminance / np.pi, rtol=2e-3)


def test_fallback_directional_matches_diffuse_color(scene):
  """Unset intensity: a white Lambertian plane facing the light shows the light's diffuse color."""
  xml = _plane_xml(
    'rgba="1 1 1 1" metallic="0" roughness="1" specular="0"',
    '<light type="directional" dir="0 0 -1" diffuse="0.5 0.25 0.125" castshadow="false"/>',
  )
  s = scene(xml, post=rw.settings.Post(tone_mapper="clamp")).render()
  np.testing.assert_allclose(s.rgb()[0, 16, 16], srgb(np.array([0.5, 0.25, 0.125])), atol=2.5 / 255)


@pytest.mark.parametrize(("roughness", "rtol"), [(0, 0.01), (1, 0.02)])
def test_white_metal_reflects_all_ambient_light(scene, roughness, rtol):
  """Smooth, and rough with multiple scattering: a white metal under constant light is as bright as
  it."""
  xml = f"""
    <mujoco>
      <visual><headlight active="1" ambient="0.5 0.5 0.5" diffuse="0 0 0" specular="0 0 0"/></visual>
      <asset><material name="metal" rgba="1 1 1 1" metallic="1" roughness="{roughness}"/></asset>
      <worldbody>
        <geom type="sphere" size="0.5" material="metal"/>
        <camera name="front" pos="0 -3 0" xyaxes="1 0 0 0 0 1" fovy="5"/>
      </worldbody>
    </mujoco>
  """
  s = scene(xml, **_HDR).render()
  np.testing.assert_allclose(s.hdr()[0, 16, 16] * s.exposure, 0.5, rtol=rtol)


def _assert_hits_match_mujoco_warp(s: MjScene) -> None:
  """seg (int32 geom id, -1 on a miss) equals MuJoCo Warp's, depth up to the rays' rounding."""
  s.render()
  ref = mjw.create_render_context(s.mjm, nworld=1, cam_res=(48, 40), render_rgb=True, render_depth=True, render_seg=True)
  mjw.refit_bvh(s.m, s.d, ref)
  mjw.render(s.m, s.d, ref)
  np.testing.assert_array_equal(s.seg().reshape(1, -1), ref.seg_data.numpy()[..., 0])
  np.testing.assert_allclose(s.depth().reshape(1, -1), ref.depth_data.numpy(), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("render_rgb", [True, False])
def test_depth_and_segmentation_match_mujoco_warp(scene, render_rgb):
  xml = """
    <mujoco>
      <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>
        <geom type="plane" size="3 3 0.1"/>
        <geom type="sphere" pos="0 0 0.4" size="0.3"/>
        <geom type="box" pos="0.6 0.2 0.3" size="0.2 0.2 0.2"/>
        <geom type="capsule" pos="-0.6 0 0.3" size="0.1 0.2"/>
        <geom type="mesh" mesh="ico" pos="0.1 -0.5 0.35" euler="20 30 10"/>
        <camera name="cam" pos="0 -2.5 1.2" xyaxes="1 0 0 0 0.45 0.9"/>
      </worldbody>
      <asset>
        <mesh name="ico" scale="0.2 0.2 0.2"
          vertex="0 1 1.618  0 -1 1.618  0 1 -1.618  0 -1 -1.618  1 1.618 0  -1 1.618 0
                  1 -1.618 0  -1 -1.618 0  1.618 0 1  -1.618 0 1  1.618 0 -1  -1.618 0 -1"/>
      </asset>
    </mujoco>
  """
  outputs: set[OutputKind] = {"rgb", "depth", "seg"} if render_rgb else {"depth", "seg"}
  _assert_hits_match_mujoco_warp(scene(xml, cam_res=(48, 40), outputs=rw.Outputs.of(*outputs)))


def test_per_world_metallic(scene):
  nworld = 2
  xml = """
    <mujoco>
      <visual><headlight active="1" ambient="0.3 0.3 0.3" diffuse="0.5 0.5 0.5"/></visual>
      <asset><material name="mat" rgba="0.8 0.2 0.2 1" roughness="0.4"/></asset>
      <worldbody>
        <geom type="sphere" size="0.5" material="mat"/>
        <camera name="front" pos="0 -3 0" xyaxes="1 0 0 0 0 1" fovy="25"/>
      </worldbody>
    </mujoco>
  """
  s = scene(xml, nworld=nworld, per_world=rw.PerWorld(material=["base_metalness"]))
  per_world = np.zeros((nworld, s.mjm.nmat), dtype=np.float32)
  per_world[nworld - 1] = 1.0  # last world is metal
  s.r.per_world["material.base_metalness"].assign(per_world)
  rgb = s.render().rgb()

  # The dielectric worlds render as a renderer without the override; the metal one differs.
  single = scene(xml).render().rgb()[0]
  np.testing.assert_allclose(rgb[:-1], np.broadcast_to(single, rgb[:-1].shape))
  assert np.abs(rgb[-1] - single).max() > 0.05


@pytest.mark.parametrize("tone_mapper", ["pbr_neutral", "aces", "clamp"])
@pytest.mark.parametrize("background", [(40, 44, 55), (200, 30, 90), (255, 255, 255)])
def test_background_color_is_the_display_color(scene, tone_mapper, background):
  """Rays that hit nothing show background_color as given, whatever the tone mapper."""
  # A sphere behind the camera: every pixel misses.
  xml = f"""<mujoco>{_NO_HEADLIGHT}<worldbody>
    <geom type="sphere" size="0.1" pos="0 0 3"/><camera name="cam" pos="0 0 1" xyaxes="1 0 0 0 1 0"/>
  </worldbody></mujoco>"""
  rgb = (
    scene(
      xml,
      environment=rw.settings.Environment(background_color=tuple(c / 255.0 for c in background)),
      post=rw.settings.Post(tone_mapper=tone_mapper),
    )
    .render()
    .rgb()[0]
  )
  # PBR Neutral's shoulder only approaches pure white: within 2/255 of it.
  assert np.abs(rgb * 255.0 - np.asarray(background)).max() <= 2.0


def test_inverse_display_transform_inverts_the_kernel():
  """The inverse of every tone mapper maps back to the display values."""
  colors = np.array([[0.0, 0.0, 0.0], [0.02, 0.03, 0.05], [0.07, 0.5, 0.2], [0.9, 0.4, 0.1], [3.0, 1.0, 8.0]])
  for tone_mapper in ToneMapper:
    display = apply_display_transform(colors, int(tone_mapper))
    back = apply_display_transform(color.inverse_display_transform(display, int(tone_mapper)), int(tone_mapper))
    np.testing.assert_allclose(back, display, atol=1e-5)


def test_hdr_is_consistent_with_display_output(scene):
  xml = _plane_xml(
    'rgba="0.5 0.6 0.7 1" roughness="0.5"',
    '<light type="directional" dir="0.3 0 -1" castshadow="false"/>',
  )
  s = scene(xml, **_HDR, post=rw.settings.Post(tone_mapper="clamp")).render()
  exposure = s.exposure
  expected = srgb(np.clip(s.hdr()[0] * exposure, 0.0, 1.0))
  np.testing.assert_allclose(s.rgb()[0], expected, atol=1.5 / 255)


def _l_shape_mesh() -> str:
  """An axis-aligned L-shaped prism, inertia frame is rotated from the authored one."""

  def box(lo, hi, base):
    verts = [(x, y, z) for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])]
    faces = [(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4)]
    faces += [(2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5)]
    return verts, [tuple(i + base for i in f) for f in faces]

  v1, f1 = box((0, 0, 0), (2, 0.3, 0.2), 0)
  v2, f2 = box((0, 0.3, 0), (0.3, 1.2, 0.2), 8)
  vertex = " ".join(f"{c:g}" for v in v1 + v2 for c in v)
  face = " ".join(str(i) for f in f1 + f2 for i in f)
  return f'<mesh name="l" inertia="shell" scale="0.5 0.5 0.5" vertex="{vertex}" face="{face}"/>'


def test_reframed_mesh_bvh_matches_mujoco_warp(scene):
  """A mesh BLAS rebuilt in the authored frame gives MuJoCo Warp's hits (seg exact, depth close)."""
  xml = f"""
    <mujoco>
      <asset>{_l_shape_mesh()}</asset>
      <worldbody>
        <light pos="0.5 -0.5 3" dir="0 0 -1"/>
        <geom type="plane" size="3 3 0.1"/>
        <geom type="mesh" mesh="l" pos="-0.3 -0.2 0.1" euler="10 0 25"/>
        <camera name="cam" pos="0 -2.2 1.6" xyaxes="1 0 0 0 0.6 0.8"/>
      </worldbody>
    </mujoco>
  """
  # The software BVH (OptiX mesh GASes: test_optix.py::test_reframed_mesh_gas_matches_software).
  s = scene(
    xml,
    cam_res=(48, 40),
    outputs=rw.Outputs.of("rgb", "depth", "seg"),
    performance=rw.settings.Performance(traversal="software"),
  )
  assert s.scene.capabilities.mesh_frames and s.r.features.mesh_frames
  _assert_hits_match_mujoco_warp(s)
  assert (s.seg() == 1).sum() > 50  # the mesh fills part of the image


_BUDGET_XML = """
  <mujoco>
    <visual><headlight active="0"/></visual>
    <worldbody>
      <light name="key" type="spot" pos="0.6 -0.6 2.5" dir="-0.2 0.2 -1" cutoff="60" diffuse="0.7 0.7 0.7" castshadow="true"/>
      <light name="fill" type="spot" pos="-1.2 -0.4 2" dir="0.5 0.2 -1" cutoff="60" diffuse="0.4 0.4 0.4" castshadow="true"/>
      <light name="weak" type="spot" pos="0 1.5 2" dir="0 -0.5 -1" cutoff="60" diffuse="0.001 0.001 0.001"
        specular="0 0 0" castshadow="true"/>
      <geom type="plane" size="3 3 0.1"/>
      <geom type="box" pos="0 0 0.4" size="0.25 0.25 0.4"/>
      <camera name="cam" pos="0 -3 2.2" xyaxes="1 0 0 0 0.6 0.8"/>
    </worldbody>
  </mujoco>
"""


def test_shadow_budget(scene):
  """Shadow rays for the strongest lights only: exact without shadows, close if the rest is weak."""
  opts = {"cam_res": (48, 40)}
  full = scene(_BUDGET_XML, **opts).render().rgb()[0].astype(float)
  unshadowed = scene(_BUDGET_XML, shadows=rw.settings.Shadows(enabled=False), **opts).render().rgb()[0].astype(float)
  budget_off = (
    scene(_BUDGET_XML, shadows=rw.settings.Shadows(enabled=False, max_casters=1), **opts).render().rgb()[0].astype(float)
  )
  np.testing.assert_array_equal(budget_off, unshadowed)
  # The weak light is the one left out: the image matches full shadowing to rounding.
  two = scene(_BUDGET_XML, shadows=rw.settings.Shadows(max_casters=2), **opts).render().rgb()[0].astype(float)
  assert np.abs(two - full).max() <= 2.5 / 255
  # One shadow ray: still shadowed (darker than unshadowed), never brighter.
  one = scene(_BUDGET_XML, shadows=rw.settings.Shadows(max_casters=1), **opts).render().rgb()[0].astype(float)
  assert np.all(one <= unshadowed + 1.5 / 255) and (unshadowed - one).max() > 0.1


_CULL_XML = """
  <mujoco>
    <visual><headlight active="0"/></visual>
    <worldbody>
      <light name="near" type="point" pos="-0.6 0 1.5" diffuse="0.6 0.6 0.6" castshadow="true"/>
      <light name="walled" type="point" pos="2.5 0 1.0" diffuse="0.8 0.8 0.8" castshadow="true"/>
      <geom type="plane" size="4 4 0.1"/>
      <geom name="wall" type="box" pos="1.5 0 1.5" size="0.05 4 1.5"/>
      <geom type="sphere" pos="-0.4 0 0.3" size="0.3"/>
      <camera name="cam" pos="-0.5 -3 2" xyaxes="1 0 0 0 0.55 0.83"/>
    </worldbody>
  </mujoco>
"""


def test_light_culling(scene):
  """The light grid changes nothing with every shadow traced; a budget of one shadow leaks no light
  through the wall inside the grid (outside it every light is evaluated, with the budget's
  error)."""
  every: dict[str, object] = {"shadows.max_casters": None}
  one: dict[str, object] = {"shadows.max_casters": 1}
  off: dict[str, object] = {"lighting.light_grid": False}
  on: dict[str, object] = {"lighting.light_grid": True, "lighting.light_grid_cell": 0.5}

  def render(shadows: dict[str, object], grid: dict[str, object]) -> MjScene:
    return scene(_CULL_XML, cam_res=(48, 40), outputs=rw.Outputs.of("rgb", "position", "seg"), **shadows, **grid).render()

  full = render(every, off).rgb()[0].astype(float)
  culled = render(every, on)
  assert np.abs(culled.rgb()[0] - full).max() <= 1.5 / 255
  grid = required(culled.r.context().light_grid)
  counts = np.diff(grid.start.numpy()[:-1])  # the last entry: movable lights
  assert counts.max() == 2 and (counts == 1).any()  # the camera's side sees the near light only
  assert np.abs(render(one, off).rgb()[0] - full).max() <= 1.5 / 255
  budget = render(one, on).rgb()[0]
  hit = culled.seg()[0] >= 0
  q = (required(culled.out.position).numpy()[0, 0] - np.asarray(grid.origin)) / grid.cell
  inside = hit & np.all((q >= 0) & (q < np.asarray(grid.dims)), axis=-1)
  outside = hit & ~inside
  assert inside.any() and outside.any()
  assert np.mean(np.abs(budget - full).max(-1)[inside] <= 1.5 / 255) > 0.97
  assert np.isfinite(budget[outside]).all()


def test_image_lights_are_not_point_lights(scene):
  """An image light lights through the environment (B38), never as a point light at its position."""
  light = '<light type="image" texture="sky" pos="0 0 1.5" intensity="3" castshadow="false"/>'
  xml = _plane_xml('rgba="1 1 1 1" metallic="0" roughness="1"', light).replace(
    "<asset>", '<asset><texture name="sky" type="2d" builtin="flat" rgb1="0 0 0" width="8" height="8"/>'
  )
  s = scene(xml, **_HDR)
  assert s.scene.tables["light.strength"].numpy()[0, 0] == 0.0
  np.testing.assert_array_equal(s.render().hdr()[0], 0.0)
  # A grey image lights the plane evenly, as a uniform environment does (a point light 1.5 m above
  # would light its centre most).
  grey = scene(xml.replace('rgb1="0 0 0"', 'rgb1="0.5 0.5 0.5"'), **_HDR).render().hdr()[0]
  assert grey.min() > 0.0 and np.ptp(grey) < 0.02 * grey.mean()


def _lights_xml(n: int) -> str:
  """A white rough plane under `n` point lights of decreasing intensity, seen from above."""
  lights = "".join(
    f'<light type="point" pos="{0.3 * np.cos(k)} {0.3 * np.sin(k)} {1.0 + 0.2 * k}" intensity="{10.0 / (k + 1)}" range="1000" castshadow="false"/>'
    for k in range(n)
  )
  return _plane_xml('rgba="0.8 0.8 0.8 1" metallic="0" roughness="1" specular="0"', lights)


def test_light_cap_keeps_the_strongest_lights_exact(scene):
  """Lights beyond `lighting.max_exact` are shaded diffusely: on a matte plane nothing changes."""
  xml = _lights_xml(6)
  # Point-form lights: the cap is a punctual-light loop.
  full = scene(xml, **_HDR, lighting=rw.settings.Lights(area_lights="point", max_exact=None)).render()
  capped = scene(xml, **_HDR, lighting=rw.settings.Lights(area_lights="point", max_exact=2)).render()
  assert full.r.features.light_cap == 0 and capped.r.features.light_cap == 2
  np.testing.assert_allclose(capped.hdr()[0], full.hdr()[0], rtol=0.02)
  assert scene(xml, **_HDR, lighting=rw.settings.Lights(area_lights="point", max_exact=6)).r.features.light_cap == 0
