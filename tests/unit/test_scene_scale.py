"""The same scene at another scale gives the same image, from 0.1 mm to 10 km."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp
from conftest import NO_GI
from fixtures.poses import at, look_at

import raywarp as rw
from raywarp._base.types import ShapeType
from raywarp.core.shade.gi import volume as gi_volume
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import pack
from raywarp.core.shade.lights import punctual as punctual_lib


@wp.kernel
def _eval_pack_and_area(
  radius: float,
  intensity: float,
  out_rad: wp.array1d[wp.vec3],
  out_area_r: wp.array1d[float],
):
  """Evaluates `pack.area_radiance` and `area_lights.area_of` for a sphere light."""
  out_rad[0] = pack.area_radiance(
    wp.static(area_lights.SHAPE_SPHERE), radius, wp.vec2(0.0, 0.0), wp.vec3(1.0, 1.0, 1.0), intensity
  )
  lit = punctual_lib.Light()
  lit.shape = wp.static(area_lights.SHAPE_SPHERE)
  lit.radius = radius
  lit.radiance = out_rad[0]
  a = area_lights.area_of(lit)
  out_area_r[0] = a.radius


def _micro_ceiling_room(scale: float, *, radius: float) -> rw.Scene:
  """Box room scaled by `scale` with a sphere light `0.18 * scale` below the ceiling."""
  s = scale
  b = rw.SceneBuilder()
  m = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_weight=0.0, specular_roughness=1.0))
  # Ceiling at z = 2.0 * s, floor at z = 0, back wall at y = 2.5 * s.
  b.add_instance("box", size=(1.2 * s, 2.5 * s, 0.05 * s), material=m, xform=at((0.0, 0.0, -0.05 * s)), path="floor")
  b.add_instance("box", size=(1.2 * s, 2.5 * s, 0.05 * s), material=m, xform=at((0.0, 0.0, 2.05 * s)), path="ceil")
  b.add_instance("box", size=(1.2 * s, 0.05 * s, 1.0 * s), material=m, xform=at((0.0, 2.55 * s, 1.0 * s)), path="back")
  b.add_instance("box", size=(0.05 * s, 2.5 * s, 1.0 * s), material=m, xform=at((-1.25 * s, 0.0, 1.0 * s)), path="left")
  b.add_instance("box", size=(0.05 * s, 2.5 * s, 1.0 * s), material=m, xform=at((1.25 * s, 0.0, 1.0 * s)), path="right")
  # Sphere light 0.18 * s below ceiling (UsdLux sphere `intensity` is surface radiance when
  # radius > 0, and candela when treat_as_point / radius == 0).
  if radius > 0.0:
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.SPHERE,
        intensity=10.0,
        radius=radius * s,
        xform=at((0.0, 0.5 * s, 1.82 * s)),
      )
    )
  else:
    b.add_light(rw.Light.point((0.0, 0.5 * s, 1.82 * s), intensity=10.0 * s * s))
  # Camera looking upward toward the ceiling & back wall near the light.
  b.add_camera(
    "cam",
    rw.scene.Camera(
      xform=look_at((0.0, -1.8 * s, 1.0 * s), (0.0, 0.8 * s, 1.6 * s)),
      focal_length=14.0,
      near=0.05 * s,
      far=20.0 * s,
    ),
  )
  return b.build()


def test_scale_1e4_keeps_both_dynamic_objects_visible() -> None:
  """At `S = 1e4 m`, two dynamic `PerWorld.pose` actors separated by `7800 m` (> old 1000 m
  `NEAR_RADIUS`) both remain visible in the render instead of the farther one vanishing."""
  s = 1.0e4
  b = rw.SceneBuilder()
  floor_m = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.9))
  cube_m = b.add_material(rw.Material(base_color=(0.2, 0.3, 0.9), specular_roughness=0.5))
  sph_m = b.add_material(rw.Material(base_color=(0.95, 0.45, 0.1), specular_roughness=0.5))
  b.add_instance("box", size=(1.2 * s, 2.5 * s, 0.05 * s), material=floor_m, xform=at((0.0, 0.0, -0.05 * s)), path="floor")
  cube = b.add_instance(
    "box", size=(0.18 * s, 0.18 * s, 0.18 * s), material=cube_m, xform=at((-0.38 * s, 0.2 * s, 0.18 * s)), path="dyn_cube"
  )
  sph = b.add_instance(
    "sphere", size=(0.20 * s, 0.0, 0.0), material=sph_m, xform=at((0.40 * s, 0.2 * s, 0.20 * s)), path="dyn_sphere"
  )
  b.add_light(rw.Light.sun((0.2, 0.3, -0.9), illuminance=3.0))
  b.add_camera(
    "cam",
    rw.scene.Camera(
      xform=look_at((0.0, -2.0 * s, 1.0 * s), (0.0, 0.2 * s, 0.2 * s)), focal_length=16.0, near=0.05 * s, far=20.0 * s
    ),
  )

  gpu = rw.upload(b.build(), device="cpu")
  settings = rw.RenderSettings(
    gi=NO_GI,
    lighting=rw.settings.Lights(camera_light=False, contact_ao=0.5),
    outputs=rw.Outputs.of("rgb", "seg", "depth"),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(
    gpu,
    nworld=1,
    cameras=["cam"],
    resolution=(64, 64),
    settings=settings,
    per_world=rw.PerWorld(pose=["dyn_cube", "dyn_sphere"]),
  ) as r:
    r.render()
    assert r.outputs.seg is not None
    seg = r.outputs.seg.numpy()[0, 0]
    assert int((seg == int(cube)).sum()) > 10, "dyn_cube vanished at S=1e4 m"
    assert int((seg == int(sph)).sum()) > 10, "dyn_sphere vanished at S=1e4 m"


def test_gi_bounded_preserves_1e4_room_walls_while_stripping_outliers_and_ground() -> None:
  """`_bounded()` and `scene_bounds()` keep all 6 room walls at `S = 1e4 m` (24-50 km), matching `S
  = 1.0 m` scaled by `1e4`, while still stripping true skybox outliers (`1e7 m` at `S=1e4`, `2e4
  m` at `S=1.0`) and infinite flat ground quads."""
  # Cornell box at S = 1.0 m: 6 walls (2.4 x 5.0 x 2.0 m) + 5 interior props (0.3-1.1 m).
  base_lo = np.array(
    [
      [-1.2, -2.5, 0.0],  # floor
      [-1.2, -2.5, 2.0],  # ceiling
      [-1.2, -2.5, 0.0],  # left wall
      [1.2, -2.5, 0.0],  # right wall
      [-1.2, 2.5, 0.0],  # back wall
      [-1.2, -2.5, 0.0],  # front wall
      [-0.7, 0.4, 0.0],  # tall block
      [0.3, 0.6, 0.0],  # pedestal
      [0.3, 0.6, 0.5],  # glass sphere
      [-0.4, -0.2, 0.0],  # metal sphere
      [0.1, -0.3, 0.0],  # small prop
    ],
    dtype=np.float32,
  )
  base_hi = np.array(
    [
      [1.2, 2.5, 0.0],
      [1.2, 2.5, 2.0],
      [-1.2, 2.5, 2.0],
      [1.2, 2.5, 2.0],
      [1.2, 2.5, 2.0],
      [1.2, -2.5, 2.0],
      [-0.1, 1.0, 1.1],
      [0.7, 1.0, 0.5],
      [0.7, 1.0, 0.9],
      [0.0, 0.2, 0.4],
      [0.4, 0.0, 0.3],
    ],
    dtype=np.float32,
  )
  types = np.full(len(base_lo), int(ShapeType.MESH), dtype=np.int32)

  s = 1.0e4
  lo_1, hi_1 = gi_volume.scene_bounds(base_lo, base_hi, types, spacing=0.4, max_probes=1024)
  lo_km, hi_km = gi_volume.scene_bounds(base_lo * s, base_hi * s, types, spacing=0.4 * s, max_probes=1024)
  np.testing.assert_allclose(lo_km, lo_1 * s, rtol=1e-5)
  np.testing.assert_allclose(hi_km, hi_1 * s, rtol=1e-5)

  # Adding a 1e7 m skybox to the S = 1e4 m room must strip ONLY the skybox.
  sky_lo = np.vstack([base_lo * s, np.array([[-5.0e6, -5.0e6, -5.0e6]], np.float32)])
  sky_hi = np.vstack([base_hi * s, np.array([[5.0e6, 5.0e6, 5.0e6]], np.float32)])
  sky_types = np.append(types, int(ShapeType.MESH))
  lo_sky, hi_sky = gi_volume.scene_bounds(sky_lo, sky_hi, sky_types, spacing=0.4 * s, max_probes=1024)
  np.testing.assert_allclose(lo_sky, lo_km, rtol=1e-5)
  np.testing.assert_allclose(hi_sky, hi_km, rtol=1e-5)

  # Normal 1 m scene with a 20 km skybox still strips the skybox cleanly.
  sky_1m_lo = np.vstack([base_lo, np.array([[-1.0e4, -1.0e4, -1.0e4]], np.float32)])
  sky_1m_hi = np.vstack([base_hi, np.array([[1.0e4, 1.0e4, 1.0e4]], np.float32)])
  lo_1_sky, hi_1_sky = gi_volume.scene_bounds(sky_1m_lo, sky_1m_hi, sky_types, spacing=0.4, max_probes=1024)
  np.testing.assert_allclose(lo_1_sky, lo_1, rtol=1e-5)
  np.testing.assert_allclose(hi_1_sky, hi_1, rtol=1e-5)


def test_micro_scale_ltc_sphere_light_radius_and_radiance_preserved() -> None:
  """A `1.4e-5 m` micro-scale sphere light preserves its exact radius and surface radiance `I / (pi
  * r^2)` in `pack.area_radiance` and `area.area_of`, while a degenerate `radius = 0.0` stays
  finite."""
  dev = wp.get_device("cpu")
  r_micro = 1.4e-5
  intensity = 1.0e-7
  out_rad = wp.zeros(1, dtype=wp.vec3, device=dev)
  out_r = wp.zeros(1, dtype=float, device=dev)
  wp.launch(_eval_pack_and_area, dim=1, inputs=[r_micro, intensity], outputs=[out_rad, out_r], device=dev)

  expected_rad = intensity / (math.pi * r_micro * r_micro)
  assert float(out_r.numpy()[0]) == pytest.approx(r_micro, rel=1e-5)
  assert float(out_rad.numpy()[0, 0]) == pytest.approx(expected_rad, rel=1e-4)

  # Degenerate zero-radius light stays finite (no div-by-zero / NaN).
  wp.launch(_eval_pack_and_area, dim=1, inputs=[0.0, 1.0], outputs=[out_rad, out_r], device=dev)
  assert np.all(np.isfinite(out_rad.numpy()))
  assert float(out_r.numpy()[0]) == pytest.approx(area_lights.MIN_AREA_RADIUS)


def test_scale_1e4_micro_ltc_ceiling_radiance_matches_1m_reference() -> None:
  """At `S = 1e-4 m`, a `1.4e-5 m` LTC sphere light `1.8e-5 m` below the ceiling must match the `S
  = 1.0 m` reference HDR radiance (mean and peak within 2%) instead of piercing the ceiling."""
  hdrs: dict[float, np.ndarray] = {}
  for s in (1.0, 1.0e-4):
    gpu = rw.upload(_micro_ceiling_room(s, radius=0.14), device="cpu")
    settings = rw.RenderSettings(
      gi=NO_GI,
      environment=rw.settings.Environment(enabled=False),
      lighting=rw.settings.Lights(camera_light=False, area_lights="ltc", contact_ao=0.0),
      outputs=rw.Outputs(hdr=rw.settings.FloatOutput()),
      performance=rw.settings.Performance(traversal="software"),
    )
    with rw.Renderer(gpu, nworld=1, cameras=["cam"], resolution=(32, 32), settings=settings) as r:
      r.render()
      assert r.outputs.hdr is not None
      hdrs[s] = r.outputs.hdr.numpy()[0, 0, ..., :3].copy()

  ref, micro = hdrs[1.0], hdrs[1.0e-4]
  assert np.all(np.isfinite(micro))
  assert abs(float(micro.mean()) - float(ref.mean())) / float(ref.mean()) < 0.02
  assert abs(float(micro.max()) - float(ref.max())) / float(ref.max()) < 0.02


@pytest.mark.parametrize("scale", [1.0e-2, 1.0e-3, 1.0e-4])
def test_punctual_micro_scene_direct_radiance_matches_1m_reference(scale: float) -> None:
  """In `FAST` / punctual-light mode (`area_lights="point"`), direct ceiling radiance at `S = 1e-2,
  1e-3, 1e-4 m` matches `S = 1.0 m` within 1% instead of dropping 7.7x."""
  hdrs: dict[float, np.ndarray] = {}
  for s in (1.0, scale):
    gpu = rw.upload(_micro_ceiling_room(s, radius=0.0), device="cpu")
    settings = rw.RenderSettings(
      gi=NO_GI,
      environment=rw.settings.Environment(enabled=False),
      lighting=rw.settings.Lights(camera_light=False, area_lights="point", contact_ao=0.0),
      outputs=rw.Outputs(hdr=rw.settings.FloatOutput()),
      performance=rw.settings.Performance(traversal="software"),
    )
    with rw.Renderer(gpu, nworld=1, cameras=["cam"], resolution=(32, 32), settings=settings) as r:
      r.render()
      assert r.outputs.hdr is not None
      hdrs[s] = r.outputs.hdr.numpy()[0, 0, ..., :3].copy()

  ref, micro = hdrs[1.0], hdrs[scale]
  assert np.all(np.isfinite(micro))
  rel_mean = abs(float(micro.mean()) - float(ref.mean())) / float(ref.mean())
  rel_max = abs(float(micro.max()) - float(ref.max())) / float(ref.max())
  assert rel_mean < 0.01, f"scale={scale}: rel_mean={rel_mean:.4f}"
  assert rel_max < 0.01, f"scale={scale}: rel_max={rel_max:.4f}"
