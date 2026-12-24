"""Direct light: area lights, portals, light grid, culling and shadows."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import warp as wp
from conftest import NO_GI, required
from fixtures.poses import at, look_at

import raywarp as rw
from raywarp._base.records import record_field
from raywarp._base.types import LightType
from raywarp._base.warp_structs import warp_struct
from raywarp.core.kernels import lighting, wf_common
from raywarp.core.kernels.abi import toggles
from raywarp.core.pipeline.frame import fields_changing
from raywarp.core.pipeline.gpu_scene.binding import Slots
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import evaluators, ltc, pack, sources
from raywarp.core.shade.lights import flood as light_flood
from raywarp.core.shade.lights import grid as light_grid
from raywarp.core.shade.lights import portals as portals_lib
from raywarp.core.shade.lights import punctual as punctual_lib
from raywarp.core.shade.lights import ranking as light_ranking
from raywarp.core.shade.lights.punctual import Light, Lights
from raywarp.core.shade.materials.material import Lobes
from raywarp.core.shade.shadows import penumbra as shadow_penumbra
from raywarp.core.trace.context import RendererTables
from raywarp.core.trace.optix import dispatch as optix_dispatch
from raywarp.core.trace.optix import rich_post
from raywarp.core.trace.optix.wavefront import WavefrontRenderer
from raywarp.core.trace.rays import seeds
from raywarp.scene import Light as Light_scene
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model.lights import LightKind
from raywarp.scene.model.material import Material, RaywarpExt
from raywarp.scene.model.scene import Camera
from raywarp.scene.model.types import AlphaMode, InstanceKind

CPU = wp.get_device("cpu")


@wp.struct
class _LtcHolder:
  ltc_minv: wp.Texture2D
  ltc_mag: wp.Texture2D


@wp.struct
class _RecGeo:
  rec_origin: wp.array[wp.vec3]
  rec_normal: wp.array[wp.vec3]
  rec_dir: wp.array[wp.vec3]
  rec_dist: wp.array[float]


@wp.kernel
def _eval_pattern_kernel(
  frame: int,
  count: int,
  nlight: int,
  li: int,
  out_rank: wp.array1d[int],
  out_pts: wp.array2d[wp.vec2],
):
  idx = wp.tid()
  y = idx // 8
  x = idx - y * 8
  sh_seed = seeds.shading_seed(0, 0, 0, x, y, 8)
  stream = seeds.temporal_pixel_stream(0, frame)
  pat = area_lights.pattern_of(sh_seed, stream, nlight, li, count)
  out_rank[idx] = pat[0] // count
  for k in range(count):
    out_pts[idx, k] = area_lights.pattern_point(pat, k)


@wp.kernel
def _eval_horizon_fallback_kernel(
  shape: int,
  out_pt: wp.array1d[wp.vec3],
):
  al = area_lights.AreaLight()
  al.shape = shape
  al.center = wp.vec3(0.0, 0.0, 2.0)
  al.axis_x = wp.vec3(1.0, 0.0, 0.0)
  al.axis_y = wp.vec3(0.0, 1.0, 0.0)
  al.normal = wp.vec3(0.0, 0.0, -1.0)
  al.half = wp.vec2(1.0, 1.0)
  al.radius = 0.5
  n = wp.vec3(0.0, 1.0, 0.0)
  out_pt[0] = area_lights.horizon_fallback_point(al, n)


def _simple_scene() -> rw.scene.Scene:
  b = SceneBuilder()
  m = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.6))
  b.add_instance(InstanceKind.PLANE, xform=at(), size=(10.0, 10.0, 0.1), material=m)
  b.add_light(Light_scene.sun((0.3, -0.4, -1.0), illuminance=5.0))
  b.add_camera("main", Camera(xform=at((0.0, -3.0, 1.5)), focal_length=24.0))
  return b.build()


def _render_cpu(scene: rw.Scene, settings: rw.RenderSettings, *, res: tuple[int, int] = (48, 36)) -> rw.RenderOutputs:
  """The outputs of one frame of `scene` on the CPU."""
  cfg = settings.replace(**{"performance.traversal": "software"})
  with rw.Renderer(rw.upload(scene, device="cpu"), nworld=1, resolution=res, settings=cfg) as r:
    return r.render()


def _rgb(scene: rw.Scene, settings: rw.RenderSettings, *, res: tuple[int, int] = (48, 36)) -> np.ndarray:
  """(..., 3) display colors of one frame."""
  rgb = _render_cpu(scene, settings, res=res).rgb
  assert rgb is not None
  return rgb.numpy()[..., :3].astype(np.int32)


def _simple_sun_scene() -> rw.scene.Scene:
  b = SceneBuilder()
  m = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.6))
  b.add_instance(InstanceKind.PLANE, xform=at(), size=(10.0, 10.0, 0.1), material=m)
  b.add_instance(InstanceKind.BOX, xform=at((0.0, 0.0, 0.5)), size=(0.3, 0.3, 0.3), material=m)
  b.add_light(Light_scene.sun((0.3, -0.4, -1.0), illuminance=5.0, angle=0.05))
  b.add_camera("main", Camera(xform=at((0.0, -3.0, 1.5)), focal_length=24.0))
  return b.build()


@wp.kernel
def _fill_test_soft(
  w_in: int,
  meta_out: wp.array2d[wp.uint32],
  unsh_out: wp.array2d[wp.uint32],
  hdr_out: wp.array2d[wp.vec3],
):
  ww, idx = wp.tid()
  x = idx % w_in
  st = 1 if x < (w_in // 2 + ww) else 2
  gm = shadow_penumbra.pack_geom_meta(wp.vec3(0.0, 0.0, 1.0), 3.0)
  meta_out[ww, idx] = shadow_penumbra.pack_soft_meta(gm, 1.5, st)
  u_col = wp.vec3(1.0 + 0.25 * float(ww), 0.8, 0.6)
  unsh_out[ww, idx] = shadow_penumbra.pack_rgb9e5(u_col)
  hdr_out[ww, idx] = u_col if st == 1 else wp.vec3(0.0)


def _light_linked_scene() -> rw.scene.Scene:
  """Red light -> LeftBox (Blocker excluded from shadowLink); blue light -> RightBox."""
  b = SceneBuilder()
  white = b.add_material(Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.85))
  # Instance 0: LeftBox, Instance 1: RightBox, Instance 2: Blocker above LeftBox.
  b.add_instance(InstanceKind.BOX, xform=at((-1.0, 0.0, 0.0)), size=(0.5, 0.5, 0.5), material=white)
  b.add_instance(InstanceKind.BOX, xform=at((1.0, 0.0, 0.0)), size=(0.5, 0.5, 0.5), material=white)
  b.add_instance(InstanceKind.BOX, xform=at((-1.0, 0.0, 1.5)), size=(0.4, 0.4, 0.4), material=white)
  # Light_scene 0: Red above LeftBox; Light_scene 1: Blue above RightBox.
  b.add_light(
    Light_scene(
      kind=LightKind.SPHERE,
      intensity=20000.0,
      radius=0.05,
      color=(1.0, 0.0, 0.0),
      shadow_enable=True,
      xform=at((-1.0, 0.0, 3.0)),
    )
  )
  b.add_light(
    Light_scene(
      kind=LightKind.SPHERE,
      intensity=20000.0,
      radius=0.05,
      color=(0.0, 0.0, 1.0),
      shadow_enable=True,
      xform=at((1.0, 0.0, 3.0)),
    )
  )
  # Bit 0 = LeftBox group, Bit 1 = RightBox group, Bit 2 = Blocker group.
  # Light_scene 0 lights bit 0 and casts shadows only from bits 0|1 (excludes Blocker bit 2).
  # Light_scene 1 lights bit 1 and casts shadows from all bits.
  b.set_light_linking(
    light_link=[0x1, 0x2],
    shadow_link=[0x3, 0xFFFFFFFFFFFFFFFF],
    inst_light_link=[0x1, 0x2, 0x4],
    inst_shadow_link=[0x1, 0x2, 0x4],
  )
  b.add_camera("main", Camera(xform=look_at((0.0, -3.5, 1.2), (0.0, 0.0, 0.2)), focal_length=24.0))
  return b.build()


def _psnr_db(actual: np.ndarray, reference: np.ndarray) -> float:
  a = np.asarray(actual, dtype=np.float64)
  b = np.asarray(reference, dtype=np.float64)
  mse = float(np.mean((a - b) ** 2))
  if mse <= 1.0e-18:
    return 99.0
  peak = max(float(np.max(b)), 1.0)
  return float(10.0 * np.log10((peak * peak) / mse))


def test_reflection_directional_light_not_attenuated_when_shadows_disabled() -> None:
  """With `shadows.enabled=False`, directional sun light at a reflection hit must NOT be attenuated
  by GI `sun_visibility`."""
  b = rw.SceneBuilder()
  mirror = b.add_material(rw.Material(base_color=(0.95, 0.95, 0.95), base_metalness=1.0, specular_roughness=0.02))
  wall = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.9))
  # Floor mirror at z=0, overhead occluder at z=2.5 blocking sun onto wall at y=2.0.
  b.add_instance("box", material=mirror, size=(4.0, 4.0, 0.05), xform=at((0.0, 0.0, 0.0)))
  b.add_instance("box", material=wall, size=(4.0, 0.1, 2.0), xform=at((0.0, 2.0, 1.0)))
  b.add_instance("box", material=wall, size=(4.0, 4.0, 0.1), xform=at((0.0, 2.0, 2.5)))
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.DISTANT,
      intensity=15.0,
      shadow_enable=True,
      xform=at((0.0, 0.0, 5.0)),
    )
  )
  gpu = rw.upload(b.build(), device="cpu")
  angle = -math.atan2(0.6, 0.8)
  pose = np.array([[[0.0, -1.5, 1.0, math.sin(angle / 2.0), 0.0, 0.0, math.cos(angle / 2.0)]]], dtype=np.float32)

  base = {
    "outputs": rw.Outputs.of("rgb", "hdr", "direct"),
    "exposure": rw.settings.Exposure(mode="manual", ev100=1.0),
    "shadows": rw.settings.Shadows(enabled=False),
    "reflections": rw.settings.Reflections(enabled=True, shadows="off"),
    "environment": rw.settings.Environment(enabled=False),
    "performance": rw.settings.Performance(traversal="software"),
  }
  with rw.Renderer(
    gpu, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(16, 16), settings=rw.RenderSettings(gi=NO_GI, **base)
  ) as r_nogi:
    r_nogi.camera_pose.assign(pose)
    hdr_nogi = required(r_nogi.render().hdr).numpy()[0, 0]

  with rw.Renderer(
    gpu,
    nworld=1,
    cameras=[rw.CameraSpec(fovy=50.0)],
    resolution=(16, 16),
    settings=rw.RenderSettings(gi=rw.settings.GI(enabled=True, spacing=0.6, rays=16), **base),
  ) as r_gi:
    r_gi.camera_pose.assign(pose)
    hdr_gi = required(r_gi.render().hdr).numpy()[0, 0]

  # With shadows disabled, GI can only ADD bounce light; it must never DARKEN reflected direct sun!
  assert float(hdr_gi.mean()) >= float(hdr_nogi.mean()) * 0.98


def test_bound_light_cast_shadow_counts_every_light(monkeypatch: pytest.MonkeyPatch) -> None:
  """A light whose bound `light.cast_shadow` is off now still counts as a caster: it may turn on."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.8))
  b.add_instance("box", material=mat, size=(4.0, 4.0, 0.05), xform=at((0.0, 0.0, 0.0)))
  b.add_instance("box", material=mat, size=(0.25, 0.25, 0.25), xform=at((0.0, 0.0, 0.6)))
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.DISTANT,
      intensity=20.0,
      shadow_enable=False,
      xform=at((0.0, 0.0, 3.0)),
    )
  )
  gpu = rw.upload(b.build(), device="cpu")
  # Simulate a mutable bound `light.cast_shadow` slot starting at False.
  cast_arr = wp.array([[False]], dtype=bool, device="cpu")
  orig_slots = gpu.binding.slots

  def _bound_slots(sim: None) -> Slots:
    d: Slots = dict(orig_slots(sim))
    d["light.cast_shadow"] = cast_arr
    return d

  monkeypatch.setattr(gpu.binding, "slots", _bound_slots)

  cfg = rw.RenderSettings(
    exposure=rw.settings.Exposure(mode="manual", ev100=2.0),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg) as r:
    ctx = r.context()
    assert optix_dispatch._count_casters_raw(ctx) == 1


def test_portal_mis_boundary_samples_have_no_firefly_spike() -> None:
  """Boundary stratified samples (`u = 0.0, 1.0 - 1e-7, 1.0`) and oblique portal origins never drop
  the generating portal's PDF to 0 or cause >100x MIS weight spikes."""
  dev = wp.get_device("cpu")

  @wp.kernel
  def _eval_portal_mis(
    table: portals_lib.PortalTable,
    origins: wp.array1d[wp.vec3],
    uvs: wp.array1d[wp.vec2],
    out_sph_w: wp.array1d[float],
    out_sa: wp.array1d[float],
  ):
    i = wp.tid()
    org = origins[i]
    uv = uvs[i]
    # u_pick = 0.05 < PORTAL_SAMPLE_PROB (0.25) -> selects portal 0.
    _ds, ws = portals_lib.sample_sphere_mis(table, org, wp.vec3(0.0, 0.0, 1.0), 0.05, uv[0], uv[1])
    out_sph_w[i] = ws
    out_sa[i] = portals_lib.portal_solid_angle(table.portals[0], org)

  # Small distant portal so solid angle `sa` is tiny (~0.004 sr): dropping `pdf_p` would spike ws
  # to 4/3 (~1.33) instead of the true ~0.0012 (a >1000x spike!).
  p = portals_lib.Portal()
  p.center = wp.vec3(0.3, -0.2, 5.0)
  p.axis_x = wp.vec3(1.0, 0.0, 0.0)
  p.axis_y = wp.vec3(0.0, 1.0, 0.0)
  p.normal = wp.vec3(0.0, 0.0, -1.0)
  p.half = wp.vec2(0.15, 0.15)
  table = portals_lib.PortalTable()
  table.portals = wp.array([p], dtype=portals_lib.Portal, device=dev)
  table.nportal = 1

  edge_vals = [0.0, 1.0e-7, 0.5, 1.0 - 1.0e-7, 1.0]
  orig_list = [[0.0, 0.0, 0.0], [3.5, -2.5, 4.8], [-4.0, 3.0, 4.95]]
  origins = []
  uvs = []
  for o in orig_list:
    for u1 in edge_vals:
      for u2 in edge_vals:
        origins.append(o)
        uvs.append([u1, u2])
  n = len(origins)
  out_s = wp.zeros(n, dtype=float, device=dev)
  out_sa = wp.zeros(n, dtype=float, device=dev)
  wp.launch(
    _eval_portal_mis,
    dim=n,
    inputs=[table, wp.array(origins, dtype=wp.vec3, device=dev), wp.array(uvs, dtype=wp.vec2, device=dev)],
    outputs=[out_s, out_sa],
    device=dev,
  )
  ws = out_s.numpy()
  sa = out_sa.numpy()
  assert np.all(np.isfinite(ws))
  # Sphere branch: pdf_mix >= 0.25 / sa + 0.75 / (4*pi), so ws <= (1/(4*pi)) / (0.25/sa) = sa / pi!
  upper_s = sa / np.pi + 1e-6
  assert np.all(ws <= upper_s), f"Portal sphere MIS boundary spike: max(ws/upper)={float((ws / upper_s).max()):.2f}"


@pytest.mark.parametrize("max_exact", [None, 2])
def test_capped_overflow_lights_do_not_bleed_through_solid_wall(max_exact: int | None) -> None:
  """6 bright lights behind a wall leave its other side black, also those above
  `lighting.max_exact`, which have no shadow ray of their own."""
  b = rw.SceneBuilder()
  white = b.add_material(rw.Material(base_color=(0.9, 0.9, 0.9), base_metalness=0.0, specular_roughness=1.0))
  b.add_instance("box", size=(4.0, 4.0, 0.05), material=white, xform=at((0.0, 0.0, 0.0)))
  b.add_instance("box", size=(40.0, 40.0, 0.05), material=white, xform=at((0.0, 0.0, 2.0)))
  for i in range(6):
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.SPHERE,
        intensity=500.0,
        radius=0.0,
        color=(0.0, 1.0, 1.0),
        xform=at((-1.25 + 0.5 * i, 0.0, 4.0)),
      )
    )
  settings = rw.RenderSettings().replace(
    {
      "outputs": rw.Outputs.of("hdr"),
      "performance.traversal": "software",
      "environment.enabled": False,
      "gi.enabled": False,
      "lighting.camera_light": False,
      "lighting.light_grid": False,
      "lighting.max_exact": max_exact,
    }
  )
  gpu = rw.upload(b.build(), device="cpu")
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(8, 8), settings=settings) as r:
    r.camera_pose.assign(np.array([[[0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0]]], np.float32))
    r.render()
    assert r.outputs.hdr is not None
    np.testing.assert_array_equal(r.outputs.hdr.numpy()[..., :3], 0.0)


def test_light_grid_drops_strictly_out_of_cone_spot_and_cosine_pairs() -> None:
  """`light_grid._pairs` excludes cells strictly outside a spotlight cone or behind a cosine
  emitter's horizon (with bounding-sphere + emitter margin), while keeping in-cone cells."""
  spot = Light()
  spot.type = punctual_lib.LIGHT_SPOT
  spot.pos = wp.vec3(0.5, 0.5, 5.0)
  spot.dir = wp.vec3(0.0, 0.0, -1.0)
  spot.cos_outer = math.cos(math.radians(20.0))
  spot.cos_inner = math.cos(math.radians(10.0))
  spot.intensity = 100.0
  spot.color = wp.vec3(1.0)
  spot.range = math.inf
  spot.attenuation = wp.vec3(1.0, 0.0, 0.0)

  cos_l = Light()
  cos_l.type = punctual_lib.LIGHT_COSINE
  cos_l.pos = wp.vec3(0.5, 0.5, 0.0)
  cos_l.dir = wp.vec3(0.0, 0.0, 1.0)
  cos_l.cos_outer = punctual_lib.NO_CONE
  cos_l.intensity = 100.0
  cos_l.color = wp.vec3(1.0)
  cos_l.range = math.inf
  cos_l.attenuation = wp.vec3(1.0, 0.0, 0.0)

  lit = Lights()
  lit.lights = wp.array([spot, cos_l], dtype=Light, device=CPU).reshape((1, 2))
  lit.nlight = 2
  # Cells along +z: z in [-5,-4] (behind cosine, inside spot), [6,7] (behind spot, ahead of cosine).
  # Plus cell at x in [5, 6], z in [4, 5] (strictly outside 20 deg spot cone).
  # Use a 6x1x12 grid with lo=(0, 0, -5), cell=1.0 -> dims=[6, 1, 12] (72 cells).
  dims = [6, 1, 12]
  ncell = 6 * 1 * 12
  mask = np.zeros((ncell, 2), dtype=bool)
  c_in_spot = 0 + 0 * 6 + 1 * 6  # (0, 0, 1) -> centre (0.5, 0.5, -3.5): inside spot, behind cosine
  c_out_spot = 5 + 0 * 6 + 9 * 6  # (5, 0, 9) -> centre (5.5, 0.5, 4.5): outside 20 deg spot cone, ahead of cosine
  c_behind_spot = 0 + 0 * 6 + 11 * 6  # (0, 0, 11) -> centre (0.5, 0.5, 6.5): behind spot, ahead of cosine
  for c in (c_in_spot, c_out_spot, c_behind_spot):
    mask[c, :] = True

  pairs = light_grid._pairs(mask, lit, lo=np.array((0.0, 0.0, -5.0), dtype=np.float64), cell=1.0, dims=dims)
  kept = set(zip(pairs.cells.tolist(), pairs.ids.tolist(), strict=True))
  assert (c_in_spot, 0) in kept
  assert (c_out_spot, 0) not in kept
  assert (c_behind_spot, 0) not in kept
  assert (c_in_spot, 1) not in kept
  assert (c_out_spot, 1) in kept
  assert (c_behind_spot, 1) in kept


def test_area_light_below_the_horizon_and_sample_rect_center_guard() -> None:
  """An LTC area light behind a surface leaves it dark, and `sample_rect` handles `u[0]=0.5`
  (`sin(-pi) == 0`) on centered symmetric rects with zero NaNs."""
  dev = wp.get_device("cpu")
  eval_area = area_lights.make_eval_area_light(clearcoat=False)
  ltc_minv, ltc_mag = ltc.ltc_textures(dev)
  make_fr = ltc.make_frame_func(clearcoat=False)

  @wp.kernel
  def _check_area(holder: _LtcHolder, out_rad: wp.array[wp.vec3], out_pt: wp.array[wp.vec3]):
    # Surface at origin with normal +z, rect light behind it at z = -1 emitting toward +z.
    al = area_lights.AreaLight()
    al.shape = wp.static(area_lights.SHAPE_RECT)
    al.center = wp.vec3(0.0, 0.0, -1.0)
    al.normal = wp.vec3(0.0, 0.0, 1.0)
    al.axis_x = wp.vec3(1.0, 0.0, 0.0)
    al.axis_y = wp.vec3(0.0, 1.0, 0.0)
    al.half = wp.vec2(0.5, 0.5)
    al.radius = 0.5
    al.radiance = wp.vec3(10.0, 10.0, 10.0)
    al.range = 0.0

    lobes = Lobes()
    lobes.perceptual_roughness = 0.5
    lobes.alpha = 0.25
    lobes.f0 = wp.vec3(0.04)
    lobes.f90 = wp.vec3(1.0)
    lobes.energy_comp = wp.vec3(1.0)
    lobes.diffuse_color = wp.vec3(0.1, 0.2, 0.05)

    n = wp.vec3(0.0, 0.0, 1.0)
    fr = make_fr(holder, lobes, n, n, 1.0)
    out_rad[0] = eval_area(al, fr, lobes, wp.vec3(0.0, 0.0, 0.0))

    # Centered symmetric rect at z = 1, sampled at u[0] = 0.5 (au = -pi -> sin(au) == 0).
    sr = area_lights.spherical_rect(
      wp.vec3(0.0, 0.0, 0.0), wp.vec3(-1.0, -1.0, 1.0), wp.vec3(2.0, 0.0, 0.0), wp.vec3(0.0, 2.0, 0.0)
    )
    out_pt[0] = area_lights.sample_rect(sr, wp.vec2(0.5, 0.5))

  holder = _LtcHolder()
  holder.ltc_minv = ltc_minv
  holder.ltc_mag = ltc_mag
  out_rad = wp.zeros(1, dtype=wp.vec3, device=dev)
  out_pt = wp.zeros(1, dtype=wp.vec3, device=dev)
  wp.launch(_check_area, dim=1, inputs=[holder], outputs=[out_rad, out_pt], device=dev)
  rad = out_rad.numpy()[0]
  pt = out_pt.numpy()[0]
  np.testing.assert_array_equal(rad, 0.0)
  assert np.all(np.isfinite(pt))
  np.testing.assert_allclose(pt, [0.0, 0.0, 1.0], atol=1e-5)


def test_portal_mis_unbiased_on_coplanar_portal() -> None:
  """Coplanar/degenerate portal returns weight 0.0 so the 25%/75% mixture estimator is unbiased
  (Monte Carlo mean = 1.00, not 1.25)."""
  dev = wp.get_device("cpu")
  p = portals_lib.Portal()
  p.center = wp.vec3(0.0, 0.0, 0.0)
  p.axis_x = wp.vec3(1.0, 0.0, 0.0)
  p.axis_y = wp.vec3(0.0, 1.0, 0.0)
  p.normal = wp.vec3(0.0, 0.0, 1.0)
  p.half = wp.vec2(1.0, 1.0)
  tbl = portals_lib.PortalTable()
  tbl.portals = wp.array([p], dtype=portals_lib.Portal, device=dev)
  tbl.nportal = 1

  @wp.kernel
  def _mc_portals(table: portals_lib.PortalTable, u: wp.array[wp.vec3], w_sph: wp.array[float]):
    i = wp.tid()
    ui = u[i]
    _d, ws = portals_lib.sample_sphere_mis(table, wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0), ui[0], ui[1], ui[2])
    w_sph[i] = ws

  rng = np.random.default_rng(7)
  n = 16384
  u_np = rng.random((n, 3), dtype=np.float32)
  ws = wp.zeros(n, dtype=float, device=dev)
  wp.launch(_mc_portals, dim=n, inputs=[tbl, wp.array(u_np, dtype=wp.vec3, device=dev)], outputs=[ws], device=dev)
  assert abs(float(ws.numpy().mean()) - 1.0) < 0.02


def test_a_back_lit_light_ranks_but_leaves_no_remainder() -> None:
  """`sources._make_estimate` gives back-lit lights positive rank with 0 front remainder."""
  dev = wp.get_device("cpu")
  # Verify `_make_estimate` back-lit ranking vs front remainder.
  est_fn = sources._make_estimate(has_spot=False, bound=0)
  light = punctual_lib.Light()
  light.active = True
  light.type = punctual_lib.LIGHT_POINT
  light.pos = wp.vec3(0.0, 0.0, -2.0)  # behind +z normal
  light.color = wp.vec3(1.0, 1.0, 1.0)
  light.intensity = 100.0
  light.color_intensity = wp.vec3(100.0, 100.0, 100.0)
  light.range = 0.0
  light.inv_range_sq = 0.0
  light.attenuation = wp.vec3(0.0, 0.0, 1.0)
  light.cos_outer = punctual_lib.NO_CONE
  light.cos_inner = 1.0
  light.cone_start = 0.0
  light.cone_scale = 1.0
  packed = wp.array([light], dtype=punctual_lib.Light, device=dev).reshape((1, 1))
  hot = wp.zeros((1, 1), dtype=punctual_lib.LightHot, device=dev)
  wp.launch(pack.derive_hot, dim=(1, 1), inputs=[packed], outputs=[hot], device=dev)
  lit = punctual_lib.Lights()
  lit.lights = packed
  lit.hot = hot
  lit.nlight = 1
  lit.falloff_floor = 1.0e-4
  lit.bits = toggles.CLASS_LAYERS

  @wp.kernel
  def _check_est(lit_in: punctual_lib.Lights, out_rank: wp.array[wp.vec3], out_rem: wp.array[wp.vec3]):
    r, f = est_fn(lit_in, 0, 0, wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0))
    out_rank[0] = r
    out_rem[0] = f

  out_r = wp.zeros(1, dtype=wp.vec3, device=dev)
  out_f = wp.zeros(1, dtype=wp.vec3, device=dev)
  wp.launch(_check_est, dim=1, inputs=[lit], outputs=[out_r, out_f], device=dev)
  assert float(out_r.numpy()[0].sum()) > 0.0
  assert float(out_f.numpy()[0].sum()) == 0.0
  # Purely opaque scene (`lit.bits = 0`) does not waste exact slots on back-lit lights.
  lit.bits = 0
  wp.launch(_check_est, dim=1, inputs=[lit], outputs=[out_r, out_f], device=dev)
  assert float(out_r.numpy()[0].sum()) == 0.0
  assert float(out_f.numpy()[0].sum()) == 0.0


def test_evaluators_wrapped_backlit_flip_and_lifted_shadow_no_overshoot() -> None:
  """`evaluators.make_punctual(..., wrapped=True)` flips `shadow_origin`/`shadow_normal` for
  back-lit points AND recomputes `to_light = light.pos - shadow_origin` for finite lights so
  Hanika-lifted origins never overshoot `light.pos` into fixture housings."""
  dev = wp.get_device("cpu")

  @wp.func
  def _stub_bsdf(
    lobes: Lobes,
    l: wp.vec3,
    v: wp.vec3,
    view_n: wp.vec3,
    normal: wp.vec3,
  ) -> wp.vec3:
    return wp.vec3(1.0)

  @wp.func
  def _record_vis(
    geo: _RecGeo,
    worldid: int,
    light: punctual_lib.Light,
    origin: wp.vec3,
    normal: wp.vec3,
    l: wp.vec3,
    dist: float,
    seed: int,
    stream: int,
    nlight: int,
    li: int,
  ) -> wp.vec3:
    geo.rec_origin[li] = origin
    geo.rec_normal[li] = normal
    geo.rec_dir[li] = l
    geo.rec_dist[li] = dist
    return wp.vec3(1.0)

  from collections.abc import Callable
  from typing import TYPE_CHECKING, cast

  if TYPE_CHECKING:
    from raywarp.core.kernels.lighting import BsdfEval

  ev = evaluators.make_punctual(
    has_spot=False,
    bsdf_eval=cast("BsdfEval", _stub_bsdf),
    light_visibility=cast("evaluators.LightVisibility[punctual_lib.Visibility]", _record_vis),
    wrapped=True,
    bound=0,
  )
  vis_fn = cast(
    "Callable[[_RecGeo, punctual_lib.Lights, int, punctual_lib.Light, int, wp.vec3, wp.vec3, wp.vec3, int, int], wp.vec3]",
    ev.visibility,
  )

  # Light 0: front-side point light at z=1.0, shaded from z=0.0 with Hanika lift +0.25 ->
  # dist must be 0.75 (NOT 1.0).
  # Light 1: back-side point light at z=-2.0 behind +z normal ->
  # shadow_origin must flip to -0.05 and normal to (0, 0, -1).
  l0 = punctual_lib.Light()
  l0.active = True
  l0.type = punctual_lib.LIGHT_POINT
  l0.pos = wp.vec3(0.0, 0.0, 1.0)
  l0.color = wp.vec3(1.0, 1.0, 1.0)
  l0.intensity = 10.0
  l0.color_intensity = wp.vec3(10.0, 10.0, 10.0)
  l0.cos_outer = punctual_lib.NO_CONE
  l0.cos_inner = 1.0
  l0.cone_scale = 1.0

  l1 = punctual_lib.Light()
  l1.active = True
  l1.type = punctual_lib.LIGHT_POINT
  l1.pos = wp.vec3(0.0, 0.0, -2.0)
  l1.color = wp.vec3(1.0, 1.0, 1.0)
  l1.intensity = 10.0
  l1.color_intensity = wp.vec3(10.0, 10.0, 10.0)
  l1.cos_outer = punctual_lib.NO_CONE
  l1.cos_inner = 1.0
  l1.cone_scale = 1.0

  packed = wp.array([l0, l1], dtype=punctual_lib.Light, device=dev).reshape((1, 2))
  lit = punctual_lib.Lights()
  lit.lights = packed
  lit.nlight = 2
  lit.falloff_floor = 1.0e-4

  geo = _RecGeo()
  geo.rec_origin = wp.zeros(2, dtype=wp.vec3, device=dev)
  geo.rec_normal = wp.zeros(2, dtype=wp.vec3, device=dev)
  geo.rec_dir = wp.zeros(2, dtype=wp.vec3, device=dev)
  geo.rec_dist = wp.zeros(2, dtype=float, device=dev)

  @wp.kernel
  def _check_vis(g: _RecGeo, lit_in: punctual_lib.Lights):
    vis_fn(g, lit_in, 0, lit_in.lights[0, 0], 0, wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, 0.25), 0, 0)
    vis_fn(g, lit_in, 0, lit_in.lights[0, 1], 1, wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, 0.05), 0, 0)

  wp.launch(_check_vis, dim=1, inputs=[geo, lit], device=dev)
  origins = geo.rec_origin.numpy()
  normals = geo.rec_normal.numpy()
  dists = geo.rec_dist.numpy()
  # Light 0: no overshoot past z=1.0 from lifted origin z=0.25 -> dist == 0.75
  assert dists[0] == pytest.approx(0.75, abs=1e-5)
  assert origins[0, 2] == pytest.approx(0.25, abs=1e-5)
  # Light 1: flipped across point z=0.0 to z=-0.05 with normal (0,0,-1) and dist == 1.95
  assert origins[1, 2] == pytest.approx(-0.05, abs=1e-5)
  assert normals[1, 2] == pytest.approx(-1.0, abs=1e-5)
  assert dists[1] == pytest.approx(1.95, abs=1e-5)


def test_tinted_shadows_false_produces_grayscale_shadow() -> None:
  """With `shadows.translucent="clear"` (`tinted_shadows=False`), red-tinted glass casts an
  achromatic (grayscale) shadow on a white floor in both SW inline fast and Wavefront, while
  `shadows.translucent="transmittance"` casts a red-tinted shadow."""
  b2 = rw.SceneBuilder()
  white2 = b2.add_material(rw.Material(base_color=(0.9, 0.9, 0.9), specular_roughness=0.9))
  red_glass2 = b2.add_material(
    rw.Material(
      base_color=(1.0, 0.05, 0.05),
      specular_roughness=0.05,
      geometry_opacity=0.2,
      geometry_thin_walled=True,
      ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND),
    )
  )
  b2.add_instance("plane", material=white2, size=(10.0, 10.0, 0.1), xform=at((0.0, 0.0, 0.0)))
  # Place red glass at z=2.0 above origin, camera at z=1.0 looking straight down at shadowed floor.
  b2.add_instance("box", material=red_glass2, size=(2.0, 2.0, 0.02), xform=at((0.0, 0.0, 2.0)))
  b2.add_light(
    rw.Light(
      kind=rw.scene.LightKind.DISTANT,
      intensity=5.0,
      color=(1.0, 1.0, 1.0),
      xform=at((0.0, 0.0, 5.0)),
    )
  )
  gpu2 = rw.upload(b2.build(), device="cpu")
  for force_wf in (False, True):
    outs: dict[str, np.ndarray] = {}
    for mode in ("clear", "transmittance"):
      cfg = rw.RenderSettings(
        gi=NO_GI,
        environment=rw.settings.Environment(enabled=False),
        shadows=rw.settings.Shadows(enabled=True, translucent=mode),
        reflections=rw.settings.Reflections(enabled=False),
        performance=rw.settings.Performance(traversal="software"),
        outputs=rw.Outputs(
          hdr=rw.settings.FloatOutput(),
          direct=rw.settings.FloatOutput() if force_wf else None,
        ),
      )
      with rw.Renderer(gpu2, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(8, 8), settings=cfg) as r:
        assert r.context().effective.tinted_shadows is (mode == "transmittance")
        r.camera_pose.assign(np.array([[[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32))
        r.render()
        assert r.outputs.hdr is not None
        outs[mode] = r.outputs.hdr.numpy()[0, 0].reshape(8, 8, 3)[4, 4].copy()
    gray = outs["clear"]
    red = outs["transmittance"]
    # Grayscale shadow: R == G == B on white floor; tinted shadow: R >> G, B.
    assert abs(float(gray[0] - gray[1])) < 1.0e-4 and abs(float(gray[0] - gray[2])) < 1.0e-4, (
      f"force_wf={force_wf}: translucent='clear' still tinted shadow: {gray}"
    )
    assert float(red[0]) > 2.0 * float(red[1]), f"force_wf={force_wf}: translucent='transmittance' lost tint: {red}"


def test_area_pattern_temporal_stratification_and_frame0_invariance() -> None:
  """`area.pattern_of` is bit-identical to non-temporal stream at `frame == 0`, preserves all 64
  unique tile ranks on every frame, and sweeps stratified points across consecutive TAA frames."""
  count = 4
  nlight = 3
  li = 1
  ranks_per_frame: list[np.ndarray] = []
  pts_per_frame: list[np.ndarray] = []
  with wp.ScopedDevice("cpu"):
    r_arr = wp.zeros(64, dtype=int)
    p_arr = wp.zeros((64, count), dtype=wp.vec2)
    for frame in (0, 1, 2, 3, 64, 65):
      wp.launch(_eval_pattern_kernel, dim=64, inputs=[frame, count, nlight, li], outputs=[r_arr, p_arr])
      ranks_per_frame.append(r_arr.numpy().copy())
      pts_per_frame.append(p_arr.numpy().copy())

  # Every frame preserves a full permutation of 0..63 across the 8x8 tile (blue-noise property).
  for ranks in ranks_per_frame:
    assert sorted(ranks.tolist()) == list(range(64))

  # Consecutive frames visit distinct ranks per pixel (no static grid lock-in under TAA).
  assert not np.array_equal(ranks_per_frame[0], ranks_per_frame[1])
  assert not np.array_equal(ranks_per_frame[1], ranks_per_frame[2])
  # Across 4 frames of count=4 (16 samples/pixel), pixel 0 covers unique points in [0, 1)^2.
  p0_16 = np.concatenate([pts[0] for pts in pts_per_frame[:4]], axis=0)
  assert len(np.unique(np.round(p0_16 * 1e5), axis=0)) == 16
  # Cycle >= 64 applies digital shift so frame 64 differs from frame 0.
  assert not np.allclose(pts_per_frame[0], pts_per_frame[4])


@pytest.mark.parametrize(
  ("shape", "want_y"),
  [
    (area_lights.SHAPE_RECT, 1.0),
    (area_lights.SHAPE_DISK, 0.5),
    (area_lights.SHAPE_SPHERE, 0.5),
    (area_lights.SHAPE_TUBE, 0.5),
  ],
)
def test_horizon_fallback_point_above_tangent_plane(shape: int, want_y: float) -> None:
  """`area.horizon_fallback_point` returns the emitter extreme maximizing `dot(p, normal)` so
  grazing-horizon area lights never drop out when every stochastic sample lands behind the
  plane."""
  with wp.ScopedDevice("cpu"):
    out = wp.zeros(1, dtype=wp.vec3)
    wp.launch(_eval_horizon_fallback_kernel, dim=1, inputs=[shape], outputs=[out])
    pt = out.numpy()[0]
  assert pt[1] == pytest.approx(want_y, abs=1e-5)


def test_horizon_straddling_area_light_no_self_shadow_darkening() -> None:
  """A vertical wall directly under an overhead rect area light straddling the wall's tangent plane
  must not self-shadow when `shadows.samples=4` (cosine-weighted above-horizon visibility +
  horizon fallback matches unshadowed irradiance when no occluder exists)."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.9))
  m = np.eye(4, dtype=np.float32)
  m[:3, 3] = (0.0, 0.0, 0.5)
  b.add_instance("box", xform=m[:3, :], size=(0.5, 0.2, 0.5), material=mat)
  # Overhead rect centered directly above the +y front face (y = +0.2): half in front, half behind.
  b.add_light(rw.Light.rect((0.0, 0.2, 1.5), (0.0, 0.0, -1.0), 1.0, 1.0, intensity=100.0))
  gpu = rw.upload(b.build(), device="cpu")
  cam = [rw.CameraSpec(fovy=45.0)]
  # Camera at (0, 2.0, 0.5) looking -y at front face (0, 0.2, 0.5)
  eye = np.array([0.0, 2.0, 0.5], dtype=np.float64)
  tgt = np.array([0.0, 0.2, 0.5], dtype=np.float64)
  diff = tgt - eye
  fwd = diff / math.sqrt(float(np.sum(diff * diff)))
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
  right = right / math.sqrt(float(np.sum(right * right)))
  up = np.cross(right, fwd)
  rot = np.column_stack([right, up, -fwd])
  q = wp.quat_from_matrix(wp.mat33(*rot.ravel().tolist()))
  pose = np.array([eye[0], eye[1], eye[2], q[0], q[1], q[2], q[3]], dtype=np.float32).reshape(1, 1, 7)

  def _render(shadow_on: bool) -> np.ndarray:
    cfg = (
      rw.RenderSettings()
      .replace(rw.BALANCED)
      .replace(
        {
          "aa.mode": "none",
          "gi.enabled": False,
          "shadows.enabled": shadow_on,
          "shadows.samples": 4,
          "lighting.contact_ao": 0.0,
          "exposure.mode": "manual",
          "exposure.ev100": 0.0,
          "outputs": rw.Outputs.of("hdr"),
        }
      )
    )
    with rw.Renderer(gpu, nworld=1, cameras=cam, resolution=(32, 32), settings=cfg) as r:
      r.camera_pose.assign(pose)
      r.render()
      assert r.outputs.hdr is not None
      return r.outputs.hdr.numpy()[0, 0]

  unshadowed = _render(False)
  shadowed = _render(True)
  # Center 12x12 pixels on the vertical front face must match unshadowed with zero self-shadow loss.
  center_u = float(unshadowed[10:22, 10:22].mean())
  center_s = float(shadowed[10:22, 10:22].mean())
  assert center_u > 1.0
  assert center_s / center_u >= 0.98, f"self-shadow darkening detected: ratio={center_s / center_u:.4f}"


def test_light_grid_bounds_keep_floor_under_ceiling_lights() -> None:
  """Positional ceiling lights at z=3.8 m do not clip a floor at z=0 m out of the light grid, while
  still clipping a distant 500 m backdrop."""
  # Room instances spanning [-5, 5] x [-5, 5] x [0, 4] plus a far backdrop at x=500.
  pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 4.0], [500.0, 0.0, 0.0]], dtype=np.float32)
  radius = np.array([5.0, 5.0, 10.0], dtype=np.float32)
  boxes = light_flood.Boxes(
    active=np.ones(1, bool),
    directional=np.zeros(1, bool),
    centre=np.array([[0.0, 0.0, 3.8]], np.float64),
    extent=np.array([0.2], np.float64),
    reach=np.array([20.0], np.float64),
  )
  lo, hi = light_grid._bounds(pos, radius, boxes, cell=0.5)
  assert lo[2] <= 0.0 and hi[2] >= 4.0
  # Distant backdrop at x=500 is clipped by the light's 20 m reach.
  assert hi[0] < 30.0


def test_ltc_table_no_grazing_backward_energy_leak() -> None:
  """Canonical 3-DOF `ltc_ggx.npz` keeps positive `m00`/`m11` across all 64x64 cells and eliminates
  the grazing backward-hemisphere lobe leak that caused pure-white floor blotches on Scene 26."""
  minv, mag = ltc._ltc_arrays()
  assert minv.shape == (64, 64, 4) and mag.shape == (64, 64, 2)
  assert np.isfinite(minv).all() and np.isfinite(mag).all()
  assert float(minv[..., 0].min()) > 0.5, f"collapsed m00 detected: {float(minv[..., 0].min()):.4f}"
  assert float(minv[..., 2].min()) > 0.5, f"collapsed m11 detected: {float(minv[..., 2].min()):.4f}"

  # Camera-side overhead direction (+x = view side, +z = up) at maximum grazing row iy=63.
  l_back = np.array([0.57735, 0.0, 0.81650], dtype=np.float64)
  for ix in (5, 10, 16, 24, 32):
    m00, m02, m11, m20 = (float(minv[63, ix, k]) for k in range(4))
    m_mat = np.array([[m00, 0.0, m02], [0.0, m11, 0.0], [m20, 0.0, 1.0]], dtype=np.float64)
    o = m_mat @ l_back
    ol = math.sqrt(float(np.sum(o * o)))
    d_back = max(o[2] / ol, 0.0) / math.pi * abs(float(np.linalg.det(m_mat))) / (ol**3)
    assert d_back < 0.08, f"grazing backward LTC leak at iy=63, ix={ix}: D_back={d_back:.4f}"


def test_soft_filter_edge_only() -> None:
  """Tangent plane-distance `filter_soft_shadows` modifies only shadow-edge pixels while skipping
  unanimous tiles."""
  sc = _simple_scene()
  w, h = 48, 36
  nray = w * h
  rng = np.random.default_rng(42)

  oct_up = (31 & 63) | ((31 & 63) << 6)
  logz_d2 = int(round((np.log2(2.5) + 10.0) * (1023.0 / 24.0))) & 1023
  pen_code = round(1.8 * (255.0 / 4.0)) & 255
  meta = np.zeros(nray, dtype=np.uint32)
  soft = np.zeros(nray, dtype=np.uint32)
  unsh = np.full(nray, 0x78007C00, dtype=np.uint32)
  for y in range(h):
    for x in range(w):
      idx = y * w + x
      if x < 16:
        st = 1
      elif x > 18:
        st = 2
      else:
        st = 3 if (x + y) % 2 == 0 else (1 if x == 16 else 2)
      meta[idx] = oct_up | (logz_d2 << 12) | (pen_code << 22) | (st << 30)
      if st == 3:
        soft[idx] = 128 | (128 << 8) | (128 << 16)

  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    cfg = rw.RenderSettings().replace(rw.FAST).replace(outputs=rw.Outputs.of("rgb", "hdr"))
    r1 = rw.Renderer(gpu, nworld=1, resolution=(w, h), settings=cfg)
    try:
      ctx1 = r1.context()
      hdr_init = rng.uniform(0.2, 0.8, size=(1, nray, 3)).astype(np.float32)
      r1.render(None)
      hdr1_buf = ctx1.buffers.flat["hdr"]
      wp.copy(hdr1_buf, wp.array(hdr_init.reshape(1, nray, 3), dtype=wp.vec3, device=CPU))

      cams1 = ctx1.camera_struct(r1.debug.frame(None))
      out1 = ctx1.buffers.struct(ctx1.output_tables())

      soft_w = wp.array(soft, dtype=wp.uint32, device=CPU)
      unsh_w = wp.array(unsh, dtype=wp.uint32, device=CPU)
      meta_w = wp.array(meta, dtype=wp.uint32, device=CPU)

      from raywarp.core.trace.optix import rich_post

      k_base = rich_post.make_filter_soft_shadows()
      wp.launch(
        k_base,
        dim=(1, (h + 3) // 4, (w + 7) // 8, 32),
        inputs=[cams1, soft_w, unsh_w, meta_w, -1, 0, w, h, nray, 1, 0, 0],
        outputs=[out1],
        device=CPU,
      )
      h1 = hdr1_buf.numpy()
      diff_init = np.abs(h1.reshape(h, w, 3) - hdr_init.reshape(h, w, 3))
      assert float(np.max(diff_init[:, 15:20])) > 1e-4, "Filter did not modify shadow edge pixels"
      assert float(np.max(diff_init[:, :10])) == 0.0, "Filter touched uniform-lit tile!"
      assert float(np.max(diff_init[:, 32:])) == 0.0, "Filter touched uniform-dark tile!"
    finally:
      r1.close()


def test_tube_light_horizon_fallback_and_split_shadows() -> None:
  """`SHAPE_TUBE` `horizon_fallback_point` projects perpendicular to `axis_x`,
  `make_area_evaluators(split=True)` preserves `prepared`, and `wf_common` passes `sh_n`."""
  dev = wp.get_device("cpu")

  @wp.kernel
  def _check_tube(n_in: wp.vec3, out_p: wp.array1d[wp.vec3]):
    a = area_lights.AreaLight()
    a.shape = wp.static(area_lights.SHAPE_TUBE)
    a.center = wp.vec3(0.0, 0.0, 0.0)
    a.axis_x = wp.vec3(1.0, 0.0, 0.0)
    a.half = wp.vec2(2.0, 0.0)
    a.radius = 0.5
    out_p[0] = area_lights.horizon_fallback_point(a, n_in)

  out_p = wp.zeros(1, dtype=wp.vec3, device=dev)
  # Normal parallel to axis_x: radial component is 0, so fallback lies on endcap (x=2.0, not 2.5!).
  wp.launch(_check_tube, dim=1, inputs=[wp.vec3(1.0, 0.0, 0.0)], outputs=[out_p], device=dev)
  np.testing.assert_allclose(out_p.numpy()[0], [2.0, 0.0, 0.0], atol=1e-5)

  # Diagonal normal (cos 45, sin 45, 0): radial is (0, 1, 0), so point is (2.0, 0.5, 0.0).
  n_diag = wp.vec3(math.sqrt(0.5), math.sqrt(0.5), 0.0)
  wp.launch(_check_tube, dim=1, inputs=[n_diag], outputs=[out_p], device=dev)
  np.testing.assert_allclose(out_p.numpy()[0], [2.0, 0.5, 0.0], atol=1e-5)

  # `make_area_evaluators(..., split=True)` preserves `prepared`.
  f = dataclasses.replace(wf_common.WAVEFRONT_FEATURES, area_lights=True)
  pe = evaluators.make_punctual(
    has_spot=True,
    bsdf_eval=lighting.make_bsdf_eval(f, split=True),  # pyrefly: ignore[bad-argument-type]
    light_visibility=wf_common._noop_visibility,
    split=True,
  )
  ae = evaluators.make_area_evaluators(
    punctual=pe,
    ies=False,
    shadow_samples=1,
    shadow_pass=wf_common._noop_shadow_pass,
    tinted=False,
    clearcoat=False,
    split=True,
  )
  assert ae.prepared is not None


def test_light_grid_far_member_and_emission_fields() -> None:
  """Mutating a `FAR_MEMBER` light with non-empty `grid.far` invalidates reach so lights never
  vanish, `same_reach` checks `attenuation`, and "light_power" covers active/env."""
  assert "light.active" in fields_changing("light_power")
  assert "env.id" in fields_changing("light_power")

  dev = wp.get_device("cpu")
  light_dtype = np.dtype(warp_struct(punctual_lib.Light).ctype)
  packed = np.zeros((1, 2), dtype=light_dtype)
  record_field(packed, "type")[0, :] = int(LightType.POINT)
  record_field(packed, "active")[0, :] = True
  record_field(packed, "pos")[0, 0] = (0.0, 0.0, 1.0)
  record_field(packed, "pos")[0, 1] = (1.0, 0.0, 1.0)
  record_field(packed, "color")[0, :] = (1.0, 1.0, 1.0)
  record_field(packed, "intensity")[0, :] = 10.0
  record_field(packed, "attenuation")[0, :] = (1.0, 0.0, 0.0)
  snap = wp.array(packed, dtype=punctual_lib.Light, device=dev)
  grid = light_grid.assemble(
    origin=wp.vec3(-1.0, -1.0, -1.0),
    cell=2.0,
    dims=wp.vec3i(1, 1, 1),
    start=np.array([0, 1], np.int32),
    lights=np.array([0], np.int32),
    dynamic=np.zeros(0, np.int32),
    snapshot=snap,
    far=np.ones((3, 3), np.float32),
    far_members=np.array([1], np.int32),
    nlight=2,
    unflooded=np.zeros(0, np.int32),
  )
  # Mutating FAR_MEMBER light 1 must invalidate BOTH reach valid[0] and far valid[1].
  cur = packed.copy()
  record_field(cur, "intensity")[0, 1] = 500.0
  checked = light_grid.checked(grid, wp.array(cur, dtype=punctual_lib.Light, device=dev), 2)
  np.testing.assert_array_equal(checked.valid.numpy(), [0, 0])

  # Mutating `attenuation` on static light 0 must invalidate reach via `same_reach`.
  cur_att = packed.copy()
  record_field(cur_att, "attenuation")[0, 0] = (1.0, 0.5, 0.0)
  checked_att = light_grid.checked(grid, wp.array(cur_att, dtype=punctual_lib.Light, device=dev), 2)
  assert checked_att.valid.numpy()[0] == 0

  # `sources.grid_free` returns True whenever `grid_far` is non-empty and far validity is 0.
  lit = punctual_lib.Lights()
  lit.grid_valid = wp.array([1, 0], dtype=wp.int32, device=dev)
  lit.grid_far = wp.ones(3, dtype=wp.vec3, device=dev)

  @wp.kernel
  def _check_gf(lit_in: punctual_lib.Lights, out: wp.array1d[wp.int32]):
    out[0] = 1 if sources.grid_free(lit_in, 0) else 0

  gf = wp.zeros(1, dtype=wp.int32, device=dev)
  wp.launch(_check_gf, dim=1, inputs=[lit], outputs=[gf], device=dev)
  assert int(gf.numpy()[0]) == 1


def test_penumbra_filter_softens() -> None:
  """`shadows.filter="penumbra"` softens the shadow edges of an area light, with 1 and 2 samples."""
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.75, 0.75, 0.75), specular_roughness=0.85))
  m_block = b.add_material(Material(base_color=(0.35, 0.35, 0.38), specular_roughness=0.5))
  b.add_instance(InstanceKind.PLANE, xform=at((0.0, 0.0, 0.0)), size=(6.0, 6.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.BOX, xform=at((0.0, 0.0, 0.55)), size=(0.28, 0.28, 0.12), material=m_block)
  # Large overhead rect area light casting a wide soft penumbra onto the ground plane.
  b.add_light(
    Light_scene.rect(
      position=(0.8, -0.4, 2.2),
      direction=(-0.35, 0.18, -0.92),
      width=0.9,
      height=0.9,
      color=(1.0, 1.0, 1.0),
      intensity=18.0,
      shadows=True,
    )
  )
  b.add_camera("cam", Camera(xform=look_at((0.0, -2.6, 1.8), (0.0, 0.0, 0.05)), focal_length=24.0))
  scene = b.build()

  base = rw.RenderSettings().replace(
    {
      "aa.mode": "none",
      "aa.spp": 1,
      "gi.enabled": False,
      "reflections.enabled": False,
      "lighting.camera_light": False,
      "lighting.contact_ao": 0.0,
      "exposure.mode": "manual",
      "exposure.ev100": 1.0,
    }
  )
  hard_cfg = base.replace(shadows=rw.settings.Shadows(enabled=True, samples=1, filter="off"))
  hard = _rgb(scene, hard_cfg)
  for samples in (1, 2):
    pen_cfg = base.replace(shadows=rw.settings.Shadows(enabled=True, samples=samples, filter="penumbra"))
    softened = int(np.abs(_rgb(scene, pen_cfg) - hard).max())
    assert softened >= 15, f"samples={samples}: penumbra filter had no visible softening (diff={softened})"


def test_emissive_translucent_diffuser_transmittance() -> None:
  """Under `shadows.translucent="transmittance"`, emissive translucent luminaire diffusers pass
  full shadow light `(1, 1, 1)` while non-emissive tinted glass keeps physical RGB attenuation."""
  b = SceneBuilder()
  m_diffuser = b.add_material(
    Material(
      base_color=(0.9, 0.9, 0.9),
      geometry_opacity=0.25,
      emission_luminance=2.5,
      emission_color=(1.0, 0.98, 0.9),
      ext=RaywarpExt(alpha_mode=AlphaMode.BLEND),
    )
  )
  m_tinted_glass = b.add_material(
    Material(
      base_color=(0.2, 0.85, 0.2),
      transmission_weight=1.0,
      transmission_color=(0.2, 0.85, 0.2),
      specular_ior=1.5,
      specular_roughness=0.05,
    )
  )
  m_opaque = b.add_material(Material(base_color=(0.5, 0.5, 0.5)))
  b.add_instance(InstanceKind.BOX, xform=at((0.0, 0.0, 2.0)), size=(0.5, 0.5, 0.02), material=m_diffuser)
  b.add_instance(InstanceKind.BOX, xform=at((2.0, 0.0, 2.0)), size=(0.5, 0.5, 0.02), material=m_tinted_glass)
  b.add_instance(InstanceKind.BOX, xform=at((4.0, 0.0, 2.0)), size=(0.5, 0.5, 0.02), material=m_opaque)
  b.add_camera("cam", Camera(xform=look_at((0.0, -3.0, 1.5), (0.0, 0.0, 1.5)), focal_length=24.0))
  scene = b.build()

  gpu = rw.upload(scene, device="cpu")
  tr = RendererTables.transmittance(gpu, "transmittance").numpy()

  # Instance 0: emissive translucent luminaire diffuser -> promoted to clear (1, 1, 1).
  np.testing.assert_allclose(tr[0], [1.0, 1.0, 1.0], atol=1e-6)
  # Instance 1: non-emissive green glass -> preserves physical tinted RGB transmittance.
  assert tr[1, 1] > tr[1, 0] + 0.4
  assert tr[1, 1] < 0.95
  # Instance 2: opaque -> zero shadow transmittance.
  np.testing.assert_allclose(tr[2], [0.0, 0.0, 0.0], atol=1e-6)


def test_resolve_writes_the_pixels_that_took_their_slot():
  """`make_resolve_pixels` writes exact HDR where a slot names a pixel, and nothing elsewhere."""
  sc = _simple_sun_scene()
  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    cfg = rw.RenderSettings().replace(rw.FAST).replace(outputs=rw.Outputs.of("rgb", "hdr"))
    r = rw.Renderer(gpu, nworld=2, resolution=(16, 12), settings=cfg)
    try:
      r.render(None)
      ctx = r.context()
      fr = r.debug.frame(None)
      wf = getattr(r._backend, "_wavefront", None)
      assert isinstance(wf, WavefrontRenderer)
      _geo, _mats, _lights, cams, env, out = wf._get_structs(ctx, fr)
      res_cap = 8
      res_pix = wp.array(
        np.array(
          [
            [(0 << 22) | 0, 5],
            [(0 << 22) | 1, 17],
            *([(0xFFFFFFFF, 0)] * (res_cap - 2)),
          ],
          dtype=np.uint32,
        ),
        dtype=wp.vec2ui,
        device=CPU,
      )
      gacc_np = np.full((res_cap, 4), 9.0, dtype=np.float32)
      gacc_np[0] = [1.25, 2.5, 3.75, 1.0]
      gacc_np[1] = [0.5, 0.25, 4.0, 0.8]
      gacc = wp.array(gacc_np, dtype=wp.vec4, device=CPU)
      before = ctx.buffers.flat["hdr"].numpy()

      wp.launch(
        rich_post.make_resolve_pixels(),
        dim=res_cap,
        inputs=[cams, env, res_pix, gacc, wp.empty(0, dtype=wp.vec4, device=CPU), 0, 1],
        outputs=[out],
        device=CPU,
      )
      hdr = ctx.buffers.flat["hdr"].numpy()
      np.testing.assert_allclose(hdr[0, 5], [1.25, 2.5, 3.75], atol=1e-5)
      np.testing.assert_allclose(hdr[1, 17], [0.5, 0.25, 4.0], atol=1e-5)
      before[0, 5], before[1, 17] = hdr[0, 5], hdr[1, 17]
      np.testing.assert_array_equal(hdr, before)  # the slots of no pixel write nothing
    finally:
      r.close()


def test_chunked_penumbra_matches_unchunked_bit_exact():
  """Whole-world chunked `launch_filter_soft_shadows(unit_offset=u0, nunit=u_cnt)` is bit-exact
  against full-frame unchunked execution across multiple worlds."""
  sc = _simple_sun_scene()
  w, h, nworld = 32, 16, 4
  nray = w * h
  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    cfg = rw.RenderSettings().replace(rw.FAST).replace(outputs=rw.Outputs.of("rgb", "hdr"))
    r = rw.Renderer(gpu, nworld=nworld, resolution=(w, h), settings=cfg)
    try:
      ctx = r.context()
      fr = r.debug.frame(None)
      cams = ctx.camera_struct(fr)
      out = ctx.buffers.struct(ctx.output_tables())
      hdr_buf = ctx.buffers.flat["hdr"]

      meta_2d = wp.zeros((nworld, nray), dtype=wp.uint32, device=CPU)
      unsh_2d = wp.zeros((nworld, nray), dtype=wp.uint32, device=CPU)
      hdr_2d = wp.zeros((nworld, nray), dtype=wp.vec3, device=CPU)
      wp.launch(_fill_test_soft, dim=(nworld, nray), inputs=[w], outputs=[meta_2d, unsh_2d, hdr_2d], device=CPU)
      meta_all = meta_2d.numpy()
      unsh_all = unsh_2d.numpy()
      soft_all = np.zeros((nworld, nray), dtype=np.uint32)
      hdr_init = hdr_2d.numpy()

      # Reference: unchunked full frame.
      wp.copy(hdr_buf, wp.array(hdr_init, dtype=wp.vec3, device=CPU))
      rich_post.launch_filter_soft_shadows(
        ctx,
        cams,
        out,
        wp.array(soft_all.reshape(-1), dtype=wp.uint32, device=CPU),
        wp.array(unsh_all.reshape(-1), dtype=wp.uint32, device=CPU),
        wp.array(meta_all.reshape(-1), dtype=wp.uint32, device=CPU),
        1,
        CPU,
        unit_offset=0,
        nunit=nworld,
      )
      ref = hdr_buf.numpy().copy()

      # Chunked: 2 worlds per chunk (buffers sized to 2 * nray instead of 4 * nray!).
      wp.copy(hdr_buf, wp.array(hdr_init, dtype=wp.vec3, device=CPU))
      for u0 in range(0, nworld, 2):
        rich_post.launch_filter_soft_shadows(
          ctx,
          cams,
          out,
          wp.array(soft_all[u0 : u0 + 2].reshape(-1), dtype=wp.uint32, device=CPU),
          wp.array(unsh_all[u0 : u0 + 2].reshape(-1), dtype=wp.uint32, device=CPU),
          wp.array(meta_all[u0 : u0 + 2].reshape(-1), dtype=wp.uint32, device=CPU),
          1,
          CPU,
          unit_offset=u0,
          nunit=2,
        )
      got = hdr_buf.numpy().copy()
      assert float(np.max(np.abs(got - ref))) == 0.0
      assert float(np.max(np.abs(got - hdr_init))) > 1e-3
    finally:
      r.close()


def test_light_and_shadow_links_per_object() -> None:
  """Each box is lit, and shadowed, by its linked light only."""
  sc = _light_linked_scene()
  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    assert gpu.capabilities.has_light_linking

    s = (
      rw.RenderSettings()
      .replace(rw.BALANCED)
      .replace(
        gi=NO_GI,
        environment=rw.settings.Environment(enabled=False),
        reflections=rw.settings.Reflections(enabled=False),
        shadows=rw.settings.Shadows(enabled=True, samples=1),
        outputs=rw.Outputs.of("hdr"),
      )
    )
    r = rw.Renderer(gpu, nworld=1, resolution=(32, 16), settings=s)
    try:
      ctx = r.context()
      assert ctx.effective.light_linking
      assert ctx.tables.linking_active

      # CPU render verifies exact lightLink + shadowLink mask behavior.
      r.render(None)
      assert r.outputs.hdr is not None
      hdr = r.outputs.hdr.numpy()[0, 0]
      assert np.isfinite(hdr).all()
      left_rgb = hdr[6:13, 4:13].mean(axis=(0, 1))
      right_rgb = hdr[6:13, 19:28].mean(axis=(0, 1))
      assert left_rgb[0] > 0.1 and left_rgb[2] < 1e-3, f"LeftBox lightLink/shadowLink failed: {left_rgb}"
      assert right_rgb[2] > 0.1 and right_rgb[0] < 1e-3, f"RightBox lightLink failed: {right_rgb}"
    finally:
      r.close()


def test_hot_estimate_matches_punctual_falloff_across_ranges() -> None:
  """`hot_estimate` and `hot_estimate_pair` match `punctual_lib._toward` falloff across infinite
  range (`inv_r2 < 0`), close distance (`d2 < falloff`), and finite range (no `falloff**2`
  blowup)."""
  dev = wp.get_device(CPU)
  hot = wp.zeros((1, 3), dtype=punctual_lib.LightHot, device=dev)
  h_np = hot.numpy()
  flags_point = punctual_lib.HOT_ACTIVE | punctual_lib.LIGHT_POINT
  # Light 0: close warm lamp (d=0.02, falloff=0.05, finite range=10.0)
  record_field(h_np, "pos")[0, 0] = (0.0, 0.0, 0.02)
  record_field(h_np, "inv_range_sq")[0, 0] = 1.0 / 100.0
  record_field(h_np, "color_intensity")[0, 0] = (4.0, 2.0, 0.5)
  record_field(h_np, "cos_inner")[0, 0] = -2.0
  record_field(h_np, "dir")[0, 0] = (0.0, 0.0, -1.0)
  record_field(h_np, "flags")[0, 0] = flags_point
  # Light 1: infinite-range lamp (`inv_r2 = -1.0`, must use att = 1.0, not 1/d2!)
  record_field(h_np, "pos")[0, 1] = (0.0, 0.0, 5.0)
  record_field(h_np, "inv_range_sq")[0, 1] = -1.0
  record_field(h_np, "color_intensity")[0, 1] = (2.0, 2.0, 2.0)
  record_field(h_np, "cos_inner")[0, 1] = -2.0
  record_field(h_np, "dir")[0, 1] = (0.0, 0.0, -1.0)
  record_field(h_np, "flags")[0, 1] = flags_point
  # Light 2: regular finite-range lamp at d=2.0
  record_field(h_np, "pos")[0, 2] = (0.0, 0.0, 2.0)
  record_field(h_np, "inv_range_sq")[0, 2] = 1.0 / 25.0
  record_field(h_np, "color_intensity")[0, 2] = (3.0, 3.0, 3.0)
  record_field(h_np, "cos_inner")[0, 2] = -2.0
  record_field(h_np, "dir")[0, 2] = (0.0, 0.0, -1.0)
  record_field(h_np, "flags")[0, 2] = flags_point

  lit = punctual_lib.Lights()
  lit.hot = wp.array(h_np, dtype=punctual_lib.LightHot, device=dev)
  lit.lights = wp.zeros((1, 3), dtype=punctual_lib.Light, device=dev)
  lit.nlight = 3

  out_pair = wp.zeros(3, dtype=wp.vec3, device=dev)
  out_single = wp.zeros(3, dtype=wp.vec3, device=dev)

  @wp.kernel
  def _eval_hot(l_in: punctual_lib.Lights, op: wp.array1d[wp.vec3], os: wp.array1d[wp.vec3]):
    i = wp.tid()
    p = wp.vec3(0.0, 0.0, 0.0)
    n = wp.vec3(0.0, 0.0, 1.0)
    rk, _rem = light_ranking.hot_estimate_pair(l_in, 0, 0, i, False, 0.05, p, n, False)
    op[i] = rk
    os[i] = light_ranking.hot_estimate(l_in, 0, 0, i, False, 0.05, p, n)

  wp.launch(_eval_hot, dim=3, inputs=[lit], outputs=[out_pair, out_single], device=dev)
  op = out_pair.numpy()
  os_ = out_single.numpy()

  # Light 0: d2 = 0.0004 < falloff = 0.05 -> att = w^2 / max(d2, falloff)
  w0 = 1.0 - (0.0004 / 100.0) ** 2
  exp0 = np.array([4.0, 2.0, 0.5]) * (w0 * w0 / 0.05)
  np.testing.assert_allclose(op[0], exp0, rtol=1e-4)
  np.testing.assert_allclose(os_[0], exp0, rtol=1e-4)
  # Light 1: inv_r2 < 0 -> att = 1.0 -> rgb = (2, 2, 2)
  np.testing.assert_allclose(op[1], np.array([2.0, 2.0, 2.0]), rtol=1e-5)
  np.testing.assert_allclose(os_[1], np.array([2.0, 2.0, 2.0]), rtol=1e-5)
  # Light 2: d2 = 4.0, inv_r2 = 1/25 -> w = 1 - (4/25)^2 -> att = w^2 / 4.0
  w2 = 1.0 - (4.0 / 25.0) ** 2
  exp2 = np.array([3.0, 3.0, 3.0]) * (w2 * w2 / 4.0)
  np.testing.assert_allclose(op[2], exp2, rtol=1e-4)
  np.testing.assert_allclose(os_[2], exp2, rtol=1e-4)


def test_alab_light_linking_no_grid_far_bleed_and_balanced_parity() -> None:
  """Multi-light cool+warm light-linked & shadow-linked scene disables static `grid_far`, stops
  warm-amber unlinked bleed onto cool-white hero geometry, and matches `BALANCED`
  (`max_exact=4`, `light_grid=True`) vs `QUALITY` (`max_exact=None`, `light_grid=False`) to `>
  40 dB` PSNR."""
  b = SceneBuilder()
  white = b.add_material(Material(base_color=(0.82, 0.82, 0.82), specular_roughness=0.80))
  # Instance 0: hero white wall (bit 0).
  b.add_instance("box", size=(4.0, 0.1, 3.0), xform=at((0.0, 2.0, 1.5)), material=white)
  # Instance 1: floor (bit 0).
  b.add_instance("box", size=(6.0, 6.0, 0.1), xform=at((0.0, 0.0, -0.1)), material=white)
  # Instance 2: shadow blocker in bit 1 (excluded from cool key shadow mask).
  b.add_instance("box", size=(0.6, 0.1, 1.2), xform=at((0.0, 0.8, 1.4)), material=white)

  # 4 cool-white lights linked ONLY to bit 0.
  light_masks: list[int] = []
  shadow_masks: list[int] = []
  for x in (-1.5, -0.5, 0.5, 1.5):
    b.add_light(
      Light_scene(
        kind=LightKind.SPHERE,
        intensity=18.0,
        radius=0.0,
        color=(0.85, 0.92, 1.0),
        xform=at((x, -0.5, 2.2)),
      )
    )
    light_masks.append(0x1)
    shadow_masks.append(0x1)
  # 12 bright warm-amber lights linked ONLY to bit 1 — MUST NOT bleed onto bit 0!
  for i in range(12):
    ang = 2.0 * np.pi * i / 12.0
    b.add_light(
      Light_scene(
        kind=LightKind.SPHERE,
        intensity=80.0,
        radius=0.0,
        color=(1.0, 0.35, 0.02),
        xform=at((2.5 * np.cos(ang), 0.5 + 1.0 * np.sin(ang), 1.8)),
      )
    )
    light_masks.append(0x2)
    shadow_masks.append(0x2)

  b.set_light_linking(
    light_link=light_masks,
    shadow_link=shadow_masks,
    inst_light_link=[0x1, 0x1, 0x2],
    inst_shadow_link=[0x1, 0x1, 0x2],
  )
  b.add_camera("cam", Camera(xform=look_at((0.0, -3.5, 1.5), (0.0, 2.0, 1.5)), focal_length=24.0))
  scene = b.build()

  common = {
    "performance.traversal": "software",
    "gi.enabled": False,
    "exposure.mode": "manual",
    "exposure.ev100": 0.0,
    "post.tone_mapper": "clamp",
    "lighting.fill": 0.0,
    "environment.enabled": False,
    "outputs": rw.Outputs.of("hdr"),
  }
  cfg_bal = (
    rw.RenderSettings().replace(rw.BALANCED).replace(**(common | {"lighting.light_grid": True, "lighting.max_exact": 4}))
  )
  cfg_qual = (
    rw.RenderSettings().replace(rw.QUALITY).replace(**(common | {"lighting.light_grid": False, "lighting.max_exact": None}))
  )

  with wp.ScopedDevice(CPU):
    gpu = rw.upload(scene)
    with rw.Renderer(gpu, nworld=1, cameras=["cam"], resolution=(64, 48), settings=cfg_bal) as r_bal:
      out_bal = r_bal.render()
      assert out_bal.hdr is not None
      img_bal = out_bal.hdr.numpy()[0, 0]
      ctx_bal = r_bal.context()
      assert ctx_bal.tables.linking_active
      assert ctx_bal.light_grid is not None
      # Unlinked static far-field ambient cube MUST be empty when light_linking is active.
      assert ctx_bal.light_grid.far.shape[0] == 0

    with rw.Renderer(gpu, nworld=1, cameras=["cam"], resolution=(64, 48), settings=cfg_qual) as r_qual:
      out_qual = r_qual.render()
      assert out_qual.hdr is not None
      img_qual = out_qual.hdr.numpy()[0, 0]

  # Left/right patches of the hero wall (bit 0) must stay cool-white (B > R), zero warm-amber bleed!
  wall_patch = img_bal[14:30, 8:20, :]
  mean_r, mean_b = float(wall_patch[..., 0].mean()), float(wall_patch[..., 2].mean())
  assert mean_b > mean_r * 1.05, f"Warm-amber light-linking bleed detected: R={mean_r:.4f}, B={mean_b:.4f}"
  psnr = _psnr_db(img_bal, img_qual)
  assert psnr > 40.0, f"BALANCED vs QUALITY light-linking parity too low: {psnr:.2f} dB"
