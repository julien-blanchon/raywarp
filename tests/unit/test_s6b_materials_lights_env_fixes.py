"""Targeted regression tests for Sprint-6B materials, reflections, glass, lighting, shadows,
environment, AO, and liquid fixes."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import OPTICS_ROWS
from raywarp.core.kernels import ambient, layer
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import Features
from raywarp.core.kernels.abi.structs import EnvironmentArrays, Params
from raywarp.core.kernels.generic import concrete
from raywarp.core.shade.environment import envmap, ibl
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import evaluators, ltc, pack, portals, punctual, sources
from raywarp.core.shade.lights import grid as light_grid
from raywarp.core.shade.materials import material
from raywarp.core.shade.materials.material import Lobes, Surface
from raywarp.core.shade.reflections import fade as refl_fade
from raywarp.core.trace.optix.device.thin_fast_common import RichEnvironmentArrays, rich_env_from
from raywarp.core.trace.optix.device.thin_fast_rich_programs import _rich_lobe_ambient_bounce
from raywarp.scene.images import latlong

# -------------------------------------------------------------------------------------------------
# 1. Smooth reflection-roughness and geometric-horizon fade ramps
# -------------------------------------------------------------------------------------------------


@wp.kernel
def _eval_fade_kernel(
  roughs: wp.array[float],
  dots: wp.array[float],
  max_r: float,
  fade_r: float,
  out_r: wp.array[float],
  out_s: wp.array[float],
):
  i = wp.tid()
  r = roughs[i]
  out_r[i] = refl_fade.roughness_fade_weight(r, max_r, fade_r)
  span = max_r - fade_r
  lin = wp.where(span > 0.0, wp.clamp((max_r - r) / span, 0.0, 1.0), wp.where(r < max_r, 1.0, 0.0))
  out_s[i] = refl_fade.smooth_reflection_weight(lin, r, max_r, fade_r, dots[i])


def test_smooth_reflection_fade_ramp_and_horizon_continuity() -> None:
  """Roughness fade is C1 smooth even when `fade_roughness == max_roughness` and fades
  continuously to 0 as `dot(reflected_dir, outward) -> 0+` (no binary islands)."""
  dev = wp.get_device("cpu")
  roughs = np.linspace(0.0, 0.55, 12, dtype=np.float32)
  dots = np.full(len(roughs), 0.5, dtype=np.float32)
  out_r = wp.zeros(len(roughs), dtype=float, device=dev)
  out_s = wp.zeros(len(roughs), dtype=float, device=dev)
  # Case A: degenerate `fade_roughness == max_roughness == 0.5` still gets a 0.10 smooth band.
  wp.launch(
    _eval_fade_kernel,
    dim=len(roughs),
    inputs=[wp.array(roughs, dtype=float, device=dev), wp.array(dots, dtype=float, device=dev), 0.5, 0.5],
    outputs=[out_r, out_s],
    device=dev,
  )
  rv = out_r.numpy()
  sv = out_s.numpy()
  assert np.all(np.isfinite(rv)) and np.all(np.isfinite(sv))
  np.testing.assert_allclose(rv, sv, atol=1e-6)
  assert rv[0] == 1.0
  assert rv[-1] == 0.0
  # Intermediate roughness 0.45 is strictly inside (0, 1) rather than a binary step.
  idx_45 = int(np.argmin(np.abs(roughs - 0.45)))
  assert 0.2 < rv[idx_45] < 0.8
  assert np.all(np.diff(rv) <= 1e-6)

  # Case B: horizon fade near dot(dir, outward) = 0 is smooth and monotonic.
  h_dots = np.array([-0.05, 0.0, 0.01, 0.04, 0.08, 0.2], dtype=np.float32)
  h_roughs = np.full(len(h_dots), 0.1, dtype=np.float32)
  out_r2 = wp.zeros(len(h_dots), dtype=float, device=dev)
  out_s2 = wp.zeros(len(h_dots), dtype=float, device=dev)
  wp.launch(
    _eval_fade_kernel,
    dim=len(h_dots),
    inputs=[wp.array(h_roughs, dtype=float, device=dev), wp.array(h_dots, dtype=float, device=dev), 0.5, 0.25],
    outputs=[out_r2, out_s2],
    device=dev,
  )
  hv = out_s2.numpy()
  assert hv[0] == 0.0 and hv[1] == 0.0
  assert 0.0 < hv[2] < hv[3] < hv[4] == pytest.approx(1.0) and hv[5] == pytest.approx(1.0)


# -------------------------------------------------------------------------------------------------
# 2. Solid glass exit `cos_t` Fresnel & TIR flag
# -------------------------------------------------------------------------------------------------


@wp.struct
class _MiniGeo:
  color_rule: int
  instance_material: wp.array2d[int]
  instance_color: wp.array2d[wp.vec4]
  material_base_color: wp.array2d[wp.vec4]


@wp.struct
class _LtcHolder:
  ltc_minv: wp.Texture2D
  ltc_mag: wp.Texture2D


@wp.struct
class _CurvGeo:
  instance_size: wp.array2d[wp.vec3]


def _make_features(**overrides: object) -> Features:
  """Constructs a minimal `Features` instance with zero/False defaults plus `overrides`."""
  kw: dict[str, object] = {}
  for fld in dataclasses.fields(Features):
    if fld.name in overrides:
      kw[fld.name] = overrides[fld.name]
    elif fld.default is not dataclasses.MISSING:
      kw[fld.name] = fld.default
    elif fld.name == "shape_types":
      kw[fld.name] = ()
    elif fld.name == "traversal":
      kw[fld.name] = "bvh"
    elif fld.type in ("bool", bool):
      kw[fld.name] = False
    else:
      kw[fld.name] = 0
  return Features(**kw)  # type: ignore[arg-type]


@wp.kernel
def _eval_exit_fresnel_and_tir(
  geo: _MiniGeo,
  rough: wp.array2d[wp.float32],
  optics: wp.array2d[wp.vec4],
  dirs: wp.array[wp.vec3],
  out_refl: wp.array[float],
  out_tir: wp.array[int],
):
  i = wp.tid()
  n_out = wp.vec3(0.0, 0.0, 1.0)
  d = wp.normalize(dirs[i])
  cov = layer.exit_solid_coverage(geo, rough, optics, 0, 0, 0, n_out, d)
  out_refl[i] = cov.reflected
  st = layer.empty_medium_stack()
  # Enter medium (ray going -z into +z outward normal) then exit along `d` (+z).
  st, _d0, _sp0, _r0, _t0 = layer.nested_dielectric_step_tir(
    st, 0, 1.5, wp.vec3(0.0), 1, n_out, 0.0, wp.vec3(0.0, 0.0, -1.0), 0.0
  )
  _st1, _d1, _sp1, _r1, is_tir = layer.nested_dielectric_step_tir(st, 0, 1.5, wp.vec3(0.0), 1, n_out, 0.0, d, 0.0)
  out_tir[i] = 1 if is_tir else 0


def test_solid_glass_exit_cos_t_fresnel_and_tir_flag() -> None:
  """`exit_solid_coverage` uses refracted `cos_t` so reflectance smoothly approaches 1.0 at the
  TIR critical angle (~41.81 deg for IOR 1.5), and `nested_dielectric_step_tir` flags TIR."""
  dev = wp.get_device("cpu")
  geo = _MiniGeo()
  geo.color_rule = 0
  geo.instance_material = wp.zeros((1, 1), dtype=int, device=dev)
  geo.instance_color = wp.array([[wp.vec4(1.0, 1.0, 1.0, 0.0)]], dtype=wp.vec4, device=dev)
  geo.material_base_color = wp.array([[wp.vec4(1.0, 1.0, 1.0, 0.0)]], dtype=wp.vec4, device=dev)
  rough = wp.array([[0.02]], dtype=wp.float32, device=dev)
  opt_np = np.zeros((1, OPTICS_ROWS, 4), dtype=np.float32)
  opt_np[0, 0] = (0.0, 0.0, 0.0, 1.5)
  optics = wp.array(opt_np, dtype=wp.vec4, device=dev)

  # Angles from normal: 0 deg (normal), 39 deg (near critical), 41.5 deg (just below critical),
  # 45 deg (past critical -> TIR).
  angles_deg = [0.0, 39.0, 41.5, 45.0]
  dirs = [wp.vec3(math.sin(math.radians(a)), 0.0, math.cos(math.radians(a))) for a in angles_deg]
  out_refl = wp.zeros(len(dirs), dtype=float, device=dev)
  out_tir = wp.zeros(len(dirs), dtype=int, device=dev)
  wp.launch(
    _eval_exit_fresnel_and_tir,
    dim=len(dirs),
    inputs=[geo, rough, optics, wp.array(dirs, dtype=wp.vec3, device=dev)],
    outputs=[out_refl, out_tir],
    device=dev,
  )
  r = out_refl.numpy()
  tir = out_tir.numpy()
  assert r[0] == pytest.approx(0.04, abs=1e-4)
  assert r[1] > 0.15  # old `cos_i` formula gave ~0.0408 here!
  assert r[2] > 0.50  # smoothly approaching 1.0 near 41.81 deg
  assert r[3] == pytest.approx(1.0, abs=1e-5)
  assert list(tir) == [0, 0, 0, 1]


# -------------------------------------------------------------------------------------------------
# 3. GI specular sky separation
# -------------------------------------------------------------------------------------------------


def test_gi_lobe_ambient_energy_conservation() -> None:
  """`lobe_ambient` does not double-count
  sky irradiance inside GI probes while preserving exact white-furnace energy."""
  dev = wp.get_device("cpu")
  white_img = np.ones((8, 16, 3), dtype=np.float32)
  env_tex = envmap.build_environments([white_img], device=dev)

  env = EnvironmentArrays()
  env.env_radiance = env_tex.radiance
  env.env_prefiltered = env_tex.prefiltered
  env.env_maps = env_tex.table
  env.env_id = wp.zeros(1, dtype=int, device=dev)
  env.env_yaw = wp.zeros(1, dtype=float, device=dev)
  env.env_intensity = wp.ones(1, dtype=float, device=dev)
  env.ambient_radiance = wp.zeros(1, dtype=wp.vec3, device=dev)
  env.exposure = wp.ones(1, dtype=float, device=dev)
  env.view_exposure = wp.zeros(0, dtype=float, device=dev)
  env.bits = toggles.SETTING_ENV_LIT | toggles.SETTING_GI
  p = Params()
  p.rt.flags = toggles.ENV_LIT | toggles.GI
  env.params = p

  @wp.kernel
  @concrete(env_in=RichEnvironmentArrays)
  def _check_lobe(env_in: RichEnvironmentArrays, out: wp.array[wp.vec3]):
    n = wp.vec3(0.0, 0.0, 1.0)
    cavity = wp.vec4(0.5, 0.5, 0.5, 0.5)
    furnace = wp.vec4(1.0, 1.0, 1.0, 0.5)
    # 0: half-occluded black cavity under white sky -> probes = (0.5, 0.5, 0.5, sky_vis=0.5).
    cavity_bounce = ambient.gi_bounce_radiance(env_in, 0, n, cavity)
    c_cav, _ = _rich_lobe_ambient_bounce(env_in, 0, n, n, 1.0, 0.25, 0.5, wp.vec3(0.0), cavity, cavity_bounce, 1.0, 1.0, 0.0)
    # 1: white furnace -> probes = (1.0, 1.0, 1.0, sky_vis=0.5).
    furnace_bounce = ambient.gi_bounce_radiance(env_in, 0, n, furnace)
    c_fur, _ = _rich_lobe_ambient_bounce(env_in, 0, n, n, 1.0, 0.25, 0.5, wp.vec3(0.0), furnace, furnace_bounce, 1.0, 1.0, 0.0)
    out[0] = c_cav
    out[1] = c_fur

  out = wp.zeros(2, dtype=wp.vec3, device=dev)
  wp.launch(_check_lobe, dim=1, inputs=[rich_env_from(env)], outputs=[out], device=dev)
  res = out.numpy()
  # Cavity: must be ~0.5 (old formula double-counted sky to 0.75!).
  np.testing.assert_allclose(res[0], [0.5, 0.5, 0.5], atol=2e-2)
  # White furnace: must stay ~1.0.
  np.testing.assert_allclose(res[1], [1.0, 1.0, 1.0], atol=2e-2)


# -------------------------------------------------------------------------------------------------
# 4. `sample_rect` sin(au)==0 guard
# -------------------------------------------------------------------------------------------------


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


# -------------------------------------------------------------------------------------------------
# 5. Portal MIS unbiased zero weight on coplanar portal, Envmap, LatLong, Liquid
# -------------------------------------------------------------------------------------------------


def test_portal_mis_unbiased_on_coplanar_portal() -> None:
  """Coplanar/degenerate portal returns weight 0.0 so the 25%/75% mixture estimator is unbiased
  (Monte Carlo mean = 1.00, not 1.25)."""
  dev = wp.get_device("cpu")
  p = portals.Portal()
  p.center = wp.vec3(0.0, 0.0, 0.0)
  p.axis_x = wp.vec3(1.0, 0.0, 0.0)
  p.axis_y = wp.vec3(0.0, 1.0, 0.0)
  p.normal = wp.vec3(0.0, 0.0, 1.0)
  p.half = wp.vec2(1.0, 1.0)
  tbl = portals.PortalTable()
  tbl.portals = wp.array([p], dtype=portals.Portal, device=dev)
  tbl.nportal = 1

  @wp.kernel
  def _mc_portals(table: portals.PortalTable, u: wp.array[wp.vec3], w_sph: wp.array[float]):
    i = wp.tid()
    ui = u[i]
    _d, ws = portals.sample_sphere_mis(table, wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0), ui[0], ui[1], ui[2])
    w_sph[i] = ws

  rng = np.random.default_rng(7)
  n = 16384
  u_np = rng.random((n, 3), dtype=np.float32)
  ws = wp.zeros(n, dtype=float, device=dev)
  wp.launch(_mc_portals, dim=n, inputs=[tbl, wp.array(u_np, dtype=wp.vec3, device=dev)], outputs=[ws], device=dev)
  assert abs(float(ws.numpy().mean()) - 1.0) < 0.02


def test_latlong_extract_sun_conserves_energy_per_channel() -> None:
  """`extract_lobes` clamps replacement fill to `min(rgb, fill)` so a saturated red peak on a
  blue sky injects zero spurious green/blue energy."""
  h, w = 64, 128
  img = np.zeros((h, w, 3), dtype=np.float32)
  img[..., 2] = 2.0  # blue sky
  img[30:32, 62:64, 0] = 800.0  # pure red sun (G=0, B=0 inside disc!)
  img[30:32, 62:64, 2] = 0.0
  omega = latlong.texel_solid_angles(h, w)
  orig_power = (img.astype(np.float64) * omega[..., None]).sum(axis=(0, 1))
  rem, lobes = latlong.extract_lobes(img, max_lobes=1)
  assert len(lobes) == 1
  rem_power = (rem.astype(np.float64) * omega[..., None]).sum(axis=(0, 1))
  np.testing.assert_allclose(rem_power + lobes[0].irradiance, orig_power, rtol=1e-5, atol=1e-6)
  assert float(rem[30, 62, 2]) == 0.0


def test_light_grid_skips_flooding_directional_lights() -> None:
  """`light_grid.build` skips tracing flood rays for directional lights while still marking them
  visible in every cell."""
  b = rw.SceneBuilder()
  b.add_instance("box", size=(2.0, 2.0, 0.1), xform=np.eye(4, dtype=np.float32))
  b.add_light(rw.Light.sun(direction=(0.0, 0.0, -1.0), illuminance=5.0))
  gpu = rw.upload(b.build(), device="cpu")
  s = (
    rw.RenderSettings()
    .replace(rw.FAST)
    .replace(gi=rw.settings.GI(enabled=False))
    .replace({"performance.traversal": "software"})
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec()], resolution=(8, 8), settings=s) as r:
    calls = 0

    def _counting_tracer(_lit: punctual.Lights, _pass: light_grid.Pass, _n: int) -> None:
      nonlocal calls
      calls += 1

    lit = punctual.Lights()
    lit.lights = r._tables.light_pack.lights  # noqa: SLF001
    lit.nlight = 1
    g = light_grid.build(
      lit=lit,
      pos=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
      radius=np.array([1.0], dtype=np.float32),
      cell=1.0,
      tracer=_counting_tracer,
    )
    assert calls == 0
    assert len(g.lights.numpy()) > 0


def test_f82_tint_in_ibl_and_ltc_and_coat_zero_safe() -> None:
  """OpenPBR `f82_tint` modulates grazing (`nov = 1/7`) specular albedo in both IBL and LTC, and
  `coat_base_scale` stays finite at `coat == 0`."""
  dev = wp.get_device("cpu")
  dfg_lut = ibl.dfg_texture(dev)
  ltc_minv, ltc_mag = ltc.ltc_textures(dev)
  shading_lobes = material.make_shading_lobes(clearcoat=False, specular_layers=False, specular_weight=True)
  make_fr = ltc.make_frame_func(clearcoat=False, specular_weight=True)

  @wp.kernel
  def _check_f82(dfg: wp.Texture2D, holder: _LtcHolder, out: wp.array[wp.vec3]):
    s = Surface()
    s.base_color = wp.vec3(0.9, 0.8, 0.5)
    s.metallic = 1.0
    s.perceptual_roughness = 0.08
    s.reflectance = 0.5
    s.specular_weight = 1.0
    s.has_specular_color = False
    s.specular_color = wp.vec3(1.0)
    nov = 1.0 / 7.0
    l_plain = shading_lobes(dfg, s, nov)
    f_plain = make_fr(holder, l_plain, wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, 1.0), nov)

    s.has_specular_color = True
    s.specular_color = wp.vec3(0.2, 0.2, 0.2)
    l_tint = shading_lobes(dfg, s, nov)
    f_tint = make_fr(holder, l_tint, wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, 1.0), nov)

    out[0] = l_plain.spec_albedo
    out[1] = l_tint.spec_albedo
    out[2] = f_plain.spec
    out[3] = f_tint.spec

    l_zero = Lobes()
    l_zero.coat_openpbr = True
    l_zero.coat = 0.0
    l_zero.coat_albedo = 0.0
    l_zero.coat_color = wp.vec3(1.0)
    l_zero.coat_ior = 1.5
    l_zero.coat_nov = 1.0
    l_zero.coat_darkening = wp.vec3(1.0)
    out[4] = material.coat_base_scale(l_zero, 1.0)

  holder = _LtcHolder()
  holder.ltc_minv = ltc_minv
  holder.ltc_mag = ltc_mag
  out = wp.zeros(5, dtype=wp.vec3, device=dev)
  wp.launch(_check_f82, dim=1, inputs=[dfg_lut, holder], outputs=[out], device=dev)
  r = out.numpy()
  assert np.all(r[1] < r[0] * 0.7)
  assert np.all(r[3] < r[2] * 0.7)
  assert np.all(np.isfinite(r[4]))
  np.testing.assert_allclose(r[4], [1.0, 1.0, 1.0], atol=1e-6)


def test_a_back_lit_light_ranks_but_leaves_no_remainder() -> None:
  """`sources._make_estimate` gives back-lit lights positive rank with 0 front remainder."""
  dev = wp.get_device("cpu")
  # Verify `_make_estimate` back-lit ranking vs front remainder.
  est_fn = sources._make_estimate(has_spot=False, bound=0)  # noqa: SLF001
  light = punctual.Light()
  light.active = True
  light.type = punctual.LIGHT_POINT
  light.pos = wp.vec3(0.0, 0.0, -2.0)  # behind +z normal
  light.color = wp.vec3(1.0, 1.0, 1.0)
  light.intensity = 100.0
  light.color_intensity = wp.vec3(100.0, 100.0, 100.0)
  light.range = 0.0
  light.inv_range_sq = 0.0
  light.attenuation = wp.vec3(0.0, 0.0, 1.0)
  light.cos_outer = punctual.NO_CONE
  light.cos_inner = 1.0
  light.cone_start = 0.0
  light.cone_scale = 1.0
  packed = wp.array([light], dtype=punctual.Light, device=dev).reshape((1, 1))
  hot = wp.zeros((1, 1), dtype=punctual.LightHot, device=dev)
  wp.launch(pack.derive_hot, dim=(1, 1), inputs=[packed], outputs=[hot], device=dev)
  lit = punctual.Lights()
  lit.lights = packed
  lit.hot = hot
  lit.nlight = 1
  lit.falloff_floor = 1.0e-4
  lit.bits = toggles.CLASS_LAYERS

  @wp.kernel
  def _check_est(lit_in: punctual.Lights, out_rank: wp.array[wp.vec3], out_rem: wp.array[wp.vec3]):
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


@wp.struct
class _RecGeo:
  rec_origin: wp.array[wp.vec3]
  rec_normal: wp.array[wp.vec3]
  rec_dir: wp.array[wp.vec3]
  rec_dist: wp.array[float]


def test_evaluators_wrapped_backlit_flip_and_lifted_shadow_no_overshoot() -> None:
  """`evaluators.make_punctual(..., wrapped=True)` flips `shadow_origin`/`shadow_normal` for
  back-lit points AND recomputes `to_light = light.pos - shadow_origin` for finite lights so
  Hanika-lifted origins never overshoot `light.pos` into fixture housings (Pack 1 P0-2)."""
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
    light: punctual.Light,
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
    light_visibility=cast("evaluators.LightVisibility[punctual.Visibility]", _record_vis),
    wrapped=True,
    bound=0,
  )
  vis_fn = cast(
    "Callable[[_RecGeo, punctual.Lights, int, punctual.Light, int, wp.vec3, wp.vec3, wp.vec3, int, int], wp.vec3]",
    ev.visibility,
  )

  # Light 0: front-side point light at z=1.0, shaded from z=0.0 with Hanika lift +0.25 ->
  # dist must be 0.75 (NOT 1.0).
  # Light 1: back-side point light at z=-2.0 behind +z normal ->
  # shadow_origin must flip to -0.05 and normal to (0, 0, -1).
  l0 = punctual.Light()
  l0.active = True
  l0.type = punctual.LIGHT_POINT
  l0.pos = wp.vec3(0.0, 0.0, 1.0)
  l0.color = wp.vec3(1.0, 1.0, 1.0)
  l0.intensity = 10.0
  l0.color_intensity = wp.vec3(10.0, 10.0, 10.0)
  l0.cos_outer = punctual.NO_CONE
  l0.cos_inner = 1.0
  l0.cone_scale = 1.0

  l1 = punctual.Light()
  l1.active = True
  l1.type = punctual.LIGHT_POINT
  l1.pos = wp.vec3(0.0, 0.0, -2.0)
  l1.color = wp.vec3(1.0, 1.0, 1.0)
  l1.intensity = 10.0
  l1.color_intensity = wp.vec3(10.0, 10.0, 10.0)
  l1.cos_outer = punctual.NO_CONE
  l1.cos_inner = 1.0
  l1.cone_scale = 1.0

  packed = wp.array([l0, l1], dtype=punctual.Light, device=dev).reshape((1, 2))
  lit = punctual.Lights()
  lit.lights = packed
  lit.nlight = 2
  lit.falloff_floor = 1.0e-4

  geo = _RecGeo()
  geo.rec_origin = wp.zeros(2, dtype=wp.vec3, device=dev)
  geo.rec_normal = wp.zeros(2, dtype=wp.vec3, device=dev)
  geo.rec_dir = wp.zeros(2, dtype=wp.vec3, device=dev)
  geo.rec_dist = wp.zeros(2, dtype=float, device=dev)

  @wp.kernel
  def _check_vis(g: _RecGeo, lit_in: punctual.Lights):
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
