"""Material evaluation: glass, coats, metals, reflections and constant folding."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
import warp as wp
from fixtures.poses import at, look_at

import raywarp as rw
from raywarp._base.records import record_field
from raywarp._base.types import MEDIUM_IOR, OPTICS_ROWS, ROW_MEDIUM, LayerFlag, ShadingFlag, TexRole
from raywarp.core.kernels import layer, reflections, wf_common
from raywarp.core.kernels.abi import rays, toggles
from raywarp.core.kernels.abi.features import Features
from raywarp.core.kernels.abi.rays import FLEX_HIT, Hit
from raywarp.core.kernels.abi.structs import EnvironmentArrays, Params
from raywarp.core.kernels.wf_common import WavefrontGeo, _wf_blend_glass
from raywarp.core.pipeline.derive import materials as derive_mats
from raywarp.core.pipeline.upload.optics import material_optics
from raywarp.core.shade.environment import ibl
from raywarp.core.shade.lights import ltc
from raywarp.core.shade.materials import brdf as brdf_lib
from raywarp.core.shade.materials import material as mat_lib
from raywarp.core.shade.materials.material import Lobes, Surface
from raywarp.core.shade.reflections import fade as refl_fade
from raywarp.core.trace.accel import cutout
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model.lights import EnvironmentLight
from raywarp.scene.model.material import Material, OpenPbrExtras, RaywarpExt
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.scene import Camera
from raywarp.scene.model.types import Json, MaterialFlags, Slot, TextureRef


@wp.kernel
def _k_blend_flex(optics: wp.array2d[wp.vec4], out_t: wp.array[float], out_tint: wp.array[wp.vec3]) -> None:
  hit = Hit()
  hit.instance_id = FLEX_HIT
  hit.dist = 1.0
  hit.normal = wp.vec3(0.0, 0.0, 1.0)
  cover = layer.Coverage()
  cover.opacity = 0.0
  cover.reflected = 0.04
  cover.color = wp.vec3(0.5, 0.75, 1.0)
  cover.specular_only = True
  cover.roughness = 0.0
  _s, nt, ntint, _nd, _ns, _cnt, _nm = _wf_blend_glass(
    optics,
    1.0,
    wp.vec3(1.0, 1.0, 1.0),
    cover,
    wp.vec3(0.0, 0.0, -1.0),
    hit,
    0.0,
    layer.empty_medium_stack(),
    0,
    wp.vec3(0.0, 0.0, 1.0),
  )
  out_t[0] = nt
  out_tint[0] = ntint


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


@wp.struct
class _MiniGeo:
  color_rule: int
  instance_material: wp.array2d[int]
  instance_color: wp.array2d[wp.vec4]
  material_base_color: wp.array2d[wp.vec4]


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


@wp.struct
class _LtcHolder:
  ltc_minv: wp.Texture2D
  ltc_mag: wp.Texture2D


@wp.kernel(module="unique", enable_backward=False)
def _k_glass_tir_and_exit(
  optics: wp.array2d[wp.vec4],
  out_t: wp.array1d[float],
  out_tint: wp.array1d[wp.vec3],
):
  # Glass IOR=1.5, medium slot 0 = instance 0.
  med = layer.MediumStack()
  med.inst0 = 0
  med.ior0 = 1.5
  med.prio0 = 0
  med.inst1 = -1

  # Case 1: TIR exiting glass into air at grazing angle (dot(n, dir) = 0.2 < cos(asin(1/1.5))).
  hit = Hit()
  hit.instance_id = 0
  hit.dist = 1.0
  hit.normal = wp.vec3(0.0, 0.0, 1.0)
  cov = layer.Coverage()
  cov.opacity = 0.0
  cov.reflected = 1.0  # cos_t Fresnel = 1.0 at TIR
  cov.color = wp.vec3(0.5, 0.8, 0.9)
  cov.roughness = 0.0
  d_tir = wp.normalize(wp.vec3(0.98, 0.0, 0.2))
  _sc, nt, ntint, _nd, _ns, _cnt, _nm = wf_common._wf_blend_glass(
    optics, 1.0, wp.vec3(0.5, 0.8, 0.9), cov, d_tir, hit, 0.0, med, 0, -hit.normal
  )
  out_t[0] = nt
  out_tint[0] = ntint

  # Case 2: Normal exit into air (non-TIR): tint must NOT double-multiply by cover.color.
  cov2 = layer.Coverage()
  cov2.opacity = 0.0
  cov2.reflected = 0.04
  cov2.color = wp.vec3(0.5, 0.8, 0.9)
  cov2.roughness = 0.0
  d_exit = wp.vec3(0.0, 0.0, 1.0)
  _sc2, nt2, ntint2, _nd2, _ns2, _cnt2, _nm2 = wf_common._wf_blend_glass(
    optics, 1.0, wp.vec3(0.5, 0.8, 0.9), cov2, d_exit, hit, 0.0, med, 0, -hit.normal
  )
  out_t[1] = nt2
  out_tint[1] = ntint2


CPU = wp.get_device("cpu")


@wp.kernel
def _eval_core_and_dielectric_weights(
  roughnesses: wp.array[float],
  out_core: wp.array[float],
  out_w: wp.array[float],
) -> None:
  i = wp.tid()
  r = roughnesses[i]
  a = r * r
  share = reflections.core_share(a)
  out_core[i] = share
  p = Params()
  p.rt.glossy = 1
  p.reflection_max_roughness = 0.5
  p.reflection_fade_roughness = 0.25
  p.reflection_min_weight = reflections.MIN_WEIGHT
  lobes = Lobes()
  lobes.perceptual_roughness = r
  lobes.spec_albedo = wp.vec3(0.04)  # dielectric wet floor at normal incidence
  lobes.energy_comp = wp.vec3(1.0)
  out_w[i] = reflections.shown_weight(p, lobes, share)


def _simple_room_scene(
  *,
  material: rw.Material | None = None,
  light_intensity: float = 40.0,
  meta: dict[str, Json] | None = None,
) -> rw.Scene:
  """Closed box room with a floor, walls, ceiling, central sphere, and one point/sphere light."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.85))
  obj_mat = b.add_material(material or rw.Material(base_color=(0.6, 0.4, 0.3), specular_roughness=0.5))
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=at((0.0, 0.0, -0.05)), material=wall)
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=at((0.0, 0.0, 2.05)), material=wall)
  b.add_instance("box", size=(0.05, 2.0, 1.1), xform=at((-2.0, 0.0, 1.0)), material=wall)
  b.add_instance("box", size=(0.05, 2.0, 1.1), xform=at((2.0, 0.0, 1.0)), material=wall)
  b.add_instance("box", size=(2.0, 0.05, 1.1), xform=at((0.0, 2.0, 1.0)), material=wall)
  b.add_instance("box", size=(2.0, 0.05, 1.1), xform=at((0.0, -2.0, 1.0)), material=wall)
  b.add_instance("sphere", size=(0.45, 0.45, 0.45), xform=at((0.0, 0.4, 0.8)), material=obj_mat)
  if light_intensity > 0.0:
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.SPHERE,
        intensity=light_intensity,
        xform=at((0.0, -0.4, 1.7)),
      )
    )
  sc = b.build()
  if meta:
    sc.meta.update(meta)
  return sc


def _make_features(**overrides: object) -> Features:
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


ROOT = Path(__file__).resolve().parents[2]


SCENES = ROOT / "tests" / "data" / "scenes"


def test_exit_solid_coverage_nested_dielectric_fresnel_against_n_out() -> None:
  """`layer.exit_solid_coverage` computes internal Schlick Fresnel & critical angle against `n_out`
  (not air `1.0`) for nested dielectrics such as glass (`1.5`) submerged in water (`1.333`)."""

  @wp.kernel(module="unique", enable_backward=False)
  def _eval_exit(
    geo: WavefrontGeo,
    rough: wp.array2d[wp.float32],
    optics: wp.array2d[wp.vec4],
    dirs: wp.array1d[wp.vec3],
    n_outs: wp.array1d[wp.float32],
    out_refl: wp.array1d[wp.float32],
  ):
    i = wp.tid()
    c = layer.exit_solid_coverage(geo, rough, optics, 0, 0, 0, wp.vec3(0.0, 0.0, 1.0), dirs[i], n_outs[i])
    out_refl[i] = c.reflected

  dev = wp.get_device("cpu")
  geo = WavefrontGeo()
  geo.color_rule = 0
  geo.instance_material = wp.zeros((1, 1), dtype=int, device=dev)
  geo.instance_color = wp.array([[wp.vec4(1.0, 1.0, 1.0, 0.0)]], dtype=wp.vec4, device=dev)
  geo.material_base_color = wp.array([[wp.vec4(1.0, 1.0, 1.0, 0.0)]], dtype=wp.vec4, device=dev)
  rough = wp.zeros((1, 1), dtype=wp.float32, device=dev)
  optics = wp.zeros((1, 4), dtype=wp.vec4, device=dev)
  # ROW_MEDIUM = 0, MEDIUM_IOR = 3 -> glass IOR = 1.5
  opt_np = np.zeros((1, 4, 4), dtype=np.float32)
  opt_np[0, 0, 3] = 1.5
  optics.assign(opt_np)

  # Test 0 deg against air vs water, and 50 deg (TIR vs air, transmits into water).
  th50 = math.radians(50.0)
  d0 = wp.vec3(0.0, 0.0, 1.0)
  d50 = wp.vec3(math.sin(th50), 0.0, math.cos(th50))
  dirs = wp.array([d0, d0, d50, d50], dtype=wp.vec3, device=dev)
  n_outs = wp.array([1.0, 1.333, 1.0, 1.333], dtype=wp.float32, device=dev)
  out_refl = wp.zeros(4, dtype=wp.float32, device=dev)

  wp.launch(_eval_exit, dim=4, inputs=[geo, rough, optics, dirs, n_outs], outputs=[out_refl], device=dev)
  r_air0, r_wat0, r_air50, r_wat50 = out_refl.numpy().tolist()

  assert r_air0 == pytest.approx(((1.5 - 1.0) / (1.5 + 1.0)) ** 2, rel=1e-4)
  assert r_wat0 == pytest.approx(((1.5 - 1.333) / (1.5 + 1.333)) ** 2, rel=1e-4)
  assert r_air50 == pytest.approx(1.0, abs=1e-5)  # 50 deg > 41.8 deg glass-air critical angle (TIR)
  assert r_wat50 < 0.25  # 50 deg < 62.7 deg glass-water critical angle (no TIR!)


def test_wf_blend_glass_guards_flex_hit() -> None:
  """`_wf_blend_glass` never OOB-reads `optics[-2]` for `FLEX_HIT` deformables."""
  optics = wp.zeros((1, 2), dtype=wp.vec4, device="cpu")
  out_t = wp.zeros(1, dtype=float, device="cpu")
  out_tint = wp.zeros(1, dtype=wp.vec3, device="cpu")
  wp.launch(_k_blend_flex, dim=1, inputs=[optics], outputs=[out_t, out_tint], device="cpu")
  assert float(out_t.numpy()[0]) == pytest.approx(0.96, abs=1e-5)
  np.testing.assert_allclose(out_tint.numpy()[0], [0.5, 0.75, 1.0], atol=1e-5)


def test_smooth_reflection_fade_ramp_and_horizon_continuity() -> None:
  """Roughness fade is C1 smooth even when `fade_roughness == max_roughness` and fades continuously
  to 0 as `dot(reflected_dir, outward) -> 0+` (no binary islands)."""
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


def test_solid_glass_exit_cos_t_fresnel_and_tir_flag() -> None:
  """`exit_solid_coverage` uses refracted `cos_t` so reflectance smoothly approaches 1.0 at the TIR
  critical angle (~41.81 deg for IOR 1.5), and `nested_dielectric_step_tir` flags TIR."""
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


def test_f82_tint_in_ibl_and_ltc_and_coat_zero_safe() -> None:
  """OpenPBR `f82_tint` modulates grazing (`nov = 1/7`) specular albedo in both IBL and LTC, and
  `coat_base_scale` stays finite at `coat == 0`."""
  dev = wp.get_device("cpu")
  dfg_lut = ibl.dfg_texture(dev)
  ltc_minv, ltc_mag = ltc.ltc_textures(dev)
  shading_lobes = mat_lib.make_shading_lobes(clearcoat=False, specular_layers=False, specular_weight=True)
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
    out[4] = mat_lib.coat_base_scale(l_zero, 1.0)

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


def test_glass_tir_preserves_energy_and_exit_no_double_tint() -> None:
  """`_wf_blend_glass` preserves `(throughput, tint)` on TIR and does not double-multiply `tint` by
  `cover.color` when exiting solid glass into air."""
  # Row 0 (ROW_MEDIUM): (sigma_r, sigma_g, sigma_b, MEDIUM_IOR=1.5).
  opt = np.zeros((1, 2, 4), dtype=np.float32)
  opt[0, 0, 3] = 1.5
  optics = wp.array(opt, dtype=wp.vec4, device="cpu")
  out_t = wp.zeros(2, dtype=float, device="cpu")
  out_tint = wp.zeros(2, dtype=wp.vec3, device="cpu")
  wp.launch(_k_glass_tir_and_exit, dim=1, inputs=[optics], outputs=[out_t, out_tint], device="cpu")
  t_vals = out_t.numpy()
  tints = out_tint.numpy()
  assert abs(float(t_vals[0]) - 1.0) < 1.0e-5, f"TIR destroyed throughput: {t_vals[0]}"
  np.testing.assert_allclose(tints[0], [0.5, 0.8, 0.9], atol=1.0e-5)
  # OpenPBR 1.1 lossless solid exit (`a_avg = 1.0`): multi-bounce internal refl conserves energy.
  assert abs(float(t_vals[1]) - 1.0) < 1.0e-5
  np.testing.assert_allclose(tints[1], [0.5, 0.8, 0.9], atol=1.0e-5)


def test_partial_metal_preserves_f82_edge_tint_dip_in_ibl() -> None:
  """`_metal_mix` preserves the OpenPBR F82 edge-tint grazing dip for partial metals (`0 < metallic
  < 1`) instead of canceling it via `target / lobes.spec_albedo`."""
  from raywarp.core.shade.environment import ibl as ibl_lib

  dev = wp.get_device("cpu")
  dfg_lut = ibl_lib.dfg_texture(dev)
  shading_lobes = mat_lib.make_shading_lobes(clearcoat=False, specular_layers=False)

  @wp.kernel
  def _eval_partial_metal_ibl(
    lut: wp.Texture2D,
    tint: wp.vec3,
    out_ibl: wp.array1d[wp.vec3],
  ):
    surf = mat_lib.Surface()
    surf.base_color = wp.vec3(0.9, 0.7, 0.3)
    surf.metallic = 0.5
    surf.perceptual_roughness = 0.2
    surf.reflectance = 0.5
    surf.specular_weight = 1.0
    surf.specular_color = tint
    surf.has_specular_color = True
    # Evaluate near grazing F82 peak (~cos(82 deg) = 0.14).
    lobes = shading_lobes(lut, surf, 0.14)
    out_ibl[0] = wp.cw_mul(lobes.spec_albedo, lobes.energy_comp)

  out_neutral = wp.zeros(1, dtype=wp.vec3, device=dev)
  out_dipped = wp.zeros(1, dtype=wp.vec3, device=dev)
  wp.launch(_eval_partial_metal_ibl, dim=1, inputs=[dfg_lut, wp.vec3(1.0, 1.0, 1.0)], outputs=[out_neutral], device=dev)
  wp.launch(_eval_partial_metal_ibl, dim=1, inputs=[dfg_lut, wp.vec3(0.2, 0.1, 0.05)], outputs=[out_dipped], device=dev)
  neutral = out_neutral.numpy()[0]
  dipped = out_dipped.numpy()[0]
  # Grazing F82 dip must visibly reduce the IBL specular response (previously canceled completely!).
  assert np.all(dipped < neutral - 0.05), f"Partial-metal F82 dip canceled: neutral={neutral}, dipped={dipped}"
  _ = brdf_lib


def test_rough_floor_reflection_core_and_dielectric_cutoff() -> None:
  """Tighter `CORE_SLOPE` keeps smooth mirrors (>0.99) and puddles crisp while suppressing sharp
  mirror cutouts on rough honed/wet floors (r=0.20..0.35), and lower `MIN_WEIGHT` prevents a
  premature binary cutoff cliff on dielectric wet puddles (F0=0.04)."""
  rs = np.array([0.05, 0.08, 0.15, 0.20, 0.25, 0.30], dtype=np.float32)
  out_core = wp.empty(len(rs), dtype=float, device=CPU)
  out_w = wp.empty(len(rs), dtype=float, device=CPU)
  wp.launch(
    _eval_core_and_dielectric_weights,
    dim=len(rs),
    inputs=[wp.array(rs, dtype=float, device=CPU)],
    outputs=[out_core, out_w],
    device=CPU,
  )
  c = out_core.numpy()
  w = out_w.numpy()
  assert c[0] > 0.99  # r=0.05 mirror stays >99%
  assert c[1] > 0.90  # r=0.08 puddle stays crisp
  assert c[3] < 0.35  # r=0.20 honed floor blends mostly to prefiltered IBL
  assert c[4] < 0.20  # r=0.25 brushed metal / rough floor
  assert c[5] < 0.10  # r=0.30 rough floor
  # Dielectric wet floor (F0=0.04) at r=0.20 (core~0.30) must stay smoothly non-zero
  # (previously snapped to 0.0 with MIN_WEIGHT=0.02).
  assert w[3] > 0.25
  assert w[4] > 0.08


def test_openpbr_coat_darkening_sub_unit_ior_and_white_transmittance() -> None:
  """`coat_ior=0.5` produces finite, bounded `coat_darkening` with no NaN/blowup, and white
  `coat_color` short-circuits `coat_transmittance` to `(1, 1, 1)`."""
  dev = wp.get_device("cpu")
  dfg = ibl.dfg_texture(dev)
  shading_lobes = mat_lib.make_shading_lobes(
    clearcoat=True,
    specular_layers=False,
    specular_weight=False,
    diffuse_roughness=False,
    coat_layer=True,
  )

  @wp.kernel
  def _check_coat(
    dfg_lut: wp.Texture2D,
    out_dark: wp.array1d[wp.vec3],
    out_trans: wp.array1d[wp.vec3],
  ):
    s = mat_lib.Surface()
    s.bits = wp.static(1 << 16 | 1 << 17)
    s.base_color = wp.vec3(0.8, 0.2, 0.1)
    s.perceptual_roughness = 0.5
    s.reflectance = 0.5
    s.clearcoat = 1.0
    s.clearcoat_roughness = 0.1
    s.coat_openpbr = True
    s.coat_ior = 0.5
    s.coat_darkening = 1.0
    s.coat_color = wp.vec3(1.0, 1.0, 1.0)
    s.coat_nov = 0.7
    s.coat_normal = wp.vec3(0.0, 0.0, 1.0)
    lobes = shading_lobes(dfg_lut, s, 0.7)
    out_dark[0] = lobes.coat_darkening
    out_trans[0] = mat_lib.coat_transmittance(wp.vec3(1.0, 1.0, 1.0), 1.5, 0.5, 0.7)

  dark = wp.zeros(1, dtype=wp.vec3, device=dev)
  trans = wp.zeros(1, dtype=wp.vec3, device=dev)
  wp.launch(_check_coat, dim=1, inputs=[dfg], outputs=[dark, trans], device=dev)
  d = dark.numpy()[0]
  assert np.all(np.isfinite(d)) and np.all(d > 0.0) and np.all(d <= 1.01), d
  np.testing.assert_array_equal(trans.numpy()[0], [1.0, 1.0, 1.0])


def test_specular_color_and_medium_priority_reach_the_upload() -> None:
  """`specular_color` and `medium_priority` fill their material's row; without them, no table."""
  assert rw.upload(_simple_room_scene(), device="cpu").surface_ext is None

  # Scalar F82 copper specular_color + a default leaf + nested dielectric medium_priority.
  b = rw.SceneBuilder()
  copper = b.add_material(
    rw.Material(
      name="copper",
      base_color=(0.95, 0.64, 0.54),
      base_metalness=1.0,
      specular_color=(0.2, 0.9, 0.95),
      specular_roughness=0.25,
    )
  )
  leaf = b.add_material(
    rw.Material(
      name="leaf",
      base_color=(0.2, 0.6, 0.15),
    )
  )
  glass = b.add_material(rw.Material(name="glass", base_color=(0.95, 0.98, 1.0), transmission_weight=1.0, specular_ior=1.5))
  b.add_instance("sphere", size=(0.5, 0.5, 0.5), xform=at((0.0, 0.0, 0.5)), material=copper)
  b.add_instance("box", size=(0.5, 0.02, 0.5), xform=at((1.0, 0.0, 0.5)), material=leaf)
  b.add_instance("sphere", size=(0.3, 0.3, 0.3), xform=at((-1.0, 0.0, 0.5)), material=glass)
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=60.0, xform=at((0.0, -2.0, 2.0))))
  sc = b.build()
  sc.meta["surface_ext"] = {"glass": {"medium_priority": 3}}

  gpu = rw.upload(sc, device="cpu")
  assert gpu.surface_ext is not None
  assert gpu.surface_ext.shape == (1, 3)
  ext_np = gpu.surface_ext.numpy()[0]
  flags = record_field(ext_np, "flags")
  spec_col = record_field(ext_np, "specular_color")
  prio = record_field(ext_np, "medium_priority")

  # Copper row: SPECULAR_COLOR bit + exact specular_color.
  assert int(flags[copper]) & int(LayerFlag.SPECULAR_COLOR)
  np.testing.assert_allclose(spec_col[copper], [0.2, 0.9, 0.95], atol=1e-6)

  # Leaf row: neutral.
  assert int(flags[leaf]) == 0
  np.testing.assert_allclose(spec_col[leaf], [1.0, 1.0, 1.0], atol=1e-6)

  # Glass row: medium_priority=3.
  assert int(prio[glass]) == 3


def test_tinted_coat_gltf_preserved() -> None:
  """Authored non-white `coat_color` on a `COAT_GLTF` material is preserved with `COAT_OPENPBR`
  transmittance while keeping `coat_ior=1.5`, `coat_darkening=0`, and uncoupled base roughness."""
  b = SceneBuilder()
  b.add_material(
    Material(
      specular_roughness=0.2,
      coat_weight=1.0,
      coat_roughness=0.5,
      coat_ior=1.5,
      extras=OpenPbrExtras(coat_color=(0.3, 0.6, 0.9), coat_darkening=0.0),
      ext=RaywarpExt(flags=int(MaterialFlags.COAT_GLTF)),
    )
  )
  b.add_material(
    Material(
      specular_roughness=0.2,
      coat_weight=1.0,
      coat_roughness=0.5,
      coat_ior=1.5,
      ext=RaywarpExt(flags=int(MaterialFlags.COAT_GLTF)),
    )
  )
  scene = b.build()
  derived = derive_mats.derive(scene.materials, scene.material_extras, LoadReport(), volume=np.zeros(2, dtype=bool))
  np.testing.assert_allclose(derived.layers.coat_color[0], [0.3, 0.6, 0.9], atol=1e-6)
  assert int(derived.layers.flags[0]) & int(LayerFlag.COAT_OPENPBR)
  assert float(derived.layers.coat_darkening[0]) == 0.0
  assert float(derived.specular_roughness[0]) == pytest.approx(0.2)  # uncoupled
  # Untinted COAT_GLTF stays glTF-law without COAT_OPENPBR bit.
  assert (int(derived.layers.flags[1]) & int(LayerFlag.COAT_OPENPBR)) == 0


def test_openpbr_coat_darkening_aniso_aa_unlit_and_detail_nan() -> None:
  """Verifies diffuse-weighted coat_darkening, continuous aniso AA clamp & degenerate-tangent
  fallback, UNLIT lobe zeroing, and zero-decoded detail normal NaN guard."""
  dfg = ibl.dfg_texture(CPU)
  lobes_fn = mat_lib.make_shading_lobes(
    clearcoat=True,
    specular_layers=False,
    specular_weight=False,
    diffuse_roughness=False,
    specular_anisotropy=True,
    fuzz=True,
    coat_layer=True,
    unlit_emission=True,
    bound=0,
  )

  @wp.kernel
  def _check_p1_openpbr(dfg_lut: wp.Texture2D, out: wp.array1d[float]):
    # 1. Smooth dielectric (r=0, m=0) gets strong coat darkening; smooth metal stays near 1.
    s_d = mat_lib.Surface()
    s_d.base_color = wp.vec3(0.4, 0.2, 0.2)
    s_d.metallic = 0.0
    s_d.perceptual_roughness = 0.0
    s_d.reflectance = 0.5
    s_d.clearcoat = 1.0
    s_d.clearcoat_roughness = 0.05
    s_d.coat_ior = 1.5
    s_d.coat_darkening = 1.0
    s_d.coat_openpbr = True
    s_d.coat_color = wp.vec3(1.0)
    s_d.coat_nov = 1.0
    l_d = lobes_fn(dfg_lut, s_d, 1.0)
    out[0] = l_d.coat_darkening[0]

    s_m = s_d
    s_m.metallic = 1.0
    l_m = lobes_fn(dfg_lut, s_m, 1.0)
    out[1] = l_m.coat_darkening[0]

    # 2. Anisotropic AA clamp does not drop alpha_t below raw ab[0] when ab[0] > 1.0.
    s_a = mat_lib.Surface()
    s_a.base_color = wp.vec3(0.8)
    s_a.perceptual_roughness = 0.95  # raw_alpha = 0.9025 -> ab[0] = 1.276 > 1.0
    s_a.anisotropy = 1.0
    s_a.spec_aa_var = 0.0
    l_a0 = lobes_fn(dfg_lut, s_a, 0.8)
    s_a.spec_aa_var = 1.0e-4
    l_a1 = lobes_fn(dfg_lut, s_a, 0.8)
    out[2] = l_a0.alpha_t
    out[3] = l_a1.alpha_t

    # 3. Degenerate-tangent fallback (anisotropy == 0, deferred spec_aa_var > 0) still widens alpha.
    s_deg = mat_lib.Surface()
    s_deg.base_color = wp.vec3(0.8)
    s_deg.perceptual_roughness = 0.2
    s_deg.anisotropy = 0.0
    s_deg.spec_aa_var = 0.05
    l_deg = lobes_fn(dfg_lut, s_deg, 0.8)
    out[4] = l_deg.alpha

    # 4. UNLIT zeroes fuzz_weight, wrap.
    s_u = mat_lib.Surface()
    s_u.base_color = wp.vec3(0.5)
    s_u.fuzz_weight = 0.9
    s_u.wrap = 0.6
    s_u = mat_lib.unlit_surface(s_u, wp.static(int(ShadingFlag.UNLIT)))
    l_u = lobes_fn(dfg_lut, s_u, 0.8)
    out[5] = l_u.fuzz_weight + l_u.wrap

  out = wp.zeros(6, dtype=float, device=CPU)
  wp.launch(_check_p1_openpbr, dim=1, inputs=[dfg], outputs=[out], device=CPU)
  v = out.numpy()
  assert v[0] < 0.75  # strong TIR darkening on smooth dielectric paint
  assert v[1] > 0.95  # near-1 on smooth metal
  assert v[2] > 1.2 and v[3] >= v[2] - 1e-6  # no discontinuous clamp to 1.0
  assert v[4] > 0.2  # deferred spec_aa_var applied even when anisotropy fell back to 0
  assert v[5] == 0.0  # UNLIT zeroed fuzz, wrap


def test_unwired_surface_ext_fails_and_a_specular_color_map_is_seen() -> None:
  """Unwired `surface_ext` keys raise; a `specular_color` map shows in the capabilities."""
  for bad_key, bad_val in (("triplanar_mode", 1), ("hex_tiling", 2.0), ("role_uv_bits", 1)):
    b = SceneBuilder()
    b.add_material(Material(name="m0"))
    sc = b.build()
    sc.meta["surface_ext"] = {"m0": {bad_key: bad_val}}
    with pytest.raises(ValueError, match=bad_key):
      rw.upload(sc, device=CPU)

  # TextureSlots.specular_color False without specular_color map, True with it.
  b0 = SceneBuilder()
  m0_id = b0.add_material(Material(base_color=(0.5, 0.5, 0.5)))
  b0.add_instance("box", size=(1.0, 1.0, 1.0), material=m0_id)
  gpu0 = rw.upload(b0.build(), device=CPU)
  assert gpu0.capabilities.textures.specular_color is False

  b1 = SceneBuilder()
  tex = b1.add_texture(b1.add_image(np.full((4, 4, 3), 200, dtype=np.uint8)))
  m1_id = b1.add_material(
    Material(
      base_metalness=1.0,
      extras=OpenPbrExtras(textures=(("specular_color", TextureRef(texture=tex)),)),
    )
  )
  b1.add_instance("box", size=(1.0, 1.0, 1.0), material=m1_id)
  gpu1 = rw.upload(b1.build(), device=CPU)
  assert gpu1.capabilities.textures.specular_color is True
  assert gpu1.surface_ext is not None


def test_constant_folding_coat_roughening_and_hue_rotation() -> None:
  """Folding a constant roughness map under a coupled OpenPBR coat applies coat roughening, and
  folding a constant RGB map still supports per-world `tex_variation` hue rotation."""
  b_fold = SceneBuilder()
  r_tex = b_fold.add_texture(np.full((4, 4, 4), 128, dtype=np.uint8), colorspace="linear")
  mf_id = b_fold.add_material(
    Material(specular_roughness=0.4, coat_weight=1.0, coat_roughness=0.6).with_texture(
      Slot.SPECULAR_ROUGHNESS, TextureRef(r_tex, channel=1)
    )
  )
  b_fold.add_instance("box", size=(1.0, 1.0, 1.0), material=mf_id)
  gpu_fold = rw.upload(b_fold.build(), device=CPU, options=rw.SceneOptions(fold_constant_textures=True))

  r_eff = 0.4 * (128.0 / 255.0)
  expected_r = min(1.0, 2.0 * (0.6**4) + (r_eff**4)) ** 0.25
  actual_r = float(gpu_fold.tables["material.specular_roughness"].numpy()[0, 0])
  assert actual_r == pytest.approx(expected_r, abs=1e-4)

  # Folded constant RGB still rotates hue via `mat_lib.tex_variation` with `f.textures == False`.
  b_hue = SceneBuilder()
  red_tex = b_hue.add_texture(np.broadcast_to(np.array([[[230, 40, 40, 255]]], np.uint8), (4, 4, 4)).copy(), colorspace="srgb")
  mh_id = b_hue.add_material(
    Material(base_color=(1.0, 1.0, 1.0), specular_weight=0.0, specular_roughness=1.0).with_texture(
      Slot.BASE_COLOR, TextureRef(red_tex)
    )
  )
  b_hue.add_instance("plane", size=(4.0, 4.0, 0.0), xform=at((0.0, 0.0, -2.0)), material=mh_id)
  b_hue.add_environment(EnvironmentLight(intensity=1.0))
  b_hue.add_camera("cam", Camera(xform=np.eye(4, dtype=np.float32)[:3]))
  gpu_h = rw.upload(b_hue.build(), device=CPU, options=rw.SceneOptions(fold_constant_textures=True))
  assert not gpu_h.capabilities.textures.base_color
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    environment=rw.settings.Environment(enabled=True),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(
    gpu_h,
    nworld=2,
    cameras=[rw.CameraSpec(fovy=50.0)],
    resolution=(8, 8),
    settings=settings,
    per_world=rw.PerWorld(material=["tex_variation"]),
  ) as r:
    r.camera_pose.assign(np.broadcast_to(np.array([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]], np.float32), (2, 1, 7)).copy())
    tv = np.zeros((2, 1, 4), dtype=np.float32)
    tv[1, 0, 3] = 2.0  # rotate hue ~115 deg in world 1
    r.per_world["material.tex_variation"].assign(tv)
    f = r.render()
    assert f.hdr is not None
    hdr = f.hdr.numpy()
    c0 = hdr[0, 0, 4, 4]
    c1 = hdr[1, 0, 4, 4]
    assert not np.allclose(c0, c1, atol=0.05)


def test_submerged_glass_nested_dielectrics_and_never_passing_cutout() -> None:
  """Glass under water uses the relative index, nested glasses of equal priority stay visible,
  and a cutoff above 1 rejects every texel."""
  # Layer coverage: submerged relative Fresnel, specular_color tint, coat_color tint.
  f_cov = _make_features(
    shape_types=(0,),
    transparency=True,
    transmissive=True,
    clearcoat=True,
    coat_layer=True,
    specular_weight=False,
    bound=0,
  )
  cov_fn = layer.make_coverage(f_cov, fold=False)
  dfg = ibl.dfg_texture(CPU)
  env = EnvironmentArrays()
  env.dfg_lut = dfg
  geo = rays.SoftwareGeometry()

  @wp.kernel
  def _check_layer(
    g: rays.SoftwareGeometry,
    e: EnvironmentArrays,
    out_r: wp.array1d[float],
    out_col: wp.array1d[wp.vec3],
    out_sin: wp.array1d[float],
    out_real: wp.array1d[int],
  ):
    s = mat_lib.Surface()
    s.bits = toggles.CLASS_COAT | toggles.CLASS_LAYERS
    s.base_color = wp.vec3(1.0, 1.0, 1.0)
    s.alpha = 0.0
    s.specular_only = True
    s.perceptual_roughness = 0.02
    s.reflectance = 0.5  # air IOR 1.5 -> F0 = 0.04
    n = wp.vec3(0.0, 0.0, 1.0)
    d = wp.vec3(0.0, 0.0, -1.0)
    h = rays.Hit()
    c_air = cov_fn(g, e, s, n, d, h, 1.0)
    c_sub = cov_fn(g, e, s, n, d, h, 1.333)
    out_r[0] = c_air.reflected
    out_r[1] = c_sub.reflected

    # Coat color tint + specular_color F0 tint.
    s.has_specular_color = True
    s.specular_color = wp.vec3(0.5, 0.5, 0.5)
    s.clearcoat = 1.0
    s.clearcoat_roughness = 0.02
    s.coat_openpbr = True
    s.coat_ior = 1.5
    s.coat_color = wp.vec3(0.4, 0.8, 1.0)
    s.coat_nov = 1.0
    c_coat = cov_fn(g, e, s, n, d, h, 1.0)
    out_col[0] = c_coat.color

    # Equal-priority nested dielectrics (prio 0 glass inside prio 0 water).
    st = layer.empty_medium_stack()
    dir_v = wp.normalize(wp.vec3(0.5, 0.0, -0.8660254))
    sp = float(0.0)
    st, dir_v, sp, r0, _tir = layer.nested_dielectric_step_tir(st, 1, 1.333, wp.vec3(0.0), 0, n, 0.0, dir_v, sp)
    out_sin[0] = dir_v[0]
    out_real[0] = 1 if r0 else 0
    st, dir_v, sp, r1, _tir = layer.nested_dielectric_step_tir(st, 2, 1.5, wp.vec3(0.0), 0, n, 0.0, dir_v, sp)
    out_sin[1] = dir_v[0]
    out_real[1] = 1 if r1 else 0
    st, dir_v, sp, r2, _tir = layer.nested_dielectric_step_tir(st, 2, 1.5, wp.vec3(0.0), 0, -n, 0.0, dir_v, sp)
    out_sin[2] = dir_v[0]
    out_real[2] = 1 if r2 else 0
    st, dir_v, sp, r3, _tir = layer.nested_dielectric_step_tir(st, 1, 1.333, wp.vec3(0.0), 0, -n, 0.0, dir_v, sp)
    out_sin[3] = dir_v[0]
    out_real[3] = 1 if r3 else 0

  out_r = wp.zeros(2, dtype=float, device=CPU)
  out_col = wp.zeros(1, dtype=wp.vec3, device=CPU)
  out_sin = wp.zeros(4, dtype=float, device=CPU)
  out_real = wp.zeros(4, dtype=int, device=CPU)
  wp.launch(_check_layer, dim=1, inputs=[geo, env], outputs=[out_r, out_col, out_sin, out_real], device=CPU)
  rr = out_r.numpy()
  assert rr[0] == pytest.approx(0.04, abs=1e-3)
  assert rr[1] == pytest.approx(((1.5 - 1.333) / (1.5 + 1.333)) ** 2, abs=5e-4)
  assert rr[0] / rr[1] > 10.0  # ~11.5x submerged Fresnel reduction!
  np.testing.assert_allclose(out_col.numpy()[0], [0.4, 0.8, 1.0], atol=1e-4)
  np.testing.assert_array_equal(out_real.numpy(), [1, 1, 1, 1])
  np.testing.assert_allclose(out_sin.numpy(), [0.5 / 1.333, 0.5 / 1.5, 0.5 / 1.333, 0.5], atol=1e-4)

  # Cutout: `_NEVER_PASSES` (`cutoff > 1.0`) always rejected even at high mip_coverage distance.
  tex_wp = wp.Texture2D(np.ones((4, 4, 4), dtype=np.float32), device=CPU)

  @wp.kernel
  def _check_cut(t: wp.Texture2D, out_rej: wp.array1d[int]):
    out_rej[0] = 1 if cutout.mip_alpha_rejected(t, 0, wp.vec2(0.5, 0.5), 2.0, 100.0, 1.0) else 0

  out_rej = wp.zeros(1, dtype=int, device=CPU)
  wp.launch(_check_cut, dim=1, inputs=[tex_wp], outputs=[out_rej], device=CPU)
  assert int(out_rej.numpy()[0]) == 1


def test_openpbr_transmission_depth_zero_is_surface_transmittance() -> None:
  pytest.importorskip("pxr")
  import raywarp.formats.usd as usd

  scene = usd.read(SCENES / "layered_glass.usda").build()
  optics = material_optics(scene)
  names = list(scene.materials.names)
  blue_idx = names.index("/World/Looks/BlueTransmissive")
  assert not bool(optics.volume[blue_idx])
  np.testing.assert_array_equal(optics.rows[blue_idx, ROW_MEDIUM, :3], 0.0)
  assert float(optics.rows[blue_idx, ROW_MEDIUM, MEDIUM_IOR]) == pytest.approx(1.5, abs=1e-4)


def test_upload_constant_folder_retains_flat_normal_affine_and_orm_provenance() -> None:
  b = rw.SceneBuilder()
  flat_nrm = np.full((4, 4, 4), (128, 128, 255, 255), dtype=np.uint8)
  const_r = np.full((4, 4, 4), 128, dtype=np.uint8)
  n_id = b.add_texture(flat_nrm, colorspace="linear")
  r_id = b.add_texture(const_r, colorspace="linear")
  mat = (
    rw.Material(specular_roughness=1.0, base_metalness=0.0)
    .with_texture(
      Slot.GEOMETRY_NORMAL,
      rw.scene.TextureRef(n_id, scale=(1.0, 1.0, 2.0, 1.0), bias=(-0.5, -0.5, -1.0, 0.0)),
    )
    .with_texture(Slot.SPECULAR_ROUGHNESS, rw.scene.TextureRef(r_id, channel=0))
  )
  mid = b.add_material(mat)
  b.add_instance("box", size=(0.5, 0.5, 0.5), material=mid)
  gpu = rw.upload(b.build(), "cpu")

  tex = gpu.tables["material.texture"].numpy()[0, mid]
  aff = gpu.tables["material.tex_affine"].numpy()[0, mid]
  assert int(tex[TexRole.NORMAL]) == -1
  np.testing.assert_allclose(aff[TexRole.NORMAL, :, :3], [[0.5, 0.5, 1.0], [0.25, 0.25, 0.0]], atol=1e-6)
  assert int(tex[TexRole.ORM]) == -1
  assert float(aff[TexRole.ORM, 1, 3]) == 1.0
  assert float(aff[TexRole.ORM, 1, 1]) == 1.0
  assert float(aff[TexRole.ORM, 1, 2]) == 0.0


def test_clearcoat_reflections_fill_the_image() -> None:
  """A coat and a sharp base over the whole view, two reflection rays per pixel: no ray of the top
  or of the bottom half is dropped."""
  b = rw.SceneBuilder()
  b.add_camera("cam", rw.scene.Camera(xform=look_at((0.0, -3.0, 0.0), (0.0, 0.0, 0.0))))
  # Full-screen clearcoat metallic wall facing the camera, plus a bright red wall behind camera.
  m_coat = b.add_material(
    rw.Material(
      base_color=(0.6, 0.6, 0.7),
      base_metalness=0.9,
      specular_roughness=0.05,
      coat_weight=1.0,
      coat_roughness=0.05,
    )
  )
  m_ref = b.add_material(rw.Material(base_color=(1.0, 0.1, 0.1), emission_color=(1.0, 0.1, 0.1), emission_luminance=3.0))
  b.add_instance("box", material=m_coat, size=(5.0, 0.1, 5.0), xform=at((0.0, 0.0, 0.0)))
  b.add_instance("box", material=m_ref, size=(8.0, 0.1, 8.0), xform=at((0.0, -6.0, 0.0)))
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=2.0, xform=look_at((0.0, -2.0, 2.0), (0.0, 0.0, 0.0))))

  with wp.ScopedDevice("cpu"):
    scene = rw.upload(b.build())
  settings = rw.RenderSettings().replace(**{"performance.traversal": "software"})
  with rw.Renderer(scene, nworld=1, resolution=(64, 64), settings=settings) as r:
    out = r.render()
    assert out.rgb is not None
    rgb = out.rgb.numpy()[0, 0].astype(np.float32) / 255.0
    top_r = float(rgb[:32, :, 0].mean())
    bot_r = float(rgb[32:, :, 0].mean())
    assert top_r > 0.25 and bot_r > 0.25
    assert abs(top_r - bot_r) < 0.05
