"""Image effects after shading: tone mapping, LUTs, bloom, decals, lens and sensor effects."""

from __future__ import annotations

import subprocess
import sys
from typing import cast

import numpy as np
import pytest
import warp as wp
from conftest import NO_GI, whole_table
from fixtures.poses import add_box, at, look_at_pose, make_lens
from fixtures.post_passes import apply_decals

import raywarp as rw
from raywarp.core.kernels.abi.output_layout import OUT_DEPTH, OUT_HDR, OUT_RGBA
from raywarp.core.kernels.abi.structs import WANT_DEPTH, WANT_RGB, Cameras, EnvironmentArrays, Lens, OutputArrays, OutputTable
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.post.decals import Decal, make_decal
from raywarp.core.post.display import bloom as bloom_lib
from raywarp.core.post.display import deferred
from raywarp.core.post.display import lens as lens_lib
from raywarp.core.post.exposure import auto as auto_lib
from raywarp.core.post.exposure import source as source_lib
from raywarp.core.post.grading import color as color_lib
from raywarp.core.post.grading import colorimetry
from raywarp.core.post.grading import lut as lut_lib
from raywarp.core.post.sensor import effects as sensor_effects
from raywarp.core.post.sensor import isp as sensor_isp
from raywarp.core.post.sensor.inputs import SensorParams
from raywarp.core.sensors import LidarConfig, LidarNoise, LidarPattern, LidarSensor
from raywarp.scene import Light
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model.lights import EnvironmentLight, LightKind
from raywarp.scene.model.material import Material
from raywarp.scene.model.scene import Camera
from raywarp.scene.model.types import InstanceKind, Json
from raywarp.settings import Outputs


def _simple_box_scene(*, with_light: bool = True) -> rw.Scene:
  b = rw.SceneBuilder()
  mat = b.add_material(Material(base_color=(0.7, 0.3, 0.2), specular_roughness=0.5))
  b.add_instance("box", size=(1.0, 1.0, 1.0), xform=at((0.0, 0.0, -3.0)), material=mat, path="box")
  if with_light:
    b.add_light(rw.Light(kind=LightKind.DISTANT, intensity=3.0, xform=at((0.0, 0.0, 2.0))))
  b.add_camera("cam", Camera(xform=at((0.0, 0.0, 0.0))))
  return b.build()


def _ptr(arr: wp.array) -> wp.uint64:
  return wp.uint64(arr.ptr or 0)


@wp.kernel
def _eval_channel_pos(aberrations: wp.array1d[float], out: wp.array1d[wp.mat22]):
  i = wp.tid()
  out[i] = lens_lib.channel_positions(10, 12, wp.vec2(8.0, 8.0), aberrations[i])


@wp.kernel
def _eval_shot_read(vals: wp.array1d[float], out: wp.array1d[float]):
  i = wp.tid()
  v, _s = sensor_effects.shot_read_noise(vals[i], wp.vec2(4000.0, 3.0), -2.5, wp.uint32(123 + i))
  out[i] = v


@wp.kernel
def _eval_mirror_bayer(coords: wp.array1d[int], limit: int, out: wp.array1d[int]):
  i = wp.tid()
  out[i] = sensor_isp._mirror_bayer(coords[i], limit)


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


def _simple_card_scene(*, light_intensity: float = 50.0, with_geo: bool = True) -> rw.Scene:
  b = rw.SceneBuilder()
  if with_geo:
    mat = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), specular_roughness=0.8))
    b.add_instance("box", material=mat, size=(5.0, 5.0, 0.05), xform=at((0.0, 0.0, 0.0)))
  if light_intensity > 0.0:
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.DISTANT,
        intensity=light_intensity,
        xform=at((0.0, 0.0, 3.0)),
      )
    )
  return b.build()


def _cam_pose_z2() -> np.ndarray:
  # Camera at (0, 0, 2) looking down -Z (identity quaternion [0, 0, 0, 1] in xyzw).
  return np.array([[[0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32)


def _two_tone_room() -> rw.Scene:
  """Room with a bright left wall and a dark right wall so two cameras meter different EVs."""
  b = rw.SceneBuilder()
  bright = b.add_material(rw.Material(base_color=(0.85, 0.85, 0.85), specular_roughness=0.7))
  dark = b.add_material(rw.Material(base_color=(0.12, 0.10, 0.15), specular_roughness=0.7))
  floor = b.add_material(rw.Material(base_color=(0.4, 0.4, 0.4), specular_roughness=0.8))
  b.add_instance("box", material=floor, size=(6.0, 6.0, 0.1), xform=at((0.0, 0.0, -0.1)))
  b.add_instance("box", material=bright, size=(0.1, 4.0, 3.0), xform=at((-2.0, 0.0, 1.5)))
  b.add_instance("box", material=dark, size=(0.1, 4.0, 3.0), xform=at((2.0, 0.0, 1.5)))
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=60.0, radius=0.1, xform=at((-1.2, 0.0, 2.0))))
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=8.0, radius=0.1, xform=at((1.2, 0.0, 2.0))))
  return b.build()


def _make_room_scene(n_lights: int = 1) -> rw.GpuScene:
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(0.65, 0.62, 0.58), specular_roughness=0.8))
  wall = b.add_material(rw.Material(base_color=(0.75, 0.72, 0.68), specular_roughness=0.85))
  accent = b.add_material(rw.Material(base_color=(0.85, 0.25, 0.20), specular_roughness=0.4))
  add_box(b, (-3.0, -3.0, -0.1), (3.0, 3.0, 0.0), floor)
  add_box(b, (-3.0, 1.2, 0.0), (3.0, 1.4, 2.5), wall)
  xf = np.c_[np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)]
  xf[:, 3] = (0.0, 0.15, 0.35)
  b.add_instance("box", size=(0.35, 0.35, 0.35), xform=xf, material=accent, path="dyn")
  if n_lights >= 1:
    b.add_light(Light.sun((-0.4, 0.3, -0.85), illuminance=40000.0, color=(1.0, 0.96, 0.92)))
  b.add_environment(EnvironmentLight(intensity=1200.0, color=(0.6, 0.75, 1.0)))
  return rw.upload(b.build(), device="cpu")


def _simple_scene() -> rw.GpuScene:
  """Minimal 1-sphere scene with 1 light and 1 camera on CPU."""
  b = SceneBuilder()
  m0 = b.add_material(Material(base_color=(0.7, 0.3, 0.2)))
  b.add_instance(InstanceKind.SPHERE, size=(0.3, 0.3, 0.3), material=m0)
  b.add_light(Light.sun((0.2, 0.3, -0.9), illuminance=3.0))
  cam_m = np.eye(4, dtype=np.float32)[:3]
  cam_m[:, 3] = (0.0, 0.0, 2.0)
  b.add_camera("cam0", Camera(xform=cam_m, focal_length=28.0))
  return rw.upload(b.build(), device="cpu")


CPU = wp.get_device("cpu")


def test_sensor_configs_reject_non_finite_and_lidar_active_skip() -> None:
  """Non-finite sensor values raise `ValueError`; a rolling shutter LiDAR respects `active=`."""
  pat = LidarPattern.grid(8, 4)
  with pytest.raises(ValueError, match="finite"):
    LidarNoise(range_std=float("nan"))
  with pytest.raises(ValueError, match="finite"):
    LidarConfig(pattern=pat, max_range=float("inf"))

  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_simple_box_scene(with_light=False))
    cfg = LidarConfig(pattern=LidarPattern.grid(8, 4), rolling_shutter=True, intensity=False)
    with LidarSensor(gpu, cfg, nworld=2) as lidar:
      lidar.scan(scan_dt=0.1)
      assert lidar._batched_dirs is not None
      w1_before = lidar._batched_dirs.numpy()[lidar._ray_world_stride :].copy()
      lidar.linear_vel.assign(np.array([[0.0, 0.0, 0.0], [50.0, 20.0, 10.0]], dtype=np.float32))
      lidar.angular_vel.assign(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 10.0]], dtype=np.float32))
      active = wp.array(np.array([0], dtype=np.int32), dtype=int)
      lidar.scan(scan_dt=0.1, active=active)
      w1_after = lidar._batched_dirs.numpy()[lidar._ray_world_stride :]
      np.testing.assert_array_equal(w1_after, w1_before)


def test_lut_3d_nan_safe() -> None:
  """`sample_lut_3d_tetrahedral` sanitizes NaN and +/-Inf without OOB reads."""

  @wp.kernel(module="unique", enable_backward=False)
  def _k(table: wp.array2d[wp.vec3], pts: wp.array1d[wp.vec3], out: wp.array1d[wp.vec3]):
    i = wp.tid()
    out[i] = lut_lib.sample_lut_3d_tetrahedral(table, 0, 2, pts[i], wp.vec3(0.0), wp.vec3(1.0))

  with wp.ScopedDevice("cpu"):
    # Identity 2x2x2 LUT
    table = wp.array(
      np.array([[[r, g, b] for b in (0.0, 1.0) for g in (0.0, 1.0) for r in (0.0, 1.0)]], dtype=np.float32),
      dtype=wp.vec3,
    )
    pts = wp.array(
      np.array([[np.nan, -np.inf, np.inf], [-5.0, 0.5, 5.0]], dtype=np.float32),
      dtype=wp.vec3,
    )
    out = wp.zeros(2, dtype=wp.vec3)
    wp.launch(_k, dim=2, inputs=[table, pts, out])
    arr = out.numpy()
    assert np.isfinite(arr).all()
    np.testing.assert_allclose(arr[0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(arr[1], [0.0, 0.5, 1.0])


def test_deferred_runs_taa_before_bloom() -> None:
  dev = wp.get_device("cpu")
  # Verify TAA (`pre_display`) runs BEFORE bloom extraction (zeroing HDR leaves bloom mip 0 zero).
  s_bloom = rw.RenderSettings(
    exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
    post=rw.settings.Post(bloom_strength=0.5, bloom_threshold=1.0),
  )
  im2 = deferred.Imaging(dev, 1, [(8, 8)], [(8, 8)])
  im2.configure(s_bloom, need_exposed=False)
  hdr = wp.full((1, 64), wp.vec3(50.0, 50.0, 50.0), dtype=wp.vec3, device=dev)
  rgb = wp.zeros((1, 64), dtype=wp.uint32, device=dev)
  lens = wp.array([make_lens(0, WANT_RGB)], dtype=Lens, device=dev)
  exposure = wp.ones(1, dtype=float, device=dev)

  src = source_lib.Source()
  src.kind = source_lib.HDR
  src.hdr = hdr
  src.hdr16 = im2.placeholders.vec3h
  src.exposure = exposure
  src.lens = lens
  src.worlds = wp.zeros(0, dtype=int, device=dev)

  env = EnvironmentArrays()
  env.look = wp.zeros(1, dtype=rw.core.post.grading.look.Look, device=dev)

  tbl = OutputTable()
  tbl.wants = WANT_RGB
  tbl.world_skip = wp.zeros(1, dtype=bool, device=dev)
  tbl.rgb = _ptr(rgb)
  tbl.hdr = _ptr(hdr)
  out = OutputArrays()
  out.table = tbl
  out.rows = 1
  out.row = 64
  out.bits = OUT_HDR | 1  # OUT_RGBA=1
  out.half = 0

  def taa() -> source_lib.Source:
    hdr.zero_()
    return src

  im2.run(src, env, out, None, traced=out, pre_display=taa)
  assert im2._bloom is not None
  assert float(im2._bloom[0].mips[0].numpy().max()) == 0.0


def test_bloom_extract_fast_path_and_want_rgb_skip() -> None:
  dev = wp.get_device("cpu")
  w, h = 8, 8
  hdr = wp.full((1, 2 * w * h), wp.vec3(10.0, 10.0, 10.0), dtype=wp.vec3, device=dev)
  lens = wp.array([make_lens(0, WANT_RGB), make_lens(w * h, WANT_DEPTH)], dtype=Lens, device=dev)
  src = source_lib.Source()
  src.kind = source_lib.HDR
  src.hdr = hdr
  src.hdr16 = wp.zeros((1, 1), dtype=wp.vec3h, device=dev)
  src.exposure = wp.ones(1, dtype=float, device=dev)
  src.lens = lens
  src.worlds = wp.zeros(0, dtype=int, device=dev)
  scale = wp.ones((1, 2), dtype=float, device=dev)

  b0 = bloom_lib.Bloom(dev, 1, w, h)
  mip0 = b0.extract_source(src, (b0.width, b0.height), scale, 0, 1, threshold=1.0, knee=0.5)
  assert float(mip0.numpy().mean()) > 1.0

  # Cam 1 has WANT_RGB == 0 -> extract_source and _run_pyramid must leave all mips at 0.
  b1 = bloom_lib.Bloom(dev, 1, w, h)
  mip1 = b1.extract_source(src, (b0.width, b0.height), scale, 1, 1, threshold=1.0, knee=0.5)
  assert float(np.abs(mip1.numpy()).max()) == 0.0


def test_lens_aberration_clamped_against_div_by_zero() -> None:
  vals = wp.array([-1.0, 1.0, -5.0, 5.0, float("nan")], dtype=float, device="cpu")
  out = wp.zeros(5, dtype=wp.mat22, device="cpu")
  wp.launch(_eval_channel_pos, dim=5, inputs=[vals], outputs=[out], device="cpu")
  arr = out.numpy()
  assert np.isfinite(arr).all()
  # -1.0 and -5.0 clamp identically to -0.5; +1.0 and +5.0 clamp identically to +0.5.
  np.testing.assert_allclose(arr[0], arr[2])
  np.testing.assert_allclose(arr[1], arr[3])


def test_sensor_configure_allocates_clean_for_motion_and_releases_when_off() -> None:
  dev = wp.get_device("cpu")
  sn = sensor_effects.Sensor(dev, 2, [(16, 16)])

  # Enable motion blur + depth + bayer + jpeg with auto-exposure (HDR path):
  # clean_hdr is allocated, while display-space `clean` is skipped to save 8 B/px.
  s_on = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "depth", "motion"),
    sensor=rw.settings.Sensor(motion_blur=0.5, depth="range", bayer="rggb", jpeg_quality=75),
  )
  sn.configure(s_on, per_world=False)
  assert sn.clean.shape == (1, 1)
  assert sn.clean_hdr.shape == (2, 256)
  assert sn.clean_depth.shape == (2, 256)
  assert sn._cfa.shape == (2, 256)
  assert sn._jpeg_buf.shape == (2, 256)

  # Manual exposure without HDR output (display path): `clean` allocated instead of `clean_hdr`.
  s_disp = s_on.replace(exposure={"mode": "manual"})
  sn.configure(s_disp, per_world=False)
  assert sn.clean.shape == (2, 256)
  assert sn.clean_hdr.shape == (1, 1)

  # Turn everything off: all scratch buffers released back to (1, 1).
  sn.configure(rw.RenderSettings(), per_world=False)
  assert sn.clean.shape == (1, 1)
  assert sn.clean_hdr.shape == (1, 1)
  assert sn.clean_depth.shape == (1, 1)
  assert sn._cfa.shape == (1, 1)
  assert sn._jpeg_buf.shape == (1, 1)


def test_stereo_and_range_depth_bounds_no_float16_inf() -> None:
  dev = wp.get_device("cpu")
  w, h = 16, 16
  npix = w * h
  clean_depth = wp.full((1, npix), 9.9, dtype=float, device=dev)
  depth16 = wp.zeros((1, npix), dtype=wp.float16, device=dev)
  world_skip = wp.zeros(1, dtype=bool, device=dev)

  tbl = OutputTable()
  tbl.wants = WANT_DEPTH
  tbl.world_skip = world_skip
  tbl.depth = _ptr(depth16)
  out = OutputArrays()
  out.table = tbl
  out.rows = 1
  out.row = npix
  out.bits = OUT_DEPTH
  out.half = OUT_DEPTH

  cams = Cameras()
  cams.lens = wp.array([make_lens(0, WANT_DEPTH)], dtype=Lens, device=dev)
  cams.camera_pos = wp.zeros((1, 1), dtype=wp.vec3, device=dev)
  cams.camera_rot = wp.full((1, 1), wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), dtype=wp.mat33, device=dev)
  cams.camera_fovy = wp.full((1, 1), 60.0, dtype=float, device=dev)
  cams.camera_intrinsics = wp.zeros((1, 1), dtype=wp.vec4, device=dev)
  cams.camera_res = wp.array([wp.vec2i(w, h)], dtype=wp.vec2i, device=dev)
  cams.nworld = 1
  cams.nrender = 1
  cams.nray = npix

  p = SensorParams()
  p.stereo = True
  p.baseline = 0.05
  p.disparity_noise = 2.0  # huge noise: drives dn near 0 so fb/dn would overflow float16!
  p.disparity_step = 0.0
  p.min_depth = 0.5
  p.max_depth = 10.0
  p.miss = 0  # "zero"

  seed = wp.array([42], dtype=wp.int32, device=dev)
  frame = wp.zeros(1, dtype=int, device=dev)

  wp.launch(sensor_effects.make_stereo(), dim=(1, h), inputs=[cams, p, clean_depth, seed, frame, 0], outputs=[out], device=dev)
  d_stereo = depth16.numpy()[0].astype(np.float32)
  assert np.isfinite(d_stereo).all(), "stereo float16 depth overflowed to Inf/NaN"
  nonzero = d_stereo[d_stereo > 0.0]
  assert len(nonzero) > 0
  assert (nonzero >= 0.5 - 1e-2).all() and (nonzero <= 10.0 + 1e-2).all()

  # Range model with huge sigma also stays finite and within [min_depth, max_depth] (or miss=0).
  p.stereo = False
  p.range_noise = wp.vec3(50000.0, 0.0, 0.0)
  wp.launch(
    sensor_effects.range_pass, dim=(1, npix), inputs=[cams, p, clean_depth, seed, frame, 0, 0], outputs=[out], device=dev
  )
  d_range = depth16.numpy()[0].astype(np.float32)
  assert np.isfinite(d_range).all(), "range float16 depth overflowed to Inf/NaN"
  nonzero_r = d_range[d_range > 0.0]
  assert (nonzero_r >= 0.5 - 1e-2).all() and (nonzero_r <= 10.0 + 1e-2).all()


def test_shot_read_noise_guards_non_finite() -> None:
  vals = wp.array([0.5, float("inf"), float("-inf"), float("nan")], dtype=float, device="cpu")
  out = wp.zeros(4, dtype=float, device="cpu")
  wp.launch(_eval_shot_read, dim=4, inputs=[vals], outputs=[out], device="cpu")
  arr = out.numpy()
  assert np.isfinite(arr).all()
  assert (arr >= 0.0).all() and arr[0] <= 1.0


def test_mirror_bayer_small_limits() -> None:
  for limit in (1, 2, 3, 6):
    coords_np = np.array(list(range(-2, limit + 2)), dtype=np.int32)
    coords = wp.array(coords_np, dtype=int, device="cpu")
    out = wp.zeros(len(coords_np), dtype=int, device="cpu")
    wp.launch(_eval_mirror_bayer, dim=len(coords_np), inputs=[coords, limit], outputs=[out], device="cpu")
    got = out.numpy()
    assert (got >= 0).all() and (got < limit).all()
    if limit >= 2:
      np.testing.assert_array_equal(got & 1, coords_np & 1)


def test_grading_lut_applies_alone_and_lazy_alloc() -> None:
  """`Grading(lut='filmic')` applies without another grading value; `lut=None` allocates no
  `Lut3DPass`."""
  gpu = rw.upload(_simple_room_scene(light_intensity=60.0), device="cpu")
  base_cfg = rw.RenderSettings(
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    exposure=rw.settings.Exposure(mode="manual", ev100=2.0),
    performance=rw.settings.Performance(traversal="software"),
  )
  pose = look_at_pose((0.0, -1.2, 0.9), (0.0, 0.4, 0.8))[None, None]
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=base_cfg) as r_base:
    assert not r_base._display.lut.enabled  # lazy allocation when lut is None
    r_base.camera_pose.assign(pose)
    rgb_base = r_base.render().rgb
    assert rgb_base is not None
    img_base = rgb_base.numpy().copy()

  lut_cfg = base_cfg.replace(grading=rw.settings.Grading(lut="filmic", lut_strength=1.0))
  assert not lut_cfg.grading.on
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=lut_cfg) as r_lut:
    assert r_lut._display.lut.enabled
    r_lut.camera_pose.assign(pose)
    rgb_lut = r_lut.render().rgb
    assert rgb_lut is not None
    img_lut = rgb_lut.numpy().copy()

  assert int(np.abs(img_lut[..., :3].astype(np.int32) - img_base[..., :3].astype(np.int32)).max()) > 3


def test_sensor_noise_independent_channel_rng_streams() -> None:
  """Perturbing R in the exact-Poisson regime (< 32 e-) must never desync G or B RNG streams."""
  dev = wp.get_device("cpu")
  w, h = 16, 16
  npix = w * h

  def _run_hdr_sensor(r_val: float) -> np.ndarray:
    hdr = wp.full((1, npix), wp.vec3(r_val, 0.004, 0.002), dtype=wp.vec3, device=dev)
    rgb = wp.zeros((1, npix), dtype=wp.uint32, device=dev)
    skip = wp.zeros(1, dtype=bool, device=dev)
    tbl = OutputTable()
    tbl.wants = WANT_RGB
    tbl.world_skip = skip
    tbl.hdr = wp.uint64(hdr.ptr or 0)
    tbl.rgb = wp.uint64(rgb.ptr or 0)
    out = OutputArrays()
    out.table = tbl
    out.rows = 1
    out.row = npix
    out.bits = OUT_HDR | OUT_RGBA
    out.half = 0

    cams = Cameras()
    cams.lens = wp.array([make_lens(0, WANT_RGB)], dtype=Lens, device=dev)
    cams.camera_res = wp.array([wp.vec2i(w, h)], dtype=wp.vec2i, device=dev)
    cams.worlds = wp.zeros(0, dtype=int, device=dev)
    cams.nworld = 1
    cams.nrender = 1
    cams.nray = npix

    sn = sensor_effects.Sensor(dev, 1, [(w, h)])
    cfg = rw.RenderSettings(
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      post=rw.settings.Post(tone_mapper="clamp"),
      sensor=rw.settings.Sensor(noise=True, full_well=1000.0, read_noise=2.0),
    )
    sn.configure(cfg, per_world=False, deferred_on=False)
    world_tables = {
      "sensor.noise": wp.array([wp.vec2(1000.0, 2.0)], dtype=wp.vec2, device=dev),
      "sensor.vignette": wp.array([wp.vec3(0.0, 0.0, 0.0)], dtype=wp.vec3, device=dev),
      "sensor.response": wp.array([wp.vec4(1.0, 1.0, 0.5, 1.0)], dtype=wp.vec4, device=dev),
    }
    seed = wp.array([42], dtype=wp.int32, device=dev)
    sn.run(out, cams, seed=seed, motion=None, world=world_tables, skip=skip)
    packed = rgb.numpy().view(np.uint8).reshape(h, w, 4)
    return packed.copy()

  a = _run_hdr_sensor(0.005)  # 5 electrons (exact Poisson)
  b = _run_hdr_sensor(0.025)  # 25 electrons (different Poisson draw count!)
  c = _run_hdr_sensor(0.500)  # 500 electrons (Gaussian branch!)
  np.testing.assert_array_equal(a[..., 1], b[..., 1])
  np.testing.assert_array_equal(a[..., 2], b[..., 2])
  np.testing.assert_array_equal(a[..., 1], c[..., 1])
  np.testing.assert_array_equal(a[..., 2], c[..., 2])


def test_log_hdr_lut_separates_highlights_with_a_sensor() -> None:
  """A `log_hdr` LUT sees the light before the tone map clips it, also with a sensor on."""
  gpu = rw.upload(_simple_card_scene(light_intensity=400.0), device="cpu")
  base_cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    exposure=rw.settings.Exposure(mode="manual", ev100=4.0),
    post=rw.settings.Post(tone_mapper="clamp"),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    sensor=rw.settings.Sensor(vignette=(-0.1, 0.0, 0.0)),
    performance=rw.settings.Performance(traversal="software"),
  )

  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=base_cfg) as r:
    r.camera_pose.assign(_cam_pose_z2())
    r.set_lut("identity", input_space="log_hdr")
    r.render()
    assert r.outputs.rgb is not None
    ev0_center = int(r.outputs.rgb.numpy()[0, 0, 8, 8, 0])

    # Raise exposure by +3 stops -> log_hdr separates bright >1.0 HDR even with clamp + Sensor!
    r.update_settings(**{"exposure.ev100": 1.0})
    r.render()
    assert r.outputs.rgb is not None
    ev1_center = int(r.outputs.rgb.numpy()[0, 0, 8, 8, 0])
    assert ev1_center > ev0_center + 20, f"log_hdr + sensor failed to separate +3 EV: {ev0_center} vs {ev1_center}"


@pytest.mark.parametrize("kelvin", [1000.0, 1001.0, 25000.0, 40000.0])
@pytest.mark.parametrize("tint", [-0.5, 0.5])
def test_white_xy_host_matches_device_at_bounds(kelvin: float, tint: float) -> None:
  """Host `_white_xy_host` / `adaptation_matrix_host` preserves tint at <=1000K and >=25000K."""
  xy_dev, mat_dev = colorimetry.white_balance([(kelvin, tint)])
  xy_host = colorimetry._white_xy_host(kelvin, tint)
  xy_zero = colorimetry._white_xy_host(kelvin, 0.0)
  assert np.hypot(xy_host[0] - xy_zero[0], xy_host[1] - xy_zero[1]) > 1e-3
  np.testing.assert_allclose(xy_host, xy_dev[0], atol=1e-4)
  mat_host = np.asarray(colorimetry.adaptation_matrix_host(kelvin, tint), dtype=np.float32).reshape(3, 3)
  np.testing.assert_allclose(mat_host, mat_dev[0], atol=1e-3)


def test_decals_broadcast_skip_and_active_worlds() -> None:
  """Broadcast `(1,)` `world_skip` skips ALL worlds (not only w=0), and `worlds` restricts work."""
  dev = wp.get_device("cpu")
  nworld, w, h = 3, 16, 16
  d = make_decal(pos=(0.0, 0.0, 0.0), size=(4.0, 4.0, 1.0), color=(1.0, 0.0, 0.0, 1.0), fade_edge=0.0)
  decals = wp.array([d], dtype=Decal, device=dev).reshape((1, 1))
  cam_pos = wp.full((nworld,), wp.vec3(0.0, 0.0, 2.0), dtype=wp.vec3, device=dev)
  cam_rot = wp.full((nworld,), wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), dtype=wp.mat33, device=dev)
  fovy = wp.full((nworld,), 45.0, dtype=float, device=dev)
  pos = wp.zeros((nworld, h, w), dtype=wp.vec3, device=dev)
  nrm = wp.full((nworld, h, w), wp.vec3(0.0, 0.0, 1.0), dtype=wp.vec3, device=dev)
  col = wp.full((nworld, h, w), wp.vec3(0.0, 1.0, 0.0), dtype=wp.vec3, device=dev)

  # Broadcast skip=[True] must skip worlds 0, 1, AND 2!
  skip_all = wp.array([True], dtype=wp.bool, device=dev)
  apply_decals(
    decals, cam_pos=cam_pos, cam_rot=cam_rot, cam_fovy_deg=fovy, position=pos, normal=nrm, color_buf=col, world_skip=skip_all
  )
  np.testing.assert_allclose(col.numpy()[..., 1], 1.0)
  np.testing.assert_allclose(col.numpy()[..., 0], 0.0)

  # Active worlds=[1] modifies ONLY world 1; worlds 0 and 2 stay untouched.
  active = wp.array([1], dtype=wp.int32, device=dev)
  apply_decals(
    decals, cam_pos=cam_pos, cam_rot=cam_rot, cam_fovy_deg=fovy, position=pos, normal=nrm, color_buf=col, worlds=active
  )
  arr = col.numpy()
  np.testing.assert_allclose(arr[0, :, :, 0], 0.0)
  np.testing.assert_allclose(arr[1, :, :, 0], 1.0)
  np.testing.assert_allclose(arr[2, :, :, 0], 0.0)


def test_sensor_per_world_exposure(scene) -> None:
  """A sensor honors `PerWorld(env=["exposure"])`; a per-world vignette needs no base one."""
  xml = """
  <mujoco>
    <worldbody>
      <light pos="0 0 3" dir="0 0 -1"/>
      <geom type="plane" size="5 5 0.1" rgba="0.5 0.5 0.5 1"/>
      <camera name="cam" pos="0 0 2" xyaxes="1 0 0 0 1 0" fovy="45"/>
    </worldbody>
  </mujoco>
  """
  # 1. Non-deferred HDR sensor with PerWorld(env=["exposure"]): world 1 has 8x world 0's exposure.
  s = scene(
    xml,
    nworld=2,
    cam_res=(16, 16),
    per_world=rw.PerWorld(env=["exposure"]),
    outputs=rw.Outputs.of("rgb", "hdr"),
    **{"exposure.mode": "manual", "gi.enabled": False, "sensor.vignette": (-0.1, 0.0, 0.0)},
  )
  base_exp = float(whole_table(s.r.per_world["exposure"]).numpy()[0])
  whole_table(s.r.per_world["exposure"]).assign(np.array([0.25 * base_exp, 2.0 * base_exp], dtype=np.float32))
  s.render()
  rgb = s.rgb().astype(np.float32)
  assert rgb[1].mean() > rgb[0].mean() + 0.15, f"per-world exposure ignored in HDR sensor: {rgb[0].mean()} vs {rgb[1].mean()}"

  # 2. Deferred display with ONLY PerWorld(env=["sensor.vignette"]) (base sensor.color() is False).
  s2 = scene(
    xml,
    nworld=2,
    cam_res=(16, 16),
    per_world=rw.PerWorld(env=["sensor.vignette"]),
    outputs=rw.Outputs.of("rgb", "hdr"),
    **{"exposure.mode": "auto", "gi.enabled": False},
  )
  assert s2.r._display.imaging is not None
  assert s2.r._display.imaging.exposed.shape == (2, 16 * 16)


def test_extreme_and_inf_hdr_tonemaps_and_sensor_noise_stay_bright_finite() -> None:
  """`+inf` and `1e30` HDR inputs map cleanly to bright white (not NaN/black) across all tone
  mappers and `shot_read_noise`."""

  @wp.kernel
  def run(
    inp: wp.array1d[wp.vec3],
    aces_out: wp.array1d[wp.vec3],
    rtx_out: wp.array1d[wp.vec3],
    pbr_out: wp.array1d[wp.vec3],
    agx_out: wp.array1d[wp.vec3],
    noise_out: wp.array1d[float],
  ) -> None:
    i = wp.tid()
    c = inp[i]
    aces_out[i] = color_lib.display_transform(c, wp.static(int(color_lib.ToneMapper.ACES)))
    rtx_out[i] = color_lib.display_transform(c, wp.static(int(color_lib.ToneMapper.ACES_RTX)))
    pbr_out[i] = color_lib.display_transform(c, wp.static(int(color_lib.ToneMapper.PBR_NEUTRAL)))
    agx_out[i] = color_lib.display_transform(c, wp.static(int(color_lib.ToneMapper.AGX)))
    v, _s = sensor_effects.shot_read_noise(c[0], wp.vec2(10000.0, 2.0), -1.0, wp.uint32(12345))
    noise_out[i] = v

  vals = np.array([[np.inf, np.inf, np.inf], [1.0e30, 1.0e30, 1.0e30]], dtype=np.float32)
  inp = wp.array(vals, dtype=wp.vec3, device="cpu")
  outs = [wp.zeros(2, dtype=wp.vec3, device="cpu") for _ in range(4)]
  noise_out = wp.zeros(2, dtype=float, device="cpu")
  wp.launch(run, dim=2, inputs=[inp], outputs=[*outs, noise_out], device="cpu")
  for arr in outs:
    got = arr.numpy()
    assert np.isfinite(got).all()
    assert (got > 0.9).all(), f"extreme/inf HDR turned dark: {got}"
  n_got = noise_out.numpy()
  assert np.isfinite(n_got).all() and (n_got > 1.0e10).all()


def test_multicam_post_passes_batch_uniform_and_fallback_nonuniform(monkeypatch: pytest.MonkeyPatch) -> None:
  """Uniform-resolution multi-camera rigs launch `AutoExposure.meter`, `deferred_display`, and
  `Lut3DPass` once across all cameras (matching per-camera renders bit-for-bit); non-uniform
  rigs fall back cleanly to per-camera launches."""
  gpu = rw.upload(_two_tone_room(), device="cpu")
  cfg = rw.RenderSettings(
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    exposure=rw.settings.Exposure(mode="auto", adaptation="per_frame"),
    grading=rw.settings.Grading(lut="filmic", lut_strength=0.75),
    outputs=rw.Outputs(rgb=rw.settings.ColorOutput()),
    performance=rw.settings.Performance(traversal="software"),
  )
  cam_poses = [
    look_at_pose((0.0, 0.0, 1.2), (-2.0, 0.0, 1.2)),
    look_at_pose((0.0, 0.0, 1.2), (2.0, 0.0, 1.2)),
    look_at_pose((0.0, -0.5, 1.0), (-2.0, 0.3, 1.4)),
    look_at_pose((0.0, 0.5, 1.0), (2.0, -0.3, 1.4)),
  ]

  # Reference: each camera rendered individually.
  refs = []
  for p in cam_poses:
    with rw.Renderer(gpu, nworld=2, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=cfg) as r1:
      r1.camera_pose.assign(np.broadcast_to(p, (2, 1, 7)).copy())
      rgb_r1 = r1.render().rgb
      assert rgb_r1 is not None
      refs.append(host_copy(rgb_r1)[:, 0].copy())

  # Uniform 4-camera rig: 1 launch per post pass, bit-for-bit identical RGB.
  counts = {"meter": 0, "display": 0, "lut": 0}
  orig_launch = wp.launch
  orig_launch_tiled = wp.launch_tiled

  def spy_launch(kernel, *args, **kwargs):
    if kernel is deferred.deferred_display:
      counts["display"] += 1
    elif kernel is lut_lib._apply_lut_3d_outputs:
      counts["lut"] += 1
    return orig_launch(kernel, *args, **kwargs)

  def spy_launch_tiled(kernel, *args, **kwargs):
    if kernel is auto_lib.meter:
      counts["meter"] += 1
    return orig_launch_tiled(kernel, *args, **kwargs)

  monkeypatch.setattr(wp, "launch", spy_launch)
  monkeypatch.setattr(wp, "launch_tiled", spy_launch_tiled)

  cams4 = [rw.CameraSpec(fovy=60.0) for _ in range(4)]
  with rw.Renderer(gpu, nworld=2, cameras=cams4, resolution=(16, 16), settings=cfg) as r4:
    r4.camera_pose.assign(np.broadcast_to(np.stack(cam_poses, axis=0), (2, 4, 7)).copy())
    rgb_r4 = r4.render().rgb
    assert rgb_r4 is not None
    got = host_copy(rgb_r4).copy()
    # Fused 3D LUT inside `deferred_display` eliminates the standalone `_apply_lut_3d_outputs` pass!
    assert counts == {"meter": 1, "display": 1, "lut": 0}
    for ci, ref in enumerate(refs):
      np.testing.assert_array_equal(got[:, ci], ref, err_msg=f"cam {ci} mismatch")

  # Standalone 3D LUT (no deferred display): uniform 4-cam rig launches `Lut3DPass` once.
  cfg_lut_only = cfg.replace({"exposure.mode": "manual", "exposure.adaptation": "locked"})
  counts = {"meter": 0, "display": 0, "lut": 0}
  with rw.Renderer(gpu, nworld=2, cameras=cams4, resolution=(16, 16), settings=cfg_lut_only) as r4_lut:
    r4_lut.camera_pose.assign(np.broadcast_to(np.stack(cam_poses, axis=0), (2, 4, 7)).copy())
    r4_lut.render()
    assert counts == {"meter": 0, "display": 0, "lut": 1}

  # Non-uniform 2-camera rig: falls back cleanly to 2 launches per post pass (LUT fused in display).
  counts = {"meter": 0, "display": 0, "lut": 0}
  cams_nonuniform = [rw.CameraSpec(fovy=60.0, resolution=(16, 16)), rw.CameraSpec(fovy=60.0, resolution=(24, 12))]
  with rw.Renderer(gpu, nworld=1, cameras=cams_nonuniform, resolution=(16, 16), settings=cfg) as r2:
    r2.camera_pose.assign(np.stack(cam_poses[:2], axis=0)[None, :, :])
    r2.render()
    assert counts == {"meter": 2, "display": 2, "lut": 0}
    cam0_rgb = r2.outputs.cameras[0].rgb
    assert cam0_rgb is not None
    np.testing.assert_array_equal(host_copy(cam0_rgb)[0, 0], refs[0][0])


def test_quality_bloom_spares_diffuse_and_sky_lifts_emissives() -> None:
  """`QUALITY` bloom threshold/knee extracts zero energy from diffuse surfaces and normal skies
  (`<= 1.25` exposed linear HDR) while still blooming super-white HDR emissives (`>= 3.0`)."""
  q = rw.RenderSettings().replace(rw.QUALITY)
  cutoff = q.post.bloom_threshold * (1.0 - q.post.bloom_knee)
  assert cutoff >= 1.2, f"bloom cutoff {cutoff:.3f} too low (will haze diffuse/sky)"

  @wp.kernel
  def _eval_th(vals: wp.array1d[wp.vec3], th: float, kn: float, out: wp.array1d[wp.vec3]) -> None:
    i = wp.tid()
    out[i] = bloom_lib.soft_threshold(vals[i], th, kn)

  dev = wp.get_device("cpu")
  probe = np.array([[0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [1.2, 1.2, 1.2], [5.0, 4.0, 3.0]], dtype=np.float32)
  inp = wp.array(probe, dtype=wp.vec3, device=dev)
  out = wp.zeros(len(probe), dtype=wp.vec3, device=dev)
  wp.launch(_eval_th, dim=len(probe), inputs=[inp, q.post.bloom_threshold, q.post.bloom_knee], outputs=[out], device=dev)
  res = out.numpy()
  assert float(res[0].max()) == 0.0
  assert float(res[1].max()) == 0.0
  assert float(res[2].max()) == 0.0
  assert float(res[3].max()) > 2.0


def test_sensor_range_pass_uniform_multicam_edge_dropout() -> None:
  """Uniform-resolution multi-camera `range` + `edge_dropout` runs cleanly without OOB on
  `cams.camera_res[cam]` when batched (`cam = -ncam < 0`)."""
  scene = _make_room_scene()
  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "depth"),
    gi=NO_GI,
    exposure=rw.settings.Exposure(mode="manual", ev100=12.0),
    sensor=rw.settings.Sensor(depth="range", edge_dropout=0.5),
    performance=rw.settings.Performance(traversal="software"),
  )
  cams = [rw.CameraSpec(fovy=55.0), rw.CameraSpec(fovy=55.0)]
  with rw.Renderer(scene, nworld=2, cameras=cams, resolution=(32, 24), settings=cfg) as r:
    p0 = look_at_pose((0.0, -2.0, 1.0), (0.0, 0.2, 0.4))
    p1 = look_at_pose((1.2, -1.8, 1.1), (0.0, 0.2, 0.4))
    poses = np.stack([np.stack([p0, p1]), np.stack([p0, p1])], axis=0)
    r.camera_pose.assign(poses)
    r.render(seed=7)
    wp.synchronize()
    assert r.outputs.depth is not None
    d = r.outputs.depth.numpy()
    assert d.shape == (2, 2, 24, 32)
    assert np.isfinite(d).all()


@pytest.mark.parametrize(
  ("sensor_cfg", "outs"),
  [
    (rw.settings.Sensor(noise=True), Outputs.of("rgb")),
    (rw.settings.Sensor(vignette=(-0.5, 0.0, 0.0)), Outputs.of("rgb")),
    (rw.settings.Sensor(motion_blur=0.5), Outputs.of("rgb", "motion")),
    (rw.settings.Sensor(rolling_shutter=0.3), Outputs.of("rgb", "motion")),
    (rw.settings.Sensor(noise=True, motion_blur=0.4), Outputs.of("rgb", "motion")),
  ],
)
def test_taa_plus_sensor_with_vec2h_motion(sensor_cfg: rw.settings.Sensor, outs: Outputs) -> None:
  """TAA (internal `vec2h` motion when user omits `outputs.motion`, `vec2f` when requested) + any
  Sensor pixel/motion effect renders cleanly without dtype mismatch crashes."""
  gpu = _simple_scene()
  cfg = (
    rw.RenderSettings()
    .replace(rw.BALANCED)
    .replace(
      {
        "outputs": outs,
        "aa.mode": "taa",
        "sensor": sensor_cfg,
        "performance.traversal": "software",
        "gi.enabled": False,
      }
    )
  )
  with rw.Renderer(gpu, nworld=1, cameras=["cam0"], resolution=(16, 16), settings=cfg) as r:
    assert r._buffers.motion is not None
    if outs.motion is None:
      assert wp.types.types_equal(r._buffers.motion.dtype, wp.vec2h)
    out1 = r.render()
    out2 = r.render()
    assert out1.rgb is not None and out2.rgb is not None
    arr = out2.rgb.numpy()
    assert arr.shape[:4] == (1, 1, 16, 16)
    assert arr.shape[4] in (3, 4)


def test_sensor_motion_blur_accepts_vec2h_motion_directly() -> None:
  """`Sensor.run` with `reads_motion=True` (`motion_blur > 0`) handles FP16 `wp.vec2h` motion
  buffers directly without dtype errors."""
  gpu = _simple_scene()
  cfg = (
    rw.RenderSettings()
    .replace(rw.BALANCED)
    .replace(
      {
        "outputs": Outputs.of("rgb"),
        "aa.mode": "taa",
        "performance.traversal": "software",
        "gi.enabled": False,
      }
    )
  )
  with rw.Renderer(gpu, nworld=1, cameras=["cam0"], resolution=(16, 16), settings=cfg) as r:
    r.render()
    motion_h = r._buffers.motion
    assert motion_h is not None and wp.types.types_equal(motion_h.dtype, wp.vec2h)
    sn = sensor_effects.Sensor(CPU, nworld=1, sizes=[(16, 16)])
    mb_cfg = (
      rw.RenderSettings()
      .replace(rw.BALANCED)
      .replace({"outputs": Outputs.of("rgb", "motion"), "sensor": rw.settings.Sensor(motion_blur=0.5)})
    )
    sn.configure(mb_cfg, per_world=False)
    ctx = r.context(full_res=True)
    frame = r._frame(None)
    sn.run(
      r._buffers.struct(ctx.output_tables()),
      ctx.camera_struct(frame),
      seed=wp.zeros(1, dtype=wp.int32, device=CPU),
      motion=motion_h,
      world={name: r._per_world.renderer_field(name) for name in sensor_effects.PER_WORLD_FIELDS},
      skip=r._tables.world_skip,
    )


def test_sensor_reads_motion_requires_motion_buffer() -> None:
  """`Sensor.run(..., motion=None)` raises `ValueError` when motion effects are enabled."""
  sn = sensor_effects.Sensor(CPU, nworld=1, sizes=[(8, 8)])
  cfg = rw.RenderSettings().replace(rw.BALANCED).replace({"sensor": rw.settings.Sensor(motion_blur=0.5)})
  sn.configure(cfg, per_world=False)
  assert sn.reads_motion is True
  with pytest.raises(ValueError, match="motion buffer"):
    sn.run(
      OutputArrays(),
      cast("sensor_effects.Cameras", None),
      seed=wp.zeros(1, dtype=wp.int32, device=CPU),
      motion=None,
      world={},
      skip=wp.zeros(1, dtype=bool, device=CPU),
    )


def test_decals_batched_ncam2_no_intrinsics_warp_debug() -> None:
  """`DecalPass.apply` with two cameras, `cam_intrinsics=None`, `conservative_flags=0`
  must pass under `wp.config.mode='debug'`."""
  code = r"""
import numpy as np
import warp as wp
wp.config.mode = "debug"
wp.init()
from raywarp.core.kernels.abi.structs import WANT_RGB, Lens
from raywarp.core.post.decals import Decal, DecalPass

dev = wp.get_device("cpu")
nworld, ncam, w, h = 2, 2, 16, 16
dp = DecalPass(dev, nworld * ncam, w, h)
d = Decal()
d.center = wp.vec3(0.0, 0.0, 0.0)
d.axis_x = wp.vec3(0.5, 0.0, 0.0)
d.axis_y = wp.vec3(0.0, 0.5, 0.0)
d.axis_z = wp.vec3(0.0, 0.0, 0.5)
d.color = wp.vec4(1.0, 0.0, 0.0, 1.0)
d.roughness = -1.0
decals = wp.array([d], dtype=Decal, device=dev).reshape((1, 1))
cam_pos = wp.array([[[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]]], dtype=wp.vec3, device=dev)
cam_rot = wp.array([[np.eye(3, dtype=np.float32), np.eye(3, dtype=np.float32)]], dtype=wp.mat33, device=dev)
cam_fovy = wp.array([[45.0, 45.0]], dtype=float, device=dev)
lenses = []
for ci in range(ncam):
  ln = Lens()
  ln.adr = ci * w * h
  ln.wants = WANT_RGB
  lenses.append(ln)
lens_arr = wp.array(lenses, dtype=Lens, device=dev)
sensor_sizes = wp.zeros(ncam, dtype=wp.vec2, device=dev)
conservative = wp.zeros(ncam, dtype=int, device=dev)
pos = wp.zeros((nworld, ncam * w * h), dtype=wp.vec3, device=dev)
nrm = wp.full((nworld, ncam * w * h), wp.vec3(0.0, 0.0, 1.0), dtype=wp.vec3, device=dev)
col = wp.zeros((nworld, ncam * w * h), dtype=wp.vec3, device=dev)
dp.apply(
  decals,
  cam_pos=cam_pos,
  cam_rot=cam_rot,
  cam_fovy_deg=cam_fovy,
  lens=lens_arr,
  sensor_sizes=sensor_sizes,
  conservative_flags=conservative,
  cam=-ncam,
  position=pos,
  normal=nrm,
  color_buf=col,
  cam_intrinsics=None,
)
assert float(col.numpy().max()) > 0.5
print("DECAL_DEBUG_OK")
"""
  res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
  assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
  assert "DECAL_DEBUG_OK" in res.stdout


def test_decals_empty_and_bounds_validation() -> None:
  """Empty 0-row decals, 0-element `world_skip` and oversized `worlds` do not trap
  on `% 0` or write OOB."""
  pos = wp.zeros((2, 8, 8), dtype=wp.vec3, device=CPU)
  nrm = wp.zeros((2, 8, 8), dtype=wp.vec3, device=CPU)
  col = wp.zeros((2, 8, 8), dtype=wp.vec3, device=CPU)
  cam_pos = wp.zeros((1,), dtype=wp.vec3, device=CPU)
  cam_rot = wp.array([np.eye(3, dtype=np.float32)], dtype=wp.mat33, device=CPU)
  cam_fovy = wp.array([45.0], dtype=float, device=CPU)

  # 0-row decals: early-return no-op (never `% 0`).
  empty_decals = wp.zeros((0, 1), dtype=Decal, device=CPU)
  apply_decals(empty_decals, cam_pos=cam_pos, cam_rot=cam_rot, cam_fovy_deg=cam_fovy, position=pos, normal=nrm, color_buf=col)

  # 0-element world_skip: safely treated as disabled (never `% 0`).
  d = Decal()
  d.color = wp.vec4(1.0, 0.0, 0.0, 1.0)
  one_decal = wp.array([d], dtype=Decal, device=CPU).reshape((1, 1))
  apply_decals(
    one_decal,
    cam_pos=cam_pos,
    cam_rot=cam_rot,
    cam_fovy_deg=cam_fovy,
    position=pos,
    normal=nrm,
    color_buf=col,
    world_skip=wp.zeros(0, dtype=wp.bool, device=CPU),
  )

  # Invalid nunit > self.nworld raises ValueError.
  with pytest.raises(ValueError, match="out of range"):
    apply_decals(
      one_decal,
      cam_pos=cam_pos,
      cam_rot=cam_rot,
      cam_fovy_deg=cam_fovy,
      position=pos,
      normal=nrm,
      color_buf=col,
      worlds=wp.zeros(4, dtype=int, device=CPU),
    )
