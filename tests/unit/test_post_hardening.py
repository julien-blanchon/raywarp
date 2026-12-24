"""Targeted regression tests for post-processing hardening (TAA, AutoExposure,
Bloom, Lens, Sensor, ISP, Temporal)."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.kernels.abi.output_layout import (
  OUT_DEPTH,
  OUT_FLOW_STATUS,
  OUT_HDR,
  OUT_MISS_FAR,
  FlowStatus,
)
from raywarp.core.kernels.abi.structs import (
  WANT_DEPTH,
  WANT_RGB,
  Cameras,
  EnvironmentArrays,
  Lens,
  OutputArrays,
  OutputTable,
)
from raywarp.core.post.aa import taa as taa_lib
from raywarp.core.post.display import bloom as bloom_lib
from raywarp.core.post.display import deferred
from raywarp.core.post.display import lens as lens_lib
from raywarp.core.post.exposure import auto as exposure_lib
from raywarp.core.post.exposure import source as exposure_source
from raywarp.core.post.sensor import effects as sensor_effects
from raywarp.core.post.sensor import isp as sensor_isp
from raywarp.core.post.sensor.inputs import SensorParams
from raywarp.core.post.temporal import state as temporal_state
from raywarp.core.trace.rays import camera as cam_rays


def _ptr(arr: wp.array) -> wp.uint64:
  return wp.uint64(arr.ptr or 0)


def _make_lens(adr: int = 0, wants: int = WANT_RGB | WANT_DEPTH, zfar: float = 100.0) -> Lens:
  l = Lens()
  l.projection = 0
  l.sensorsize = wp.vec2(0.0, 0.0)
  l.znear = 0.01
  l.zfar = zfar
  l.exposure = 1.0
  l.adr = adr
  l.wants = wants
  l.scale = 1
  l.aperture_radius = 0.0
  l.focus_distance = 1.0
  l.rolling_shutter = 0.0
  return l


# ---------------------------------------------------------------------------
# 2. TAA: Catmull-Rom 12-texel accuracy, +Inf sanitization, sky depth, WANT_RGB & active worlds
# ---------------------------------------------------------------------------


@wp.kernel
def _eval_catmull_rom(
  history: wp.array3d[wp.uint32],
  width: int,
  height: int,
  pts: wp.array1d[wp.vec2],
  exp_s: float,
  out: wp.array1d[wp.vec3],
):
  i = wp.tid()
  out[i] = taa_lib._sample_catmull_rom_5tap(history, 0, 0, 0, width, height, pts[i], exp_s)


@wp.kernel
def _pack_unpack_hist(
  src: wp.array1d[wp.vec3],
  packed: wp.array3d[wp.uint32],
  unpacked: wp.array1d[wp.vec3],
):
  i = wp.tid()
  p = taa_lib._pack_hdr(src[i])
  packed[0, 0, i] = p
  unpacked[i] = taa_lib._unpack_hdr(p)


def _ref_catmull_rom_5tap_np(img: np.ndarray, px: float, py: float) -> np.ndarray:
  h, w = img.shape[:2]

  def bilinear(u: float, v: float) -> np.ndarray:
    fx = max(0.0, min(u - 0.5, float(w - 1)))
    fy = max(0.0, min(v - 0.5, float(h - 1)))
    x0 = int(np.floor(fx))
    y0 = int(np.floor(fy))
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    tx, ty = fx - x0, fy - y0
    top = img[y0, x0] * (1.0 - tx) + img[y0, x1] * tx
    bot = img[y1, x0] * (1.0 - tx) + img[y1, x1] * tx
    return top * (1.0 - ty) + bot * ty

  sx, sy = px - 0.5, py - 0.5
  bx, by = np.floor(sx), np.floor(sy)
  fx, fy = sx - bx, sy - by
  wx = [
    fx * (-0.5 + fx * (1.0 - 0.5 * fx)),
    1.0 + fx * fx * (-2.5 + 1.5 * fx),
    fx * (0.5 + fx * (2.0 - 1.5 * fx)),
    fx * fx * (-0.5 + 0.5 * fx),
  ]
  wy = [
    fy * (-0.5 + fy * (1.0 - 0.5 * fy)),
    1.0 + fy * fy * (-2.5 + 1.5 * fy),
    fy * (0.5 + fy * (2.0 - 1.5 * fy)),
    fy * fy * (-0.5 + 0.5 * fy),
  ]
  wx12, wy12 = wx[1] + wx[2], wy[1] + wy[2]
  tc1_x, tc1_y = bx + 0.5, by + 0.5
  tc12_x, tc12_y = tc1_x + wx[2] / max(wx12, 1e-6), tc1_y + wy[2] / max(wy12, 1e-6)
  w_top, w_left, w_mid, w_right, w_bot = wx12 * wy[0], wx[0] * wy12, wx12 * wy12, wx[3] * wy12, wx12 * wy[3]
  acc = (
    bilinear(tc12_x, tc1_y - 1.0) * w_top
    + bilinear(tc1_x - 1.0, tc12_y) * w_left
    + bilinear(tc12_x, tc12_y) * w_mid
    + bilinear(tc1_x + 2.0, tc12_y) * w_right
    + bilinear(tc12_x, tc1_y + 2.0) * w_bot
  )
  res = acc / max(w_top + w_left + w_mid + w_right + w_bot, 1e-6)
  ix1, ix2 = max(0, min(int(bx), w - 1)), max(0, min(int(bx) + 1, w - 1))
  iy1, iy2 = max(0, min(int(by), h - 1)), max(0, min(int(by) + 1, h - 1))
  c4 = np.stack([img[iy1, ix1], img[iy1, ix2], img[iy2, ix1], img[iy2, ix2]])
  return np.clip(res, c4.min(axis=0), c4.max(axis=0))


def test_taa_catmull_rom_12texel_matches_reference() -> None:
  rng = np.random.default_rng(7)
  w, h = 10, 8
  exp_s = 1.5
  img_lin = rng.uniform(0.1, 5.0, size=(h, w, 3)).astype(np.float32)
  src_wp = wp.array(img_lin.reshape(w * h, 3), dtype=wp.vec3, device="cpu")
  hist = wp.zeros((1, 1, w * h), dtype=wp.uint32, device="cpu")
  unpacked_wp = wp.zeros(w * h, dtype=wp.vec3, device="cpu")
  wp.launch(_pack_unpack_hist, dim=w * h, inputs=[src_wp], outputs=[hist, unpacked_wp], device="cpu")
  img_unpacked = unpacked_wp.numpy().reshape(h, w, 3) * exp_s
  lum = 0.2126 * img_unpacked[..., 0] + 0.7152 * img_unpacked[..., 1] + 0.0722 * img_unpacked[..., 2]
  scale = np.where(lum > 1e-4, np.log(1.0 + lum) / np.maximum(lum, 1e-4), 1.0 - 0.5 * lum + (1.0 / 3.0) * lum * lum)
  img_tm = img_unpacked * scale[..., None]
  coords = [
    (0.1, 0.2),
    (0.5, 0.5),
    (1.25, 2.75),
    (4.8, 3.3),
    (w - 0.2, h - 0.3),
    (w - 1.1, 0.4),
    (0.0, h - 0.1),
  ]
  pts = wp.array([wp.vec2(px, py) for px, py in coords], dtype=wp.vec2, device="cpu")
  out = wp.zeros(len(coords), dtype=wp.vec3, device="cpu")
  wp.launch(_eval_catmull_rom, dim=len(coords), inputs=[hist, w, h, pts, exp_s], outputs=[out], device="cpu")
  got = out.numpy()
  expected = np.stack([_ref_catmull_rom_5tap_np(img_tm, px, py) for px, py in coords])
  np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


def test_taa_sanitizes_inf_ignores_sky_depth_and_respects_active_and_wants() -> None:
  dev = wp.get_device("cpu")
  nworld, w, h = 2, 6, 6
  npix = w * h
  # Two cameras: cam 0 wants RGB, cam 1 has WANT_RGB == 0 (depth-only).
  total = 2 * npix
  hdr = wp.full((nworld, total), wp.vec3(1.0, 1.0, 1.0), dtype=wp.vec3, device=dev)
  depth = wp.full((nworld, total), 50.0, dtype=wp.float32, device=dev)  # == zfar (sky miss)
  flow_status = wp.full((nworld, total), int(FlowStatus.VALID), dtype=wp.uint8, device=dev)
  world_skip = wp.zeros(nworld, dtype=bool, device=dev)

  tbl = OutputTable()
  tbl.wants = WANT_RGB | WANT_DEPTH
  tbl.world_skip = world_skip
  tbl.hdr = _ptr(hdr)
  tbl.depth = _ptr(depth)
  tbl.flow_status = _ptr(flow_status)
  out = OutputArrays()
  out.table = tbl
  out.rows = nworld
  out.row = total
  out.bits = OUT_HDR | OUT_DEPTH | OUT_FLOW_STATUS | OUT_MISS_FAR
  out.half = 0

  tmp = temporal_state.Temporal()
  tmp.frame = wp.zeros(nworld, dtype=int, device=dev)
  tmp.count = wp.zeros((nworld, 2), dtype=int, device=dev)
  tmp.motion = wp.zeros((nworld, total), dtype=wp.vec2, device=dev)
  tmp.reset_history = wp.zeros(nworld, dtype=wp.uint8, device=dev)
  tmp.new_light = wp.zeros(nworld, dtype=bool, device=dev)
  tmp.jitter = wp.zeros(nworld, dtype=wp.vec2, device=dev)
  tmp.flags = temporal_state.TEMPORAL_TAA

  exposure = wp.ones(nworld, dtype=float, device=dev)
  lens = wp.array(
    [_make_lens(0, WANT_RGB | WANT_DEPTH, zfar=50.0), _make_lens(npix, WANT_DEPTH, zfar=50.0)], dtype=Lens, device=dev
  )
  taa = taa_lib.Taa(dev, nworld, [(w, h), (w, h)], [(w, h), (w, h)])

  # Put sentinel on cam 1 (WANT_RGB == 0) and NaN/+Inf on cam 0 world 0.
  hdr_np = np.ones((nworld, total, 3), dtype=np.float32)
  hdr_np[0, 3] = [np.inf, np.nan, -np.inf]
  hdr_np[:, npix:] = 7.5  # sentinel on cam 1
  hdr.assign(hdr_np)

  # Frame 0: warm up both worlds.
  taa.run(out, tmp, exposure, lens, lens)
  taa.write_hdr(out, hdr, tmp, lens, wp.zeros(0, dtype=int, device=dev))
  assert np.isfinite(hdr.numpy()[:, :npix]).all()
  assert np.isfinite(taa.history.numpy()[:, 0, :npix]).all()
  # Cam 1 (WANT_RGB == 0) must stay untouched.
  np.testing.assert_array_equal(hdr.numpy()[:, npix:], 7.5)

  # Frame 1: run only world 0 via `worlds=[0]`, put distinct motion on sky neighbors vs center.
  hdr_w1_before = hdr.numpy()[1].copy()
  tmp.frame.fill_(1)
  tmp.count.fill_(1)
  hdr_np = hdr.numpy().copy()
  # The same light (a change restarts the average), so 2 frames averaged mean the motion was right.
  hdr_np[0, 0:npix] = 1.0
  hdr_np[0, 14] = [np.inf, 1.0, np.nan]
  hdr_np[1, 0:npix] = 99.0  # skipped world 1 must remain 99.0 in out.hdr
  hdr.assign(hdr_np)
  hdr_w1_before = hdr.numpy()[1].copy()

  # Neighbor pixel (2, 2) has depth == zfar (50.0) and bogus huge motion, center (3, 3) has
  # depth == zfar and motion (0, 0). Since zfar is ignored, center keeps its own motion (0, 0).
  mot_np = np.zeros((nworld, total, 2), dtype=np.float32)
  mot_np[0, 2 * w + 2] = [100.0, 100.0]
  tmp.motion.assign(mot_np)

  active_worlds = wp.array([0], dtype=wp.int32, device=dev)
  taa.run(out, tmp, exposure, lens, lens, worlds=active_worlds)
  taa.write_hdr(out, hdr, tmp, lens, active_worlds)
  res = hdr.numpy()
  assert np.isfinite(res[0, :npix]).all()
  # Center pixel (3, 3) accumulated history (2 frames), proving sky neighbor's OOB motion
  # was ignored.
  assert int(taa.record.numpy()[0, 1, 3 * w + 3]) & 31 == 2
  # Skipped world 1 was untouched by `worlds=[0]`.
  np.testing.assert_array_equal(res[1], hdr_w1_before)


# ---------------------------------------------------------------------------
# 3. Auto-exposure: +Inf finite guard, fetch_raw precision, locked early-exit
# ---------------------------------------------------------------------------


def test_auto_exposure_inf_guard_fetch_raw_and_locked_skip() -> None:
  dev = wp.get_device("cpu")
  nworld, w, h = 1, 16, 16
  hdr = wp.full((nworld, w * h), wp.vec3(1.0, 1.0, 1.0), dtype=wp.vec3, device=dev)
  hdr_np = hdr.numpy()
  hdr_np[0, :4] = [np.inf, np.inf, np.inf]
  hdr_np[0, 4:8] = [np.nan, -np.inf, 0.0]
  hdr.assign(hdr_np)

  # Tiny manual exposure (1e-30) would underflow fetch * (1 / manual); fetch_raw reads radiance
  # directly.
  src = exposure_source.Source()
  src.kind = exposure_source.HDR
  src.hdr = hdr
  src.hdr16 = wp.zeros((1, 1), dtype=wp.vec3h, device=dev)
  src.exposure = wp.array([1.0e-30], dtype=float, device=dev)
  src.lens = wp.array([_make_lens(0)], dtype=Lens, device=dev)
  src.worlds = wp.zeros(0, dtype=int, device=dev)

  ae = exposure_lib.AutoExposure(dev, nworld, 1)
  ae.configure(rw.settings.Exposure(mode="auto", adaptation="locked"))
  ae.run(src, [(w, h)], nworld)
  ev0 = float(ae.ev.numpy()[0, 0])
  assert np.isfinite(ev0)
  # Scene luminance 1.0 -> EV100 = log2(1.0 * 100 / 12.5) = 3.0 (bin center 3.0625);
  # default key 0.18 shifts by -log2(0.18 / 0.125) = -0.526 -> expected EV ~ 2.536.
  expected_ev = 3.0 - float(np.log2(rw.settings.Exposure().key / 0.125))
  assert abs(ev0 - expected_ev) < 0.2, f"expected EV ~{expected_ev:.3f}, got {ev0}"
  assert int(ae.valid.numpy()[0, 0]) == 1

  # Now change image to 1000x brighter; locked view must skip metering and keep ev0.
  hdr.fill_(wp.vec3(1000.0, 1000.0, 1000.0))
  ae.run(src, [(w, h)], nworld)
  assert float(ae.ev.numpy()[0, 0]) == pytest.approx(ev0)
  assert int(ae.histogram.numpy().sum()) == 0


# ---------------------------------------------------------------------------
# 4. TAA-before-Bloom order
# ---------------------------------------------------------------------------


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
  lens = wp.array([_make_lens(0, WANT_RGB)], dtype=Lens, device=dev)
  exposure = wp.ones(1, dtype=float, device=dev)

  src = exposure_source.Source()
  src.kind = exposure_source.HDR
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

  def taa() -> exposure_source.Source:
    hdr.zero_()
    return src

  im2.run(src, env, out, None, traced=out, pre_display=taa)
  assert im2._bloom is not None
  assert float(im2._bloom[0].mips[0].numpy().max()) == 0.0


def test_bloom_extract_fast_path_and_want_rgb_skip() -> None:
  dev = wp.get_device("cpu")
  w, h = 8, 8
  hdr = wp.full((1, 2 * w * h), wp.vec3(10.0, 10.0, 10.0), dtype=wp.vec3, device=dev)
  lens = wp.array([_make_lens(0, WANT_RGB), _make_lens(w * h, WANT_DEPTH)], dtype=Lens, device=dev)
  src = exposure_source.Source()
  src.kind = exposure_source.HDR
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


# ---------------------------------------------------------------------------
# 5. Lens aberration clamp, Sensor configure/release, stereo/range bounds,
#    display shot_read_noise guard, _mirror_bayer limit<=2, temporal occluded
# ---------------------------------------------------------------------------


@wp.kernel
def _eval_channel_pos(aberrations: wp.array1d[float], out: wp.array1d[wp.mat22]):
  i = wp.tid()
  out[i] = lens_lib.channel_positions(10, 12, wp.vec2(8.0, 8.0), aberrations[i])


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
  cams.lens = wp.array([_make_lens(0, WANT_DEPTH)], dtype=Lens, device=dev)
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


@wp.kernel
def _eval_shot_read(vals: wp.array1d[float], out: wp.array1d[float]):
  i = wp.tid()
  v, _s = sensor_effects.shot_read_noise(vals[i], wp.vec2(4000.0, 3.0), -2.5, wp.uint32(123 + i))
  out[i] = v


def test_shot_read_noise_guards_non_finite() -> None:
  vals = wp.array([0.5, float("inf"), float("-inf"), float("nan")], dtype=float, device="cpu")
  out = wp.zeros(4, dtype=float, device="cpu")
  wp.launch(_eval_shot_read, dim=4, inputs=[vals], outputs=[out], device="cpu")
  arr = out.numpy()
  assert np.isfinite(arr).all()
  assert (arr >= 0.0).all() and (arr <= 1.0).all()


@wp.kernel
def _eval_mirror_bayer(coords: wp.array1d[int], limit: int, out: wp.array1d[int]):
  i = wp.tid()
  out[i] = sensor_isp._mirror_bayer(coords[i], limit)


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


@wp.kernel
def _eval_occluded(tmp: temporal_state.Temporal, lens: Lens, zexp: float, out: wp.array1d[int]):
  pix = cam_rays.Pixel()
  pix.camid = 1
  pix.width = 4
  pix.height = 4
  pix.px = 2
  pix.py = 2
  pix.lens = lens
  out[0] = int(temporal_state.occluded(tmp, pix, 0, 0, wp.vec2(0.0, 0.0), zexp))


def test_temporal_occluded_uses_lens_adr_for_heterogeneous_cameras() -> None:
  """Camera 1 (4x4) starts at `lens.adr = 64` (after an 8x8 camera 0), NOT `1 * 4 * 4 = 16`."""
  dev = wp.get_device("cpu")
  tmp = temporal_state.Temporal()
  # Total pixels = 64 (cam 0) + 16 (cam 1) = 80.
  gz_np = np.full((1, 2, 80), 10.0, dtype=np.float16)
  # Put an occluder at z=1.0 at cam 1's true address (64 + 2*4 + 2 = 74), leaving 16 + 10 at 10.0.
  gz_np[0, 0, 64:80] = 1.0
  tmp.gz = wp.array(gz_np, dtype=wp.float16, device=dev)

  lens = _make_lens(adr=64)
  out = wp.zeros(1, dtype=int, device=dev)
  # Point at zexp=5.0 is behind cam 1's previous depth (1.0) -> MUST be occluded (1)!
  # Old buggy code read offset 1*4*4 = 16 where depth was 10.0 and returned 0.
  wp.launch(_eval_occluded, dim=1, inputs=[tmp, lens, 5.0], outputs=[out], device=dev)
  assert int(out.numpy()[0]) == 1


def test_multicam_taa_uniform_batching(monkeypatch: pytest.MonkeyPatch) -> None:
  """Uniform multi-cam TAA batches `taa_resolve` + `taa_write_back` into 1 launch each with
  bit-exact parity."""
  dev = wp.get_device("cpu")
  # Uniform 4-cam TAA batching: 1 resolve + 1 write_back launch and bit-exact vs per-cam.
  ncam = 4
  w, h = 12, 8
  npix = w * h
  tot_t = ncam * npix
  rng = np.random.default_rng(77)
  hdr_init = rng.uniform(0.1, 2.0, size=(2, tot_t, 3)).astype(np.float32)

  def _make_taa_state():
    hdr = wp.array(hdr_init.copy(), dtype=wp.vec3, device=dev)
    depth = wp.full((2, tot_t), 3.0, dtype=wp.float32, device=dev)
    status = wp.zeros((2, tot_t), dtype=wp.uint8, device=dev)
    t_tbl = OutputTable()
    t_tbl.wants = WANT_RGB | WANT_DEPTH
    t_tbl.world_skip = wp.zeros(2, dtype=bool, device=dev)
    t_tbl.hdr = _ptr(hdr)
    t_tbl.depth = _ptr(depth)
    t_tbl.flow_status = _ptr(status)
    t_out = OutputArrays()
    t_out.table = t_tbl
    t_out.rows = 2
    t_out.row = tot_t
    t_out.bits = OUT_HDR | OUT_DEPTH
    tmp = temporal_state.Temporal()
    tmp.frame = wp.zeros(2, dtype=int, device=dev)
    tmp.count = wp.zeros((2, ncam), dtype=int, device=dev)
    tmp.reset_history = wp.ones(2, dtype=wp.uint8, device=dev)
    tmp.new_light = wp.zeros(2, dtype=bool, device=dev)
    tmp.motion = wp.zeros((2, tot_t), dtype=wp.vec2, device=dev)
    tmp.jitter = wp.zeros(2, dtype=wp.vec2, device=dev)
    lens_arr = wp.array([_make_lens(ci * npix, WANT_RGB | WANT_DEPTH) for ci in range(ncam)], dtype=Lens, device=dev)
    exp_arr = wp.ones(2, dtype=float, device=dev)
    taa = taa_lib.Taa(dev, 2, [(w, h)] * ncam, [(w, h)] * ncam)
    return t_out, tmp, exp_arr, lens_arr, hdr, taa, (depth, status, t_tbl.world_skip)

  out_b, tmp_b, exp_b, lens_b, hdr_b, taa_b, _keep_tb = _make_taa_state()
  out_r, tmp_r, exp_r, lens_r, hdr_r, taa_r, _keep_tr = _make_taa_state()

  # Run 2 frames (frame 0 reset, frame 1 temporal blend).
  orig_launch = wp.launch
  taa_launches: list[tuple[str, object]] = []

  def _rec_t(kernel, *args, dim=0, **kwargs):
    taa_launches.append((getattr(kernel, "key", str(kernel)), dim))
    return orig_launch(kernel, *args, dim=dim, **kwargs)

  for f_idx in range(2):
    tmp_b.frame.assign([f_idx, f_idx])
    tmp_r.frame.assign([f_idx, f_idx])
    tmp_b.reset_history.assign([1 if f_idx == 0 else 0, 1 if f_idx == 0 else 0])
    tmp_r.reset_history.assign([1 if f_idx == 0 else 0, 1 if f_idx == 0 else 0])
    tmp_b.count.assign(np.full((2, ncam), f_idx, dtype=np.int32))
    tmp_r.count.assign(np.full((2, ncam), f_idx, dtype=np.int32))
    taa_launches.clear()
    monkeypatch.setattr(wp, "launch", _rec_t)
    taa_b.run(out_b, tmp_b, exp_b, lens_b, lens_b)
    taa_b.write_hdr(out_b, hdr_b, tmp_b, lens_b, taa_b._no_worlds)
    monkeypatch.setattr(wp, "launch", orig_launch)
    assert len(taa_launches) == 2
    assert taa_launches[0][1] == (2 * ncam, npix)
    assert taa_launches[1][1] == (2 * ncam, npix)
    size = wp.vec2i(w, h)
    for ci in range(ncam):
      wp.launch(
        taa_lib.taa_resolve,
        dim=(2, npix),
        inputs=[out_r, tmp_r, exp_r, taa_r._ones, lens_r, lens_r, ci, size, size, taa_r._no_worlds],
        outputs=[taa_r.history, taa_r.record, taa_r.left],
        device=dev,
      )
      wp.launch(
        taa_lib.taa_write_back,
        dim=(2, npix),
        inputs=[tmp_r, taa_r.history, lens_r, ci, taa_r._no_worlds, out_r],
        outputs=[hdr_r, taa_r._no_hdr16],
        device=dev,
      )
    np.testing.assert_array_equal(hdr_b.numpy(), hdr_r.numpy())
