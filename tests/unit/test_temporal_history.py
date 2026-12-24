"""Temporal anti-aliasing: history filtering, disocclusion, camera cuts and resets."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pytest
import warp as wp
from conftest import NO_GI
from fixtures.poses import add_box, at, look_at, look_at_pose, make_lens, rgb8

import raywarp as rw
from raywarp.core.kernels.abi.output_layout import OUT_DEPTH, OUT_FLOW_STATUS, OUT_HDR, OUT_MISS_FAR, FlowStatus
from raywarp.core.kernels.abi.structs import WANT_DEPTH, WANT_RGB, Lens, OutputArrays, OutputTable
from raywarp.core.post.aa import taa as taa_lib
from raywarp.core.post.temporal import state as temporal_state
from raywarp.core.trace.rays import camera as camera_lib
from raywarp.scene import Light
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.model.lights import EnvironmentLight, LightKind
from raywarp.scene.model.material import Material
from raywarp.scene.model.scene import Camera
from raywarp.scene.model.types import InstanceKind, Slot, TextureId, TextureRef
from raywarp.settings import AntiAliasing as AA
from raywarp.settings import Outputs, RenderSettings, Sensor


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


def _ptr(arr: wp.array) -> wp.uint64:
  return wp.uint64(arr.ptr or 0)


@wp.kernel
def _eval_occluded(tmp: temporal_state.Temporal, lens: Lens, zexp: float, out: wp.array1d[int]):
  pix = camera_lib.Pixel()
  pix.camid = 1
  pix.width = 4
  pix.height = 4
  pix.px = 2
  pix.py = 2
  pix.lens = lens
  out[0] = int(temporal_state.occluded(tmp, pix, 0, 0, wp.vec2(0.0, 0.0), zexp))


def _test_scene(*, ncam: int = 1, glass: bool = False, textured: bool = True) -> rw.Scene:
  b = SceneBuilder()
  tex_id: TextureId | None = None
  if textured:
    yy, xx = np.mgrid[0:32, 0:32]
    chk = ((xx // 4) + (yy // 4)) % 2 == 0
    img = np.zeros((32, 32, 4), dtype=np.uint8)
    img[..., 0] = np.where(chk, 210, 60)
    img[..., 1] = np.where(chk, 165, 115)
    img[..., 2] = np.where(chk, 85, 200)
    img[..., 3] = 255
    tex_id = b.add_texture(img, colorspace=ColorSpace.SRGB_REC709)

  m_floor = Material(base_color=(0.55, 0.52, 0.48), specular_roughness=0.65)
  if tex_id is not None:
    m_floor = m_floor.with_texture(Slot.BASE_COLOR, TextureRef(tex_id))
  mid_floor = b.add_material(m_floor)
  mid_metal = b.add_material(Material(base_color=(0.85, 0.78, 0.58), base_metalness=0.9, specular_roughness=0.12))
  m_box = Material(base_color=(0.82, 0.28, 0.20), specular_roughness=0.35)
  if glass:
    m_box = Material(
      base_color=(0.95, 0.98, 1.0),
      specular_roughness=0.05,
      transmission_weight=1.0,
      specular_ior=1.5,
    )
    if tex_id is not None:
      m_box = m_box.with_texture(Slot.BASE_COLOR, TextureRef(tex_id))
  mid_box = b.add_material(m_box)

  b.add_instance(InstanceKind.PLANE, xform=at((0.0, 0.0, 0.0)), size=(4.0, 4.0, 0.1), material=mid_floor)
  b.add_instance(InstanceKind.SPHERE, xform=at((-0.4, 0.0, 0.35)), size=(0.35, 0.35, 0.35), material=mid_metal)
  b.add_instance(InstanceKind.BOX, xform=at((0.4, 0.1, 0.32)), size=(0.3, 0.3, 0.3), material=mid_box)
  b.add_light(
    Light.sphere(
      position=(1.6, -1.8, 2.5),
      radius=0.3,
      intensity=18.0,
      color=(1.0, 0.95, 0.9),
    )
  )
  b.add_light(
    Light.sphere(
      position=(-1.8, 1.4, 2.0),
      radius=0.25,
      intensity=8.0,
      color=(0.75, 0.85, 1.0),
    )
  )
  for c in range(ncam):
    angle = -0.35 + 0.35 * c
    eye = (2.2 * math.sin(angle), -2.4 * math.cos(angle), 1.3 + 0.15 * c)
    b.add_camera(f"cam{c}", Camera(xform=look_at(eye, (0.0, 0.0, 0.35)), focal_length=24.0))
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


def _box_scene(
  *,
  z_box: float = -3.0,
  half_size: float = 0.6,
  with_light: bool = True,
  alpha: float = 1.0,
  n_boxes: int = 1,
) -> rw.Scene:
  """Minimal fast CPU test scene with 1 or 2 boxes facing a camera at the origin."""
  b = SceneBuilder()
  for i in range(n_boxes):
    color = (0.85, 0.2, 0.2) if i == 0 else (0.2, 0.85, 0.2)
    mat = b.add_material(
      Material(
        base_color=color,
        specular_roughness=0.5,
        geometry_opacity=alpha if i == 0 else 1.0,
      )
    )
    xf = np.eye(4, dtype=np.float32)
    xf[0, 3] = 0.0 if i == 0 else 1.8
    xf[2, 3] = z_box
    b.add_instance("box", material=mat, xform=xf, size=(half_size, half_size, half_size), path=f"/box_{i}")
  if with_light:
    lx = np.eye(4, dtype=np.float32)[:3]
    lx[2, 3] = 2.0
    b.add_light(Light(kind=LightKind.SPHERE, intensity=60.0, radius=0.2, xform=lx, path="/light"))
  return b.build()


def _identity_cam(nworld: int = 1, ncam: int = 1, pos: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
  arr = np.zeros((nworld, ncam, 7), dtype=np.float32)
  arr[..., :3] = pos
  arr[..., 6] = 1.0
  return arr


def _render_cpu(scene: rw.Scene, settings: rw.RenderSettings, *, res: tuple[int, int] = (48, 36)) -> rw.RenderOutputs:
  """The outputs of one frame of `scene` on the CPU."""
  cfg = settings.replace(**{"performance.traversal": "software"})
  with rw.Renderer(rw.upload(scene, device="cpu"), nworld=1, resolution=res, settings=cfg) as r:
    return r.render()


@wp.kernel
def _eval_taa_occluded_grid(
  tmp: temporal_state.Temporal,
  lens: Lens,
  width: int,
  height: int,
  cur_z: wp.array2d[float],
  out_occ: wp.array2d[int],
):
  """Evaluates `temporal_state.occluded` for each pixel with `mv=(0, 0)` under TAA jitter."""
  y, x = wp.tid()
  pix = camera_lib.Pixel()
  pix.camid = 0
  pix.width = width
  pix.height = height
  pix.px = x
  pix.py = y
  pix.lens = lens
  pix.jitter = tmp.jitter[0]
  out_occ[y, x] = int(temporal_state.occluded(tmp, pix, 0, 0, wp.vec2(0.0, 0.0), cur_z[y, x]))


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
    [make_lens(0, WANT_RGB | WANT_DEPTH, zfar=50.0), make_lens(npix, WANT_DEPTH, zfar=50.0)], dtype=Lens, device=dev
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


def test_temporal_occluded_uses_lens_adr_for_heterogeneous_cameras() -> None:
  """Camera 1 (4x4) starts at `lens.adr = 64` (after an 8x8 camera 0), NOT `1 * 4 * 4 = 16`."""
  dev = wp.get_device("cpu")
  tmp = temporal_state.Temporal()
  # Total pixels = 64 (cam 0) + 16 (cam 1) = 80.
  gz_np = np.full((1, 2, 80), 10.0, dtype=np.float16)
  # Put an occluder at z=1.0 at cam 1's true address (64 + 2*4 + 2 = 74), leaving 16 + 10 at 10.0.
  gz_np[0, 0, 64:80] = 1.0
  tmp.gz = wp.array(gz_np, dtype=wp.float16, device=dev)

  lens = make_lens(adr=64)
  out = wp.zeros(1, dtype=int, device=dev)
  # Point at zexp=5.0 is behind cam 1's previous depth (1.0) -> MUST be occluded (1)!
  # Old buggy code read offset 1*4*4 = 16 where depth was 10.0 and returned 0.
  wp.launch(_eval_occluded, dim=1, inputs=[tmp, lens, 5.0], outputs=[out], device=dev)
  assert int(out.numpy()[0]) == 1


def test_multicam_taa_equals_one_camera_at_a_time() -> None:
  """TAA over four cameras of one size gives the bits of four launches, one camera each."""
  dev = wp.get_device("cpu")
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
    lens_arr = wp.array([make_lens(ci * npix, WANT_RGB | WANT_DEPTH) for ci in range(ncam)], dtype=Lens, device=dev)
    exp_arr = wp.ones(2, dtype=float, device=dev)
    taa = taa_lib.Taa(dev, 2, [(w, h)] * ncam, [(w, h)] * ncam)
    return t_out, tmp, exp_arr, lens_arr, hdr, taa, (depth, status, t_tbl.world_skip)

  out_b, tmp_b, exp_b, lens_b, hdr_b, taa_b, _keep_tb = _make_taa_state()
  out_r, tmp_r, exp_r, lens_r, hdr_r, taa_r, _keep_tr = _make_taa_state()

  # Run 2 frames (frame 0 reset, frame 1 temporal blend).
  for f_idx in range(2):
    tmp_b.frame.assign([f_idx, f_idx])
    tmp_r.frame.assign([f_idx, f_idx])
    tmp_b.reset_history.assign([1 if f_idx == 0 else 0, 1 if f_idx == 0 else 0])
    tmp_r.reset_history.assign([1 if f_idx == 0 else 0, 1 if f_idx == 0 else 0])
    tmp_b.count.assign(np.full((2, ncam), f_idx, dtype=np.int32))
    tmp_r.count.assign(np.full((2, ncam), f_idx, dtype=np.int32))
    taa_b.run(out_b, tmp_b, exp_b, lens_b, lens_b)
    taa_b.write_hdr(out_b, hdr_b, tmp_b, lens_b, taa_b._no_worlds)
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


def test_taa_sqrt_fp16_dynamic_range_and_no_ringing_halo() -> None:
  """Sqrt-FP16 TAA history preserves both 200,000 nits and 1e-7 nits, and Karis-compressed
  Catmull-Rom eliminates negative-lobe dark ringing halos next to bright highlights."""
  dev = wp.get_device("cpu")
  w, h = 12, 12
  npix = w * h
  taa = taa_lib.Taa(dev, 1, [(w, h)], [(w, h)])

  hdr_grid = np.full((1, h, w, 3), 0.5, dtype=np.float32)
  hdr_grid[0, 0:4, 0:4] = 200000.0  # > 65504 FP16 max
  hdr_grid[0, 8:12, 8:12] = 1.0e-7  # < FP16 min normal (6.1e-5)
  hdr_init = hdr_grid.reshape(1, npix, 3)

  hdr = wp.array(hdr_init, dtype=wp.vec3, device=dev)
  depth = wp.full((1, npix), 2.0, dtype=wp.float32, device=dev)
  status = wp.full((1, npix), wp.uint8(int(FlowStatus.VALID)), dtype=wp.uint8, device=dev)
  skip = wp.zeros(1, dtype=bool, device=dev)

  tbl = OutputTable()
  tbl.wants = WANT_RGB
  tbl.world_skip = skip
  tbl.hdr = wp.uint64(hdr.ptr or 0)
  tbl.depth = wp.uint64(depth.ptr or 0)
  tbl.flow_status = wp.uint64(status.ptr or 0)
  out = OutputArrays()
  out.table = tbl
  out.rows = 1
  out.row = npix
  out.bits = OUT_HDR | OUT_DEPTH
  out.half = 0

  tmp = temporal_state.Temporal()
  tmp.frame = wp.zeros(1, dtype=int, device=dev)
  tmp.count = wp.zeros((1, 1), dtype=int, device=dev)
  tmp.motion = wp.zeros((1, npix), dtype=wp.vec2, device=dev)
  tmp.reset_history = wp.zeros(1, dtype=wp.uint8, device=dev)
  tmp.new_light = wp.zeros(1, dtype=bool, device=dev)
  tmp.jitter = wp.zeros(1, dtype=wp.vec2, device=dev)
  tmp.flags = temporal_state.TEMPORAL_TAA
  lenses = wp.array([make_lens(0, WANT_RGB)], dtype=Lens, device=dev)
  exp = wp.ones(1, dtype=float, device=dev)

  for f in range(4):
    hdr.assign(hdr_init)
    tmp.frame.fill_(f)
    tmp.count.fill_(f)
    taa.run(out, tmp, exp, lenses, lenses)
  taa.write_hdr(out, hdr, tmp, lenses, wp.zeros(0, dtype=int, device=dev))

  res = hdr.numpy().reshape(h, w, 3)
  assert res[1, 1, 0] == pytest.approx(200000.0, rel=5e-3)
  assert res[10, 10, 0] == pytest.approx(1.0e-7, rel=2e-2)

  # Sub-pixel Catmull-Rom fetch right next to the 200,000-nit highlight must NOT ring down to 0!
  @wp.kernel
  def _probe(hist: wp.array3d[wp.uint32], out_v: wp.array1d[wp.vec3]):
    out_v[0] = taa_lib._sample_catmull_rom_5tap(hist, 0, 1, 0, 12, 12, wp.vec2(4.75, 2.5), 1.0)

  probe_out = wp.zeros(1, dtype=wp.vec3, device=dev)
  wp.launch(_probe, dim=1, inputs=[taa.history], outputs=[probe_out], device=dev)
  val = float(probe_out.numpy()[0, 0])
  assert val > 0.1, f"Catmull-Rom rang down to {val} next to bright highlight"


def test_taa_half_float_history_matches_float32_and_feeds_the_sensor() -> None:
  """The image from the half-float TAA history equals the float32 one to 0.001, and the sensor reads
  the TAA image, not the frame's own samples."""
  s_taa = RenderSettings(aa=AA(mode="taa"))
  gpu = rw.upload(_test_scene(ncam=1, textured=True), device="cpu")
  with rw.Renderer(gpu, nworld=1, resolution=(48, 36), settings=s_taa) as r_fast:
    r_fast.render()
    out_sqrt16 = r_fast.render()
    assert out_sqrt16.rgb is not None
    rgb_sqrt16 = out_sqrt16.rgb.numpy().copy()

  # Compare against explicit FP32 linear HDR (which forces write_back=True as well).
  s_fp32 = RenderSettings(aa=AA(mode="taa"), outputs=Outputs.of("rgb", "hdr"))
  with rw.Renderer(gpu, nworld=1, resolution=(48, 36), settings=s_fp32) as r_fp32:
    r_fp32.render()
    out_fp32 = r_fp32.render()
    assert out_fp32.rgb is not None
    rgb_fp32 = out_fp32.rgb.numpy().copy()

  mean_srgb_delta = float(np.mean(np.abs(rgb_sqrt16.astype(np.float32) - rgb_fp32.astype(np.float32))) / 255.0)
  assert mean_srgb_delta < 0.001, f"HDR_SQRT16 vs FP32 delta={mean_srgb_delta:.6f}"

  # The sensor's input is the TAA image, not the frame's own shifted samples.
  s_sensor = s_fp32.replace(sensor=Sensor(noise=True, full_well=5000.0))
  with rw.Renderer(gpu, nworld=1, resolution=(48, 36), settings=s_sensor) as r_sens:
    for _ in range(4):
      out_sensor = r_sens.render()
    imaging = r_sens._display.imaging
    assert imaging is not None and out_sensor.hdr is not None
    exposed = imaging.exposed.numpy().reshape(-1, 3)
    resolved = out_sensor.hdr.numpy().reshape(-1, 3)
  with rw.Renderer(gpu, nworld=1, resolution=(48, 36), settings=s_fp32.replace(aa=AA(mode="none"))) as r_plain:
    out_plain = r_plain.render()
    assert out_plain.hdr is not None
    plain = out_plain.hdr.numpy().reshape(-1, 3)
  exposure = np.median(exposed[resolved > 0.0] / resolved[resolved > 0.0])
  # The TAA history keeps the square root in 9 bits.
  np.testing.assert_allclose(exposed, resolved * exposure, rtol=2.0**-7, atol=float(2.0**-7 * exposed.mean()))
  assert np.abs(exposed - plain * exposure).max() > 2.0**-4 * exposed.mean()


def test_empty_reset_worlds_noop_and_int64_supported() -> None:
  """Empty 0-element GPU `env_ids`, empty list, and all-False host bool masks are strict no-ops
  (zero renderer version bump -> zero CUDA-graph thrashing); `wp.int64` indices are accepted."""
  scene = _make_room_scene()
  cfg = rw.RenderSettings(
    gi=NO_GI,
    aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(scene, nworld=3, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(16, 16), settings=cfg) as r:
    p = look_at_pose((0.0, -2.0, 1.0), (0.0, 0.2, 0.4))
    r.camera_pose.assign(np.tile(p, (3, 1, 1)))
    r.render()
    wp.synchronize()
    v0 = r._version
    # Empty GPU array, empty host sequence, and all-False mask must NOT bump _version.
    r.reset_worlds(wp.zeros(0, dtype=wp.int32, device="cpu"))
    r.reset_worlds(wp.zeros(0, dtype=wp.int64, device="cpu"))
    r.reset_worlds([])
    r.reset_worlds(np.array([False, False, False], dtype=np.bool_))
    assert r._version == v0
    # wp.int64 indices must reset the targeted world cleanly without TypeError.
    assert r._display.taa is not None
    w2_before = r._display.taa.record.numpy()[2].copy()
    r.reset_worlds(wp.array([0], dtype=wp.int64, device="cpu"))
    wp.synchronize()
    assert int(r._display.taa.record.numpy()[0].max()) == 0
    np.testing.assert_array_equal(r._display.taa.record.numpy()[2], w2_before)


def test_runtime_toggle_environment_resets_temporal_history() -> None:
  """Toggling `environment.enabled` at runtime resets TAA temporal history."""
  scene = _make_room_scene()
  cfg = rw.RenderSettings(
    gi=NO_GI,
    aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
    exposure=rw.settings.Exposure(mode="manual", ev100=12.0),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(16, 16), settings=cfg) as r:
    r.camera_pose.assign(look_at_pose((0.0, -2.0, 1.0), (0.0, 0.2, 0.4)).reshape(1, 1, 7))
    for _ in range(3):
      r.render()
    wp.synchronize()
    assert r._display.taa is not None
    assert int(r._display.taa.record.numpy().max()) > 1
    r.update_settings(**{"environment.enabled": False})
    wp.synchronize()
    assert int(r._display.taa.record.numpy().max()) == 0


def test_temporal_static_multiworld_and_wide_angle_history() -> None:
  gpu = rw.upload(_box_scene(), device="cpu")
  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "depth", "motion"),
    gi=NO_GI,
    performance=rw.settings.Performance(traversal="software"),
  )
  # Static multi-world (nworld=3): prev_instance_pos has 1 row; worldid % shape[0] avoids OOB.
  with rw.Renderer(gpu, nworld=3, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(8, 8), settings=cfg) as r:
    r.camera_pose.assign(_identity_cam(3, 1))
    r.render()
    r.camera_pose.assign(_identity_cam(3, 1, pos=(0.05, 0.0, 0.0)))
    r.render()
    assert r.outputs.motion is not None
    mv = r.outputs.motion.numpy()
    assert np.all(np.isfinite(mv))

  # Wide-angle fisheye (>= 90 deg off-axis hit) stores positive radial depth in history gz.
  b = SceneBuilder()
  mat = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.6))
  # Place a large box behind the camera (z = +2.0, angle > 90 deg from -Z optical axis)
  xf = np.eye(4, dtype=np.float32)
  xf[2, 3] = 2.0
  b.add_instance("box", material=mat, xform=xf, size=(5.0, 5.0, 0.5), path="/behind")
  gpu_wide = rw.upload(b.build(), device="cpu")
  cfg_wide = rw.RenderSettings(
    outputs=rw.Outputs(
      rgb=rw.settings.ColorOutput(),
      depth=rw.settings.DepthOutput(),
      motion=rw.settings.MotionOutput(status=True),
    ),
    gi=NO_GI,
    performance=rw.settings.Performance(traversal="software"),
  )
  cam_wide = rw.CameraSpec(projection="fisheye", fovy=240.0, distortion=(0.0, 0.0, 0.0, 0.0))
  with rw.Renderer(gpu_wide, nworld=1, cameras=[cam_wide], resolution=(16, 16), settings=cfg_wide) as r:
    r.camera_pose.assign(_identity_cam(1, 1))
    r.render()
    assert r._history is not None
    gz = r._history.struct.gz.numpy()
    # Corner pixels look > 90 deg off axis and hit the box behind camera -> positive radial depth!
    assert float(gz.max()) > 0.5
    assert r.outputs.flow_status is not None
    r.render()
    fs = r.outputs.flow_status.numpy()
    assert int(np.sum(fs == int(FlowStatus.VALID))) > 0


@pytest.mark.parametrize("adaptation", ["locked", "continuous"])
def test_large_scene_teleport_and_angle_cut_reset_taa_and_exposure(
  adaptation: Literal["locked", "continuous"],
) -> None:
  """A 15 m interior teleport in a 60 m scene (same view direction) and a 60-deg rotation cut both
  trigger auto-cut detection, resetting TAA count and auto-exposure on Frame 0 (no blackout or
  whiteout); normal 15-deg pans with 0.5 m step never false-trigger."""
  b = rw.SceneBuilder()
  bright = b.add_material(rw.Material(base_color=(0.9, 0.9, 0.9), emission_luminance=400.0))
  dim = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6), emission_luminance=0.5))
  shell = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  # 60 m architectural extent (like Sponza)
  add_box(b, (-30.0, -15.0, -0.2), (30.0, 15.0, 0.0), shell)
  # Bright courtyard wall at x = -8, y = +2
  add_box(b, (-12.0, 2.0, 0.0), (-4.0, 2.3, 6.0), bright)
  # Dark alcove wall 17 m away at x = +9, y = +2 (identical facing direction +Y!)
  add_box(b, (5.0, 2.0, 0.0), (13.0, 2.3, 6.0), dim)
  # Side wall at x = -12 for 60-deg rotation cut test
  add_box(b, (-12.3, -4.0, 0.0), (-12.0, 2.0, 6.0), dim)
  scene = rw.upload(b.build(), device="cpu")

  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "motion"),
    gi=NO_GI,
    aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
    environment=rw.settings.Environment(enabled=False, background=False),
    exposure=rw.settings.Exposure(mode="auto", adaptation=adaptation),
    performance=rw.settings.Performance(traversal="software"),
  ).replace({"lighting.camera_light": False, "lighting.fill": 0.0, "lighting.emissive_lights": False})

  p_bright = look_at_pose((-8.0, -1.0, 2.5), (-8.0, 2.0, 2.5)).reshape(1, 1, 7)
  p_pan = look_at_pose((-7.6, -1.0, 2.5), (-7.0, 2.0, 2.5)).reshape(1, 1, 7)  # ~11 deg, 0.4 m: normal pan
  p_dim = look_at_pose((9.0, -1.0, 2.5), (9.0, 2.0, 2.5)).reshape(1, 1, 7)  # 17 m teleport, 0 deg rotation!
  p_rot60 = look_at_pose((-8.0, -1.0, 2.5), (-11.0, 0.7, 2.5)).reshape(1, 1, 7)  # ~60 deg cut, 0 m translation

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(24, 24), settings=cfg) as r:
    assert r._cut_dist == pytest.approx(6.0)
    r.camera_pose.assign(p_bright)
    for _ in range(3):
      r.render()
    wp.synchronize()
    assert r._display.imaging is not None and r._display.imaging.auto is not None
    assert r._history is not None
    ev_bright = float(r._display.imaging.auto.ev.numpy()[0, 0])
    count_before_pan = int(r._history.struct.count.numpy()[0, 0])

    # Normal camera pan (~11 deg, 0.4 m) must NOT false-trigger a cut.
    r.camera_pose.assign(p_pan)
    r.render()
    wp.synchronize()
    assert int(r._history.struct.count.numpy()[0, 0]) == count_before_pan + 1

    # 17 m teleport from sunlit courtyard into dark alcove WITHOUT reset_worlds().
    r.camera_pose.assign(p_dim)
    r.render()
    wp.synchronize()
    assert int(r._history.struct.count.numpy()[0, 0]) == 1
    ev_dim = float(r._display.imaging.auto.ev.numpy()[0, 0])
    rgb_dim = rgb8(r.outputs.rgb)[0, 0]
    assert ev_dim < ev_bright - 4.0, f"expected immediate EV re-meter: bright={ev_bright:.2f}, dim={ev_dim:.2f}"
    assert float(rgb_dim.mean()) > 35.0, f"dark alcove blacked out after cut: mean={rgb_dim.mean():.2f}"

    # Teleport back from dark alcove to sunlit courtyard -> must NOT blow out white.
    r.camera_pose.assign(p_bright)
    r.render()
    wp.synchronize()
    assert int(r._history.struct.count.numpy()[0, 0]) == 1
    ev_back = float(r._display.imaging.auto.ev.numpy()[0, 0])
    assert abs(ev_back - ev_bright) < 0.25, f"return cut did not snap EV: back={ev_back:.2f} vs {ev_bright:.2f}"

    # Advance 2 frames, then do a 60-deg pure rotation cut (0 m translation) -> must trigger cut!
    r.render()
    r.render()
    assert int(r._history.struct.count.numpy()[0, 0]) >= 3
    r.camera_pose.assign(p_rot60)
    r.render()
    wp.synchronize()
    assert int(r._history.struct.count.numpy()[0, 0]) == 1


def test_supersampling_converges() -> None:
  """The more samples a pixel takes, the closer it is to the mean over its area."""
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.6, 0.6, 0.5), specular_roughness=0.8))
  m_box = b.add_material(Material(base_color=(0.8, 0.25, 0.15), specular_roughness=0.4))
  b.add_instance(InstanceKind.PLANE, xform=at((0.0, 0.0, 0.0)), size=(4.0, 4.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.BOX, xform=at((0.1, 0.0, 0.25)), size=(0.25, 0.25, 0.25), material=m_box)
  b.add_light(Light.point(position=(1.5, -1.5, 2.5), color=(1.0, 1.0, 1.0), intensity=20.0, shadows=True))
  b.add_camera("cam", Camera(xform=look_at((0.0, -2.2, 1.3), (0.0, 0.0, 0.1)), focal_length=24.0))
  scene = b.build()
  cfg = (
    rw.RenderSettings()
    .replace(rw.FAST)
    .replace({"outputs": rw.Outputs.of("hdr"), "gi.enabled": False, "exposure.mode": "manual"})
  )

  def hdr(spp: int, scale: int = 1) -> np.ndarray:
    """(36, 48, 3) linear colors: the mean of `scale` x `scale` pixels of a larger render."""
    out = _render_cpu(scene, cfg.replace({"aa.spp": spp}), res=(48 * scale, 36 * scale)).hdr
    assert out is not None
    return out.numpy()[0, 0, ..., :3].reshape(36, scale, 48, scale, 3).mean(axis=(1, 3))

  area = hdr(1, scale=8)
  one, two, four = (float(np.abs(hdr(spp) - area).mean()) for spp in (1, 2, 4))
  assert two < 0.6 * one and four < 0.6 * two, (one, two, four)


def test_taa_slanted_plane_has_zero_false_occluded_across_all_halton_frames() -> None:
  """A steeply slanted static plane (`1/z = a*u + b*v + c`) under 16-tap Halton TAA jitter must
  yield 0% false `OCCLUDED` across all 16 frame transitions (including image borders), while a
  real nearer occluder covering the previous neighborhood still flags `OCCLUDED`."""
  dev = wp.get_device("cpu")
  w, h = 32, 32
  lens = Lens()
  lens.adr = 0
  # Steeply slanted plane in screen space: depth spans ~1.2 m to ~12 m across 32 px (~80 deg slant).
  a, b, c = 0.015, 0.010, 0.08
  xs = np.arange(w).astype(np.float64)[None, :] + 0.5
  ys = np.arange(h).astype(np.float64)[:, None] + 0.5

  # Read Halton offsets matching state.py.
  hx = np.array(
    [
      0.0,
      -0.25,
      0.25,
      -0.375,
      0.125,
      -0.125,
      0.375,
      -0.4375,
      0.0625,
      -0.1875,
      0.3125,
      -0.3125,
      0.1875,
      -0.0625,
      0.4375,
      -0.46875,
    ],
    dtype=np.float32,
  )
  hy = np.array(
    [
      1 / 3 - 0.5,
      2 / 3 - 0.5,
      1 / 9 - 0.5,
      4 / 9 - 0.5,
      7 / 9 - 0.5,
      2 / 9 - 0.5,
      5 / 9 - 0.5,
      8 / 9 - 0.5,
      1 / 27 - 0.5,
      10 / 27 - 0.5,
      19 / 27 - 0.5,
      4 / 27 - 0.5,
      13 / 27 - 0.5,
      22 / 27 - 0.5,
      7 / 27 - 0.5,
      16 / 27 - 0.5,
    ],
    dtype=np.float32,
  )

  out_occ = wp.zeros((h, w), dtype=int, device=dev)
  for f in range(1, 17):
    jprev = (float(hx[(f - 1) & 15]), float(hy[(f - 1) & 15]))
    jcur = (float(hx[f & 15]), float(hy[f & 15]))
    z_prev = (1.0 / (a * (xs + jprev[0]) + b * (ys + jprev[1]) + c)).astype(np.float16)
    z_cur = (1.0 / (a * (xs + jcur[0]) + b * (ys + jcur[1]) + c)).astype(np.float32)

    gz = np.zeros((1, 2, w * h), dtype=np.float16)
    gz[0, 0] = z_prev.ravel()
    tmp = temporal_state.Temporal()
    tmp.gz = wp.array(gz, dtype=wp.float16, device=dev)
    tmp.frame = wp.array([f], dtype=int, device=dev)
    tmp.jitter = wp.array([wp.vec2(jcur[0], jcur[1])], dtype=wp.vec2, device=dev)
    tmp.jitter_phases = temporal_state.jitter_phases(1.0)
    tmp.flags = temporal_state.TEMPORAL_TAA

    wp.launch(
      _eval_taa_occluded_grid,
      dim=(h, w),
      inputs=[tmp, lens, w, h, wp.array(z_cur, dtype=float, device=dev)],
      outputs=[out_occ],
      device=dev,
    )
    assert int(out_occ.numpy().sum()) == 0, f"frame {f}: false OCCLUDED count = {int(out_occ.numpy().sum())}"

  # Now place a real foreground occluder at z=0.5 m in the previous frame over [8:24, 8:24]:
  # interior pixels [10:22, 10:22] must be flagged OCCLUDED (100% real disocclusion preserved).
  gz_occ = np.full((1, 2, w * h), 0.5, dtype=np.float16)
  tmp = temporal_state.Temporal()
  tmp.gz = wp.array(gz_occ, dtype=wp.float16, device=dev)
  tmp.frame = wp.array([2], dtype=int, device=dev)
  tmp.jitter = wp.array([wp.vec2(float(hx[2]), float(hy[2]))], dtype=wp.vec2, device=dev)
  tmp.jitter_phases = temporal_state.jitter_phases(1.0)
  tmp.flags = temporal_state.TEMPORAL_TAA
  z_far = np.full((h, w), 5.0, dtype=np.float32)
  wp.launch(
    _eval_taa_occluded_grid,
    dim=(h, w),
    inputs=[tmp, lens, w, h, wp.array(z_far, dtype=float, device=dev)],
    outputs=[out_occ],
    device=dev,
  )
  assert (out_occ.numpy() == 1).all()


def test_taa_slanted_cornell_room_static_zero_false_occluded_and_moving_disocclusion() -> None:
  """End-to-end render of a room with slanted side walls, floor, ceiling, and a moving foreground
  box under `aa.mode="taa"`: static frames produce < 1% false `FlowStatus.OCCLUDED`, while
  sliding the foreground box triggers `FlowStatus.OCCLUDED` on the newly uncovered wall/floor
  pixels."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.9))
  box_m = b.add_material(rw.Material(base_color=(0.2, 0.4, 0.9), specular_roughness=0.6))
  # Enclosed Cornell box (slanted perspective side walls, floor, ceiling).
  b.add_instance("box", size=(1.2, 2.5, 0.05), material=wall, xform=at((0.0, 0.0, -0.05)), path="floor")
  b.add_instance("box", size=(1.2, 2.5, 0.05), material=wall, xform=at((0.0, 0.0, 2.05)), path="ceil")
  b.add_instance("box", size=(0.05, 2.5, 1.0), material=wall, xform=at((-1.25, 0.0, 1.0)), path="left")
  b.add_instance("box", size=(0.05, 2.5, 1.0), material=wall, xform=at((1.25, 0.0, 1.0)), path="right")
  b.add_instance("box", size=(1.2, 0.05, 1.0), material=wall, xform=at((0.0, 2.55, 1.0)), path="back")
  mover = b.add_instance("box", size=(0.35, 0.2, 0.35), material=box_m, xform=at((-0.4, 0.2, 0.4)), path="mover")
  b.add_light(rw.Light.point((0.0, 0.0, 1.8), intensity=5.0))
  b.add_camera("cam", rw.scene.Camera(xform=look_at((0.0, -2.0, 1.0), (0.0, 1.0, 1.0)), focal_length=16.0))

  scene = rw.upload(b.build(), device="cpu")
  settings = rw.RenderSettings(
    aa=rw.settings.AntiAliasing(mode="taa"),
    gi=NO_GI,
    lighting=rw.settings.Lights(camera_light=False, contact_ao=0.0),
    outputs=rw.Outputs(
      rgb=rw.settings.ColorOutput(),
      seg=rw.settings.IdOutput(),
      motion=rw.settings.MotionOutput(status=True),
    ),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(
    scene, nworld=1, cameras=["cam"], resolution=(64, 64), settings=settings, per_world=rw.PerWorld(pose=["mover"])
  ) as r:
    # Frame 0: cold history -> all UNKNOWN.
    r.render()
    st0 = r.outputs.flow_status
    assert st0 is not None
    assert (st0.numpy() == int(FlowStatus.UNKNOWN)).all()

    # Frames 1-3: completely static -> false OCCLUDED must stay < 1% (was ~30% before fix).
    for frame_idx in range(1, 4):
      r.render()
      st = st0.numpy()[0, 0]
      occ_frac = float((st == int(FlowStatus.OCCLUDED)).mean())
      assert occ_frac < 0.01, f"static TAA frame {frame_idx} false OCCLUDED = {occ_frac:.3%}"

    seg_before = r.outputs.seg.numpy()[0, 0].copy() if r.outputs.seg is not None else np.zeros((64, 64), np.int32)
    # Frame 4: slide the dynamic box +0.8 m along +X to uncover the back wall / floor behind it.
    mover_pos = r.per_world.columns("instance.pos", "mover")
    pos = mover_pos.numpy()
    pos[0, 0, 0] += 0.8
    mover_pos.assign(pos)
    r.render()
    seg_after = r.outputs.seg.numpy()[0, 0] if r.outputs.seg is not None else np.zeros((64, 64), np.int32)
    st_moved = st0.numpy()[0, 0]
    uncovered = (seg_before == int(mover)) & (seg_after != int(mover))
    assert int(uncovered.sum()) > 20
    # Interior of newly uncovered static background must report FlowStatus.OCCLUDED.
    uncovered_occ_ratio = float((st_moved[uncovered] == int(FlowStatus.OCCLUDED)).mean())
    assert uncovered_occ_ratio > 0.7, f"expected disocclusion on uncovered pixels, got {uncovered_occ_ratio:.2%}"
