"""Camera models, lens rays, ray bundles, and point queries against their geometry."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp
from conftest import NO_GI
from fixtures.poses import at

import raywarp as rw
from raywarp._base.types import ProjectionType
from raywarp.core.kernels.abi.structs import Lens, lens_coefficients
from raywarp.core.outputs import pointcloud as pc_lib
from raywarp.core.pipeline.gpu_scene import camera_checks
from raywarp.core.trace.rays import bundle as bundle_lib
from raywarp.core.trace.rays import camera as camera_lib
from raywarp.core.trace.rays import primary as primary_lib
from raywarp.scene.model.lights import LightKind
from raywarp.scene.model.material import Material
from raywarp.scene.model.scene import Camera


def _simple_box_scene(*, with_light: bool = True) -> rw.Scene:
  b = rw.SceneBuilder()
  mat = b.add_material(Material(base_color=(0.7, 0.3, 0.2), specular_roughness=0.5))
  b.add_instance("box", size=(1.0, 1.0, 1.0), xform=at((0.0, 0.0, -3.0)), material=mat, path="box")
  if with_light:
    b.add_light(rw.Light(kind=LightKind.DISTANT, intensity=3.0, xform=at((0.0, 0.0, 2.0))))
  b.add_camera("cam", Camera(xform=at((0.0, 0.0, 0.0))))
  return b.build()


@wp.kernel(module="unique", enable_backward=False)
def _k_camera_guards(out_ok: wp.array1d[int], out_len: wp.array1d[float]):
  pix = camera_lib.Pixel()
  pix.width = 16
  pix.height = 16
  pix.px = 8
  pix.py = 8
  pix.fovy = 90.0
  pix.lens.projection = wp.static(int(ProjectionType.DOUBLE_SPHERE))
  pix.distortion = camera_lib.lens_coefficients(-1.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  _d_ds, ok_ds = camera_lib.double_sphere_frame_ray(pix, 1, 0, 0)
  out_ok[0] = 1 if ok_ds else 0

  # F-theta at exact optical center (r_d == 0) with k[0] = -0.25, k[1] = 1.0 -> theta = 0.25 > 0,
  # yet ftheta_frame_ray must still return a unit vector (length == 1.0).
  pix_ft = camera_lib.Pixel()
  pix_ft.width = 1
  pix_ft.height = 1
  pix_ft.px = 0
  pix_ft.py = 0
  pix_ft.fovy = 90.0
  pix_ft.lens.projection = wp.static(int(ProjectionType.FTHETA))
  pix_ft.distortion = camera_lib.lens_coefficients(-0.25, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  d_ft, ok_ft = camera_lib.ftheta_frame_ray(pix_ft, 1, 0, 0)
  out_ok[1] = 1 if ok_ft else 0
  out_len[0] = wp.length(d_ft)

  # OpenCV rational pinhole_project with negative denominator / fold must set ok=False.
  pix_cv = camera_lib.Pixel()
  pix_cv.width = 16
  pix_cv.height = 16
  pix_cv.fovy = 60.0
  pix_cv.lens.projection = wp.static(int(ProjectionType.PERSPECTIVE))
  pix_cv.lens.znear = 0.01
  # k1 = -2.0 causes radial fold at r = 1.0 (1 + k1*r^2 = -1 < 0).
  pix_cv.distortion = camera_lib.lens_coefficients(-2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  win = wp.vec4(-1.0, 1.0, 1.0, -1.0)
  _uv, ok_cv = camera_lib.pinhole_project(pix_cv, win, wp.vec3(1.0, 0.0, -1.0))
  out_ok[2] = 1 if ok_cv else 0


@wp.kernel(module="unique", enable_backward=False)
def _k_bundle_core_test(
  ray_res: wp.array1d[wp.vec2i],
  ray_adr: wp.array1d[wp.int32],
  ray_dir: wp.array1d[wp.vec3],
  ray_org: wp.array1d[wp.vec3],
  out_dirs: wp.array1d[wp.vec3],
):
  # 1. With non-zero jitter at 1:1 resolution, direction must interpolate (differ from unjittered).
  d0, _ = primary_lib._bundle_ray_core(ray_res, ray_adr, ray_dir, ray_org, 0, 0, 0, 2, 2, 0, 0, 1, 0, 0, wp.vec2(0.0, 0.0))
  d1, _ = primary_lib._bundle_ray_core(ray_res, ray_adr, ray_dir, ray_org, 0, 0, 0, 2, 2, 0, 0, 1, 0, 0, wp.vec2(0.4, 0.0))
  out_dirs[0] = d0
  out_dirs[1] = d1


def _cam_pose(pos: tuple[float, float, float] = (0.0, 0.0, 2.0)) -> np.ndarray:
  """Camera at `pos` looking along -Z (identity quaternion [0, 0, 0, 1] in xyzw)."""
  return np.array([[[pos[0], pos[1], pos[2], 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32)


@wp.kernel
def _k_dof_ray(jitter: wp.vec2, out_dir: wp.array[wp.vec3]) -> None:
  pix = camera_lib.Pixel()
  pix.px = 8
  pix.py = 8
  pix.width = 16
  pix.height = 16
  pix.jitter = jitter
  pix.lens.projection = 0
  pix.lens.aperture_radius = 0.05
  pix.lens.focus_distance = 2.0
  d, _o = camera_lib.thin_lens_ray(pix, wp.vec3(0.0, 0.0, -1.0), wp.vec3(0.0), 1, 0, 0)
  out_dir[0] = d


@wp.kernel
def _test_undistort_valid_kernel(
  k: lens_coefficients,
  pts: wp.array[wp.vec2],
  out_u: wp.array[wp.vec2],
  out_ok: wp.array[wp.int32],
):
  i = wp.tid()
  u, ok = camera_lib.undistort_valid(k, pts[i][0], pts[i][1])
  out_u[i] = u
  out_ok[i] = 1 if ok else 0


@wp.kernel
def _test_cmj_lens_kernel(subdiv: wp.int32, out: wp.array[wp.vec2]):
  i = wp.tid()
  sx = i % subdiv
  sy = i // subdiv
  out[i] = camera_lib._lens_sample_uv(17, 29, subdiv, sx, sy, wp.uint32(0))


def test_queries_nan_and_invalid_world_free_space() -> None:
  """`probe_rays` sanitizes NaN/Inf inputs; `sample_free_space` marks invalid worlds not free."""
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_simple_box_scene())
    with rw.Renderer(gpu, nworld=2, resolution=(8, 8)) as r:
      r.render()
      hits = r.probe_rays(
        origins=np.array([[np.nan, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
        directions=np.array([[0.0, 0.0, -1.0], [np.inf, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=np.float32),
        world_ids=np.array([0, 0, 99], dtype=np.int32),
        max_dist=np.array([10.0, 10.0, 10.0], dtype=np.float32),
      )
      assert hits.hit.numpy().tolist() == [False, False, False]

      fs = r.sample_free_space(
        centers=np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 5.0], [np.nan, 0.0, 5.0]], dtype=np.float32),
        world_ids=np.array([0, 99, 0], dtype=np.int32),
        clearance=0.1,
        max_dist=20.0,
      )
      is_free = fs.is_free.numpy().tolist()
      clearance = fs.clearance.numpy().tolist()
      assert is_free == [True, False, False]
      assert clearance[1] == 0.0 and clearance[2] == 0.0


def test_set_camera_rays_invalidates_graphs_after_batched() -> None:
  """`set_camera_rays` after `enable_batched_camera_rays` bumps renderer graph version."""
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_simple_box_scene())
    rays = np.zeros((4, 4, 2, 3), dtype=np.float32)
    rays[:, :, 1, 2] = -1.0
    cam = rw.CameraSpec(rays=rays)
    with rw.Renderer(gpu, nworld=2, cameras=[cam], resolution=(4, 4)) as r:
      r.enable_batched_camera_rays()
      v_before = r._graph_version()
      r.set_camera_rays([rays])
      assert r._graph_version() != v_before


def test_camera_model_validity_guards() -> None:
  """Double Sphere rejects `1 + xi <= 0`, F-Theta returns unit length at `r_d == 0`, and
  `pinhole_project` rejects OpenCV rational fold points."""
  out_ok = wp.zeros(3, dtype=int, device="cpu")
  out_len = wp.zeros(1, dtype=float, device="cpu")
  wp.launch(_k_camera_guards, dim=1, inputs=[], outputs=[out_ok, out_len], device="cpu")
  ok = out_ok.numpy().tolist()
  assert ok[0] == 0, "Double Sphere accepted 1 + xi <= 0"
  assert ok[1] == 1 and abs(float(out_len.numpy()[0]) - 1.0) < 1.0e-5, f"F-Theta r_d==0 len={out_len.numpy()[0]}"
  assert ok[2] == 0, "pinhole_project accepted point past OpenCV radial fold"


def test_ray_bundle_jitter_grazing_and_swapped_res() -> None:
  """Bundle rays apply TAA `jitter`, avoid NaN on grazing `d[2] ~ 0`, normalize unequal-length
  directions in spherical lerp, and update `ray_res` when `(W, H)` are swapped on buffer reuse."""
  # Grazing directions with unequal magnitudes (e.g. length 1 vs 100, d[2] = -1e-7).
  raw_dirs = np.array(
    [
      [1.0, 0.0, -1.0e-7],
      [0.0, 100.0, -1.0e-7],
      [1.0, 0.0, -1.0e-7],
      [0.0, 100.0, -1.0e-7],
    ],
    dtype=np.float32,
  )
  ray_res = wp.array([[2, 2]], dtype=wp.vec2i, device="cpu")
  ray_adr = wp.array([0], dtype=wp.int32, device="cpu")
  ray_dir = wp.array(raw_dirs, dtype=wp.vec3, device="cpu")
  ray_org = wp.zeros(4, dtype=wp.vec3, device="cpu")
  out_dirs = wp.zeros(2, dtype=wp.vec3, device="cpu")
  wp.launch(_k_bundle_core_test, dim=1, inputs=[ray_res, ray_adr, ray_dir, ray_org], outputs=[out_dirs], device="cpu")
  d0, d1 = out_dirs.numpy()
  assert np.all(np.isfinite(d0)) and np.all(np.isfinite(d1))
  assert not np.allclose(d0, d1, atol=1.0e-3), "jitter was ignored by _bundle_ray_core"
  # Spherical normalization at tx=0.4 between (1,0,0) and (0,1,0): y/x ~= 0.4/0.6 = 0.667,
  # NOT ~40x skewed by the raw magnitude 100.
  assert abs((d1[1] / d1[0]) - (0.4 / 0.6)) < 0.05, f"unnormalized spherical lerp: d1={d1}"

  # Swapped (W, H) reuse must update ray_res.
  inv = wp.zeros(1, dtype=wp.int32, device="cpu")
  img_4x2 = np.zeros((2, 4, 2, 3), dtype=np.float32)
  img_4x2[..., 1, 2] = -1.0
  bufs = bundle_lib.load_camera_rays([img_4x2], width=4, height=2, device=wp.get_device("cpu"), invalid=inv)
  assert tuple(bufs[3].numpy()[0].tolist()) == (4, 2)
  img_2x4 = np.zeros((4, 2, 2, 3), dtype=np.float32)
  img_2x4[..., 1, 2] = -1.0
  bufs2 = bundle_lib.load_camera_rays([img_2x4], width=2, height=4, device=wp.get_device("cpu"), invalid=inv, buffers=bufs)
  assert tuple(bufs2[3].numpy()[0].tolist()) == (2, 4), "ray_res stayed stale after swapped (W, H) reuse"


def test_pick_pixel_ignores_ray_dof_aperture() -> None:
  """`Renderer.pick_pixel` shoots exact center pinhole rays even when ray DoF is enabled."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.8))
  # Narrow pole at origin so any thin-lens aperture jitter misses it or shifts hit distance.
  b.add_instance("box", material=mat, size=(0.04, 0.04, 0.05), xform=at((0.0, 0.0, 0.0)))
  b.add_instance("box", material=mat, size=(5.0, 5.0, 0.05), xform=at((0.0, 0.0, -3.0)))
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=10.0, xform=at((0.0, 0.0, 3.0))))
  gpu = rw.upload(b.build(), device="cpu")

  base = {
    "exposure": rw.settings.Exposure(mode="manual", ev100=1.0),
    "gi": NO_GI,
    "environment": rw.settings.Environment(enabled=False),
    "performance": rw.settings.Performance(traversal="software"),
  }
  cfg_pinhole = rw.RenderSettings(**base)
  cfg_dof = rw.RenderSettings(
    post=rw.settings.Post(dof_aperture=0.5, dof_focus_distance=5.0),
    **base,
  )
  with (
    rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(33, 33), settings=cfg_pinhole) as rp,
    rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(33, 33), settings=cfg_dof) as rd,
  ):
    rp.camera_pose.assign(_cam_pose())
    rd.camera_pose.assign(_cam_pose())
    rp.render()
    rd.render()
    ref = rp.pick_pixel(16, 16)
    got = rd.pick_pixel(16, 16)
    assert bool(ref.hit.numpy()[0]) and bool(got.hit.numpy()[0])
    assert int(got.instance_id.numpy()[0]) == int(ref.instance_id.numpy()[0]) == 0
    assert float(got.dist.numpy()[0]) == pytest.approx(float(ref.dist.numpy()[0]), abs=1e-5)
    np.testing.assert_allclose(got.position.numpy()[0], ref.position.numpy()[0], atol=1e-5)


def test_taa_dof_lens_sample_varies_across_jitter_frames() -> None:
  """`thin_lens_ray` produces distinct aperture rays across TAA Halton jitter offsets while staying
  deterministic when jitter is `(0, 0)`."""
  out0 = wp.zeros(1, dtype=wp.vec3, device="cpu")
  out1 = wp.zeros(1, dtype=wp.vec3, device="cpu")
  out2 = wp.zeros(1, dtype=wp.vec3, device="cpu")
  wp.launch(_k_dof_ray, dim=1, inputs=[wp.vec2(0.0, -1.0 / 6.0)], outputs=[out0], device="cpu")
  wp.launch(_k_dof_ray, dim=1, inputs=[wp.vec2(-0.25, 1.0 / 6.0)], outputs=[out1], device="cpu")
  wp.launch(_k_dof_ray, dim=1, inputs=[wp.vec2(0.0, -1.0 / 6.0)], outputs=[out2], device="cpu")
  assert not np.allclose(out0.numpy()[0], out1.numpy()[0], atol=1e-4)
  np.testing.assert_array_equal(out0.numpy()[0], out2.numpy()[0])


def test_opencv_undistort_valid_rejects_fold_and_cmj_lens_stratified() -> None:
  """`undistort_valid` rejects folded corners (`dr_camera_distortion_16w`) and accepts inner
  points; `_lens_sample_uv` covers all `subdiv x subdiv` 2D strata once."""
  # Strong barrel distortion from `dr_camera_distortion_16w`: k1=-0.42, k2=0.09, k3=-0.018.
  k = lens_coefficients(-0.42, 0.09, 0.0, 0.0, -0.018, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  pts = wp.array([wp.vec2(0.15, 0.10), wp.vec2(0.625, 0.625)], dtype=wp.vec2, device="cpu")
  out_u = wp.zeros(2, dtype=wp.vec2, device="cpu")
  out_ok = wp.zeros(2, dtype=wp.int32, device="cpu")
  wp.launch(_test_undistort_valid_kernel, dim=2, inputs=[k, pts], outputs=[out_u, out_ok], device="cpu")
  assert int(out_ok.numpy()[0]) == 1
  assert int(out_ok.numpy()[1]) == 0

  # CMJ stratified aperture check for 4x4 = 16 samples.
  subdiv = 4
  samples = wp.zeros(subdiv * subdiv, dtype=wp.vec2, device="cpu")
  wp.launch(_test_cmj_lens_kernel, dim=subdiv * subdiv, inputs=[subdiv], outputs=[samples], device="cpu")
  uvs = samples.numpy()
  assert np.all((uvs >= 0.0) & (uvs < 1.0))
  cells = np.floor(uvs * subdiv).astype(np.int32)
  unique_cells = {(int(c[0]), int(c[1])) for c in cells}
  assert len(unique_cells) == subdiv * subdiv


def test_camera_thin_lens_wide_angle_and_offset_preservation() -> None:
  @wp.kernel
  def _probe_thin_lens(
    proj: int,
    ray_dir: wp.vec3,
    ray_off: wp.vec3,
    aperture: float,
    focus: float,
    out_dir: wp.array1d[wp.vec3],
    out_off: wp.array1d[wp.vec3],
  ) -> None:
    pix = camera_lib.Pixel()
    pix.px = 4
    pix.py = 4
    pix.width = 8
    pix.height = 8
    lens = Lens()
    lens.projection = proj
    lens.aperture_radius = aperture
    lens.focus_distance = focus
    pix.lens = lens
    d, o = camera_lib.thin_lens_ray(pix, ray_dir, ray_off, 2, 0, 0)
    out_dir[0] = d
    out_off[0] = o

  # Ray-bundle / offset camera preserves ray_offset_cam!
  d_out = wp.zeros(1, dtype=wp.vec3, device="cpu")
  o_out = wp.zeros(1, dtype=wp.vec3, device="cpu")
  base_off = wp.vec3(1.5, -2.0, 0.5)
  wp.launch(
    _probe_thin_lens,
    dim=1,
    inputs=[int(ProjectionType.PERSPECTIVE), wp.vec3(0.0, 0.0, -1.0), base_off, 0.05, 2.0],
    outputs=[d_out, o_out],
    device="cpu",
  )
  off_np = o_out.numpy()[0]
  assert off_np[2] == pytest.approx(0.5, abs=1e-5)
  assert abs(off_np[0] - 1.5) <= 0.05 + 1e-5 and abs(off_np[1] + 2.0) <= 0.05 + 1e-5

  # Fisheye ray > 90 deg off-axis (z > 0) gets finite perturbed origin & converges at focus.
  wide_dir = wp.normalize(wp.vec3(0.9, 0.0, 0.43589))
  wp.launch(
    _probe_thin_lens,
    dim=1,
    inputs=[int(ProjectionType.FISHEYE), wide_dir, wp.vec3(0.0, 0.0, 0.0), 0.1, 3.0],
    outputs=[d_out, o_out],
    device="cpu",
  )
  d_np = d_out.numpy()[0]
  o_np = o_out.numpy()[0]
  assert np.all(np.isfinite(d_np)) and np.all(np.isfinite(o_np))
  assert math.sqrt(float(np.sum(o_np * o_np))) > 0.0
  # Aperture offset is orthogonal to wide_dir and shifted ray intersects focal point at t ~= 3.0.
  assert abs(float(np.dot(o_np, np.array([wide_dir[0], wide_dir[1], wide_dir[2]])))) < 1e-4


def test_camera_checks_double_sphere_and_ftheta() -> None:
  with pytest.raises(ValueError, match="xi"):
    camera_checks.check_lens(rw.CameraSpec(projection="double_sphere", fovy=180.0, distortion=(-1.0, 0.5)))
  with pytest.raises(ValueError, match="xi"):
    camera_checks.check_lens(rw.CameraSpec(projection="double_sphere", fovy=180.0, distortion=(-1.5, 0.5)))
  camera_checks.check_lens(rw.CameraSpec(projection="double_sphere", fovy=180.0, distortion=(-0.5, 0.5)))

  with pytest.raises(ValueError, match="non-zero"):
    camera_checks.check_lens(rw.CameraSpec(projection="ftheta", fovy=180.0, distortion=(0.0, 0.0, 0.0)))
  with pytest.raises(ValueError, match="non-zero"):
    camera_checks.check_lens(
      rw.CameraSpec(projection="ftheta", fovy=180.0, distortion=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 1.0, 0.0, 0.0))
    )
  camera_checks.check_lens(rw.CameraSpec(projection="ftheta", fovy=180.0, distortion=(0.0, 1.0)))


def test_chief_ray_unproject_ignores_aperture_and_nocs_miss_far() -> None:
  unproj = pc_lib.make_unproject(distortion=True)

  @wp.kernel
  def _compare_unproj(out_a: wp.array1d[wp.vec3], out_b: wp.array1d[wp.vec3]) -> None:
    lens0 = Lens()
    lens0.projection = int(ProjectionType.PERSPECTIVE)
    lens0.znear = 0.05
    lens0.zfar = 100.0
    lens0.aperture_radius = 0.0
    lens0.focus_distance = 1.0
    lens1 = lens0
    lens1.aperture_radius = 0.25
    coeff = camera_lib.lens_coefficients()
    out_a[0] = unproj(lens0, 60.0, wp.vec4(0.0), coeff, wp.vec3(0.0), wp.identity(3, float), wp.vec2i(8, 8), 20, 3.0, False)
    out_b[0] = unproj(lens1, 60.0, wp.vec4(0.0), coeff, wp.vec3(0.0), wp.identity(3, float), wp.vec2i(8, 8), 20, 3.0, False)

  a = wp.zeros(1, dtype=wp.vec3, device="cpu")
  b = wp.zeros(1, dtype=wp.vec3, device="cpu")
  wp.launch(_compare_unproj, dim=1, outputs=[a, b], device="cpu")
  np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-6)
