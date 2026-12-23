"""Regression tests for the 7 visual-quality, GI, optics, and deformable shading fixes."""

from __future__ import annotations

import numpy as np
import warp as wp

from raywarp.core.kernels.abi.structs import lens_coefficients
from raywarp.core.pipeline.gpu_scene.deformables import Deformables, Part
from raywarp.core.shade.gi import cube as gi_cube
from raywarp.core.shade.gi import kernels as gi_kernels
from raywarp.core.shade.lights import ltc
from raywarp.core.shade.materials.octahedral import unpack_unit
from raywarp.core.trace.accel.deformable_bvh import DeformableBvhs
from raywarp.core.trace.rays import camera


def test_gi_min_front_threshold() -> None:
  """GI front-facing visibility threshold stays at the calibrated `0.30` value."""
  assert gi_kernels.MIN_FRONT == 0.30


@wp.kernel
def _test_ao_trilinear_kernel(
  ao_vol: wp.array4d[wp.uint8],
  c: gi_cube.Cube,
  q: wp.vec3,
  direction: wp.vec3,
  out: wp.array[float],
):
  out[0] = gi_cube.directional_ao_at(ao_vol, c, q, direction)


def test_gi_directional_ao_trilinear() -> None:
  """`directional_ao_at` smoothly interpolates across surrounding `ao_vol` texels."""
  ao_np = np.zeros((2, 2, 2, 6), dtype=np.uint8)
  ao_np[:, :, 1, 0] = 255  # +X face bright on i=1, dark on i=0
  ao_vol = wp.array(ao_np, dtype=wp.uint8, device="cpu")
  c = gi_cube.CubeTexture((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2, 2, 2), 1, wp.get_device("cpu")).struct
  out = wp.zeros(1, dtype=float, device="cpu")
  # Halfway between texel centres i=0 (0.5) and i=1 (1.5) -> q.x = 1.0 -> exact 0.5 average.
  wp.launch(
    _test_ao_trilinear_kernel,
    dim=1,
    inputs=[ao_vol, c, wp.vec3(1.0, 0.5, 0.5), wp.vec3(1.0, 0.0, 0.0)],
    outputs=[out],
    device="cpu",
  )
  np.testing.assert_allclose(float(out.numpy()[0]), 0.5, atol=1e-4)


@wp.kernel
def _test_ltc_ellipse_kernel(
  centers: wp.array[wp.vec3],
  v1s: wp.array[wp.vec3],
  v2s: wp.array[wp.vec3],
  out: wp.array[float],
):
  i = wp.tid()
  out[i] = ltc.ellipse_integral(centers[i], v1s[i], v2s[i])


def test_ltc_jacobi_near_circular_no_cancellation_spike() -> None:
  """Branchless 2x2 Jacobi SVD in `ellipse_integral` stays bounded near circularity."""
  # Near-circular tilted ellipses where `d11 ≈ d22` and `d12` is small (~1e-4 .. 1e-2):
  # old `tr - 2*det` eigensolver cancelled in float32 and spiked form_factor 100x.
  epsilons = [0.0, 1e-7, 1e-5, 2e-4, 1e-3, 5e-3, 2e-2]
  centers = [wp.vec3(0.0, 0.0, 2.0) for _ in epsilons]
  v1s = [wp.vec3(0.5, 0.0, 0.0) for _ in epsilons]
  v2s = [wp.vec3(e, 0.5, 0.0) for e in epsilons]
  out = wp.zeros(len(epsilons), dtype=float, device="cpu")
  wp.launch(
    _test_ltc_ellipse_kernel,
    dim=len(epsilons),
    inputs=[
      wp.array(centers, dtype=wp.vec3, device="cpu"),
      wp.array(v1s, dtype=wp.vec3, device="cpu"),
      wp.array(v2s, dtype=wp.vec3, device="cpu"),
    ],
    outputs=[out],
    device="cpu",
  )
  vals = out.numpy()
  assert np.all(np.isfinite(vals))
  # Exact disk on axis at z=2, r=0.5 has form factor r^2 / (r^2 + z^2) = 0.25 / 4.25 ≈ 0.05882.
  np.testing.assert_allclose(vals, 0.25 / 4.25, rtol=1e-2, atol=1e-3)


@wp.kernel
def _test_undistort_valid_kernel(
  k: lens_coefficients,
  pts: wp.array[wp.vec2],
  out_u: wp.array[wp.vec2],
  out_ok: wp.array[wp.int32],
):
  i = wp.tid()
  u, ok = camera.undistort_valid(k, pts[i][0], pts[i][1])
  out_u[i] = u
  out_ok[i] = 1 if ok else 0


@wp.kernel
def _test_cmj_lens_kernel(subdiv: wp.int32, out: wp.array[wp.vec2]):
  i = wp.tid()
  sx = i % subdiv
  sy = i // subdiv
  out[i] = camera._lens_sample_uv(17, 29, subdiv, sx, sy, wp.uint32(0))


def test_opencv_undistort_valid_rejects_fold_and_cmj_lens_stratified() -> None:
  """`undistort_valid` rejects folded corners (`dr_camera_distortion_16w`) and accepts inner points;
  `_lens_sample_uv` covers all `subdiv x subdiv` 2D strata once."""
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


@wp.kernel
def _unpack_one(arr: wp.array[wp.uint32], idx: int, out: wp.array[wp.vec3]):
  out[0] = unpack_unit(arr[idx])


def test_deformable_smooth_normals_dim2_and_dim3() -> None:
  """`DeformableBvhs` generates smooth packed octahedral corner normals for both dim=2 and dim=3."""
  sheet_v = np.array(
    [
      [-0.5, -0.5, 0.0],
      [0.0, -0.5, 0.25],
      [0.5, -0.5, 0.0],
      [-0.5, 0.5, 0.0],
      [0.0, 0.5, 0.25],
      [0.5, 0.5, 0.0],
    ],
    dtype=np.float32,
  )
  sheet_f = np.array([[0, 1, 3], [1, 4, 3], [1, 2, 4], [2, 5, 4]], dtype=np.int32)
  sheet_b = np.array([[0, 1], [1, 2], [2, 5], [5, 4], [4, 3], [3, 0]], dtype=np.int32)
  oct_v = np.array(
    [[0, 0, 1], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]],
    dtype=np.float32,
  ) * 0.3 + np.array([1.2, 0.0, 0.0], dtype=np.float32)
  oct_f = np.array(
    [
      [0, 1, 2],
      [0, 2, 3],
      [0, 3, 4],
      [0, 4, 1],
      [5, 2, 1],
      [5, 3, 2],
      [5, 4, 3],
      [5, 1, 4],
    ],
    dtype=np.int32,
  )
  verts = np.concatenate([sheet_v, oct_v])
  parts_spec = [
    Part(dim=2, vertadr=0, vertnum=len(sheet_v), radius=0.02, rgba=(0.8, 0.3, 0.2, 1.0), faces=sheet_f, borders=sheet_b),
    Part(dim=3, vertadr=len(sheet_v), vertnum=len(oct_v), radius=0.0, rgba=(0.2, 0.6, 0.8, 1.0), faces=oct_f),
  ]
  dev = wp.get_device("cpu")
  deforms = Deformables.create(parts_spec, verts, device=dev)
  bvhs = DeformableBvhs(deforms, 1, device=dev)
  from raywarp._base.records import record_field

  parts = bvhs.parts.numpy()
  normaladr = record_field(parts, "normaladr")
  assert int(normaladr[0]) == 0
  assert int(normaladr[1]) > 0
  packed = bvhs.normals.numpy()
  # Unpack corner normal of dim=3 octahedron apex (vertex 0): smooth normal should be (0, 0, 1).
  oct_adr = int(normaladr[1])
  tmp = wp.zeros(1, dtype=wp.vec3, device=dev)
  wp.launch(_unpack_one, dim=1, inputs=[bvhs.normals, oct_adr], outputs=[tmp], device=dev)
  np.testing.assert_allclose(tmp.numpy()[0], [0.0, 0.0, 1.0], atol=1e-2)
  assert len(packed) >= oct_adr + len(oct_f) * 3
