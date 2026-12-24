"""Kernels stay finite and exact at the edges: NaN, infinity, half floats, zero sizes, distance."""

from __future__ import annotations

import numpy as np
import warp as wp
from fixtures.poses import at

import raywarp as rw
from raywarp._base.types import ShapeType
from raywarp.core.kernels import display as display_lib
from raywarp.core.kernels import native, wf_common
from raywarp.core.kernels.abi import output_layout, structs
from raywarp.core.kernels.abi.output_layout import put1
from raywarp.core.kernels.abi.rays import frame_inverse
from raywarp.core.kernels.abi.structs import OutputArrays, OutputTable
from raywarp.core.kernels.abi.tables import in_table
from raywarp.core.outputs import bboxes as bboxes_lib
from raywarp.core.outputs import ground_truth
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.pipeline.worlds import tables as world_tables
from raywarp.core.post.grading import color as color_lib
from raywarp.core.shade.ao import contact as contact_lib
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import ltc
from raywarp.core.shade.materials import maps, octahedral
from raywarp.core.shade.materials import material as mat_lib
from raywarp.core.shade.materials import texture as mat_tex
from raywarp.core.shade.materials.octahedral import pack_unit, unpack_unit
from raywarp.core.trace.accel import meshes as accel_meshes
from raywarp.core.trace.accel import nodes as accel_nodes
from raywarp.core.trace.optix import instances as optix_instances
from raywarp.core.trace.optix.device import thin_fast_rich_programs
from raywarp.core.trace.rays import camera as camera_lib
from raywarp.integrations.isaaclab import session as isaac_session
from raywarp.scene.model.material import OpenPbrExtras


@wp.kernel(module="unique", enable_backward=False)
def _k_half_clamp(out: structs.OutputArrays):
  display_lib.store_hdr(out, 0, 0, wp.vec3(1.0e6, -1.0e6, 42.0))
  output_layout.put3(out, True, out.table.albedo, 0, 0, wp.vec3(2.0e5, -2.0e5, 1.5))
  output_layout.put2(out, True, out.table.uv, 0, 0, wp.vec2(9.0e4, -9.0e4))


@wp.kernel
def _decode_normals_kernel(
  packed: wp.array1d[wp.uint32],
  out: wp.array1d[wp.vec3],
):
  i = wp.tid()
  out[i] = octahedral.unpack_unit_or_zero(packed[i])


@wp.kernel
def _decode_tangents_kernel(
  packed: wp.array1d[wp.uint32],
  out: wp.array1d[wp.vec4],
):
  i = wp.tid()
  out[i] = octahedral.unpack_tangent(packed[i])


@wp.kernel
def _decode_uvs_kernel(
  packed: wp.array1d[wp.vec2s],
  uv_range: wp.vec4,
  out: wp.array1d[wp.vec2],
):
  i = wp.tid()
  out[i] = octahedral.unpack_uv(packed[i], uv_range)


@wp.kernel
def _test_ltc_ellipse_kernel(
  centers: wp.array[wp.vec3],
  v1s: wp.array[wp.vec3],
  v2s: wp.array[wp.vec3],
  out: wp.array[float],
):
  i = wp.tid()
  out[i] = ltc.ellipse_integral(centers[i], v1s[i], v2s[i])


@wp.kernel(module="unique", enable_backward=False)
def _test_quat_parity_kernel(
  mats: wp.array1d[wp.mat33],
  q_fast: wp.array1d[wp.quat],
  q_ref: wp.array1d[wp.quat],
):
  i = wp.tid()
  m = mats[i]
  q_fast[i] = camera_lib._quat_from_mat33(m)
  q_ref[i] = wp.quat_from_matrix(m)


@wp.kernel(module="unique", enable_backward=False)
def _test_slerp_pose_kernel(
  p0: wp.array1d[wp.vec3],
  r0: wp.array1d[wp.mat33],
  p1: wp.array1d[wp.vec3],
  r1: wp.array1d[wp.mat33],
  ts: wp.array1d[wp.float32],
  out_p: wp.array1d[wp.vec3],
  out_r: wp.array1d[wp.mat33],
):
  i = wp.tid()
  pos, rot = camera_lib.slerp_camera_pose(p0[i], r0[i], p1[i], r1[i], ts[i])
  out_p[i] = pos
  out_r[i] = rot


def _rot_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
  a = np.asarray(axis, np.float64)
  a = a / float(np.sqrt(np.sum(a * a)))
  c, s = np.cos(angle), np.sin(angle)
  x, y, z = a
  return np.array(
    [
      [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
      [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
      [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
    ],
    dtype=np.float32,
  )


CPU = wp.get_device("cpu")


@wp.kernel
def _test_pack_roundtrip_kernel(
  open_in: wp.array1d[wp.vec3],
  spr_in: wp.array1d[wp.float32],
  dir_in: wp.array1d[wp.vec3],
  coat_in: wp.array1d[wp.vec3],
  worlds_in: wp.array1d[wp.int32],
  cams_in: wp.array1d[wp.int32],
  open_out: wp.array1d[wp.vec3],
  spr_out: wp.array1d[wp.float32],
  dir_out: wp.array1d[wp.vec3],
  coat_out: wp.array1d[wp.vec3],
  worlds_out: wp.array1d[wp.int32],
  cams_out: wp.array1d[wp.int32],
):
  i = wp.tid()
  h = thin_fast_rich_programs.pack_rq_vec4h(open_in[i], spr_in[i])
  open_out[i] = thin_fast_rich_programs.unpack_rq_vec3(h)
  spr_out[i] = float(h[3])
  d_pk = pack_unit(dir_in[i])
  dir_out[i] = unpack_unit(d_pk)
  c_pk = thin_fast_rich_programs.pack_rq_rgb10a2(coat_in[i])
  coat_out[i] = thin_fast_rich_programs.unpack_rq_rgb10a2(c_pk)
  wc_pk = thin_fast_rich_programs.pack_rq_world_cam(worlds_in[i], cams_in[i])
  worlds_out[i] = int(wc_pk & wp.uint32(0x3FFFFF))
  cams_out[i] = int(wc_pk >> wp.uint32(22))


def _lin_to_srgb(x: np.ndarray) -> np.ndarray:
  c = np.clip(x, 0.0, 1.0)
  return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 1e-12), 1.0 / 2.4) - 0.055)


def test_fp16_depth_clamps_finite_hits_and_preserves_inf() -> None:
  """`put1` clamps finite float16 values to `[-65504, 65504]` while preserving `+inf`."""

  @wp.kernel(module="unique", enable_backward=False)
  def _k(out: OutputArrays, vals: wp.array1d[float]):
    i = wp.tid()
    put1(out, True, out.table.depth, 0, i, vals[i])

  with wp.ScopedDevice("cpu"):
    buf16 = wp.zeros((1, 4), dtype=wp.float16)
    out = OutputArrays()
    out.rows = 1
    out.row = 4
    out.table = OutputTable()
    out.table.depth = wp.uint64(buf16.ptr or 0)
    vals = wp.array(np.array([10.0, 70000.0, 100000.0, np.inf], dtype=np.float32), dtype=float)
    wp.launch(_k, dim=4, inputs=[out, vals])
    res = buf16.numpy()[0].astype(np.float32)
    assert np.isfinite(res[0]) and abs(res[0] - 10.0) < 0.05
    assert np.isfinite(res[1]) and res[1] == 65504.0
    assert np.isfinite(res[2]) and res[2] == 65504.0
    assert np.isinf(res[3]) and res[3] > 0.0


def test_pack_rgba_and_encode_display_clamp() -> None:
  """`pack_rgba` and `encode_display` clamp out-of-range / negative channels without wrapping."""

  @wp.kernel(module="unique", enable_backward=False)
  def _k(out_pack: wp.array1d[wp.uint32], out_enc: wp.array1d[wp.uint32]):
    out_pack[0] = color_lib.pack_rgba(300.0, -50.0, 128.0, 999.0)
    out_enc[0] = color_lib.encode_display(wp.vec3(5.0, -2.0, 0.0), 2.0)

  with wp.ScopedDevice("cpu"):
    op = wp.zeros(1, dtype=wp.uint32)
    oe = wp.zeros(1, dtype=wp.uint32)
    wp.launch(_k, dim=1, inputs=[op, oe])
    p_bytes = np.frombuffer(op.numpy().tobytes(), dtype=np.uint8)
    e_bytes = np.frombuffer(oe.numpy().tobytes(), dtype=np.uint8)
    assert p_bytes.tolist() == [255, 0, 128, 255]
    assert e_bytes.tolist() == [255, 0, 0, 255]


def test_zero_scale_frame_and_analytic_normal_finite() -> None:
  """Zero-scale `frame` and degenerate analytic primitive normals never produce NaN."""

  @wp.kernel(module="unique", enable_backward=False)
  def _k(out_inv: wp.array1d[wp.mat33], out_n: wp.array1d[wp.vec3]):
    zero_m = wp.mat33(0.0)
    out_inv[0] = frame_inverse(zero_m)
    out_n[0] = wf_common._analytic_normal_core(
      int(ShapeType.SPHERE),
      wp.vec3(1.0),
      wp.identity(n=3, dtype=float),
      wp.vec3(1.0),
      wp.vec3(1.0),
      wp.vec3(0.0),
      0.0,
      wp.uint32(0),
    )
    out_n[1] = wf_common._analytic_normal_core(
      int(ShapeType.PLANE), wp.vec3(0.0), zero_m, wp.vec3(1.0), wp.vec3(0.0), wp.vec3(0.0), 0.0, wp.uint32(0)
    )
    out_n[2] = wf_common._analytic_normal_core(
      int(ShapeType.CYLINDER),
      wp.vec3(0.0),
      wp.identity(n=3, dtype=float),
      wp.vec3(1.0),
      wp.vec3(0.0),
      wp.vec3(0.0),
      0.0,
      wp.uint32(0),
    )

  with wp.ScopedDevice("cpu"):
    out_inv = wp.zeros(1, dtype=wp.mat33)
    out_n = wp.zeros(3, dtype=wp.vec3)
    wp.launch(_k, dim=1, inputs=[out_inv, out_n])
    np.testing.assert_allclose(out_inv.numpy()[0], np.eye(3), atol=1e-6)
    norms = out_n.numpy()
    assert np.isfinite(norms).all()
    np.testing.assert_allclose(np.linalg.norm(norms, axis=1), 1.0, atol=1e-5)


def test_optix_instances_clamps_oob_mesh_id() -> None:
  """`gas_frame` and `_member_aabb` safely handle `meshid >= nmesh` without OOB reads."""

  @wp.kernel(module="unique", enable_backward=False)
  def _k(
    itype: wp.array1d[int],
    imesh: wp.array2d[int],
    lo: wp.array1d[wp.vec3],
    hi: wp.array1d[wp.vec3],
    ft: wp.array1d[wp.mat33],
    hf: wp.array1d[wp.vec3],
    out_lo: wp.array1d[wp.vec3],
  ):
    a, _b = optix_instances._member_aabb(
      itype, imesh, lo, hi, ft, hf, 0, 0, wp.vec3(1.0, 2.0, 3.0), wp.identity(n=3, dtype=float), wp.vec3(1.0)
    )
    out_lo[0] = a

  with wp.ScopedDevice("cpu"):
    itype = wp.array([int(ShapeType.MESH)], dtype=int)
    imesh = wp.array([[999]], dtype=int)  # OOB mesh id!
    lo = wp.array([wp.vec3(-1.0)], dtype=wp.vec3)
    hi = wp.array([wp.vec3(1.0)], dtype=wp.vec3)
    ft = wp.array([wp.mat33(np.eye(3, dtype=np.float32))], dtype=wp.mat33)
    hf = wp.zeros(1, dtype=wp.vec3)
    out_lo = wp.zeros(1, dtype=wp.vec3)
    wp.launch(_k, dim=1, inputs=[itype, imesh, lo, hi, ft, hf, out_lo])
    assert np.isfinite(out_lo.numpy()).all()


def test_half_float_stores_clamp_finite_values() -> None:
  """`store_hdr` and `put2`/`put3` clamp finite values to `[-65504, 65504]` before float16 cast."""
  hdr16 = wp.zeros((1, 1), dtype=wp.vec3h, device="cpu")
  alb16 = wp.zeros((1, 1), dtype=wp.vec3h, device="cpu")
  uv16 = wp.zeros((1, 1), dtype=wp.vec2h, device="cpu")
  out = structs.OutputArrays()
  out.bits = output_layout.OUT_HDR
  out.half = output_layout.OUT_HDR
  out.rows = 1
  out.row = 1
  out.table.hdr = wp.uint64(hdr16.ptr or 0)
  out.table.albedo = wp.uint64(alb16.ptr or 0)
  out.table.uv = wp.uint64(uv16.ptr or 0)
  wp.launch(_k_half_clamp, dim=1, inputs=[], outputs=[out], device="cpu")
  h = hdr16.numpy()[0, 0].astype(np.float32)
  a = alb16.numpy()[0, 0].astype(np.float32)
  u = uv16.numpy()[0, 0].astype(np.float32)
  assert np.all(np.isfinite(h)) and h[0] == 65504.0 and h[1] == -65504.0
  assert np.all(np.isfinite(a)) and a[0] == 65504.0 and a[1] == -65504.0
  assert np.all(np.isfinite(u)) and u[0] == 65504.0 and u[1] == -65504.0


def test_degenerate_uv_jacobian_and_triangle_frame_are_finite() -> None:
  """Collinear / degenerate UVs return zero tangent/bitangent and finite UV offsets, never NaN."""

  @wp.kernel
  def run(
    t_out: wp.array1d[wp.vec3],
    b_out: wp.array1d[wp.vec3],
    uv_out: wp.array1d[wp.vec2],
  ) -> None:
    t0, b0, _ = mat_tex.frame_from_uv_jacobian(
      wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0), wp.vec2(1.0, 1.0), wp.vec2(1.0, 1.0)
    )
    _uv, t1, b1, _ = mat_tex.triangle_frame(
      wp.vec3(1.0, 0.0, 0.0),
      wp.vec3(0.0, 1.0, 0.0),
      0.3,
      0.3,
      wp.vec2(0.5, 0.5),
      wp.vec2(0.5, 0.5),
      wp.vec2(0.5, 0.5),
      wp.vec2(1.0, 1.0),
    )
    t_out[0] = t0
    b_out[0] = b0
    t_out[1] = t1
    b_out[1] = b1
    # Collinear & huge tangents in surface_to_uv must return finite zero.
    uv_out[0] = maps.surface_to_uv(wp.vec3(1.0, 0.0, 0.0), t0, b0)
    uv_out[1] = maps.surface_to_uv(wp.vec3(1.0, 0.0, 0.0), wp.vec3(1.0e20, 0.0, 0.0), wp.vec3(1.0e20, 0.0, 0.0))

  t_out = wp.zeros(2, dtype=wp.vec3, device="cpu")
  b_out = wp.zeros(2, dtype=wp.vec3, device="cpu")
  uv_out = wp.zeros(2, dtype=wp.vec2, device="cpu")
  wp.launch(run, dim=1, inputs=[], outputs=[t_out, b_out, uv_out], device="cpu")
  assert np.isfinite(t_out.numpy()).all() and np.isfinite(b_out.numpy()).all()
  assert np.isfinite(uv_out.numpy()).all()
  np.testing.assert_array_equal(t_out.numpy(), 0.0)
  np.testing.assert_array_equal(b_out.numpy(), 0.0)
  np.testing.assert_array_equal(uv_out.numpy(), 0.0)


def test_coat_transmittance_zero_ior_is_finite() -> None:
  """`coat_transmittance` with `coat_ior == 0.0` clamps eta and never produces NaN."""

  @wp.kernel
  def run(out: wp.array1d[wp.vec3]) -> None:
    out[0] = mat_lib.coat_transmittance(wp.vec3(0.5, 0.8, 0.2), 0.0, 0.7, 0.5)

  out = wp.zeros(1, dtype=wp.vec3, device="cpu")
  wp.launch(run, dim=1, inputs=[], outputs=[out], device="cpu")
  assert np.isfinite(out.numpy()).all()


def test_quat_z2vec_mujoco_wxyz_convention() -> None:
  """`quat_z2vec` returns `(w, x, y, z)` so `quat_to_mat(quat_z2vec(v)) @ (0, 0, 1) == v / |v|` for
  `+z`, `-z`, zero, and arbitrary directions."""

  @wp.kernel
  def run(vecs: wp.array1d[wp.vec3], quats: wp.array1d[wp.quat], mapped: wp.array1d[wp.vec3]) -> None:
    i = wp.tid()
    q = accel_meshes.quat_z2vec(vecs[i])
    quats[i] = q
    mapped[i] = accel_meshes.quat_to_mat(q) @ wp.vec3(0.0, 0.0, 1.0)

  vecs = wp.array([(0, 0, 1), (0, 0, -1), (0, 0, 0), (1, 0, 0), (0, 1, -1)], dtype=wp.vec3, device="cpu")
  quats = wp.zeros(5, dtype=wp.quat, device="cpu")
  mapped = wp.zeros(5, dtype=wp.vec3, device="cpu")
  wp.launch(run, dim=5, inputs=[vecs], outputs=[quats, mapped], device="cpu")
  q_np, m_np = quats.numpy(), mapped.numpy()
  np.testing.assert_allclose(q_np[0], [1.0, 0.0, 0.0, 0.0], atol=1e-6)
  np.testing.assert_allclose(q_np[1], [0.0, 1.0, 0.0, 0.0], atol=1e-6)
  np.testing.assert_allclose(m_np[0], [0.0, 0.0, 1.0], atol=1e-6)
  np.testing.assert_allclose(m_np[1], [0.0, 0.0, -1.0], atol=1e-6)
  np.testing.assert_allclose(m_np[2], [0.0, 0.0, 1.0], atol=1e-6)
  np.testing.assert_allclose(m_np[3], [1.0, 0.0, 0.0], atol=1e-6)
  np.testing.assert_allclose(m_np[4], [0.0, np.sqrt(0.5), -np.sqrt(0.5)], atol=1e-6)


def test_degenerate_ellipsoid_distort_spherical_rect_and_oct_encode() -> None:
  """Zero-axis ellipsoid AO, zero radial denominator in `camera_lib.distort`, degenerate rect light
  in `spherical_rect`, and zero-vector `oct_encode` all stay finite with zero NaN."""

  @wp.kernel
  def run(
    ao_out: wp.array1d[float],
    inside_out: wp.array1d[int],
    dist_out: wp.array1d[wp.vec2],
    rect_out: wp.array1d[wp.vec3],
    oct_out: wp.array1d[wp.vec2],
  ) -> None:
    ao_out[0] = contact_lib._ellipsoid_occlusion_r(wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.5, 0.0, 0.5), 0.0)
    inside_out[0] = int(
      contact_lib._inside(wp.static(contact_lib.KIND_ELLIPSOID), wp.vec3(0.1, 0.0, 0.0), wp.vec3(0.5, 0.0, 0.5), 0.0)
    )
    k = camera_lib.lens_coefficients(0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    dist_out[0] = camera_lib.distort(k, 1.0, 0.0)
    sr = area_lights.spherical_rect(wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 2.0), wp.vec3(0.0), wp.vec3(0.0, 1.0, 0.0))
    rect_out[0] = area_lights.sample_rect(sr, wp.vec2(0.5, 0.5))
    oct_out[0] = octahedral.oct_encode(wp.vec3(0.0, 0.0, 0.0))

  ao_out = wp.zeros(1, dtype=float, device="cpu")
  inside_out = wp.zeros(1, dtype=int, device="cpu")
  dist_out = wp.zeros(1, dtype=wp.vec2, device="cpu")
  rect_out = wp.zeros(1, dtype=wp.vec3, device="cpu")
  oct_out = wp.zeros(1, dtype=wp.vec2, device="cpu")
  wp.launch(run, dim=1, inputs=[], outputs=[ao_out, inside_out, dist_out, rect_out, oct_out], device="cpu")
  assert float(ao_out.numpy()[0]) == 0.0
  assert int(inside_out.numpy()[0]) == 0
  assert np.isfinite(dist_out.numpy()).all()
  assert np.isfinite(rect_out.numpy()).all()
  np.testing.assert_array_equal(oct_out.numpy()[0], [0.0, 0.0])


def test_packed_normals_precision_and_zero_sentinel() -> None:
  """Uint32 octahedral normals round-trip within < 2e-4 rad and preserve exact zero sentinel."""
  rng = np.random.default_rng(7)
  n = 2048
  vecs = rng.normal(size=(n, 3)).astype(np.float32)
  vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
  # Include axis poles and explicit zero sentinels.
  special = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
    dtype=np.float32,
  )
  all_vecs = np.vstack([special, vecs])
  packed = octahedral.pack_normals_host(all_vecs)
  assert packed.dtype == np.uint32
  assert packed.nbytes == all_vecs.shape[0] * 4
  assert int(packed[0]) == octahedral.PACKED_ZERO

  d_in = wp.array(packed, dtype=wp.uint32, device="cpu")
  d_out = wp.empty(len(all_vecs), dtype=wp.vec3, device="cpu")
  wp.launch(_decode_normals_kernel, dim=len(all_vecs), inputs=[d_in], outputs=[d_out], device="cpu")
  decoded = host_copy(d_out)

  np.testing.assert_array_equal(decoded[0], np.zeros(3, dtype=np.float32))
  # Compute angle in float64 via chord length (float32 arccos loses precision near 1.0).
  diff = all_vecs[1:].astype(np.float64) - decoded[1:].astype(np.float64)
  angles = 2.0 * np.arcsin(np.clip(0.5 * np.linalg.norm(diff, axis=1), 0.0, 1.0))
  assert float(angles.max()) < 2.0e-4


def test_packed_tangents_precision_handedness_and_zero_sentinel() -> None:
  """Uint32 octahedral tangents + 1-bit handedness round-trip within < 2e-4 rad with exact sign."""
  rng = np.random.default_rng(11)
  n = 2048
  xyz = rng.normal(size=(n, 3)).astype(np.float32)
  xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
  sign = np.where(rng.random(n) > 0.5, 1.0, -1.0).astype(np.float32)
  tangs = np.column_stack([xyz, sign])
  zero = np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
  all_tangs = np.vstack([zero, tangs])

  packed = octahedral.pack_tangents_host(all_tangs)
  assert packed.dtype == np.uint32
  assert packed.nbytes == all_tangs.shape[0] * 4
  assert (int(packed[0]) & 0xFFFF) == 0x8000
  assert (int(packed[1]) & 0xFFFF) == 0x8000

  d_in = wp.array(packed, dtype=wp.uint32, device="cpu")
  d_out = wp.empty(len(all_tangs), dtype=wp.vec4, device="cpu")
  wp.launch(_decode_tangents_kernel, dim=len(all_tangs), inputs=[d_in], outputs=[d_out], device="cpu")
  decoded = host_copy(d_out)

  np.testing.assert_array_equal(decoded[:2, :3], np.zeros((2, 3), dtype=np.float32))
  diff = all_tangs[2:, :3].astype(np.float64) - decoded[2:, :3].astype(np.float64)
  angles = 2.0 * np.arcsin(np.clip(0.5 * np.linalg.norm(diff, axis=1), 0.0, 1.0))
  assert float(angles.max()) < 2.0e-4
  np.testing.assert_array_equal(decoded[2:, 3], all_tangs[2:, 3])


def test_packed_uvs_precision_unit_and_tiled_ranges() -> None:
  """Affine int16 UVs preserve < 1e-4 error on [0, 1] and < 2e-3 error across [-64, 64]."""
  rng = np.random.default_rng(19)
  uv_unit = rng.uniform(0.0, 1.0, size=(512, 2)).astype(np.float32)
  uv_tiled = rng.uniform(-64.0, 64.0, size=(512, 2)).astype(np.float32)
  uvs = np.vstack([uv_unit, uv_tiled])
  spans = [(0, 512), (512, 512)]

  packed, ranges = octahedral.pack_uvs_host(uvs, spans)
  assert packed.dtype == np.int16
  assert packed.shape == (1024, 2)
  assert packed.nbytes == 1024 * 4

  for (start, count), rng4, tol in zip(spans, ranges, (1.0e-4, 2.0e-3), strict=True):
    d_in = wp.array(packed[start : start + count], dtype=wp.vec2s, device="cpu")
    d_out = wp.empty(count, dtype=wp.vec2, device="cpu")
    wp.launch(
      _decode_uvs_kernel,
      dim=count,
      inputs=[d_in, wp.vec4(*rng4.tolist())],
      outputs=[d_out],
      device="cpu",
    )
    decoded = host_copy(d_out)
    err = float(np.max(np.abs(decoded - uvs[start : start + count])))
    assert err < tol


def test_uploaded_mesh_uses_12_bytes_per_vertex() -> None:
  """Uploaded mesh normal/tangent/texcoord buffers use 4 + 4 + 4 = 12 B/vert (3x reduction)."""
  n = 32
  theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False, dtype=np.float32)
  verts = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(n, dtype=np.float32)])
  verts = np.vstack([np.array([[0.0, 0.0, 0.0]], dtype=np.float32), verts])
  faces = np.array([[0, 1 + i, 1 + (i + 1) % n] for i in range(n)], dtype=np.int32)
  normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(verts), 1))
  uvs = np.column_stack([verts[:, 0] * 10.0, verts[:, 1] * 10.0]).astype(np.float32)

  b = rw.SceneBuilder()
  mat = b.add_material(
    rw.Material(
      base_color=(0.7, 0.4, 0.3),
      specular_roughness=0.5,
      coat_weight=0.5,
      extras=OpenPbrExtras(specular_roughness_anisotropy=0.5),
    )
  )
  mesh = b.add_mesh(verts, faces, normals=normals, uvs=uvs)
  b.add_instance("mesh", material=mat, mesh=mesh, xform=at((0.0, 0.0, 0.0)))
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=2.0, xform=at((0.0, 0.0, 5.0))))
  b.add_camera("cam", rw.scene.Camera(xform=at((0.0, 0.0, 3.0))))
  sc = b.build()

  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(sc)
  assert gpu.meshes.normal.dtype == wp.uint32
  assert gpu.meshes.texcoord.dtype == wp.vec2s
  assert gpu.layers is not None and gpu.layers.mesh_tangent is not None
  assert gpu.layers.mesh_tangent.dtype == np.uint32
  b_normal = gpu.meshes.normal.capacity // len(gpu.meshes.normal)
  b_uv = gpu.meshes.texcoord.capacity // len(gpu.meshes.texcoord)
  b_tangent = gpu.layers.mesh_tangent.itemsize
  assert (b_normal, b_uv, b_tangent) == (4, 4, 4)
  assert b_normal + b_uv + b_tangent == 12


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


def test_quat_from_mat33_and_slerp_parity() -> None:
  """Constant-index Shepperd helper matches `wp.quat_from_matrix` across all 4 branches."""
  rng = np.random.default_rng(42)
  # Exercise all 4 Shepperd branches: tr >= 0, m00 max, m11 max, m22 max, plus random SO(3).
  rot_list = [
    np.eye(3, dtype=np.float32),
    _rot_axis_angle(np.array([1.0, 0.0, 0.0]), np.pi),
    _rot_axis_angle(np.array([0.0, 1.0, 0.0]), np.pi),
    _rot_axis_angle(np.array([0.0, 0.0, 1.0]), np.pi),
    _rot_axis_angle(np.array([1.0, 0.2, -0.1]), np.pi - 0.05),
    _rot_axis_angle(np.array([-0.1, 1.0, 0.2]), np.pi - 0.05),
    _rot_axis_angle(np.array([0.2, -0.1, 1.0]), np.pi - 0.05),
  ]
  for _ in range(48):
    axis = rng.normal(size=3)
    angle = float(rng.uniform(0.0, np.pi))
    rot_list.append(_rot_axis_angle(axis, angle))
  mats = np.stack(rot_list, axis=0)
  n = len(rot_list)

  d_mats = wp.array(mats, dtype=wp.mat33, device="cpu")
  d_fast = wp.zeros(n, dtype=wp.quat, device="cpu")
  d_ref = wp.zeros(n, dtype=wp.quat, device="cpu")
  wp.launch(_test_quat_parity_kernel, dim=n, inputs=[d_mats], outputs=[d_fast, d_ref], device="cpu")

  qf = d_fast.numpy()
  qr = d_ref.numpy()
  dots = np.abs(np.sum(qf * qr, axis=1))
  assert np.all(dots > 1.0 - 1.0e-5), f"min |dot| = {dots.min()}"

  # Also verify slerp_camera_pose endpoints and midpoint orthonormality.
  p0 = wp.array(np.zeros((3, 3), np.float32), dtype=wp.vec3, device="cpu")
  p1 = wp.array(np.tile(np.array([[2.0, -4.0, 6.0]], np.float32), (3, 1)), dtype=wp.vec3, device="cpu")
  r0 = wp.array(np.tile(np.eye(3, dtype=np.float32), (3, 1, 1)), dtype=wp.mat33, device="cpu")
  r_end = _rot_axis_angle(np.array([0.0, 1.0, 0.0]), np.pi * 0.75)
  r1 = wp.array(np.tile(r_end, (3, 1, 1)), dtype=wp.mat33, device="cpu")
  ts = wp.array(np.array([0.0, 0.5, 1.0], np.float32), dtype=wp.float32, device="cpu")
  out_p = wp.zeros(3, dtype=wp.vec3, device="cpu")
  out_r = wp.zeros(3, dtype=wp.mat33, device="cpu")
  wp.launch(_test_slerp_pose_kernel, dim=3, inputs=[p0, r0, p1, r1, ts], outputs=[out_p, out_r], device="cpu")

  op = out_p.numpy()
  or_ = out_r.numpy()
  np.testing.assert_allclose(op[0], [0.0, 0.0, 0.0], atol=1e-6)
  np.testing.assert_allclose(op[1], [1.0, -2.0, 3.0], atol=1e-6)
  np.testing.assert_allclose(op[2], [2.0, -4.0, 6.0], atol=1e-6)
  np.testing.assert_allclose(or_[0], np.eye(3), atol=1e-5)
  np.testing.assert_allclose(or_[2], r_end, atol=1e-5)
  np.testing.assert_allclose(or_[1] @ or_[1].T, np.eye(3), atol=1e-5)


def test_in_table_and_null_mesh_handle_guards() -> None:
  """`in_table(0, 0) == -1`, `in_table(-1, 5) == -1`, and NULL mesh handle `0` returns clean miss
  in `nodes`, `meshes`, `ground_truth`, and `bboxes`."""

  @wp.kernel(module="unique", module_options={"extra_build_options": accel_nodes.BUILD_OPTIONS})
  def _probe(
    mesh_ids: wp.array1d[wp.uint64],
    mesh_nodes: wp.array1d[wp.uint64],
    out_i: wp.array1d[int],
    out_f: wp.array1d[float],
  ):
    out_i[0] = in_table(0, 0)
    out_i[1] = in_table(-1, 5)
    out_i[2] = in_table(2, 5)
    out_i[3] = in_table(9, 5)
    d, _n, _u, _v, _f, _m = accel_meshes.ray_mesh_with_bvh(
      mesh_ids,
      mesh_nodes,
      0,
      wp.vec3(0.0),
      wp.identity(3, dtype=float),
      wp.vec3(0.0, 0.0, 1.0),
      wp.vec3(0.0, 0.0, -1.0),
      10.0,
      False,
      wp.uint64(0),
    )
    out_f[0] = d
    any_hit = accel_meshes.ray_mesh_with_bvh_anyhit(
      mesh_ids,
      mesh_nodes,
      0,
      wp.vec3(0.0),
      wp.identity(3, dtype=float),
      wp.vec3(0.0, 0.0, 1.0),
      wp.vec3(0.0, 0.0, -1.0),
      10.0,
      wp.uint64(0),
    )
    out_i[4] = 1 if any_hit else 0
    q = native.mesh_closest(
      wp.uint64(0), wp.uint64(0), wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, -1.0), 10.0, -1, False, wp.uint64(0)
    )
    out_f[1] = q.t
    out_i[5] = (
      1
      if native.mesh_any(wp.uint64(0), wp.uint64(0), wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, -1.0), 10.0, -1, wp.uint64(0))
      else 0
    )

  mesh_ids = wp.zeros(1, dtype=wp.uint64, device=CPU)
  mesh_nodes = wp.zeros(1, dtype=wp.uint64, device=CPU)
  out_i = wp.zeros(6, dtype=int, device=CPU)
  out_f = wp.zeros(2, dtype=float, device=CPU)
  wp.launch(_probe, dim=1, inputs=[mesh_ids, mesh_nodes], outputs=[out_i, out_f], device=CPU)
  vals_i = out_i.numpy().tolist()
  vals_f = out_f.numpy().tolist()
  assert vals_i == [-1, -1, 2, 4, 0, 0]
  assert vals_f == [-1.0, -1.0]

  # An empty mesh box in ground_truth._local_box, and _hit_prepared_instance without a BVH.
  @wp.kernel(module="unique")
  def _probe_gt_bbox(
    inst: ground_truth.Instances,
    blas: bboxes_lib._BlasTable,
    out_ok: wp.array1d[int],
  ):
    lo, hi = ground_truth._local_box(inst, 0, 0)
    hit_mesh = bboxes_lib._hit_prepared_instance(
      wp.static(int(ShapeType.MESH)),
      wp.vec3(0.0),
      wp.identity(3, dtype=float),
      wp.identity(3, dtype=float),
      1.0,
      wp.vec3(1.0),
      0,
      blas,
      wp.vec3(0.0, 0.0, 1.0),
      wp.vec3(0.0, 0.0, -1.0),
      10.0,
    )
    hit_hf = bboxes_lib._hit_prepared_instance(
      wp.static(int(ShapeType.HFIELD)),
      wp.vec3(0.0),
      wp.identity(3, dtype=float),
      wp.identity(3, dtype=float),
      1.0,
      wp.vec3(1.0),
      0,
      blas,
      wp.vec3(0.0, 0.0, 1.0),
      wp.vec3(0.0, 0.0, -1.0),
      10.0,
    )
    out_ok[0] = 1 if (lo == wp.vec3(0.0) and hi == wp.vec3(0.0) and not hit_mesh and not hit_hf) else 0

  inst = ground_truth.Instances()
  inst.shape = wp.array([int(ShapeType.MESH)], dtype=int, device=CPU)
  inst.size = wp.ones((1, 1), dtype=wp.vec3, device=CPU)
  inst.mesh = wp.zeros((1, 1), dtype=int, device=CPU)
  inst.mesh_centre = wp.zeros(0, dtype=wp.vec3, device=CPU)
  inst.mesh_half = wp.zeros(0, dtype=wp.vec3, device=CPU)
  inst.hfield_half = wp.zeros(0, dtype=wp.vec3, device=CPU)
  inst.pose_slot = wp.zeros(1, dtype=int, device=CPU)
  inst.pos = wp.zeros((1, 1), dtype=wp.vec3, device=CPU)
  inst.rot = wp.zeros((1, 1), dtype=wp.mat33, device=CPU)
  inst.shared_pos = wp.zeros(1, dtype=wp.vec3, device=CPU)
  inst.shared_rot = wp.zeros(1, dtype=wp.mat33, device=CPU)
  inst.compact = False

  blas = bboxes_lib._BlasTable()
  blas.mesh_bvh = wp.zeros(1, dtype=wp.uint64, device=CPU)
  blas.hfield_bvh = wp.zeros(1, dtype=wp.uint64, device=CPU)

  out_ok = wp.zeros(1, dtype=int, device=CPU)
  wp.launch(_probe_gt_bbox, dim=1, inputs=[inst, blas], outputs=[out_ok], device=CPU)
  assert int(out_ok.numpy()[0]) == 1


def test_raw_ptr_views_retain_owner_reference() -> None:
  """`worlds/tables._components` and `isaaclab/session.flat`/`column` attach `_ref` to keep the
  parent allocation alive."""
  src = wp.ones((2, 4), dtype=wp.vec3, device=CPU)
  comp = world_tables._components(src)
  assert comp._ref is src

  arr = wp.ones((2, 2, 4, 4), dtype=wp.vec3, device=CPU)
  f = isaac_session.flat(arr, wp.vec3, 4)
  assert f._ref is arr
  col = isaac_session.column(arr, wp.vec3, 2, 2, 1)
  assert col._ref is arr


def test_compact_queue_fp16_oct_rgb10a2_roundtrip():
  """`vec4h` HDR + snorm16 octahedral dir + `RGB10A2` coat weight + `world_cam` packing meet strict
  `< 1e-4` sRGB MAE and preserve high-chroma HDR without RGB9E5 channel wipeout."""
  rng = np.random.default_rng(42)
  n = 4096
  open_np = np.power(10.0, rng.uniform(-4.0, 2.0, size=(n, 3))).astype(np.float32)
  # High-chroma HDR stress sample where RGB9E5 wipes out G/B channels:
  open_np[0] = np.array([50.0, 0.05, 0.05], dtype=np.float32)
  spr_np = rng.uniform(0.0, 1.5, size=(n,)).astype(np.float32)
  raw_d = rng.normal(size=(n, 3)).astype(np.float32)
  dir_np = raw_d / np.maximum(np.linalg.norm(raw_d, axis=1, keepdims=True), 1e-6)
  coat_np = rng.uniform(0.0, 1.0, size=(n, 3)).astype(np.float32)
  worlds_np = rng.integers(0, 65536, size=(n,), dtype=np.int32)
  cams_np = rng.integers(0, 16, size=(n,), dtype=np.int32)

  open_out = wp.zeros(n, dtype=wp.vec3, device=CPU)
  spr_out = wp.zeros(n, dtype=wp.float32, device=CPU)
  dir_out = wp.zeros(n, dtype=wp.vec3, device=CPU)
  coat_out = wp.zeros(n, dtype=wp.vec3, device=CPU)
  worlds_out = wp.zeros(n, dtype=wp.int32, device=CPU)
  cams_out = wp.zeros(n, dtype=wp.int32, device=CPU)

  wp.launch(
    _test_pack_roundtrip_kernel,
    dim=n,
    inputs=[
      wp.array(open_np, dtype=wp.vec3, device=CPU),
      wp.array(spr_np, dtype=wp.float32, device=CPU),
      wp.array(dir_np, dtype=wp.vec3, device=CPU),
      wp.array(coat_np, dtype=wp.vec3, device=CPU),
      wp.array(worlds_np, dtype=wp.int32, device=CPU),
      wp.array(cams_np, dtype=wp.int32, device=CPU),
    ],
    outputs=[open_out, spr_out, dir_out, coat_out, worlds_out, cams_out],
    device=CPU,
  )

  o_rt = open_out.numpy()
  srgb_mae = float(np.mean(np.abs(_lin_to_srgb(o_rt) - _lin_to_srgb(open_np))))
  assert srgb_mae < 1e-4, f"FP16 vec4h sRGB MAE too high: {srgb_mae}"
  np.testing.assert_allclose(o_rt[0], open_np[0], rtol=1e-3, atol=1e-4)

  d_rt = dir_out.numpy()
  ang_err = np.arccos(np.clip(np.sum(d_rt * dir_np, axis=1), -1.0, 1.0))
  assert float(np.mean(ang_err)) < 1e-4
  assert float(np.max(ang_err)) < 2e-3

  c_rt = coat_out.numpy()
  assert float(np.max(np.abs(c_rt - coat_np))) <= (0.5 / 1023.0) + 1e-6

  np.testing.assert_array_equal(worlds_out.numpy(), worlds_np)
  np.testing.assert_array_equal(cams_out.numpy(), cams_np)
