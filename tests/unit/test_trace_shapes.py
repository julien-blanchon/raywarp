"""Rays against shapes and their boxes: accuracy far away, ties, degenerate and moving geometry."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import warp as wp
from conftest import NO_GI
from fixtures.poses import at, look_at

import raywarp as rw
from raywarp._base.types import ShapeType
from raywarp.core.kernels.abi.rays import FLEX_HIT, Hit, no_hit
from raywarp.core.pipeline.gpu_scene.deformables import CLOSED_SURFACE, THICK_SURFACE, Deformables, Part
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.shade.lights import punctual as punctual_lib
from raywarp.core.shade.lights import visible as visible_lights
from raywarp.core.shade.materials.octahedral import unpack_unit
from raywarp.core.trace import omm_sources
from raywarp.core.trace.accel import bounds, instances, lbvh, ordered, primitives, query, reach
from raywarp.core.trace.accel import nodes as accel_nodes
from raywarp.core.trace.accel.deformable_bvh import DeformableBvhs
from raywarp.core.trace.accel.packed import PackedNodes
from raywarp.core.trace.optix import api
from raywarp.core.trace.optix import gas as optix_gas
from raywarp.core.trace.optix import instances as optix_instances
from raywarp.core.trace.optix.device import trace as rt_trace
from raywarp.scene import Light
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model.material import Material, RaywarpExt
from raywarp.scene.model.scene import Camera
from raywarp.scene.model.types import AlphaMode, InstanceKind, Slot, TextureRef


@wp.kernel(module="unique", enable_backward=False)
def _k_far_primitives(out: wp.array1d[float]):
  pos = wp.vec3(0.0, 0.0, 0.0)
  mat = wp.identity(n=3, dtype=float)
  size = wp.vec3(0.002, 0.5, 0.002)  # 2mm radius cable/rod
  pnt = wp.vec3(80.0, 0.0, 0.0)
  vec = wp.vec3(-1.0, 0.0, 0.0)
  d_cap, _ = primitives.ray_capsule(pos, mat, size, pnt, vec)
  d_cyl, _ = primitives.ray_cylinder(pos, mat, size, pnt, vec)
  d_ell, _ = primitives.ray_ellipsoid(pos, mat, wp.vec3(0.002, 0.002, 0.5), pnt, vec)
  out[0] = d_cap
  out[1] = d_cyl
  out[2] = d_ell


@wp.kernel(module="unique", enable_backward=False)
def _k_closer_and_plane_tie(out: wp.array1d[int]):
  # 1. max_dist=0 (invalid fisheye/bundle pixel) must reject hit at dist=1e-7.
  best0 = no_hit(0.0)
  cand0 = Hit()
  cand0.instance_id = 3
  cand0.dist = 1.0e-7
  instances.closer(best0, cand0)
  out[0] = best0.instance_id

  # 2. Hit slightly past max_dist=10.0 must be rejected when best is still a miss.
  best1 = no_hit(10.0)
  cand1 = Hit()
  cand1.instance_id = 5
  cand1.dist = 10.0 + 5.0e-6
  instances.closer(best1, cand1)
  out[1] = best1.instance_id

  # 3. FLEX_HIT (-2) ties with plane (instance 0): plane wins in both closer() and plane_or_hit().
  flex = Hit()
  flex.instance_id = wp.static(FLEX_HIT)
  flex.dist = 5.0
  plane = Hit()
  plane.instance_id = 0
  plane.dist = 5.0
  best2 = flex
  instances.closer(best2, plane)
  out[2] = best2.instance_id
  out[3] = query.plane_or_hit(plane, flex).instance_id


@wp.kernel(enable_backward=False)
def _query_under_root(
  bvh_id: wp.uint64,
  roots: wp.array1d[int],
  group_size: int,
  lower: wp.array1d[wp.vec3],
  upper: wp.array1d[wp.vec3],
  found_out: wp.array1d[int],
):
  """1 where item i is found under its world root (and no other world's item is returned)."""
  i = wp.tid()
  query = wp.bvh_query_aabb(bvh_id, lower[i], upper[i], roots[i // group_size])
  k = int(0)
  while wp.bvh_query_next(query, k):
    if k == i:
      found_out[i] = 1
    if k // group_size != i // group_size:
      found_out[i] = -1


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


@wp.kernel(module="unique", enable_backward=False)
def _test_bounds_kernel(
  gtypes: wp.array1d[int],
  pos: wp.array1d[wp.vec3],
  rot: wp.array1d[wp.mat33],
  size: wp.array1d[wp.vec3],
  lo_out: wp.array1d[wp.vec3],
  hi_out: wp.array1d[wp.vec3],
):
  i = wp.tid()
  lo, hi = bounds.world_aabb(gtypes[i], pos[i], rot[i], size[i])
  lo_out[i] = lo
  hi_out[i] = hi


@wp.kernel(module="unique", enable_backward=False, module_options={"extra_build_options": accel_nodes.BUILD_OPTIONS})
def _test_ordered_ref_roundtrip(
  halves: wp.uint64,
  lefts: wp.array1d[int],
  rights: wp.array1d[int],
  leaves: wp.array1d[int],
  slots: wp.array1d[int],
  out_left: wp.array1d[int],
  out_right: wp.array1d[int],
  out_leaf: wp.array1d[int],
):
  i = wp.tid()
  ref = accel_nodes.pack_ordered_ref(lefts[i], rights[i], leaves[i], slots[i])
  out_left[i] = accel_nodes.ordered_ref_left(halves, ref)
  out_right[i] = accel_nodes.ordered_ref_right(halves, ref)
  out_leaf[i] = accel_nodes.ordered_ref_leaf(ref)


@wp.kernel(module="unique", enable_backward=False, module_options={"extra_build_options": accel_nodes.BUILD_OPTIONS})
def _walk_all_ordered(tree_id: wp.uint64, h_ptr: wp.uint64, counts: wp.array1d[int]):
  c = ordered.Cursor()
  s = ordered.NearStack()
  org = wp.vec3(-10.0, 0.5, 0.5)
  rcp = accel_nodes.reciprocal(wp.vec3(1.0, 0.0, 0.0))
  ordered.start_ordered(c, tree_id, h_ptr, 0, org, rcp, 100.0)
  p = ordered.next_ordered(c, s, org, rcp, 100.0)
  while p >= 0:
    counts[p] += 1
    p = ordered.next_ordered(c, s, org, rcp, 100.0)


@wp.kernel
def _unpack_one(arr: wp.array[wp.uint32], idx: int, out: wp.array[wp.vec3]):
  out[0] = unpack_unit(arr[idx])


CPU = wp.get_device("cpu")


def test_ray_sphere_far_distance_no_cancellation() -> None:
  """Shifted discriminant in `ray_sphere` hits a 1 m sphere from 10 km accurately in float32."""

  @wp.kernel(module="unique", enable_backward=False)
  def _k(out_t: wp.array1d[float], out_n: wp.array1d[wp.vec3]):
    t, n = primitives.ray_sphere(wp.vec3(0.0, 0.0, 0.0), 1.0, wp.vec3(0.0, 0.0, 10000.0), wp.vec3(0.0, 0.0, -1.0))
    out_t[0] = t
    out_n[0] = n

  with wp.ScopedDevice("cpu"):
    out_t = wp.zeros(1, dtype=float)
    out_n = wp.zeros(1, dtype=wp.vec3)
    wp.launch(_k, dim=1, inputs=[out_t, out_n])
    assert out_t.numpy()[0] == pytest.approx(9999.0, abs=1e-3)
    np.testing.assert_allclose(out_n.numpy()[0], [0.0, 0.0, 1.0], atol=1e-5)


def test_empty_zero_vertex_mesh_gas_inputs() -> None:
  """`optix/gas.py::_mesh_inputs` handles a 0-vertex / 0-face mesh without crashing."""

  class _EmptyMeshes:
    def __init__(self) -> None:
      self.points = [np.zeros((0, 3), dtype=np.float32)]
      self.faces = [np.zeros((0, 3), dtype=np.int32)]
      self.vertadr = wp.array([0], dtype=int, device="cpu")
      self.faceadr = wp.array([0], dtype=int, device="cpu")
      self.face = wp.zeros(1, dtype=wp.vec3i, device="cpu")

  from raywarp.core.pipeline.gpu_scene.gpu_scene import Meshes

  with wp.ScopedDevice("cpu"):
    rot = np.eye(3, dtype=np.float32)[None]
    inputs, gas_of, lo, hi = optix_gas._mesh_inputs(
      cast("Meshes[int, int, int]", _EmptyMeshes()), rot, nmesh=1, used=None, has_box=False, device=wp.get_device("cpu")
    )
    assert len(inputs) == 1
    assert int(gas_of[0]) == 0
    np.testing.assert_array_equal(lo[0], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(hi[0], [0.0, 0.0, 0.0])


def test_omm_sources_allowed_blocks_per_world_mesh_and_tex_variation() -> None:
  """`omm_sources.allowed` returns False for `PerWorld(mesh=...)` and `tex_variation` /
  `tex_uniform`."""
  assert "material.tex_variation" in omm_sources.TABLES
  assert "material.tex_uniform" in omm_sources.TABLES
  b = rw.SceneBuilder()
  tex = b.add_texture(b.add_image(np.full((4, 4, 4), 128, dtype=np.uint8)))
  m0 = b.add_material(
    Material(
      base_color=(1.0, 1.0, 1.0),
      textures=((Slot.BASE_COLOR, TextureRef(texture=tex)), (Slot.GEOMETRY_OPACITY, TextureRef(texture=tex, channel=3))),
      ext=RaywarpExt(alpha_mode=AlphaMode.MASK, alpha_cutoff=0.5),
    )
  )
  mesh = b.add_mesh(
    np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
    np.array([[0, 1, 2]], dtype=np.int32),
    uvs=np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32),
  )
  b.add_instance("mesh", mesh=mesh, xform=at((0.0, 0.0, -3.0)), material=m0, path="leaf")
  b.add_camera("cam", Camera(xform=at((0.0, 0.0, 0.0))))
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(b.build())
    with rw.Renderer(gpu, nworld=2, resolution=(8, 8), per_world=rw.PerWorld(mesh=["leaf"])) as r_mesh:
      assert not omm_sources.allowed(r_mesh.context())
    with rw.Renderer(gpu, nworld=2, resolution=(8, 8), per_world=rw.PerWorld(material=["tex_variation"])) as r_tv:
      assert not omm_sources.allowed(r_tv.context())


def test_far_thin_primitives_no_float32_cancellation() -> None:
  """Thin 2mm-radius capsule, cylinder, and ellipsoid at 80m must hit accurately without float32
  `b^2 - a*c` catastrophic cancellation."""
  out = wp.zeros(3, dtype=float, device="cpu")
  wp.launch(_k_far_primitives, dim=1, inputs=[], outputs=[out], device="cpu")
  d_cap, d_cyl, d_ell = out.numpy().tolist()
  for name, d in (("capsule", d_cap), ("cylinder", d_cyl), ("ellipsoid", d_ell)):
    assert d > 0.0, f"{name} vanished at 80m (d={d})"
    assert abs(d - (80.0 - 0.002)) < 1.0e-3, f"{name} bad distance: {d}"


def test_closer_strict_max_dist_and_flex_tie_break() -> None:
  """`closer()` rejects hits past `max_dist` (including `max_dist == 0`) when no hit has been found
  yet, and `plane_or_hit()` matches `closer()` on `FLEX_HIT` ties."""
  out = wp.zeros(4, dtype=int, device="cpu")
  wp.launch(_k_closer_and_plane_tie, dim=1, inputs=[], outputs=[out], device="cpu")
  r = out.numpy().tolist()
  assert r[0] == -1, f"max_dist=0 accepted hit {r[0]}"
  assert r[1] == -1, f"hit past max_dist accepted {r[1]}"
  assert r[2] == 0 and r[3] == 0, f"FLEX_HIT tie mismatch: closer={r[2]}, plane_or_hit={r[3]}"


def test_tube_distance_hits_far_inner_wall_through_open_end() -> None:
  """A ray entering an open cylinder end whose near root falls outside `[-half, half]` hits the far
  inner cylinder wall `t1` instead of missing."""

  @wp.kernel
  def run(out: wp.array1d[float]) -> None:
    light = punctual_lib.Light()
    light.pos = wp.vec3(0.0, 0.0, 0.0)
    light.axis_x = wp.vec3(0.0, 0.0, 1.0)
    light.radius = 1.0
    light.half = wp.vec2(1.0, 0.0)
    # Start outside the +z open cap at (0.5, 0, 2.0), aimed obliquely through the opening toward
    # the far inner wall at (-1, 0, 0): near root has z > 1, far root lands inside [-1, 1].
    origin = wp.vec3(0.5, 0.0, 2.0)
    direction = wp.normalize(wp.vec3(-1.5, 0.0, -2.0))
    out[0] = visible_lights._tube_distance(light, origin, direction)

  out = wp.zeros(1, dtype=float, device="cpu")
  wp.launch(run, dim=1, inputs=[], outputs=[out], device="cpu")
  assert float(out.numpy()[0]) > 0.0


def test_write_world_fused_mixed_matches_unfused_bit_exact() -> None:
  """The one launch that writes a world's OptiX tables gives the bytes of one launch per table, for
  all kinds of shapes, hidden and out-of-reach ones among them."""
  nworld = 3
  # 2 tris (boxes), 2 curves (sphere, capsule), 2 custom prims (ellipsoid, cylinder) -> 6 instances.
  types_list = [
    int(ShapeType.BOX),
    int(ShapeType.BOX),
    int(ShapeType.SPHERE),
    int(ShapeType.CAPSULE),
    int(ShapeType.ELLIPSOID),
    int(ShapeType.CYLINDER),
  ]
  ninst = len(types_list)
  ntri, ncurve, nprim = 2, 2, 2

  instance_type = wp.array(types_list, dtype=int, device="cpu")
  instance_mesh = wp.zeros((1, ninst), dtype=int, device="cpu")
  instance_material = wp.full((1, ninst), -1, dtype=int, device="cpu")
  instance_size = wp.array(
    [[[0.4, 0.5, 0.3], [0.2, 0.2, 0.2], [0.25, 0.0, 0.0], [0.15, 0.5, 0.0], [0.3, 0.2, 0.4], [0.2, 0.6, 0.0]]],
    dtype=wp.vec3,
    device="cpu",
  )
  # Hide instance 1 via alpha=0.
  instance_color = wp.array(
    [[[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0], *([[1.0, 1.0, 1.0, 1.0]] * 4)]],
    dtype=wp.vec4,
    device="cpu",
  )
  material_base_color = wp.ones((1, 1), dtype=wp.vec4, device="cpu")
  mask = wp.array([rt_trace.NO_SHADOW_BITS, rt_trace.WORLD_BITS, *([rt_trace.WORLD_BITS] * 4)], dtype=wp.uint32, device="cpu")

  rng = np.random.default_rng(7)
  pos_np = rng.uniform(-2.0, 2.0, size=(nworld, ninst, 3)).astype(np.float32)
  # Park one capsule in world 2 beyond reach.NEAR_RADIUS.
  pos_np[2, 3] = np.array([1.0e5, 0.0, 0.0], dtype=np.float32)
  # High above world 0: a box without a shadow and a transparent one; above world 1: a hidden one.
  pos_np[0, 0], pos_np[0, 1], pos_np[1, 5] = (0.0, 0.0, 20.0), (0.0, 0.0, 30.0), (0.0, 0.0, 40.0)
  # Orthonormal rotations via QR.
  rot_np = np.zeros((nworld, ninst, 3, 3), dtype=np.float32)
  for w in range(nworld):
    for i in range(ninst):
      q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
      if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
      rot_np[w, i] = q.astype(np.float32)

  instance_pos = wp.array(pos_np, dtype=wp.vec3, device="cpu")
  instance_rot = wp.array(rot_np, dtype=wp.mat33, device="cpu")
  shared_pos = wp.zeros(1, dtype=wp.vec3, device="cpu")
  shared_rot = wp.array([np.eye(3, dtype=np.float32)], dtype=wp.mat33, device="cpu")
  # Hide cylinder (inst 5) in world 1 via visibility table.
  vis_np = np.ones((nworld, ninst), dtype=np.int32)
  vis_np[1, 5] = 0
  instance_visible = wp.array(vis_np, dtype=int, device="cpu")
  visible_slot = wp.array(list(range(ninst)), dtype=int, device="cpu")

  all_ids = wp.array(list(range(ninst)), dtype=int, device="cpu")
  tri_ids = wp.array([0, 1], dtype=int, device="cpu")
  curve_ids = wp.array([2, 3], dtype=int, device="cpu")
  prim_ids = wp.array([4, 5], dtype=int, device="cpu")

  mesh_lower = wp.zeros(1, dtype=wp.vec3, device="cpu")
  mesh_upper = wp.zeros(1, dtype=wp.vec3, device="cpu")
  mesh_frame_t = wp.array([np.eye(3, dtype=np.float32)], dtype=wp.mat33, device="cpu")
  mesh_handle = wp.zeros(1, dtype=wp.uint64, device="cpu")
  hfield_handle = wp.zeros(1, dtype=wp.uint64, device="cpu")
  hfield_half = wp.zeros(1, dtype=wp.vec3, device="cpu")
  flags_len = ninst
  flags = wp.array((np.arange(flags_len) + 1).astype(np.uint32), dtype=wp.uint32, device="cpu")
  inst_handle = wp.zeros(ninst, dtype=wp.uint64, device="cpu")
  grid = wp.vec3i(2, 2, 1)

  lim = reach.default_limits()
  surface = [instance_material, instance_size, instance_color, material_base_color]
  poses = [instance_pos, instance_rot, instance_visible, visible_slot, True]
  shared_poses = [instance_pos, instance_rot, shared_pos, shared_rot, instance_visible, visible_slot, True]
  mesh_box = [mesh_lower, mesh_upper, mesh_frame_t]

  def outputs() -> list[wp.array]:
    return [
      wp.zeros(nworld * rt_trace.CELL_SIZE + rt_trace.SHARED_BOX, dtype=wp.vec3, device="cpu"),  # cells
      wp.zeros(nworld * ntri, dtype=optix_instances.OptixInstance, device="cpu"),
      wp.zeros(2 * nworld * ncurve, dtype=wp.vec3, device="cpu"),  # curve points
      wp.zeros(2 * nworld * ncurve, dtype=float, device="cpu"),  # curve widths
      wp.zeros(nworld * nprim, dtype=optix_instances.Aabb, device="cpu"),
      wp.zeros((nworld, nprim), dtype=int, device="cpu"),  # primitive codes
    ]

  # One launch per table.
  cell, instances, points, widths, boxes, codes = separate = outputs()
  bounds = wp.empty(optix_instances.BOUNDS * nworld, dtype=float, device="cpu")
  wp.launch_tiled(
    optix_instances.world_bounds,
    dim=(nworld,),
    inputs=[instance_type, instance_mesh, 0, *surface, mask, *mesh_box, hfield_half, *poses, all_ids, all_ids, lim],
    outputs=[bounds],
    block_dim=optix_instances.BOUNDS_BLOCK,
    device="cpu",
  )
  # The upper z of everything, and of what casts a shadow.
  world_bounds = host_copy(bounds).reshape(nworld, optix_instances.BOUNDS)
  assert world_bounds[0, 5] > 30.0
  assert max(world_bounds[0, 14], world_bounds[1, 14]) < 3.0
  wp.launch(optix_instances.update_cell, dim=nworld, inputs=[bounds, grid], outputs=[cell], device="cpu")
  handles = [mesh_handle, mesh_frame_t, wp.uint64(99), hfield_handle, flags, inst_handle, mask]
  wp.launch(
    optix_instances.write_instances(shared=False),
    dim=(nworld, ntri),
    inputs=[instance_type, instance_mesh, 0, *surface, *handles, *shared_poses, tri_ids, tri_ids, cell, lim],
    outputs=[instances],
    device="cpu",
  )
  wp.launch(
    optix_instances.write_curves(shared=False),
    dim=(nworld, ncurve),
    inputs=[instance_type, 0, *surface, *shared_poses, curve_ids, curve_ids, cell, lim],
    outputs=[points, widths],
    device="cpu",
  )
  wp.launch(
    optix_instances.write_primitive_bounds(shared=False),
    dim=(nworld, nprim),
    inputs=[instance_type, 0, *surface, *shared_poses, prim_ids, prim_ids, cell, lim],
    outputs=[boxes, codes],
    device="cpu",
  )

  # All tables in one launch.
  fused = outputs()
  handles = [mesh_handle, *mesh_box, wp.uint64(99), hfield_handle, hfield_half, flags, inst_handle, mask]
  counts = [ntri, ncurve, nprim, grid]
  wp.launch_tiled(
    optix_instances.write_world_fused_mixed(),
    dim=(nworld,),
    inputs=[instance_type, instance_mesh, 0, *surface, *handles, *poses, all_ids, all_ids, *counts, lim],
    outputs=fused,
    block_dim=optix_instances.BOUNDS_BLOCK,
    device="cpu",
  )
  for got, want in zip(fused, separate, strict=True):
    assert host_copy(got).tobytes() == host_copy(want).tobytes()

  # The smaller launch for a world of triangles only.
  mixed, triangles = outputs(), outputs()
  counts = [ntri, 0, 0, grid]
  for kernel, sizes, tables in (
    (optix_instances.write_world_fused_mixed(), counts, mixed),
    (optix_instances.write_world_fused(), [grid], triangles[:2]),
  ):
    wp.launch_tiled(
      kernel,
      dim=(nworld,),
      inputs=[instance_type, instance_mesh, 0, *surface, *handles, *poses, tri_ids, tri_ids, *sizes, lim],
      outputs=tables,
      block_dim=optix_instances.BOUNDS_BLOCK,
      device="cpu",
    )
  for got, want in zip(triangles[:2], mixed[:2], strict=True):
    assert host_copy(got).tobytes() == host_copy(want).tobytes()


@pytest.mark.parametrize(
  ("nworld", "group", "rebuild_every", "spread"),
  [
    (4, 16, 4, 1.0),
    (5, 13, 3, 1.0),
    (8, 32, 64, 1.0),
    (3, 64, 2, 0.0),  # coincident centres (deep ladder / packed leaves)
  ],
)
def test_staggered_lbvh_keeps_valid_subtrees_every_frame(nworld: int, group: int, rebuild_every: int, spread: float) -> None:
  """Across a full cycle of staggered rebuilds, every world's subtree remains valid and isolated."""
  rng = np.random.default_rng(nworld * 100 + group)
  n = nworld * group
  offsets = np.repeat(np.arange(nworld)[:, None] * 100.0, group, 0)
  centres = (rng.normal(size=(n, 3)) + offsets).astype(np.float32)
  lower = wp.array(centres - 0.1, dtype=wp.vec3, device="cpu")
  upper = wp.array(centres + 0.1, dtype=wp.vec3, device="cpu")
  groups = wp.array(np.repeat(np.arange(nworld), group).astype(np.int32), dtype=int, device="cpu")
  bvh = wp.Bvh(lower, upper, groups=groups, constructor="sah")
  rebuild = lbvh.Rebuild(bvh, nworld, group)
  roots = wp.zeros(nworld, dtype=int, device="cpu")
  frames = wp.zeros(1, dtype=int, device="cpu")

  steps = min(rebuild_every + 2, 10)
  for step in range(1, steps + 1):
    moved = (rng.normal(size=(n, 3)) * 3.0 * spread + offsets).astype(np.float32)
    lower.assign(moved - 0.1)
    upper.assign(moved + 0.1)
    frames.fill_(step)
    rebuild.rebuild_staggered(frames, rebuild_every, lower, upper, roots)
    bvh.refit()
    below = wp.zeros(n, dtype=int, device="cpu")
    wp.launch(_query_under_root, dim=n, inputs=[bvh.id, roots, group, lower, upper], outputs=[below], device="cpu")
    assert (below.numpy() == 1).all(), f"failed on step {step}"


def test_world_aabb_negative_size_never_inverts() -> None:
  """Negative per-world `instance.size` never produces inverted (`lower > upper`) AABBs, while
  `ShapeType.PLANE` preserves its `size <= 0 -> INFINITE_PLANE` rule."""
  shapes = [
    int(ShapeType.SPHERE),
    int(ShapeType.CAPSULE),
    int(ShapeType.PLANE),
    int(ShapeType.ELLIPSOID),
    int(ShapeType.CYLINDER),
    int(ShapeType.HFIELD),
    int(ShapeType.BOX),
    int(ShapeType.MESH),
    int(ShapeType.SDF),
  ]
  n = len(shapes)
  rot = _rot_axis_angle(np.array([1.0, 2.0, 3.0]), 0.9)
  d_types = wp.array(np.array(shapes, np.int32), dtype=int, device="cpu")
  d_pos = wp.array(np.tile(np.array([[1.0, -2.0, 3.0]], np.float32), (n, 1)), dtype=wp.vec3, device="cpu")
  d_rot = wp.array(np.tile(rot, (n, 1, 1)), dtype=wp.mat33, device="cpu")
  d_size = wp.array(np.tile(np.array([[-0.5, -1.2, -0.8]], np.float32), (n, 1)), dtype=wp.vec3, device="cpu")
  d_lo = wp.zeros(n, dtype=wp.vec3, device="cpu")
  d_hi = wp.zeros(n, dtype=wp.vec3, device="cpu")
  wp.launch(_test_bounds_kernel, dim=n, inputs=[d_types, d_pos, d_rot, d_size], outputs=[d_lo, d_hi], device="cpu")

  lo = d_lo.numpy()
  hi = d_hi.numpy()
  assert np.all(lo <= hi), f"inverted AABBs found: lo={lo}, hi={hi}"
  for i, s in enumerate(shapes):
    ext = hi[i] - lo[i]
    assert np.all(ext > 0.0), f"shape {s} had non-positive extent {ext}"
  plane_idx = shapes.index(int(ShapeType.PLANE))
  assert np.max(hi[plane_idx] - lo[plane_idx]) >= bounds.INFINITE_PLANE


def test_ordered_32bit_ref_inline_and_indirect_leaves() -> None:
  """32-bit `pack_ordered_ref` round-trips inner nodes, 1..16-prim inline leaves, and >16-prim
  indirect leaves through `ordered_ref_left/right/leaf`."""
  lo = np.zeros((40, 3), dtype=np.float32)
  hi = np.ones((40, 3), dtype=np.float32)
  lo[0] = [-5.0, 0.0, 0.0]
  hi[0] = [-4.0, 1.0, 1.0]
  bvh = wp.Bvh(wp.array(lo, dtype=wp.vec3, device="cpu"), wp.array(hi, dtype=wp.vec3, device="cpu"), constructor="sah")
  packed = PackedNodes(wp.array([bvh.id], dtype=wp.uint64, device="cpu"), meshes=False)
  halves_ptr = wp.uint64(int(packed.host_addresses[0]))

  lefts = wp.array(np.array([12345, 7, 100], np.int32), dtype=int, device="cpu")
  rights = wp.array(np.array([0, 8, 116], np.int32), dtype=int, device="cpu")
  leaves = wp.array(np.array([0, 1, 1], np.int32), dtype=int, device="cpu")
  slots = wp.array(np.array([0, 0, 0], np.int32), dtype=int, device="cpu")
  ol = wp.zeros(3, dtype=int, device="cpu")
  orr = wp.zeros(3, dtype=int, device="cpu")
  oleaf = wp.zeros(3, dtype=int, device="cpu")
  wp.launch(
    _test_ordered_ref_roundtrip,
    dim=3,
    inputs=[halves_ptr, lefts, rights, leaves, slots],
    outputs=[ol, orr, oleaf],
    device="cpu",
  )
  np.testing.assert_array_equal(ol.numpy(), [12345, 7, 100])
  np.testing.assert_array_equal(orr.numpy(), [0, 8, 116])
  np.testing.assert_array_equal(oleaf.numpy(), [0, 1, 1])

  counts = wp.zeros(40, dtype=int, device="cpu")
  wp.launch(_walk_all_ordered, dim=1, inputs=[bvh.id, halves_ptr], outputs=[counts], device="cpu")
  np.testing.assert_array_equal(counts.numpy(), np.ones(40, dtype=np.int32))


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


def test_empty_face_deformable_parts() -> None:
  verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
  p_dim2 = Part(
    dim=THICK_SURFACE,
    vertadr=0,
    vertnum=3,
    radius=0.01,
    rgba=(1.0, 1.0, 1.0, 1.0),
    faces=np.zeros((0, 3), dtype=np.int32),
    borders=np.zeros((0, 2), dtype=np.int32),
    texcoord=np.array([[0.0, 0.0]], dtype=np.float32),
    face_texcoord=np.zeros((0, 3), dtype=np.int32),
  )
  p_dim3 = Part(
    dim=CLOSED_SURFACE,
    vertadr=0,
    vertnum=3,
    radius=0.0,
    rgba=(1.0, 1.0, 1.0, 1.0),
    faces=np.zeros((0, 3), dtype=np.int32),
  )
  dev = wp.get_device("cpu")
  deforms = Deformables.create([p_dim2, p_dim3], verts, device=dev)
  assert deforms.nprim == 0
  bvhs = DeformableBvhs(deforms, nworld=2, device=dev)
  assert len(bvhs.meshes) == 0
  bvhs.refit(wp.array(np.broadcast_to(verts, (2, 3, 3)).copy(), dtype=wp.vec3, device=dev))


def test_multiworld_deformables_1world_bvh_refit() -> None:
  """`DeformableBvhs(deforms, nworld=1).refit(vert_2world)` slices multi-world `flex_vert` cleanly
  (reproducing `OptixBackend.software_bvh()` 1-world GI helper BVH on `nworld >= 2`
  deformables)."""
  verts = np.array(
    [
      [0.0, 0.0, 0.2],
      [0.4, 0.0, 0.2],
      [0.2, 0.4, 0.25],
      [0.2, 0.2, 0.55],
    ],
    dtype=np.float32,
  )
  faces_open = np.array([[0, 1, 2]], dtype=np.int32)
  faces_closed = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int32)
  p_cloth = Part(
    dim=THICK_SURFACE,
    vertadr=0,
    vertnum=4,
    radius=0.01,
    rgba=(0.8, 0.2, 0.2, 1.0),
    faces=faces_open,
    borders=np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int32),
  )
  p_solid = Part(
    dim=CLOSED_SURFACE,
    vertadr=0,
    vertnum=4,
    radius=0.0,
    rgba=(0.2, 0.6, 0.8, 1.0),
    faces=faces_closed,
  )
  dev = wp.get_device("cpu")
  deforms = Deformables.create([p_cloth, p_solid], verts, device=dev)
  bvhs_1w = DeformableBvhs(deforms, nworld=1, device=dev)

  # 3-world vertex buffer passed into a 1-world helper BVH (previously crashed with slice 0:3:1).
  vert_3w = np.stack([verts, verts + 0.1, verts + 0.2], axis=0).astype(np.float32)
  bvhs_1w.refit(wp.array(vert_3w, dtype=wp.vec3, device=dev))
  assert len(bvhs_1w.meshes) == 2
  assert bvhs_1w._normal.shape[0] == 1
  assert np.all(np.isfinite(bvhs_1w._normal.numpy()))


def test_scene_bvh_nworld1_refit_with_multiworld_empty_flex_vert() -> None:
  """1-world helper `SceneBvh` (e.g. `OptixBackend.software_bvh()` for GI probes) must not slice
  zero-width `flex_vert` of shape `(nworld, 0)` on non-deformable multi-world frames."""
  from raywarp.core.trace.accel.bvh import SceneBvh

  b = SceneBuilder()
  m = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.5))
  b.add_instance(InstanceKind.BOX, xform=at((0.0, 0.0, 0.5)), size=(0.5, 0.5, 0.5), material=m)
  b.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0))
  b.add_camera("cam", Camera(xform=look_at((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(b.build(), device="cpu")
    with rw.Renderer(
      gpu,
      nworld=4,
      resolution=(16, 16),
      settings=rw.RenderSettings().replace(rw.FAST).replace(gi=NO_GI),
    ) as r:
      ctx = r.context()
      frame = r.debug.frame(None)
      assert frame.flex_vert.shape == (4, 0)
      helper = SceneBvh(gpu, 1, ctx.layout)
      helper.refit(frame, 0)
      helper.deformables.write(frame.flex_vert)


def test_gas_build_static_and_relocated_avoid_dummy_8b_allocs_and_use_shared_slabs(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """`optix_gas.build_static` over 50 meshes allocates O(1) arena slabs (zero per-mesh dummy 8-byte
  `temp` buffers), and `Accel.relocated` sets `temp=None, temp_bytes=0`."""
  alloc_sizes: list[int] = []
  orig_byte_buffer = optix_gas.byte_buffer

  def tracked_byte_buffer(nbytes: int, device: wp.Device):
    alloc_sizes.append(nbytes)
    return orig_byte_buffer(nbytes, device)

  monkeypatch.setattr(optix_gas, "byte_buffer", tracked_byte_buffer)
  monkeypatch.setattr(optix_gas.wp, "get_stream", lambda _dev: SimpleNamespace(cuda_stream=0))
  monkeypatch.setattr(optix_gas.wp, "synchronize_stream", lambda _s: None)

  class _FakeCtx:
    def __init__(self) -> None:
      self._h = 100

    def accel_sizes(self, _opts, _inputs):
      return SimpleNamespace(tempSizeInBytes=256, tempUpdateSizeInBytes=64, outputSizeInBytes=512)

    def accel_build(self, _stream, _opts, _inputs, _temp, _tbytes, _out, _obytes, emit):
      if emit is not None:
        # Write compacted size = 256 (< 512) directly into CPU sizes array at emit[0].result.
        import ctypes

        ctypes.c_uint64.from_address(int(emit[0].result)).value = 256
      self._h += 1
      return self._h

    def accel_compact(self, _stream, handle, _out, _size):
      return handle + 10_000

  ctx = _FakeCtx()
  inputs = [(api.BuildInput(), ()) for _ in range(50)]
  with wp.ScopedDevice(CPU):
    gases = optix_gas.build_static(ctx, inputs, device=CPU)  # type: ignore[arg-type]
    assert len(gases) == 50
    # 1 shared temp + 1 uncompacted slab + 1 compacted slab = 3 `byte_buffer` allocs (NOT 200!).
    assert len(alloc_sizes) == 3, f"expected 3 slab allocs for 50 meshes, got {len(alloc_sizes)}: {alloc_sizes}"
    assert 8 not in alloc_sizes, f"bogus 8B dummy buffer allocated: {alloc_sizes}"
    for g in gases:
      assert g.temp is None and g.temp_bytes == 0
      assert g.output_bytes == 256
      assert g.keep == ()

    # `Accel.relocated` allocates ZERO dummy 8B buffers!
    alloc_sizes.clear()
    blob = wp.zeros(16, dtype=wp.uint64, device=CPU)
    rel = optix_gas.Accel.relocated(ctx, blob[:4], 32, 999, keep=(blob,), device=CPU)  # type: ignore[arg-type]
    assert alloc_sizes == []
    assert rel.temp is None and rel.temp_bytes == 0
