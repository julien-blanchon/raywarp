"""The OptiX programs of ray batches: the bake of the indirect light, the light grid and the ray
queries. A raygen traces a batch of rays and stores the hits, Warp kernels read them.

- `__raygen__trace_closest_batch`: closest hits.
- `__raygen__trace_shadow_batch`: shadow rays, with colour through translucent surfaces.

They depend on no setting. `ThinLaunchParams` stays under OptiX's 8,192 B, so scene tables are read
from constant memory.
"""

from __future__ import annotations

import dataclasses
from typing import Final, Protocol, final

import warp as wp

from raywarp.core.kernels import native
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.rays import (
  LiveUvCutout,
  MeshInstance,
  casts_shadow,
  no_hit,
)
from raywarp.core.kernels.abi.toggles import Toggles
from raywarp.core.kernels.wf_common import (
  CL_FLAG_UNCULLED,
  FLAG_SHIFT,
  SH_FLAG_DIRECT,
  SH_FLAG_SHADOW_AOV,
  SH_FLAG_TINTED,
  SH_FLAG_TRANSLUCENT,
  THIN_ALPHA_CUTOUT,
  THIN_BAKE_MASK,
  THIN_CULL,
  THIN_PLANES,
  THIN_SHARED,
  THIN_SHARED_VISIBLE,
  THIN_WORLD,
  WORLD_MASK,
  ClosestBatch,
  ShadowBatch,
  WavefrontGeo,
  encode_vis_hit,
)
from raywarp.core.shade.materials.octahedral import unpack_unit
from raywarp.core.trace.optix.device import hits
from raywarp.core.trace.optix.device import trace as rt_trace
from raywarp.core.trace.optix.device.closest import cell_start, make_closest_ray, make_plane_hit
from raywarp.core.trace.optix.device.intrinsics import SHARED_RAY
from raywarp.core.trace.optix.device.program_module import ProgramModule
from raywarp.core.trace.optix.device.thin_fast_common import copy_fields


class SceneFlags(Protocol):
  """Read-only acceleration-structure flags consumed by hit groups and thin-trace launch setup."""

  @property
  def has_mesh(self) -> bool:
    """Triangle meshes."""
    ...

  @property
  def has_box(self) -> bool:
    """Boxes (custom primitives)."""
    ...

  @property
  def has_instances(self) -> bool:
    """Per-world instances (the world structure)."""
    ...

  @property
  def has_shared(self) -> bool:
    """Instances shared by every world (the shared structure)."""
    ...

  @property
  def translucent_triangles(self) -> bool:
    """Translucent shadow casters among the triangles."""
    ...

  @property
  def translucent_curves(self) -> tuple[bool, bool]:
    """Translucent casters among the curves, per structure (world, shared)."""
    ...

  @property
  def shared_visible(self) -> bool:
    """Per-world visibility of the shared instances."""
    ...

  @property
  def primitive_types(self) -> tuple[int, ...]:
    """The custom primitive types of the world structure."""
    ...

  @property
  def shared_primitive_types(self) -> tuple[int, ...]:
    """The custom primitive types of the shared structure."""
    ...

  @property
  def has_world_curves(self) -> bool:
    """Curves (spheres, capsules) in the world structure."""
    ...

  @property
  def has_shared_curves(self) -> bool:
    """Curves in the shared structure."""
    ...

  @property
  def has_omm(self) -> bool:
    """Opacity micromaps."""
    ...


# The ray-generation programs.
THIN_CLOSEST_BATCH: Final = "__raygen__trace_closest_batch"
THIN_SHADOW_BATCH: Final = "__raygen__trace_shadow_batch"
THIN_RAYGENS: Final = (
  THIN_CLOSEST_BATCH,
  THIN_SHADOW_BATCH,
)
# Register cap for the tiny thin-trace OptiX module.
THIN_MAX_REGISTERS: Final = 64
# Launch-parameter size target (well below OptiX's 8192 B local-copy cliff).
THIN_PARAMS_LIMIT: Final = 6144


@wp.struct
class ThinGeo:
  """Slim traversal-only geometry struct embedded in `__constant__` `ThinLaunchParams`."""

  instance_type: wp.array1d[int]
  instance_mesh: wp.array2d[int]
  instance_material: wp.array2d[int]
  instance_size: wp.array2d[wp.vec3]
  instance_color: wp.array2d[wp.vec4]
  material_base_color: wp.array2d[wp.vec4]
  color_rule: int
  rt: Toggles
  bits: int
  bits2: int
  instance_pos: wp.array2d[wp.vec3]
  instance_rot: wp.array2d[wp.mat33]
  instance_shadow_transmit: wp.array1d[wp.vec3]
  instance_twosided: wp.array1d[int]
  plane_ids: wp.array1d[int]
  pose_slot: wp.array1d[int]
  shared_pos: wp.array1d[wp.vec3]
  shared_rot: wp.array1d[wp.mat33]
  instance_visible: wp.array2d[int]
  visible_slot: wp.array1d[int]
  mesh_instance: wp.array1d[MeshInstance]
  nmesh: int
  cut: LiveUvCutout
  ray_floor: wp.array1d[float]
  rt_handle: wp.uint64
  rt_cell: wp.array1d[wp.vec3]
  rt_shared: wp.uint64


def thin_geo_from(geo: WavefrontGeo) -> ThinGeo:
  """The fields of `geo` that tracing reads."""
  t = ThinGeo()
  copy_fields(t, geo, tuple(ThinGeo.__annotations__))
  return t


@wp.struct
class ThinLaunchParams:
  """The launch parameters of every ray-batch program, in OptiX's constant memory."""

  geo: ThinGeo
  curve_instance: wp.array1d[int]
  prim_code: wp.array2d[int]
  shared_curve_instance: wp.array1d[int]
  shared_prim_code: wp.array2d[int]
  face_normal: wp.array1d[wp.uint32]
  closest_batch: ClosestBatch
  shadow_batch: ShadowBatch
  offset: wp.int64
  trace_flags: int


def thin_params_size() -> int:
  """Byte size of `ThinLaunchParams` (checked <= `THIN_PARAMS_LIMIT` < 8192 B)."""
  return wp.types.type_size_in_bytes(ThinLaunchParams)


def build_thin(program: str) -> wp.Module:  # noqa: C901, PLR0915  # every program of `ThinLaunchParams`
  """The Warp module of `program`: one of `THIN_RAYGENS`, or `HIT_PROGRAMS`."""
  programs = ProgramModule(ThinLaunchParams, program)
  bound = toggles.BOUND_ALL

  plane_hit = make_plane_hit(cutouts=True, bound=bound)
  closest = make_closest_ray(cutouts=True, bound=bound)

  @wp.func(inline=True)
  def _thin_planes_any(
    geo: ThinGeo, trace_flags: int, worldid: int, origin: wp.vec3, direction: wp.vec3, max_dist: float
  ) -> int:
    for k in range(geo.plane_ids.shape[0]):
      gi = geo.plane_ids[k]
      d, _n = plane_hit(geo, trace_flags, worldid, gi, origin, direction, True, True)
      if d >= 0.0 and d < max_dist and casts_shadow(geo, gi):
        return gi
    return -1

  @wp.func(inline=True)
  def _thin_planes_shadow(
    geo: ThinGeo, trace_flags: int, worldid: int, origin: wp.vec3, direction: wp.vec3, max_dist: float
  ) -> wp.vec3:
    t = wp.vec3(1.0)
    for k in range(geo.plane_ids.shape[0]):
      gi = geo.plane_ids[k]
      d, _n = plane_hit(geo, trace_flags, worldid, gi, origin, direction, True, True)
      if d >= 0.0 and d < max_dist and casts_shadow(geo, gi):
        pt = geo.instance_shadow_transmit[gi]
        if wp.max(pt[0], wp.max(pt[1], pt[2])) <= 0.0:
          return wp.vec3(0.0)
        t = wp.cw_mul(t, pt)
    return t

  @wp.func(inline=True)
  def _trace_any(
    # Model:
    geo: ThinGeo,
    # In:
    trace_flags: int,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
  ) -> bool:
    """Runtime-gated occlusion query (planes, shared IAS, world cell)."""
    cull = (trace_flags & wp.static(THIN_CULL)) != 0
    anyhit = (trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0
    shared_world = anyhit or (trace_flags & wp.static(THIN_SHARED_VISIBLE)) != 0
    vis_bits = wp.where((trace_flags & wp.static(THIN_BAKE_MASK)) != 0, wp.static(rt_trace.BAKE_RAY_MASK), 255)
    base_mask = wp.where(cull, vis_bits | wp.static(rt_trace.RAY_MASK_CULL), vis_bits & ~wp.static(rt_trace.RAY_MASK_CULL))
    mask = wp.uint32(base_mask & ~wp.static(rt_trace.NO_SHADOW_BITS))

    if (trace_flags & wp.static(THIN_PLANES)) != 0:
      if _thin_planes_any(geo, trace_flags, worldid, origin, direction, max_dist) != -1:
        return True
    if (trace_flags & wp.static(THIN_SHARED)) != 0:
      if rt_trace.shared_span(geo.rt_cell, origin, direction, max_dist):
        if shared_world:
          if native.optix_trace_any_world(
            geo.rt_shared, origin, direction, 0.0, max_dist, mask, worldid + wp.static(SHARED_RAY)
          ):
            return True
        else:
          if native.optix_trace_any(geo.rt_shared, origin, direction, 0.0, max_dist, mask):
            return True
    if (trace_flags & wp.static(THIN_WORLD)) != 0:
      span = rt_trace.clip_to_cell(geo.rt_cell, worldid, origin, direction, max_dist)
      if span[0] <= span[1]:
        scale = rt_trace.world_scale(geo.rt_cell, worldid)
        first = cell_start(span[0], trace_flags, geo.cut.mip_coverage)
        start = rt_trace.to_cell(geo.rt_cell, worldid, origin + first * direction)
        tmin = (span[0] - first) * scale
        tmax = (span[1] - first) * scale
        if anyhit:
          return native.optix_trace_any_world(geo.rt_handle, start, direction, tmin, tmax, mask, worldid)
        return native.optix_trace_any(geo.rt_handle, start, direction, tmin, tmax, mask)
    return False

  @wp.func(inline=True)
  def _trace_shadow(
    # Model:
    geo: ThinGeo,
    # In:
    trace_flags: int,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
  ) -> wp.vec3:
    """Runtime-gated shadow transmittance query through translucent casters."""
    cull = (trace_flags & wp.static(THIN_CULL)) != 0
    vis_bits = wp.where((trace_flags & wp.static(THIN_BAKE_MASK)) != 0, wp.static(rt_trace.BAKE_RAY_MASK), 255)
    base_mask = wp.where(cull, vis_bits | wp.static(rt_trace.RAY_MASK_CULL), vis_bits & ~wp.static(rt_trace.RAY_MASK_CULL))
    mask = wp.uint32(base_mask & ~wp.static(rt_trace.NO_SHADOW_BITS))

    t = wp.vec3(1.0)
    if (trace_flags & wp.static(THIN_PLANES)) != 0:
      t = _thin_planes_shadow(geo, trace_flags, worldid, origin, direction, max_dist)
      if wp.max(t[0], wp.max(t[1], t[2])) <= 0.0:
        return t
    if (trace_flags & wp.static(THIN_SHARED)) != 0:
      if rt_trace.shared_span(geo.rt_cell, origin, direction, max_dist):
        t = native.optix_trace_shadow(geo.rt_shared, origin, direction, 0.0, max_dist, mask, worldid + wp.static(SHARED_RAY), t)
        if wp.max(t[0], wp.max(t[1], t[2])) <= 0.0:
          return t
    if (trace_flags & wp.static(THIN_WORLD)) != 0:
      span = rt_trace.clip_to_cell(geo.rt_cell, worldid, origin, direction, max_dist)
      if span[0] <= span[1]:
        scale = rt_trace.world_scale(geo.rt_cell, worldid)
        first = cell_start(span[0], trace_flags, geo.cut.mip_coverage)
        start = rt_trace.to_cell(geo.rt_cell, worldid, origin + first * direction)
        tmin = (span[0] - first) * scale
        tmax = (span[1] - first) * scale
        t = native.optix_trace_shadow(geo.rt_handle, start, direction, tmin, tmax, mask, worldid, t)
    return t

  @programs.program(THIN_CLOSEST_BATCH)
  def raygen_closest_batch(p: ThinLaunchParams):
    """Traces one batched closest-hit ray (`ClosestBatch`) into `ClosestBatch.vis`."""
    i = int(p.offset + wp.int64(native.optix_launch_index()))
    n = wp.min(p.closest_batch.count[0], p.closest_batch.capacity)
    if i >= n:
      return
    r0 = p.closest_batch.ray0[i]
    max_dist = r0[3]
    if max_dist <= 0.0:
      encode_vis_hit(p.closest_batch.vis, i, no_hit(0.0))
      return
    origin = wp.vec3(r0[0], r0[1], r0[2])
    direction = p.closest_batch.direction[i]
    wf = p.closest_batch.meta[i]
    worldid = wf & wp.static(WORLD_MASK)
    flags = (wf >> wp.static(FLAG_SHIFT)) & 0xFF
    allow_cull = (flags & wp.static(CL_FLAG_UNCULLED)) == 0
    visible = wp.where((p.trace_flags & wp.static(THIN_BAKE_MASK)) != 0, wp.static(rt_trace.BAKE_RAY_MASK), 255)
    hit = closest(p.geo, p.trace_flags, worldid, origin, direction, max_dist, allow_cull, visible)
    encode_vis_hit(p.closest_batch.vis, i, hit)

  @programs.program(THIN_SHADOW_BATCH)
  def raygen_shadow_batch(p: ThinLaunchParams):
    """Traces one ray of `ShadowBatch` and adds the light that arrives to its row."""
    i = int(p.offset + wp.int64(native.optix_launch_index()))
    if i >= wp.min(p.shadow_batch.count[0], p.shadow_batch.capacity):
      return
    r0 = p.shadow_batch.ray0[i]
    max_dist = r0[3]
    if max_dist <= 0.0:
      return
    origin = wp.vec3(r0[0], r0[1], r0[2])
    meta = p.shadow_batch.meta[i]
    worldid = meta[0] & wp.static(WORLD_MASK)
    flags = (meta[0] >> wp.static(FLAG_SHIFT)) & 0xFF
    row = meta[1]
    direction = unpack_unit(wp.cast(meta[2], wp.uint32))
    vis = wp.vec3(1.0)
    if (flags & wp.static(SH_FLAG_TRANSLUCENT)) != 0:
      vis = _trace_shadow(p.geo, p.trace_flags, worldid, origin, direction, max_dist)
      if (flags & wp.static(SH_FLAG_TINTED)) == 0:
        vis = wp.vec3(vis[0])
    elif _trace_any(p.geo, p.trace_flags, worldid, origin, direction, max_dist):
      return
    if vis[0] == 0.0 and vis[1] == 0.0 and vis[2] == 0.0:
      return
    light = wp.cw_mul(p.shadow_batch.weight[i], vis)
    if (flags & wp.static(SH_FLAG_SHADOW_AOV)) != 0:
      wp.atomic_add(p.shadow_batch.shadow_aov, row, (light[0] + light[1] + light[2]) * wp.static(1.0 / 3.0))
      return
    wp.atomic_add(p.shadow_batch.accum_hdr, row, light)
    if (flags & wp.static(SH_FLAG_DIRECT)) != 0:
      wp.atomic_add(p.shadow_batch.accum_direct, row, light)

  @wp.func(inline=True)
  def _passes_shadow(p: ThinLaunchParams, gi: int) -> bool:
    return hits.attenuate_shadow(p.geo, gi)

  hits.define_hit_programs(programs, hits.PARAM_TABLES, bound=bound, passes_shadow=_passes_shadow)
  return programs.module


@final
@dataclasses.dataclass(frozen=True, slots=True)
class ThinPrograms:
  """The `ProgramSource` of `build_thin`'s modules."""

  program: str

  def define(self) -> wp.Module:
    """The Warp module of `program`."""
    return build_thin(self.program)
