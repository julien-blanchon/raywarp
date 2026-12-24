"""The closest-hit rays of the OptiX pixel programs, and the analytic planes, which are in no
acceleration structure: every ray tests them itself."""

from __future__ import annotations

import warp as wp

from raywarp._base.types import TWO_SIDED, ShapeType
from raywarp.core.kernels import native
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.rays import Hit, OptixFields, no_hit
from raywarp.core.kernels.abi.tables import batched, instance_rgba, instance_visible
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.kernels.wf_common import (
  THIN_ALPHA_CUTOUT,
  THIN_BOX,
  THIN_CULL,
  THIN_PLANES,
  THIN_SHARED,
  THIN_SHARED_VISIBLE,
  THIN_TWO_SIDED,
  THIN_WORLD,
)
from raywarp.core.trace.accel import cutout
from raywarp.core.trace.accel.instances import closer, culled
from raywarp.core.trace.accel.primitives import ray_plane
from raywarp.core.trace.optix.device import trace as rt_trace
from raywarp.core.trace.optix.device.intrinsics import SHARED_RAY
from raywarp.core.trace.optix.device.thin_fast_common import optix_pose

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


@wp.func
def cell_start(
  # In:
  entry: float,
  trace_flags: int,
  mip_coverage: float,
) -> float:
  """The distance along a ray at which its trace of a world's cell starts: `entry`, where it enters
  the cell (the most exact), or 0 when the cut-out test needs the distance from the ray's own
  origin (`mip_coverage` > 0: `cutout.mip_alpha_rejected`; the hit programs know no other)."""
  return wp.where((trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0 and mip_coverage > 0.0, 0.0, entry)


@specialize
def make_plane_hit(*, cutouts: bool, bound: int):
  """plane_hit(geo, trace_flags, worldid, gi, origin, direction, allow_cull, first_hit) ->
  (distance (< 0: miss), world normal) on plane `gi`. `cutouts`: with the alpha test. `first_hit`:
  an occlusion ray, which tests a cut-out plane's back face too."""
  cut_plane = cutout.make_cut_away((int(ShapeType.PLANE),), compact=True, bound=bound)

  @wp.func(inline=True)
  @device_generic
  def plane_hit[G: OptixFields](
    # Model:
    geo: G,
    # In:
    trace_flags: int,
    worldid: int,
    gi: int,
    origin: wp.vec3,
    direction: wp.vec3,
    allow_cull: bool,
    first_hit: bool,
  ) -> tuple[float, wp.vec3]:
    """The ray's hit on plane `gi` (see `make_plane_hit`)."""
    d = float(-1.0)
    n = wp.vec3(0.0)
    rgba, _ = instance_rgba(geo.color_rule, geo.instance_material, geo.instance_color, geo.material_base_color, worldid, gi)
    show = rgba[3] != 0.0
    if (geo.bits & wp.static(toggles.GEO_VISIBLE)) != 0:
      show = show and instance_visible(geo.visible_slot, geo.instance_visible, worldid, gi)
    if show:
      pos, mat = optix_pose(geo, worldid, gi)
      d, n = ray_plane(pos, mat, batched(geo.instance_size, worldid, gi), origin, direction)
      cull = allow_cull and (trace_flags & wp.static(THIN_CULL)) != 0
      if cull and (trace_flags & wp.static(THIN_TWO_SIDED)) != 0:
        cull = (geo.instance_twosided[gi] & wp.static(TWO_SIDED)) == 0
      if wp.static(cutouts):
        if (trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0:
          if first_hit and cull and d >= 0.0 and wp.dot(direction, n) > 0.0:
            cull = not cutout.cut_out(geo, worldid, gi)
      d = culled(direction, cull, d, n)
      if wp.static(cutouts):
        if d >= 0.0 and (trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0:
          candidate = no_hit(d)
          candidate.instance_id = gi
          candidate.normal = n
          if cut_plane(geo, worldid, candidate, origin + direction * d, direction):
            d = -1.0
    return d, n

  return plane_hit


@specialize
def make_planes_closest(*, cutouts: bool, bound: int):
  """planes_closest(geo, trace_flags, worldid, origin, direction, hit, allow_cull) -> the closest
  of `hit` and the planes' hits (`make_plane_hit`)."""
  plane_hit = make_plane_hit(cutouts=cutouts, bound=bound)

  @wp.func(inline=True)
  @device_generic
  def planes_closest[G: OptixFields](
    # Model:
    geo: G,
    # In:
    trace_flags: int,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    hit: Hit,
    allow_cull: bool,
  ) -> Hit:
    """The closest of `hit` and the planes' hits."""
    best = hit
    for k in range(geo.plane_ids.shape[0]):
      gi = geo.plane_ids[k]
      d, n = plane_hit(geo, trace_flags, worldid, gi, origin, direction, allow_cull, False)
      candidate = no_hit(d)
      candidate.instance_id = gi
      candidate.normal = n
      closer(best, candidate)
    return best

  return planes_closest


@specialize
def make_closest_ray(*, cutouts: bool, bound: int):
  """closest(geo, trace_flags, worldid, origin, direction, max_dist, allow_cull, visible) -> the
  closest hit before `max_dist` (instance -1: none) of the planes, the shared structure and the
  world's, among the instances with a mask bit in `visible`.

  A ray that misses a structure's box traces it too, with an empty mask: one that skipped the call
  would run ahead of its neighbours on the GPU, and what follows would run twice (a reflection's
  shading took twice as long). The best hit so far travels in the ray's payload, and is made into a
  `Hit` once, at the end.
  """
  triangle_hit = rt_trace.make_triangle_hit(bound)
  refine_box = rt_trace.make_refine_box(bound)
  refine_sphere = rt_trace.make_refine_sphere(bound)
  planes_closest = make_planes_closest(cutouts=cutouts, bound=bound)

  @wp.func(inline=True)
  @device_generic
  def closest[G: OptixFields](
    # Model:
    geo: G,
    # In:
    trace_flags: int,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
    allow_cull: bool,
    visible: int,
  ) -> Hit:
    """The closest hit before `max_dist` (see `make_closest_ray`)."""
    cull = allow_cull and (trace_flags & wp.static(THIN_CULL)) != 0
    cull_flag = wp.where(cull, wp.static(rt_trace.RAY_FLAG_CULL_BACK_FACING_TRIANGLES), 0)
    mask = wp.uint32(wp.where(cull, visible | wp.static(rt_trace.RAY_MASK_CULL), visible & ~wp.static(rt_trace.RAY_MASK_CULL)))

    hit = no_hit(max_dist)
    bound_d = max_dist
    if (trace_flags & wp.static(THIN_PLANES)) != 0:
      hit = planes_closest(geo, trace_flags, worldid, origin, direction, hit, allow_cull)
      if hit.instance_id >= 0:
        bound_d = wp.min(max_dist, rt_trace.tie_cutoff(hit.dist))
    r = native.optix_hit_so_far(hit.dist, hit.instance_id, hit.normal)

    any_hit_flag = wp.static(rt_trace.RAY_FLAG_DISABLE_ANYHIT)
    if wp.static(cutouts):
      any_hit_flag = wp.where((trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0, 0, any_hit_flag)
    for stage in range(2):
      if (trace_flags & wp.where(stage == 0, wp.static(THIN_SHARED), wp.static(THIN_WORLD))) != 0:
        t_org = origin
        t_flags = wp.uint32(cull_flag | any_hit_flag)
        t_world = worldid
        t_t0 = float(0.0)
        t_scale = float(1.0)
        if stage == 0:
          handle = geo.rt_shared
          span = rt_trace.shared_clip(geo.rt_cell, origin, direction, bound_d)
          if (trace_flags & wp.static(THIN_SHARED_VISIBLE)) != 0:
            t_flags = wp.uint32(cull_flag)
          t_world = worldid + wp.static(SHARED_RAY)
        else:
          handle = geo.rt_handle
          span = rt_trace.clip_to_cell(geo.rt_cell, worldid, origin, direction, bound_d)
          t_scale = rt_trace.world_scale(geo.rt_cell, worldid)
          t_t0 = cell_start(span[0], trace_flags, geo.cut.mip_coverage) if wp.static(cutouts) else span[0]
          t_org = rt_trace.to_cell(geo.rt_cell, worldid, origin + t_t0 * direction)
        meets = span[0] <= span[1]
        t_min = wp.where(meets, (span[0] - t_t0) * t_scale, 0.0)
        t_max = wp.where(meets, (span[1] - t_t0) * t_scale, 0.0)
        seen = wp.where(meets, mask, wp.uint32(0))
        r = native.optix_trace_closest(handle, t_org, direction, t_min, t_max, t_flags, seen, t_world, t_t0, t_scale, r)
        if r.instance != -1:
          bound_d = wp.min(bound_d, rt_trace.tie_cutoff(r.t))
    if r.instance == -1:
      return no_hit(max_dist)
    hit = triangle_hit(geo, worldid, r, no_hit(max_dist))
    if r.own != 0:
      if (trace_flags & wp.static(THIN_BOX)) != 0:
        hit = refine_box(geo, worldid, origin, direction, r.primitive // 2, hit)
      hit = refine_sphere(geo, worldid, origin, direction, hit)
    return hit

  return closest
