"""The OptiX hit programs, defined once for every struct of launch parameters
(`define_hit_programs`): what they read from the launch parameters is passed in (`HitTables`).

Every hit program reports the hit's instance itself: a triangle instance's OptiX id is its
instance (`instance_of`), the curve and intersection programs find theirs from the primitive
index (`world_instance`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final, NamedTuple, Protocol

import warp as wp

from raywarp._base.types import TWO_SIDED, ShapeType
from raywarp.core.kernels import native
from raywarp.core.kernels.abi.rays import OptixFields, no_hit, offset_floor, ray_offset
from raywarp.core.kernels.abi.tables import batched, in_table, instance_visible
from raywarp.core.kernels.generic import compiled_out, concrete, device_generic
from raywarp.core.kernels.wf_common import (
  THIN_ALPHA_CUTOUT,
  THIN_BOX,
  THIN_MESH,
  THIN_SHARED_VISIBLE,
  THIN_TWO_SIDED,
  THIN_WORLD_UV,
)
from raywarp.core.shade.materials.octahedral import pack_unit, unpack_unit
from raywarp.core.trace.accel import cutout
from raywarp.core.trace.accel.instances import culled
from raywarp.core.trace.accel.primitives import ray_capsule, ray_cylinder, ray_ellipsoid, ray_sphere
from raywarp.core.trace.optix.device import intrinsics
from raywarp.core.trace.optix.device import trace as rt_trace
from raywarp.core.trace.optix.device.intrinsics import SHARED_RAY
from raywarp.core.trace.optix.device.program_module import ProgramModule
from raywarp.core.trace.optix.device.thin_fast_common import optix_pose

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


class HitParams(Protocol):
  """The launch parameters every pixel program has."""

  geo: Any  # pyrefly: ignore[explicit-any] (each module has its own geometry struct)
  trace_flags: int


class HitParamTables(Protocol):
  """Launch parameters with the tables of `PARAM_TABLES`."""

  face_normal: wp.array1d[wp.uint32]
  curve_instance: wp.array1d[int]
  shared_curve_instance: wp.array1d[int]
  prim_code: wp.array2d[int]
  shared_prim_code: wp.array2d[int]


# Relative distance by which the analytic curve hit may differ from OptiX's (`_curve_hit_at`).
_CURVE_HIT_TOL: Final = 1.0e-3


def intersection_name(gtype: int, *, shared: bool = False, shadow: bool = False) -> str:
  """The name of the intersection program of custom type `gtype` (per-world or shared; `shadow`:
  the shadow traces' ray type)."""
  return f"__intersection__{ShapeType(gtype).name.lower()}{'_shared' if shared else ''}{'_shadow' if shadow else ''}"


def anyhit_programs(*, cutouts: bool) -> frozenset[str]:
  """The any-hit programs `define_hit_programs` adds: every one with `cutouts`; without, only
  those that hide shared instances from some worlds (nothing hides a world's own curves)."""
  kinds = ("triangle", "curve", "curve_shared") if cutouts else ("triangle", "curve_shared")
  return frozenset(f"__anyhit__{kind}{ray}" for kind in kinds for ray in ("", "_shadow"))


@wp.func
def world_instance(
  # In:
  index: int,
  instances: wp.array1d[int],
) -> tuple[int, int]:
  """(world, instance) of primitive `world · len(instances) + k` (instance instances[k]) of a
  world-space GAS."""
  n = instances.shape[0]
  worldid = index // n
  return worldid, instances[index - worldid * n]


@wp.func
def instance_of(
  # In:
  payload_world: int,
  instance_id: int,
) -> tuple[int, int]:
  """(world, instance) of a triangle hit: the ray's payload world (`SHARED_RAY` added for the
  shared IAS) and OptiX's instance id, the instance itself (`instances.write_instances`)."""
  world = wp.where(payload_world >= SHARED_RAY, payload_world - SHARED_RAY, payload_world)
  return world, instance_id


@wp.func
@device_generic
def _curve_hit_at[G: OptixFields](
  # In:
  geo: G,
  gi: int,
  pos: wp.vec3,
  rot: wp.mat33,
  size: wp.vec3,
  pnt: wp.vec3,
  vec: wp.vec3,
  t: float,
) -> tuple[float, wp.vec3]:
  """Analytic hit and normal on sphere / capsule gi; OptiX's distance if they disagree."""
  capsule = geo.instance_type[gi] == int(ShapeType.CAPSULE)
  d = float(-1.0)
  n = wp.vec3(0.0)
  if capsule:
    d, n = ray_capsule(pos, rot, size, pnt, vec)
  else:
    d, n = ray_sphere(pos, size[0] * size[0], pnt, vec)
  if d < 0.0 or wp.abs(d - t) > wp.static(_CURVE_HIT_TOL) * wp.max(t, size[0]):
    # OptiX's hit stands; the normal is the analytic one at that distance.
    axis = wp.vec3(rot[0, 2], rot[1, 2], rot[2, 2])
    p = pnt + t * vec
    s = float(0.0)
    if capsule:
      s = wp.clamp(wp.dot(p - pos, axis), -size[1], size[1])
    d = t
    n = wp.normalize(p - (pos + s * axis))
  return d, n


@wp.func(inline=True)
@device_generic
def _curve_hit[G: OptixFields](geo: G, indices: wp.array1d[int], is_shared: bool) -> tuple[float, wp.vec3, int]:
  """(distance, world normal, instance) of the current sphere / capsule curve hit; shared
  instances keep scene coordinates, per-world ones are on their world's cell."""
  index = native.optix_primitive_index()
  if is_shared:
    gi = indices[index]
    pos, rot = optix_pose(geo, 0, gi)
    size = batched(geo.instance_size, 0, gi)
  else:
    worldid, gi = world_instance(index, indices)
    p0, rot = optix_pose(geo, worldid, gi)
    pos = rt_trace.to_cell(geo.rt_cell, worldid, p0)
    size = batched(geo.instance_size, worldid, gi) * rt_trace.world_scale(geo.rt_cell, worldid)
  d, n = _curve_hit_at(
    geo, gi, pos, rot, size, native.optix_world_ray_origin(), native.optix_world_ray_direction(), native.optix_ray_tmax()
  )
  return d, n, gi


@wp.func(inline=True)
@device_generic
def primitive_hit[G: OptixFields](
  geo: G,
  worldid: int,
  gi: int,
  pnt: wp.vec3,
  vec: wp.vec3,
  is_ellipsoid: bool,
  is_shared: bool,
) -> tuple[float, wp.vec3]:
  """(distance (< 0: miss), world normal) on ellipsoid / cylinder `gi`, intersected in scene-sized
  local coordinates: a cell's scale must not shrink the quadratic below its fixed tolerances. Only
  the ray and the returned distance are in the cell's units."""
  pos, rot = optix_pose(geo, worldid, gi)
  size = batched(geo.instance_size, worldid, gi)
  scale = float(1.0)
  if not is_shared:
    scale = rt_trace.world_scale(geo.rt_cell, worldid)
    pnt = (pnt - rt_trace.to_cell(geo.rt_cell, worldid, pos)) / scale
    pos = wp.vec3(0.0)
  if is_ellipsoid:
    d, n = ray_ellipsoid(pos, rot, size, pnt, vec)
  else:
    d, n = ray_cylinder(pos, rot, size, pnt, vec)
  if d >= 0.0:
    d = d * scale
  return d, n


@wp.func(inline=True)
@device_generic
def attenuate_shadow[G: OptixFields](geo: G, gi: int) -> bool:
  """Multiplies a translucent caster's transmittance into the shadow ray's, when the ray takes
  it (then its hit is no blocker: True)."""
  if not intrinsics.optix_payload_shadow_translucent():
    return False
  t = geo.instance_shadow_transmit[gi]
  if wp.max(t[0], wp.max(t[1], t[2])) > 0.0:
    native.optix_shadow_attenuate(gi, t)
    return True
  return False


class HitTables(NamedTuple):
  """Device functions reading the hit programs' tables from the launch parameters `p`."""

  face_normal: Callable  # (p, k) -> the packed object-space normal of mesh face k (of all meshes)
  curves: Callable  # (p, shared) -> the instance of each curve primitive
  custom: Callable  # (p, shared, index) -> (world, instance) of a custom primitive, instance < 0: hidden


@wp.func(inline=True)
@device_generic
def _face_normal[P: HitParamTables](p: P, k: int) -> wp.uint32:
  return p.face_normal[k]


@wp.func(inline=True)
@device_generic
def _curves[P: HitParamTables](p: P, shared: bool) -> wp.array1d[int]:
  if shared:
    return p.shared_curve_instance
  return p.curve_instance


@wp.func(inline=True)
@device_generic
def _custom[P: HitParamTables](p: P, shared: bool, index: int) -> tuple[int, int]:
  if shared:
    return 0, p.shared_prim_code[0, index]
  n = p.prim_code.shape[1]
  worldid = index // n
  return worldid, p.prim_code[worldid, index - worldid * n]


# The tables as arrays in the launch parameters.
PARAM_TABLES: Final = HitTables(_face_normal, _curves, _custom)


def define_hit_programs[P: HitParams](  # noqa: C901, PLR0915  # every hit program
  programs: ProgramModule[P],
  tables: HitTables,
  *,
  bound: int,
  cutouts: bool = True,
  passes_shadow: Callable | None = None,
) -> None:
  """Adds the miss, closest-hit, any-hit and intersection programs to `programs`.

  `bound`: `Features.bound` of the launch parameters' toggle word. `cutouts`: with the alpha test
  of cut-out materials. `passes_shadow(p, gi)`: whether a shadow ray passes instance `gi`
  (`attenuate_shadow`; None: every caster blocks).
  """
  params = programs.params
  face_normal, curves, custom = tables
  passes = passes_shadow or compiled_out

  def cut_away(*types: ShapeType):
    return cutout.make_cut_away(tuple(int(t) for t in types), compact=True, bound=bound)

  cut_triangle = cutout.make_cut_triangle(bound)
  cut_curve = cut_away(ShapeType.SPHERE, ShapeType.CAPSULE)

  @programs.program("__miss__render")
  def miss(_p: P):
    """Nothing: the payload keeps the best hit so far."""
    native.optix_payload_type_both()

  @wp.func(inline=True)
  @concrete(p=params)
  def triangle_normal(p: P, worldid: int, gi: int, face: int) -> wp.vec3:
    """Object-space normal of the current triangle: a mesh's from its table, others' from their
    vertices."""
    if gi < wp.static(rt_trace.FLEX_INSTANCE):
      gtype = p.geo.instance_type[gi]
      if gtype == int(ShapeType.MESH) or gtype == int(ShapeType.SDF):
        mesh_id = in_table(batched(p.geo.instance_mesh, worldid, gi), p.geo.cut.mesh_adr.shape[0])
        if mesh_id >= 0:
          return unpack_unit(face_normal(p, p.geo.cut.mesh_adr[mesh_id].face + face))
    return native.optix_triangle_face_normal()

  @programs.program("__closesthit__triangle")
  def closesthit_triangle(p: P):
    """Barycentrics and packed world face normal (a box's comes from its face)."""
    native.optix_payload_type_camera()
    normal = wp.uint32(0)
    if (p.trace_flags & wp.static(THIN_MESH)) != 0:
      worldid, gi = instance_of(native.optix_payload_world(), native.optix_instance_id())
      box = False
      if (p.trace_flags & wp.static(THIN_BOX)) != 0 and gi < wp.static(rt_trace.FLEX_INSTANCE):
        box = p.geo.instance_type[gi] == int(ShapeType.BOX)
      if not box:
        n = triangle_normal(p, worldid, gi, native.optix_primitive_index())
        normal = pack_unit(native.optix_object_to_world_normal(n))
    native.optix_closesthit_triangle(normal, native.optix_instance_id())

  @programs.program("__closesthit__custom")
  def closesthit_custom(_p: P):
    """Forwards the intersection program's attributes."""
    native.optix_payload_type_camera()
    native.optix_closesthit_custom()

  @wp.func(inline=True)
  @concrete(p=params)
  def triangle_hidden(p: P) -> tuple[bool, int]:
    """(whether the candidate triangle is hidden in the ray's world or cut out, its instance)."""
    world = native.optix_payload_world()
    worldid, gi = instance_of(world, native.optix_instance_id())
    if gi >= wp.static(rt_trace.FLEX_INSTANCE):
      return False, gi
    hidden = False
    if (p.trace_flags & wp.static(THIN_SHARED_VISIBLE)) != 0 and world >= wp.static(SHARED_RAY):
      hidden = not instance_visible(p.geo.visible_slot, p.geo.instance_visible, worldid, gi)
    if wp.static(cutouts):
      if not hidden and (p.trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0:
        in_cell = world < wp.static(SHARED_RAY)
        tmax = native.optix_ray_tmax()
        world_dist = tmax / rt_trace.world_scale(p.geo.rt_cell, worldid) if in_cell else tmax
        face = native.optix_primitive_index()
        handled = False
        if (p.trace_flags & wp.static(THIN_WORLD_UV)) != 0:
          point = native.optix_world_ray_origin() + native.optix_world_ray_direction() * tmax
          if in_cell:
            point = rt_trace.from_cell(p.geo.rt_cell, worldid, point)
          if p.geo.instance_type[gi] == int(ShapeType.BOX):
            normal = rt_trace.cube_face_normal(face // 2)
          else:
            normal = triangle_normal(p, worldid, gi, face)
          normal = native.optix_object_to_world_normal(normal)
          handled, hidden = cutout.world_cutout(p.geo, worldid, gi, point, normal, world_dist)
        if not handled:
          bary = native.optix_triangle_barycentrics()
          o = native.optix_object_ray_origin()
          d = native.optix_object_ray_direction()
          hidden = cut_triangle(p.geo, worldid, gi, face, bary, o, d, tmax, world_dist)
    return hidden, gi

  @programs.program("__anyhit__triangle")
  def anyhit_triangle(p: P):
    native.optix_payload_type_camera()
    hidden, _gi = triangle_hidden(p)
    if hidden:
      native.optix_ignore_intersection()

  @programs.program("__anyhit__triangle_shadow")
  def anyhit_triangle_shadow(p: P):
    native.optix_payload_type_shadow()
    hidden, gi = triangle_hidden(p)
    if hidden:
      native.optix_ignore_intersection()
    elif wp.static(passes_shadow is not None):
      if gi < wp.static(rt_trace.FLEX_INSTANCE) and passes(p, gi):
        native.optix_ignore_intersection()

  @wp.func(inline=True)
  @concrete(p=params)
  def curve_hidden(p: P, is_shared: bool) -> tuple[bool, int]:
    """`triangle_hidden` of a candidate curve."""
    indices = curves(p, is_shared)
    index = native.optix_primitive_index()
    if is_shared:
      worldid = native.optix_payload_world() - wp.static(SHARED_RAY)
      gi = indices[index]
    else:
      worldid, gi = world_instance(index, indices)
    hidden = False
    if is_shared and (p.trace_flags & wp.static(THIN_SHARED_VISIBLE)) != 0:
      hidden = not instance_visible(p.geo.visible_slot, p.geo.instance_visible, worldid, gi)
    if wp.static(cutouts):
      if not hidden and (p.trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0:
        if cutout.cut_out(p.geo, worldid, gi):
          d, n, _gi = _curve_hit(p.geo, indices, is_shared)
          direction = native.optix_world_ray_direction()
          point = native.optix_world_ray_origin() + direction * d
          candidate = no_hit(d)
          if not is_shared:
            point = rt_trace.from_cell(p.geo.rt_cell, worldid, point)
            candidate.dist = d / rt_trace.world_scale(p.geo.rt_cell, worldid)
          candidate.instance_id = gi
          candidate.normal = n
          hidden = cut_curve(p.geo, worldid, candidate, point, direction)
    return hidden, gi

  def define_curve(shared: bool) -> None:
    suffix = "_shared" if shared else ""

    @programs.program(f"__closesthit__curve{suffix}")
    def closesthit_curve(p: P):
      native.optix_payload_type_camera()
      d, n, gi = _curve_hit(p.geo, curves(p, wp.static(shared)), wp.static(shared))
      native.optix_set_hit(d, gi, native.optix_primitive_index(), n)

    if not cutouts and not shared:
      return

    @programs.program(f"__anyhit__curve{suffix}")
    def anyhit_curve(p: P):
      native.optix_payload_type_camera()
      hidden, _gi = curve_hidden(p, wp.static(shared))
      if hidden:
        native.optix_ignore_intersection()

    @programs.program(f"__anyhit__curve{suffix}_shadow")
    def anyhit_curve_shadow(p: P):
      native.optix_payload_type_shadow()
      hidden, gi = curve_hidden(p, wp.static(shared))
      if hidden:
        native.optix_ignore_intersection()
      elif wp.static(passes_shadow is not None):
        if passes(p, gi):
          native.optix_ignore_intersection()

  def define_custom(gtype: ShapeType, shared: bool, shadow: bool) -> None:  # noqa: C901
    ellipsoid = gtype == ShapeType.ELLIPSOID
    cut_custom = cut_away(gtype)

    @programs.program(intersection_name(gtype, shared=shared, shadow=shadow))
    def intersect_custom(p: P):  # noqa: C901
      if wp.static(shadow):
        native.optix_payload_type_shadow()
      else:
        native.optix_payload_type_camera()
      worldid, gi = custom(p, wp.static(shared), native.optix_primitive_index())
      if gi < 0:
        return
      ray_world = worldid
      if wp.static(shared):
        ray_world = native.optix_payload_world() - wp.static(SHARED_RAY)
        if (p.trace_flags & wp.static(THIN_SHARED_VISIBLE)) != 0:
          if not instance_visible(p.geo.visible_slot, p.geo.instance_visible, ray_world, gi):
            return
      pnt = native.optix_world_ray_origin()
      vec = native.optix_world_ray_direction()
      d, n = primitive_hit(p.geo, worldid, gi, pnt, vec, wp.static(ellipsoid), wp.static(shared))
      if d < 0.0:
        return
      cull = (int(native.optix_ray_mask()) & wp.static(rt_trace.RAY_MASK_CULL)) != 0
      if cull and (p.trace_flags & wp.static(THIN_TWO_SIDED)) != 0:
        cull = (p.geo.instance_twosided[gi] & wp.static(TWO_SIDED)) == 0
      tested = False
      if wp.static(cutouts):
        if (p.trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0:
          tested = cutout.cut_out(p.geo, ray_world, gi)
        if tested:
          # A convex primitive has two crossings (in, out): the hit is the first the alpha test
          # keeps. Occlusion and shadow rays test both unculled, as the software traversal.
          cull = cull and not native.optix_first_hit_ray()
          scale = float(1.0) if wp.static(shared) else rt_trace.world_scale(p.geo.rt_cell, worldid)
          found = float(-1.0)
          for _crossing in range(2):
            if d < 0.0:
              break
            if culled(vec, cull, d, n) < 0.0:
              break
            point = pnt + vec * d
            if not wp.static(shared):
              point = rt_trace.from_cell(p.geo.rt_cell, worldid, point)
            candidate = no_hit(d / scale)
            candidate.instance_id = gi
            candidate.normal = n
            if not cut_custom(p.geo, ray_world, candidate, point, vec):
              found = d
              break
            skip = d + ray_offset(point, offset_floor(p.geo, gi)) * scale
            d, n = primitive_hit(p.geo, worldid, gi, pnt + vec * skip, vec, wp.static(ellipsoid), wp.static(shared))
            d = wp.where(d >= 0.0, d + skip, -1.0)
          d = found
      if not tested:
        d = culled(vec, cull, d, n)
      if d < 0.0:
        return
      if wp.static(shadow and passes_shadow is not None):
        if passes(p, gi):
          return
      native.optix_report_intersection(d, n, gi)

  for shared in (False, True):
    define_curve(shared)
    for gtype in rt_trace.CUSTOM_TYPES:
      for shadow in (False, True):
        define_custom(ShapeType(gtype), shared, shadow)
