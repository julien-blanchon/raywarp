"""The kernels around the rays of the indirect light's bake (`trace/optix/gi_rays.py` traces them).

Three kinds of rays, each a pair of kernels around the tracer: the light grid's visibility rays,
the placement rays (`survey`, `static`, `walls`, `ao`: where probes may stand and what they see)
and the probe rays, whose hits are lit. One function lights a hit for all of them
(`_make_light_hit`), whether the ray is a probe's own, or one that all worlds share.
"""

from __future__ import annotations

import functools
from typing import Final

import warp as wp

from raywarp._base.types import MAXVAL as MJ_MAXVAL
from raywarp.core.kernels import layer
from raywarp.core.kernels import probe as probe_lib
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.rays import UNBOUNDED_SHADOW_DIST, offset_floor, ray_offset
from raywarp.core.kernels.abi.structs import EnvironmentArrays
from raywarp.core.kernels.abi.tables import emission_radiance, exposure_at, table_row
from raywarp.core.kernels.ambient import base_ambient
from raywarp.core.kernels.generic import concrete
from raywarp.core.kernels.reflections import panel_light
from raywarp.core.kernels.surface import env_radiance
from raywarp.core.kernels.wf_common import (
  CL_FLAG_UNCULLED,
  SH_FLAG_DIRECT,
  SH_FLAG_SHADOW_AOV,
  WAVEFRONT_GI_FEATURES,
  WF_MODULE_OPTIONS,
  ClosestBatch,
  ShadowBatch,
  WavefrontGeo,
  _emit_light_shadows,
  _pack_wf,
  _push_closest_ray,
  _push_shadow_ray,
  decode_vis_hit,
  load_vis_raw,
  make_gi_light_evaluators,
  store_vec4ui,
  vis_gi,
  vis_t,
  warp_atomic_alloc,
  wf_kernel_options,
)
from raywarp.core.shade import gi as gi_lib
from raywarp.core.shade.gi import kernels as gi_kernels
from raywarp.core.shade.gi.cube import FACES, FILLED_BIT, INSIDE_BIT, WALL_STEPS, Cube
from raywarp.core.shade.gi.groups import group_used
from raywarp.core.shade.gi.probes import (
  MISS_DISTANCE,
  face_axis,
  fibonacci_direction,
  probe_cell,
  probe_corner,
  probe_position,
)
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import flood as light_flood
from raywarp.core.shade.lights import punctual, sources
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials import material
from raywarp.core.shade.materials.evaluate import make_eval_surface
from raywarp.core.shade.materials.material import LayeredMaterials, Materials
from raywarp.core.shade.materials.octahedral import pack_unit

wp.set_module_options(dict(WF_MODULE_OPTIONS))


# The lights a probe ray's hit traces: every one of a list of at most EXACT_LIGHTS; of a longer one
# the first LEADING_LIGHTS and DRAWN_LIGHTS for the others. So a hit queues at most EXACT_LIGHTS
# shadow rays. A cell of the light grid lists its strongest lights first, so the others are weak and
# each is drawn from DRAWN_FROM. A list in any other order can hide a strong one: all of it is
# looked at, and its suns, at most MOST_SUNS, are traced too (one that a roof hides, drawn in place
# of the lamps below it, would lose their light).
EXACT_LIGHTS: Final = 64
LEADING_LIGHTS: Final = 16
DRAWN_LIGHTS: Final = 12
MOST_SUNS: Final = EXACT_LIGHTS - LEADING_LIGHTS - DRAWN_LIGHTS
DRAWN_FROM: Final = 4

# What `LayerRays.flags` holds: whether the ray still travels, then what a placement ray found
# (its instance + 1 from bit 4 on) or how far the record of a probe ray is.
_ACTIVE: Final = 1
_BACK: Final = 2  # placement: the hit is the back face of a solid
_HIT: Final = 4
_BEHIND: Final = 8  # placement: the hit is the far side of a two-sided surface
_FOUND: Final = 2  # probe: the first solid surface's distance is recorded
_PLACED: Final = 4  # probe: the hit that a later update relights is recorded

# Rays of a cell of the ambient cube: to the 8 probes around it, then along the 6 half axes.
WALL_RAYS: Final = 14


@wp.struct
class LayerRays:
  """Rays that pass through layers: each restarts behind a surface it does not stop at."""

  world: wp.array1d[wp.int32]  # whose cut-outs it meets
  origin: wp.array1d[wp.vec3]
  direction: wp.array1d[wp.vec3]
  length: wp.array1d[wp.float32]
  travelled: wp.array1d[wp.float32]
  dist: wp.array1d[wp.float32]  # of the surface found, else MISS_DISTANCE
  flags: wp.array1d[wp.int32]
  queued: wp.array1d[wp.int32]  # the ray at each place of the closest-hit batch (`make_emit`)


@wp.struct
class ProbeRays:
  """What probe rays carry through their layers besides `LayerRays`, and record of their hits."""

  stream: wp.array1d[wp.int32]
  throughput: wp.array1d[wp.float32]
  tint: wp.array1d[wp.vec3]
  sky: wp.array1d[wp.float32]
  weight: wp.array1d[wp.vec3]
  at: wp.array1d[wp.float32]
  normals: wp.array1d[wp.vec2ui]


@wp.func
def _start(
  # Out:
  rays: LayerRays,
  # In:
  i: int,
  world: int,
  origin: wp.vec3,
  direction: wp.vec3,
  length: float,
):
  """Starts ray `i` in `world`."""
  rays.world[i] = world
  rays.origin[i] = origin
  rays.direction[i] = direction
  rays.length[i] = length
  rays.travelled[i] = 0.0
  rays.flags[i] = wp.static(_ACTIVE)


@wp.func
def _push(
  # Out:
  cb: ClosestBatch,
  # In:
  i: int,
  world: int,
  origin: wp.vec3,
  direction: wp.vec3,
  length: float,
):
  """Queues ray `i` against `world`'s geometry, both faces (length <= 0: not traced)."""
  _push_closest_ray(cb, i, origin, direction, length, _pack_wf(world, wp.static(CL_FLAG_UNCULLED)))


@wp.func
def _skip(
  # Out:
  cb: ClosestBatch,
  # In:
  i: int,
):
  """Leaves slot `i` of the batch without a ray."""
  cb.ray0[i] = wp.vec4(0.0, 0.0, 0.0, -1.0)


@functools.cache
def make_emit() -> wp.Kernel:
  """Queues the rays that still travel, without gaps: few pass the first surface."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def emit(
    # Out:
    rays: LayerRays,
    cb: ClosestBatch,
  ):
    """Queues ray `tid` over the length it has left, at the next free place (`LayerRays.queued`)."""
    i = wp.tid()
    if (rays.flags[i] & wp.static(_ACTIVE)) == 0:
      return
    k = warp_atomic_alloc(cb.count)
    rays.queued[k] = i
    _push(cb, k, rays.world[i], rays.origin[i], rays.direction[i], rays.length[i] - rays.travelled[i])

  return emit


# ---------------------------------------------------------------------------
# The far side of curves, which OptiX does not report: a second ray, backwards
# ---------------------------------------------------------------------------


@functools.cache
def make_backface_emit() -> wp.Kernel:
  """Emits reverse rays from forward hits back toward origins (OptiX curve back-face recovery)."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  @concrete(geo=WavefrontGeo)
  def backface_emit(
    # Model:
    geo: WavefrontGeo,
    # In:
    cb_fwd: ClosestBatch,
    # Out:
    cb_rev: ClosestBatch,
  ):
    """For each active forward ray `i`, emits the ray back from its hit (or from `BACK_REACH`)."""
    i = wp.tid()
    r0 = cb_fwd.ray0[i]
    max_dist = r0[3]
    if max_dist <= 0.0:
      cb_rev.ray0[i] = wp.vec4(0.0, 0.0, 0.0, -1.0)
      return
    origin = wp.vec3(r0[0], r0[1], r0[2])
    direction = cb_fwd.direction[i]
    v_fwd = load_vis_raw(cb_fwd.vis, i)
    gi = vis_gi(v_fwd)
    end = wp.min(max_dist, wp.static(gi_kernels.BACK_REACH)) if gi == -1 else vis_t(v_fwd)
    start = origin + direction * end
    end -= ray_offset(start, offset_floor(geo, gi))
    if end <= 0.0:
      cb_rev.ray0[i] = wp.vec4(0.0, 0.0, 0.0, -1.0)
      return
    _push_closest_ray(cb_rev, i, origin + direction * end, -direction, end, cb_fwd.meta[i])

  return backface_emit


@functools.cache
def make_backface_merge() -> wp.Kernel:
  """Merges reverse-ray hits into `cb_fwd.vis` where they are nearer."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def backface_merge(
    # In:
    cb_rev: ClosestBatch,
    # Out:
    cb_fwd: ClosestBatch,
  ):
    """Replaces `cb_fwd.vis[i]` when the reverse ray finds a nearer exit face."""
    i = wp.tid()
    end = cb_rev.ray0[i][3]
    if end <= 0.0:
      return
    v_rev = load_vis_raw(cb_rev.vis, i)
    r_gi = vis_gi(v_rev)
    if r_gi == -1:
      return
    r_t = vis_t(v_rev)
    if r_t >= end:
      return
    store_vec4ui(cb_fwd.vis.data, i, wp.vec4ui(v_rev[0], wp.cast(end - r_t, wp.uint32), v_rev[2], v_rev[3]))

  return backface_merge


@functools.cache
def make_grid_emit() -> wp.Kernel:
  """Emits light-grid visibility occlusion rays for a chunk of `flood.Pass` pairs into `sq`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def grid_emit(
    # Model:
    lit: Lights,
    # In:
    g: light_flood.Pass,
    first: int,
    # Out:
    sq: ShadowBatch,
  ):
    """Emits 1 (punctual/directional) or up to 5 (area) occlusion rays for pair `first + tid`."""
    local = wp.tid()
    sq.shadow_aov[local] = 0.0
    i = first + local
    pair = g.pairs[i]
    samples = wp.where(pair >= wp.static(light_flood.MARKED), 1, 5)
    pair = pair & wp.static(light_flood.MARKED - 1)
    q = pair // g.nchunk
    li = g.light0 + pair - q * g.nchunk
    light = punctual.fetch(lit, 0, li)
    if not light.active:
      return
    ijk = light_flood.lattice_ijk(g.dims, q)
    p = g.origin + wp.vec3(float(ijk[0]), float(ijk[1]), float(ijk[2])) * (0.5 * g.cell)
    if light.shape != wp.static(area_lights.SHAPE_NONE):
      a = area_lights.area_of(light)
      one_sided = a.shape == wp.static(area_lights.SHAPE_RECT) or a.shape == wp.static(area_lights.SHAPE_DISK)
      if a.range > 0.0 and wp.length(a.center - p) > a.range + g.cell:
        return
      if one_sided and wp.dot(p - a.center, a.normal) <= 0.0:
        return
      for s in range(samples):
        to_l = area_lights.shape_ray(a, p, s)
        dist = wp.length(to_l)
        if dist <= 0.0:
          sq.shadow_aov[local] = 1.0
          return
        _push_shadow_ray(
          sq, p, to_l / dist, dist * wp.static(area_lights.SHADOW_END), wp.vec3(1.0), 0, wp.static(SH_FLAG_SHADOW_AOV), local
        )
      return
    if light.type == wp.static(punctual.LIGHT_DIRECTIONAL):
      _push_shadow_ray(
        sq, p, -light.dir, wp.static(UNBOUNDED_SHADOW_DIST), wp.vec3(1.0), 0, wp.static(SH_FLAG_SHADOW_AOV), local
      )
      return
    to_l = light.pos - p
    dist = wp.length(to_l)
    if light.range > 0.0 and dist > light.range + g.cell:
      return
    if dist <= 0.0:
      sq.shadow_aov[local] = 1.0
      return
    inv_d = 1.0 / dist
    l_dir = to_l * inv_d
    # Conservative cone / hemisphere culling for punctual spot and cosine emitters: skip lattice
    # points strictly outside the outer cone (or behind a cosine emitter's horizon) even after
    # accounting for a half-cell ball angular margin.
    r_ball = 0.5 * g.cell
    if dist > r_ball and (light.type == wp.static(punctual.LIGHT_SPOT) or light.type == wp.static(punctual.LIGHT_COSINE)):
      cos_t = wp.clamp(wp.dot(-l_dir, light.dir), -1.0, 1.0)
      sin_m = r_ball * inv_d
      cos_m = wp.sqrt(wp.max(1.0 - sin_m * sin_m, 0.0))
      sin_t = wp.sqrt(wp.max(1.0 - cos_t * cos_t, 0.0))
      cos_best = wp.where(cos_t >= cos_m, 1.0, cos_t * cos_m + sin_t * sin_m)
      if light.type == wp.static(punctual.LIGHT_COSINE) and cos_best <= 0.0:
        return
      if light.cos_outer > wp.static(punctual.NO_CONE) and cos_best < light.cos_outer:
        return
    _push_shadow_ray(
      sq, p, l_dir, dist * wp.static(area_lights.SHADOW_END), wp.vec3(1.0), 0, wp.static(SH_FLAG_SHADOW_AOV), local
    )

  return grid_emit


@functools.cache
def make_grid_finish() -> wp.Kernel:
  """Marks reached `flood.Pass` pairs (`-1 - pair`) from `ShadowBatch.shadow_aov`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def grid_finish(
    # In:
    g: light_flood.Pass,
    first: int,
    sq: ShadowBatch,
  ):
    """Updates `g.pairs[first + tid]` when any occlusion ray was unoccluded."""
    local = wp.tid()
    if sq.shadow_aov[local] > 0.0:
      i = first + local
      pair = g.pairs[i] & wp.static(light_flood.MARKED - 1)
      g.pairs[i] = -1 - pair

  return grid_finish


# ---------------------------------------------------------------------------
# Placement: survey, static, walls, ao
# ---------------------------------------------------------------------------


@functools.cache
def make_survey_emit() -> wp.Kernel:
  """Queues survey rays (`RELOCATE_RAYS` per moving point)."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def survey_emit(
    # In:
    q: gi_kernels.SurveyLaunch,
    first: int,
    # Out:
    cb: ClosestBatch,
  ):
    """Queues survey ray `first + tid`: ray r of a point."""
    i = wp.tid()
    unit = first + i
    r = unit // q.npoint
    point = q.first + (unit - r * q.npoint)
    if q.moving[point] == 0:
      _skip(cb, i)
      return
    _push(cb, i, 0, q.origins[point], fibonacci_direction(r, wp.static(gi_kernels.RELOCATE_RAYS)), 1.0e30)

  return survey_emit


@functools.cache
def make_survey_finish() -> wp.Kernel:
  """Writes what each survey ray met (`SurveyLaunch.kinds`, `dists`)."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  @concrete(geo=WavefrontGeo, mats=Materials)
  def survey_finish(
    # Model:
    geo: WavefrontGeo,
    mats: Materials,
    # In:
    q: gi_kernels.SurveyLaunch,
    first: int,
    cb: ClosestBatch,
  ):
    """Classifies the hit of survey ray `first + tid`."""
    i = wp.tid()
    unit = first + i
    r = unit // q.npoint
    point = q.first + (unit - r * q.npoint)
    if q.moving[point] == 0:
      return
    d = fibonacci_direction(r, wp.static(gi_kernels.RELOCATE_RAYS))
    hit = decode_vis_hit(geo, mats, cb.vis, 0, i, q.origins[point], d)
    kind = wp.static(gi_kernels.SURVEY_NONE)
    dist = 1.0e30
    if hit.instance_id != -1:
      dist = hit.dist
      passed = hit.instance_id >= 0 and hit.instance_id < q.see_through.shape[0] and q.see_through[hit.instance_id] != 0
      if not passed:
        if gi_kernels.back_face(geo, hit, d):
          kind = wp.static(gi_kernels.SURVEY_BACK)
        elif wp.dot(hit.normal, d) > 0.0:
          kind = wp.static(gi_kernels.SURVEY_TWOSIDED_BACK) | ((hit.instance_id + 1) << 2)
        else:
          kind = wp.static(gi_kernels.SURVEY_FRONT)
    q.kinds[point, r] = kind
    q.dists[point, r] = dist

  return survey_finish


@functools.cache
def make_free_step() -> wp.Kernel:
  """Takes placement rays past glass, or ends them at the first surface that is not."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  @concrete(geo=WavefrontGeo, mats=Materials)
  def free_step(
    # Model:
    geo: WavefrontGeo,
    mats: Materials,
    # In:
    see_through: wp.array1d[wp.int32],
    cb: ClosestBatch,
    # Out:
    rays: LayerRays,
  ):
    """Reads the hit of the queued ray `tid`: the next start, or the distance and what was hit."""
    k = wp.tid()
    i = rays.queued[k]
    o = rays.origin[i]
    d = rays.direction[i]
    hit = decode_vis_hit(geo, mats, cb.vis, 0, k, o, d)
    t = rays.travelled[i] + hit.dist
    if hit.instance_id == -1 or t >= rays.length[i]:
      rays.flags[i] = 0
      return
    if hit.instance_id >= 0 and hit.instance_id < see_through.shape[0]:
      if see_through[hit.instance_id] != 0:
        rays.origin[i] = o + d * (hit.dist + ray_offset(o + d * hit.dist, offset_floor(geo, hit.instance_id)))
        rays.travelled[i] = t
        return
    flags = wp.static(_HIT) | (((hit.instance_id + 1) & 0x07FFFFFF) << 4)
    if gi_kernels.back_face(geo, hit, d):
      flags = flags | wp.static(_BACK)
    elif wp.dot(hit.normal, d) > 0.0:
      flags = flags | wp.static(_BEHIND)
    rays.dist[i] = t
    rays.flags[i] = flags

  return free_step


@functools.cache
def make_static_start() -> wp.Kernel:
  """Starts the rays of the static bake."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def static_start(
    # In:
    q: gi_kernels.StaticLaunch,
    first: int,
    # Out:
    rays: LayerRays,
  ):
    """Starts ray `first + tid`: ray r of a probe."""
    i = wp.tid()
    unit = first + i
    r = unit // q.nprobe
    probe = q.first + (unit - r * q.nprobe)
    if q.active[probe] == 0:
      rays.flags[i] = 0
      return
    x = probe % q.counts[0]
    y = (probe // q.counts[0]) % q.counts[1]
    z = probe // (q.counts[0] * q.counts[1])
    at = q.origin + wp.cw_mul(q.spacing, wp.vec3(float(x), float(y), float(z))) + q.offset[probe]
    _start(rays, i, 0, at, q.dirs[r], q.length)

  return static_start


@functools.cache
def make_static_finish() -> wp.Kernel:
  """Writes the static rays' distances (`StaticLaunch.ray_radiance`)."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def static_finish(
    # In:
    q: gi_kernels.StaticLaunch,
    first: int,
    rays: LayerRays,
  ):
    """Writes the distance of ray `first + tid`, negative at a back face."""
    i = wp.tid()
    unit = first + i
    r = unit // q.nprobe
    probe = q.first + (unit - r * q.nprobe)
    fl = rays.flags[i]
    t = wp.static(MISS_DISTANCE)
    if (fl & wp.static(_HIT)) != 0:
      t = rays.dist[i]
      if (fl & wp.static(_BACK)) != 0:
        t = t * wp.static(gi_kernels.BACKFACE_DISTANCE)
    q.ray_radiance[probe, r] = wp.vec4(0.0, 0.0, 0.0, t)

  return static_finish


@wp.func
def _wall_texel(cube: Cube, t: int) -> wp.vec3i:
  """Texel `t` of the ambient cube, as (i, j, k)."""
  nx = cube.counts[0]
  ny = cube.counts[1]
  return wp.vec3i(t % nx, (t // nx) % ny, t // (nx * ny))


@functools.cache
def make_walls_start() -> wp.Kernel:
  """Starts the `WALL_RAYS` rays of each texel."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def walls_start(
    # In:
    q: gi_kernels.WallsLaunch,
    first: int,
    # Out:
    rays: LayerRays,
  ):
    """Starts ray `tid` of the batch whose first texel is `first`."""
    i = wp.tid()
    texel = i // wp.static(WALL_RAYS)
    r = i - texel * wp.static(WALL_RAYS)
    vol = q.vol
    c = _wall_texel(vol.cube, first + texel)
    p = gi_kernels.texel_centre(vol.cube, c[0], c[1], c[2])
    if r >= 8:
      _start(rays, i, 0, p, face_axis(r - 8), wp.static(MISS_DISTANCE))
      return
    base, alpha = probe_cell(vol, p)
    probe, _t = probe_corner(vol, base, alpha, r)
    rays.flags[i] = 0
    if vol.active[probe] == 0:
      return
    to = probe_position(vol, probe) - p
    dist = wp.length(to)
    if dist > 1.0e-6:
      _start(rays, i, 0, p, to / dist, dist)

  return walls_start


@functools.cache
def make_walls_finish() -> wp.Kernel:
  """Packs the rays of each texel into `WallsLaunch.walls`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def walls_finish(
    # In:
    q: gi_kernels.WallsLaunch,
    first: int,
    rays: LayerRays,
  ):
    """Writes texel `first + tid`: how far each half axis is free, which probes it sees, and
    whether it is inside a solid. Where two solids touch, a ray reports the face of either, so the
    count behind `INSIDE_BIT` can differ; `FILLED_BIT` needs one axis that leaves a solid both
    ways."""
    texel = wp.tid()
    vol = q.vol
    c = _wall_texel(vol.cube, first + texel)
    p = gi_kernels.texel_centre(vol.cube, c[0], c[1], c[2])
    base, alpha = probe_cell(vol, p)
    first_ray = texel * wp.static(WALL_RAYS)

    sight = int(0)
    for corner in range(8):
      probe, _t = probe_corner(vol, base, alpha, corner)
      if vol.active[probe] != 0 and (rays.flags[first_ray + corner] & wp.static(_HIT)) == 0:
        sight = sight | (1 << corner)

    backs = int(0)
    behinds = int(0)
    same_solid = int(0)
    filled = int(0)
    for a in range(3):
      length = 1.0 / vol.cube.inv_cell[a]
      packed = int(0)
      both = int(0)
      backs_before = backs + 0
      for side in range(2):
        ray = first_ray + 8 + 2 * a + side
        fl = rays.flags[ray]
        free = float(1.0)
        if (fl & wp.static(_HIT)) != 0:
          free = wp.min(rays.dist[ray] / length, 1.0)
          if (fl & wp.static(_BACK)) != 0:
            backs += 1
          if (fl & wp.static(_BACK | _BEHIND)) != 0:
            behinds += 1
            both += 1
        packed = packed * 256 + int(wp.floor(free * wp.static(float(WALL_STEPS))))
      q.walls[c[2], c[1], c[0], a] = wp.uint16(packed)
      solid = rays.flags[first_ray + 8 + 2 * a] >> 4
      if both == 2 and solid == (rays.flags[first_ray + 9 + 2 * a] >> 4) and solid != 0:
        same_solid += 1
        filled = 1
      if backs - backs_before == 2:
        filled = 1

    inside = wp.static(gi_kernels.INSIDE_AXES)
    if backs >= inside or (behinds >= inside and same_solid >= 2):
      sight = sight | (1 << wp.static(INSIDE_BIT))
      filled = 1
    q.walls[c[2], c[1], c[0], 3] = wp.uint16(sight | (filled << wp.static(FILLED_BIT)))

  return walls_finish


@functools.cache
def make_ao_start() -> wp.Kernel:
  """Starts the `AO_RAYS` contact-occlusion rays of each listed texel."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def ao_start(
    # In:
    q: gi_kernels.AoLaunch,
    first: int,
    # Out:
    rays: LayerRays,
  ):
    """Starts ray `tid` of the batch whose first listed texel is `first`."""
    i = wp.tid()
    n = wp.static(gi_kernels.AO_RAYS)
    texel = i // n
    c = q.cells[first + texel]
    _start(rays, i, 0, gi_kernels.texel_centre(q.cube, c[0], c[1], c[2]), fibonacci_direction(i - texel * n, n), q.reach)

  return ao_start


@functools.cache
def make_ao_finish() -> wp.Kernel:
  """Reduces the rays of each listed texel into the 6 directions of `AoLaunch.ao`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def ao_finish(
    # In:
    q: gi_kernels.AoLaunch,
    first: int,
    rays: LayerRays,
  ):
    """Writes the openness of listed texel `first + tid`."""
    texel = wp.tid()
    c = q.cells[first + texel]
    n = wp.static(gi_kernels.AO_RAYS)
    occluded = wp.vector(0.0, length=6, dtype=float)
    weight = wp.vector(0.0, length=6, dtype=float)
    inv_reach = 1.0 / wp.max(q.reach, 1.0e-20)
    for r in range(n):
      d = fibonacci_direction(r, n)
      free = float(1.0)
      if (rays.flags[texel * n + r] & wp.static(_HIT)) != 0:
        free = wp.min(rays.dist[texel * n + r] * inv_reach, 1.0)
      occ = (1.0 - free) * wp.static(gi_kernels.CONTACT_AO_STRENGTH)
      for f in range(wp.static(FACES)):
        w = wp.max(0.0, wp.dot(d, face_axis(f)))
        occluded[f] += occ * w
        weight[f] += w
    for f in range(wp.static(FACES)):
      q.ao[c[2], c[1], c[0], f] = wp.uint8(int(wp.round(255.0 * (1.0 - occluded[f] / wp.max(weight[f], 1.0e-9)))))

  return ao_finish


# ---------------------------------------------------------------------------
# The light of a probe ray
# ---------------------------------------------------------------------------


@wp.func
def _bounce_albedo(lobes: material.Lobes) -> wp.vec3:
  """The share of uniform light a probe hit sends back along the ray, of all its lobes: the diffuse
  and specular ones under the coat, and the coat's own. A metal or a gloss bounces its light from
  the volume's irradiance too: its energy and colour are right, its direction is not."""
  base = base_ambient(lobes, wp.vec3(1.0), wp.vec3(1.0))
  return base * (1.0 - lobes.coat_albedo) + wp.vec3(lobes.coat_albedo)


@wp.func
def _sky(
  # Model:
  env: EnvironmentArrays,
  # In:
  world: int,
  direction: wp.vec3,
  spread: float,
) -> wp.vec3:
  """The light of a probe ray that leaves the scene."""
  light = env.ambient_radiance[table_row(world, env.ambient_radiance.shape[0])]
  if (env.bits & wp.static(toggles.SETTING_ENV_LIT)) != 0 and (env.params.rt.flags & wp.static(toggles.ENV_LIT)) != 0:
    light = light + env_radiance(env, env.params, world, direction, spread)
  return light


@wp.struct
class RayPoint:
  """A probe ray's hit, as its lights see it, and where the light that reaches it goes."""

  world: int
  point: wp.vec3
  direction: wp.vec3  # of the ray
  normal: wp.vec3
  nov: float
  share: wp.vec3  # of the hit's light, that the layers in front let through
  seed: int
  stream: int
  slot: int  # the row that shadow rays add to; with shared shadows the row of light 0's visibility
  shadow_flags: int


@functools.cache
def _make_light_hit(*, shared_shadows: bool):  # noqa: PLR0915 (one hit: its surface, every light, the indirect light)
  """Returns the one function that lights the hit of a probe ray. Its shadows: rays it queues, or
  (`shared_shadows`) the visibility of each light, traced before and shared by all worlds."""
  f = WAVEFRONT_GI_FEATURES
  shading_lobes = material.lobes_of(f)
  relative_emission = material.make_relative_emission(f)
  evaluators, source = make_gi_light_evaluators()
  frame_of, unshadowed = evaluators.context, evaluators.unshadowed
  begin, light_of, remainder = source.begin_for or source.begin, source.light_of, source.remainder

  @wp.func
  def light_hit(  # noqa: PLR0915
    # Model:
    geo: WavefrontGeo,
    lit: Lights,
    env: EnvironmentArrays,
    # In:
    h: RayPoint,
    surf: material.Surface,
    # In / Out:
    sq: ShadowBatch,
  ) -> tuple[wp.vec3, wp.vec3, wp.vec3]:
    """(light that needs no shadow ray, albedo, irradiance the volume holds) of a hit."""
    h.nov = wp.max(wp.dot(h.normal, -h.direction), 1.0e-4)
    lobes = shading_lobes(env.dfg_lut, surf, h.nov)
    frame = frame_of(lit, lobes, h.normal, -h.direction, h.nov)
    relative = relative_emission(env.params.relative_emission, surf)
    light = emission_radiance(surf.emissive, exposure_at(env.exposure, h.world), relative)
    shadowed = (geo.rt.flags & geo.bits2 & wp.static(toggles.SHADOWS)) != 0
    slots, first, last, rest = begin(geo, lit, h.world, h.point, h.normal, surf.instance_id)  # pyrefly: ignore[bad-argument-count]
    # A long list: its suns, its leading lights, then draws. Its other lights are cut into equal
    # strata (of one light each where the list has no order); one light is drawn from each stratum,
    # and one of each group of strata, by its light, stands for the group.
    exact = last - first
    draws = int(0)
    searched = int(0)
    if exact > wp.static(EXACT_LIGHTS):
      exact = wp.static(LEADING_LIGHTS)
      draws = last - first - exact
      if slots == wp.static(sources.STATIC_CELL):
        draws = wp.min(draws, wp.static(DRAWN_LIGHTS * DRAWN_FROM))
      searched = wp.where(slots == wp.static(sources.STATIC_CELL), 0, draws)
    width = float(last - first - exact) / float(wp.max(draws, 1))
    group = int(-1)
    rng = wp.rand_init(h.seed ^ 0x517CC1B7, h.stream)
    li = int(-1)
    c = wp.vec3(0.0)
    caster = bool(False)
    weight = float(0.0)
    total = float(0.0)
    nsun = int(0)
    last_sun = int(-1)
    for k in range(-searched, exact + draws):
      drawn = k - exact
      j = wp.where(k < 0, last, first) + k
      if drawn >= 0:
        j = wp.min(first + exact + int((float(drawn) + wp.randf(rng)) * width), last - 1)
      lj = light_of(lit, slots, j)
      candidate = punctual.fetch(lit, h.world, lj)
      sun = candidate.type == wp.static(punctual.LIGHT_DIRECTIONAL)
      if k < 0:
        if not sun or nsun == wp.static(MOST_SUNS):
          continue
        nsun += 1
        last_sun = j
      cj, casts = unshadowed(lit, candidate, lobes, frame, h.point, h.normal, -h.direction, h.nov)
      if drawn < 0:
        li, c, caster = lj, cj, casts
      else:
        if drawn * wp.static(DRAWN_LIGHTS) // draws != group:
          group = drawn * wp.static(DRAWN_LIGHTS) // draws
          total = 0.0
          c = wp.vec3(0.0)
        own = wp.where(sun and j <= last_sun, 0.0, cj[0] + cj[1] + cj[2])
        total += own
        if wp.randf(rng) * total < own:
          li, c, caster, weight = lj, cj, casts, own
        if (drawn + 1) * wp.static(DRAWN_LIGHTS) // draws == group or total <= 0.0:
          continue
        c = c * (width * total / weight)
      if not (shadowed and caster and wp.length_sq(c) > 0.0):
        light += c
      elif wp.static(shared_shadows):
        light += wp.cw_mul(c, sq.accum_direct[h.slot + li])
      else:
        ray = wp.cw_mul(h.share, c)
        if wp.length_sq(ray) > 0.0:
          source_light = punctual.fetch(lit, h.world, li)
          at = surf.origin
          _emit_light_shadows(
            geo, lit, sq, h.world, source_light, li, h.point, h.normal, at, h.seed, h.stream, ray, h.slot, h.shadow_flags
          )
    light += remainder(rest, lobes)
    e = gi_lib.irradiance(env.gi, h.world, h.point, surf.ambient_normal, surf.outward)
    return light, _bounce_albedo(lobes) * surf.occlusion, wp.vec3(e[0], e[1], e[2])

  return light_hit


@functools.cache
def make_shade_layer() -> wp.Kernel:  # noqa: C901, PLR0915 (one layer: sky, back faces, coverage, light, record)
  """Lights the hit of each probe ray and takes the ray on behind it, if light comes through."""
  f = WAVEFRONT_GI_FEATURES
  eval_surface = make_eval_surface(f)
  coverage = layer.make_coverage(f, fold=False)
  light_hit = _make_light_hit(shared_shadows=False)

  @wp.kernel(**wf_kernel_options(max_registers=96))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def shade_layer(  # noqa: C901, PLR0915 (as above)
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    env: EnvironmentArrays,
    # In:
    cb: ClosestBatch,
    first: int,
    spread: float,
    updates: wp.array1d[wp.int32],
    record: int,
    # Out:
    rays: LayerRays,
    probe: ProbeRays,
    sq: ShadowBatch,
  ):
    """Adds the light of queued ray `first + tid`'s hit to `sq.accum_hdr`, and queues its shadow
    rays (`record`: also what a later update relights the hit with; `updates`: the update's number,
    if any)."""
    k = first + wp.tid()
    if k >= cb.count[0]:
      return
    i = rays.queued[k]
    fl = rays.flags[i]
    world = rays.world[i]
    d = rays.direction[i]
    throughput = probe.throughput[i]
    tint = probe.tint[i]
    transmissive = (geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0

    hit = decode_vis_hit(geo, mats, cb.vis, world, k, rays.origin[i], d)
    if hit.instance_id == -1:
      sky = _sky(env, world, d, spread) * throughput
      if transmissive:
        sky = wp.cw_mul(sky, tint)
      sq.accum_hdr[i] = sq.accum_hdr[i] + sky
      if record != 0:
        sq.accum_direct[i] = sq.accum_direct[i] + sky
        probe.sky[i] = throughput
      rays.flags[i] = 0
      return

    h = RayPoint()
    h.world = world
    h.point = rays.origin[i] + d * hit.dist
    h.direction = d
    if updates.shape[0] > 0:
      h.seed = wp.static(gi_kernels.SEED_STRIDE) * updates[0]
    h.stream = probe.stream[i]
    h.slot = i
    h.shadow_flags = wp.where(record != 0, wp.static(SH_FLAG_DIRECT), 0)
    t = rays.travelled[i] + hit.dist
    behind = h.point + d * ray_offset(h.point, offset_floor(geo, hit.instance_id))
    surf, normal = eval_surface(geo, mats, world, hit, h.point, d, spread * t)
    h.normal = normal
    layered = (env.params.rt.flags & env.bits2 & wp.static(toggles.TRANSPARENCY)) != 0
    opacity = float(1.0)
    if layered:
      opacity = wp.clamp(surf.alpha, 0.0, 1.0)
      if opacity < wp.static(material.OPAQUE) and wp.dot(hit.normal, d) > 0.0:
        rays.travelled[i] = t
        rays.origin[i] = behind
        return

    solid = opacity >= wp.static(probe_lib._SOLID)
    if solid and (fl & wp.static(_FOUND)) == 0:
      fl = fl | wp.static(_FOUND)
      rays.dist[i] = t
      if opacity >= wp.static(material.OPAQUE) and gi_kernels.back_face(geo, hit, d):
        sq.accum_hdr[i] = wp.vec3(0.0)
        if record != 0:
          sq.accum_direct[i] = wp.vec3(0.0)
          rays.dist[i] = wp.static(gi_kernels.BACKFACE_DISTANCE) * t
          probe.sky[i] = 0.0
          probe.weight[i] = wp.vec3(0.0)
          probe.at[i] = -1.0
        rays.flags[i] = 0
        return

    if panel_light(mats, lit, world, hit.instance_id):
      surf.emissive = wp.vec3(0.0)
    if layered and transmissive:
      cover = coverage(geo, env, surf, normal, d, hit)
      share, through, tint = layer.composite_transmissive(wp.vec3(0.0), throughput, tint, wp.vec3(1.0), cover)
    else:
      share, through = layer.composite(wp.vec3(0.0), throughput, wp.vec3(1.0), opacity)
    h.share = share

    light, albedo, irradiance = light_hit(geo, lit, env, h, surf, sq)
    light = wp.cw_mul(share, light)
    weight = wp.cw_mul(share, albedo)
    sq.accum_hdr[i] = sq.accum_hdr[i] + light + wp.cw_mul(weight, irradiance)
    if record != 0:
      sq.accum_direct[i] = sq.accum_direct[i] + light
      probe.weight[i] = probe.weight[i] + weight
      if (fl & wp.static(_PLACED)) == 0:
        probe.at[i] = t
        probe.normals[i] = wp.vec2ui(pack_unit(surf.ambient_normal), pack_unit(surf.outward))
        if solid:
          fl = fl | wp.static(_PLACED)
    if through < wp.static(layer.MIN_THROUGHPUT):
      rays.flags[i] = 0
      return
    probe.throughput[i] = through
    probe.tint[i] = tint
    rays.travelled[i] = t
    rays.origin[i] = behind
    rays.flags[i] = fl

  return shade_layer


# ---------------------------------------------------------------------------
# An update's probe rays (`ProbeLaunch`)
# ---------------------------------------------------------------------------


@wp.struct
class ProbeRay:
  """Which ray of a `ProbeLaunch` a unit is."""

  ray: int
  probe: int
  group: int  # among all groups
  row: int  # of the launch's outputs


@wp.func
def _probe_ray(env: EnvironmentArrays, q: gi_kernels.ProbeLaunch, unit: int) -> ProbeRay:
  """Unit `unit` of the launch: probes vary fastest, then rays, then groups."""
  p = ProbeRay()
  per_group = q.nray * q.nprobe
  group = unit // per_group
  unit = unit - group * per_group
  p.ray = unit // q.nprobe
  p.probe = q.first + (unit - p.ray * q.nprobe)
  p.group = q.first_group + group
  p.row = group * env.gi.nprobe + p.probe
  return p


@wp.func
def _start_probe_ray(
  # Out:
  probe: ProbeRays,
  sq: ShadowBatch,
  # In:
  i: int,
  stream: int,
):
  """Starts what probe ray `i` carries: nothing in front of it, no light yet."""
  probe.stream[i] = stream
  probe.throughput[i] = 1.0
  probe.tint[i] = wp.vec3(1.0)
  sq.accum_hdr[i] = wp.vec3(0.0)


@functools.cache
def make_probe_start() -> wp.Kernel:
  """Starts the probe rays of an update."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def probe_start(
    # Model:
    env: EnvironmentArrays,
    # In:
    q: gi_kernels.ProbeLaunch,
    first: int,
    # Out:
    rays: LayerRays,
    probe: ProbeRays,
    sq: ShadowBatch,
  ):
    """Starts ray `first + tid`, unless its group does not update or its probe is off."""
    i = wp.tid()
    p = _probe_ray(env, q, first + i)
    stream = p.probe * q.nray + p.ray
    rays.dist[i] = wp.static(MISS_DISTANCE)
    rays.flags[i] = 0
    _start_probe_ray(probe, sq, i, stream)
    sq.accum_direct[i] = wp.vec3(0.0)
    probe.sky[i] = 0.0
    probe.weight[i] = wp.vec3(0.0)
    probe.at[i] = -1.0
    probe.normals[i] = wp.vec2ui(pack_unit(wp.vec3(0.0, 0.0, 1.0)), pack_unit(wp.vec3(0.0, 0.0, 1.0)))
    if not group_used(q.gate, q.rep, q.nworld, p.group) or env.gi.active[p.probe] == 0:
      return
    at = probe_position(env.gi, p.probe)
    seed = wp.static(gi_kernels.SEED_STRIDE) * q.updates[0]
    d, _mis = gi_kernels._probe_ray_dir(q.portals, at, q.dirs[p.ray], seed, stream)
    _start(rays, i, q.rep[p.group], at, d, wp.static(float(MJ_MAXVAL)))

  return probe_start


@functools.cache
def make_probe_finish() -> wp.Kernel:
  """Writes the light and the record of an update's probe rays."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def probe_finish(
    # Model:
    env: EnvironmentArrays,
    # In:
    q: gi_kernels.ProbeLaunch,
    rays: LayerRays,
    probe: ProbeRays,
    sq: ShadowBatch,
    first: int,
  ):
    """Writes ray `first + tid` (a probe that is off: no light, no hit)."""
    i = wp.tid()
    p = _probe_ray(env, q, first + i)
    if not group_used(q.gate, q.rep, q.nworld, p.group):
      return
    light = sq.accum_hdr[i]
    q.ray_radiance[p.row, p.ray] = wp.vec4(light[0], light[1], light[2], rays.dist[i])
    q.ray_sky[p.row, p.ray] = probe.sky[i]
    if q.hits.at.shape[0] != 0:
      q.hits.fixed[p.row, p.ray] = sq.accum_direct[i]
      q.hits.weight[p.row, p.ray] = wp.vec3h(probe.weight[i])
      q.hits.at[p.row, p.ray] = probe.at[i]
      q.hits.normals[p.row, p.ray] = probe.normals[i]

  return probe_finish


# ---------------------------------------------------------------------------
# Each world's own light (`RelightLaunch`)
# ---------------------------------------------------------------------------


@wp.struct
class RelightRay:
  """Which ray of a `RelightLaunch` a unit is."""

  world: int  # -1: the unit has no work this frame
  row: int  # of `sums`
  cell: int
  sample: int
  probe: int
  base: int  # the ray's number within its row: the same ray in every world


@wp.func
def _relight_idle(q: gi_kernels.RelightLaunch) -> bool:
  """Whether no world's light changed this frame."""
  return q.any_active.shape[0] > 0 and q.any_active[0] == 0 and q.any_active[1] == 0


@wp.func
def _relight_ray(q: gi_kernels.RelightLaunch, unit: int) -> RelightRay:
  """Unit `unit` of the launch: rays vary fastest, then samples, cells and rows."""
  u = RelightRay()
  nray = q.dirs.shape[0]
  per_row = q.ncell * q.nsample * nray
  row = unit // per_row
  u.base = unit - row * per_row
  sample = u.base // nray
  u.cell = sample // q.nsample
  u.sample = sample - u.cell * q.nsample
  u.probe = q.samples[u.cell, u.sample]
  u.world = -1
  if _relight_idle(q):
    return u
  if q.fixed_world >= 0:
    u.row = row
    if q.gate[0] != 0:
      u.world = q.fixed_world
    return u
  if q.world_ids.shape[0] > 0:
    if row < q.dirty_count[0]:
      u.world = q.world_ids[row]
  elif q.gate[0] != 0 or q.changed[row] != 0:
    u.world = row
  u.row = u.world
  return u


@wp.kernel(enable_backward=False)
def set_relight_count(
  # In:
  q: gi_kernels.RelightLaunch,
  n: int,
  # Out:
  count: wp.array1d[wp.int32],
):
  """Queues the `n` rays that all worlds share if a world has work (device side: the frame may be a
  recorded graph)."""
  idle = _relight_idle(q) or (q.dirty_count.shape[0] > 0 and q.dirty_count[0] == 0)
  count[0] = wp.where(idle, 0, n)


@functools.cache
def make_relight_start() -> wp.Kernel:
  """Starts relight rays that pass through layers, each world its own."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def relight_start(
    # Model:
    env: EnvironmentArrays,
    # In:
    q: gi_kernels.RelightLaunch,
    first: int,
    # Out:
    rays: LayerRays,
    probe: ProbeRays,
    sq: ShadowBatch,
  ):
    """Starts ray `first + tid`, if its world has work and its probe is on."""
    i = wp.tid()
    u = _relight_ray(q, first + i)
    rays.flags[i] = 0
    if u.world < 0:
      return
    _start_probe_ray(probe, sq, i, u.base)
    if env.gi.active[u.probe] != 0:
      d = q.dirs[u.base % q.dirs.shape[0]]
      _start(rays, i, u.world, probe_position(env.gi, u.probe), d, wp.static(float(MJ_MAXVAL)))

  return relight_start


@functools.cache
def make_relight_base_emit() -> wp.Kernel:
  """Queues the rays that all worlds share (their static geometry is world 0's)."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def relight_base_emit(
    # Model:
    env: EnvironmentArrays,
    # In:
    q: gi_kernels.RelightLaunch,
    # Out:
    cb: ClosestBatch,
  ):
    """Queues shared ray `tid`."""
    b = wp.tid()
    if _relight_idle(q):
      return
    nray = q.dirs.shape[0]
    sample = b // nray
    probe = q.samples[sample // q.nsample, sample % q.nsample]
    if env.gi.active[probe] == 0:
      _skip(cb, b)
      return
    _push(cb, b, 0, probe_position(env.gi, probe), q.dirs[b - sample * nray], wp.static(float(MJ_MAXVAL)))

  return relight_base_emit


@functools.cache
def make_relight_base_shadows() -> wp.Kernel:
  """Queues the shadow rays that all worlds share: every light that casts in some world."""
  f = WAVEFRONT_GI_FEATURES
  eval_surface = make_eval_surface(f)
  shading_lobes = material.lobes_of(f)

  @wp.kernel(**wf_kernel_options(max_registers=96))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def relight_base_shadows(
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    env: EnvironmentArrays,
    # In:
    q: gi_kernels.RelightLaunch,
    cb: ClosestBatch,
    # Out:
    sq: ShadowBatch,
  ):
    """Traces the visibility of light `li` from shared hit `tid` into
    `sq.accum_direct[tid * nlight + li]`."""
    b = wp.tid()
    if _relight_idle(q):
      return
    row = b * lit.nlight
    for li in range(lit.nlight):
      sq.accum_direct[row + li] = wp.vec3(0.0)
    r0 = cb.ray0[b]
    if r0[3] <= 0.0:
      return
    origin = wp.vec3(r0[0], r0[1], r0[2])
    d = cb.direction[b]
    hit = decode_vis_hit(geo, mats, cb.vis, 0, b, origin, d)
    if hit.instance_id == -1 or gi_kernels.back_face(geo, hit, d):
      return
    point = origin + d * hit.dist
    surf, normal = eval_surface(geo, mats, 0, hit, point, d, q.spread * hit.dist)
    lobes = shading_lobes(env.dfg_lut, surf, wp.max(wp.dot(normal, -d), 1.0e-4))
    for li in range(lit.nlight):
      light = punctual.fetch(lit, 0, li)
      active = light.active
      for w in range(1, lit.lights.shape[0]):
        if active:
          break
        active = lit.lights[w, li].active
      if not (light.cast_shadow and active):
        continue
      if (lit.bits & wp.static(toggles.CLASS_AREA)) != 0 and light.shape != wp.static(area_lights.SHAPE_NONE):
        if not area_lights.above_horizon(area_lights.area_of(light), point, normal):
          continue
      else:
        to_light = -light.dir if light.type == wp.static(punctual.LIGHT_DIRECTIONAL) else light.pos - point
        if wp.dot(normal, to_light) <= -lobes.wrap * wp.length(to_light):
          continue
      _emit_light_shadows(
        geo,
        lit,
        sq,
        0,
        light,
        li,
        point,
        normal,
        surf.origin,
        0,
        b,
        wp.vec3(1.0),
        row + li,
        wp.static(SH_FLAG_DIRECT),
      )

  return relight_base_shadows


@functools.cache
def make_relight_shade(*, shared_shadows: bool) -> wp.Kernel:
  """Lights each world's copy of the shared hits: with its own shadow rays, or (`shared_shadows`)
  with the visibility of the lights that all worlds share."""
  f = WAVEFRONT_GI_FEATURES
  eval_surface = make_eval_surface(f)
  light_hit = _make_light_hit(shared_shadows=shared_shadows)

  @wp.kernel(**wf_kernel_options(max_registers=96))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def relight_shade(
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    env: EnvironmentArrays,
    # In:
    q: gi_kernels.RelightLaunch,
    cb: ClosestBatch,
    first: int,
    # In / Out:
    sq: ShadowBatch,
  ):
    """Writes the light of ray `first + tid` to `sq.accum_hdr[tid]`."""
    i = wp.tid()
    u = _relight_ray(q, first + i)
    if u.world < 0:
      return
    sq.accum_hdr[i] = wp.vec3(0.0)
    if env.gi.active[u.probe] == 0:
      return
    origin = probe_position(env.gi, u.probe)
    d = q.dirs[u.base % q.dirs.shape[0]]
    hit = decode_vis_hit(geo, mats, cb.vis, 0, u.base, origin, d)
    if hit.instance_id == -1:
      sq.accum_hdr[i] = _sky(env, u.world, d, q.spread)
      return
    if gi_kernels.back_face(geo, hit, d):
      return
    h = RayPoint()
    h.world = u.world
    h.point = origin + d * hit.dist
    h.direction = d
    h.share = wp.vec3(1.0)
    h.stream = u.base
    h.slot = u.base * lit.nlight if wp.static(shared_shadows) else i
    surf, normal = eval_surface(geo, mats, u.world, hit, h.point, d, q.spread * hit.dist)
    h.normal = normal
    if panel_light(mats, lit, u.world, hit.instance_id):
      surf.emissive = wp.vec3(0.0)
    light, albedo, irradiance = light_hit(geo, lit, env, h, surf, sq)
    sq.accum_hdr[i] = light + wp.cw_mul(albedo, irradiance)

  return relight_shade


@functools.cache
def make_relight_finish() -> wp.Kernel:
  """Sums the light of each sample's rays over the 6 directions of its probe."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def relight_finish(
    # Model:
    env: EnvironmentArrays,
    # In:
    q: gi_kernels.RelightLaunch,
    sq: ShadowBatch,
    first: int,
  ):
    """Writes the 6 sums of the sample whose first ray is `first + tid * nray`."""
    nray = q.dirs.shape[0]
    first_ray = wp.tid() * nray
    u = _relight_ray(q, first + first_ray)
    if u.world < 0:
      return
    sums = wp.matrix(0.0, shape=(6, 3), dtype=float)
    if env.gi.active[u.probe] != 0:
      for r in range(nray):
        light = sq.accum_hdr[first_ray + r]
        if not wp.isfinite(light):
          continue
        for f in range(6):
          sums[f] += light * wp.max(wp.dot(q.dirs[r], face_axis(f)), 0.0)
    for f in range(6):
      q.sums[u.row, u.cell, u.sample * 6 + f] = sums[f]

  return relight_finish


def grid_kernels() -> list[wp.Kernel]:
  """The kernels of the light grid's visibility."""
  return [make_grid_emit(), make_grid_finish()]


def probe_kernels() -> list[wp.Kernel]:
  """The kernels of an update's probe rays."""
  return [make_emit(), make_probe_start(), make_shade_layer(), make_probe_finish()]


def bake_kernels(*, relight: bool) -> list[wp.Kernel]:
  """The kernels of a bake (`relight`: and of each world's own light), for the setup to compile."""
  bake = [
    *probe_kernels(),
    make_survey_emit(),
    make_survey_finish(),
    make_free_step(),
    make_static_start(),
    make_static_finish(),
    make_walls_start(),
    make_walls_finish(),
    make_ao_start(),
    make_ao_finish(),
  ]
  if relight:
    bake += [
      make_relight_start(),
      make_relight_base_emit(),
      make_relight_base_shadows(),
      make_relight_shade(shared_shadows=False),
      make_relight_shade(shared_shadows=True),
      make_relight_finish(),
      *wp.get_module(__name__).kernels.values(),  # `set_relight_count`
    ]
  return bake
