"""Contact ambient occlusion of the dynamic objects: an analytic occlusion of each pixel by box and
sphere proxies of the per-world instances, applied by the deferred display pass
(`post/display/deferred.py`) from the render's depth output.

GI probes and the environment's visibility are baked over the static scenery: they are blind to
the per-world instances (a robot, a grasped or a randomised object), which then cast no indirect
shadow under environment or GI light. Those instances are exactly what this pass adds: each one
is a proxy, its local box (a mesh's box, a primitive's extents) or, for a sphere, the sphere,
posed per world and camera every frame (`ProxySet.gather`, one small launch; a hidden instance
has none). A round mesh (no vertex near its box's corners, `round_meshes`: a fruit, a toy, a
bottle) gets the ellipsoid inscribed in its box, so that its occlusion is round, not the box's
rectangle. 16 x 16 pixel screen tiles list the proxies whose reach they may see (another small
launch): a pixel tests those its tile lists. The display that antialiases asks every second
traced pixel of a row and column (`half_res_vis_kernel`) and interpolates, only in the tiles that
hold an occluded one; before the other displays every pixel is darkened by its own (`darken`).
Static contacts stay the probes' and the environment's (no double darkening).

Per pixel, the view-space point and its normal come from the depth output (the normal from the
depth's differences, on each axis to the side where the surface goes on: across no silhouette and
no contact). Each proxy occludes the projected solid angle it covers (the form factor of its
silhouette; Quilez's analytic box and sphere occlusion; an ellipsoid as the sphere of its
volume in the frame that makes it one), faded to 0 at REACH times its size;
the proxies combine as independent occluders, visible = prod(1 - F_i); a proxy below the point's
tangent plane covers nothing, nor does a proxy that holds the point: it is the point's own object.
A box holds more than its mesh: what another object has inside a mesh's box stays light. A mesh
that fills little of it (flowers, a cable, a net: `FILL`) has no proxy.
No noise, no taps, no temporal state: the same pixel shows the same occlusion every frame.

Only the pixel's ambient light is darkened: what the surface in its depth reflects of the probes,
the sky and the fill, whose luminance the render writes (`OutputTable.ambient`, after the fog).
Direct light, emission, haze and traced reflections, whose rays meet the objects themselves, stay
as they are, and so does what shows through glass: glass itself darkens by its own ambient light.

With the AO on, the render writes a planar "depth" output if the outputs hold none
(`RenderSettings.written_outputs`); the strength `lighting.contact_ao` scales the occlusion (0:
off: the display kernel variant without this code, no proxies gathered).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp._base.types import NO_SHADOW, ProjectionType, ShapeType
from raywarp.core.kernels.abi.output_layout import (
  OUT_DEPTH,
  OUT_DEPTH_RADIAL,
)
from raywarp.core.kernels.abi.rays import frame_scale
from raywarp.core.kernels.abi.structs import WANT_RGB, Lens, OutputArrays, f16s, f32s, lens_coefficients, skipped
from raywarp.core.kernels.abi.tables import batched, batched1d, instance_rgba, instance_shown
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.display import store_hdr
from raywarp.core.kernels.generic import specialize
from raywarp.core.pipeline.cameras import bundle_rays_for_lens
from raywarp.core.pipeline.platform.device import host_copy, launch_bands
from raywarp.core.post.display.helpers import read_hdr
from raywarp.core.post.display.helpers import unit_world as _unit_world
from raywarp.core.post.grading import color
from raywarp.core.post.temporal.state import Temporal
from raywarp.core.trace.accel import reach
from raywarp.core.trace.rays import camera, primary

if TYPE_CHECKING:
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene
  from raywarp.core.pipeline.worlds.sharing import Layout

_OPTIONS: Final = {"enable_backward": False, "default_grid_stride": False, "fast_math": True, "max_unroll": 4}
wp.set_module_options(_OPTIONS)

# A proxy occludes out to REACH times its bounding radius (its form factor is below ~1 / REACH^2
# there): whole up to the bounding radius, the zone of a contact, then faded to 0 by FADE.
REACH: Final = 2.0
FADE: Final = REACH**2 / (REACH**2 - 1.0)
# A point within its margin times a proxy's extents is on a dynamic object (the depth's float
# rounding, a mesh's surface inside its box): it is not occluded. The margin of
# a box, a cylinder or a sphere is floor without the contact shadow (2 % of a sphere: a disc of a
# fifth of its radius): it holds the rounding alone. An ellipsoid's is wider for the round meshes,
# whose vertices leave theirs.
INSIDE: Final = 1.02
INSIDE_STANDING: Final = 1.001
# The same for a proxy without thickness (a flat mesh: a sheet, a label), whose share is nothing:
# INSIDE_DEPTH times the point's distance is added, some 80 roundings of the float32 depth.
INSIDE_DEPTH: Final = 1.0e-5
# A neighbour further than BEND times its distance off a pixel's plane may lie on another object.
BEND: Final = 0.02
# It is the other side of a contact within CONTACT times the camera's distance.
CONTACT: Final = 0.1
# The steps of the half-resolution occlusion (`half_res_vis_kernel`), beside 4 bits in a uint16.
LEVELS: Final = 4095
# A round cross-section's box: the square of the disc's area (half side r sqrt(pi) / 2), so a
# cylinder's or capsule's proxy covers as much as the shape, not its bounding square.
ROUND: Final = math.sqrt(math.pi) / 2.0
# A mesh is round (its proxy the ellipsoid inscribed in its box) when its vertices stay away from
# the box's corners: the mean over the 8 corners of the distance to the nearest vertex, over the
# box's half diagonal, is at least ROUND_GAP. A sphere's is 1 - 1 / sqrt(3) = 0.42, a cylinder of
# height = diameter 0.24, any box-like mesh (a vertex at each corner) 0: the threshold sits between
# boxes and the roundest prisms.
ROUND_GAP: Final = 0.2
# A mesh has a proxy if its object stops at least FILL of the light that crosses it, in
# _FILL_RAYS rays (`_solid_halves`). In real scenes: flowers 0.2, cables, nets and fences less;
# baskets, chairs, a robot's legs 0.4; pallets and cartons 0.9.
FILL: Final = 0.3
_FILL_RAYS: Final = 1024
# The screen rectangle that no tile overlaps.
_NOWHERE: Final = wp.vec4(1.0e30, 1.0e30, -1.0e30, -1.0e30)
# The view-space points of a quad of pixels, one a row.
_Quad = wp.types.matrix((4, 3), float)
# Proxy kinds: the occluder's form factor is a box's but for spheres and ellipsoids, and a point is
# on the object within its true shape (`_inside`): a box, a sphere, a round prism along z
# (capsules, cylinders: radius half / ROUND) or an ellipsoid (semi-axes half / ROUND; primitive
# ellipsoids and round meshes).
KIND_BOX: Final = 0
KIND_SPHERE: Final = 1
KIND_ROUND: Final = 2
KIND_ELLIPSOID: Final = 3
# The shapes that get a proxy (planes, height fields, deformables do not).
_PROXY_SHAPES: Final = (
  ShapeType.SPHERE,
  ShapeType.CAPSULE,
  ShapeType.ELLIPSOID,
  ShapeType.CYLINDER,
  ShapeType.BOX,
  ShapeType.MESH,
  ShapeType.SDF,
)
_INV_TWO_PI: Final = 1.0 / (2.0 * math.pi)
# Screen tiles [px] and the slots of a tile's bin (a count and BIN - 1 proxies): a pixel tests only
# the proxies its tile lists (`bin_kernel`), one bit each in a uint64 (`_in_reach`).
TILE: Final = 16
BIN: Final = 64
# The fewest pixels a CPU core darkens at a time (`darken`).
_BAND: Final = 4096
# Threads per CUDA block of the half-resolution occlusion: 4 warps, which wait less for the slowest
# than the usual 8.
_VIS_BLOCK: Final = 128
# Hard per-(world, camera) proxy budget (an int16 indexes it): normal robot/tabletop scenes sit well
# below this cap (`0` extra work), while dense 10k-50k dynamic-instance scenes deterministically
# select the top `MAX_PROXIES` frustum-visible proxies by angular size (`radius / dist`) on GPU.
MAX_PROXIES: Final = 1024
_SCORE_BUCKETS: Final = 16
_MIN_ANG_SIZE: Final = 0.002
# A proxy whose reach comes this close to the camera plane [view-space depth, m] covers every tile.
_NEAR_PLANE: Final = 1.0e-4


@wp.struct
class Proxies:
  """The proxies of a frame in each camera's view space, (nworld, ncam x count) each: the centre,
  the box axes (rows: unit axes, view space; the local point is axes @ (p - centre)), the half
  extents (a sphere: its radius in x), the kind (per world: a round mesh's is KIND_ELLIPSOID);
  `count` proxies per camera. `bins` (nworld, ncam x max_tiles x BIN) lists per TILE x TILE pixel
  tile the proxies whose reach its pixels may fall in: a count, then each one's index; `proxy_rects`
  holds what each reaches
  on screen (`_screen_rect`); `tiles_x` (ncam,) the tiles per image row of each camera;
  `curved` 0: all cameras are pinhole or orthographic (`primary.PINHOLE`)."""

  centre: wp.array2d[wp.vec3]
  centre_reach2: wp.array2d[wp.vec4]
  axes: wp.array2d[wp.mat33]
  half: wp.array2d[wp.vec3]
  ellipsoid_r: wp.array2d[float]
  kind: wp.array2d[int]
  count: int
  proxy_rects: wp.array2d[wp.vec4]
  bins: wp.array2d[wp.int16]
  tiles_x: wp.array[int]
  max_tiles: int
  fovy: wp.array2d[float]
  intrinsics: wp.array2d[wp.vec4]
  distortion: wp.array2d[lens_coefficients]
  ray_origin: wp.array1d[wp.vec3]
  ray_direction: wp.array1d[wp.vec3]
  ray_adr: wp.array1d[int]
  ray_res: wp.array1d[wp.vec2i]
  ray_world_stride: int
  is_bundle: int
  curved: int


@wp.func
def _local_box(
  # In:
  gtype: int,
  size: wp.vec3,
  mesh: int,
  mesh_centre: wp.array[wp.vec3],
  mesh_half: wp.array[wp.vec3],
) -> tuple[wp.vec3, wp.vec3]:
  """(centre, half extents) of an instance's proxy box in its own frame (`bounds.world_aabb`'s
  shapes): a mesh's box, a primitive's extents (capsules and cylinders along local z; round
  cross-sections by their area-equal square, `ROUND`)."""
  if gtype == ShapeType.MESH or gtype == ShapeType.SDF:
    if mesh < 0:
      return wp.vec3(0.0), wp.vec3(0.0)
    return mesh_centre[mesh], mesh_half[mesh]
  r = size[0] * wp.static(ROUND)
  if gtype == ShapeType.SPHERE:
    return wp.vec3(0.0), wp.vec3(size[0], size[0], size[0])
  if gtype == ShapeType.CAPSULE:
    return wp.vec3(0.0), wp.vec3(r, r, size[1] + size[0])
  if gtype == ShapeType.CYLINDER:
    return wp.vec3(0.0), wp.vec3(r, r, size[1])
  if gtype == ShapeType.ELLIPSOID:
    return wp.vec3(0.0), size * wp.static(ROUND)
  return wp.vec3(0.0), size  # box


@wp.func
def _camera_pixel(
  # In:
  lens: Lens,
  fovy: float,
  intrinsics: wp.vec4,
  distortion: lens_coefficients,
  x: int,
  y: int,
  width: int,
  height: int,
  jitter: wp.vec2,
) -> camera.Pixel:
  """Minimal `camera.Pixel` carrying projection parameters and TAA jitter for `(x, y)`."""
  pix = camera.Pixel()
  pix.lens = lens
  pix.fovy = fovy
  pix.intrinsics = intrinsics
  pix.distortion = distortion
  pix.width = width
  pix.height = height
  pix.px = x
  pix.py = y
  pix.jitter = jitter
  return pix


@wp.func(inline=True)
def _tangents_of(across: float, depth: float, radius: float) -> tuple[float, float]:
  """The slopes (sideways over depth) of the two lines from the eye that touch a disc `across`
  sideways and `depth` > `radius` away."""
  root = radius * wp.sqrt(wp.max(across * across + depth * depth - radius * radius, 0.0))
  scale = 1.0 / (depth * depth - radius * radius)
  return (across * depth - root) * scale, (across * depth + root) * scale


@wp.func
def _screen_rect(
  # In:
  pix: camera.Pixel,
  window: wp.vec4,
  centre: wp.vec3,
  radius: float,
  width: int,
  height: int,
) -> wp.vec4:
  """`(x0, y0, x1, y1)` [px] bounding a view-space sphere through `camera.project`: exact for a
  perspective or orthographic camera, its bounding box's corners for a curved lens. Empty behind the
  camera or outside the image."""
  everywhere = wp.vec4(0.0, 0.0, float(width), float(height))
  ortho = pix.lens.projection == wp.static(int(ProjectionType.ORTHOGRAPHIC))
  curved = (
    pix.lens.projection == wp.static(int(ProjectionType.FISHEYE))
    or pix.lens.projection == wp.static(int(ProjectionType.FTHETA))
    or pix.lens.projection == wp.static(int(ProjectionType.DOUBLE_SPHERE))
    or wp.length_sq(pix.distortion) != 0.0
  )
  depth = -centre[2]
  if not ortho and not curved and depth + radius <= wp.static(_NEAR_PLANE):
    return _NOWHERE
  if not ortho and depth - radius <= wp.static(_NEAR_PLANE):
    return everywhere
  lo = wp.vec2(1.0e30, 1.0e30)
  hi = wp.vec2(-1.0e30, -1.0e30)
  if curved:
    ncorners = int(8)
    for k in range(ncorners):
      side = wp.vec3(wp.where((k & 1) != 0, 1.0, -1.0), wp.where((k & 2) != 0, 1.0, -1.0), wp.where((k & 4) != 0, 1.0, -1.0))
      pt, ok = camera.project(pix, window, centre + radius * side)
      if not ok:
        return everywhere
      lo = wp.min(lo, pt)
      hi = wp.max(hi, pt)
    # The lens can bow the box's edges outward beyond its corners.
    pad = wp.static(float(TILE))
  else:
    a = centre - wp.vec3(radius, radius, 0.0)
    b = centre + wp.vec3(radius, radius, 0.0)
    if not ortho:
      left, right = _tangents_of(centre[0], depth, radius)
      bottom, top = _tangents_of(centre[1], depth, radius)
      a = wp.vec3(left * depth, bottom * depth, -depth)
      b = wp.vec3(right * depth, top * depth, -depth)
    pa, _ = camera.project(pix, window, a)
    pb, _ = camera.project(pix, window, b)
    lo = wp.min(pa, pb)
    hi = wp.max(pa, pb)
    # 1-px pad keeps sub-pixel TAA jitter inside the binned tile footprint.
    pad = 1.0
  if hi[0] + pad < 0.0 or lo[0] - pad >= float(width) or hi[1] + pad < 0.0 or lo[1] - pad >= float(height):
    return _NOWHERE
  return wp.vec4(lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad)


@wp.func
def _reach_rect(
  # In:
  lens: Lens,
  size: wp.vec2i,
  proxies: Proxies,
  world: int,
  cam: int,
  sphere: wp.vec4,
) -> wp.vec4:
  """The rectangle `(x0, y0, x1, y1)` that a proxy's reach (`Proxies.centre_reach2`) covers in
  camera `cam`'s image, for `bin_kernel`: empty for a hidden one."""
  if sphere[3] <= 0.0:
    return _NOWHERE
  if proxies.is_bundle != 0:
    # Arbitrary ray-bundle cameras (e.g. 360-degree equirectangular) can image behind -z or
    # beyond any pinhole frustum: cover the viewport, the pixels' own tests cull.
    return wp.vec4(0.0, 0.0, float(size[0]), float(size[1]))
  fovy = batched(proxies.fovy, world, cam)
  intr = batched(proxies.intrinsics, world, cam)
  dist = batched(proxies.distortion, world, cam)
  pix = _camera_pixel(lens, fovy, intr, dist, 0, 0, size[0], size[1], wp.vec2(0.0, 0.0))
  centre = wp.vec3(sphere[0], sphere[1], sphere[2])
  return _screen_rect(pix, camera.frustum(pix), centre, wp.sqrt(sphere[3]), size[0], size[1])


@wp.kernel
def gather_kernel(
  # Model:
  color_rule: int,
  instance_type: wp.array[int],
  instance_mesh: wp.array2d[int],
  instance_size: wp.array2d[wp.vec3],
  instance_material: wp.array2d[int],
  instance_color: wp.array2d[wp.vec4],
  material_base_color: wp.array2d[wp.vec4],
  visible_slot: wp.array[int],
  mesh_centre: wp.array[wp.vec3],
  mesh_half: wp.array[wp.vec3],
  mesh_round: wp.array[int],
  kinds: wp.array[int],
  # Data in:
  instance_visible: wp.array2d[int],
  instance_pos: wp.array2d[wp.vec3],
  instance_rot: wp.array2d[wp.mat33],
  camera_pos: wp.array2d[wp.vec3],
  camera_rot: wp.array2d[wp.mat33],
  # In:
  use_visible: int,
  ids: wp.array[int],
  columns: wp.array[int],
  count: int,
  reference: wp.array[wp.vec3],
  reach_limits: wp.vec3,
  lens: wp.array1d[Lens],
  sizes: wp.array[wp.vec2i],
  proxies: Proxies,
  # Out:
  centre_out: wp.array2d[wp.vec3],
  centre_reach2_out: wp.array2d[wp.vec4],
  axes_out: wp.array2d[wp.mat33],
  half_out: wp.array2d[wp.vec3],
  ellipsoid_r_out: wp.array2d[float],
  kind_out: wp.array2d[int],
  rect_out: wp.array2d[wp.vec4],
) -> None:
  """Proxy k of world w in camera c's view space (camera frame: x right, y up, -z forward) and its
  kind (`kinds`, the ellipsoid of a round mesh: `mesh_round`); a hidden instance (alpha 0, hidden in
  its world: `instance_shown`, or culled by `reach.drawn_in`) gets no extent."""
  w, c, k = wp.tid()
  gi = ids[k]
  col = columns[k]
  if col < 0 or col >= instance_pos.shape[1] or instance_pos.shape[0] <= 0 or instance_rot.shape[0] <= 0:
    i = c * count + k
    half_out[w, i] = wp.vec3(0.0)
    centre_reach2_out[w, i] = wp.vec4(0.0)
    ellipsoid_r_out[w, i] = 0.0
    rect_out[w, i] = _NOWHERE
    return
  pos = instance_pos[w % instance_pos.shape[0], col]
  frame = instance_rot[w % instance_rot.shape[0], col]  # a mesh instance's: s R (its box scaled by s)
  size = instance_size[w % instance_size.shape[0], gi]
  scale = frame_scale(frame)
  if scale > 1.0e-12:
    rot = frame * (1.0 / scale)
  else:
    scale = 0.0
    rot = wp.identity(n=3, dtype=float)
  mesh = instance_mesh[w % instance_mesh.shape[0], gi]
  if mesh >= mesh_half.shape[0]:
    mesh = -1
  local, half = _local_box(instance_type[gi], size, mesh, mesh_centre, mesh_half)
  kind = kinds[k]
  if mesh >= 0 and (instance_type[gi] == ShapeType.MESH or instance_type[gi] == ShapeType.SDF):
    if mesh_round[mesh] != 0:
      kind = wp.static(KIND_ELLIPSOID)
      half = half * wp.static(ROUND)  # the ellipsoid kind's extents (`_inside`)
  rgba, _ = instance_rgba(color_rule, instance_material, instance_color, material_base_color, w, gi)
  if not instance_shown(visible_slot, instance_visible, rgba, use_visible != 0, w, gi) or not reach.drawn_in(
    reference[w], pos, frame, size, reach_limits
  ):
    half = wp.vec3(0.0)
  view = wp.transpose(camera_rot[w % camera_rot.shape[0], c % camera_rot.shape[1]])
  i = c * count + k
  c_view = view @ (pos + frame @ local - camera_pos[w % camera_pos.shape[0], c % camera_pos.shape[1]])
  centre_out[w, i] = c_view
  # Rows: the instance's axes in view space.
  axes_out[w, i] = wp.transpose(view @ rot)
  half_scaled = half * scale
  half_out[w, i] = half_scaled
  reach2 = wp.static(REACH * REACH) * wp.dot(half_scaled, half_scaled)
  sphere = wp.vec4(c_view[0], c_view[1], c_view[2], reach2)
  centre_reach2_out[w, i] = sphere
  rect_out[w, i] = _reach_rect(lens[c], sizes[c], proxies, w, c, sphere)
  er = float(0.0)
  if kind == wp.static(KIND_ELLIPSOID):
    semi = half_scaled * wp.static(1.0 / ROUND)
    if semi[0] > 0.0 and semi[1] > 0.0 and semi[2] > 0.0:
      er = wp.pow(semi[0] * semi[1] * semi[2], 1.0 / 3.0)
  ellipsoid_r_out[w, i] = er
  kind_out[w, i] = kind


@wp.func(inline=True)
def _proxy_bucket(c_view: wp.vec3, half_scaled: wp.vec3) -> int:
  """Frustum-depth check and logarithmic angular-size importance bucket in `[0, _SCORE_BUCKETS - 1]`
  (`-1` if hidden or completely behind the camera near plane)."""
  r2 = wp.dot(half_scaled, half_scaled)
  if r2 <= 0.0:
    return -1
  radius = wp.sqrt(r2)
  reach = wp.static(REACH) * radius
  if -c_view[2] + reach <= wp.static(_NEAR_PLANE):
    return -1
  dist = wp.max(wp.length(c_view), 1.0e-3)
  ang = radius / dist
  ratio = wp.max(ang / wp.static(_MIN_ANG_SIZE), 1.0)
  return wp.clamp(int(wp.floor(wp.log2(ratio))), 0, wp.static(_SCORE_BUCKETS - 1))


@wp.kernel
def score_proxies_kernel(  # noqa: PLR0913  # mirrors gather_kernel inputs for large-scene top-K selection
  # Model:
  color_rule: int,
  instance_type: wp.array[int],
  instance_mesh: wp.array2d[int],
  instance_size: wp.array2d[wp.vec3],
  instance_material: wp.array2d[int],
  instance_color: wp.array2d[wp.vec4],
  material_base_color: wp.array2d[wp.vec4],
  visible_slot: wp.array[int],
  mesh_centre: wp.array[wp.vec3],
  mesh_half: wp.array[wp.vec3],
  mesh_round: wp.array[int],
  # Data in:
  instance_visible: wp.array2d[int],
  instance_pos: wp.array2d[wp.vec3],
  instance_rot: wp.array2d[wp.mat33],
  camera_pos: wp.array2d[wp.vec3],
  camera_rot: wp.array2d[wp.mat33],
  # In:
  use_visible: int,
  ids: wp.array[int],
  columns: wp.array[int],
  reference: wp.array[wp.vec3],
  reach_limits: wp.vec3,
  # Out:
  hist: wp.array3d[wp.int32],
  bucket: wp.array3d[wp.int32],
) -> None:
  """Pass 1 of top-`MAX_PROXIES` selection for `raw_count > MAX_PROXIES`: each proxy's logarithmic
  angular-size bucket (-1: not visible) and their histogram per `(world, cam)`."""
  w, c, k = wp.tid()
  bucket[w, c, k] = -1
  gi = ids[k]
  col = columns[k]
  if col < 0 or col >= instance_pos.shape[1] or instance_pos.shape[0] <= 0 or instance_rot.shape[0] <= 0:
    return
  pos = instance_pos[w % instance_pos.shape[0], col]
  frame = instance_rot[w % instance_rot.shape[0], col]
  size = instance_size[w % instance_size.shape[0], gi]
  scale = frame_scale(frame)
  if scale <= 1.0e-12:
    return
  if not reach.drawn_in(reference[w], pos, frame, size, reach_limits):
    return
  rgba, _ = instance_rgba(color_rule, instance_material, instance_color, material_base_color, w, gi)
  if not instance_shown(visible_slot, instance_visible, rgba, use_visible != 0, w, gi):
    return
  mesh = instance_mesh[w % instance_mesh.shape[0], gi]
  if mesh >= mesh_half.shape[0]:
    mesh = -1
  local, half = _local_box(instance_type[gi], size, mesh, mesh_centre, mesh_half)
  if mesh >= 0 and (instance_type[gi] == ShapeType.MESH or instance_type[gi] == ShapeType.SDF):
    if mesh_round[mesh] != 0:
      half = half * wp.static(ROUND)
  view = wp.transpose(camera_rot[w % camera_rot.shape[0], c % camera_rot.shape[1]])
  c_view = view @ (pos + frame @ local - camera_pos[w % camera_pos.shape[0], c % camera_pos.shape[1]])
  b = _proxy_bucket(c_view, half * scale)
  bucket[w, c, k] = b
  if b >= 0:
    wp.atomic_add(hist, w, c, b, 1)


@wp.kernel
def select_cutoff_kernel(
  # In:
  hist: wp.array3d[wp.int32],
  cap: int,
  # Out:
  cutoff: wp.array2d[wp.vec3i],
) -> None:
  """Pass 2: `(bucket, room, size)` per `(world, cam)`: every proxy above `bucket` is kept, and
  `room` of the `size` ones in it, `cap` together. `bucket` -1: all fit. Reads nothing back."""
  w, c = wp.tid()
  room = cap
  cutoff[w, c] = wp.vec3i(-1, 0, 1)
  for rev in range(wp.static(_SCORE_BUCKETS)):
    b = wp.static(_SCORE_BUCKETS - 1) - rev
    size = hist[w, c, b]
    if size > room:
      cutoff[w, c] = wp.vec3i(b, room, size)
      break
    room -= size


@wp.kernel
def flag_kernel(
  # In:
  bucket: wp.array3d[wp.int32],
  cutoff: wp.array2d[wp.vec3i],
  # Out:
  flags: wp.array4d[wp.int32],
) -> None:
  """Pass 3: 1 for the proxies above the cut bucket (`flags[0]`) and for those in it (`flags[1]`).
  Their prefix sums rank the proxies in instance order, whatever the order the threads run in."""
  w, c, k = wp.tid()
  b, cut = bucket[w, c, k], cutoff[w, c][0]
  flags[0, w, c, k] = int(b > cut)
  flags[1, w, c, k] = int(b >= 0 and b == cut)


@wp.kernel
def gather_compact_kernel(  # noqa: PLR0913  # mirrors gather_kernel with top-K cutoff filter
  # Model:
  instance_type: wp.array[int],
  instance_mesh: wp.array2d[int],
  instance_size: wp.array2d[wp.vec3],
  mesh_centre: wp.array[wp.vec3],
  mesh_half: wp.array[wp.vec3],
  mesh_round: wp.array[int],
  kinds: wp.array[int],
  # Data in:
  instance_pos: wp.array2d[wp.vec3],
  instance_rot: wp.array2d[wp.mat33],
  camera_pos: wp.array2d[wp.vec3],
  camera_rot: wp.array2d[wp.mat33],
  # In:
  ids: wp.array[int],
  columns: wp.array[int],
  cap: int,
  bucket: wp.array3d[wp.int32],
  cutoff: wp.array2d[wp.vec3i],
  rank: wp.array4d[wp.int32],
  lens: wp.array1d[Lens],
  sizes: wp.array[wp.vec2i],
  proxies: Proxies,
  # Out:
  centre_out: wp.array2d[wp.vec3],
  centre_reach2_out: wp.array2d[wp.vec4],
  axes_out: wp.array2d[wp.mat33],
  half_out: wp.array2d[wp.vec3],
  ellipsoid_r_out: wp.array2d[float],
  kind_out: wp.array2d[int],
  rect_out: wp.array2d[wp.vec4],
) -> None:
  """Pass 4: writes the kept proxies to the slots `[0, cap)` in instance order (`rank`: the prefix
  sums of `flag_kernel`'s flags), those of the cut bucket evenly spread over it."""
  w, c, k = wp.tid()
  cut = cutoff[w, c]
  b = bucket[w, c, k]
  if b < 0 or b < cut[0]:
    return
  # The cut bucket's proxies before this one, and how many of them are kept.
  before = rank[1, w, c, k] - rank[1, w, c, 0]
  kept = before * cut[1] // cut[2]
  if b == cut[0] and (before + 1) * cut[1] // cut[2] == kept:
    return
  slot = rank[0, w, c, k] - rank[0, w, c, 0] + kept
  gi = ids[k]
  col = columns[k]
  pos = instance_pos[w % instance_pos.shape[0], col]
  frame = instance_rot[w % instance_rot.shape[0], col]
  size = instance_size[w % instance_size.shape[0], gi]
  scale = frame_scale(frame)
  mesh = instance_mesh[w % instance_mesh.shape[0], gi]
  if mesh >= mesh_half.shape[0]:
    mesh = -1
  local, half = _local_box(instance_type[gi], size, mesh, mesh_centre, mesh_half)
  kind = kinds[k]
  if mesh >= 0 and (instance_type[gi] == ShapeType.MESH or instance_type[gi] == ShapeType.SDF):
    if mesh_round[mesh] != 0:
      kind = wp.static(KIND_ELLIPSOID)
      half = half * wp.static(ROUND)
  view = wp.transpose(camera_rot[w % camera_rot.shape[0], c % camera_rot.shape[1]])
  c_view = view @ (pos + frame @ local - camera_pos[w % camera_pos.shape[0], c % camera_pos.shape[1]])
  half_scaled = half * scale
  rot = frame * (1.0 / scale)
  i = c * cap + slot
  centre_out[w, i] = c_view
  axes_out[w, i] = wp.transpose(view @ rot)
  half_out[w, i] = half_scaled
  reach2 = wp.static(REACH * REACH) * wp.dot(half_scaled, half_scaled)
  sphere = wp.vec4(c_view[0], c_view[1], c_view[2], reach2)
  centre_reach2_out[w, i] = sphere
  rect_out[w, i] = _reach_rect(lens[c], sizes[c], proxies, w, c, sphere)
  er = float(0.0)
  if kind == wp.static(KIND_ELLIPSOID):
    semi = half_scaled * wp.static(1.0 / ROUND)
    if semi[0] > 0.0 and semi[1] > 0.0 and semi[2] > 0.0:
      er = wp.pow(semi[0] * semi[1] * semi[2], 1.0 / 3.0)
  ellipsoid_r_out[w, i] = er
  kind_out[w, i] = kind


@wp.func_native(
  """
  #ifdef __CUDA_ARCH__
  return __ffsll(bits) - 1;
  #else
  return __builtin_ctzll(bits);
  #endif
  """
)
def _lowest(bits: wp.uint64) -> int:
  """The index of the lowest bit set in `bits` (not 0)."""
  ...


@wp.func(inline=True)
def _bit(k: int) -> wp.uint64:
  """The uint64 of bit `k` alone."""
  return wp.uint64(1) << wp.uint64(k)


@wp.func(inline=True)
def _importance(sphere: wp.vec4) -> float:
  """The squared angular reach of a proxy (`Proxies.centre_reach2`)."""
  return sphere[3] / wp.max(wp.length_sq(wp.vec3(sphere[0], sphere[1], sphere[2])), 1.0e-6)


@wp.func
def _least_important(
  # In:
  proxies: Proxies,
  world: int,
  origin: int,
  bins: wp.array2d[wp.int16],
  base: int,
) -> int:
  """The slot of the least important proxy of the full bin at `base`."""
  least = int(1)
  least_importance = float(1.0e30)
  for j in range(1, wp.static(BIN)):
    importance = _importance(proxies.centre_reach2[world, origin + int(bins[world, base + j])])
    if importance < least_importance:
      least, least_importance = j, importance
  return least


@wp.kernel
def bin_kernel(
  # In:
  sizes: wp.array[wp.vec2i],
  proxies: Proxies,
  # Out:
  bins: wp.array2d[wp.int16],
) -> None:
  """Tile t of camera c of world w: the proxies whose reach overlaps it (`Proxies.bins`); of more
  than `BIN - 1` those of highest importance."""
  w, c, t = wp.tid()
  height = sizes[c][1]
  tx = proxies.tiles_x[c]
  ty = (height + wp.static(TILE) - 1) // wp.static(TILE)
  if t >= tx * ty:
    return
  x0 = float((t % tx) * wp.static(TILE))
  y0 = float((t // tx) * wp.static(TILE))
  x1 = x0 + wp.static(float(TILE))
  y1 = y0 + wp.static(float(TILE))
  base = (c * proxies.max_tiles + t) * wp.static(BIN)
  origin = c * proxies.count
  n = int(0)
  least = int(0)  # the slot of the least important one, in a full bin
  # 8 at a time: the threads of a CUDA warp test theirs together, then each lists its own.
  for first in range(0, proxies.count, 8):
    found = int(0)
    for j in range(wp.min(proxies.count - first, 8)):
      r = proxies.proxy_rects[w, origin + first + j]
      if r[0] < x1 and r[2] >= x0 and r[1] < y1 and r[3] >= y0:
        found = found | (1 << j)
    while found != 0:
      k = first + _lowest(wp.uint64(found))
      found = found & (found - 1)
      if n < wp.static(BIN - 1):
        n += 1
        bins[w, base + n] = wp.int16(k)
      else:
        if least == 0:
          least = _least_important(proxies, w, origin, bins, base)
        other = proxies.centre_reach2[w, origin + int(bins[w, base + least])]
        if _importance(proxies.centre_reach2[w, origin + k]) > _importance(other):
          bins[w, base + least] = wp.int16(k)
          least = 0
  bins[w, base] = wp.int16(n)


def bin_proxies(proxies: Proxies, sizes: wp.array[wp.vec2i, [int]], device: wp.Device) -> None:
  """Lists each camera's proxies in the screen tiles that their reach overlaps."""
  if proxies.count <= 0:
    return
  wp.launch(
    bin_kernel,
    dim=(proxies.centre.shape[0], sizes.shape[0], proxies.max_tiles),
    inputs=[sizes, proxies],
    outputs=[proxies.bins],
    device=device,
  )


@final
class _Selection:
  """The buffers that pick the `MAX_PROXIES` proxies of largest angular size of each camera."""

  def __init__(self, nworld: int, ncam: int, count: int, device: wp.Device) -> None:
    """Buffers for `count` instances seen by `ncam` cameras in `nworld` worlds."""
    self.hist = wp.zeros((nworld, ncam, _SCORE_BUCKETS), dtype=wp.int32, device=device)
    self.bucket = wp.zeros((nworld, ncam, count), dtype=wp.int32, device=device)
    self.cutoff = wp.zeros((nworld, ncam), dtype=wp.vec3i, device=device)
    self.flags = wp.zeros((2, nworld, ncam, count), dtype=wp.int32, device=device)
    self.rank = wp.zeros_like(self.flags)


@final
class ProxySet:
  """The proxies of a Renderer's per-world instances (module doc) and their per-frame buffers.

  Attributes:
    count: active proxy capacity per camera (`min(raw_count, MAX_PROXIES)`; 0 darkens nothing).
    raw_count: total dynamic proxied instances in the scene.
  """

  def __init__(self, scene: GpuScene, layout: Layout, nworld: int, sizes: list[tuple[int, int]]) -> None:
    """The proxies of `scene`'s rendered instances of a proxied shape whose geometry changes per
    world: moved by the simulator or declared per world (pose, size, mesh). Instances per world
    for another reason (a per-world colour or optics table) are static scenery: the probes see
    them."""
    types = host_copy(scene.instance_type).astype(np.int64)
    rendered = np.zeros(len(types), bool)
    rendered[np.asarray(scene.rendered, np.int64)] = True
    moving = np.asarray(layout.dynamic, bool).copy()
    for group in ("pose", "size", "mesh"):
      moving |= np.asarray(layout.groups[group], bool)
    casts_shadow = (np.asarray(scene.instance_twosided[: len(types)], np.int64) & NO_SHADOW) == 0
    chosen = rendered & moving & casts_shadow & np.isin(types, [int(s) for s in _PROXY_SHAPES])
    ids = np.flatnonzero(chosen).astype(np.int32)
    pose_slots = np.asarray(layout.pose_slot, np.int32)
    if len(ids) > 0:
      ids = ids[pose_slots[ids] >= 0]
    self.raw_count = len(ids)
    self.count = min(self.raw_count, MAX_PROXIES)
    device = scene.device
    n = max(self.count, 1)
    pad = np.zeros(1, np.int32)
    self._ids = wp.array(ids if self.raw_count else pad, dtype=int, device=device)
    self._columns = wp.array(pose_slots[ids] if self.raw_count else pad, dtype=int, device=device)
    self._visible_slot = wp.array(np.asarray(layout.visible_slot, np.int32), dtype=int, device=device)
    self._use_visible = int(layout.nvisible > 0)
    self._scene = scene
    ncam = self._ncam = len(sizes)
    tiles = [(-(-w // TILE), -(-h // TILE)) for w, h in sizes]
    max_tiles = max(tx * ty for tx, ty in tiles)
    self._sizes = wp.array([wp.vec2i(w, h) for w, h in sizes], dtype=wp.vec2i, device=device)
    self.proxies = Proxies()
    self.proxies.centre = wp.zeros((nworld, ncam * n), dtype=wp.vec3, device=device)
    self.proxies.centre_reach2 = wp.zeros((nworld, ncam * n), dtype=wp.vec4, device=device)
    self.proxies.axes = wp.zeros((nworld, ncam * n), dtype=wp.mat33, device=device)
    self.proxies.half = wp.zeros((nworld, ncam * n), dtype=wp.vec3, device=device)
    self.proxies.ellipsoid_r = wp.zeros((nworld, ncam * n), dtype=float, device=device)
    self._kinds = wp.array(_kinds(types[ids]) if self.raw_count else pad, dtype=int, device=device)
    # The objects with a proxy, each the meshes of its parts: a file has one mesh, and one instance,
    # for each material of an object. A per-world mesh choice can show any mesh, alone.
    model = {**scene.tables, **scene.binding.slots(None)}
    table = host_copy(model["instance.mesh"])
    points = scene.meshes.points
    objects: set[tuple[int, ...]] = {(m,) for m in range(len(points))}
    if len(table) == 1 and not np.any(layout.groups["mesh"]):
      parts: dict[tuple[str | int, bytes], list[int]] = {}
      for i in ids[table[0, ids] >= 0].tolist():
        key = (scene.instance_names[i] or i, scene.init_pose.pos[i].tobytes())
        parts.setdefault(key, []).append(int(table[0, i]))
      objects = {tuple(meshes) for meshes in parts.values()}
    shown = {m for meshes in objects for m in meshes}
    flags = round_meshes([p if m in shown else p[:0] for m, p in enumerate(points)])
    self._round = wp.array(flags if len(flags) else pad, dtype=int, device=device)
    # Here, not per frame: they upload (never inside a graph capture).
    self._mesh_boxes = (scene.meshes.local_boxes()[0], _solid_halves(scene, self._round, objects))
    self.proxies.kind = wp.zeros((nworld, ncam * n), dtype=int, device=device)
    self.proxies.count = self.count
    self.proxies.proxy_rects = wp.zeros((nworld, ncam * n), dtype=wp.vec4, device=device)
    self.proxies.bins = wp.zeros((nworld, ncam * max_tiles * BIN), dtype=wp.int16, device=device)
    self.proxies.tiles_x = wp.array([tx for tx, _ in tiles], dtype=int, device=device)
    self.proxies.max_tiles = max_tiles
    self.proxies.fovy = wp.zeros((1, ncam), dtype=float, device=device)
    self.proxies.intrinsics = wp.zeros((1, ncam), dtype=wp.vec4, device=device)
    self.proxies.distortion = wp.zeros((1, ncam), dtype=lens_coefficients, device=device)
    self._init_bundle_placeholders(device)
    self._select = _Selection(nworld, ncam, self.raw_count, device) if self.raw_count > MAX_PROXIES else None
    self._reach_limits = reach.scene_limits(scene.bound_radius, scene.init_pose.pos, types.astype(np.int32))

  def _init_bundle_placeholders(self, device: wp.Device) -> None:
    """Initializes zero-cost placeholder ray-bundle arrays on `self.proxies` (`is_bundle = 0`)."""
    self._bundle_dummy_vec3 = wp.zeros(1, dtype=wp.vec3, device=device)
    self._bundle_dummy_adr = wp.zeros(1, dtype=int, device=device)
    self._bundle_dummy_res = wp.zeros(1, dtype=wp.vec2i, device=device)
    self.proxies.ray_origin = self._bundle_dummy_vec3
    self.proxies.ray_direction = self._bundle_dummy_vec3
    self.proxies.ray_adr = self._bundle_dummy_adr
    self.proxies.ray_res = self._bundle_dummy_res
    self.proxies.ray_world_stride = 0
    self.proxies.is_bundle = 0

  def gather(
    self,
    frame: Frame,
    lens: wp.array[Lens, [int]],
    model: primary.CameraModel,
    camera_pos: wp.array2d[wp.vec3],
    camera_rot: wp.array2d[wp.mat33],
    references: wp.array1d[wp.vec3],
  ) -> Proxies:
    """The frame's proxies in each camera's view space, and what each one's reach covers in the
    traced images of the cameras `lens`, of `model` (`bin_proxies` lists them by tile); an object
    the trace does not draw has none (`references`: `TraceBackend.world_references`)."""
    p = self.proxies
    p.fovy = frame.camera_fovy
    p.intrinsics = frame.camera_intrinsics
    p.distortion = frame.camera_distortion
    bundle_info = bundle_rays_for_lens(lens)
    p.is_bundle = int(bundle_info is not None)
    p.curved = int(model != primary.PINHOLE)
    if bundle_info is not None:
      (p.ray_origin, p.ray_direction, p.ray_adr, p.ray_res, _), p.ray_world_stride = bundle_info
    if self.count:
      scene = self._scene
      nworld = p.centre.shape[0]
      if self._select is not None:
        select = self._select
        select.hist.zero_()
        p.half.zero_()
        p.centre_reach2.zero_()
        p.proxy_rects.fill_(_NOWHERE)
        wp.launch(
          score_proxies_kernel,
          dim=(nworld, self._ncam, self.raw_count),
          inputs=[
            int(scene.color_rule),
            scene.instance_type,
            frame.instance_mesh,
            frame.instance_size,
            frame.instance_material,
            frame.instance_color,
            frame.material_base_color,
            self._visible_slot,
            *self._mesh_boxes,
            self._round,
            frame.instance_visible,
            frame.instance_pos,
            frame.instance_rot,
            camera_pos,
            camera_rot,
            self._use_visible,
            self._ids,
            self._columns,
            references,
            self._reach_limits,
          ],
          outputs=[select.hist, select.bucket],
          device=scene.device,
        )
        wp.launch(
          select_cutoff_kernel,
          dim=(nworld, self._ncam),
          inputs=[select.hist, self.count],
          outputs=[select.cutoff],
          device=scene.device,
        )
        wp.launch(
          flag_kernel,
          dim=(nworld, self._ncam, self.raw_count),
          inputs=[select.bucket, select.cutoff],
          outputs=[select.flags],
          device=scene.device,
        )
        wp.utils.array_scan(select.flags.flatten(), select.rank.flatten(), inclusive=False)
        wp.launch(
          gather_compact_kernel,
          dim=(nworld, self._ncam, self.raw_count),
          inputs=[
            scene.instance_type,
            frame.instance_mesh,
            frame.instance_size,
            *self._mesh_boxes,
            self._round,
            self._kinds,
            frame.instance_pos,
            frame.instance_rot,
            camera_pos,
            camera_rot,
            self._ids,
            self._columns,
            self.count,
            select.bucket,
            select.cutoff,
            select.rank,
            lens,
            self._sizes,
            p,
          ],
          outputs=[p.centre, p.centre_reach2, p.axes, p.half, p.ellipsoid_r, p.kind, p.proxy_rects],
          device=scene.device,
        )
      else:
        wp.launch(
          gather_kernel,
          dim=(nworld, self._ncam, self.count),
          inputs=[
            int(scene.color_rule),
            scene.instance_type,
            frame.instance_mesh,
            frame.instance_size,
            frame.instance_material,
            frame.instance_color,
            frame.material_base_color,
            self._visible_slot,
            *self._mesh_boxes,
            self._round,
            self._kinds,
            frame.instance_visible,
            frame.instance_pos,
            frame.instance_rot,
            camera_pos,
            camera_rot,
            self._use_visible,
            self._ids,
            self._columns,
            self.count,
            references,
            self._reach_limits,
            lens,
            self._sizes,
            p,
          ],
          outputs=[p.centre, p.centre_reach2, p.axes, p.half, p.ellipsoid_r, p.kind, p.proxy_rects],
          device=scene.device,
        )
    return self.proxies


def round_meshes(points: list[np.ndarray]) -> np.ndarray:
  """(nmesh,) int32: 1 for a round mesh (`ROUND_GAP`: no vertex near its box's corners), 0 else
  (and for a mesh without vertices or a flat one)."""
  out = np.zeros(len(points), np.int32)
  corners = np.array([[(k >> a & 1) * 2.0 - 1.0 for a in range(3)] for k in range(8)])
  for m, pts in enumerate(points):
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    if len(p) == 0:
      continue
    lo, hi = p.min(axis=0), p.max(axis=0)
    half = 0.5 * (hi - lo)
    if np.any(half <= 1.0e-9 * max(float(half.max()), 1.0e-30)):
      continue  # flat: a plane's box has no volume to be round in
    unit = (p - 0.5 * (lo + hi)) / half  # in [-1, 1]^3
    nearest = np.full(8, np.inf)
    for a in range(0, len(unit), 1 << 16):
      d2 = (((unit[a : a + (1 << 16), None, :] - corners[None]) * half) ** 2).sum(axis=2)
      nearest = np.minimum(nearest, d2.min(axis=0))
    norm_half = math.sqrt(float(half[0] * half[0] + half[1] * half[1] + half[2] * half[2]))
    out[m] = int(np.sqrt(nearest).mean() / norm_half >= ROUND_GAP)
  return out


@wp.kernel
def mesh_fill_kernel(
  # In:
  mesh: wp.uint64,
  proxies: wp.array2d[int],
  centres: wp.array[wp.vec3],
  halves: wp.array[wp.vec3],
  rounds: wp.array[int],
  # Out:
  crossed: wp.array2d[int],
) -> None:
  """Counts the light rays from everywhere that cross the proxy of mesh m (its box, or the ellipsoid
  of a round one) in `crossed[m, 1]`, those that its object g stops in the box in `crossed[m, 0]`:
  (g, m) = `proxies[row]`, g a group of `mesh`."""
  row, ray_index = wp.tid()
  g, m = proxies[row, 0], proxies[row, 1]
  half = halves[m] + wp.vec3(1.0e-3 * wp.max(halves[m]))
  rng = wp.rand_init(0, ray_index)
  # Even light enters a box evenly over its faces (`a`: the face's axis), by the cosine.
  pick = wp.randf(rng) * (half[1] * half[2] + half[2] * half[0] + half[0] * half[1])
  a = int(pick > half[1] * half[2]) + int(pick > half[1] * half[2] + half[2] * half[0])
  start = wp.cw_mul(half, wp.vec3(wp.randf(rng, -1.0, 1.0), wp.randf(rng, -1.0, 1.0), wp.randf(rng, -1.0, 1.0)))
  start[a] = wp.where(start[a] < 0.0, -half[a], half[a])
  disc = wp.sample_unit_disk(rng)
  ray = wp.vec3()
  ray[(a + 1) % 3] = disc[0]
  ray[(a + 2) % 3] = disc[1]
  ray[a] = -wp.sign(start[a]) * wp.sqrt(1.0 - wp.length_sq(disc))
  e, d = wp.cw_div(start, half), wp.cw_div(ray, half)
  if rounds[m] != 0 and wp.dot(e, d) * wp.dot(e, d) < wp.length_sq(d) * (wp.length_sq(e) - 1.0):
    return
  wp.atomic_add(crossed, m, 1, 1)
  # As far as the box goes: the object can be larger.
  leave = wp.min(wp.cw_div(wp.vec3(1.0) - wp.cw_mul(e, wp.sign(d)), wp.abs(d)))
  root = wp.mesh_get_group_root(mesh, g)
  wp.atomic_add(crossed, m, 0, int(wp.mesh_query_ray_anyhit(mesh, start + centres[m], ray, leave, root)))


def _solid_halves(scene: GpuScene, rounds: wp.array[int], objects: set[tuple[int, ...]]) -> wp.array[wp.vec3, [int]]:
  """The half extents of the boxes of the meshes of `objects` (each: the meshes of its parts), 0 for
  a mesh in whose proxy the whole object stops less than FILL of the light: flowers, cables or nets
  do not hide what a solid of their size would."""
  device, points, faces = scene.device, scene.meshes.points, scene.meshes.faces
  centres, halves = scene.meshes.local_boxes()
  crossed = wp.zeros((len(points), 2), dtype=int, device=device)
  proxies = np.array([(g, m) for g, parts in enumerate(objects) for m in parts if len(faces[m])], np.int32)
  if len(proxies):
    groups, shown = proxies.T
    first = np.cumsum([0, *(len(points[m]) for m in shown)])
    mesh = wp.Mesh(
      wp.array(np.concatenate([points[m] for m in shown]), dtype=wp.vec3, device=device),
      wp.array(np.concatenate([faces[m] + a for m, a in zip(shown, first, strict=False)]).ravel(), dtype=int, device=device),
      groups=wp.array(np.repeat(groups, [len(faces[m]) for m in shown]), dtype=int, device=device),
    )
    inputs = [mesh.id, wp.array(proxies, dtype=int, device=device), centres, halves, rounds]
    wp.launch(mesh_fill_kernel, dim=(len(proxies), _FILL_RAYS), inputs=inputs, outputs=[crossed], device=device)
  stopped, rays = host_copy(crossed).T
  return wp.array(host_copy(halves) * (stopped >= FILL * rays)[:, None], dtype=wp.vec3, device=device)


def _kinds(types: np.ndarray) -> np.ndarray:
  """(n,) int32 proxy kinds of instances of ShapeTypes `types`."""
  kind = np.full(len(types), KIND_BOX, np.int32)
  kind[types == int(ShapeType.SPHERE)] = KIND_SPHERE
  kind[(types == int(ShapeType.CAPSULE)) | (types == int(ShapeType.CYLINDER))] = KIND_ROUND
  kind[types == int(ShapeType.ELLIPSOID)] = KIND_ELLIPSOID
  return kind


@wp.func
def depth_at(
  # In:
  out: OutputArrays,
  world: int,
  adr: int,
) -> float:
  """The depth output at pixel `adr` [m] (float32 or float16; planar or radial, as the rays of
  `_Sight` have it); 0 for a miss (zero, inf or beyond float16)."""
  z = float(0.0)
  if out_half(out.half, wp.static(OUT_DEPTH)):
    z = float(f16s(out, out.table.depth, 1)[world, adr])
  else:
    z = f32s(out, out.table.depth)[world, adr]
  if not (z > 0.0 and z < 1.0e30):
    return 0.0
  return z


@wp.struct
class _Sight:
  """How a pixel's depth z becomes its view-space point, origin + ray z, and what the next pixel on
  its right and below adds: right z and down z, or with `parallel` rays right and down alone. A few
  pixels away the change is the same."""

  origin: wp.vec3
  ray: wp.vec3
  right: wp.vec3
  down: wp.vec3
  parallel: wp.bool


@wp.func
def _ray(
  # In:
  proxies: Proxies,
  pix: camera.Pixel,
  world: int,
  cam: int,
  radial: bool,
) -> tuple[wp.vec3, wp.vec3, bool]:
  """(origin, ray, valid) of pixel `pix` of any camera (`_Sight`), by its actual projection."""
  if proxies.is_bundle != 0:
    ray, origin = primary.bundle_ray_core(
      proxies.ray_res,
      proxies.ray_adr,
      proxies.ray_direction,
      proxies.ray_origin,
      proxies.ray_world_stride,
      cam,
      world,
      pix.width,
      pix.height,
      pix.px,
      pix.py,
      1,
      0,
      0,
      pix.jitter,
    )
    return origin, ray, wp.length_sq(ray) > 0.0
  if pix.lens.projection == wp.static(int(ProjectionType.DOUBLE_SPHERE)):
    ray, ok = camera.double_sphere_frame_ray(pix, 1, 0, 0)
    return wp.vec3(0.0), ray, ok
  if pix.lens.projection == wp.static(int(ProjectionType.FISHEYE)):
    ray, ok = camera.fisheye_frame_ray(pix, 1, 0, 0)
    return wp.vec3(0.0), ray, ok
  if pix.lens.projection == wp.static(int(ProjectionType.FTHETA)):
    ray, ok = camera.ftheta_frame_ray(pix, 1, 0, 0)
    return wp.vec3(0.0), ray, ok
  ray, offset = camera.distorted_frame_ray(pix, 1, 0, 0)
  if pix.lens.projection == wp.static(int(ProjectionType.ORTHOGRAPHIC)):
    return offset, ray, True
  if not radial:
    ray = ray * (1.0 / wp.max(-ray[2], 1.0e-6))
  return wp.vec3(0.0), ray, True


@wp.func
def _straight_sight(
  # In:
  proxies: Proxies,
  lens: Lens,
  world: int,
  cam: int,
  x: int,
  y: int,
  width: int,
  height: int,
  jitter: wp.vec2,
  radial: bool,
) -> _Sight:
  """The sight of pixel (x, y) of a pinhole or orthographic camera, in closed form."""
  plane = camera.image_plane(lens)
  fovy, intr = batched(proxies.fovy, world, cam), batched(proxies.intrinsics, world, cam)
  win = camera.camera_window(lens.projection, fovy, lens.sensorsize, intr, width, height, plane)
  dx = (win[1] - win[0]) / float(width)
  dy = (win[3] - win[2]) / float(height)
  at = wp.vec3(win[0] + dx * (float(x) + 0.5 + jitter[0]), win[2] + dy * (float(y) + 0.5 + jitter[1]), 0.0)
  sight = _Sight()
  scale = 1.0 / plane
  if lens.projection == wp.static(int(ProjectionType.ORTHOGRAPHIC)):
    scale = 1.0
    sight.parallel = True
    sight.origin = at
    sight.ray = wp.vec3(0.0, 0.0, -1.0)
  else:
    sight.ray = at * scale - wp.vec3(0.0, 0.0, 1.0)
  sight.right = wp.vec3(dx * scale, 0.0, 0.0)
  sight.down = wp.vec3(0.0, dy * scale, 0.0)
  if radial and lens.projection != wp.static(int(ProjectionType.ORTHOGRAPHIC)):
    # The depth is the distance along the ray: unit rays.
    right = wp.normalize(sight.ray + sight.right)
    down = wp.normalize(sight.ray + sight.down)
    sight.ray = wp.normalize(sight.ray)
    sight.right = right - sight.ray
    sight.down = down - sight.ray
  return sight


@wp.func
def _lens_sight(
  # In:
  proxies: Proxies,
  lens: Lens,
  world: int,
  cam: int,
  x: int,
  y: int,
  z: float,
  width: int,
  height: int,
  jitter: wp.vec2,
  radial: bool,
) -> tuple[_Sight, bool]:
  """(sight, valid) of pixel (x, y) at depth `z` of any camera: the difference of three rays."""
  sight = _Sight()
  # To the pixel before at the image's last column and row.
  side_x = wp.where(x + 1 < width, 1, -1)
  side_y = wp.where(y + 1 < height, 1, -1)
  fovy = batched(proxies.fovy, world, cam)
  intr = batched(proxies.intrinsics, world, cam)
  dist = batched(proxies.distortion, world, cam)
  nrays = int(3)
  for k in range(nrays):
    at_x, at_y = x + wp.where(k == 1, side_x, 0), y + wp.where(k == 2, side_y, 0)
    pix = _camera_pixel(lens, fovy, intr, dist, at_x, at_y, width, height, jitter)
    origin, ray, ok = _ray(proxies, pix, world, cam, radial)
    if not ok:
      return sight, False
    if k == 0:
      sight.origin = origin
      sight.ray = ray
    else:
      turned, moved = ray - sight.ray, origin - sight.origin
      sight.parallel = wp.length_sq(moved) > wp.length_sq(turned) * z * z
      change = wp.where(sight.parallel, moved, turned)
      if k == 1:
        sight.right = change * float(side_x)
      else:
        sight.down = change * float(side_y)
  return sight, True


@wp.func
def _point(
  # In:
  out: OutputArrays,
  world: int,
  base: int,
  width: int,
  height: int,
  sight: _Sight,
  x: int,
  y: int,
  dx: int,
  dy: int,
) -> tuple[wp.vec3, bool]:
  """(view-space point, valid) of the pixel (dx, dy) away from (x, y), whose sight is `sight`."""
  at_x, at_y = x + dx, y + dy
  if at_x < 0 or at_x >= width or at_y < 0 or at_y >= height:
    return wp.vec3(0.0), False
  z = depth_at(out, world, base + at_y * width + at_x)
  if z <= 0.0:
    return wp.vec3(0.0), False
  apart = sight.right * float(dx) + sight.down * float(dy)
  return sight.origin + sight.ray * z + apart * wp.where(sight.parallel, 1.0, z), True


@wp.func
def _step(
  # In:
  p: wp.vec3,
  a: wp.vec3,
  a_ok: bool,
  b: wp.vec3,
  b_ok: bool,
) -> wp.vec3:
  """The smaller of the steps p -> a and b -> p by distance (the side that crosses no silhouette;
  an invalid neighbour never)."""
  da = wp.where(a_ok, wp.length(a - p), 1.0e30)
  db = wp.where(b_ok, wp.length(p - b), 1.0e30)
  return wp.where(da <= db, a - p, p - b)


@wp.func
def _smooth_side(
  # In:
  out: OutputArrays,
  world: int,
  adr: int,
  stride: int,
  i: int,
  size: int,
) -> int:
  """On which side of pixel `adr`, number `i` of `size` pixels `stride` apart, its surface goes on:
  1 (next), -1 (before), 0 (both: no edge here, or unknown). Beside an object that stands on the
  ground its face is the smaller step, but a bend: 1 / depth is straight over a plane."""
  if i < 2 or i > size - 3:
    return 0
  z = depth_at(out, world, adr)
  after, before = depth_at(out, world, adr + stride), depth_at(out, world, adr - stride)
  if z <= 0.0 or after <= 0.0 or before <= 0.0:
    return 0
  slope_after, slope_before = z / after - 1.0, 1.0 - z / before
  if wp.abs(slope_after - slope_before) < 1.0e-4:
    return 0
  after2, before2 = depth_at(out, world, adr + 2 * stride), depth_at(out, world, adr - 2 * stride)
  bend_after, bend_before = float(1.0e30), float(1.0e30)
  if after2 > 0.0:
    bend_after = wp.abs(z / after2 - 1.0 - 2.0 * slope_after)
  if before2 > 0.0:
    bend_before = wp.abs(1.0 - z / before2 - 2.0 * slope_before)
  if bend_after == bend_before:
    return 0
  return wp.where(bend_after < bend_before, 1, -1)


@wp.func(inline=True)
def _fast_acos(x: float) -> float:
  """4-term Abramowitz & Stegun 4.4.45 minimax `acos` (`6.8e-5 rad` max error over `[-1, 1]`,
  zero transcendental `acos` instructions)."""
  neg = wp.where(x < 0.0, 1.0, 0.0)
  ax = wp.clamp(wp.abs(x), 0.0, 1.0)
  r = ((-0.0187293 * ax + 0.0742610) * ax - 0.2121144) * ax + 1.5707288
  r = r * wp.sqrt(1.0 - ax)
  return wp.where(neg > 0.5, wp.static(math.pi) - r, r)


@wp.func(inline=True)
def _fast_atan2(y: float, x: float) -> float:
  """`atan2` with the 5-term minimax `atan` over [0, 1] (`1.2e-5 rad` max error, exact at 0)."""
  ax = wp.abs(x)
  ay = wp.abs(y)
  z = wp.min(ax, ay) / wp.max(wp.max(ax, ay), 1.0e-12)
  q = z * z
  a = ((((0.0208351 * q - 0.0851330) * q + 0.1801410) * q - 0.3302995) * q + 0.9998660) * z
  a = wp.where(ay > ax, wp.static(0.5 * math.pi) - a, a)
  a = wp.where(x < 0.0, wp.static(math.pi) - a, a)
  return wp.where(y < 0.0, -a, a)


@wp.func(inline=True)
def _edge(
  # In:
  n: wp.vec3,
  a: wp.vec3,
  b: wp.vec3,
) -> float:
  """One silhouette edge's term of the projected solid angle: n . normalize(a x b) x angle(a, b)
  (a, b unit directions)."""
  cr = wp.cross(a, b)
  len_cr = wp.length(cr)
  if len_cr <= 1.0e-12:
    return 0.0
  return wp.dot(n, cr) / len_cr * _fast_acos(wp.dot(a, b))


@wp.func(inline=True)
def _tangents(n: wp.vec3) -> tuple[wp.vec3, wp.vec3]:
  """Two vectors of one length (0.7 to 1) that make a right-handed frame with the unit vector n."""
  up = wp.where(wp.abs(n[2]) < 0.7, wp.vec3(0.0, 0.0, 1.0), wp.vec3(1.0, 0.0, 0.0))
  t1 = wp.cross(up, n)
  return t1, wp.cross(n, t1)


@wp.func(inline=True)
def _add_edge(
  # In:
  n: wp.vec3,
  t1: wp.vec3,
  t2: wp.vec3,
  a: wp.vec3,
  b: wp.vec3,
  da: float,
  db: float,
  total: float,
  turn: wp.vec2,
) -> tuple[float, wp.vec2]:
  """Adds the part of the unit-sphere edge (a, b) above the horizon n . v = 0 (da = n . a, db =
  n . b) to `total`, and its crossing to `turn`: an entry's direction about n, an exit's
  conjugate."""
  above_a = da > 0.0
  above_b = db > 0.0
  if not (above_a or above_b):
    return total, turn
  if above_a and above_b:
    return total + _edge(n, a, b), turn
  # Both weights are positive or zero and one is not, so c vanishes only for opposite a and b.
  c = wp.normalize(a * wp.abs(db) + b * wp.abs(da))
  x = wp.dot(c, t1)
  y = wp.dot(c, t2)
  if above_a:
    return total + _edge(n, a, c), wp.vec2(turn[0] * x + turn[1] * y, turn[1] * x - turn[0] * y)
  return total + _edge(n, c, b), wp.vec2(turn[0] * x - turn[1] * y, turn[1] * x + turn[0] * y)


@wp.func
def box_occlusion(
  # In:
  p: wp.vec3,
  n: wp.vec3,
  half: wp.vec3,
) -> float:
  """The form factor of the box of `half` extents about the origin seen from point p (outside it)
  with normal n, both in the box frame: its silhouette hexagon clipped to the tangent-plane
  hemisphere `n . v >= 0` (exact projected solid angle / pi, no horizon leak). Fully unrolled in
  registers (0 B `.local` stack spills) with an above-horizon fast path and 4-term minimax acos."""
  f = wp.vec3(
    half[0] * wp.where(p[0] >= 0.0, 1.0, -1.0),
    half[1] * wp.where(p[1] >= 0.0, 1.0, -1.0),
    half[2] * wp.where(p[2] >= 0.0, 1.0, -1.0),
  )
  s = wp.vec3(
    wp.where(half[0] >= wp.abs(p[0]), 1.0, -1.0),
    wp.where(half[1] >= wp.abs(p[1]), 1.0, -1.0),
    wp.where(half[2] >= wp.abs(p[2]), 1.0, -1.0),
  )
  v0 = wp.normalize(wp.cw_mul(wp.vec3(1.0, 1.0, -1.0), f) - p)
  v1 = wp.normalize(wp.cw_mul(wp.vec3(1.0, s[0], s[0]), f) - p)
  v2 = wp.normalize(wp.cw_mul(wp.vec3(1.0, -1.0, 1.0), f) - p)
  v3 = wp.normalize(wp.cw_mul(wp.vec3(s[2], s[2], 1.0), f) - p)
  v4 = wp.normalize(wp.cw_mul(wp.vec3(-1.0, 1.0, 1.0), f) - p)
  v5 = wp.normalize(wp.cw_mul(wp.vec3(s[1], 1.0, s[1]), f) - p)

  # The hexagon runs the other way round in every second octant of p.
  w = wp.where((p[0] >= 0.0) == ((p[1] >= 0.0) == (p[2] >= 0.0)), 1.0, -1.0)

  d0 = wp.dot(n, v0)
  d1 = wp.dot(n, v1)
  d2 = wp.dot(n, v2)
  d3 = wp.dot(n, v3)
  d4 = wp.dot(n, v4)
  d5 = wp.dot(n, v5)

  # Fast path: entire silhouette hexagon lies strictly above the tangent plane (zero clipping).
  if d0 > 0.0 and d1 > 0.0 and d2 > 0.0 and d3 > 0.0 and d4 > 0.0 and d5 > 0.0:
    total = w * (
      _edge(n, v0, v1) + _edge(n, v1, v2) + _edge(n, v2, v3) + _edge(n, v3, v4) + _edge(n, v4, v5) + _edge(n, v5, v0)
    )
    return wp.max(total, 0.0) * wp.static(_INV_TWO_PI)

  # Straddling horizon: explicitly unrolled 6 edges in registers (no mat_t<6,3> dynamic indexing).
  # The horizon closes the contour from each exit to the next entry. `turn` multiplies those turns
  # about n as complex numbers, so their sum is right modulo 2 pi however many there are: around a
  # box standing on the point's plane the lower edges lie in the horizon, and rounding makes them
  # cross it several times.
  t1, t2 = _tangents(n)
  turn = wp.vec2(1.0, 0.0)
  total = float(0.0)
  total, turn = _add_edge(n, t1, t2, v0, v1, d0, d1, total, turn)
  total, turn = _add_edge(n, t1, t2, v1, v2, d1, d2, total, turn)
  total, turn = _add_edge(n, t1, t2, v2, v3, d2, d3, total, turn)
  total, turn = _add_edge(n, t1, t2, v3, v4, d3, d4, total, turn)
  total, turn = _add_edge(n, t1, t2, v4, v5, d4, d5, total, turn)
  total, turn = _add_edge(n, t1, t2, v5, v0, d5, d0, total, turn)
  total = w * (total + _fast_atan2(turn[1], turn[0]))
  if total < -1.0e-3:
    total += wp.static(2.0 * math.pi)
  return wp.max(total, 0.0) * wp.static(_INV_TWO_PI)


@wp.func
def sphere_occlusion(
  # In:
  d: wp.vec3,
  n: wp.vec3,
  radius: float,
) -> float:
  """The form factor of a sphere of `radius` at offset d from a point with normal n, the sphere
  above the tangent plane: cos(theta) (r / |d|)^2 (Quilez, "sphere ambient occlusion")."""
  l2 = wp.dot(d, d)
  if l2 <= 0.0:
    return 0.0
  return wp.max(wp.dot(n, d), 0.0) * radius * radius / (l2 * wp.sqrt(l2))


@wp.func
def _ellipsoid_occlusion_r(
  # In:
  local: wp.vec3,
  n: wp.vec3,
  semi: wp.vec3,
  r: float,
) -> float:
  """The form factor of the ellipsoid of semi-axes `semi` about the origin seen from point `local`
  with normal n (both in its frame), approximated as `sphere_occlusion` of the sphere of the same
  volume (radius r = cbrt(semi.x * semi.y * semi.z)) in the frame where the ellipsoid is that sphere
  (the point scaled, the normal by the inverse transpose): exact for a sphere."""
  if r <= 0.0 or semi[0] <= 0.0 or semi[1] <= 0.0 or semi[2] <= 0.0:
    return 0.0
  stretch = wp.cw_div(wp.vec3(r), semi)
  q = wp.cw_mul(local, stretch)
  m = wp.cw_div(n, stretch)
  if wp.length_sq(m) <= 0.0:
    return 0.0
  return sphere_occlusion(-q, wp.normalize(m), r)


@wp.func
def _inside(
  # In:
  kind: int,
  local: wp.vec3,
  half: wp.vec3,
  slack: float,
) -> bool:
  """Whether `local` (in the proxy's frame) lies within the margin of the proxy's true shape (the
  kinds above): on the dynamic object itself. All but an ellipsoid's are `slack` further out."""
  a = wp.vec3(wp.abs(local[0]), wp.abs(local[1]), wp.abs(local[2]))
  if kind == wp.static(KIND_SPHERE):
    r = half[0] * wp.static(INSIDE_STANDING) + slack
    return wp.length_sq(local) <= r * r
  if kind == wp.static(KIND_ELLIPSOID):
    if half[0] <= 0.0 or half[1] <= 0.0 or half[2] <= 0.0:
      return False
    e = wp.cw_div(local, half * wp.static(1.0 / ROUND))
    return wp.length_sq(e) <= wp.static(INSIDE * INSIDE)
  if kind == wp.static(KIND_ROUND):
    r = half[0] * wp.static(INSIDE_STANDING / ROUND) + slack
    return local[0] * local[0] + local[1] * local[1] <= r * r and a[2] <= half[2] * wp.static(INSIDE_STANDING) + slack
  limit = half * wp.static(INSIDE_STANDING) + wp.vec3(slack)
  return a[0] <= limit[0] and a[1] <= limit[1] and a[2] <= limit[2]


@wp.func
def _beside_round(
  # In:
  local: wp.vec3,
  half: wp.vec3,
  slack: float,
) -> wp.vec3:
  """`local`, outside a round prism, moved away from its axis to the face of the prism's box if it
  lies in one of the box's corners: `box_occlusion` is that of a point outside the box."""
  across = wp.max(wp.abs(local[0]), wp.abs(local[1]))
  side = half[0] * wp.static(INSIDE_STANDING) + slack
  if across >= side or wp.abs(local[2]) > half[2] * wp.static(INSIDE_STANDING) + slack:
    return local
  out = side / wp.max(across, 1.0e-12)
  return wp.vec3(local[0] * out, local[1] * out, local[2])


@wp.func
def _in_reach(
  # In:
  proxies: Proxies,
  world: int,
  cam: int,
  base_bin: int,
  listed: int,
  p: wp.vec3,
) -> wp.uint64:
  """Which of the tile's `listed` proxies, one bit each, have `p` in their reach."""
  near = wp.uint64(0)
  for j in range(listed):
    sphere = proxies.centre_reach2[world, cam * proxies.count + int(proxies.bins[world, base_bin + 1 + j])]
    if wp.length_sq(wp.vec3(sphere[0], sphere[1], sphere[2]) - p) < sphere[3]:
      near = near | _bit(j)
  return near


@wp.func
def _visibility(
  # In:
  proxies: Proxies,
  world: int,
  cam: int,
  base_bin: int,
  near: wp.uint64,
  p: wp.vec3,
  n: wp.vec3,
) -> float:
  """The visible fraction (1: open) of view-space point p with normal n under the proxies `near` of
  its tile (`_in_reach`)."""
  slack = wp.static(INSIDE_DEPTH) * wp.length(p)
  visible = float(1.0)
  left = near
  while left != wp.uint64(0):
    i = cam * proxies.count + int(proxies.bins[world, base_bin + 1 + _lowest(left)])
    left = left & (left - wp.uint64(1))
    visible *= 1.0 - _occlusion(proxies, world, i, p, n, slack)
  return visible


@wp.func
def _occlusion(
  # In:
  proxies: Proxies,
  world: int,
  i: int,
  p: wp.vec3,
  n: wp.vec3,
  slack: float,
) -> float:
  """What proxy `i` hides of point p with normal n, in [0, 1]; nothing of its own object."""
  sphere = proxies.centre_reach2[world, i]
  d = wp.vec3(sphere[0], sphere[1], sphere[2]) - p
  half = proxies.half[world, i]
  axes = proxies.axes[world, i]
  local = -(axes @ d)  # p in the proxy's frame
  kind = proxies.kind[world, i]
  # The proxy's support along n: entirely below the tangent plane, it covers nothing.
  an = axes @ n
  top = wp.dot(n, d) + wp.abs(an[0]) * half[0] + wp.abs(an[1]) * half[1] + wp.abs(an[2]) * half[2]
  if top <= 0.0 or _inside(kind, local, half, slack):
    return 0.0
  occ = float(0.0)
  if kind == wp.static(KIND_SPHERE):
    occ = sphere_occlusion(d, n, half[0])
  elif kind == wp.static(KIND_ELLIPSOID):
    occ = _ellipsoid_occlusion_r(local, an, half * wp.static(1.0 / ROUND), proxies.ellipsoid_r[world, i])
  else:
    if kind == wp.static(KIND_ROUND):
      local = _beside_round(local, half, slack)
    occ = box_occlusion(local, an, half)
  return wp.clamp(occ, 0.0, 1.0) * wp.min((1.0 - wp.dot(d, d) / sphere[3]) * wp.static(FADE), 1.0)


@wp.func
def _axis(
  # In:
  out: OutputArrays,
  world: int,
  base: int,
  width: int,
  height: int,
  sight: _Sight,
  x: int,
  y: int,
  dx: int,
  dy: int,
  p: wp.vec3,
  along: int,
) -> wp.vec3:
  """The step of the surface at point `p` of the pixel (dx, dy) away from (x, y), along the image's
  rows (`along` 0) or columns (1): on the side where it goes on. 0 without a neighbour."""
  ax, ay = 1 - along, along
  after, after_ok = _point(out, world, base, width, height, sight, x, y, dx + ax, dy + ay)
  before, before_ok = _point(out, world, base, width, height, sight, x, y, dx - ax, dy - ay)
  if not (after_ok or before_ok):
    return wp.vec3(0.0)
  i, size, stride = wp.where(along == 0, x + dx, y + dy), wp.where(along == 0, width, height), wp.where(along == 0, 1, width)
  side = _smooth_side(out, world, base + (y + dy) * width + x + dx, stride, i, size)
  return _step(p, after, after_ok and side >= 0, before, before_ok and side <= 0)


@wp.func(inline=True)
def _quad(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> _Quad:
  """The four points as the rows of a matrix."""
  points = _Quad()
  points[0] = a
  points[1] = b
  points[2] = c
  points[3] = d
  return points


@wp.func(inline=True)
def _picked(points: _Quad, k: int) -> wp.vec3:
  """Row `k` of `points`, chosen by comparisons: a run-time index would move the matrix out of the
  registers."""
  return wp.where(k == 0, points[0], wp.where(k == 1, points[1], wp.where(k == 2, points[2], points[3])))


@wp.func
def _near_first(
  # In:
  points: _Quad,
  right: bool,
  below: bool,
  across: bool,
) -> int:
  """Which pixels of a quad have a surface (`right` ...) near the first one's, one bit each."""
  limit = wp.static(CONTACT * CONTACT) * wp.dot(points[0], points[0])
  bits = 1
  bits += wp.where(right and wp.length_sq(points[1] - points[0]) < limit, 2, 0)
  bits += wp.where(below and wp.length_sq(points[2] - points[0]) < limit, 4, 0)
  bits += wp.where(across and wp.length_sq(points[3] - points[0]) < limit, 8, 0)
  return bits


@wp.func
def _on_objects(
  # In:
  proxies: Proxies,
  world: int,
  cam: int,
  base_bin: int,
  near: wp.uint64,
  points: _Quad,
  found: int,
) -> int:
  """Which pixels of a quad lie on a moving object, one bit each: the first, on its right, below and
  across, at `points`, within one of the proxies `near` (`_in_reach`). A pixel far from
  the first one (its bit in `found` 0: `_near_first`) counts as it: no contact is between them, and
  the display tells them apart by their depths."""
  slack = wp.static(INSIDE_DEPTH) * wp.length(points[0])
  left = found
  todo = near
  while todo != wp.uint64(0) and left != 0:
    i = cam * proxies.count + int(proxies.bins[world, base_bin + 1 + _lowest(todo)])
    todo = todo & (todo - wp.uint64(1))
    sphere = proxies.centre_reach2[world, i]
    centre = wp.vec3(sphere[0], sphere[1], sphere[2])
    for k in range(4):
      d = points[k] - centre
      # First its bounding sphere (an ellipsoid's true shape is 1 / ROUND larger than `half`).
      if (left & (1 << k)) != 0 and wp.dot(d, d) * wp.static((REACH * ROUND / INSIDE) ** 2) <= sphere[3]:
        if _inside(proxies.kind[world, i], proxies.axes[world, i] @ d, proxies.half[world, i], slack):
          left = left & ~(1 << k)
  return wp.where((left & 1) != 0, found & ~left, 15 & ~left)


@wp.func(inline=True)
def lit_pixel(bits: int) -> int:
  """The pixel of a quad whose occlusion is kept, `bits` telling which lie on a moving object: the
  first, or at a contact (not 0, not 15) the first of those beside the object."""
  return wp.where((bits & 1) == 0 or bits == 15, 0, _lowest(wp.uint64(~bits)))


@wp.func
def _settled(
  # In:
  points: _Quad,
  found: int,
  bits: int,
  n: wp.vec3,
) -> int:
  """The `bits` of a quad (`_on_objects`) if it holds a contact: `n` is the normal at its
  `lit_pixel`, and another pixel is off its plane. Else a surface runs through the quad in and
  out of a proxy, and all four are what the first one is."""
  if bits == 0 or bits == 15:
    return bits
  p = _picked(points, lit_pixel(bits))
  for k in range(4):
    d = points[k] - p
    if (found & (1 << k)) != 0 and wp.abs(wp.dot(d, n)) > wp.static(BEND) * wp.length(d):
      return bits
  return 15 * (bits & 1)


@wp.func(inline=True)
def tile_bin(proxies: Proxies, cam: int, tile: int) -> int:
  """Where the list of the proxies of camera `cam`'s `tile` starts in `Proxies.bins`."""
  return (cam * proxies.max_tiles + tile) * wp.static(BIN)


@wp.func
def pixel_visibility(
  # In:
  out: OutputArrays,
  proxies: Proxies,
  lens: Lens,
  world: int,
  cam: int,
  base: int,
  x: int,
  y: int,
  width: int,
  height: int,
  jitter: wp.vec2,
  base_bin: int,
  listed: int,
  quad: bool,
  curved: bool,
) -> wp.vec2:
  """(visibility, bits) of pixel `(x, y)`: its geometric contact AO visibility in `[0, 1]` (1:
  unoccluded, the sky or outside reach) and 0. With `quad`: the bits 1, 2, 4 and 8 of it and of the
  pixels on its right, below and across that lie on a moving object itself (within a proxy); if only
  some do, the visibility is that of one beside the object. The pixel's tile lists `listed` proxies,
  not 0, at `base_bin` (`tile_bin`).
  The sky and a pixel out of every reach stop early. Not `curved`: compiled for the straight cameras
  alone (`Proxies.curved` 0)."""
  # Early-out on sky / miss pixels BEFORE constructing camera projection parameters.
  z = depth_at(out, world, base + y * width + x)
  if z <= 0.0:
    return wp.vec2(1.0, 0.0)
  radial = out_on(out.bits, wp.static(OUT_DEPTH_RADIAL))
  sight = _Sight()
  if curved and proxies.curved != 0:
    sight, ok = _lens_sight(proxies, lens, world, cam, x, y, z, width, height, jitter, radial)
    if not ok:
      return wp.vec2(1.0, 0.0)
  else:
    sight = _straight_sight(proxies, lens, world, cam, x, y, width, height, jitter, radial)
  p = sight.origin + sight.ray * z
  near = _in_reach(proxies, world, cam, base_bin, listed, p)
  if near == wp.uint64(0):
    return wp.vec2(1.0, 0.0)
  dx, dy, bits, found, points = 0, 0, 0, 0, _Quad()
  if quad:
    right, right_ok = _point(out, world, base, width, height, sight, x, y, 1, 0)
    below, below_ok = _point(out, world, base, width, height, sight, x, y, 0, 1)
    across, across_ok = _point(out, world, base, width, height, sight, x, y, 1, 1)
    points = _quad(p, right, below, across)
    found = _near_first(points, right_ok, below_ok, across_ok)
    bits = _on_objects(proxies, world, cam, base_bin, near, points, found)
    ground = lit_pixel(bits)
    dx, dy, p = ground & 1, ground >> 1, _picked(points, ground)
  n = wp.cross(
    _axis(out, world, base, width, height, sight, x, y, dx, dy, p, 0),
    _axis(out, world, base, width, height, sight, x, y, dx, dy, p, 1),
  )
  if wp.length_sq(n) <= 0.0:
    return wp.vec2(1.0, float(bits))
  n = wp.normalize(n)
  if wp.dot(n, sight.ray) > 0.0:
    n = -n
  bits = _settled(points, found, bits, n)  # first: the quad's points are not kept for what follows
  return wp.vec2(_visibility(proxies, world, cam, base_bin, near, p, n), float(bits))


@wp.func(inline=True)
def attenuation(
  # In:
  hdr: wp.vec3,
  out: OutputArrays,
  world: int,
  adr: int,
  visible: float,
  strength: float,
) -> float:
  """What the occlusion leaves of pixel `adr`'s light `hdr` (as the render wrote it, unexposed),
  in [0, 1]: only its ambient light is darkened, to `visible` in [0, 1] at `strength` 1."""
  if visible >= 1.0:
    return 1.0
  ambient = wp.float32(f16s(out, out.table.ambient, 1)[world, adr])
  share = wp.min(ambient / wp.max(color.luminance(hdr), 1.0e-12), 1.0)
  return 1.0 - share * strength * (1.0 - visible)


@wp.kernel
def darken_kernel(
  # In:
  proxies: Proxies,
  lens: wp.array1d[Lens],
  jitter: wp.array1d[wp.vec2],
  strength: float,
  cam: int,
  width: int,
  height: int,
  worlds: wp.array1d[int],
  first: int,
  # In / Out:
  out: OutputArrays,
) -> None:
  """Darkens the ambient light in the "hdr" image of camera `cam` (`-ncam`: all, of one size), from
  pixel `first` on; the images are taken `jitter` off the pixels' centres."""
  row, j = wp.tid()
  unit, c_id = row, cam
  if cam < 0:
    unit = row // -cam
    c_id = row + unit * cam
  w = _unit_world(worlds, unit)
  if w < 0 or skipped(out, w) or (lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return
  i = first + j
  y = i // width
  base = lens[c_id].adr
  x = i - y * width
  base_bin = tile_bin(proxies, c_id, y // wp.static(TILE) * proxies.tiles_x[c_id] + x // wp.static(TILE))
  listed = int(proxies.bins[w, base_bin])
  if listed == 0:
    return
  seen = pixel_visibility(
    out, proxies, lens[c_id], w, c_id, base, x, y, width, height, batched1d(jitter, w), base_bin, listed, False, True
  )
  if seen[0] < 1.0:
    hdr = read_hdr(out, w, base + i)
    store_hdr(out, w, base + i, hdr * attenuation(hdr, out, w, base + i, seen[0], strength))


def darken(
  out: OutputArrays,
  proxies: Proxies,
  strength: float,
  lens: wp.array[Lens, [int]],
  sizes: list[tuple[int, int]],
  jitter: wp.array[wp.vec2, [int]],
  worlds: wp.array[int, [int]],
  nunit: int,
  device: wp.Device,
) -> None:
  """Applies the contact occlusion to the "hdr" images of `out`, every pixel its own."""
  ncam = len(sizes)
  together = len(set(sizes)) == 1
  for cam in (-ncam,) if together else range(ncam):
    width, height = sizes[max(cam, 0)]
    rows = nunit * ncam if together else nunit

    def band(a: int, b: int, cam: int = cam, width: int = width, height: int = height, rows: int = rows) -> None:
      """Pixels [a, b) of the camera's image."""
      inputs = [proxies, lens, jitter, strength, cam, width, height, worlds, a]
      wp.launch(darken_kernel, dim=(rows, b - a), inputs=inputs, outputs=[out], device=device)

    launch_bands(darken_kernel.module, device=device, n=width * height, launch=band, min_band=_BAND)


@wp.func
def _mark_tiles(
  # Out:
  occluded: wp.array3d[int],
  # In:
  world: int,
  cam: int,
  hx: int,
  hy: int,
  width: int,
  height: int,
  shown: wp.vec2i,
) -> None:
  """Marks the tiles of the `shown` image that read the half-resolution pixel (hx, hy). Traced
  pixels up to two away read it (three on the right and below, at a contact), and a shown pixel the
  traced ones up to one away from its nearest, which the jitter (half a pixel) moves."""
  scale_x = float(shown[0]) / float(width)
  scale_y = float(shown[1]) / float(height)
  tiles_x = (shown[0] + wp.static(TILE - 1)) // wp.static(TILE)
  x0 = wp.max(int((float(hx * 2) - 3.5) * scale_x - 0.5), 0) // wp.static(TILE)
  y0 = wp.max(int((float(hy * 2) - 3.5) * scale_y - 0.5), 0) // wp.static(TILE)
  x1 = wp.min(int((float(hx * 2) + 4.5) * scale_x - 0.5), shown[0] - 1) // wp.static(TILE)
  y1 = wp.min(int((float(hy * 2) + 4.5) * scale_y - 0.5), shown[1] - 1) // wp.static(TILE)
  for ty in range(y0, y1 + 1):
    for tx in range(x0, x1 + 1):
      occluded[world, cam, ty * tiles_x + tx] = 1


@specialize
def make_half_res_vis(*, curved: bool) -> wp.Kernel:
  """The half-resolution occlusion's kernel, with lens models and ray bundles if `curved`: their
  rays take more registers than all else, and those set how many pixels a GPU holds at once."""

  @wp.kernel(module="unique", enable_backward=False, module_options={**_OPTIONS, "block_dim": _VIS_BLOCK})
  def half_res_vis_kernel(
    # In:
    out: OutputArrays,
    tmp: Temporal,
    proxies: Proxies,
    lens: wp.array1d[Lens],
    cam: int,
    cam_adr: int,
    half_adr: int,
    width: int,
    height: int,
    hw: int,
    hh: int,
    shown: wp.vec2i,
    worlds: wp.array1d[int],
    # Out:
    occlusion_out: wp.array2d[wp.uint16],
    occluded: wp.array3d[int],
  ) -> None:
    """Half-resolution (`hw x hh`) contact occlusion for the depth-aware 2x2 upsampling inside the
    tiled TAA display. Over the zeros of open pixels, `occlusion_out` gets for each quad of pixels
    which of them (1: the first, 2: on its right, 4: below, 8: across) lie on a moving object
    itself, plus 16 times the occlusion, in 0 ... `LEVELS`, of the first or of one beside the
    object. `occluded` gets a 1 for each TILE x TILE pixel tile of the `shown` image that reads an
    occlusion: the display upsamples in these alone.

    The threads run tile by tile: those of a CUDA warp share a bin, so most warps end at an empty
    one and those near an object keep their threads busy."""
    uc, i = wp.tid()
    if cam < 0:
      ncam = -cam
      unit = uc // ncam
      c_id = uc - unit * ncam
      c_adr = lens[c_id].adr
      h_adr = c_id * (hw * hh)
    else:
      unit = uc
      c_id = cam
      c_adr = cam_adr
      h_adr = half_adr
    w = _unit_world(worlds, unit)
    if w < 0:
      return
    tile = i // 64
    lane = i - tile * 64
    base_bin = tile_bin(proxies, c_id, tile)
    listed = int(proxies.bins[w, base_bin])
    if listed == 0:
      return
    if skipped(out, w) or (lens[c_id].wants & wp.static(WANT_RGB)) == 0:
      return
    tiles_x = (hw + 7) // 8
    row = tile // tiles_x
    hx = (tile - row * tiles_x) * 8 + (lane & 7)
    if hx >= hw:
      return
    hy = row * 8 + (lane >> 3)
    if hy < hh:
      fx = wp.min(hx * 2, width - 1)
      fy = wp.min(hy * 2, height - 1)
      seen = pixel_visibility(
        out,
        proxies,
        lens[c_id],
        w,
        c_id,
        c_adr,
        fx,
        fy,
        width,
        height,
        tmp.jitter[w],
        base_bin,
        listed,
        True,
        wp.static(curved),
      )
      level = int(wp.clamp(wp.round((1.0 - seen[0]) * wp.static(float(LEVELS))), 0.0, wp.static(float(LEVELS))))
      code = 16 * level + int(seen[1])
      if code != 0:
        occlusion_out[w, h_adr + hy * hw + hx] = wp.uint16(code)
      if level != 0:
        _mark_tiles(occluded, w, c_id, hx, hy, width, height, shown)

  return half_res_vis_kernel


def _in_blocks(width: int, height: int) -> int:
  """The threads that cover `width x height` half-resolution pixels in whole tiles of 8 x 8."""
  return -(-width // 8) * -(-height // 8) * 64


def run_half_res_vis(
  out: OutputArrays,
  tmp: Temporal,
  proxies: Proxies,
  lens: wp.array[Lens, [int]],
  sizes: list[tuple[int, int]],
  half_sizes: list[tuple[int, int]],
  shown_sizes: list[tuple[int, int]],
  adr: list[int],
  half_adr: list[int],
  worlds: wp.array[int, [int]],
  nunit: int,
  buffer: wp.array[int, [int]],
  occlusion_out: wp.array[wp.uint16, [int, int]],
  occluded: wp.array[int, [int, int, int]],
  device: wp.Device,
) -> None:
  """Runs the half-resolution contact occlusion of every camera into two views of `buffer`."""
  if proxies.count <= 0:
    return
  buffer.zero_()
  kernel = make_half_res_vis(curved=proxies.curved != 0)
  ncam = len(sizes)
  if ncam >= 2 and all(sz == sizes[0] for sz in sizes):
    width, height = sizes[0]
    hw, hh = half_sizes[0]
    shown = shown_sizes[0]
    wp.launch(
      kernel,
      dim=(nunit * ncam, _in_blocks(hw, hh)),
      inputs=[out, tmp, proxies, lens, -ncam, 0, 0, width, height, hw, hh, wp.vec2i(*shown), worlds],
      outputs=[occlusion_out, occluded],
      device=device,
      block_dim=_VIS_BLOCK,
    )
    return
  for c, ((width, height), (hw, hh), shown, c_adr, h_adr) in enumerate(
    zip(sizes, half_sizes, shown_sizes, adr, half_adr, strict=True)
  ):
    wp.launch(
      kernel,
      dim=(nunit, _in_blocks(hw, hh)),
      inputs=[out, tmp, proxies, lens, c, c_adr, h_adr, width, height, hw, hh, wp.vec2i(*shown), worlds],
      outputs=[occlusion_out, occluded],
      device=device,
      block_dim=_VIS_BLOCK,
    )
