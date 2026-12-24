"""What the "motion" output keeps between frames: the state (`Temporal`, kept by
`history.History`) and the first hit's history (`make_write_history`: exact motion through the
previous instance and camera poses and projection, with its status: `FlowStatus`).

Compiled in only when the motion output is (`Features.history`), invoked from
`trace.optix.rich_post`.

Determinism: no atomics feed a color. Same seed, inputs and reset pattern -> bitwise identical
images.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import warp as wp

from raywarp._base.types import ProjectionType
from raywarp.core.kernels.abi import rays as trace
from raywarp.core.kernels.abi.features import Features
from raywarp.core.kernels.abi.output_layout import OUT_FLOW_STATUS, FlowStatus
from raywarp.core.kernels.abi.rays import GeometryFields, Hit
from raywarp.core.kernels.abi.structs import OutputArrays, lens_coefficients, u8s
from raywarp.core.kernels.abi.toggles import out_on
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.trace.accel import instances
from raywarp.core.trace.rays import camera, primary

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})

# Largest finite float16: the previous depths are clamped to it (`Temporal.gz`).
HALF_MAX: Final = 65504.0
# Motion status: relative depth precision of the occlusion test, 2 x the float16 rounding of the
# stored previous depth (2^-11 relative): equal depths never read as occluded.
OCCLUSION_TOLERANCE: Final = 2.0**-10
# `Temporal.flags` bits: apply TAA jitter; store internal motion in FP16 (`vec2h`).
TEMPORAL_TAA: Final = 2
TEMPORAL_MOTION16: Final = 16
# Positions of TAA's jitter within an output pixel. A smaller traced image needs as many for each
# output pixel that a traced one covers (`jitter_phases`).
_JITTER_PHASES: Final = 16


def jitter_phases(scale: float) -> int:
  """Frames before the jitter repeats, for an image traced at `scale` times the output's size."""
  return round(_JITTER_PHASES / (scale * scale))


@wp.func
def _radical_inverse(
  # In:
  i: int,
  base: int,
) -> float:
  """The digits of `i` in `base`, mirrored behind the point: evenly spread values in [0, 1)."""
  mirrored = int(0)
  size = int(1)
  while i > 0:
    mirrored = mirrored * base + i % base
    size *= base
    i = i // base
  return float(mirrored) / float(size)


@wp.func
def halton_jitter(
  # In:
  frame: int,
  phases: int,
) -> wp.vec2:
  """Frame `frame`'s offset within the traced pixel, in (-0.5, 0.5): Halton(2, 3), `phases` long."""
  i = (frame + phases) % phases + 1
  return wp.vec2(_radical_inverse(i, 2) - 0.5, _radical_inverse(i, 3) - 0.5)


@wp.struct
class PrevCamera:
  """A rendering camera as the previous frame saw it (`Temporal.prev_camera`)."""

  pos: wp.vec3
  rot: wp.mat33
  fovy: float
  intrinsics: wp.vec4
  distortion: lens_coefficients


@wp.struct
class Temporal:
  """Per-world temporal state and buffers ((1, ..., 1) placeholders where not compiled in).

  Attributes:
    frame: (nworld,) frames rendered since the last reset (the previous-depth slot).
    count: (nworld, ncam) frames since the last reset.
    gz: (nworld, 2, ncam * H * W) planar depth of the first hit (0: miss; float16, clamped to
      HALF_MAX: 5e-4 relative), slot frame % 2: this frame's and the previous one's (the motion
      status's occlusion test).
    motion: (nworld, ncam * H * W) the FP32 "motion" output (placeholder when internal FP16).
    motion16: (nworld, ncam * H * W) internal FP16 `vec2h` motion buffer (`TEMPORAL_MOTION16`).
    prev_camera: (nworld, ncam) the rendering cameras of the previous frame (pose, projection).
    prev_instance_pos: (nworld, ncolumn) per-world pose columns of the previous frame.
    prev_instance_rot: (nworld, ncolumn) the same frames.
    reset_history: (nworld,) per-world RL episode reset flag (1 = reset this frame, 0 = normal).
    new_light: (nworld,) a lamp or the sky of the world was switched since the last frame.
    jitter: (nworld,) per-world Halton(2, 3) sub-pixel jitter in [-0.5, 0.5) pixels (0 off).
    jitter_phases: frames before the jitter repeats.
    flags: bitmask of `TEMPORAL_TAA` and `TEMPORAL_MOTION16`.
  """

  frame: wp.array1d[int]
  count: wp.array2d[int]
  gz: wp.array3d[wp.float16]
  motion: wp.array2d[wp.vec2]
  motion16: wp.array2d[wp.vec2h]
  prev_camera: wp.array2d[PrevCamera]
  prev_instance_pos: wp.array2d[wp.vec3]
  prev_instance_rot: wp.array2d[wp.mat33]
  reset_history: wp.array1d[wp.uint8]
  new_light: wp.array1d[bool]
  jitter: wp.array1d[wp.vec2]
  jitter_phases: int
  flags: int


@wp.func(inline=True)
def colors_restart(
  # In:
  tmp: Temporal,
  w: int,
  c: int,
) -> bool:
  """Whether the past colors of camera `c` in world `w` say nothing about this frame: a reset, a
  camera cut or a switched light."""
  return tmp.reset_history[w] != wp.uint8(0) or tmp.count[w, c] == 0 or tmp.new_light[w]


@wp.func(inline=True)
def read_motion(
  # In:
  tmp: Temporal,
  w: int,
  adr: int,
) -> wp.vec2:
  """Reads pixel motion from internal FP16 `motion16` (`TEMPORAL_MOTION16`) or FP32 `motion`."""
  if (tmp.flags & wp.static(TEMPORAL_MOTION16)) != 0:
    return wp.vec2(tmp.motion16[w, adr])
  return tmp.motion[w, adr]


@wp.func(inline=True)
def write_motion(
  # Out:
  tmp: Temporal,
  # In:
  w: int,
  adr: int,
  mv: wp.vec2,
) -> None:
  """Writes pixel motion to internal FP16 `motion16` (`TEMPORAL_MOTION16`) or FP32 `motion`."""
  if (tmp.flags & wp.static(TEMPORAL_MOTION16)) != 0:
    mx = wp.clamp(mv[0], -wp.static(HALF_MAX), wp.static(HALF_MAX))
    my = wp.clamp(mv[1], -wp.static(HALF_MAX), wp.static(HALF_MAX))
    tmp.motion16[w, adr] = wp.vec2h(wp.float16(mx), wp.float16(my))
  else:
    tmp.motion[w, adr] = mv


@wp.func
def previous_pixel(
  # Data in:
  tmp: Temporal,
  # In:
  pix: camera.Pixel,
  worldid: int,
) -> camera.Pixel:
  """`pix` as the previous frame saw it: its camera pose, field of view and intrinsics."""
  prev = pix
  c = tmp.prev_camera[worldid, pix.camid]
  prev.pos = c.pos
  prev.rot = c.rot
  prev.fovy = c.fovy
  prev.intrinsics = c.intrinsics
  prev.distortion = c.distortion
  return prev


# write_history(geo, out, tmp, pix, worldid, adr, hit, origin, direction, depth_axis): a first
# hit's previous depth, motion and motion status.
type WriteHistory = Callable[
  [GeometryFields, OutputArrays, Temporal, camera.Pixel, int, int, Hit, wp.vec3, wp.vec3, wp.vec3], None
]


@wp.func
def _previous_status(
  # In:
  pix: camera.Pixel,
  uv_prev: wp.vec2,
  ok_prev: bool,
  zprev: float,
) -> int:
  """The `FlowStatus` of a point at depth `zprev` (`camera.view_depth`: planar, along the ray for
  fisheye) and image position `uv_prev` (`ok_prev`: `camera.project`'s) in the previous camera,
  before the occlusion test: BEHIND its near plane (or a pinhole's eye), OUT_OF_FRAME of its image
  (a fisheye's model range included) or beyond its far plane, else VALID."""
  fisheye = (
    pix.lens.projection == wp.static(int(ProjectionType.FISHEYE))
    or pix.lens.projection == wp.static(int(ProjectionType.FTHETA))
    or pix.lens.projection == wp.static(int(ProjectionType.DOUBLE_SPHERE))
  )
  if zprev <= wp.max(pix.lens.znear, 0.0) or (not ok_prev and not fisheye):
    return wp.static(int(FlowStatus.BEHIND))
  if not ok_prev:
    return wp.static(int(FlowStatus.OUT_OF_FRAME))
  if pix.lens.zfar > 0.0 and zprev > pix.lens.zfar:
    return wp.static(int(FlowStatus.OUT_OF_FRAME))
  if uv_prev[0] < 0.0 or uv_prev[1] < 0.0 or uv_prev[0] >= float(pix.width) or uv_prev[1] >= float(pix.height):
    return wp.static(int(FlowStatus.OUT_OF_FRAME))
  return wp.static(int(FlowStatus.VALID))


@specialize
def make_reproject(f: Features, model: primary.CameraModel):
  """reproject(geo, tmp, pix, worldid, hit, origin, direction, depth) -> (motion [px],
  planar depth in the previous frame: 0 miss, -1 invalid, `FlowStatus` without the occlusion
  test) of a first hit.

  Exact motion: the previous instance pose of the hit point and the previous camera (pose and
  projection, `previous_pixel`); a flex hit's is the camera's part alone, since its previous
  vertices are not kept (UNKNOWN); moving ray bundles have no reprojection (-1,
  UNKNOWN). A point behind the previous camera's near plane has no motion (-1, BEHIND); one
  outside its image keeps its motion (OUT_OF_FRAME). The projection is camera model `model`'s.
  """
  bundle = model.bundle
  project = camera.make_project(distortion=model.distortion)
  compact = f.compact_poses
  pose = trace.instance_pose(compact=compact, bound=f.bound)
  column = instances.pose_column(compact=compact, bound=f.bound)
  unknown = int(FlowStatus.UNKNOWN)
  miss = int(FlowStatus.MISS)
  valid = int(FlowStatus.VALID)

  @wp.func
  @device_generic
  def reproject[G: GeometryFields](
    # Model:
    geo: G,
    # Data in:
    tmp: Temporal,
    # In:
    pix: camera.Pixel,
    worldid: int,
    hit: trace.Hit,
    origin: wp.vec3,
    direction: wp.vec3,
    depth: float,
  ) -> tuple[wp.vec2, float, int]:
    """(motion [px], planar depth in the previous frame: 0 miss, -1 invalid, `FlowStatus`
    without the occlusion test)."""
    # A reset view has no previous frame: stale poses must not affect its motion.
    if tmp.count[worldid, pix.camid] == 0 or tmp.reset_history[worldid] != wp.uint8(0):
      return wp.vec2(0.0), -1.0, wp.static(unknown)
    prev = previous_pixel(tmp, pix, worldid)
    camera_static = prev.pos == pix.pos and prev.rot == pix.rot and prev.fovy == pix.fovy and prev.intrinsics == pix.intrinsics
    camera_static = camera_static and (wp.static(not model.distortion) or prev.distortion == pix.distortion)
    g = hit.instance_id
    if g == -1:
      if camera_static:
        return wp.vec2(0.0), 0.0, wp.static(miss)
      if wp.static(bundle) or wp.length_sq(direction) == 0.0:
        return wp.vec2(0.0), -1.0, wp.static(miss)
      if pix.lens.projection == wp.static(int(ProjectionType.ORTHOGRAPHIC)):
        return wp.vec2(0.0), -1.0, wp.static(miss)
      # Background at infinity: the direction seen by both cameras (rotation and projection).
      uv, ok = project(pix, wp.transpose(pix.rot) @ direction)
      uv_prev, ok_prev = project(prev, wp.transpose(prev.rot) @ direction)
      if ok and ok_prev:
        return uv_prev - uv, 0.0, wp.static(miss)
      return wp.vec2(0.0), -1.0, wp.static(int(FlowStatus.OUT_OF_FRAME))
    point = origin + direction * hit.dist
    prev_point = point
    # A deformable (`FLEX_HIT`) moved by an amount nobody recorded: its motion is the camera's
    # alone, which the temporal filters and motion blur use, and its status says so.
    point_static = True
    is_flex = g == wp.static(trace.FLEX_HIT)
    if not is_flex:
      gpos, gmat = pose(geo, worldid, g)
      # Shared instances of a compact layout are static (no previous pose column).
      ppos = gpos
      pmat = gmat
      col = column(geo, g)
      if wp.static(not compact) or col >= 0:
        ppos = tmp.prev_instance_pos[worldid % tmp.prev_instance_pos.shape[0], col]
        pmat = tmp.prev_instance_rot[worldid % tmp.prev_instance_rot.shape[0], col]
      point_static = ppos == gpos and pmat == gmat
      if not point_static:
        prev_point = pmat @ (trace.frame_inverse(gmat) @ (point - gpos)) + ppos
    if camera_static and point_static:
      return wp.vec2(0.0), depth, wp.where(is_flex, wp.static(unknown), wp.static(valid))
    if wp.static(bundle):
      return wp.vec2(0.0), -1.0, wp.static(unknown)
    uv, ok = project(pix, wp.transpose(pix.rot) @ (point - pix.pos))
    # The previous position through the previous frame's camera pose and projection.
    pc = wp.transpose(prev.rot) @ (prev_point - prev.pos)
    uv_prev, ok_prev = project(prev, pc)
    if not ok:
      return wp.vec2(0.0), -1.0, wp.static(unknown)
    zprev = camera.view_depth(prev.lens, pc)
    status = _previous_status(prev, uv_prev, ok_prev, zprev)
    # No motion where the previous camera did not image the point (behind it, or outside a
    # fisheye's model, where `project`'s position is meaningless).
    if status == wp.static(int(FlowStatus.BEHIND)) or not ok_prev:
      return wp.vec2(0.0), -1.0, status
    return uv_prev - uv, zprev, wp.where(is_flex, wp.static(unknown), status)

  return reproject


@wp.func
def _previous_depth_range(
  # Data in:
  tmp: Temporal,
  # In:
  worldid: int,
  slot: int,
  base: int,
  width: int,
  height: int,
  p: wp.vec2,
) -> wp.vec2:
  """(min, max) of the previous frame's first-hit planar depths (`Temporal.gz` slot `slot`; the
  camera's pixels from `base`) at the pixel centres around image position `p` (one pixel, or up to
  four between centres); max inf when one of them is a miss."""
  q = p - wp.vec2(0.5)
  x0 = wp.clamp(int(wp.floor(q[0])), 0, width - 1)
  x1 = wp.clamp(int(wp.ceil(q[0])), 0, width - 1)
  y0 = wp.clamp(int(wp.floor(q[1])), 0, height - 1)
  y1 = wp.clamp(int(wp.ceil(q[1])), 0, height - 1)
  # When `q` falls outside the outermost pixel sample centres (e.g. TAA jitter at image borders),
  # include the adjacent inward pixel so planar slope extrapolation keeps `(r[1] - r[0])` valid.
  if q[0] < 0.0 and width > 1:
    x0 = 0
    x1 = 1
  elif q[0] > float(width - 1) and width > 1:
    x0 = width - 2
    x1 = width - 1
  if q[1] < 0.0 and height > 1:
    y0 = 0
    y1 = 1
  elif q[1] > float(height - 1) and height > 1:
    y0 = height - 2
    y1 = height - 1
  lo = float(wp.inf)
  hi = float(0.0)
  for k in range(4):
    x = wp.where(k % 2 == 0, x0, x1)
    y = wp.where(k < 2, y0, y1)
    z = float(tmp.gz[worldid, slot, base + y * width + x])
    if z == 0.0:
      hi = wp.inf  # the background: nothing in front of the point
    lo = wp.min(lo, z)
    hi = wp.max(hi, z)
  return wp.vec2(lo, hi)


@wp.func
def occluded(
  # Data in:
  tmp: Temporal,
  # In:
  pix: camera.Pixel,
  worldid: int,
  slot: int,
  mv: wp.vec2,
  zexp: float,
) -> bool:
  """Whether the point now at pixel `pix`, seen at planar depth `zexp` and image position pixel
  centre + `mv` by the previous frame, was hidden there by a nearer surface (previous depths in
  slot `slot`).

  It was visible when `zexp` is at most the farthest previous depth around that position plus
  their spread and the depth precision: a continuous surface's depth inside a pixel cell stays
  within its corners' range widened by that range (a plane or a convex surface stays within the
  range; a concave crease exceeds it by at most a pixel's depth change), while an occluder hides
  the point behind all four corners.

  Under TAA Halton jitter, the current ray was traced at `(px + 0.5, py + 0.5) + pix.jitter` and
  previous depth texels `(ix, iy)` were sampled at `(ix + 0.5, iy + 0.5) + prev_jitter`, so the
  query point in the previous sample lattice is shifted by `pix.jitter - prev_jitter`. This keeps
  the sample strictly inside the 2x2 bracket of previous depth samples on static and moving
  slanted surfaces without widening disocclusion tolerance on moving edges.
  """
  jitter_delta = wp.vec2(0.0, 0.0)
  if (tmp.flags & wp.static(TEMPORAL_TAA)) != 0 and (pix.jitter[0] != 0.0 or pix.jitter[1] != 0.0) and tmp.frame.shape[0] > 0:
    jitter_delta = pix.jitter - halton_jitter(tmp.frame[worldid] - 1, tmp.jitter_phases)
  p = wp.vec2(float(pix.px) + 0.5, float(pix.py) + 0.5) + mv + jitter_delta
  r = _previous_depth_range(tmp, worldid, slot, pix.lens.adr, pix.width, pix.height, p)
  z = wp.min(zexp, wp.static(HALF_MAX))
  return z > r[1] + (r[1] - r[0]) + r[1] * wp.static(OCCLUSION_TOLERANCE)


@specialize
def make_write_history(f: Features, model: primary.CameraModel) -> WriteHistory:
  """write_history(geo, out, tmp, pix, worldid, adr, hit, origin, direction, depth_axis): the
  first hit's motion and motion status for the outputs (through camera model `model`'s
  projection), and its depth for the next frame's occlusion test."""
  reproject = make_reproject(f, model)

  @wp.func
  @device_generic
  def write_history[G: GeometryFields](
    # Model:
    geo: G,
    # Out:
    out: OutputArrays,
    tmp: Temporal,
    # In:
    pix: camera.Pixel,
    worldid: int,
    adr: int,
    hit: trace.Hit,
    origin: wp.vec3,
    direction: wp.vec3,
    depth_axis: wp.vec3,
  ):
    """Motion / motion status of the pixel's first hit for the outputs, its depth for the next
    frame."""
    if wp.static(f.motion):
      depth = float(0.0)
      if hit.instance_id != -1:
        if wp.static(model.bundle):
          depth = camera.eye_distance(hit.dist, depth_axis, pix.lens.znear) * -depth_axis[2]
        else:
          pc = wp.transpose(pix.rot) @ (origin + direction * hit.dist - pix.pos)
          depth = camera.view_depth(pix.lens, pc)
      # Depth slots by frame parity: this frame writes one, reads the other.
      dslot = tmp.frame[worldid] % 2
      mv, zexp, status = reproject(geo, tmp, pix, worldid, hit, origin, direction, depth)
      write_motion(tmp, worldid, adr, mv)
      if out_on(out.bits, wp.static(OUT_FLOW_STATUS)):
        if status == wp.static(int(FlowStatus.VALID)) and occluded(tmp, pix, worldid, 1 - dslot, mv, zexp):
          status = wp.static(int(FlowStatus.OCCLUDED))
        u8s(out, out.table.flow_status, 1)[worldid, camera.buffer_index(pix)] = wp.uint8(status)
        # The previous frame's depth of the occlusion test.
        tmp.gz[worldid, dslot, adr] = wp.float16(wp.min(depth, wp.static(HALF_MAX)))

  return write_history
