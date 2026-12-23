"""Which pixels temporal anti-aliasing should forget (`Taa.left`): where the edge of a moving
object was, and where a mirror or glass showed an object that moved.

The motion vectors are the first surface's: a mirror at rest has none, whatever it reflects. So the
kernels that shade what a mirror reflects or what lies behind glass mark it (`make_mark_image`).
TAA reads the marks one frame later (`aa/taa.py`): a slot of the frame before is complete, and
reading this frame's would depend on the order of the threads.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import warp as wp

from raywarp.core.kernels.abi.rays import GeometryFields, frame_inverse
from raywarp.core.kernels.abi.structs import CameraFields, OutputRich
from raywarp.core.kernels.generic import device_generic, specialize

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})

# Two pictures slide over each other where their motions differ by this many output pixels a frame.
SLIDING: Final = 0.25


@wp.func
def frame_mark(frame: int) -> wp.uint8:
  """What a pixel holds that frame `frame` marked (0: never marked). The number makes clearing the
  marks unnecessary: only those of the frame before count."""
  return wp.uint8((frame + 255) % 255 + 1)


@wp.func
def mark_left(
  # In:
  w: int,
  frame: int,
  c_adr: int,
  width: int,
  height: int,
  p: wp.vec2,
  # Out:
  left: wp.array3d[wp.uint8],
):
  """Marks, in frame `frame`, the 3x3 traced pixels around `p`: what they showed moved away."""
  for dy in range(-1, 2):
    row = c_adr + wp.clamp(int(p[1]) + dy, 0, height - 1) * width
    for dx in range(-1, 2):
      left[w, frame % 2, row + wp.clamp(int(p[0]) + dx, 0, width - 1)] = frame_mark(frame)


@specialize
def make_mark_image(pose: Callable[..., tuple[wp.vec3, wp.mat33]], column: Callable[..., int]):
  """mark_image(geo, cams, out, worldid, camid, adr, instance, point, normal, footprint): marks
  pixel `adr`, which shows the point `point` of `instance` in a mirror of normal `normal` or
  through glass (normal 0), if the point moved since the last frame.

  Marked are the pixels around it and around where the image was: a mirror mirrors the
  displacement, and a pixel is `footprint` wide there. `pose`, `column`: an instance's
  pose and its column in the pose tables (negative: a shared instance, which never moves)."""

  @wp.func
  @device_generic
  def mark_image[G: GeometryFields, C: CameraFields, O: OutputRich](
    # In:
    geo: G,
    cams: C,
    out: O,
    worldid: int,
    camid: int,
    adr: int,
    instance: int,
    point: wp.vec3,
    normal: wp.vec3,
    footprint: float,
  ):
    if out.table.left == wp.uint64(0) or instance < 0:
      return
    col = column(geo, instance)
    if col < 0:
      return
    poses = geo.instance_pos.shape
    before_pos = wp.array(ptr=out.table.before_pos, dtype=wp.vec3, shape=(poses[0], poses[1]))[worldid % poses[0], col]
    before_rot = wp.array(ptr=out.table.before_rot, dtype=wp.mat33, shape=(poses[0], poses[1]))[worldid % poses[0], col]
    pos, rot = pose(geo, worldid, instance)
    if before_pos == pos and before_rot == rot:
      return
    moved = before_rot @ (frame_inverse(rot) @ (point - pos)) + before_pos - point
    moved = moved - normal * (2.0 * wp.dot(moved, normal))
    moved = wp.transpose(cams.camera_rot[worldid % cams.camera_rot.shape[0], camid]) @ moved
    shift = wp.vec2(moved[0], -moved[1]) / wp.max(footprint, 1.0e-9)
    if wp.length_sq(shift) <= wp.static(SLIDING * SLIDING):
      return
    size = cams.camera_res[camid]
    c_adr = cams.lens[camid].adr
    y = (adr - c_adr) // size[0]
    here = wp.vec2(float(adr - c_adr - y * size[0]) + 0.5, float(y) + 0.5)
    left = wp.array(ptr=out.table.left, dtype=wp.uint8, shape=(out.rows, 2, out.row))
    frame = wp.array(ptr=out.table.frame, dtype=int, shape=(out.rows,))[worldid]
    mark_left(worldid, frame, c_adr, size[0], size[1], here, left)
    there = here + shift * cams.lens[camid].footprint
    if there[0] >= 0.0 and there[1] >= 0.0 and there[0] < float(size[0]) and there[1] < float(size[1]):
      mark_left(worldid, frame, c_adr, size[0], size[1], there, left)

  return mark_image


@specialize
def make_mark_mirrored(pose: Callable[..., tuple[wp.vec3, wp.mat33]], column: Callable[..., int]):
  """mark_mirrored(geo, cams, out, worldid, camid, adr, instance, point, origin, direction, cone,
  dist): `mark_image` of what a reflection ray hits, `dist` along `direction` from the mirror at
  `origin`, where a pixel is `cone` wide."""
  mark_image = make_mark_image(pose, column)

  @wp.func
  @device_generic
  def mark_mirrored[G: GeometryFields, C: CameraFields, O: OutputRich](
    # In:
    geo: G,
    cams: C,
    out: O,
    worldid: int,
    camid: int,
    adr: int,
    instance: int,
    point: wp.vec3,
    origin: wp.vec3,
    direction: wp.vec3,
    cone: float,
    dist: float,
  ):
    if out.table.left == wp.uint64(0):
      return
    seen = origin - cams.camera_pos[worldid % cams.camera_pos.shape[0], camid]
    to_mirror = wp.max(wp.length(seen), 1.0e-6)
    # The normal that turns the camera's ray into the reflection ray; the image lies `dist` behind.
    normal = wp.normalize(direction - seen / to_mirror)
    mark_image(geo, cams, out, worldid, camid, adr, instance, point, normal, cone * (1.0 + dist / to_mirror))

  return mark_mirrored
