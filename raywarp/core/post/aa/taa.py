"""Temporal anti-aliasing and upscaling (`aa.mode="taa"`, `aa.scale`): each frame takes one sample
per traced pixel, moved within it (`Temporal.jitter`), and every output pixel averages the samples
that fell on it over the past frames, along the motion vectors.

The traced image may be smaller than the output (`aa.scale < 1`): an output pixel then waits a few
frames for a sample of its own, and a sample counts for the output pixels around it by its distance
(`sample_weight`). At `aa.scale = 1` each sample counts for its pixel alone.

Every world alternates two slots of each buffer (`Temporal.frame[w] % 2`), so a launch's addresses
never change (CUDA graphs) and `Temporal.reset_history[w]` restarts one world alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, final

import warp as wp

if TYPE_CHECKING:
  from shape_extensions import Int, IntVar

  from raywarp._base.dims import AnyDeviceArray

from raywarp.core.kernels.abi.output_layout import (
  OUT_DEPTH,
  OUT_DEPTH_RADIAL,
  OUT_MISS_FAR,
)
from raywarp.core.kernels.abi.structs import (
  WANT_RGB,
  Lens,
  OutputArrays,
  f16s,
  f32s,
  skipped,
)
from raywarp.core.kernels.abi.tables import exposure_at
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.post.display.helpers import camera_launches, unit_camera
from raywarp.core.post.display.helpers import read_hdr as _read_hdr
from raywarp.core.post.display.helpers import unit_world as _unit_world
from raywarp.core.post.exposure.source import pack_rgb9e5_sqrt, unpack_rgb9e5_sqrt
from raywarp.core.post.grading import color
from raywarp.core.post.temporal.left import SLIDING, frame_mark, mark_left
from raywarp.core.post.temporal.state import Temporal, colors_restart, read_motion
from raywarp.core.trace.rays import camera

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})

# Samples averaged at most: about two jitter cycles at rest; few in motion, where each frame
# resamples the last one and blurs it a little more (a robot's thin legs faded into the ground).
# Between the two, those of `_TRAVEL`: a resampled detail of a pixel or two moves too slowly, and
# falls behind by more than a third of the way. Less than `_TRAVEL` is sharper but flickers: at 0.4
# six times as many pixels of a room jump as with 31 samples (0.07 pixels a frame).
_REST_SAMPLES: Final = 31.0
_MOVING_SAMPLES: Final = 4.0
_MOVING: Final = 0.1  # output pixels per frame
_TRAVEL: Final = 0.6  # output pixels
_CREEPS: Final = 0.005  # less: at rest
# A pixel's surroundings (`nearby`): samples up to 1.5 output pixels away count in full (the 3x3
# pixels at `aa.scale = 1`), those from `_NEAR_END` on not at all. Its nearest and farthest surface
# are looked for among samples that count at least half.
_NEAR_FULL: Final = 1.5
_NEAR_END: Final = 3.0
_NEAR_MIN: Final = 0.5
# Share of the 3x3 neighborhood's standard deviation in the half size of the clipping box, at rest
# and in motion. A moving pixel has little deviation over time to add, and at an edge the box must
# hold both sides: a smaller one cuts the past in some frames only, which leaves notches.
_SPACE_SIGMA: Final = 0.75
_MOVING_SIGMA: Final = 1.25
# The clipping box is at least this large: the rounding of the packed history, in log luminance.
_ROUNDING: Final = 1.0 / 256.0
# Weight of the newest frame in a pixel's deviation over time (one jitter cycle).
_TIME_ALPHA: Final = 1.0 / 16.0
# A pixel at rest that differs from its past by more than this many deviations has new light: what a
# jittered sample hits once in a cycle stays within 7.
_NEW_LIGHT: Final = 12.0
# An average with less of the past in it than this is new: it takes this frame's sample only within
# so many deviations of the samples around it, for one sample says little about its pixel.
_NEW_SAMPLES: Final = 0.5
_LONE_SIGMA: Final = 1.0
# Depth of a pixel without a surface: behind everything.
BACKGROUND: Final = 1.0e30
# `Taa.record`: the samples, and above them the square root of the deviation, which keeps small
# deviations exact enough to compare with. A full-size trace adds whole samples: 5 bits, and 11 for
# the deviation (up to 4). A smaller one adds parts of a sample: quarters in 7 bits, and 9 bits for
# the deviation (up to 2).
_WHOLE_BITS: Final = 5
_PART_BITS: Final = 7


@wp.func
def read_depth(
  # In:
  out: OutputArrays,
  w: int,
  adr: int,
) -> float:
  """Reads pixel depth (float32 or float16)."""
  if out_half(out.half, wp.static(OUT_DEPTH)):
    return float(f16s(out, out.table.depth, 1)[w, adr])
  return f32s(out, out.table.depth)[w, adr]


@wp.func(inline=True)
def view_depth(
  # In:
  out: OutputArrays,
  lens: Lens,
  w: int,
  adr: int,
) -> float:
  """The depth at `adr`, the background behind everything (`BACKGROUND`)."""
  z = read_depth(out, w, adr)
  radial = out_on(out.bits, wp.static(OUT_DEPTH_RADIAL))
  miss_far = out_on(out.bits, wp.static(OUT_MISS_FAR))
  miss = camera.is_depth_miss(z, lens, radial, miss_far, out_half(out.half, wp.static(OUT_DEPTH)))
  return wp.where(miss, wp.static(BACKGROUND), z)


@wp.func(inline=True)
def _log1p_over_x(l: float) -> float:
  """Exact `log(1 + l) / l`: zero-transcendental minimax [2/2] rational (`< 1.3e-6` rel error)
  for exposed scene pixels `l <= 1.0`, exact `wp.log(1 + l) / l` for bright HDR `l > 1.0`."""
  if l <= 1.0:
    return (1.0 + l * (0.60025814 + l * 0.01961522)) / (1.0 + l * (1.10023141 + l * 0.23674889))
  return wp.log(1.0 + l) / l


@wp.func(inline=True)
def hdr_compress_clean(
  # In:
  c: wp.vec3,
) -> wp.vec3:
  """Log-luminance HDR compression on already-sanitized non-negative linear HDR `c`."""
  l = wp.max(color.luminance(c), 0.0)
  return c * _log1p_over_x(l)


@wp.func
def _hdr_compress(
  # In:
  c_exp: wp.vec3,
) -> wp.vec3:
  """Log-luminance HDR compression `c * log(1 + Y) / Y`: suppresses fireflies while preserving
  full float32 dynamic range across physical outdoor HDR (>= 1e5 nits) without hard-clipping."""
  return hdr_compress_clean(color.sanitize_hdr(c_exp))


@wp.func
def _hdr_uncompress(
  # In:
  c_tm: wp.vec3,
) -> wp.vec3:
  """Exact inverse of `_hdr_compress`: `c_tm * (exp(Y_tm) - 1) / Y_tm`."""
  c = wp.max(c_tm, wp.vec3(0.0))
  l_tm = wp.min(wp.max(color.luminance(c), 0.0), 40.0)
  if l_tm <= 0.69314718:
    inv_scale = (1.0 + l_tm * (0.11694051 + l_tm * 0.01979384)) / (1.0 + l_tm * (-0.38305666 + l_tm * 0.04462073))
  else:
    inv_scale = (wp.exp(l_tm) - 1.0) / l_tm
  return c * inv_scale


@wp.func
def rgb_to_ycocg(
  # In:
  c: wp.vec3,
) -> wp.vec3:
  """Linear RGB -> YCoCg color space."""
  y = 0.25 * c[0] + 0.5 * c[1] + 0.25 * c[2]
  co = 0.5 * c[0] - 0.5 * c[2]
  cg = -0.25 * c[0] + 0.5 * c[1] - 0.25 * c[2]
  return wp.vec3(y, co, cg)


@wp.func
def ycocg_to_rgb(
  # In:
  ycc: wp.vec3,
) -> wp.vec3:
  """YCoCg -> linear RGB color space."""
  t = ycc[0] - ycc[2]
  return wp.vec3(t + ycc[1], ycc[0] + ycc[2], t - ycc[1])


@wp.func(inline=True)
def _root(
  # In:
  v: wp.vec3,
) -> wp.vec3:
  """The square root of each component."""
  return wp.vec3(wp.sqrt(v[0]), wp.sqrt(v[1]), wp.sqrt(v[2]))


@wp.func(inline=True)
def _limit_white(
  # In:
  c: wp.vec3,
) -> wp.vec3:
  """Exposed color `c`, its luminance above 1 (white) brought below 2."""
  y = color.luminance(c)
  if y <= 1.0:
    return c
  return c * ((2.0 - 1.0 / y) / y)


@wp.func(inline=True)
def _unlimit_white(
  # In:
  c: wp.vec3,
) -> wp.vec3:
  """Exact inverse of `_limit_white`."""
  y = color.luminance(c)
  if y <= 1.0:
    return c
  return c / (wp.max(2.0 - y, 1.0e-6) * y)


@wp.func(inline=True)
def _average(
  # In:
  past: wp.vec3,
  own: wp.vec3,
  even: wp.vec3,
  weights: wp.vec3,
  few: bool,
) -> wp.vec3:
  """The average of three exposed colors, in linear light. With `few` samples in it what is brighter
  than white is limited first: one sample of a sunny window would outweigh all others, and single
  pixels would stick out of the edge of a dark bar before it."""
  total = weights[0] + weights[1] + weights[2]
  if few:
    limited = _limit_white(past) * weights[0] + _limit_white(own) * weights[1] + _limit_white(even) * weights[2]
    return _unlimit_white(limited / total)
  return (past * weights[0] + own * weights[1] + even * weights[2]) / total


@wp.struct
class Images:
  """One camera's traced image and its output image: address of the first pixel, width, height."""

  traced_adr: int
  traced_width: int
  traced_height: int
  adr: int
  width: int
  height: int


@wp.struct
class Nearest:
  """The traced pixel whose sample is nearest to an output pixel's centre, and the distance from
  the centre to the sample [output pixels]."""

  x: int
  y: int
  offset: wp.vec2


@wp.func(inline=True)
def nearest_sample(
  # In:
  im: Images,
  x: int,
  y: int,
  jitter: wp.vec2,
) -> Nearest:
  """The `Nearest` of output pixel `(x, y)`: up to one pixel outside the traced image, whose border
  pixels repeat there."""
  sx = float(im.width) / float(im.traced_width)
  sy = float(im.height) / float(im.traced_height)
  px = (float(x) + 0.5) / sx - jitter[0]
  py = (float(y) + 0.5) / sy - jitter[1]
  s = Nearest()
  s.x = int(wp.floor(px))
  s.y = int(wp.floor(py))
  s.offset = wp.vec2((float(s.x) + 0.5 - px) * sx, (float(s.y) + 0.5 - py) * sy)
  return s


@wp.func(inline=True)
def traced_address(
  # In:
  im: Images,
  x: int,
  y: int,
) -> int:
  """The address of traced pixel `(x, y)`, or of the border pixel nearest to it."""
  return im.traced_adr + wp.clamp(y, 0, im.traced_height - 1) * im.traced_width + wp.clamp(x, 0, im.traced_width - 1)


@wp.func(inline=True)
def sample_weight(
  # In:
  distance: float,
  spacing: float,
) -> float:
  """How much a sample at `distance` counts for an output pixel, along one axis: 1 inside the
  pixel, less outside, 0 where the next sample is inside (samples are `spacing` output pixels
  apart; 1: a sample counts for its own pixel only)."""
  outside = wp.abs(distance) - 0.5
  if outside <= 0.0:
    return 1.0
  if outside >= spacing - 1.0:
    return 0.0
  inside = 1.0 - outside / (spacing - 1.0)
  return inside * inside


@wp.func(inline=True)
def nearby(
  # In:
  distance: float,
) -> float:
  """How much a sample at `distance` belongs to an output pixel's surroundings, along one axis."""
  return wp.clamp((wp.static(_NEAR_END) - wp.abs(distance)) / wp.static(_NEAR_END - _NEAR_FULL), 0.0, 1.0)


@wp.struct
class Neighborhood:
  """The 3x3 traced pixels around an output pixel, colors in compressed YCoCg.

  Fields:
    sum, sum_sq, count: the colors, their squares and the pixels, weighted by `nearby`.
    weighted, weight: the colors and weights of the samples on the output pixel itself.
    smooth, smooth_weight: the same with wider weights: this frame's interpolation.
    near_z, far_z, near, far: depth and address of the nearest and the farthest surface."""

  sum: wp.vec3
  sum_sq: wp.vec3
  count: float
  weighted: wp.vec3
  weight: float
  smooth: wp.vec3
  smooth_weight: float
  near_z: float
  far_z: float
  near: int
  far: int


@wp.func(inline=True)
def neighborhood(
  # In:
  adr: int,
) -> Neighborhood:
  """No pixels yet, around the traced pixel at `adr` (the nearest one where all are background)."""
  n = Neighborhood()
  n.near_z = wp.static(BACKGROUND)
  n.near = adr
  n.far_z = -1.0
  return n


@wp.func(inline=True)
def add_neighbor(
  # In:
  n: Neighborhood,
  color_ycc: wp.vec3,
  z: float,
  adr: int,
  weight: float,
  near: float,
) -> Neighborhood:
  """`n` with the traced pixel at `adr`, at depth `z`."""
  if near >= wp.static(_NEAR_MIN) and z < n.near_z:
    n.near_z = z
    n.near = adr
  if near >= wp.static(_NEAR_MIN) and z > n.far_z:
    n.far_z = z
    n.far = adr
  n.sum += color_ycc * near
  n.sum_sq += wp.cw_mul(color_ycc, color_ycc) * near
  n.count += near
  sharp = weight * weight * weight * weight
  n.weighted += color_ycc * sharp
  n.weight += sharp
  n.smooth += color_ycc * weight
  n.smooth_weight += weight
  return n


@wp.func(inline=True)
def exposed_color(
  # In:
  n: Neighborhood,
  color_ycc: wp.vec3,
  samples: float,
  past_ycc: wp.vec3,
) -> wp.vec3:
  """This frame's `color_ycc` as exposed linear light, for an average that holds `samples` of the
  past. In a new one a speck seen through a hole, or a glint, would be all the pixel shows: there
  the color is moved toward the mean of the samples around the pixel, without its own, until it is
  in their range: a mix of the two, so never a color that neither has. The range reaches to
  `past_ycc`, what the pixel showed before: a thin bright line is unlike all around it, but not
  new."""
  if samples < wp.static(_NEW_SAMPLES):
    own = n.weighted / n.weight
    count = n.count - 1.0
    mean = (n.sum - own) / count
    spread = _root(wp.max((n.sum_sq - wp.cw_mul(own, own)) / count - wp.cw_mul(mean, mean), wp.vec3(0.0)))
    reach = spread * wp.static(_LONE_SIGMA) + wp.vec3(wp.static(_ROUNDING))
    offset = color_ycc - mean
    room = wp.max(reach, wp.cw_mul(wp.sign(offset), past_ycc - mean))
    outside = wp.max(1.0, wp.max(wp.cw_div(wp.abs(offset), room)))
    return _hdr_uncompress(ycocg_to_rgb(mean + offset / outside))
  return _hdr_uncompress(ycocg_to_rgb(color_ycc))


@wp.func(inline=True)
def most_samples(
  # In:
  changes: bool,
  mv: wp.vec2,
) -> float:
  """The longest average of a pixel that moves by `mv`."""
  if changes:
    return wp.static(_MOVING_SAMPLES)
  return wp.static(_TRAVEL) / wp.max(wp.length(mv), wp.static(_TRAVEL / _REST_SAMPLES))


@wp.func(inline=True)
def kept_samples(
  # In:
  samples: float,
  new_light: bool,
  mv: wp.vec2,
) -> float:
  """What an average of `samples` keeps where its pixel moves by `mv`. New light ends the average of
  a pixel at rest. In a creeping image it may as well be the first sample beyond an edge, which
  must not fill the pixel."""
  if not new_light:
    return samples
  creeps = wp.length_sq(mv) > wp.static(_CREEPS * _CREEPS)
  return wp.where(creeps, wp.min(samples, wp.static(_MOVING_SAMPLES)), 0.0)


@wp.struct
class RecordFormat:
  """How `Taa.record` holds a pixel: bits of the samples, steps in a sample, steps in 1 of the
  deviation's root, and what is added to those before they are cut (a pixel without a sample in this
  frame must not lose a step)."""

  bits: int
  sample: float
  root: float
  rounding: float


@wp.func(inline=True)
def record_format(
  # In:
  im: Images,
) -> RecordFormat:
  """The format for a trace of the output's size, or for a smaller one."""
  whole = im.traced_width == im.width and im.traced_height == im.height
  f = RecordFormat()
  f.bits = wp.where(whole, wp.static(_WHOLE_BITS), wp.static(_PART_BITS))
  f.sample = wp.where(whole, 1.0, 4.0)
  f.root = wp.where(whole, 1023.0, 361.0)
  f.rounding = wp.where(whole, 0.0, 0.25)
  return f


@wp.func(inline=True)
def pack_record(
  # In:
  f: RecordFormat,
  samples: float,
  deviation: float,
) -> wp.uint16:
  """A pixel's `Taa.record`. The deviation rounds down, so that it always fades out."""
  steps = wp.min(int(wp.sqrt(deviation) * f.root + f.rounding), (1 << (16 - f.bits)) - 1)
  return wp.uint16(int(samples * f.sample + 0.5) | (steps << f.bits))


@wp.func(inline=True)
def unpack_record(
  # In:
  f: RecordFormat,
  record: wp.uint16,
) -> wp.vec2:
  """The samples and the deviation of `pack_record`."""
  root = float(int(record) >> f.bits) / f.root
  return wp.vec2(float(int(record) & ((1 << f.bits) - 1)) / f.sample, root * root)


@wp.func(inline=True)
def _pack_hdr(
  # In:
  c: wp.vec3,
) -> wp.uint32:
  """Sanitizes and packs linear HDR as `sqrt(c)` in unsigned `RGB9E5` (`uint32`, 4 B/px;
  covers `[3.6e-12, 4.16e9]` nits, halving history VRAM and Catmull-Rom bandwidth vs
  `vec4h`)."""
  return pack_rgb9e5_sqrt(c)


@wp.func(inline=True)
def _unpack_hdr(
  # In:
  h: wp.uint32,
) -> wp.vec3:
  """Decodes `RGB9E5` `sqrt(HDR)` (`uint32`, 4 B/px) history back to linear HDR."""
  return unpack_rgb9e5_sqrt(h)


@wp.func(inline=True)
def _fetch_compressed(
  # In:
  history: wp.array3d[wp.uint32],
  w: int,
  slot: int,
  idx: int,
  exp_s: float,
) -> wp.vec3:
  """Fetches one RGB9E5 sqrt(HDR) history texel into exposure-normalized log-luminance
  compressed space (history was sanitized when packed, skipping redundant sanitization)."""
  return hdr_compress_clean(_unpack_hdr(history[w, slot, idx]) * exp_s)


@wp.func
def _sample_catmull_rom_5tap(
  # In:
  history: wp.array3d[wp.uint32],
  w: int,
  slot: int,
  cam_adr: int,
  width: int,
  height: int,
  p: wp.vec2,
  exp_s: float,
) -> wp.vec3:
  """5-tap Catmull-Rom bicubic history fetch at pixel position `p` (pixel centres at i + 0.5)
  evaluated in exposure-normalized compressed space (`_hdr_compress`) so negative filter lobes
  never ring around bright HDR highlights."""
  sp = p - wp.vec2(0.5, 0.5)
  base_x = wp.floor(sp[0])
  base_y = wp.floor(sp[1])
  fx = sp[0] - base_x
  fy = sp[1] - base_y
  bx = int(base_x)
  by = int(base_y)
  # Exact 1-tap fast path for static / integer-aligned motion (wx1=wy1=1, all other weights=0).
  if wp.abs(fx) < 1.0e-5 and wp.abs(fy) < 1.0e-5:
    ix = wp.clamp(bx, 0, width - 1)
    iy = wp.clamp(by, 0, height - 1)
    return _fetch_compressed(history, w, slot, cam_adr + iy * width + ix, exp_s)
  # 1D Catmull-Rom weights for taps -1, 0, +1, +2.
  wx0 = fx * (-0.5 + fx * (1.0 - 0.5 * fx))
  wx1 = 1.0 + fx * fx * (-2.5 + 1.5 * fx)
  wx2 = fx * (0.5 + fx * (2.0 - 1.5 * fx))
  wx3 = fx * fx * (-0.5 + 0.5 * fx)
  wy0 = fy * (-0.5 + fy * (1.0 - 0.5 * fy))
  wy1 = 1.0 + fy * fy * (-2.5 + 1.5 * fy)
  wy2 = fy * (0.5 + fy * (2.0 - 1.5 * fy))
  wy3 = fy * fy * (-0.5 + 0.5 * fy)
  ix0 = wp.clamp(bx - 1, 0, width - 1)
  ix1 = wp.clamp(bx, 0, width - 1)
  ix2 = wp.clamp(bx + 1, 0, width - 1)
  ix3 = wp.clamp(bx + 2, 0, width - 1)
  row0 = cam_adr + wp.clamp(by - 1, 0, height - 1) * width
  row1 = cam_adr + wp.clamp(by, 0, height - 1) * width
  row2 = cam_adr + wp.clamp(by + 1, 0, height - 1) * width
  row3 = cam_adr + wp.clamp(by + 2, 0, height - 1) * width
  t11 = _fetch_compressed(history, w, slot, row1 + ix1, exp_s)
  t12 = _fetch_compressed(history, w, slot, row1 + ix2, exp_s)
  t21 = _fetch_compressed(history, w, slot, row2 + ix1, exp_s)
  t22 = _fetch_compressed(history, w, slot, row2 + ix2, exp_s)
  s0 = (
    _fetch_compressed(history, w, slot, row0 + ix1, exp_s) * wx1 + _fetch_compressed(history, w, slot, row0 + ix2, exp_s) * wx2
  )
  s1 = (
    _fetch_compressed(history, w, slot, row1 + ix0, exp_s) * wx0
    + t11 * wx1
    + t12 * wx2
    + _fetch_compressed(history, w, slot, row1 + ix3, exp_s) * wx3
  )
  s2 = (
    _fetch_compressed(history, w, slot, row2 + ix0, exp_s) * wx0
    + t21 * wx1
    + t22 * wx2
    + _fetch_compressed(history, w, slot, row2 + ix3, exp_s) * wx3
  )
  s3 = (
    _fetch_compressed(history, w, slot, row3 + ix1, exp_s) * wx1 + _fetch_compressed(history, w, slot, row3 + ix2, exp_s) * wx2
  )
  acc = s0 * wy0 + s1 * wy1 + s2 * wy2 + s3 * wy3
  w_sum = (wx1 + wx2) * (wy0 + wy3) + (wx0 + wx1 + wx2 + wx3) * (wy1 + wy2)
  lo = wp.min(wp.min(t11, t12), wp.min(t21, t22))
  hi = wp.max(wp.max(t11, t12), wp.max(t21, t22))
  return wp.min(wp.max(acc / wp.max(w_sum, 1.0e-6), lo), hi)


@wp.kernel
def _taa_reset(
  # In:
  mask: wp.array1d[bool],
  # Out:
  history: wp.array3d[wp.uint32],
  record: wp.array3d[wp.uint16],
  left: wp.array3d[wp.uint8],
):
  """Zeroes the buffers of masked worlds (empty mask: all). `left` has fewer pixels."""
  w, i = wp.tid()
  if mask.shape[0] == 0 or mask[w]:
    history[w, 0, i] = wp.uint32(0)
    history[w, 1, i] = wp.uint32(0)
    record[w, 0, i] = wp.uint16(0)
    record[w, 1, i] = wp.uint16(0)
    if i < left.shape[2]:
      left[w, 0, i] = wp.uint8(0)
      left[w, 1, i] = wp.uint8(0)


@wp.func(inline=True)
def restart(
  # In:
  w: int,
  slot: int,
  adr: int,
  hdr: wp.vec3,
  f: RecordFormat,
  samples: float,
  # Out:
  history: wp.array3d[wp.uint32],
  record: wp.array3d[wp.uint16],
) -> wp.vec3:
  """Starts pixel `adr`'s average at this frame's color `hdr`, and returns it."""
  history[w, slot, adr] = _pack_hdr(hdr)
  record[w, slot, adr] = pack_record(f, samples, 0.0)
  return hdr


@wp.struct
class View:
  """What one launch row resolves: a world (-1: nothing), its camera, the camera's images and its
  exposure for comparing colors (`exp_s`) and for the display (`disp_exp`)."""

  world: int
  cam: int
  images: Images
  exp_s: float
  disp_exp: float


@wp.func(inline=True)
def view_of(
  # In:
  row: int,
  cam: int,
  traced: OutputArrays,
  exposure: wp.array1d[float],
  auto_scale: wp.array2d[float],
  lens: wp.array1d[Lens],
  shown_lens: wp.array1d[Lens],
  traced_size: wp.vec2i,
  size: wp.vec2i,
  worlds: wp.array1d[int],
) -> View:
  """The `View` of launch row `row` (`cam < 0`: all `-cam` cameras, of one size, at once)."""
  v = View()
  unit, camera = unit_camera(row, cam)
  v.cam = camera
  v.world = _unit_world(worlds, unit)
  if v.world < 0 or skipped(traced, v.world) or (lens[v.cam].wants & wp.static(WANT_RGB)) == 0:
    v.world = -1
    return v
  im = Images()
  im.traced_adr = lens[v.cam].adr
  im.traced_width = traced_size[0]
  im.traced_height = traced_size[1]
  im.adr = shown_lens[v.cam].adr
  im.width = size[0]
  im.height = size[1]
  v.images = im
  a_scale = auto_scale[v.world % auto_scale.shape[0], v.cam % auto_scale.shape[1]]
  manual_exp = exposure_at(exposure, v.world) * lens[v.cam].exposure
  v.disp_exp = manual_exp * a_scale
  v.exp_s = wp.max(manual_exp * wp.where(a_scale > 0.0, a_scale, 1.0), 1.0e-12)
  return v


@wp.func(inline=True)
def recorded(
  # In:
  tmp: Temporal,
  v: View,
  record: wp.array3d[wp.uint16],
  slot: int,
  p: wp.vec2,
) -> wp.vec2:
  """The samples and the deviation of the output pixel at image position `p`, in `slot` of `record`;
  zeros where nothing is known: outside the image and after a restart."""
  im = v.images
  if colors_restart(tmp, v.world, v.cam):
    return wp.vec2(0.0)
  if p[0] < 0.0 or p[1] < 0.0 or p[0] >= float(im.width) or p[1] >= float(im.height):
    return wp.vec2(0.0)
  return unpack_record(record_format(im), record[v.world, slot, im.adr + int(p[1]) * im.width + int(p[0])])


@wp.func(inline=True)
def resolve_from_neighborhood(
  # In:
  tmp: Temporal,
  v: View,
  x: int,
  y: int,
  s: Nearest,
  n: Neighborhood,
  # In / Out:
  history: wp.array3d[wp.uint32],
  record: wp.array3d[wp.uint16],
  left: wp.array3d[wp.uint8],
) -> wp.vec3:
  """Averages output pixel `(x, y)` over its past frames; writes `history` and `record`, returns
  the exposed linear HDR.

  The past average is clipped to a box around the mean of this frame's 3x3 traced pixels. The box
  adds their deviation and the pixel's own deviation over time. The second keeps what is thinner
  than a pixel: most jittered samples miss a wire, so this frame's 3x3 pixels often do not contain
  it. A past average outside the box is a real change, and the farther outside, the fewer samples
  stay in the average. Where a shadow's edge passes, the 3x3 pixels hold both the old and the new
  light and the box does not tell them apart: there a jump far beyond the pixel's own deviation
  restarts the average. The first sample of a new average, when unlike all those around it, is
  brought near them (`exposed_color`). Colors are compared in log luminance and averaged in linear
  light, as in an image of many samples per pixel."""
  w, im, exp_s = v.world, v.images, v.exp_s
  frame = tmp.frame[w]
  cur_slot = frame % 2
  prev_slot = 1 - cur_slot
  adr = im.adr + y * im.width + x
  cur_ycc = n.weighted / n.weight
  # The nearest surface's motion: an edge moves with the object in front.
  traced_mv = read_motion(tmp, w, n.near)
  scale = wp.vec2(float(im.width) / float(im.traced_width), float(im.height) / float(im.traced_height))
  mv = wp.cw_mul(traced_mv, scale)
  p_prev = wp.vec2(float(x) + 0.5, float(y) + 0.5) + mv
  f = record_format(im)
  past = recorded(tmp, v, record, prev_slot, p_prev)
  samples = past[0]
  deviation = past[1]
  if samples == 0.0:
    even = exposed_color(n, n.smooth / n.smooth_weight, samples, (n.sum - cur_ycc) / (n.count - 1.0)) / exp_s
    return restart(w, cur_slot, adr, even, f, 1.0 / scale[0], history, record) * v.disp_exp
  # Where surfaces slide over each other, or did in the last frame, past frames saw another
  # surface: no deviation.
  slides = wp.length_sq(wp.cw_mul(traced_mv - read_motion(tmp, w, n.far), scale)) > wp.static(SLIDING * SLIDING)
  if slides:
    mark_left(w, frame, im.traced_adr, im.traced_width, im.traced_height, wp.cw_div(p_prev, scale), left)
  changes = left[w, prev_slot, traced_address(im, s.x, s.y)] == frame_mark(frame - 1)
  slides = slides or changes
  if slides:
    deviation = 0.0
  mean = n.sum / n.count
  spread = _root(wp.max(n.sum_sq / n.count - wp.cw_mul(mean, mean), wp.vec3(0.0)))
  if samples <= 1.0 and not slides:
    deviation = wp.max(deviation, spread[0])  # no past yet: as over space
  moves = wp.length_sq(mv) > wp.static(_MOVING * _MOVING)
  sigma = wp.where(moves, wp.static(_MOVING_SIGMA), wp.static(_SPACE_SIGMA))
  # The edge of a moving shadow raises the deviation. While the pixel moves it widens the box only
  # as far as the surroundings vary now, or the shadow drags copies of its edge behind it.
  size = spread * sigma + wp.vec3(wp.where(moves, wp.min(deviation, spread[0]), deviation) + wp.static(_ROUNDING))
  past_ycc = rgb_to_ycocg(_sample_catmull_rom_5tap(history, w, prev_slot, im.adr, im.width, im.height, p_prev, exp_s))
  change = cur_ycc[0] - past_ycc[0]
  offset = past_ycc - mean
  outside = wp.max(1.0, wp.max(wp.abs(wp.cw_div(offset, size))))
  changes = changes or moves
  most = most_samples(changes, mv)
  # What this frame adds. Settled: the samples on the pixel itself. Else its interpolation, on
  # every pixel alike: a pattern of pixels with and without a sample of their own would show. It
  # counts for less than a sample, the farther the samples are apart.
  here = wp.min(n.weight, 1.0)
  new_light = wp.abs(change) > wp.static(_NEW_LIGHT) * (deviation + wp.static(_ROUNDING))
  new_light = new_light and here >= 0.5 and not changes and samples > wp.static(_MOVING_SAMPLES)
  # The first jump of a long steady pixel is not its own flicker: its deviation stays as it was, and
  # the pixels around it, likely on the same edge, forget in the next frame.
  first_jump = new_light and samples > wp.static(_REST_SAMPLES - 1.0)
  if first_jump:
    mark_left(w, frame, im.traced_adr, im.traced_width, im.traced_height, wp.cw_div(p_prev, scale), left)
  # Cut to the record's steps: less than a step of the past is nothing.
  samples = kept_samples(wp.floor(samples / (outside * outside) * f.sample) / f.sample, new_light, mv)
  cur = exposed_color(n, cur_ycc, samples, past_ycc)
  even = exposed_color(n, n.smooth / n.smooth_weight, samples, past_ycc)
  settled = wp.where(changes, 0.0, wp.min(samples / wp.static(_MOVING_SAMPLES), 1.0))
  own = settled * here
  between = (1.0 - settled) / scale[0]
  weight = own + between
  samples = wp.min(samples, most - weight)
  rest = wp.max(1.0 - samples - weight, 0.0)  # less than one sample in all
  before = _hdr_uncompress(ycocg_to_rgb(mean + offset / outside))
  resolved = _average(before, cur, even, wp.vec3(samples, own, between + rest), changes)
  samples += weight
  history[w, cur_slot, adr] = _pack_hdr(resolved / exp_s)
  if not slides and not first_jump:
    # From the average before it was clipped: ribs finer than a pixel are all dark in some frames,
    # and an average pulled to dark would hide that they flicker.
    alpha = wp.static(_TIME_ALPHA) * here
    deviation = wp.sqrt((1.0 - alpha) * (deviation * deviation + alpha * change * change))
  record[w, cur_slot, adr] = pack_record(f, samples, deviation)
  return resolved / exp_s * v.disp_exp


@wp.func(inline=True)
def resolve_pixel(
  # In:
  traced: OutputArrays,
  tmp: Temporal,
  lens: Lens,
  v: View,
  i: int,
  # In / Out:
  history: wp.array3d[wp.uint32],
  record: wp.array3d[wp.uint16],
  left: wp.array3d[wp.uint8],
) -> wp.vec3:
  """`resolve_from_neighborhood` of output pixel `i` of view `v`, read from the traced image."""
  w, im = v.world, v.images
  y = i // im.width
  x = i - y * im.width
  s = nearest_sample(im, x, y, tmp.jitter[w])
  sx = float(im.width) / float(im.traced_width)
  sy = float(im.height) / float(im.traced_height)
  n = neighborhood(traced_address(im, s.x, s.y))
  for dy in range(-1, 2):
    wy = sample_weight(s.offset[1] + float(dy) * sy, sy)
    ny = nearby(s.offset[1] + float(dy) * sy)
    for dx in range(-1, 2):
      nadr = traced_address(im, s.x + dx, s.y + dy)
      z = view_depth(traced, lens, w, nadr)
      ycc = rgb_to_ycocg(_hdr_compress(_read_hdr(traced, w, nadr) * v.exp_s))
      n = add_neighbor(
        n, ycc, z, nadr, wy * sample_weight(s.offset[0] + float(dx) * sx, sx), ny * nearby(s.offset[0] + float(dx) * sx)
      )
  return resolve_from_neighborhood(tmp, v, x, y, s, n, history, record, left)


@wp.kernel
def taa_resolve(
  # In:
  traced: OutputArrays,
  tmp: Temporal,
  exposure: wp.array1d[float],
  auto_scale: wp.array2d[float],
  lens: wp.array1d[Lens],
  shown_lens: wp.array1d[Lens],
  cam: int,
  traced_size: wp.vec2i,
  size: wp.vec2i,
  worlds: wp.array1d[int],
  # In / Out:
  history: wp.array3d[wp.uint32],
  record: wp.array3d[wp.uint16],
  left: wp.array3d[wp.uint8],
):
  """TAA of the "hdr" image of `traced` into `history`, slot `frame % 2` (`cam`: see `view_of`)."""
  row, i = wp.tid()
  v = view_of(row, cam, traced, exposure, auto_scale, lens, shown_lens, traced_size, size, worlds)
  if v.world >= 0:
    resolve_pixel(traced, tmp, lens[v.cam], v, i, history, record, left)


@wp.kernel
def taa_write_back(
  # In:
  tmp: Temporal,
  history: wp.array3d[wp.uint32],
  lens: wp.array1d[Lens],
  cam: int,
  worlds: wp.array1d[int],
  out: OutputArrays,
  # Out:
  hdr: wp.array2d[wp.vec3],
  hdr16: wp.array2d[wp.vec3h],
):
  """Copies `history`, slot `frame % 2`, into the "hdr" output of `out`: `hdr`, or as float16
  `hdr16`, the other one empty (`cam < 0`: see `view_of`)."""
  row, i = wp.tid()
  unit, c = unit_camera(row, cam)
  w = _unit_world(worlds, unit)
  if w < 0 or skipped(out, w) or (lens[c].wants & wp.static(WANT_RGB)) == 0:
    return
  adr = lens[c].adr + i
  average = _unpack_hdr(history[w, tmp.frame[w] % 2, adr])
  if hdr.shape[0] > 0:
    hdr[w, adr] = average
  else:
    hdr16[w, adr] = wp.vec3h(wp.min(average, wp.vec3(wp.static(65504.0))))


@final
class Taa[NWorld: IntVar]:
  """The buffers and launches of `aa.mode="taa"`.

  Attributes:
    traced_sizes, sizes: (width, height) of each camera's traced image and of its output.
    history: the average color of each output pixel, scene-linear, as RGB9E5 of its square root.
    record: samples in that average and the pixel's deviation over time (`pack_record`).
    left: where a moving object's edge was in the last traced frame (`temporal/left.py`).
  """

  history: wp.array[wp.uint32, [NWorld, 2, int]]
  record: wp.array[wp.uint16, [NWorld, 2, int]]
  left: wp.array[wp.uint8, [NWorld, 2, int]]

  def __init__(
    self, device: wp.Device, nworld: Int[NWorld], traced_sizes: list[tuple[int, int]], sizes: list[tuple[int, int]]
  ) -> None:
    """Allocates the buffers for the cameras of these sizes (width, height)."""
    self.device, self.nworld = device, nworld
    self.traced_sizes, self.sizes = list(traced_sizes), list(sizes)
    self.npix = sum(w * h for w, h in sizes)
    self.history = wp.zeros((nworld, 2, self.npix), dtype=wp.uint32, device=device)
    self.record = wp.zeros((nworld, 2, self.npix), dtype=wp.uint16, device=device)
    self.left = wp.zeros((nworld, 2, sum(w * h for w, h in traced_sizes)), dtype=wp.uint8, device=device)
    self._no_mask = wp.zeros(0, dtype=bool, device=device)
    self._no_worlds: wp.array[int, [int]] = wp.zeros(0, dtype=int, device=device)
    self._no_hdr: wp.array[wp.vec3, [int, int]] = wp.zeros((0, 0), dtype=wp.vec3, device=device)
    self._no_hdr16: wp.array[wp.vec3h, [int, int]] = wp.zeros((0, 0), dtype=wp.vec3h, device=device)
    self._ones = wp.ones((1, 1), dtype=float, device=device)

  def reset(self, worlds: wp.array[bool, [NWorld]] | wp.array[bool, [int]] | None) -> None:
    """Drops the past of the masked worlds (None: all)."""
    mask = self._no_mask if worlds is None else worlds
    wp.launch(
      _taa_reset,
      dim=(self.nworld, self.npix),
      inputs=[mask],
      outputs=[self.history, self.record, self.left],
      device=self.device,
    )

  def run(
    self,
    traced: OutputArrays,
    tmp: Temporal,
    exposure: wp.array[float, [int]],
    lens: wp.array[Lens, [int]],
    shown_lens: wp.array[Lens, [int]],
    auto_scale: wp.array[float, [int, int]] | None = None,
    worlds: wp.array[int, [int]] | None = None,
  ) -> None:
    """Averages the "hdr" image of `traced` (cameras `lens`) over time, at the size of the outputs
    (cameras `shown_lens`), into `history`."""
    scale = self._ones if auto_scale is None else auto_scale
    w_arr = self._no_worlds if worlds is None else worlds
    nunit = w_arr.shape[0] or self.nworld
    for cam, first, rows in camera_launches(self.sizes):
      size = wp.vec2i(*self.sizes[first])
      traced_size = wp.vec2i(*self.traced_sizes[first])
      wp.launch(
        taa_resolve,
        dim=(nunit * rows, size[0] * size[1]),
        inputs=[traced, tmp, exposure, scale, lens, shown_lens, cam, traced_size, size, w_arr],
        outputs=[self.history, self.record, self.left],
        device=self.device,
      )

  def write_hdr(
    self,
    out: OutputArrays,
    hdr: AnyDeviceArray,
    tmp: Temporal,
    lens: wp.array[Lens, [int]],
    worlds: wp.array[int, [int]],
  ) -> None:
    """Copies the frame's average into `hdr`, the "hdr" buffer of `out` (cameras `lens`)."""
    half = wp.types.types_equal(hdr.dtype, wp.vec3h)
    buffers = [self._no_hdr, hdr] if half else [hdr, self._no_hdr16]
    nunit = worlds.shape[0] or self.nworld
    for cam, first, rows in camera_launches(self.sizes):
      width, height = self.sizes[first]
      wp.launch(
        taa_write_back,
        dim=(nunit * rows, width * height),
        inputs=[tmp, self.history, lens, cam, worlds, out],
        outputs=buffers,
        device=self.device,
      )
