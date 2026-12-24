"""The deferred display pass (`RenderSettings.deferred_display`): the frame's scene-linear HDR
image through automatic exposure, chromatic aberration and the grading into the display outputs,
after the render.

Off (the default) nothing here is allocated or launched. On, the render also writes the "hdr"
output (`RenderSettings.written_outputs`); per frame:

1. automatic exposure (`exposure.AutoExposure`): metering + solve, one launch per camera + one;
2. with the contact AO on, its darkening of the ambient light under moving objects, in the image
   itself (`contact.darken`; the fused TAA display darkens what it reads instead);
3. per camera, `deferred_display` (on the CPU in bands of pixels over the cores): each pixel's
   exposed color (per-channel positions where the world's chromatic aberration strength is not 0:
   a run-time branch) times its view's exposure scale, through `transform.make_display`, written by
   `display.write_display` in the output word's layout (the coverage alpha kept).

The launches cover the frame's launch units (`Source.worlds`: every world, or the entries of
`Renderer.render(active=...)`'s list, holes returning at once): the worlds not listed launch
nothing and keep their outputs and exposure state. Every launch has a fixed shape (CUDA-graph
capturable), and nothing is read back to the host.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Final, cast, final

import warp as wp

from raywarp.core.kernels.abi.output_layout import (
  OUT_ALPHA,
  OUT_HDR_SQRT,
  BufferKind,
  OutputLayout,
)
from raywarp.core.kernels.abi.structs import WANT_RGB, EnvironmentArrays, Lens, OutputArrays, skipped, u32s
from raywarp.core.kernels.abi.tables import batched, batched1d, table_row
from raywarp.core.kernels.abi.toggles import out_on
from raywarp.core.kernels.display import write_display
from raywarp.core.pipeline.platform.device import launch_bands
from raywarp.core.post.aa import taa as taa_lib
from raywarp.core.post.display import bloom as bloom_lib
from raywarp.core.post.display import lens
from raywarp.core.post.display.helpers import read_hdr as _read_hdr
from raywarp.core.post.exposure import auto as exposure_lib
from raywarp.core.post.exposure import source as exposure_source
from raywarp.core.post.exposure.source import Source
from raywarp.core.post.grading import color, transform
from raywarp.core.post.grading import lut as lut_lib
from raywarp.core.post.temporal.state import Temporal
from raywarp.core.shade.ao import contact
from raywarp.core.trace.rays.primary import CameraModel

if TYPE_CHECKING:
  from collections.abc import Callable

  from raywarp._base.dims import AnyDeviceArray
  from raywarp.settings import RenderSettings

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True, "max_unroll": 4})

# Fewest pixels per CPU band of a display launch (`device.launch_bands`; one launch on a GPU).
DISPLAY_BAND: Final = 4096


@final
@dataclasses.dataclass(frozen=True, slots=True)
class DeferredHandoff:
  """Scene-referred linear HDR state handed from `Imaging.run` to `Sensor.run`."""

  exposed: wp.array[wp.vec3, [int, int]]
  exposure: wp.array[float, [int]]
  scale: wp.array[float, [int, int]]
  env: EnvironmentArrays
  graded: bool
  lut: lut_lib.Lut3DPass | None = None


@final
@dataclasses.dataclass(frozen=True, slots=True)
class FusedTaa:
  """What `Imaging.run` needs to run the TAA together with the display: the pass, its state over
  time, the traced images and the outputs' cameras."""

  taa: taa_lib.Taa
  temporal: Temporal
  traced: OutputArrays
  shown_lens: wp.array[Lens, [int]]


@wp.func
def _display(
  # Model:
  env: EnvironmentArrays,
  # In:
  worldid: int,
  exposed: wp.vec3,
  graded: int,
) -> wp.vec3:
  """Exposed scene-linear HDR -> display-linear [0, 1], with grading when `graded != 0`."""
  if graded != 0:
    c = transform.grade(batched1d(env.look, worldid), color.sanitize_hdr(exposed))
    return color.display_transform(c, env.params.tone_mapper)
  return color.display_transform(exposed, env.params.tone_mapper)


@wp.func
def _exposed(
  # In:
  src: Source,
  env: EnvironmentArrays,
  scale: wp.array2d[float],
  intrinsics: wp.array2d[wp.vec4],
  world: int,
  cam: int,
  x: int,
  y: int,
  i: int,
  width: int,
  height: int,
) -> wp.vec3:
  """Pixel i's (x, y) exposed color (its chromatic aberration's channel positions around the
  camera's optical principal point)."""
  c = exposure_source.fetch(src, world, cam, i)
  strength = env.look[table_row(world, env.look.shape[0])].aberration
  if strength != 0.0:
    center = lens.principal_point(src.lens[cam], batched(intrinsics, world, cam), width, height)
    ab = lens.channel_positions(x, y, center, strength)
    red = exposure_source.sample(src, world, cam, width, height, wp.vec2(ab[0, 0], ab[0, 1]))
    blue = exposure_source.sample(src, world, cam, width, height, wp.vec2(ab[1, 0], ab[1, 1]))
    c = wp.vec3(red[0], c[1], blue[2])
  return c * scale[world, cam]


@wp.func
def _coverage(
  # In:
  out: OutputArrays,
  world: int,
  adr: int,
) -> float:
  """The alpha the trace wrote at `adr` (1 without an alpha output)."""
  if out_on(out.bits, wp.static(OUT_ALPHA)):
    return color.unpack_rgba(u32s(out, out.table.rgb)[world, adr])[3]
  return 1.0


@wp.func
def _write(
  # In:
  env: EnvironmentArrays,
  lut_table: wp.array2d[wp.vec3],
  lut_indices: wp.array1d[int],
  lut_params: wp.array1d[lut_lib.Lut3DParams],
  world: int,
  cam_adr: int,
  i: int,
  width: int,
  height: int,
  c: wp.vec3,
  graded: int,
  alpha: float,
  # Out:
  out: OutputArrays,
  exposed_out: wp.array2d[wp.vec3],
):
  """Writes pixel i's scene-linear exposed HDR `c` (when `exposed_out` is allocated for the sensor
  pass) and its displayed color (with optional fused 3D LUT) and `alpha` in the output word's
  layout."""
  adr = cam_adr + i
  if exposed_out.shape[0] > 0:
    exposed_out[world, adr] = c
  shown = _display(env, world, c, graded)
  shown = lut_lib.apply_fused_display_lut(lut_table, lut_indices, lut_params, world, c, shown)
  write_display(out, world, adr, cam_adr, width * height, shown, alpha)


_DISPLAY_OPTS: Final = {"enable_backward": False, "default_grid_stride": False, "fast_math": True, "max_unroll": 4}


@wp.kernel(module="unique", enable_backward=False, module_options=_DISPLAY_OPTS)
def deferred_display(
  # In:
  src: Source,
  env: EnvironmentArrays,
  scale: wp.array2d[float],
  intrinsics: wp.array2d[wp.vec4],
  bloom_mip: wp.array3d[wp.vec4h],
  bloom_scale: float,
  lut_table: wp.array2d[wp.vec3],
  lut_indices: wp.array1d[int],
  lut_params: wp.array1d[lut_lib.Lut3DParams],
  graded: int,
  cam: int,
  width: int,
  height: int,
  first: int,
  # Out:
  out: OutputArrays,
  exposed_out: wp.array2d[wp.vec3],
):
  """Pixel `first` + j of camera `cam` of launch unit `unit`'s world (see the module doc;
  `first`: the launch's first pixel, `Imaging.run`'s bands; pass `cam = -ncam` to batch `ncam`
  uniform-resolution cameras over `(nunit * ncam, b - a)`)."""
  row_id, j = wp.tid()
  if cam < 0:
    ncam = -cam
    unit = row_id // ncam
    c_id = row_id - unit * ncam
  else:
    unit = row_id
    c_id = cam
  i = first + j
  world = exposure_source.unit_world(src, unit)
  if world < 0 or skipped(out, world) or (src.lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return
  y = i // width
  x = i - y * width
  c = _exposed(src, env, scale, intrinsics, world, c_id, x, y, i, width, height)
  if bloom_scale > 0.0:
    u = (float(x) + 0.5) * float(bloom_mip.shape[2]) / float(width)
    v = (float(y) + 0.5) * float(bloom_mip.shape[1]) / float(height)
    b_row = world * (-cam) + c_id if cam < 0 else world
    c = c + bloom_lib.sample_bilinear(bloom_mip, b_row, u, v) * bloom_scale
  adr0 = src.lens[c_id].adr
  alpha = _coverage(out, world, adr0 + i)
  _write(env, lut_table, lut_indices, lut_params, world, adr0, i, width, height, c, graded, alpha, out, exposed_out)


_TAA_TILE: Final = contact.TILE  # 16: `contact.run_half_res_vis` marks the occluded ones
_TAA_APRON: Final = 18
_TAA_APRON_N: Final = 324
_TAA_BLOCK_DIM: Final = 256
# The traced pixels in shared memory, and one more element: whether the contact AO darkens the tile.
_TAA_SMEM_N: Final = _TAA_APRON_N + 1


@wp.func_native(
  """
  #ifdef __CUDA_ARCH__
  __syncthreads();
  #endif
  """
)
def _block_sync() -> None:
  """CUDA block barrier for 16x16 shared-memory tile (no-op on CPU)."""
  ...


@wp.func_native("tile.data.ptr[k] = value;")
def _put(
  tile: wp.tile(dtype=float, shape=(_TAA_SMEM_N,), storage="shared"),  # pyrefly: ignore[invalid-annotation]
  k: int,
  value: float,
) -> None:
  """`tile[k] = value` without Warp's wait of the whole block after each write: the lanes write
  different elements, and `_block_sync` waits once when all are written."""
  ...


@wp.func(inline=True)
def _tap_weight(far: float, near: float, code: int, own: bool) -> float:
  """Weight of a tap `far` away in depth (relative; negative: the sky), where the pixel's nearest
  tap is `near` away: a tap much farther than that lies on another surface. Where an object touches
  the ground both are as near: a tap on a moving object (`code`: its whole quad) counts for little
  to a pixel beside it, and one beside it to a pixel on it (`own`)."""
  if far < 0.0:
    return 0.0
  ratio = far / (3.0 * near + 0.01)  # 0.01: the ground's own slope over a pixel
  square = ratio * ratio
  return wp.where(((code & 15) == 15) != own, 0.0625, 1.0) / (1.0 + square * square)


@wp.func
def _at_foot(
  ao_occlusion: wp.array2d[wp.uint16],
  world: int,
  ao_base: int,
  ao_hw: int,
  ao_hh: int,
  hx: int,
  hy: int,
) -> float:
  """The visibility at a pixel on a moving object whose quad `(hx, hy)` has the ground's: the mean
  of the quads around it that lie on the object."""
  total, count = int(0), int(0)
  for dy in range(-1, 2):
    for dx in range(-1, 2):
      x, y = hx + dx, hy + dy
      if x >= 0 and y >= 0 and x < ao_hw and y < ao_hh:
        code = int(ao_occlusion[world, ao_base + y * ao_hw + x])
        if (code & 15) == 15:
          total += code >> 4
          count += 1
  return 1.0 - float(total) / (wp.static(float(contact.LEVELS)) * wp.max(float(count), 1.0))


@wp.func(inline=True)
def _tap_distance(z_tap: float, z_c: float) -> float:
  """How far in depth a tap lies from the pixel, relative to its depth (-1: the sky)."""
  return wp.where(z_tap >= wp.static(taa_lib.BACKGROUND), -1.0, wp.abs(z_tap - z_c) / wp.max(z_c, 1.0e-3))


@wp.func(inline=True)
def _upsample_ao_taps(
  ao_occlusion: wp.array2d[wp.uint16],
  world: int,
  ao_base: int,
  ao_hw: int,
  ao_hh: int,
  hx0: int,
  hy0: int,
  hx1: int,
  hy1: int,
  pixel: int,
  zc: float,
  z00: float,
  z10: float,
  z01: float,
  z11: float,
) -> float:
  """The visibility at a pixel: depth-aware 2x2 upsample of the half-resolution occlusions between
  `(hx0, hy0)` and `(hx1, hy1)`, with the depths there: on an even row or column the two are one,
  so that all pixels of a tile take the same path. `pixel`: which
  of the quad at `(hx0, hy0)`."""
  if zc >= wp.static(taa_lib.BACKGROUND):
    return 1.0
  d00 = _tap_distance(z00, zc)
  d10 = _tap_distance(z10, zc)
  d01 = _tap_distance(z01, zc)
  d11 = _tap_distance(z11, zc)
  near = float(1.0)
  near = wp.where(d00 >= 0.0, wp.min(near, d00), near)
  near = wp.where(d10 >= 0.0, wp.min(near, d10), near)
  near = wp.where(d01 >= 0.0, wp.min(near, d01), near)
  near = wp.where(d11 >= 0.0, wp.min(near, d11), near)
  r0 = ao_base + hy0 * ao_hw
  r1 = ao_base + hy1 * ao_hw
  c00, c10 = int(ao_occlusion[world, r0 + hx0]), int(ao_occlusion[world, r0 + hx1])
  c01, c11 = int(ao_occlusion[world, r1 + hx0]), int(ao_occlusion[world, r1 + hx1])
  on = c00 & 15
  if on != 0 and on != 15:
    if ((on >> pixel) & 1) != 0:
      return _at_foot(ao_occlusion, world, ao_base, ao_hw, ao_hh, hx0, hy0)
    if pixel == contact.lit_pixel(on):
      return 1.0 - float(c00 >> 4) * wp.static(1.0 / contact.LEVELS)
  own = on == 15
  w00 = _tap_weight(d00, near, c00, own)
  w10 = _tap_weight(d10, near, c10, own)
  w01 = _tap_weight(d01, near, c01, own)
  w11 = _tap_weight(d11, near, c11, own)
  ws = w00 + w10 + w01 + w11
  if ws <= 0.0:
    return 1.0
  upper = float(c00 >> 4) * w00 + float(c10 >> 4) * w10
  lower = float(c01 >> 4) * w01 + float(c11 >> 4) * w11
  return 1.0 - (upper + lower) / (wp.static(float(contact.LEVELS)) * ws)


@wp.func
def _tiles(size: int) -> int:
  """The display's tiles along an image side of `size` pixels."""
  return (size + wp.static(_TAA_TILE - 1)) // wp.static(_TAA_TILE)


@wp.func(inline=True)
def _finish_pixel(
  # In:
  traced: OutputArrays,
  env: EnvironmentArrays,
  bloom_mip: wp.array3d[wp.vec4h],
  bloom_scale: float,
  lut_table: wp.array2d[wp.vec3],
  lut_indices: wp.array1d[int],
  lut_params: wp.array1d[lut_lib.Lut3DParams],
  graded: int,
  v: taa_lib.View,
  bloom_row: int,
  x: int,
  y: int,
  sample: taa_lib.Nearest,
  c: wp.vec3,
  # Out:
  out: OutputArrays,
  exposed_out: wp.array2d[wp.vec3],
):
  """Adds the bloom to output pixel `(x, y)`'s exposed color `c` and writes it to the display, with
  the coverage of its nearest `sample`."""
  im = v.images
  if bloom_scale > 0.0:
    px = (float(x) + 0.5) * float(bloom_mip.shape[2]) / float(im.width)
    py = (float(y) + 0.5) * float(bloom_mip.shape[1]) / float(im.height)
    c = c + bloom_lib.sample_bilinear(bloom_mip, bloom_row, px, py) * bloom_scale
  alpha = _coverage(traced, v.world, taa_lib.traced_address(im, sample.x, sample.y))
  _write(
    env,
    lut_table,
    lut_indices,
    lut_params,
    v.world,
    im.adr,
    y * im.width + x,
    im.width,
    im.height,
    c,
    graded,
    alpha,
    out,
    exposed_out,
  )


# Registers of `deferred_taa_display` (128 without a cap). A GPU core holds 65536: two of its blocks
# of 256 threads at 128 or 96, three at 80. At 64, a fourth costs more than it gives: too many
# values wait in memory.
_TAA_REGISTERS: Final = 80


@wp.kernel(module="unique", enable_backward=False, module_options=_DISPLAY_OPTS, cuda_max_registers=_TAA_REGISTERS)
def deferred_taa_display(  # noqa: PLR0915 (one shared-memory tile: TAA + AO + bloom + display)
  # In:
  src: Source,
  shown_lens: wp.array1d[Lens],
  env: EnvironmentArrays,
  scale: wp.array2d[float],
  traced: OutputArrays,
  tmp: Temporal,
  ao_occlusion: wp.array2d[wp.uint16],
  ao_occluded: wp.array3d[int],
  ao_strength: float,
  ao_hw: int,
  ao_hh: int,
  ao_adr: int,
  bloom_mip: wp.array3d[wp.vec4h],
  bloom_scale: float,
  lut_table: wp.array2d[wp.vec3],
  lut_indices: wp.array1d[int],
  lut_params: wp.array1d[lut_lib.Lut3DParams],
  graded: int,
  cam: int,
  traced_size: wp.vec2i,
  size: wp.vec2i,
  # Out / In-Out:
  out: OutputArrays,
  exposed_out: wp.array2d[wp.vec3],
  history: wp.array3d[wp.uint32],
  record: wp.array3d[wp.uint16],
  left: wp.array3d[wp.uint8],
):
  """TAA, contact AO, bloom, exposure, grading, tone map, LUT and display write of one tile of 16x16
  output pixels. The tile's traced pixels and one more around them (at most 18x18) are read once
  into shared memory: depth, then color with its AO in the space TAA compares colors in."""
  row_id, tile_y, tile_x, lane = wp.tid()
  v = taa_lib.view_of(row_id, cam, traced, src.exposure, scale, src.lens, shown_lens, traced_size, size, src.worlds)
  if v.world < 0:
    return
  world, c_id, im, exp_s = v.world, v.cam, v.images, v.exp_s
  bloom_row = wp.where(cam < 0, world * (-cam) + c_id, world)
  ao_base = wp.where(cam < 0, c_id * (ao_hw * ao_hh), ao_adr)
  lens_c = src.lens[c_id]
  jitter = tmp.jitter[world]
  spacing = wp.vec2(float(im.width) / float(im.traced_width), float(im.height) / float(im.traced_height))
  sm_z = wp.tile_zeros(shape=(_TAA_SMEM_N,), dtype=float, storage="shared")
  sm_y0 = wp.tile_zeros(shape=(_TAA_SMEM_N,), dtype=float, storage="shared")
  sm_y1 = wp.tile_zeros(shape=(_TAA_SMEM_N,), dtype=float, storage="shared")
  sm_y2 = wp.tile_zeros(shape=(_TAA_SMEM_N,), dtype=float, storage="shared")

  lanes = wp.block_dim()
  bx0 = tile_x * wp.static(_TAA_TILE)
  by0 = tile_y * wp.static(_TAA_TILE)
  first = taa_lib.nearest_sample(im, bx0, by0, jitter)
  last = taa_lib.nearest_sample(im, bx0 + wp.static(_TAA_TILE - 1), by0 + wp.static(_TAA_TILE - 1), jitter)
  ax0 = first.x - 1
  ay0 = first.y - 1
  aw = last.x - first.x + 3
  ah = last.y - first.y + 3

  k = lane
  while k < wp.static(_TAA_SMEM_N):
    z_val = float(0.0)
    ly = k // wp.static(_TAA_APRON)
    lx = k - ly * wp.static(_TAA_APRON)
    if lx < aw and ly < ah:
      z_val = taa_lib.view_depth(traced, lens_c, world, taa_lib.traced_address(im, ax0 + lx, ay0 + ly))
    elif k == wp.static(_TAA_SMEM_N - 1) and ao_strength > 0.0:
      # One lane reads for all whether the contact AO darkens the tile: a load by every lane is a
      # wait for every lane.
      z_val = float(ao_occluded[world, c_id, tile_y * _tiles(im.width) + tile_x])
    _put(sm_z, k, z_val)
    k += lanes
  _block_sync()
  occluded = sm_z[wp.static(_TAA_SMEM_N - 1)] > 0.0

  k = lane
  while k < wp.static(_TAA_SMEM_N):
    ycc = wp.vec3(0.0)
    ly = k // wp.static(_TAA_APRON)
    lx = k - ly * wp.static(_TAA_APRON)
    if lx < aw and ly < ah:
      gx = wp.clamp(ax0 + lx, 0, im.traced_width - 1)
      gy = wp.clamp(ay0 + ly, 0, im.traced_height - 1)
      gadr = taa_lib.traced_address(im, gx, gy)
      raw_hdr = color.sanitize_hdr(_read_hdr(traced, world, gadr))
      if occluded:
        hx0 = gx >> 1
        hy0 = gy >> 1
        ox = int((gx & 1) != 0 and (hx0 + 1) < ao_hw and lx > 0 and lx < aw - 1)
        oy = int((gy & 1) != 0 and (hy0 + 1) < ao_hh and ly > 0 and ly < ah - 1)
        vis = _upsample_ao_taps(
          ao_occlusion,
          world,
          ao_base,
          ao_hw,
          ao_hh,
          hx0,
          hy0,
          hx0 + ox,
          hy0 + oy,
          (gx & 1) + 2 * (gy & 1),
          sm_z[ly * 18 + lx],
          sm_z[(ly - oy) * 18 + lx - ox],
          sm_z[(ly - oy) * 18 + lx + ox],
          sm_z[(ly + oy) * 18 + lx - ox],
          sm_z[(ly + oy) * 18 + lx + ox],
        )
        if vis < 1.0:
          raw_hdr = raw_hdr * contact.attenuation(raw_hdr, traced, world, gadr, vis, ao_strength)
      ycc = taa_lib.rgb_to_ycocg(taa_lib.hdr_compress_clean(raw_hdr * exp_s))
    _put(sm_y0, k, ycc[0])
    _put(sm_y1, k, ycc[1])
    _put(sm_y2, k, ycc[2])
    k += lanes
  _block_sync()

  p = lane
  while p < wp.static(_TAA_BLOCK_DIM):
    x = bx0 + (p & 15)
    y = by0 + (p >> 4)
    if x < im.width and y < im.height:
      s = taa_lib.nearest_sample(im, x, y, jitter)
      n = taa_lib.neighborhood(taa_lib.traced_address(im, s.x, s.y))
      for dy in range(-1, 2):
        s_row = (s.y + dy - ay0) * wp.static(_TAA_APRON)
        wy = taa_lib.sample_weight(s.offset[1] + float(dy) * spacing[1], spacing[1])
        near_y = taa_lib.nearby(s.offset[1] + float(dy) * spacing[1])
        for dx in range(-1, 2):
          sk = s_row + s.x + dx - ax0
          nz = sm_z[sk]
          nycc = wp.vec3(sm_y0[sk], sm_y1[sk], sm_y2[sk])
          wx = taa_lib.sample_weight(s.offset[0] + float(dx) * spacing[0], spacing[0])
          n = taa_lib.add_neighbor(
            n,
            nycc,
            nz,
            taa_lib.traced_address(im, s.x + dx, s.y + dy),
            wx * wy,
            near_y * taa_lib.nearby(s.offset[0] + float(dx) * spacing[0]),
          )
      c = taa_lib.resolve_from_neighborhood(tmp, v, x, y, s, n, history, record, left)
      _finish_pixel(
        traced,
        env,
        bloom_mip,
        bloom_scale,
        lut_table,
        lut_indices,
        lut_params,
        graded,
        v,
        bloom_row,
        x,
        y,
        s,
        c,
        out,
        exposed_out,
      )
    p += lanes


@wp.func(inline=True)
def _cpu_hdr_with_ao(
  out: OutputArrays,
  ao_occlusion: wp.array2d[wp.uint16],
  occluded: bool,
  ao_strength: float,
  ao_base: int,
  ao_hw: int,
  ao_hh: int,
  lens_c: Lens,
  world: int,
  c_adr: int,
  width: int,
  gx: int,
  gy: int,
) -> wp.vec3:
  """Reads linear HDR at `(gx, gy)` and applies decoupled half-res bilateral Contact AO."""
  gadr = c_adr + gy * width + gx
  raw_hdr = color.sanitize_hdr(_read_hdr(out, world, gadr))
  if occluded:
    hx0 = gx >> 1
    hy0 = gy >> 1
    ox = int((gx & 1) != 0 and (hx0 + 1) < ao_hw)
    oy = int((gy & 1) != 0 and (hy0 + 1) < ao_hh)
    r0 = c_adr + (gy - oy) * width + gx
    r1 = c_adr + (gy + oy) * width + gx
    vis = _upsample_ao_taps(
      ao_occlusion,
      world,
      ao_base,
      ao_hw,
      ao_hh,
      hx0,
      hy0,
      hx0 + ox,
      hy0 + oy,
      (gx & 1) + 2 * (gy & 1),
      taa_lib.view_depth(out, lens_c, world, gadr),
      taa_lib.view_depth(out, lens_c, world, r0 - ox),
      taa_lib.view_depth(out, lens_c, world, r0 + ox),
      taa_lib.view_depth(out, lens_c, world, r1 - ox),
      taa_lib.view_depth(out, lens_c, world, r1 + ox),
    )
    if vis < 1.0:
      raw_hdr = raw_hdr * contact.attenuation(raw_hdr, out, world, gadr, vis, ao_strength)
  return raw_hdr


@wp.kernel(module="unique", enable_backward=False, module_options=_DISPLAY_OPTS)
def deferred_taa_display_cpu(
  # In:
  src: Source,
  shown_lens: wp.array1d[Lens],
  env: EnvironmentArrays,
  scale: wp.array2d[float],
  traced: OutputArrays,
  tmp: Temporal,
  ao_occlusion: wp.array2d[wp.uint16],
  ao_occluded: wp.array3d[int],
  ao_strength: float,
  ao_hw: int,
  ao_hh: int,
  ao_adr: int,
  bloom_mip: wp.array3d[wp.vec4h],
  bloom_scale: float,
  lut_table: wp.array2d[wp.vec3],
  lut_indices: wp.array1d[int],
  lut_params: wp.array1d[lut_lib.Lut3DParams],
  graded: int,
  cam: int,
  traced_size: wp.vec2i,
  size: wp.vec2i,
  y_off: int,
  # Out / In-Out:
  out: OutputArrays,
  exposed_out: wp.array2d[wp.vec3],
  history: wp.array3d[wp.uint32],
  record: wp.array3d[wp.uint16],
  left: wp.array3d[wp.uint8],
):
  """`deferred_taa_display` one pixel per thread: Warp's CPU tiles share one process-wide memory,
  which would keep `launch_bands` from using all cores."""
  row_id, dy_band, x = wp.tid()
  y = y_off + dy_band
  v = taa_lib.view_of(row_id, cam, traced, src.exposure, scale, src.lens, shown_lens, traced_size, size, src.worlds)
  if v.world < 0:
    return
  world, c_id, im, exp_s = v.world, v.cam, v.images, v.exp_s
  bloom_row = wp.where(cam < 0, world * (-cam) + c_id, world)
  ao_base = wp.where(cam < 0, c_id * (ao_hw * ao_hh), ao_adr)
  lens_c = src.lens[c_id]
  jitter = tmp.jitter[world]
  spacing = wp.vec2(float(im.width) / float(im.traced_width), float(im.height) / float(im.traced_height))
  s = taa_lib.nearest_sample(im, x, y, jitter)
  tile = y // wp.static(_TAA_TILE) * _tiles(im.width) + x // wp.static(_TAA_TILE)
  occluded = ao_strength > 0.0 and ao_occluded[world, c_id, tile] != 0
  n = taa_lib.neighborhood(taa_lib.traced_address(im, s.x, s.y))
  for dy in range(-1, 2):
    ny = wp.clamp(s.y + dy, 0, im.traced_height - 1)
    wy = taa_lib.sample_weight(s.offset[1] + float(dy) * spacing[1], spacing[1])
    near_y = taa_lib.nearby(s.offset[1] + float(dy) * spacing[1])
    for dx in range(-1, 2):
      nx = wp.clamp(s.x + dx, 0, im.traced_width - 1)
      nadr = taa_lib.traced_address(im, nx, ny)
      nz = taa_lib.view_depth(traced, lens_c, world, nadr)
      raw_hdr = _cpu_hdr_with_ao(
        traced,
        ao_occlusion,
        occluded,
        ao_strength,
        ao_base,
        ao_hw,
        ao_hh,
        lens_c,
        world,
        im.traced_adr,
        im.traced_width,
        nx,
        ny,
      )
      nycc = taa_lib.rgb_to_ycocg(taa_lib.hdr_compress_clean(raw_hdr * exp_s))
      wx = taa_lib.sample_weight(s.offset[0] + float(dx) * spacing[0], spacing[0])
      n = taa_lib.add_neighbor(n, nycc, nz, nadr, wx * wy, near_y * taa_lib.nearby(s.offset[0] + float(dx) * spacing[0]))
  c = taa_lib.resolve_from_neighborhood(tmp, v, x, y, s, n, history, record, left)
  _finish_pixel(
    traced, env, bloom_mip, bloom_scale, lut_table, lut_indices, lut_params, graded, v, bloom_row, x, y, s, c, out, exposed_out
  )


def source_kind(layout: OutputLayout) -> int:
  """The source the deferred display reads under this output layout (`exposure_source` kinds:
  the "hdr" output's dtype)."""
  if layout.bits & OUT_HDR_SQRT:
    return exposure_source.HDR_SQRT16
  return exposure_source.HDR16 if layout.is_half("hdr") else exposure_source.HDR


# Every source `source_kind` returns: the render's "hdr" image (its dtype is the output word's:
# one more output or dtype changes the source, not the kernels).
SOURCE_KINDS: Final = (
  exposure_source.HDR,
  exposure_source.HDR16,
  exposure_source.HDR_SQRT16,
  exposure_source.HDR_TAA_SQRT16,
)


def can_fuse_taa(
  settings: RenderSettings,
  *,
  sensor_pixel_on: bool = False,
  per_world_aberration: bool = False,
) -> bool:
  """Single source of truth for whether TAA + half-res Contact AO + Pre-TAA Bloom + display fuses
  into one `deferred_taa_display` kernel launch (shared by `first_frame_kernels` and `Renderer`)."""
  return (
    settings.taa_enabled()
    and not sensor_pixel_on
    and (settings.outputs.rgb is not None or settings.outputs.luminance is not None)
    and settings.sensor.aberration <= 0.0
    and not per_world_aberration
  )


def first_frame_kernels(settings: RenderSettings, model: CameraModel) -> list[wp.Kernel]:
  """The deferred display's kernels under `settings` for cameras of `model` (`warmup`):
  compiles only what `settings` actually executes on frame 1 (empty when `deferred_display()` is
  off)."""
  if not settings.deferred_display():
    return []
  ao = settings.contact_ao() > 0.0
  bloom = settings.post.bloom_strength > 0.0
  occlusion = [contact.darken_kernel]
  if can_fuse_taa(settings, sensor_pixel_on=settings.sensor.color()):
    out: list[wp.Kernel] = [deferred_taa_display]
    occlusion = [contact.make_half_res_vis(curved=model != CameraModel.PINHOLE)]
  elif settings.taa_enabled():
    out = [taa_lib.taa_resolve, deferred_display]
  else:
    out = [deferred_display]
  if settings.auto_exposure():
    out.extend((exposure_lib.meter, *exposure_lib.STATE_KERNELS))
  gather = [contact.gather_kernel, contact.bin_kernel, *occlusion] if ao else []
  bloom_kernels = [bloom_lib.extract_source, *bloom_lib.PYRAMID_KERNELS] if bloom else []
  return [*out, *gather, *bloom_kernels]


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class _HalfOcclusion:
  """The half-resolution contact occlusion (`contact.run_half_res_vis`), and the tiles with an
  occluded pixel, in one `buffer`."""

  buffer: wp.array[int, [int]]
  occlusion: wp.array[wp.uint16, [int, int]]
  occluded: wp.array[int, [int, int, int]]


@final
class Imaging:
  """The deferred display of a Renderer: its exposure state and the per-frame launches (see the
  module doc). Built only when `deferred_display()` is on."""

  def __init__(self, device: wp.Device, nworld: int, traced_sizes: list[tuple[int, int]], sizes: list[tuple[int, int]]) -> None:
    """Empty state for `nworld` worlds of cameras with outputs of `sizes` ((W, H) each), traced at
    `traced_sizes`."""
    self.device, self.nworld, self.sizes = device, nworld, list(sizes)
    self.traced_sizes = list(traced_sizes)
    self.total = sum(w * h for w, h in self.sizes)
    self.auto: exposure_lib.AutoExposure | None = None
    self.ones: wp.array[float, [int, int]] = wp.ones((nworld, len(sizes)), dtype=float, device=device)
    self.placeholders = Placeholders(device)
    self._traced_sizes: wp.array[wp.vec2i, [int]] = wp.array(
      [wp.vec2i(w, h) for w, h in self.traced_sizes], dtype=wp.vec2i, device=device
    )
    self._no_jitter: wp.array[wp.vec2, [int]] = wp.zeros(1, dtype=wp.vec2, device=device)
    self._no_intrinsics: wp.array[wp.vec4, [int, int]] = wp.zeros((1, max(len(sizes), 1)), dtype=wp.vec4, device=device)
    self._no_exposed: wp.array[wp.vec3, [int, int]] = wp.zeros((0, 0), dtype=wp.vec3, device=device)
    self.exposed: wp.array[wp.vec3, [int, int]] = self._no_exposed
    self._bloom: list[bloom_lib.Bloom] | None = None
    self._bloom_batched: bloom_lib.Bloom | None = None
    self._uniform_cams = len(self.sizes) >= 2 and all(sz == self.sizes[0] for sz in self.sizes)
    self.handoff: DeferredHandoff | None = None
    self._ao_half_sizes: list[tuple[int, int]] = [(max(1, (w + 1) // 2), max(1, (h + 1) // 2)) for w, h in self.traced_sizes]
    self._ao_half_adr: list[int] = [sum(w * h for w, h in self._ao_half_sizes[:c]) for c in range(len(self._ao_half_sizes))]
    self._ao_half_total = sum(w * h for w, h in self._ao_half_sizes)
    self._ao_adr: list[int] = [sum(w * h for w, h in self.traced_sizes[:c]) for c in range(len(self.sizes))]
    self._ao: _HalfOcclusion | None = None
    self.settings: RenderSettings | None = None

  def configure(self, settings: RenderSettings, *, need_exposed: bool | None = None) -> None:
    """(Re)allocates what the settings use; kept state survives runtime changes."""
    if not settings.auto_exposure():
      self.auto = None
    elif self.auto is None:
      self.auto = exposure_lib.AutoExposure(self.device, self.nworld, len(self.sizes))
    if self.auto is not None:
      self.auto.configure(settings.exposure)
    want_exposed = settings.sensor.color() if need_exposed is None else need_exposed
    if want_exposed:
      if self.exposed.shape != (self.nworld, self.total):
        self.exposed = wp.zeros((self.nworld, self.total), dtype=wp.vec3, device=self.device)
    else:
      self.exposed = self._no_exposed
    if settings.post.bloom_strength > 0.0:
      if self._uniform_cams:
        if self._bloom_batched is None:
          w0, h0 = self.sizes[0]
          self._bloom_batched = bloom_lib.Bloom(self.device, self.nworld * len(self.sizes), w0, h0)
        self._bloom = None
      else:
        if self._bloom is None:
          self._bloom = [bloom_lib.Bloom(self.device, self.nworld, w, h) for w, h in self.sizes]
        self._bloom_batched = None
    else:
      self._bloom = None
      self._bloom_batched = None
    if settings.contact_ao() > 0.0 and settings.taa_enabled():
      self._ao = self._ao or self._new_occlusion()
    else:
      self._ao = None
    self.settings = settings

  def _new_occlusion(self) -> _HalfOcclusion:
    """The half-resolution contact occlusion's buffer, cleared at once, and its two views."""
    ncam, tiles = len(self.sizes), max(_tiles(w) * _tiles(h) for w, h in self.sizes)
    marks, pixels = self.nworld * ncam * tiles, self.nworld * self._ao_half_total
    buffer = wp.zeros(marks + (pixels + 1) // 2, dtype=int, device=self.device)
    start = buffer.ptr
    assert start is not None
    return _HalfOcclusion(
      buffer=buffer,
      occluded=wp.array(ptr=start, dtype=int, shape=(self.nworld, ncam, tiles), device=self.device),
      occlusion=wp.array(ptr=start + 4 * marks, dtype=wp.uint16, shape=(self.nworld, self._ao_half_total), device=self.device),
    )

  def reset(self, worlds: wp.array[bool, [int]] | None) -> None:
    """The masked worlds' cameras (None: all) meter their next frame without adaptation."""
    if self.auto is not None:
      self.auto.reset(worlds)

  def run(  # noqa: C901, PLR0913, PLR0915 (deferred display pipeline orchestrator)
    self,
    src: Source,
    env: EnvironmentArrays,
    out: OutputArrays,
    ao: tuple[float, contact.Proxies] | None,
    *,
    traced: OutputArrays,
    jitter: wp.array[wp.vec2, [int]] | None = None,
    intrinsics: wp.array[wp.vec4, [int, int]] | None = None,
    pre_display: Callable[[], Source] | None = None,
    fused_taa: FusedTaa | None = None,
    lut: lut_lib.Lut3DPass | None = None,
    handoff_lut: lut_lib.Lut3DPass | None = None,
    force_graded: bool = False,
    skip_auto: bool = False,
  ) -> DeferredHandoff:
    """The frame's deferred display (see the module doc) of the traced image `src` into the outputs
    `out`; `ao`: the contact AO's strength and the frame's proxies (None: off), which darkens the
    linear image in place (`traced`: `src`'s outputs; `jitter`: the TAA's), `intrinsics`: optional
    camera intrinsics (1 or nworld, ncam) for lateral chromatic aberration's optical principal
    point. Returns the scene-referred linear HDR handoff for `Sensor.run`."""
    s = self.settings
    if s is None:
      raise RuntimeError("Imaging.run before configure")
    scale = self.ones
    nunit = src.worlds.shape[0] or self.nworld
    if self.auto is not None:
      if not skip_auto:
        self.auto.run(src, self.traced_sizes, nunit)
      scale = self.auto.scale
    graded_flag = int(s.grading.on or force_graded)
    if lut is not None and lut.enabled and lut.table is not None:
      lut_table, lut_indices, lut_params = lut.table, lut.world_indices, lut.params
    else:
      lut_table = self.placeholders.lut_table
      lut_indices = self.placeholders.lut_indices
      lut_params = self.placeholders.lut_params
    ncam = len(self.sizes)
    if fused_taa is not None:
      return self._run_fused_taa(
        src,
        env,
        scale,
        out,
        ao,
        fused_taa=fused_taa,
        lut_table=lut_table,
        lut_indices=lut_indices,
        lut_params=lut_params,
        graded_flag=graded_flag,
        nunit=nunit,
        handoff_lut=handoff_lut,
      )
    if ao is not None:
      contact.bin_proxies(ao[1], self._traced_sizes, self.device)
      offsets = self._no_jitter if jitter is None else jitter
      contact.darken(traced, ao[1], ao[0], src.lens, self.traced_sizes, offsets, src.worlds, nunit, self.device)
    if pre_display is not None:
      src = pre_display()
    cam_intrinsics = intrinsics if intrinsics is not None else self._no_intrinsics
    ncam = len(self.sizes)
    bloom_active = s.post.bloom_strength > 0.0 and (self._bloom_batched is not None or self._bloom is not None)
    bloom_batched_mip: wp.array[wp.vec4h, [int, int, int]] | None = None
    bloom_mips: list[wp.array[wp.vec4h, [int, int, int]]] = []
    if bloom_active:
      if self._bloom_batched is not None and self._uniform_cams:
        bloom_batched_mip = self._bloom_batched.extract_source(
          src,
          self.sizes[0],
          scale,
          -ncam,
          nunit,
          threshold=s.post.bloom_threshold,
          knee=s.post.bloom_knee,
        )
      elif self._bloom is not None:
        for cam, _size in enumerate(self.sizes):
          bloom_mips.append(
            self._bloom[cam].extract_source(
              src,
              self.sizes[cam],
              scale,
              cam,
              nunit,
              threshold=s.post.bloom_threshold,
              knee=s.post.bloom_knee,
            )
          )
    if self._uniform_cams and (not bloom_active or bloom_batched_mip is not None):
      width, height = self.sizes[0]
      if bloom_active and bloom_batched_mip is not None and self._bloom_batched is not None:
        bmip = bloom_batched_mip
        bscale = float(s.post.bloom_strength) / float(self._bloom_batched.levels)
      else:
        bmip = self.placeholders.bloom
        bscale = 0.0

      def band_all(a: int, b: int) -> None:
        """Pixels [a, b) across all `ncam` uniform-resolution cameras in one launch."""
        inputs = [
          src,
          env,
          scale,
          cam_intrinsics,
          bmip,
          bscale,
          lut_table,
          lut_indices,
          lut_params,
          graded_flag,
          -ncam,
          width,
          height,
          a,
        ]
        wp.launch(deferred_display, dim=(nunit * ncam, b - a), inputs=inputs, outputs=[out, self.exposed], device=self.device)

      launch_bands(deferred_display.module, device=self.device, n=width * height, launch=band_all, min_band=DISPLAY_BAND)
    else:
      for cam, (width, height) in enumerate(self.sizes):
        if bloom_active and self._bloom is not None:
          bmip = bloom_mips[cam]
          bscale = float(s.post.bloom_strength) / float(self._bloom[cam].levels)
        else:
          bmip = self.placeholders.bloom
          bscale = 0.0

        def band(
          a: int,
          b: int,
          cam: int = cam,
          width: int = width,
          height: int = height,
          bmip: wp.array[wp.vec4h, [int, int, int]] = bmip,
          bscale: float = bscale,
          graded_flag: int = graded_flag,
          lut_table: wp.array[wp.vec3, [int, int]] = lut_table,
          lut_indices: wp.array[int, [int]] = lut_indices,
          lut_params: wp.array[lut_lib.Lut3DParams, [1]] = lut_params,
        ) -> None:
          """Pixels [a, b) of camera `cam`."""
          inputs = [
            src,
            env,
            scale,
            cam_intrinsics,
            bmip,
            bscale,
            lut_table,
            lut_indices,
            lut_params,
            graded_flag,
            cam,
            width,
            height,
            a,
          ]
          wp.launch(deferred_display, dim=(nunit, b - a), inputs=inputs, outputs=[out, self.exposed], device=self.device)

        launch_bands(deferred_display.module, device=self.device, n=width * height, launch=band, min_band=DISPLAY_BAND)
    handoff = DeferredHandoff(
      exposed=self.exposed,
      exposure=src.exposure,
      scale=scale,
      env=env,
      graded=bool(graded_flag),
      lut=handoff_lut,
    )
    self.handoff = handoff
    return handoff

  def _launch_fused_taa_pass(
    self,
    n_rows: int,
    width: int,
    height: int,
    inputs_base: list[object],
    taa_outputs: list[object],
  ) -> None:
    """Launches CPU-banded `deferred_taa_display_cpu` or GPU smem-tiled `deferred_taa_display`."""
    if self.device.is_cpu:

      def _band(a: int, b: int) -> None:
        wp.launch(
          deferred_taa_display_cpu,
          dim=(n_rows, b - a, width),
          inputs=[*inputs_base, a],
          outputs=taa_outputs,
          device=self.device,
        )

      launch_bands(
        deferred_taa_display_cpu.module,
        device=self.device,
        n=height,
        launch=_band,
        min_band=max(8, 2048 // max(width, 1)),
        per_core=2,
      )
      return
    tx, ty = _tiles(width), _tiles(height)
    wp.launch_tiled(
      deferred_taa_display,
      dim=(n_rows, ty, tx),
      inputs=inputs_base,
      outputs=taa_outputs,
      block_dim=_TAA_BLOCK_DIM,
      device=self.device,
    )

  def _run_fused_taa(  # noqa: PLR0913  # fused TAA + half-res AO + pre-TAA Bloom + display
    self,
    src: Source,
    env: EnvironmentArrays,
    scale: wp.array[float, [int, int]],
    out: OutputArrays,
    ao: tuple[float, contact.Proxies] | None,
    *,
    fused_taa: FusedTaa,
    lut_table: wp.array[wp.vec3, [int, int]],
    lut_indices: wp.array[int, [int]],
    lut_params: wp.array[lut_lib.Lut3DParams, [1]],
    graded_flag: int,
    nunit: int,
    handoff_lut: lut_lib.Lut3DPass | None,
  ) -> DeferredHandoff:
    """Runs decoupled half-res Contact AO (when active) + pre-TAA Bloom extract (when active) +
    16x16 smem-tiled `deferred_taa_display` (skips `taa_write_back` and `deferred_display`)."""
    s = self.settings
    assert s is not None
    taa_pass, tmp, traced, shown_lens = fused_taa.taa, fused_taa.temporal, fused_taa.traced, fused_taa.shown_lens
    ncam = len(self.sizes)
    # 1. Decoupled half-res Contact AO visibility pass (4x fewer AO evals, 0 spills in TAA).
    ao_active = ao is not None and ao[0] > 0.0 and ao[1].count > 0
    if ao_active and ao is not None:
      half = self._ao = self._ao or self._new_occlusion()
      ao_occlusion, ao_occluded = half.occlusion, half.occluded
      contact.bin_proxies(ao[1], self._traced_sizes, self.device)
      contact.run_half_res_vis(
        traced,
        tmp,
        ao[1],
        src.lens,
        self.traced_sizes,
        self._ao_half_sizes,
        self.sizes,
        self._ao_adr,
        self._ao_half_adr,
        src.worlds,
        nunit,
        half.buffer,
        ao_occlusion,
        ao_occluded,
        self.device,
      )
      ao_strength = float(ao[0])
    else:
      ao_occlusion, ao_occluded = self.placeholders.u16_2d, self.placeholders.int_3d
      ao_strength = 0.0

    # 2. Pre-TAA Bloom extraction on raw `out.hdr` (already Karis-firefly-filtered & L2-hot),
    # keeping `can_fuse_taa() == True` and eliminating the extra `post_deferred_display` pass!
    bloom_active = s.post.bloom_strength > 0.0 and (self._bloom_batched is not None or self._bloom is not None)
    bloom_batched_mip: wp.array[wp.vec4h, [int, int, int]] | None = None
    bloom_mips: list[wp.array[wp.vec4h, [int, int, int]]] = []
    if bloom_active:
      if self._bloom_batched is not None and self._uniform_cams:
        bloom_batched_mip = self._bloom_batched.extract_source(
          src,
          self.traced_sizes[0],
          scale,
          -ncam,
          nunit,
          threshold=s.post.bloom_threshold,
          knee=s.post.bloom_knee,
        )
      elif self._bloom is not None:
        for cam, _size in enumerate(self.sizes):
          bloom_mips.append(
            self._bloom[cam].extract_source(
              src,
              self.traced_sizes[cam],
              scale,
              cam,
              nunit,
              threshold=s.post.bloom_threshold,
              knee=s.post.bloom_knee,
            )
          )

    # 3. 16x16 shared-memory-tiled (GPU) or row-banded (CPU) fused TAA + AO + Bloom + Display.
    taa_outputs: list[object] = [out, self.exposed, taa_pass.history, taa_pass.record, taa_pass.left]
    if self._uniform_cams and (not bloom_active or bloom_batched_mip is not None):
      width, height = self.sizes[0]
      hw, hh = self._ao_half_sizes[0]
      if bloom_active and bloom_batched_mip is not None and self._bloom_batched is not None:
        bmip = bloom_batched_mip
        bscale = float(s.post.bloom_strength) / float(self._bloom_batched.levels)
      else:
        bmip = self.placeholders.bloom
        bscale = 0.0
      inputs_base: list[object] = [
        src,
        shown_lens,
        env,
        scale,
        traced,
        tmp,
        ao_occlusion,
        ao_occluded,
        ao_strength,
        hw,
        hh,
        0,
        bmip,
        bscale,
        lut_table,
        lut_indices,
        lut_params,
        graded_flag,
        -ncam,
        wp.vec2i(*self.traced_sizes[0]),
        wp.vec2i(width, height),
      ]
      self._launch_fused_taa_pass(nunit * ncam, width, height, inputs_base, taa_outputs)
    else:
      for cam, (width, height) in enumerate(self.sizes):
        hw, hh = self._ao_half_sizes[cam]
        ao_adr = self._ao_half_adr[cam] if ao_active else 0
        if bloom_active and self._bloom is not None:
          bmip = bloom_mips[cam]
          bscale = float(s.post.bloom_strength) / float(self._bloom[cam].levels)
        else:
          bmip = self.placeholders.bloom
          bscale = 0.0
        inputs_cam: list[object] = [
          src,
          shown_lens,
          env,
          scale,
          traced,
          tmp,
          ao_occlusion,
          ao_occluded,
          ao_strength,
          hw,
          hh,
          ao_adr,
          bmip,
          bscale,
          lut_table,
          lut_indices,
          lut_params,
          graded_flag,
          cam,
          wp.vec2i(*self.traced_sizes[cam]),
          wp.vec2i(width, height),
        ]
        self._launch_fused_taa_pass(nunit, width, height, inputs_cam, taa_outputs)
    handoff = DeferredHandoff(
      exposed=self.exposed,
      exposure=src.exposure,
      scale=scale,
      env=env,
      graded=bool(graded_flag),
      lut=handoff_lut,
    )
    self.handoff = handoff
    return handoff


def _half_view(hdr: AnyDeviceArray) -> wp.array[wp.vec3h, [int, int]]:
  """The float16 image in `hdr`: itself, or the values at the start of each float32 pixel
  (`output_layout.OUT_HDR_WIDE`)."""
  if wp.types.types_equal(hdr.dtype, wp.vec3h):
    return cast("wp.array[wp.vec3h, [int, int]]", hdr)
  strides = cast("tuple[int, ...]", hdr.strides)
  return wp.array(ptr=hdr.ptr, dtype=wp.vec3h, shape=hdr.shape, strides=strides, device=hdr.device)


def source(
  *,
  kind: int,
  flat: dict[BufferKind, AnyDeviceArray] | None = None,
  exposure: wp.array[float, [int]],
  lens_table: wp.array[Lens, [int]],
  worlds: wp.array[int, [int]],
  placeholders: Placeholders,
  world_skip: wp.array[bool, [int]] | None = None,
  taa_history: wp.array[wp.uint32, [int, int, int]] | None = None,
  taa_frame: wp.array[int, [int]] | None = None,
) -> Source:
  """The `Source` struct of a frame over the output buffers `flat` (`render_outputs.Buffers.flat`;
  unused arrays: `placeholders`) and the launch units' `worlds` (`Source.worlds`)."""
  src = Source()
  src.kind = kind
  # The hdr output's dtype follows its spec (float32 or float16): one of the two fields.
  src.hdr = flat["hdr"] if (flat is not None and kind == exposure_source.HDR) else placeholders.vec3
  half = flat is not None and kind in (exposure_source.HDR16, exposure_source.HDR_SQRT16)
  src.hdr16 = _half_view(flat["hdr"]) if half and flat is not None else placeholders.vec3h
  src.taa_history = taa_history if taa_history is not None else placeholders.u32_3d
  src.taa_frame = taa_frame if taa_frame is not None else placeholders.int_1d
  src.exposure, src.lens, src.worlds = exposure, lens_table, worlds
  src.world_skip = world_skip if world_skip is not None else placeholders.bool_1d
  return src


@final
class Placeholders:
  """Small arrays standing for a `Source`'s unused fields."""

  def __init__(self, device: wp.Device) -> None:
    """The placeholders on `device`."""
    self.vec3: wp.array[wp.vec3, [int, int]] = wp.zeros((1, 1), dtype=wp.vec3, device=device)
    self.vec3h: wp.array[wp.vec3h, [int, int]] = wp.zeros((1, 1), dtype=wp.vec3h, device=device)
    self.vec3h_3d: wp.array[wp.vec3h, [int, int, int]] = wp.zeros((1, 1, 1), dtype=wp.vec3h, device=device)
    self.vec4h_3d: wp.array[wp.vec4h, [int, int, int]] = wp.zeros((1, 1, 1), dtype=wp.vec4h, device=device)
    self.u32_3d: wp.array[wp.uint32, [int, int, int]] = wp.zeros((1, 1, 1), dtype=wp.uint32, device=device)
    self.u16_2d: wp.array[wp.uint16, [int, int]] = wp.zeros((1, 1), dtype=wp.uint16, device=device)
    self.int_3d: wp.array[int, [int, int, int]] = wp.zeros((1, 1, 1), dtype=int, device=device)
    self.int_1d: wp.array[int, [int]] = wp.zeros(1, dtype=int, device=device)
    self.bool_1d: wp.array[bool, [int]] = wp.zeros(1, dtype=bool, device=device)
    self.bloom: wp.array[wp.vec4h, [int, int, int]] = wp.zeros((1, 1, 1), dtype=wp.vec4h, device=device)
    self.lut_table: wp.array[wp.vec3, [int, int]] = wp.zeros((1, 1), dtype=wp.vec3, device=device)
    self.lut_indices: wp.array[int, [int]] = wp.array([-1], dtype=wp.int32, device=device)
    self.lut_params: wp.array[lut_lib.Lut3DParams, [1]] = wp.zeros(1, dtype=lut_lib.Lut3DParams, device=device)
