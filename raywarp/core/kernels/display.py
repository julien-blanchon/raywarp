"""Writes a pixel's final display color in the layouts the output word asks for
(`output_layout.OUT_RGBA` ... `OUT_CHW16`), and the luminance output.

Every layout is a per-world buffer at the pixel's flat index (world-major, as every output):
packed 8-bit RGBA (the default; its alpha byte is the coverage the OptiX downsample and the
deferred display carry), RGB
bytes, or channels-first planes, uint8 or float16 in [0, 1], at 3 x the camera's buffer address
(camera c's planes are (3, H_c, W_c) at `3 * Lens.adr`: a policy reads the buffer as its
observation tensor with no conversion pass). Every pass that finalises a pixel's color (the
render kernels, the deferred display) writes through
`write_display`, so the luminance output (Rec. 709 luminance of the display color,
sRGB-encoded) follows every one of them. The stores read the output word (`toggles.out_on`):
folded in the render kernels, at run time in the passes after them.
"""

from __future__ import annotations

from collections.abc import Callable

import warp as wp

from raywarp.core.kernels.abi.output_layout import (
  OUT_ALPHA,
  OUT_CHW8,
  OUT_CHW16,
  OUT_HDR,
  OUT_HDR_SQRT,
  OUT_HDR_WIDE,
  OUT_LUMINANCE,
  OUT_RGB8,
  OUT_RGBA,
)
from raywarp.core.kernels.abi.structs import (
  CameraFields,
  EnvFields,
  OutputCore,
  f16s,
  rgb8s,
  u8s,
  u32s,
  vec3h_steps,
  vec3hs,
  vec3s,
)
from raywarp.core.kernels.abi.tables import exposure_at
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.post.grading import color

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


@wp.func(inline=True)
def inline_exposure(
  # In:
  skip_display: int,
  view_exposure: wp.array1d[float],
  ncam: int,
  worldid: int,
  camid: int,
  lens_exposure: float,
  manual_exposure: float,
) -> float:
  """Effective display exposure scale for inline display writes: returns camera-major
  `view_exposure[camid * nworld + worldid] * lens_exposure` when `skip_display == 2` and metered,
  else `manual_exposure`."""
  if skip_display == 2 and view_exposure.shape[0] > 0:
    n_views = view_exposure.shape[0]
    n_cam = wp.max(ncam, 1)
    nw = n_views // n_cam
    if nw > 0:
      metered = view_exposure[camid * nw + (worldid % nw)]
    else:
      metered = view_exposure[worldid % n_views]
    if metered > 0.0:
      return metered * lens_exposure
  return manual_exposure


@wp.func
@device_generic
def write_display[O: OutputCore](
  # Out:
  out: O,
  # In:
  worldid: int,
  adr: int,
  cam_adr: int,
  npix: int,
  display: wp.vec3,
  alpha: float,
):
  """Writes a pixel's display color in the word's layout (packed RGBA, RGB bytes or channel
  planes) and its luminance.

  `adr`: the pixel's flat index; `cam_adr` / `npix`: its camera's first index and pixel count;
  `display`: display-linear color in [0, 1]; `alpha`: coverage (1 without `ColorOutput.alpha`).
  """
  # The 8-bit layouts encode the sRGB bytes once (the display color is already in [0, 1]).
  encoded = int(color.encode_display(display, alpha))
  if out_on(out.bits, wp.static(OUT_RGBA)):
    u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(encoded)
  if out_on(out.bits, wp.static(OUT_RGB8)):
    rgb8s(out, out.table.rgb_hwc)[worldid, adr] = wp.vec3ub(
      wp.uint8(encoded & 255), wp.uint8((encoded >> 8) & 255), wp.uint8((encoded >> 16) & 255)
    )
  # Channel k of the pixel at 3 * cam_adr + k * npix + (adr - cam_adr).
  base = 2 * cam_adr + adr
  if out_on(out.bits, wp.static(OUT_CHW8)):
    for k in range(3):
      u8s(out, out.table.chw8, 3)[worldid, base + k * npix] = wp.uint8((encoded >> (8 * k)) & 255)
  if out_on(out.bits, wp.static(OUT_CHW16)):
    for k in range(3):
      f16s(out, out.table.chw16, 3)[worldid, base + k * npix] = wp.float16(color.srgb_oetf(wp.clamp(display[k], 0.0, 1.0)))
  if out_on(out.bits, wp.static(OUT_LUMINANCE)):
    y = color.srgb_oetf(wp.clamp(color.luminance(display), 0.0, 1.0))
    if out_half(out.half, wp.static(OUT_LUMINANCE)):
      f16s(out, out.table.luminance, 1)[worldid, adr] = wp.float16(y)
    else:
      u8s(out, out.table.luminance, 1)[worldid, adr] = wp.uint8(int(y * 255.0 + 0.5))


@wp.func
def sqrt16(
  # In:
  hdr: wp.vec3,
) -> wp.vec3h:
  """sqrt(radiance) per channel in float16 (`FloatOutput.sqrt`), negatives at 0, saturated at
  float16's largest finite value (an infinite half would turn NaN in the tone mapper)."""
  c = wp.max(hdr, wp.vec3(0.0))
  return wp.vec3h(wp.min(wp.vec3(wp.sqrt(c[0]), wp.sqrt(c[1]), wp.sqrt(c[2])), wp.vec3(65504.0)))


@wp.func
@device_generic
def store_hdr[O: OutputCore](
  # Out:
  out: O,
  # In:
  worldid: int,
  adr: int,
  hdr: wp.vec3,
):
  """Writes pixel `adr`'s HDR radiance into the "hdr" buffer as the word stores it (float32,
  float16, or float16 sqrt: the deferred display's internal image)."""
  if out_on(out.bits, wp.static(OUT_HDR)):
    if out_on(out.bits, wp.static(OUT_HDR_SQRT)):
      step = 1 + int(out_on(out.bits, wp.static(OUT_HDR_WIDE)))
      vec3h_steps(out, out.table.hdr, step)[worldid, adr * step] = sqrt16(hdr)
    elif out_half(out.half, wp.static(OUT_HDR)):
      vec3hs(out, out.table.hdr)[worldid, adr] = wp.vec3h(
        wp.vec3(
          wp.where(wp.isfinite(hdr[0]), wp.clamp(hdr[0], wp.static(-65504.0), wp.static(65504.0)), hdr[0]),
          wp.where(wp.isfinite(hdr[1]), wp.clamp(hdr[1], wp.static(-65504.0), wp.static(65504.0)), hdr[1]),
          wp.where(wp.isfinite(hdr[2]), wp.clamp(hdr[2], wp.static(-65504.0), wp.static(65504.0)), hdr[2]),
        )
      )
    else:
      vec3s(out, out.table.hdr)[worldid, adr] = hdr


@wp.func(inline=True)
@device_generic
def store_ambient[O: OutputCore](
  # Out:
  out: O,
  # In:
  worldid: int,
  adr: int,
  light: wp.vec3,
):
  """Writes the luminance of pixel `adr`'s ambient `light` (what the surface in its depth reflects
  of the probes, the sky and the constant fill, as much of it as the pixel shows) for the contact
  AO, which darkens nothing else. Off (address 0): nothing."""
  if out.table.ambient != wp.uint64(0):
    f16s(out, out.table.ambient, 1)[worldid, adr] = wp.float16(wp.clamp(color.luminance(light), 0.0, 65504.0))


@wp.func
@device_generic
def coverage[O: OutputCore](
  # In:
  out: O,
  covered: float,
  inv_samples: float,
) -> float:
  """The coverage alpha of a pixel whose `covered` samples of 1 / `inv_samples` hit geometry (1
  without `ColorOutput.alpha`)."""
  alpha = float(1.0)
  if out_on(out.bits, wp.static(OUT_ALPHA)):
    alpha = covered * inv_samples
  return alpha


@wp.func(inline=True)
def add_sample(
  # Out:
  sums: wp.array1d[wp.vec4],
  # In:
  at: int,
  sample: int,
  samples: int,
  light: wp.vec3,
  covered: float,
) -> wp.vec4:
  """Adds one of a pixel's `samples` to its running mean (light, coverage) and returns the sum."""
  mean = wp.vec4(light[0], light[1], light[2], covered) / float(samples)
  if sample > 0:
    mean = mean + sums[at]
  sums[at] = mean
  return mean


@specialize
def make_show_pixel(display: Callable[[EnvFields, int, wp.vec3], wp.vec3]):
  """Writes a pixel's light to the HDR and display outputs, `display` the display transform."""

  @wp.func(inline=True)
  @device_generic
  def show_pixel[C: CameraFields, E: EnvFields, O: OutputCore](
    # In:
    cams: C,
    env: E,
    out: O,
    worldid: int,
    camid: int,
    adr: int,
    cam_adr: int,
    npix: int,
    light: wp.vec3,
    covered: float,
  ):
    """Pixel `adr` of the world, in camera `camid`'s image of `npix` pixels at `cam_adr`."""
    if out_on(out.bits, wp.static(OUT_HDR)):
      store_hdr(out, worldid, adr, light)
    alpha = coverage(out, covered, 1.0)
    skip = env.params.skip_display
    if skip != 1:
      lens = cams.lens[camid].exposure
      manual = exposure_at(env.exposure, worldid) * lens
      exposure = inline_exposure(skip, env.view_exposure, cams.lens.shape[0], worldid, camid, lens, manual)
      write_display(out, worldid, adr, cam_adr, npix, display(env, worldid, light * exposure), alpha)
    elif out_on(out.bits, wp.static(OUT_ALPHA)):
      u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)

  return show_pixel
