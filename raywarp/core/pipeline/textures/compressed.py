"""Block-compressed texels (BC4, BC5, BC7): the choice of a texture's format and the encoders,
Warp kernels of one thread per 4 x 4 block that write packed blocks into a device array
(`mip_texture.MipTexture2D` samples them).

BC4 (one channel) takes 8 bytes per block, BC5 (two channels, unit normals) and BC7 mode 6 (RGBA,
8-bit endpoints, 4-bit indices) 16.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, cast

import numpy as np
import warp as wp

from raywarp.core.pipeline.textures.cache import (
  BC_FORMATS as BC_FORMATS,
)
from raywarp.core.pipeline.textures.cache import (
  BLOCK_BYTES,
  StoredCompression,
)
from raywarp.core.pipeline.textures.cache import (
  BCFormat as BCFormat,
)
from raywarp.core.pipeline.textures.cache import (
  compressed_level_bytes as compressed_level_bytes,
)
from raywarp.core.pipeline.textures.formats import Level

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "max_unroll": 0})

# Flat 1D uint8 block-compressed mip buffer.
type BcBytes = np.ndarray[[int], np.dtype[np.uint8]]
# Device-resident packed uint32 block buffer: `(by, bx * words_per_block)`.
type BcDeviceBlocks = wp.array[wp.uint32, [int, int]]
# Raw uint8 image input accepted by GPU encoders (host NumPy or device Warp array).
type RawU8Input = (
  np.ndarray[[int, int], np.dtype[np.uint8]]
  | np.ndarray[[int, int, int], np.dtype[np.uint8]]
  | wp.array[wp.uint8, [int, int]]
  | wp.array[wp.uint8, [int, int, int]]
)


def select_bc_format(
  mode: str,
  *,
  srgb: bool,
  nchannels: int,
  opaque_alpha: bool,
) -> StoredCompression:
  """Chooses the block-compressed format for a uint8 texture given `TextureStorage.compression`
  (normal maps have their own rule: `uploader.unit_normal_texture`).

  - `"none"`: uncompressed.
  - Single-channel linear data (`nchannels == 1, not srgb`): `"bc4"` (0.5 B/texel, zero bleed).
  - Two-channel linear data (`nchannels == 2, not srgb`): `"bc5"` (1.0 B/texel, zero bleed).
  - `"bc7"`: `"bc7"` (1.0 B/texel).
  - `"auto"` (quality-first):
    - Opaque multi-channel sRGB color (`srgb and nchannels >= 2 and opaque_alpha`): `"bc7"`
      (1.0 B/texel, -75% VRAM).
    - 1-ch greyscale sRGB (`srgb and nchannels == 1`): `"none"` (`R8_SRGB` is already 1 B/texel
      and lossless; inflating to BC7 saves 0%).
    - Packed RGBA with varying alpha (`not opaque_alpha`): `"none"` (prevents BC7 Mode 6
      cross-channel RGB/alpha bleed on sharp cutouts).
    - 3+/4-ch linear data (`not srgb and nchannels >= 3`, e.g. 3-ch uncorrelated ORM): `"none"`
      (prevents BC7 Mode 6 cross-channel roughness/AO bleed).
  """
  if mode == "none":
    return "none"
  if nchannels == 1 and not srgb:
    return "bc4"
  if nchannels == 2 and not srgb:
    return "bc5"
  if mode == "bc7":
    return "bc7"
  # mode == "auto": quality-first selection (BC7 for opaque multi-channel sRGB; skip 1-ch sRGB,
  # 3+/4-ch uncorrelated linear data like ORM, and packed RGBA with varying alpha).
  if srgb and nchannels >= 2 and opaque_alpha:
    return "bc7"
  return "none"


# --- Pure Python Warp GPU block encoders (1 thread per 4x4 block) --------------------------------


@wp.func
def _load_rgba(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  y: wp.int32,
  x: wp.int32,
) -> wp.vec4:
  """Edge-clamped RGBA texel load from contiguous `(H, W, >=3)` uint8 buffer (alpha=255 if 3-ch)."""
  cy = wp.min(y, height - 1)
  cx = wp.min(x, width - 1)
  base = (cy * width + cx) * nch
  a = wp.float32(src[base + 3]) if nch >= 4 else wp.float32(255.0)
  return wp.vec4(wp.float32(src[base]), wp.float32(src[base + 1]), wp.float32(src[base + 2]), a)


@wp.func
def _bc4_best_index(v: wp.int32, e0: wp.int32, e1: wp.int32) -> wp.int32:
  """Exact nearest index in `[0, 7]` of the 8-level BC4 palette (`e0 > e1`)."""
  best_i = wp.int32(0)
  best_d = wp.abs(v - e0)
  d = wp.abs(v - e1)
  if d < best_d:
    best_d = d
    best_i = wp.int32(1)
  for k in range(6):
    p = ((6 - k) * e0 + (1 + k) * e1 + 3) // 7
    d = wp.abs(v - p)
    if d < best_d:
      best_d = d
      best_i = 2 + k
  return best_i


@wp.func
def _bc4_block(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  ch: wp.int32,
  by: wp.int32,
  bx: wp.int32,
) -> wp.vec2ui:
  """Encodes one 4x4 single-channel block from channel `ch` into 2 little-endian uint32 BC4
  words."""
  e0 = wp.int32(0)
  e1 = wp.int32(255)
  for dy in range(4):
    cy = wp.min(by * 4 + dy, height - 1)
    row = cy * width
    for dx in range(4):
      cx = wp.min(bx * 4 + dx, width - 1)
      v = wp.int32(src[(row + cx) * nch + ch])
      if v > e0:
        e0 = v
      if v < e1:
        e1 = v
  if e0 == e1:
    return wp.vec2ui(wp.uint32(e0) | (wp.uint32(e1) << wp.uint32(8)), wp.uint32(0))
  bits = wp.uint64(0)
  for dy in range(4):
    cy = wp.min(by * 4 + dy, height - 1)
    row = cy * width
    for dx in range(4):
      cx = wp.min(bx * 4 + dx, width - 1)
      v = wp.int32(src[(row + cx) * nch + ch])
      idx = _bc4_best_index(v, e0, e1)
      shift = wp.uint64((dy * 4 + dx) * 3)
      bits = bits | (wp.uint64(idx) << shift)
  w0 = wp.uint32(e0) | (wp.uint32(e1) << wp.uint32(8)) | (wp.uint32(bits & wp.uint64(0xFFFF)) << wp.uint32(16))
  w1 = wp.uint32((bits >> wp.uint64(16)) & wp.uint64(0xFFFFFFFF))
  return wp.vec2ui(w0, w1)


@wp.kernel
def _encode_bc4_kernel(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  dst: wp.array2d[wp.uint32],
) -> None:
  """Encodes channel 0 of `(height, width, nch)` uint8 into `(by, bx * 2)` uint32 BC4 blocks."""
  by, bx = wp.tid()
  words = _bc4_block(src, height, width, nch, wp.int32(0), by, bx)
  dst[by, bx * 2] = words[0]
  dst[by, bx * 2 + 1] = words[1]


@wp.kernel
def _encode_bc5_kernel(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  dst: wp.array2d[wp.uint32],
) -> None:
  """Encodes channels 0..1 of `(height, width, nch)` uint8 into `(by, bx * 4)` uint32 BC5 blocks."""
  by, bx = wp.tid()
  w01 = _bc4_block(src, height, width, nch, wp.int32(0), by, bx)
  w23 = _bc4_block(src, height, width, nch, wp.int32(1), by, bx)
  base = bx * 4
  dst[by, base] = w01[0]
  dst[by, base + 1] = w01[1]
  dst[by, base + 2] = w23[0]
  dst[by, base + 3] = w23[1]


@wp.func
def _pack_ep4(ep: wp.vec4i) -> wp.uint32:
  """Packs 4 unsigned 8-bit endpoint channels into one uint32."""
  return (
    wp.uint32(ep[0])
    | (wp.uint32(ep[1]) << wp.uint32(8))
    | (wp.uint32(ep[2]) << wp.uint32(16))
    | (wp.uint32(ep[3]) << wp.uint32(24))
  )


@wp.func
def _unpack_ep4(packed: wp.uint32) -> wp.vec4i:
  """Unpacks 4 unsigned 8-bit endpoint channels from one uint32."""
  return wp.vec4i(
    wp.int32(packed & wp.uint32(0xFF)),
    wp.int32((packed >> wp.uint32(8)) & wp.uint32(0xFF)),
    wp.int32((packed >> wp.uint32(16)) & wp.uint32(0xFF)),
    wp.int32((packed >> wp.uint32(24)) & wp.uint32(0xFF)),
  )


@wp.func
def _quantize_bc7_m6_ep(ep: wp.vec4) -> wp.vec4i:
  """Quantizes float32 RGBA in `[0, 255]` to reconstructed 8-bit BC7 Mode 6 endpoint
  `(q << 1) | p` with shared 1-bit P-bit."""
  tr = wp.int32(wp.clamp(wp.rint(ep[0]), 0.0, 255.0))
  tg = wp.int32(wp.clamp(wp.rint(ep[1]), 0.0, 255.0))
  tb = wp.int32(wp.clamp(wp.rint(ep[2]), 0.0, 255.0))
  ta = wp.int32(wp.clamp(wp.rint(ep[3]), 0.0, 255.0))
  e0r = wp.clamp(tr >> 1, 0, 127) << 1
  e0g = wp.clamp(tg >> 1, 0, 127) << 1
  e0b = wp.clamp(tb >> 1, 0, 127) << 1
  e0a = wp.clamp(ta >> 1, 0, 127) << 1
  err0 = (tr - e0r) * (tr - e0r) + (tg - e0g) * (tg - e0g) + (tb - e0b) * (tb - e0b) + (ta - e0a) * (ta - e0a)
  e1r = (wp.clamp((tr - 1) >> 1, 0, 127) << 1) | 1
  e1g = (wp.clamp((tg - 1) >> 1, 0, 127) << 1) | 1
  e1b = (wp.clamp((tb - 1) >> 1, 0, 127) << 1) | 1
  e1a = (wp.clamp((ta - 1) >> 1, 0, 127) << 1) | 1
  err1 = (tr - e1r) * (tr - e1r) + (tg - e1g) * (tg - e1g) + (tb - e1b) * (tb - e1b) + (ta - e1a) * (ta - e1a)
  if err1 < err0:
    return wp.vec4i(e1r, e1g, e1b, e1a)
  return wp.vec4i(e0r, e0g, e0b, e0a)


@wp.func
def _bc7_principal_dir(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  by: wp.int32,
  bx: wp.int32,
  base: wp.vec4,
) -> wp.vec4:
  """Principal RGBA axis of a 4x4 block via exact centered 4x4 covariance and 3 power steps."""
  sum_d = wp.vec4(0.0, 0.0, 0.0, 0.0)
  d_min = wp.vec4(0.0, 0.0, 0.0, 0.0)
  d_max = wp.vec4(0.0, 0.0, 0.0, 0.0)
  c00 = wp.float32(0.0)
  c01 = wp.float32(0.0)
  c02 = wp.float32(0.0)
  c03 = wp.float32(0.0)
  c11 = wp.float32(0.0)
  c12 = wp.float32(0.0)
  c13 = wp.float32(0.0)
  c22 = wp.float32(0.0)
  c23 = wp.float32(0.0)
  c33 = wp.float32(0.0)
  for dy in range(4):
    for dx in range(4):
      d = _load_rgba(src, height, width, nch, by * 4 + dy, bx * 4 + dx) - base
      sum_d = sum_d + d
      d_min = wp.min(d_min, d)
      d_max = wp.max(d_max, d)
      c00 = c00 + d[0] * d[0]
      c01 = c01 + d[0] * d[1]
      c02 = c02 + d[0] * d[2]
      c03 = c03 + d[0] * d[3]
      c11 = c11 + d[1] * d[1]
      c12 = c12 + d[1] * d[2]
      c13 = c13 + d[1] * d[3]
      c22 = c22 + d[2] * d[2]
      c23 = c23 + d[2] * d[3]
      c33 = c33 + d[3] * d[3]
  m = sum_d * wp.float32(1.0 / 16.0)
  s16 = wp.float32(16.0)
  c00 = c00 - s16 * m[0] * m[0]
  c01 = c01 - s16 * m[0] * m[1]
  c02 = c02 - s16 * m[0] * m[2]
  c03 = c03 - s16 * m[0] * m[3]
  c11 = c11 - s16 * m[1] * m[1]
  c12 = c12 - s16 * m[1] * m[2]
  c13 = c13 - s16 * m[1] * m[3]
  c22 = c22 - s16 * m[2] * m[2]
  c23 = c23 - s16 * m[2] * m[3]
  c33 = c33 - s16 * m[3] * m[3]
  v = d_max - d_min
  for _ in range(3):
    nv = wp.vec4(
      c00 * v[0] + c01 * v[1] + c02 * v[2] + c03 * v[3],
      c01 * v[0] + c11 * v[1] + c12 * v[2] + c13 * v[3],
      c02 * v[0] + c12 * v[1] + c22 * v[2] + c23 * v[3],
      c03 * v[0] + c13 * v[1] + c23 * v[2] + c33 * v[3],
    )
    nrm = wp.length(nv)
    v = nv / nrm if nrm > wp.float32(1.0e-8) else wp.vec4(0.0, 0.0, 0.0, 0.0)
  return v


@wp.func
def _bc7_m6_color(k: wp.int32, ep0: wp.vec4i, ep1: wp.vec4i) -> wp.vec4:
  """Exact Khronos/DXGI BC7 Mode 6 palette color at 4-bit index `k`."""
  w = (k * 64 + 7) // 15
  iw = 64 - w
  return wp.vec4(
    wp.float32((iw * ep0[0] + w * ep1[0] + 32) >> 6),
    wp.float32((iw * ep0[1] + w * ep1[1] + 32) >> 6),
    wp.float32((iw * ep0[2] + w * ep1[2] + 32) >> 6),
    wp.float32((iw * ep0[3] + w * ep1[3] + 32) >> 6),
  )


@wp.func
def _bc7_m6_best_index(p: wp.vec4, ep0: wp.vec4i, ep1: wp.vec4i) -> wp.int32:
  """Nearest 4-bit BC7 Mode 6 index in `[0, 15]` via line projection + exact neighbor check."""
  e0f = wp.vec4(wp.float32(ep0[0]), wp.float32(ep0[1]), wp.float32(ep0[2]), wp.float32(ep0[3]))
  e1f = wp.vec4(wp.float32(ep1[0]), wp.float32(ep1[1]), wp.float32(ep1[2]), wp.float32(ep1[3]))
  d = e1f - e0f
  denom = wp.dot(d, d)
  if denom <= wp.float32(1.0e-6):
    return wp.int32(0)
  t = wp.clamp(wp.dot(p - e0f, d) / denom, 0.0, 1.0)
  k_mid = wp.int32(wp.clamp(wp.rint(t * wp.float32(15.0)), 0.0, 15.0))
  k_lo = wp.max(k_mid - 1, 0)
  k_hi = wp.min(k_mid + 1, 15)
  best_i = k_lo
  best_err = wp.float32(1.0e30)
  for dk in range(3):
    k = k_lo + dk
    if k <= k_hi:
      diff = p - _bc7_m6_color(k, ep0, ep1)
      err = wp.dot(diff, diff)
      if err < best_err:
        best_err = err
        best_i = k
  return best_i


@wp.func
def _bc7_m6_block_err(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  by: wp.int32,
  bx: wp.int32,
  ep0: wp.vec4i,
  ep1: wp.vec4i,
) -> wp.float32:
  """Sum of squared RGBA errors of a 4x4 block under BC7 Mode 6 endpoints `(ep0, ep1)`."""
  total = wp.float32(0.0)
  for dy in range(4):
    for dx in range(4):
      p = _load_rgba(src, height, width, nch, by * 4 + dy, bx * 4 + dx)
      idx = _bc7_m6_best_index(p, ep0, ep1)
      diff = p - _bc7_m6_color(idx, ep0, ep1)
      total = total + wp.dot(diff, diff)
  return total


@wp.func
def _bc7_m6_refine(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  by: wp.int32,
  bx: wp.int32,
  ep0: wp.vec4i,
  ep1: wp.vec4i,
) -> wp.vec2ui:
  """One 2x2 least-squares refinement step on BC7 Mode 6 endpoints, accepted only if MSE drops."""
  aa = wp.float32(0.0)
  ab = wp.float32(0.0)
  bb = wp.float32(0.0)
  ap = wp.vec4(0.0, 0.0, 0.0, 0.0)
  bp = wp.vec4(0.0, 0.0, 0.0, 0.0)
  err_before = wp.float32(0.0)
  for dy in range(4):
    for dx in range(4):
      p = _load_rgba(src, height, width, nch, by * 4 + dy, bx * 4 + dx)
      idx = _bc7_m6_best_index(p, ep0, ep1)
      diff = p - _bc7_m6_color(idx, ep0, ep1)
      err_before = err_before + wp.dot(diff, diff)
      w = wp.float32((idx * 64 + 7) // 15) * wp.float32(1.0 / 64.0)
      a = wp.float32(1.0) - w
      aa = aa + a * a
      ab = ab + a * w
      bb = bb + w * w
      ap = ap + a * p
      bp = bp + w * p
  det = aa * bb - ab * ab
  if det <= wp.float32(1.0e-5):
    return wp.vec2ui(_pack_ep4(ep0), _pack_ep4(ep1))
  inv_det = wp.float32(1.0) / det
  new0 = wp.vec4(
    wp.clamp((bb * ap[0] - ab * bp[0]) * inv_det, 0.0, 255.0),
    wp.clamp((bb * ap[1] - ab * bp[1]) * inv_det, 0.0, 255.0),
    wp.clamp((bb * ap[2] - ab * bp[2]) * inv_det, 0.0, 255.0),
    wp.clamp((bb * ap[3] - ab * bp[3]) * inv_det, 0.0, 255.0),
  )
  new1 = wp.vec4(
    wp.clamp((aa * bp[0] - ab * ap[0]) * inv_det, 0.0, 255.0),
    wp.clamp((aa * bp[1] - ab * ap[1]) * inv_det, 0.0, 255.0),
    wp.clamp((aa * bp[2] - ab * ap[2]) * inv_det, 0.0, 255.0),
    wp.clamp((aa * bp[3] - ab * ap[3]) * inv_det, 0.0, 255.0),
  )
  nep0 = _quantize_bc7_m6_ep(new0)
  nep1 = _quantize_bc7_m6_ep(new1)
  if _bc7_m6_block_err(src, height, width, nch, by, bx, nep0, nep1) < err_before:
    return wp.vec2ui(_pack_ep4(nep0), _pack_ep4(nep1))
  return wp.vec2ui(_pack_ep4(ep0), _pack_ep4(ep1))


@wp.func
def _pack_bc7_m6_lo(ep0: wp.vec4i, ep1: wp.vec4i) -> wp.uint64:
  """Packs BC7 Mode 6 header (mode bit, 8x7-bit endpoints, P-bit 0) into bits 0..63."""
  lo = wp.uint64(64)
  lo = lo | (wp.uint64(ep0[0] >> 1) << wp.uint64(7))
  lo = lo | (wp.uint64(ep1[0] >> 1) << wp.uint64(14))
  lo = lo | (wp.uint64(ep0[1] >> 1) << wp.uint64(21))
  lo = lo | (wp.uint64(ep1[1] >> 1) << wp.uint64(28))
  lo = lo | (wp.uint64(ep0[2] >> 1) << wp.uint64(35))
  lo = lo | (wp.uint64(ep1[2] >> 1) << wp.uint64(42))
  lo = lo | (wp.uint64(ep0[3] >> 1) << wp.uint64(49))
  lo = lo | (wp.uint64(ep1[3] >> 1) << wp.uint64(56))
  lo = lo | (wp.uint64(ep0[0] & 1) << wp.uint64(63))
  return lo


@wp.kernel
def _encode_bc7_kernel(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  dst: wp.array2d[wp.uint32],
) -> None:
  """Encodes `(height, width, >=3)` uint8 RGBA into `(by, bx * 4)` uint32 BC7 Mode 6 blocks."""
  by, bx = wp.tid()
  base = _load_rgba(src, height, width, nch, by * 4, bx * 4)
  v = _bc7_principal_dir(src, height, width, nch, by, bx, base)
  t_min = wp.float32(1.0e30)
  t_max = wp.float32(-1.0e30)
  p_min = base
  p_max = base
  for dy in range(4):
    for dx in range(4):
      p = _load_rgba(src, height, width, nch, by * 4 + dy, bx * 4 + dx)
      t = wp.dot(p - base, v)
      if t > t_max:
        t_max = t
        p_max = p
      if t < t_min:
        t_min = t
        p_min = p
  ep0 = _quantize_bc7_m6_ep(p_max)
  ep1 = _quantize_bc7_m6_ep(p_min)
  refined = _bc7_m6_refine(src, height, width, nch, by, bx, ep0, ep1)
  ep0 = _unpack_ep4(refined[0])
  ep1 = _unpack_ep4(refined[1])
  idx0 = _bc7_m6_best_index(base, ep0, ep1)
  flip = wp.int32(1) if idx0 >= 8 else wp.int32(0)
  store0 = ep1 if flip != 0 else ep0
  store1 = ep0 if flip != 0 else ep1
  lo = _pack_bc7_m6_lo(store0, store1)
  out0 = (15 - idx0) if flip != 0 else idx0
  hi = wp.uint64(store1[0] & 1) | (wp.uint64(out0 & 7) << wp.uint64(1))
  for dy in range(4):
    for dx in range(4):
      k = dy * 4 + dx
      if k > 0:
        p = _load_rgba(src, height, width, nch, by * 4 + dy, bx * 4 + dx)
        idx = _bc7_m6_best_index(p, ep0, ep1)
        out_k = (15 - idx) if flip != 0 else idx
        hi = hi | (wp.uint64(out_k & 15) << wp.uint64(4 * k))
  out_base = bx * 4
  dst[by, out_base] = wp.uint32(lo & wp.uint64(0xFFFFFFFF))
  dst[by, out_base + 1] = wp.uint32((lo >> wp.uint64(32)) & wp.uint64(0xFFFFFFFF))
  dst[by, out_base + 2] = wp.uint32(hi & wp.uint64(0xFFFFFFFF))
  dst[by, out_base + 3] = wp.uint32((hi >> wp.uint64(32)) & wp.uint64(0xFFFFFFFF))


# Each format's block encoder and the image channels it needs.
_ENCODERS: Final[dict[BCFormat, tuple[wp.Kernel, int]]] = {
  "bc4": (_encode_bc4_kernel, 1),
  "bc5": (_encode_bc5_kernel, 2),
  "bc7": (_encode_bc7_kernel, 3),
}


def _prepare_u8_device_flat(
  img: RawU8Input,
  min_channels: int,
  device: wp.DeviceLike,
) -> tuple[wp.array[wp.uint8, [int]], int, int, int, wp.Device]:
  """Uploads or views `(H, W)` / `(H, W, C)` uint8 input as a flat 1D `wp.uint8` array on
  `device`."""
  dev = wp.get_device(device)
  if isinstance(img, wp.array):
    if img.dtype != wp.uint8:
      raise ValueError(f"GPU BC encoder requires wp.uint8 input, got {img.dtype}")
    shape = tuple(int(d) for d in img.shape)
    if len(shape) == 2:
      h, w, c = shape[0], shape[1], 1
    elif len(shape) == 3:
      h, w, c = shape[0], shape[1], shape[2]
    else:
      raise ValueError(f"GPU BC encoder expects 2D or 3D image, got shape {shape}")
    if c < min_channels:
      raise ValueError(f"GPU BC encoder requires >= {min_channels} channels, got {c}")
    src_dev = img if (img.device == dev and img.is_contiguous) else img.contiguous().to(dev)
    flat = cast("wp.array[wp.uint8, [int]]", src_dev.reshape((-1,)))
    return flat, h, w, c, dev
  arr = np.ascontiguousarray(img, dtype=np.uint8)
  if arr.ndim == 2:
    h, w, c = int(arr.shape[0]), int(arr.shape[1]), 1
  elif arr.ndim == 3:
    h, w, c = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
  else:
    raise ValueError(f"GPU BC encoder expects 2D or 3D image, got shape {arr.shape}")
  if c < min_channels:
    raise ValueError(f"GPU BC encoder requires >= {min_channels} channels, got {c}")
  flat = cast("wp.array[wp.uint8, [int]]", wp.array(arr.reshape(-1), dtype=wp.uint8, device=dev))
  return flat, h, w, c, dev


def encode_level_gpu(
  level: RawU8Input | Level[np.float16],
  fmt: BCFormat,
  *,
  device: wp.DeviceLike = None,
) -> BcDeviceBlocks:
  """The (by, bx * words) uint32 `fmt` blocks of an (h, w, channels) uint8 image, on `device`."""
  image: RawU8Input = level if isinstance(level, wp.array) else cast("RawU8Input", level.astype(np.uint8, copy=False))
  kernel, min_channels = _ENCODERS[fmt]
  flat, h, w, c, dev = _prepare_u8_device_flat(image, min_channels, device)
  by, bx = (h + 3) // 4, (w + 3) // 4
  blocks = wp.empty((by, bx * BLOCK_BYTES[fmt] // 4), dtype=wp.uint32, device=dev)
  wp.launch(kernel, dim=(by, bx), inputs=[flat, h, w, c], outputs=[blocks], device=dev)
  return blocks


def encode_chain_gpu(
  levels: Sequence[RawU8Input | Level[np.float16]],
  fmt: BCFormat,
  *,
  device: wp.DeviceLike = None,
) -> list[BcDeviceBlocks]:
  """Encodes every mip level of `levels` directly into packed uint32 BC blocks on `device`."""
  return [encode_level_gpu(lv, fmt, device=device) for lv in levels]
