"""Test-only NumPy BC4/BC5/BC7 decoders for PSNR verification of Warp GPU BC encoders."""

from __future__ import annotations

from typing import Final

import numpy as np

# Exact Khronos / DXGI BC7 4-bit interpolation weights (mode 6).
_BC7_WEIGHTS4: Final = np.array([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64], dtype=np.int32)


def _from_blocks(blocks: np.ndarray, height: int, width: int, by: int, bx: int) -> np.ndarray:
  """Reassembles `(by * bx, 16, C)` blocks back into `(height, width, C)` uint8."""
  c = blocks.shape[2]
  img = blocks.reshape(by, bx, 4, 4, c).transpose(0, 2, 1, 3, 4).reshape(by * 4, bx * 4, c)
  return np.ascontiguousarray(img[:height, :width, :])


def decode_bc4(data: np.ndarray, height: int, width: int) -> np.ndarray:
  """Decodes a flat 1D uint8 BC4 block buffer back into `(height, width)` uint8."""
  by, bx = (height + 3) // 4, (width + 3) // 4
  raw = np.asarray(data, dtype=np.uint8).reshape(by * bx, 8)
  e0 = raw[:, 0].astype(np.int32)
  e1 = raw[:, 1].astype(np.int32)
  n = raw.shape[0]
  pal = np.empty((n, 8), dtype=np.int32)
  gt = e0 > e1
  pal[:, 0] = e0
  pal[:, 1] = e1
  for k in range(6):
    pal[:, 2 + k] = ((6 - k) * e0 + (1 + k) * e1 + 3) // 7
  if np.any(~gt):
    le = ~gt
    for k in range(4):
      pal[le, 2 + k] = ((4 - k) * e0[le] + (1 + k) * e1[le] + 2) // 5
    pal[le, 6] = 0
    pal[le, 7] = 255
  bits = np.zeros(n, dtype=np.uint64)
  for b in range(6):
    bits = np.bitwise_or(bits, np.left_shift(raw[:, 2 + b].astype(np.uint64), 8 * b))
  shifts = (np.arange(16).astype(np.uint64) * 3)[None, :]
  idx = np.bitwise_and(np.right_shift(bits[:, None], shifts), 7).astype(np.int32)
  ar = np.arange(n)[:, None]
  decoded = pal[ar, idx].astype(np.uint8)
  return _from_blocks(decoded[:, :, None], height, width, by, bx)[:, :, 0]


def decode_bc5(data: np.ndarray, height: int, width: int) -> np.ndarray:
  """Decodes a flat 1D uint8 BC5 block buffer back into `(height, width, 2)` uint8."""
  by, bx = (height + 3) // 4, (width + 3) // 4
  raw = np.asarray(data, dtype=np.uint8).reshape(by * bx, 16)
  c0 = decode_bc4(raw[:, :8].reshape(-1), height, width)
  c1 = decode_bc4(raw[:, 8:].reshape(-1), height, width)
  return np.stack([c0, c1], axis=-1)


def reconstruct_bc5_normal(rg_u8: np.ndarray) -> np.ndarray:
  """Reconstructs unit tangent-space normals `(H, W, 3)` float32 in `[-1, 1]` from BC5 XY uint8."""
  xy = rg_u8.astype(np.float32) * (2.0 / 255.0) - 1.0
  nx = xy[..., 0]
  ny = xy[..., 1]
  nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.0))
  return np.stack([nx, ny, nz], axis=-1)


def decode_bc7(data: np.ndarray, height: int, width: int) -> np.ndarray:
  """Decodes a flat 1D uint8 BC7 Mode 6 block buffer back into `(height, width, 4)` uint8."""
  by, bx = (height + 3) // 4, (width + 3) // 4
  raw = np.asarray(data, dtype=np.uint8).reshape(by * bx, 16)
  n = raw.shape[0]
  lo = np.zeros(n, dtype=np.uint64)
  hi = np.zeros(n, dtype=np.uint64)
  for b in range(8):
    lo = np.bitwise_or(lo, np.left_shift(raw[:, b].astype(np.uint64), 8 * b))
    hi = np.bitwise_or(hi, np.left_shift(raw[:, 8 + b].astype(np.uint64), 8 * b))
  q0 = np.empty((n, 4), dtype=np.int32)
  q1 = np.empty((n, 4), dtype=np.int32)
  bit = 7
  for ch in range(4):
    q0[:, ch] = np.bitwise_and(np.right_shift(lo, bit), 127).astype(np.int32)
    bit += 7
    q1[:, ch] = np.bitwise_and(np.right_shift(lo, bit), 127).astype(np.int32)
    bit += 7
  p0 = np.bitwise_and(np.right_shift(lo, 63), 1).astype(np.int32)
  p1 = np.bitwise_and(hi, 1).astype(np.int32)
  ep0 = np.bitwise_or(np.left_shift(q0, 1), p0[:, None])
  ep1 = np.bitwise_or(np.left_shift(q1, 1), p1[:, None])
  idx = np.empty((n, 16), dtype=np.int32)
  idx[:, 0] = np.bitwise_and(np.right_shift(hi, 1), 7).astype(np.int32)
  for k in range(1, 16):
    idx[:, k] = np.bitwise_and(np.right_shift(hi, 4 * k), 15).astype(np.int32)
  w = _BC7_WEIGHTS4[idx][:, :, None]
  decoded = np.right_shift((64 - w) * ep0[:, None, :] + w * ep1[:, None, :] + 32, 6).astype(np.uint8)
  return _from_blocks(decoded, height, width, by, bx)
