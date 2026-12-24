"""Radiance RGBE (`.hdr`) images: header and run-length decoding to linear float32."""

from __future__ import annotations

import math
import os
import re
from typing import Final

import numpy as np

from raywarp.scene.images import files, loops

# Bytes read for the header (64 KiB [bytes]).
_HEADER_BYTES: Final = 65536


def _parse_header(data: bytes, path: str) -> tuple[int, int, int, float]:
  """(height, width, offset of the pixel data, exposure) of the Radiance .hdr bytes `data`."""
  if not data.startswith(b"#?"):
    raise ValueError(f"{path}: not a Radiance .hdr file (missing '#?' signature)")
  match_end = re.search(rb"\r?\n\r?\n", data)
  if match_end is None:
    raise ValueError(f"{path}: truncated .hdr header")
  header_end = match_end.end()
  header_lines = data[:header_end].splitlines()
  formats = [line.removeprefix(b"FORMAT=").strip() for line in header_lines if line.startswith(b"FORMAT=")]
  if not formats or any(value != b"32-bit_rle_rgbe" for value in formats):
    raise ValueError(f"{path}: .hdr FORMAT must be '32-bit_rle_rgbe'; XYZE and other encodings are unsupported")
  exposure = 1.0
  for line in header_lines:
    if line.startswith(b"EXPOSURE="):
      raw_exp = line.removeprefix(b"EXPOSURE=").strip()
      try:
        val = float(raw_exp)
      except ValueError:
        raise ValueError(f"{path}: invalid .hdr EXPOSURE value {raw_exp!r}") from None
      if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{path}: .hdr EXPOSURE must be finite and positive, got {val}")
      exposure *= val
  if not math.isfinite(exposure) or exposure <= 0.0:
    raise ValueError(f"{path}: .hdr accumulated EXPOSURE must be finite and positive, got {exposure}")
  pos = header_end
  while True:
    try:
      resolution_end = data.index(b"\n", pos)
    except ValueError:
      raise ValueError(f"{path}: truncated .hdr header") from None
    res_line = data[pos:resolution_end].strip()
    pos = resolution_end + 1
    if res_line:
      break
  match = re.fullmatch(rb"-Y\s+(\d+)\s+\+X\s+(\d+)", res_line)
  if match is None:
    raise ValueError(f"{path}: only '-Y H +X W' oriented .hdr files are supported")
  height, width = int(match.group(1)), int(match.group(2))
  if height <= 0 or width <= 0:
    raise ValueError(f"{path}: .hdr dimensions must be positive, got {height} x {width}")
  return height, width, pos, exposure


def size(path: str) -> tuple[int, int]:
  """(height, width) of a Radiance .hdr file (reads its first 64 KiB)."""
  height, width, _, _ = _parse_header(files.read(path, _HEADER_BYTES), path)
  return height, width


def read_hdr(path: str | os.PathLike[str]) -> np.ndarray[[int, int, 3], np.dtype[np.float32]]:
  """Reads a Radiance RGBE (.hdr) file as float32 (height, width, 3) linear radiance.

  Raises:
    ValueError: if the file is not a '-Y H +X W' oriented RGBE file or its pixel data is
      truncated or malformed.
  """
  name = os.fspath(path)
  data = files.read(name)
  height, width, pos, exposure = _parse_header(data, name)
  scale = np.ldexp(1.0, np.arange(256) - 136)  # by exponent byte
  scale[0] = 0.0
  try:
    return loops.read_rgbe(data, pos, height, width, (scale / exposure).astype(np.float32))
  except ValueError as e:
    raise ValueError(f"{name}: {e}") from None
