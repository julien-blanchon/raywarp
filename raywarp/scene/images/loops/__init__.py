"""The compiled host loops of a scene load (`loops.cpp`): the mips of 8-bit normal maps, the
reduction of 8-bit images, Radiance .hdr scanlines and the hash of large arrays.

NumPy needs several passes over memory for each; these take one, and release the GIL. They are the
only implementation: importing this package without the library its source describes raises. (Cache
keys that name `raywarp.scene.images` cover this code: `cache.code_version`.)
"""

from __future__ import annotations

import ctypes
import hashlib
import itertools
from pathlib import Path
from typing import Final

import numpy as np

SOURCE: Final = Path(__file__).with_name("loops.cpp")
# What tools/native/hook.py builds. Not named .so or .pyd: Python would take it for a module.
LIBRARY: Final = SOURCE.with_suffix(".bin")
_BUILD: Final = "install raywarp again (`uv sync --reinstall-package raywarp`, `pip install .`)"
# Bytes below which `content` is the array itself: hashing them all costs about 1 us, and XXH3 is
# weak on inputs of up to 240 bytes (related ones collide more often than chance).
_SMALL: Final = 1024

type _Codes = np.ndarray[tuple[int, ...], np.dtype[np.uint8]]
type _Floats = np.ndarray[tuple[int, ...], np.dtype[np.float32]]
type _Image[T: np.generic] = np.ndarray[tuple[int, int, int], np.dtype[T]]


def load(library: Path, source: Path) -> ctypes.CDLL:
  """`library`, compiled from the present `source`.

  Raises:
    ImportError: when it is missing, does not load, or was compiled from another version.
  """
  if not library.is_file():
    raise ImportError(f"raywarp's compiled loops are missing ({library}): {_BUILD}")
  try:
    lib = ctypes.CDLL(str(library))
  except OSError as e:
    raise ImportError(f"raywarp's compiled loops do not load ({e}): {_BUILD}") from e
  lib.rw_source.restype = ctypes.c_char_p
  if lib.rw_source().decode() != hashlib.sha256(source.read_bytes()).hexdigest():
    raise ImportError(f"raywarp's compiled loops ({library}) are from another version of {source.name}: {_BUILD}")
  size, codes, floats = ctypes.c_int64, _array(np.uint8), _array(np.float32)
  codes_out, floats_out = _array(np.uint8, out=True), _array(np.float32, out=True)
  shape = [size, size, size]
  for name, arguments in {
    "rw_normal_mips": [codes, *shape, size, codes_out],
    "rw_unit_normals": [codes, *shape, size, codes_out, floats_out],
    "rw_reduce_u8": [codes, *shape, size, floats, size, ctypes.c_void_p, ctypes.c_float, codes_out],
    "rw_read_rgbe": [codes, size, size, size, size, floats, floats_out, ctypes.POINTER(size)],
    "rw_xxh3": [codes, size, codes_out],
  }.items():
    getattr(lib, name).argtypes = arguments
  lib.rw_xxh3.restype = None
  return lib


def _array(dtype: type[np.generic], *, out: bool = False) -> type:
  """The ctypes argument of a contiguous array (writable for `out`), checked at each call."""
  return np.ctypeslib.ndpointer(dtype=np.dtype(dtype), flags=("C_CONTIGUOUS", "WRITEABLE") if out else ("C_CONTIGUOUS",))


_LIB: Final = load(LIBRARY, SOURCE)


def _checked(code: int) -> None:
  """Raises MemoryError for the return code of a call that ran out of memory."""
  if code:
    raise MemoryError("raywarp's compiled loops: out of memory")


def _shape(image: _Image[np.uint8], channels: tuple[int, ...]) -> tuple[int, int, int]:
  """(h, w, c) of an image with texels and one of these channel counts.

  Raises:
    ValueError: for another shape.
  """
  if image.ndim != 3 or 0 in image.shape or image.shape[2] not in channels:
    raise ValueError(f"an image is (height, width, one of {channels} channels) and not empty, got {image.shape}")
  return image.shape


def _levels(h: int, w: int) -> list[tuple[int, int]]:
  """(height, width) of every mip level, down to 1 x 1."""
  return [(max(1, h >> k), max(1, w >> k)) for k in range(max(h, w).bit_length())]


def _split[T: np.generic](flat: np.ndarray[tuple[int], np.dtype[T]], shapes: list[tuple[int, int]], c: int) -> list[_Image[T]]:
  """The (h, w, c) levels written one after the other in `flat`."""
  ends = itertools.accumulate(h * w * c for h, w in shapes)
  return [flat[end - h * w * c : end].reshape(h, w, c) for (h, w), end in zip(shapes, ends, strict=True)]


def normal_mips(base: _Image[np.uint8]) -> list[_Image[np.uint8]]:
  """The mip levels after `base` of an 8-bit tangent-space normal map whose first three channels
  store (n + 1) / 2: its vectors averaged in float32 from level 0, not renormalised."""
  h, w, c = _shape(base, (3, 4))
  shapes = _levels(h, w)[1:]
  out = np.empty(sum(a * b * c for a, b in shapes), np.uint8)
  _checked(_LIB.rw_normal_mips(np.ascontiguousarray(base), h, w, c, len(shapes) + 1, out))
  return _split(out, shapes, c)


def unit_normals(base: _Image[np.uint8]) -> tuple[list[_Image[np.uint8]], list[_Image[np.float32]]]:
  """Every mip level of an 8-bit normal map as unit normals: the (h, w, 2) codes of their X and Y,
  and the (h, w, 1) slope variance that the length lost by averaging stood for."""
  h, w, c = _shape(base, (3, 4))
  shapes = _levels(h, w)
  texels = sum(a * b for a, b in shapes)
  codes, spread = np.empty(2 * texels, np.uint8), np.empty(texels, np.float32)
  _checked(_LIB.rw_unit_normals(np.ascontiguousarray(base), h, w, c, len(shapes), codes, spread))
  return _split(codes, shapes, 2), _split(spread, shapes, 1)


def reduce_u8(  # noqa: PLR0913 (keyword-only tables)
  image: _Image[np.uint8], factor: int, *, decode: _Floats, color: int, encode: _Codes | None, power: float
) -> _Image[np.uint8]:
  """`image` averaged over `factor` x `factor` boxes, its last row and column repeated: channel k
  decoded with the 256 values `decode[k]`, the first `color` channels encoded with the 65,536 codes
  of `encode` (None: raised to `power`)."""
  h, w, c = _shape(image, (1, 2, 3, 4))
  if factor < 1 or decode.shape != (c, 256) or (encode is not None and encode.shape != (65536,)):
    raise ValueError("reduce_u8 takes a factor of at least 1, 256 values per channel and 65,536 codes")
  out = np.empty((-(-h // factor), -(-w // factor), c), np.uint8)
  table = None if encode is None else np.ascontiguousarray(encode, np.uint8)
  codes = None if table is None else table.ctypes.data
  _checked(_LIB.rw_reduce_u8(np.ascontiguousarray(image), h, w, c, factor, decode, color, codes, power, out))
  return out


# What `rw_read_rgbe` finds wrong with a scanline, by return code.
_RGBE_ERRORS: Final = {
  2: "truncated run-length data in scanline {}",
  3: "bad run-length data in scanline {}",
  4: "scanline {} width does not match the header",
  5: "truncated pixel data in scanline {}",
}


def read_rgbe(data: bytes, start: int, height: int, width: int, scale: _Floats) -> _Image[np.float32]:
  """The (height, width, 3) linear radiance of the RGBE scanlines (flat or run-length encoded) at
  `data[start:]`; `scale`: the 256 factors of an exponent byte.

  Raises:
    ValueError: when they are truncated or malformed.
  """
  if height < 1 or width < 1 or not 0 <= start <= len(data) or scale.shape != (256,):
    raise ValueError(f"no {height} x {width} scanlines at byte {start} of {len(data)}")
  out = np.empty((height, width, 3), np.float32)
  line = ctypes.c_int64()
  code = _LIB.rw_read_rgbe(np.frombuffer(data, np.uint8), len(data), start, height, width, scale, out, ctypes.byref(line))
  if code in _RGBE_ERRORS:
    raise ValueError(_RGBE_ERRORS[code].format(line.value))
  _checked(code)
  return out


def content(array: np.ndarray) -> bytes:
  """What a digest hashes for a contiguous `array`: its bytes when they are few, else their XXH3
  128-bit hash (15 times faster than hashing them with blake2b; not cryptographic: for keys of our
  own data). Its dtype and shape are the caller's to hash."""
  if array.nbytes <= _SMALL:
    return array.tobytes()
  data = array.reshape(-1).view(np.uint8)
  out = np.empty(16, np.uint8)
  _LIB.rw_xxh3(data, data.size, out)
  return out.tobytes()
