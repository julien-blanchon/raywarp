"""The compiled loops of a scene load (`raywarp.scene.images.loops`) against small NumPy versions
kept here: bit-equal results on every shape, and damaged or missing input refused."""

from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path

import numpy as np
import pytest

from raywarp.core.pipeline.textures import formats
from raywarp.scene.images import loops, mips
from raywarp.scene.images.hdr import read_hdr

SHAPES = [(1, 1), (1, 2), (1, 7), (5, 1), (2, 2), (3, 3), (4, 6), (5, 8), (8, 5), (7, 9), (33, 64), (64, 31)]
CHANNELS = [1, 2, 3, 4]


def _texels(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
  return np.random.default_rng(seed).integers(0, 256, shape).astype(np.uint8)


def _area_sum(x: np.ndarray, axis: int, half: int) -> tuple[np.ndarray, int]:
  """The unnormalised halving of one axis: pairs, or three texels weighted n - i, n, i + 1."""
  size = x.shape[axis]
  if size == half:
    return x, 1
  x = np.moveaxis(x, axis, 0)
  if size % 2 == 0:
    return np.moveaxis(x[0::2] + x[1::2], 0, axis), 2
  i = np.arange(half).astype(x.dtype).reshape(-1, *[1] * (x.ndim - 1))
  total = x[0:-1:2] * (half - i) + x[1::2] * half + x[2::2] * (i + 1)
  return np.moveaxis(total, 0, axis), size


def _halve(x: np.ndarray, w: int, h: int) -> np.ndarray:
  """float32: pair averages along x then y, one division of the area sum where a size is odd."""
  sums, a = _area_sum(x, 1, w)
  if (a == 2 or a == 1) and (x.shape[0] == h or x.shape[0] % 2 == 0):
    sums, b = _area_sum(sums * 0.5 if a == 2 else sums, 0, h)
    return sums * 0.5 if b == 2 else sums
  sums, b = _area_sum(sums, 0, h)
  return sums / (a * b)


def _sizes(shape: tuple[int, int]) -> list[tuple[int, int]]:
  """(height, width) of every level."""
  return [(h, w) for w, h, _ in formats.level_shapes(shape[1], shape[0])]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("c", [3, 4])
def test_normal_mips(shape: tuple[int, int], c: int) -> None:
  base = _texels((*shape, c))
  vec = base.astype(np.float32) * (1.0 / 255.0)
  vec[..., :3] = vec[..., :3] * 2.0 - 1.0
  sizes = _sizes(shape)[1:]
  for level, (h, w) in zip(loops.normal_mips(base), sizes, strict=True):
    vec = _halve(vec, w, h)
    unit = vec.copy()
    unit[..., :3] = unit[..., :3] * 0.5 + 0.5
    np.testing.assert_array_equal(level, np.rint(unit * 255.0).clip(0, 255).astype(np.uint8))
  # Any memory layout: a slice of a wider image.
  flipped = zip(loops.normal_mips(base[:, ::-1]), loops.normal_mips(base[:, ::-1].copy()), strict=True)
  assert all(np.array_equal(a, b) for a, b in flipped)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("c", [3, 4])
def test_unit_normals(shape: tuple[int, int], c: int) -> None:
  base = _texels((*shape, c))
  base[0, 0] = 127  # nearly no length
  got = formats.unit_normals(base)
  vec = base[..., :3].astype(np.float32) * (2.0 / 255.0) - 1.0
  for codes, spread, (h, w) in zip(got.levels, got.spread, _sizes(shape), strict=True):
    vec = _halve(vec, w, h)
    x, y, z = np.moveaxis(vec, 2, 0)
    length = np.sqrt(x * x + y * y + z * z)
    xy = vec[..., :2] * (127.5 / np.maximum(length, 1.0e-6))[..., None]
    np.testing.assert_array_equal(codes, (xy + 128.0).astype(np.uint8))
    seen = np.clip(length + 2.0 / 255.0, 1.0e-3, 1.0)
    np.testing.assert_array_equal(spread, np.minimum((1.0 - seen) / seen, 1.0))


@pytest.mark.parametrize("transfer", ["linear", "srgb", 1.8, 2.0, 2.2])
@pytest.mark.parametrize("c", CHANNELS)
def test_reduce_u8(c: int, transfer: mips.Transfer) -> None:
  """Boxes that fit and boxes that do not (the last row and column repeated), strips included."""
  for h, w, factor in [(1, 1, 2), (1, 9, 4), (9, 1, 2), (8, 8, 2), (7, 10, 3), (33, 65, 8), (3, 5, 16)]:
    image = _texels((h, w, c))
    ph, pw = mips.ceil_div(h, factor) * factor, mips.ceil_div(w, factor) * factor
    padded = np.pad(image, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
    unit = (padded / 255.0).astype(np.float32)
    lut = mips.decode_lut(transfer)
    linear = unit if lut is None else lut[padded]
    if c in (2, 4):
      linear[..., -1] = unit[..., -1]
    rows = sum((linear[k::factor] for k in range(1, factor)), linear[0::factor])
    cells = sum((rows[:, k::factor] for k in range(1, factor)), rows[:, 0::factor])
    expected = mips.encode_u8(cells * (1.0 / factor**2), transfer=transfer)
    np.testing.assert_array_equal(mips.reduce_u8(image, factor, transfer=transfer), expected)


def _run_lengths(line: np.ndarray) -> bytes:
  """A (w, 4) scanline, run-length encoded: its first half as runs of its first value."""
  w = len(line)
  out = bytearray([2, 2, w >> 8, w & 255])
  for plane in line.T:
    for x in range(0, w, 100):
      part = plane[x : x + 100].tobytes()
      out += bytes([128 + len(part), part[0]]) if len(set(part)) == 1 else bytes([len(part)]) + part
  return bytes(out)


def _hdr(path: Path, width: int, height: int, body: bytes, exposure: float = 1.0) -> str:
  head = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\nEXPOSURE={exposure}\n\n-Y {height} +X {width}\n"
  path.write_bytes(head.encode() + body)
  return str(path)


@pytest.mark.parametrize("width", [1, 7, 8, 300])
def test_read_hdr(tmp_path: Path, width: int) -> None:
  """Flat and run-length scanlines, in one file where the width allows both."""
  rgbe = _texels((5, width, 4))
  rgbe[1] = rgbe[1, 0]
  rgbe[2, :, 3] = 0  # exponent 0: black
  rgbe[:, 0, 0] = 9  # (no flat line that starts like a run-length one)
  body = b"".join(_run_lengths(line) if width >= 8 and y % 2 else line.tobytes() for y, line in enumerate(rgbe))
  scale = (np.ldexp(1.0, rgbe[..., 3].astype(int) - 136) / 1.7).astype(np.float32) * (rgbe[..., 3] > 0)
  got = read_hdr(_hdr(tmp_path / "a.hdr", width, 5, body, exposure=1.7))
  np.testing.assert_array_equal(got, rgbe[..., :3].astype(np.float32) * scale[..., None].astype(np.float32))


def test_damaged_hdr(tmp_path: Path) -> None:
  """Every truncation is refused; no changed byte reads outside the file or the scanline."""
  body = b"".join(_run_lengths(line) for line in _texels((3, 16, 4)))
  data = np.frombuffer(body, np.uint8)
  scale = np.ones(256, np.float32)
  for n in range(len(body)):
    with pytest.raises(ValueError, match=r"scanline [012]"):
      loops.read_rgbe(body[:n], 0, 3, 16, scale)
  rng = np.random.default_rng(5)
  for _ in range(2000):
    broken = data.copy()
    broken[rng.integers(0, len(data), 3)] = rng.integers(0, 256, 3)
    try:
      assert loops.read_rgbe(broken.tobytes(), 0, 3, 16, scale).shape == (3, 16, 3)
    except ValueError as e:
      assert "scanline" in str(e)
  with pytest.raises(ValueError, match=r"a\.hdr: truncated pixel data in scanline 0"):
    read_hdr(_hdr(tmp_path / "a.hdr", 4, 4, b""))
  with pytest.raises(ValueError, match=r"a\.hdr: scanline 0 width does not match the header"):
    read_hdr(_hdr(tmp_path / "a.hdr", 9, 1, bytes([2, 2, 0, 8, 0])))


def test_bad_images_are_refused() -> None:
  """The C++ never sees an empty image, a channel count it does not know or another dtype."""
  for shape in [(0, 4, 3), (4, 0, 3), (4, 4, 0), (4, 4, 2), (4, 4, 5)]:
    for loop in (loops.normal_mips, loops.unit_normals):
      with pytest.raises(ValueError, match="not empty"):
        loop(np.zeros(shape, np.uint8))
  with pytest.raises(ValueError, match="not empty"):
    mips.reduce_u8(np.zeros((4, 4, 5), np.uint8), 2, transfer="srgb")
  with pytest.raises(ctypes.ArgumentError):
    loops.normal_mips(np.zeros((4, 4, 3), np.float32))  # pyrefly: ignore[bad-argument-type]


def test_content() -> None:
  """Few bytes are themselves; more are their XXH3-128 (this vector is from the system libxxhash),
  the same for any array of these bytes."""
  assert loops.content(np.arange(4).astype(np.uint8)) == bytes(range(4))
  assert loops.content(np.zeros((0, 3), np.float32)) == b""
  data = np.arange(1 << 20).astype(np.uint32)
  assert loops.content(data).hex() == "d99178928f9a5460d98a04a884dec370"
  assert loops.content(data.reshape(1024, -1)) == loops.content(data) == loops.content(data.view("<f4,<f4"))
  data[12345] ^= 1
  assert loops.content(data).hex() != "d99178928f9a5460d98a04a884dec370"


def test_a_missing_or_stale_library_says_what_to_do(tmp_path: Path) -> None:
  with pytest.raises(ImportError, match=r"missing.*reinstall-package raywarp"):
    loops.load(tmp_path / "loops.bin", loops.SOURCE)
  (tmp_path / "loops.bin").write_bytes(b"not a library")
  with pytest.raises(ImportError, match=r"do not load.*reinstall-package raywarp"):
    loops.load(tmp_path / "loops.bin", loops.SOURCE)
  edited = tmp_path / "loops.cpp"
  edited.write_bytes(loops.SOURCE.read_bytes() + b"\n")
  with pytest.raises(ImportError, match=r"another version of loops\.cpp.*reinstall-package raywarp"):
    loops.load(loops.LIBRARY, edited)
  assert loops.load(loops.LIBRARY, loops.SOURCE).rw_source().decode() == hashlib.sha256(loops.SOURCE.read_bytes()).hexdigest()
