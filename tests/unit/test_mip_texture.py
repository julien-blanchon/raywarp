"""`MipTexture2D`: the CUDA driver calls of every texel format, recorded without a GPU."""

from __future__ import annotations

import contextlib
import ctypes
from typing import Final

import numpy as np
import pytest
import warp as wp

from raywarp.core.pipeline.textures import _cuda_driver as cuda
from raywarp.core.pipeline.textures import mip_texture
from raywarp.core.pipeline.textures.mip_texture import MipTexture2D

ADDRESS: Final = (wp.TextureAddressMode.WRAP, wp.TextureAddressMode.CLAMP)
HOST: Final = 1  # CU_MEMORYTYPE_HOST
NORMALIZED, SRGB = 0x02, 0x10  # CU_TRSF_*


class _FakeCuda:
  """The CUDA driver and Warp's native runtime, recording their calls."""

  def __init__(self) -> None:
    self.arrays: list[tuple[int, ...]] = []
    self.copies: list[tuple[int, ...]] = []
    self.objects: list[tuple[int, tuple[int, ...] | None]] = []
    self.freed: list[int] = []
    self.core: _FakeCuda = self

  def cuMipmappedArrayCreate(self, out, desc, nlevel) -> int:
    d = desc._obj
    self.arrays.append((d.Width, d.Height, d.Format, d.NumChannels, nlevel))
    out._obj.value = 0x1000
    return 0

  def cuMipmappedArrayGetLevel(self, out, array, level) -> int:
    assert array == 0x1000
    out._obj.value = 0x2000 + level
    return 0

  def cuMemcpy2DAsync_v2(self, copy, _stream) -> int:
    c = copy._obj
    self.copies.append((c.srcMemoryType, c.dstArray, c.WidthInBytes, c.Height))
    return 0

  def cuTexObjectCreate(self, out, _resource, texture, view) -> int:
    v = None if view is None else view._obj
    self.objects.append((texture._obj.flags, v and (v.format, v.width, v.height, v.lastMipmapLevel)))
    out._obj.value = 0x9000
    return 0

  def wp_texture_object_destroy_device(self, _context, handle) -> None:
    self.freed.append(handle)

  def wp_texture_destroy_device(self, _context, handle, is_mipmapped) -> None:
    assert is_mipmapped
    self.freed.append(handle)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> _FakeCuda:
  driver = _FakeCuda()
  monkeypatch.setattr(cuda, "cuda_driver", lambda: driver)
  monkeypatch.setattr(mip_texture, "warp_runtime", lambda **_: driver)
  monkeypatch.setattr(mip_texture, "stream_handle", lambda _stream: 0)
  monkeypatch.setattr(wp, "get_stream", lambda _device: None)
  return driver


class _Device:
  """A CUDA device without a GPU."""

  is_cuda = True
  context: None = None
  context_guard = contextlib.nullcontext()


def _texels(dtype: type[np.generic], channels: int) -> list[np.ndarray]:
  return [np.zeros((h, w, channels), dtype) for h, w in ((4, 8), (2, 4), (1, 2), (1, 1))]


@pytest.mark.parametrize(
  ("dtype", "channels", "srgb8", "array_format", "texel_bytes"),
  [
    (np.uint8, 2, False, 0x01, 2),
    (np.uint8, 4, True, 0x01, 4),
    (np.float16, 4, False, 0x10, 8),
    (np.float32, 4, False, 0x20, 16),
  ],
)
def test_plain_texels(fake: _FakeCuda, dtype, channels: int, srgb8: bool, array_format: int, texel_bytes: int) -> None:
  tex = MipTexture2D(_texels(dtype, channels), address=ADDRESS, device=_Device(), srgb8=srgb8)  # pyrefly: ignore[bad-argument-type]
  assert fake.arrays == [(8, 4, array_format, channels, 4)]
  assert fake.copies == [(HOST, 0x2000 + i, w * texel_bytes, h) for i, (h, w) in enumerate(((4, 8), (2, 4), (1, 2), (1, 1)))]
  assert fake.objects == [(NORMALIZED | SRGB if srgb8 else NORMALIZED, None)]
  assert tex.device_bytes == (32 + 8 + 2 + 1) * texel_bytes
  warp_fields = set(vars(wp.Texture2D(np.zeros((4, 4, 4), np.uint8), device="cpu")))
  assert warp_fields <= set(vars(tex)), sorted(warp_fields - set(vars(tex)))
  tex.__del__()  # Warp's destructor
  assert fake.freed == [0x9000, 0x1000]


def test_blocks_from_the_device_and_from_the_disk_cache(fake: _FakeCuda) -> None:
  """BC7 blocks: one array element of four words per block, sampled through a resource view."""
  on_device = [wp.zeros((n, n * 4), dtype=wp.uint32, device="cpu") for n in (4, 2, 1)]
  in_file = [np.zeros(n * n * 16, np.uint8) for n in (4, 2, 1)]
  for levels in (on_device, in_file):
    tex = MipTexture2D(levels, address=ADDRESS, device=_Device(), srgb8=True, compression="bc7", size=(16, 16))  # pyrefly: ignore[bad-argument-type]
    assert tex.device_bytes == 21 * 16
    assert (tex.width, tex.height, tex.num_channels) == (16, 16, 4)
  assert fake.arrays == [(4, 4, 0x03, 4, 3)] * 2
  assert fake.copies == [(HOST, 0x2000 + i, n * 16, n) for i, n in enumerate((4, 2, 1))] * 2
  assert fake.objects == [(NORMALIZED | SRGB, (0x22, 16, 16, 2))] * 2


def test_levels_of_another_size_raise(fake: _FakeCuda) -> None:
  with pytest.raises(ValueError, match="mip level 1 takes"):
    MipTexture2D([np.zeros((4, 4, 1), np.uint8)] * 2, address=ADDRESS, device=_Device())  # pyrefly: ignore[bad-argument-type]
  with pytest.raises(ValueError, match="multiples of 4"):
    MipTexture2D([np.zeros(32, np.uint8)], address=ADDRESS, device=_Device(), compression="bc7", size=(6, 4))  # pyrefly: ignore[bad-argument-type]


def test_a_cpu_texture_takes_the_given_levels() -> None:
  levels = [np.full((h, w, 4), i, np.float32) for i, (h, w) in enumerate(((4, 8), (2, 4), (1, 2), (1, 1)))]
  cpu = wp.get_device("cpu")
  tex = MipTexture2D(levels, address=ADDRESS, device=cpu)
  tex.write_level(2, np.full((1, 2, 4), 7.0, np.float32))
  got = [
    wp.array(ptr=p, shape=lv.shape, dtype=float, device=cpu).numpy() for p, lv in zip(tex._mip_host_ptrs, levels, strict=True)
  ]
  assert [float(a.max()) for a in got] == [0.0, 1.0, 7.0, 3.0]
  with pytest.raises(ValueError, match="need a CUDA device"):
    MipTexture2D([levels[3]], address=ADDRESS, device=cpu, srgb8=True)


def test_driver_structures_match_cuda_h() -> None:
  """Sizes and offsets of the 64-bit cuda.h structures."""
  for struct, size in (
    (cuda.Array3DDesc, 40),
    (cuda.Memcpy2D, 128),
    (cuda.ResourceDesc, 144),
    (cuda.TextureDesc, 104),
    (cuda.ResourceViewDesc, 112),
  ):
    assert ctypes.sizeof(struct) == size, struct
  assert (cuda.Array3DDesc.Format.offset, cuda.Array3DDesc.NumChannels.offset) == (24, 28)
  assert (cuda.Memcpy2D.srcHost.offset, cuda.Memcpy2D.dstHost.offset, cuda.Memcpy2D.WidthInBytes.offset) == (24, 80, 112)
  assert (cuda.ResourceDesc.handle.offset, cuda.ResourceDesc.flags.offset) == (8, 136)
  assert (cuda.ResourceViewDesc.width.offset, cuda.ResourceViewDesc.lastMipmapLevel.offset) == (8, 36)
