"""The CUDA driver calls that make and fill a texture, with their structures (cuda.h)."""

from __future__ import annotations

import ctypes
import functools
import sys
from typing import Final

# cuda.h: CUresourcetype, CUfilter_mode, CUaddress_mode, CU_TRSF_*, CUmemorytype.
_RESOURCE_MIPMAPPED_ARRAY: Final = 1
_FILTER_LINEAR: Final = 1
_ADDRESS_CLAMP: Final = 1
_TRSF_NORMALIZED_COORDINATES: Final = 0x02
TRSF_SRGB: Final = 0x10
_MEMORY_HOST: Final = 1
_MEMORY_DEVICE: Final = 2
_MEMORY_ARRAY: Final = 3


class Array3DDesc(ctypes.Structure):
  """CUDA_ARRAY3D_DESCRIPTOR."""

  _fields_ = (
    ("Width", ctypes.c_size_t),
    ("Height", ctypes.c_size_t),
    ("Depth", ctypes.c_size_t),
    ("Format", ctypes.c_uint),
    ("NumChannels", ctypes.c_uint),
    ("Flags", ctypes.c_uint),
  )


class Memcpy2D(ctypes.Structure):
  """CUDA_MEMCPY2D (64-bit layout)."""

  _fields_ = (
    ("srcXInBytes", ctypes.c_size_t),
    ("srcY", ctypes.c_size_t),
    ("srcMemoryType", ctypes.c_uint),
    ("srcHost", ctypes.c_void_p),
    ("srcDevice", ctypes.c_uint64),
    ("srcArray", ctypes.c_void_p),
    ("srcPitch", ctypes.c_size_t),
    ("dstXInBytes", ctypes.c_size_t),
    ("dstY", ctypes.c_size_t),
    ("dstMemoryType", ctypes.c_uint),
    ("dstHost", ctypes.c_void_p),
    ("dstDevice", ctypes.c_uint64),
    ("dstArray", ctypes.c_void_p),
    ("dstPitch", ctypes.c_size_t),
    ("WidthInBytes", ctypes.c_size_t),
    ("Height", ctypes.c_size_t),
  )


class ResourceDesc(ctypes.Structure):
  """CUDA_RESOURCE_DESC of a CUDA array or mipmapped array."""

  _fields_ = (
    ("resType", ctypes.c_uint),
    ("handle", ctypes.c_void_p),
    ("reserved", ctypes.c_int * 30),  # the union is 128 bytes: 8 for the handle, 120 more
    ("flags", ctypes.c_uint),
  )


class TextureDesc(ctypes.Structure):
  """CUDA_TEXTURE_DESC (104 bytes on x86_64 LP64)."""

  _fields_ = (
    ("addressMode", ctypes.c_uint * 3),
    ("filterMode", ctypes.c_uint),
    ("flags", ctypes.c_uint),
    ("maxAnisotropy", ctypes.c_uint),
    ("mipmapFilterMode", ctypes.c_uint),
    ("mipmapLevelBias", ctypes.c_float),
    ("minMipmapLevelClamp", ctypes.c_float),
    ("maxMipmapLevelClamp", ctypes.c_float),
    ("borderColor", ctypes.c_float * 4),
    ("reserved", ctypes.c_int * 12),
  )


class ResourceViewDesc(ctypes.Structure):
  """CUDA_RESOURCE_VIEW_DESC (112 bytes on x86_64 LP64)."""

  _fields_ = (
    ("format", ctypes.c_uint),
    ("width", ctypes.c_size_t),
    ("height", ctypes.c_size_t),
    ("depth", ctypes.c_size_t),
    ("firstMipmapLevel", ctypes.c_uint),
    ("lastMipmapLevel", ctypes.c_uint),
    ("firstLayer", ctypes.c_uint),
    ("lastLayer", ctypes.c_uint),
    ("reserved", ctypes.c_uint * 16),
  )


@functools.cache
def cuda_driver() -> ctypes.CDLL:
  """The CUDA driver library with the signatures of the calls below."""
  lib = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
  ptr = ctypes.POINTER
  lib.cuGetErrorString.argtypes = (ctypes.c_int, ptr(ctypes.c_char_p))
  lib.cuMipmappedArrayCreate.argtypes = (ptr(ctypes.c_void_p), ptr(Array3DDesc), ctypes.c_uint)
  lib.cuMipmappedArrayGetLevel.argtypes = (ptr(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint)
  lib.cuMemcpy2DAsync_v2.argtypes = (ptr(Memcpy2D), ctypes.c_void_p)
  lib.cuTexObjectCreate.argtypes = (
    ptr(ctypes.c_uint64),
    ptr(ResourceDesc),
    ptr(TextureDesc),
    ptr(ResourceViewDesc),
  )
  return lib


def _check(result: int, call: str) -> None:
  """Raises RuntimeError with the driver's error text for a failed `call`."""
  if result == 0:
    return
  text = ctypes.c_char_p()
  cuda_driver().cuGetErrorString(result, ctypes.byref(text))
  raise RuntimeError(f"CUDA driver {call} failed with error {result}: {(text.value or b'?').decode()}")


# The calling thread's current context must be the array's device's in every function below.


def create_mipmapped_array(width: int, height: int, element_format: int, channels: int, nlevel: int) -> int:
  """The handle of a new mipmapped array of `nlevel` levels; `width`, `height` in elements."""
  desc = Array3DDesc(Width=width, Height=height, Depth=0, Format=element_format, NumChannels=channels, Flags=0)
  handle = ctypes.c_void_p()
  _check(cuda_driver().cuMipmappedArrayCreate(ctypes.byref(handle), ctypes.byref(desc), nlevel), "cuMipmappedArrayCreate")
  return handle.value or 0


def mip_level_array(array: int, level: int) -> int:
  """The handle of one level of a mipmapped array."""
  handle = ctypes.c_void_p()
  _check(cuda_driver().cuMipmappedArrayGetLevel(ctypes.byref(handle), array, level), "cuMipmappedArrayGetLevel")
  return handle.value or 0


def create_texture_object(
  array: int, address: tuple[int, int], nlevel: int, *, srgb: bool, view: tuple[int, int, int] | None
) -> int:
  """A texture object of a mipmapped array: bilinear, trilinear between levels, normalised
  coordinates, (u, v) `address` modes. `srgb`: decodes 8-bit sRGB before filtering. `view`:
  (CUresourceViewFormat, width, height) of block-compressed texels."""
  resource = ResourceDesc(resType=_RESOURCE_MIPMAPPED_ARRAY, handle=array, flags=0)
  texture = TextureDesc(
    addressMode=(*address, _ADDRESS_CLAMP),
    filterMode=_FILTER_LINEAR,
    flags=_TRSF_NORMALIZED_COORDINATES | (TRSF_SRGB if srgb else 0),
    mipmapFilterMode=_FILTER_LINEAR,
    maxMipmapLevelClamp=float(nlevel - 1),
  )
  view_ref = None
  if view is not None:
    view_ref = ctypes.byref(ResourceViewDesc(format=view[0], width=view[1], height=view[2], lastMipmapLevel=nlevel - 1))
  handle = ctypes.c_uint64()
  result = cuda_driver().cuTexObjectCreate(ctypes.byref(handle), ctypes.byref(resource), ctypes.byref(texture), view_ref)
  _check(result, "cuTexObjectCreate")
  return handle.value


def copy_to_array(array: int, source: int, rows: int, row_bytes: int, stream: int, *, on_device: bool) -> None:
  """Queues the copy of `rows` tight rows at address `source` (device memory if `on_device`) into
  `array` on `stream`."""
  copy = Memcpy2D(
    srcMemoryType=_MEMORY_DEVICE if on_device else _MEMORY_HOST,
    srcDevice=source if on_device else 0,
    srcHost=None if on_device else source,
    srcPitch=row_bytes,
    dstMemoryType=_MEMORY_ARRAY,
    dstArray=array,
    WidthInBytes=row_bytes,
    Height=rows,
  )
  _check(cuda_driver().cuMemcpy2DAsync_v2(ctypes.byref(copy), stream), "cuMemcpy2DAsync_v2")
