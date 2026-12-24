"""`MipTexture2D`: a mipmapped `wp.Texture2D` of given levels. One path makes every material,
environment and live texture: 8-bit, float16 and float32 texels, 8-bit sRGB decoded by the texture
unit, and block-compressed texels.

On CUDA the array and the texture object are made through the CUDA driver (Warp has no sRGB read,
no block-compressed view and builds its own mips); on the CPU they are Warp's.
"""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, NamedTuple, final, override

import numpy as np
import warp as wp

from raywarp._warp_private import warp_runtime
from raywarp.core.pipeline.platform.device import stream_handle
from raywarp.core.pipeline.textures import _cuda_driver as cuda
from raywarp.core.pipeline.textures.cache import BLOCK_BYTES, BCFormat, StoredCompression
from raywarp.core.pipeline.textures.formats import level_shapes

if TYPE_CHECKING:
  from raywarp._base.dims import AnyDeviceArray, AnyHostArray

# A texture's (u, v) address modes.
type Address = tuple[wp.TextureAddressMode, wp.TextureAddressMode]

# Texels per side of a compressed block.
_BLOCK_SIDE: Final = 4
_BLOCK_WORD_BYTES: Final = 4
# CUresourceViewFormat of each block compression, and the channels a sample reads from it.
_BLOCK_VIEWS: Final = {"bc4": (0x1C, 1), "bc5": (0x1E, 2), "bc7": (0x22, 4)}
# CUarray_format of each texel type.
_ARRAY_FORMATS: Final[dict[type, int]] = {wp.uint8: 0x01, wp.float16: 0x10, wp.float32: 0x20}
_UINT32_FORMAT: Final = 0x03


@final
class _Storage(NamedTuple):
  """How a CUDA array stores a texture: one element per texel or per compressed block.

  Attributes:
    width, height: level 0's size [texels].
    channels: the channels a sample reads.
    dtype: the texel type a sample reads.
    side: texels per element side.
    format, words: the elements' CUarray_format and channel count.
    element_bytes: bytes per element.
    view: the compressed blocks' CUresourceViewFormat, 0 for plain texels.
  """

  width: int
  height: int
  channels: int
  dtype: type
  side: int
  format: int
  words: int
  element_bytes: int
  view: int


def _texel_storage(level: AnyHostArray) -> _Storage:
  """The storage of plain (h, w, channels) texels."""
  height, width, channels = level.shape
  dtype = wp.dtype_from_numpy(level.dtype)
  return _Storage(width, height, channels, dtype, 1, _ARRAY_FORMATS[dtype], channels, channels * level.itemsize, 0)


def _block_storage(compression: BCFormat, size: tuple[int, int]) -> _Storage:
  """The storage of block-compressed texels of level 0 `size` (width, height).

  Raises:
    ValueError: for a size that is not whole blocks.
  """
  width, height = size
  if width < _BLOCK_SIDE or height < _BLOCK_SIDE or width % _BLOCK_SIDE or height % _BLOCK_SIDE:
    raise ValueError(f"block-compressed textures need sides that are multiples of {_BLOCK_SIDE}, got {width}x{height}")
  view, channels = _BLOCK_VIEWS[compression]
  nbytes = BLOCK_BYTES[compression]
  words = nbytes // _BLOCK_WORD_BYTES
  return _Storage(width, height, channels, wp.uint8, _BLOCK_SIDE, _UINT32_FORMAT, words, nbytes, view)


@final
class MipTexture2D(wp.Texture2D):
  """A mipmapped texture of given levels, read bilinearly and trilinearly between them.

  Attributes:
    device_bytes: device memory of its levels.
  """

  def __init__(
    self,
    levels: Sequence[AnyHostArray | AnyDeviceArray],
    *,
    address: Address,
    device: wp.Device,
    srgb8: bool = False,
    compression: StoredCompression = "none",
    size: tuple[int, int] | None = None,
  ) -> None:
    """A texture of `levels`, the largest first (see `write_level`).

    Args:
      levels: (h, w, channels) texels, or the encoded blocks of each level.
      address: the (u, v) address modes.
      device: the texture's device.
      srgb8: 8-bit sRGB texels, decoded by the texture unit before filtering (CUDA).
      compression: the block compression of `levels` (CUDA).
      size: level 0's (width, height) when `levels` are compressed blocks.

    Raises:
      ValueError: for sRGB or compressed texels on the CPU, an sRGB read of texels that are not
        8-bit with one or four channels, or levels of other sizes than the mip chain's.
    """
    if not device.is_cuda and (srgb8 or compression != "none"):
      raise ValueError("sRGB and block-compressed textures need a CUDA device")
    if compression == "none":
      storage = _texel_storage(np.asarray(levels[0]))
    elif size is None:
      raise ValueError("block-compressed levels need their `size`")
    else:
      storage = _block_storage(compression, size)
    if srgb8 and (storage.dtype != wp.uint8 or storage.channels not in (1, 4)):
      raise ValueError("the texture unit's sRGB decode needs 8-bit texels of one or four channels")
    self._storage = storage
    shapes = level_shapes(storage.width, storage.height)[: len(levels)]
    self._level_bytes = [(h // storage.side) * (w // storage.side) * storage.element_bytes for w, h, _ in shapes]
    self.device_bytes = sum(self._level_bytes)
    if device.is_cuda:
      self._init_cuda(shapes, address, device, srgb8=srgb8)
      for i, level in enumerate(levels):
        self.write_level(i, level)
    else:
      self._levels = [np.ascontiguousarray(level) for level in levels]
      self._init_host(address, device)
      self._levels = []

  def _init_host(self, address: Address, device: wp.Device) -> None:
    """Warp's CPU texture of the given levels (`_generate_mipmap_chain`)."""
    base = self._levels[0]
    linear = wp.TextureFilterMode.LINEAR
    super().__init__(
      wp.array(base.reshape(-1).reshape(base.shape), dtype=self._storage.dtype, device="cpu", copy=False),
      filter_mode=linear,
      address_mode_u=address[0],
      address_mode_v=address[1],
      num_mip_levels=len(self._levels),
      mip_filter_mode=linear,
      device=device,
    )

  @override
  def _generate_mipmap_chain(self, data_np: AnyHostArray) -> list[AnyHostArray]:
    """The given levels in place of Warp's."""
    if [lv.shape[1::-1] for lv in self._levels] != [s[:2] for s in self._mip_shapes]:
      raise ValueError(f"levels {[lv.shape for lv in self._levels]} do not match the texture's {self._mip_shapes}")
    return self._levels

  def _init_cuda(self, shapes: list[tuple[int, int, int]], address: Address, device: wp.Device, *, srgb8: bool) -> None:
    """Makes the array and the texture object. Sets every field Warp's constructor sets: Warp's
    destructor frees both."""
    storage = self._storage
    self._runtime = warp_runtime(init=True)  # pyrefly: ignore[bad-assignment]  # inferred as None from Warp's class
    self._ndim = 2
    self._width, self._height, self._depth = storage.width, storage.height, 1
    self._num_channels = storage.channels
    self._dtype = storage.dtype
    self._dtype_code = self._dtype_to_code(self._dtype)
    self._filter_mode = self._mip_filter_mode = wp.TextureFilterMode.LINEAR
    self._address_mode_u, self._address_mode_v = address
    self._address_mode_w = wp.TextureAddressMode.CLAMP
    self._normalized_coords = True
    self._num_mip_levels = len(shapes)
    self._is_mipmapped = True  # a one-level chain included
    self._mip_shapes = shapes
    self._surface_access = False
    self._array_owner = True
    self._host_ptr, self._mip_host_ptrs = 0, []
    self.device = device
    with device.context_guard:
      self._array_handle = cuda.create_mipmapped_array(
        storage.width // storage.side, storage.height // storage.side, storage.format, storage.words, len(shapes)
      )
      self._level_arrays = [cuda.mip_level_array(self._array_handle, i) for i in range(len(shapes))]
      self._tex_handle = cuda.create_texture_object(
        self._array_handle,
        (int(address[0]), int(address[1])),
        len(shapes),
        srgb=srgb8,
        view=None if storage.view == 0 else (storage.view, storage.width, storage.height),
      )

  def write_level(self, level: int, source: AnyHostArray | AnyDeviceArray) -> None:
    """Replaces mip `level` with the contiguous texels or blocks of `source`.

    On CUDA the copy is queued on the device's stream without waiting, and may be recorded in a
    graph. Pageable host memory may be dropped at once; pinned host memory and device memory must
    outlive the copy.

    Raises:
      ValueError: for a source of another size.
    """
    if isinstance(source, wp.array):
      pointer, nbytes, on_device = source.ptr, source.size * wp.types.type_size_in_bytes(source.dtype), source.device.is_cuda
    else:
      source = np.ascontiguousarray(source)
      pointer, nbytes, on_device = source.ctypes.data, source.nbytes, False
    if pointer is None or nbytes != self._level_bytes[level]:
      raise ValueError(f"mip level {level} takes {self._level_bytes[level]} bytes, got {nbytes}")
    if not self.device.is_cuda:
      ctypes.memmove(self._mip_host_ptrs[level], pointer, nbytes)
      return
    rows = self._mip_shapes[level][1] // self._storage.side
    stream = stream_handle(wp.get_stream(self.device))
    with self.device.context_guard:
      cuda.copy_to_array(self._level_arrays[level], pointer, rows, nbytes // rows, stream, on_device=on_device)
