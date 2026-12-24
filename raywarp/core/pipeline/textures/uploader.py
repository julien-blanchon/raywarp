"""Material texture upload: 8-bit / float16 images -> host levels (`host_texture`, on any thread)
-> mipmapped GPU textures (`TextureUploader`, one thread, no synchronisation), and their disk
cache (`write_entry`, `read_entry`).

A texture stores only its distinct channels and reads them through its texel layout
(`formats.pack_channels`); textures of equal content are uploaded once
(`TextureUploader`). 8-bit sRGB color is stored per `TextureStorage.color`: 8-bit sRGB RGBA (one
channel for a grey image without alpha) decoded by the texture unit before filtering ("srgb8",
CUDA; its mips filtered in linear values on the host, `srgb8_mip_chain`), or linear float16.
Every other texture is exact. Every mip level is built on the host (`host_texture`: box filtered,
coverage-weighted or 8-bit sRGB in linear values) and cached with the texture, so a warm upload
only copies levels. Box reductions of even sides average pairs
(Warp's own arithmetic); odd ones integrate the complete image extent (`box_chain`).

Disk cache (`texture_cache`): `write_entry` writes a texture's host levels once per content and a
caller's entry naming them; `read_entry` reads the host texture back without reading,
converting, packing, filtering or hashing a source texel.
"""

from __future__ import annotations

import atexit
import collections
import concurrent.futures
import itertools
import os
import queue
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, final

import numpy as np
import warp as wp

if TYPE_CHECKING:
  from raywarp.core.pipeline.textures.compressed import BcDeviceBlocks

from raywarp._base.types import TEX_LAYOUT_BC5_NORMAL, TEX_LAYOUT_IDENTITY, TEX_LAYOUT_ONE
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.pipeline.platform.device import device_caps, host_copy
from raywarp.core.pipeline.textures import cache as texture_cache
from raywarp.core.pipeline.textures.cache import BCFormat, HostLevel, StoredCompression, TexelFile, UncompressedLevel
from raywarp.core.pipeline.textures.formats import (
  DEFAULT_STORAGE,
  NCOLOR,
  Coverage,
  Filtered,
  Level,
  TextureStorage,
  capped_levels,
  coverage_mip_chain,
  halve_pairs,
  layout_code,
  level_shapes,
  linear_f16,
  normal_mip_chain,
  pack_channels,
  reduced,
  select_channels,
  srgb8_mip_chain,
  unit_normals,
  widen_roughness,
)
from raywarp.core.pipeline.textures.mip_texture import Address, MipTexture2D
from raywarp.scene.images.mips import area_half_sum
from raywarp.scene.model.types import Json

_WRAP: Final = (wp.TextureAddressMode.WRAP, wp.TextureAddressMode.WRAP)


@final
class CoreTexture(NamedTuple):
  """A built material texture: the GPU texture, its texel layout and stored (width, height)."""

  texture: wp.Texture2D
  layout: int
  size: tuple[float, float]


def _halve_u8(x: Level[np.uint8], w: int, h: int) -> Level[np.uint8]:
  """Area filter of a uint8 (H, W, C) level to (h, w), with ties rounded to even.

  Warp averages pairs in float64 (width, then height) and rounds half to even; on integer sums
  that is round(sum / 2^k) with ties to even. Even reductions keep that exact path;
  odd reductions include the complete source extent with integer area weights.
  """
  if (x.shape[1] != w and x.shape[1] % 2) or (x.shape[0] != h and x.shape[0] % 2):
    total, divisor = area_half_sum(x.astype(np.uint64), width=w, height=h)
    q, rem = total // divisor, total % divisor
    q += (2 * rem > divisor) | ((2 * rem == divisor) & ((q & 1) == 1))
    return q.astype(np.uint8)
  s = x.astype(np.uint16)
  k = 0
  if x.shape[1] != w:
    s = s[:, 0 : 2 * w : 2] + s[:, 1 : 2 * w : 2]
    k += 1
  if x.shape[0] != h:
    s = s[0 : 2 * h : 2] + s[1 : 2 * h : 2]
    k += 1
  if k == 0:
    return x.copy()
  q = np.right_shift(s, k)
  r = np.bitwise_and(s, (1 << k) - 1)
  half = 1 << (k - 1)
  q += (r > half) | ((r == half) & (np.bitwise_and(q, 1) == 1))
  return q.astype(np.uint8)


def _halve_f16(x: Level[np.float16], w: int, h: int) -> Level[np.float16]:
  """Area filter of a float16 (H, W, C) level to (h, w), averaged in float32 (`halve_pairs`)."""
  return halve_pairs(x.astype(np.float32), w, h).astype(np.float16)


def box_chain[T: (np.uint8, np.float16)](base: Level[T]) -> list[Level[T]]:
  """Every mip level of a (h, w, c) uint8 / float16 `base` down to 1 x 1 (`level_shapes`):
  `_halve_u8` / `_halve_f16` level by level."""
  shapes = level_shapes(base.shape[1], base.shape[0])
  halve: Callable[[Level[T], int, int], Level[T]] = _halve_u8 if base.dtype == np.uint8 else _halve_f16  # pyrefly: ignore[bad-assignment]  # the dtype test does not narrow T
  levels = [base]
  for w, h, _ in shapes[1:]:
    levels.append(halve(levels[-1], w, h))
  return levels


def placeholder_texture(device: wp.Device) -> wp.Texture2D:
  """A 1 x 1 white texture on `device` standing for an unused texture slot."""
  texels = np.full((1, 1, 4), 255, dtype=np.uint8)
  texture = wp.Texture2D(texels, filter_mode=wp.TextureFilterMode.LINEAR, device=device)
  return bake_cache.register_texture(texture, bake_cache.texture_digest(texels, "placeholder"))


@final
class HostTexture(NamedTuple):
  """A material texture's host side, ready to upload (`host_texture`, `read_entry`).

  Attributes:
    levels: its host levels (the full chain).
    texels: their description (content digest, shape, format, address modes).
    layout: its texel layout (`formats.pack_channels`).
  """

  levels: Sequence[HostLevel | BcDeviceBlocks]
  texels: TexelFile
  layout: int

  @property
  def size(self) -> tuple[float, float]:
    """The stored (width, height)."""
    h, w, _ = self.texels.shape
    return (float(w), float(h))


# Serializes GPU BC encoding, cache readback, and D2A texture copies across `TexturePool` worker
# threads and the uploading thread so concurrent operations never race on `device`'s default stream.
_BC_ENCODE_LOCK: Final = texture_cache.BC_STREAM_LOCK
# Minimum side length [texels] for `"auto"` block compression (tiny `< 128x128` textures keep
# their `2x2`/`1x1` mip tail exact; compressing them saves < 16 KiB per texture).
_AUTO_BC_MIN_SIDE: Final = 128
# Maximum transient device BC block bytes retained in-flight by `TextureUploader` before waiting
# on the oldest copy event (bounds peak cold-cache transient VRAM without stalling recent copies).
_MAX_PENDING_DEVICE_BYTES: Final = 32 << 20  # 32 MiB


# The channel of a packed ORM texture that holds the roughness.
ROUGHNESS: Final = 1


def block_compressed(width: int, height: int, storage: TextureStorage, address: Address) -> bool:
  """Whether `storage` (a device's own: `TextureStorage.on`) block-compresses 8-bit textures of
  this size and address mode.

  CUDA mipmapped arrays of blocks halve the block dimensions at each level: other sizes than
  powers of two lose their small mips. Under "auto" textures below 128 texels keep their 2 x 2 and
  1 x 1 mips exact (compressing them saves less than 16 KiB each). Blocks have no border texel.
  """
  side = _AUTO_BC_MIN_SIDE if storage.compression == "auto" else 4
  return (
    storage.compression != "none"
    and wp.TextureAddressMode.BORDER not in address
    and min(width, height) >= side
    and width.bit_count() == 1
    and height.bit_count() == 1
  )


@final
class NormalMap(NamedTuple):
  """The mips of a normal map stored as unit normals, shared by its texture (`unit_normal_texture`)
  and the roughness textures that carry its spread (`host_texture`).

  Attributes:
    levels: the X and Y of its unit normals per level (`formats.unit_normals`).
    spread: (width, height) -> the slope variance of the level of that size.
    digest: the digest of its texels.
  """

  levels: Sequence[Level[np.uint8]]
  spread: Mapping[tuple[int, int], Filtered]
  digest: str


def normal_map(rgba: Level[np.uint8], storage: TextureStorage) -> NormalMap:
  """The unit normals and spread of an (h, w, 4) normal map, capped as `storage` says."""
  k = capped_levels(rgba.shape[1], rgba.shape[0], storage.max_size)
  if k:
    rgba = reduced(rgba, None, k, srgb=False, srgb8=False)[0].astype(np.uint8, copy=False)
  levels, spread = unit_normals(rgba)
  return NormalMap(levels, {(s.shape[1], s.shape[0]): s for s in spread}, bake_cache.texture_digest(rgba))


def unit_normal_texture(normals: NormalMap, *, address: Address, device: wp.Device) -> HostTexture:
  """The BC5 texture of `normals`: X and Y, the shader rebuilds Z at unit length. Its spread must
  be in the roughness maps of the materials that read it (`host_texture`)."""
  height, width, _ = normals.levels[0].shape
  mode = (int(address[0]), int(address[1]))
  digest = bake_cache.texture_digest(np.zeros(0, np.uint8), normals.digest, *mode, "unit-normals")
  texels = TexelFile(digest, (height, width, 2), "uint8", srgb8=False, address=mode, compression="bc5")
  return HostTexture(_blocks(normals.levels, "bc5", device), texels, TEX_LAYOUT_IDENTITY | TEX_LAYOUT_BC5_NORMAL)


def _blocks(levels: Sequence[UncompressedLevel], fmt: BCFormat, device: wp.Device) -> Sequence[BcDeviceBlocks]:
  """`levels` encoded as `fmt` on `device`, without the levels too small for a block. One thread at
  a time: the launches stay ordered on the device's stream, with no round trip to the host."""
  from raywarp.core.pipeline.textures import compressed as bc_lib  # noqa: PLC0415

  height, width, _ = levels[0].shape
  with _BC_ENCODE_LOCK:
    return bc_lib.encode_chain_gpu(levels[: len(texture_cache.bc_level_shapes(width, height))], fmt, device=device)


def host_texture(  # noqa: PLR0913 (keyword-only build options)
  rgba: UncompressedLevel,
  *,
  srgb: bool,
  address: Address = _WRAP,
  coverage: Coverage | None = None,
  storage: TextureStorage = DEFAULT_STORAGE,
  device: wp.Device,
  normal: bool = False,
  carries: NormalMap | None = None,
) -> HostTexture:
  """The host side of the mipmapped texture of an (h, w, 4) image (row 0 is sampled at v = 0),
  wrapping by default, for `device` (`TextureUploader` makes it).

  Only the image's distinct channels are stored (`pack_channels`, read through the returned
  layout). 8-bit sRGB color (`srgb`) is stored as `storage.color` says (`TextureStorage.on`:
  float16 on a device without the sRGB decode): "srgb8" keeps the four 8-bit channels (one when
  the color is a single stored channel without alpha: a grey image), decoded by the texture unit,
  its mips filtered in linear values; "float16" linearises them. When `storage.compression` is
  enabled on CUDA, 8-bit textures are block-compressed into BC4/BC5/BC7
  (`compressed.select_bc_format`). Data images stay normalised uint8,
  float16 images are taken as linear. `address` is the (u, v) address mode. `coverage`: (h, w)
  weights in [0, 1] of a color image's texels (its opacity): the color mips are
  coverage-weighted (built on the host). `storage.max_size` halves larger images first.
  `normal`: a normal map whose mips keep the mean length of its normals, which the shader's
  Toksvig reads; blocks would lose it, so it stays uncompressed. `carries`: the normal map whose
  spread widens this ORM image's roughness (green) at each level of the normal map's sizes.
  The content digest (`TexelFile.digest`) keys equal textures and the bake caches.
  """
  storage = storage.on(srgb8=device_caps(device).device_textures)
  srgb8 = srgb and storage.color == "srgb8" and rgba.dtype == np.uint8
  k = capped_levels(rgba.shape[1], rgba.shape[0], storage.max_size)
  if k:
    rgba, srgb, coverage = reduced(rgba, coverage, k, srgb=srgb, srgb8=srgb8)
  border = wp.TextureAddressMode.BORDER in address
  apart = {NCOLOR} if srgb or coverage is not None else set()
  if carries is not None:
    apart.add(ROUGHNESS)
  kept, layout = pack_channels(rgba, border=border, apart=frozenset(apart))
  comp: StoredCompression = "none"
  height, width = rgba.shape[:2]
  if not normal and rgba.dtype == np.uint8 and block_compressed(width, height, storage, address):
    from raywarp.core.pipeline.textures import compressed as bc_lib  # noqa: PLC0415

    comp = bc_lib.select_bc_format(
      storage.compression,
      srgb=srgb,
      nchannels=len(kept),
      opaque_alpha=bool(np.all(rgba[..., NCOLOR] == 255)),
    )
  if comp == "bc7":
    alpha = TEX_LAYOUT_ONE if bool(np.all(rgba[..., NCOLOR] == 255)) else NCOLOR
    kept, layout = (0, 1, 2, NCOLOR), layout_code((0, 1, 2, alpha))
  elif srgb8 and kept != (0,):  # the texture unit's sRGB read: one color channel, else RGBA
    alpha = NCOLOR if NCOLOR in kept else TEX_LAYOUT_ONE
    kept, layout = (0, 1, 2, NCOLOR), layout_code((0, 1, 2, alpha))
  stored = select_channels(rgba, kept)
  ncolor = sum(1 for c in kept if c < NCOLOR)
  cover = None if coverage is None else bake_cache.texture_digest(coverage)
  height, width = stored.shape[:2]
  mip_key = ("odd-area-mips-v1",) if (width & (width - 1)) or (height & (height - 1)) else ()
  mode: tuple[str, ...] = ("srgb8",) if srgb8 else ()
  normal_mips = normal and stored.shape[2] >= NCOLOR and coverage is None
  if normal_mips:
    mode = (*mode, "normal-mips-v1")
  if comp != "none":
    mode = (*mode, f"bc:{comp}")
  if carries is not None:
    mode = (*mode, f"spread:{carries.digest}")
  digest = bake_cache.texture_digest(stored, srgb, ncolor, int(address[0]), int(address[1]), cover, *mode, *mip_key)
  levels, texels = _host_levels(
    stored,
    srgb=srgb,
    srgb8=srgb8 or (comp == "bc7" and srgb),
    ncolor=ncolor,
    coverage=coverage,
    normal=normal_mips,
  )
  if carries is not None and ROUGHNESS in kept:  # a roughness of 1 everywhere is not stored
    levels = [_widened(level, kept.index(ROUGHNESS), carries.spread) for level in levels]
  if comp != "none":
    return HostTexture(
      _blocks(levels, comp, device),
      texels._replace(digest=digest, address=(int(address[0]), int(address[1])), compression=comp),
      layout,
    )
  return HostTexture(levels, texels._replace(digest=digest, address=(int(address[0]), int(address[1]))), layout)


def _widened(level: UncompressedLevel, channel: int, spread: Mapping[tuple[int, int], Filtered]) -> UncompressedLevel:
  """`level` with the roughness in `channel` widened by the `spread` of its size, or as it is where
  the normal map has no level that fine (no normal is averaged there)."""
  variance = spread.get((level.shape[1], level.shape[0]))
  if variance is None or not variance.any():
    return level
  out = level.copy()
  unit = 255.0 if level.dtype == np.uint8 else 1.0
  wide = widen_roughness(level[..., channel].astype(np.float32) / unit, variance) * unit
  out[..., channel] = np.rint(wide) if level.dtype == np.uint8 else wide
  return out


@final
class TextureUploader:
  """GPU textures of host textures (`HostTexture`) on one device; equal content is uploaded once.

  Every texture is made on the calling thread and its copies queued on the device's stream
  without waiting (`MipTexture2D`): textures made one after another overlap their copies, and the
  CUDA driver serialises texture creation anyway (threads only contend for it). The host levels
  may be dropped as soon as `add` returns (a copy from pageable memory returns once its source is
  staged: CUDA's API synchronisation behaviour); `finish` waits for the copies themselves.
  """

  def __init__(self, device: wp.Device) -> None:
    """An uploader to `device`."""
    self.device = device
    self._built: dict[str, wp.Texture2D] = {}
    self._pending_device: collections.deque[tuple[wp.Event, Sequence[object], int]] = collections.deque()
    self._pending_device_bytes = 0

  def _drain_pending_device(self, *, budget: int) -> None:
    """Releases oldest in-flight device BC block buffers once their queued D2A copies complete."""
    while self._pending_device and self._pending_device_bytes > budget:
      done, _levels, nbytes = self._pending_device.popleft()
      wp.synchronize_event(done)
      self._pending_device_bytes -= nbytes

  def finish(self) -> None:
    """Waits for every queued copy (one synchronisation): the textures are then complete for any
    stream, not only for later work on the device's stream."""
    if self.device.is_cuda:
      with _BC_ENCODE_LOCK:
        wp.synchronize_stream(wp.get_stream(self.device))
      self._pending_device.clear()
      self._pending_device_bytes = 0

  def add(self, host: HostTexture) -> CoreTexture:
    """The GPU texture of `host` (registered with its content digest for the bake caches)."""
    texels = host.texels
    texture = self._built.get(texels.digest)
    if texture is None:
      has_device_bc = (
        self.device.is_cuda and texels.compression != "none" and any(isinstance(lv, wp.array) for lv in host.levels)
      )
      if has_device_bc:
        with _BC_ENCODE_LOCK:
          raw = _texture(host, self.device)
          done = wp.get_stream(self.device).record_event()
        texture = bake_cache.register_texture(raw, texels.digest)
        nbytes = texture_cache.level_bytes(texels)
        self._pending_device.append((done, host.levels, nbytes))
        self._pending_device_bytes += nbytes
        self._drain_pending_device(budget=_MAX_PENDING_DEVICE_BYTES)
      else:
        texture = bake_cache.register_texture(_texture(host, self.device), texels.digest)
      self._built[texels.digest] = texture
    return CoreTexture(texture, host.layout, host.size)


def as_done[T, R](
  fn: Callable[[T], R], items: Sequence[T], threads: int, *, abort: Callable[[], None] | None = None
) -> Iterator[tuple[int, R]]:
  """(index, `fn` of the item) of each item, computed on `threads` threads, yielded as they
  complete (a large item does not hold back the others) with at most 2 x `threads` results
  pending (host levels are large): the host side of textures read or built while the caller
  uploads them (`TextureUploader`). When an item or the caller fails (the generator is closed
  early), `abort` runs before the pool is joined: it must unblock workers waiting for what the
  unconsumed results hold (`Staging.close`)."""
  window = 2 * threads
  todo = iter(enumerate(items))
  with concurrent.futures.ThreadPoolExecutor(threads) as pool:
    running: dict[concurrent.futures.Future[R], int] = {}

    def submit() -> None:
      """Fills the window."""
      for i, item in itertools.islice(todo, window - len(running)):
        running[pool.submit(fn, item)] = i

    try:
      submit()
      while running:
        done, _ = concurrent.futures.wait(running, return_when=concurrent.futures.FIRST_COMPLETED)
        for future in done:
          yield running.pop(future), future.result()
        submit()
    except BaseException:  # GeneratorExit included: the caller stopped on an error
      if abort is not None:
        abort()
      pool.shutdown(wait=False, cancel_futures=True)
      raise


def _host_levels(
  stored: UncompressedLevel,
  *,
  srgb: bool,
  srgb8: bool,
  ncolor: int,
  coverage: Coverage | None,
  normal: bool = False,
) -> tuple[Sequence[UncompressedLevel], TexelFile]:
  """Every host level of a texture and their description (no digest, wrap address): 8-bit sRGB
  color filtered in linear values (`srgb8`), else tangent-space normal maps filtered in signed
  float32 vector space (`normal_mip_chain`) to preserve Toksvig vector lengths, else 8-bit `srgb`
  color with stored color channels (`ncolor` > 0) linearised to float16 first; then
  coverage-weighted (its first `ncolor` channels) or box filtered (`box_chain`)."""
  shapes = level_shapes(stored.shape[1], stored.shape[0])
  levels: Sequence[UncompressedLevel]
  if srgb8:
    levels = srgb8_mip_chain(stored.astype(np.uint8, copy=False), coverage, shapes, ncolor=NCOLOR, nsrgb=NCOLOR)
  elif normal and stored.shape[2] >= NCOLOR and coverage is None:
    if stored.dtype == np.uint8:
      levels = normal_mip_chain(stored.astype(np.uint8, copy=False), shapes)
    else:
      levels = normal_mip_chain(stored.astype(np.float16, copy=False), shapes)
  elif stored.dtype == np.uint8 and not (srgb and ncolor):  # no sRGB channel stored: exact uint8
    u8 = stored.astype(np.uint8, copy=False)
    levels = box_chain(u8) if coverage is None else coverage_mip_chain(u8, coverage, shapes, ncolor)
  else:
    as_u8 = stored.dtype == np.uint8
    f16 = linear_f16(stored.astype(np.uint8, copy=False), ncolor) if as_u8 else stored.astype(np.float16, copy=False)
    levels = box_chain(f16) if coverage is None else coverage_mip_chain(f16, coverage, shapes, ncolor)
  h, w, c = levels[0].shape
  dtype: Literal["uint8", "float16"] = "uint8" if levels[0].dtype == np.uint8 else "float16"
  return levels, TexelFile("", (h, w, c), dtype, srgb8, (0, 0), "none")


def _texture(host: HostTexture, device: wp.Device) -> wp.Texture2D:
  """The GPU texture of `host`."""
  texels = host.texels
  height, width, _ = texels.shape
  return MipTexture2D(
    host.levels,
    address=(wp.TextureAddressMode(texels.address[0]), wp.TextureAddressMode(texels.address[1])),
    device=device,
    srgb8=texels.srgb8,
    compression=texels.compression,
    size=None if texels.compression == "none" else (width, height),
  )


def write_entry(path: Path, host: HostTexture, extra: Mapping[str, Json]) -> None:
  """Writes the disk entry of `host` at `path`: its host levels (once per content, in `path`'s
  directory), its layout and the caller's `extra` fields (`texture_cache.write_entry`)."""
  texture_cache.save_levels(path.parent, host.levels, host.texels)
  texture_cache.write_entry(path, host.layout, host.texels, extra)


def read_entry(path: Path) -> tuple[HostTexture, dict[str, Json]] | None:
  """The host texture of the disk entry at `path` (`write_entry`) from its cached host levels, and
  the entry's `extra` fields; None when either is missing. Host work only (thread safe)."""
  entry = texture_cache.read_entry(path)
  levels = None if entry is None else texture_cache.load_levels(path.parent, entry.texels)
  if entry is None or levels is None:
    return None
  return HostTexture(levels, entry.texels, entry.layout), entry.extra


# The `Staging` queue's marker of closed slots.
_CLOSED: Final = -1


@final
class Staging:
  """Pinned host slots texel files are read into (`read_staged`), so the uploader's copies from
  them are DMA on the stream: from pageable memory the CUDA driver first copies every byte into
  its own staging buffer on the uploading thread. A slot is reused once the copies from it are
  done (an event recorded on the device's stream per slot, `release`); its pinned buffer grows
  to the largest texture read into it (pinning costs ~0.3 s per GB, so the slots are few)."""

  def __init__(self, nslot: int, device: wp.Device) -> None:
    """`nslot` slots for uploads to CUDA `device`."""
    self.device = device
    self._closed = False
    self._buffers: list[wp.array[wp.uint8, [int]] | None] = [None] * nslot
    self._done: list[wp.Event | None] = [None] * nslot
    self._free: queue.SimpleQueue[int] = queue.SimpleQueue()
    for i in range(nslot):
      self._free.put(i)

  def acquire(self, nbytes: int) -> tuple[int, np.ndarray[[int], np.dtype[np.uint8]]]:
    """(index, at least `nbytes` bytes) of a free slot, waiting for one and for the copies last
    made from it.

    Raises:
      RuntimeError: once the slots are closed (`close`).
    """
    i = self._free.get()
    if i == _CLOSED:
      self._free.put(i)  # wakes the next waiter
      raise RuntimeError("texture staging closed: an upload failed")
    done = self._done[i]
    if done is not None:
      wp.synchronize_event(done)
    buffer = self._buffers[i]
    if buffer is None or buffer.shape[0] < nbytes:
      buffer = self._buffers[i] = wp.empty(max(nbytes, 1), dtype=wp.uint8, device="cpu", pinned=True)
    return i, host_copy(buffer)

  def release(self, slot: int) -> None:
    """Returns `slot` once the copies queued so far on the device's stream are done."""
    self._done[slot] = wp.get_stream(self.device).record_event()
    self._free.put(slot)

  def close(self) -> None:
    """Fails every waiting and later `acquire` (an upload failed: the slots held by results never
    consumed are not released, and the readers waiting for them would block the pool's join)."""
    self._closed = True
    self._free.put(_CLOSED)

  def reset_for_reuse(self, *, max_slot_bytes: int) -> bool:
    """Prepares an idle `Staging` for return to the process pool (drops oversized slots and stale
    events); returns False if closed or still holding in-flight slots."""
    if self._closed or self._free.qsize() != len(self._buffers):
      return False
    for i, buf in enumerate(self._buffers):
      self._done[i] = None
      if buf is not None and buf.shape[0] > max_slot_bytes:
        self._buffers[i] = None
    return True

  def free_buffers(self) -> None:
    """Releases every pinned buffer held by this `Staging`."""
    for i in range(len(self._buffers)):
      self._buffers[i] = None
      self._done[i] = None


# Process-level reusable pinned `Staging` pool per CUDA device: avoids paying 100-300 ms of
# `cudaHostAlloc` page-pinning on every warm upload while capping per-slot retained memory.
_MAX_CACHED_STAGING_PER_DEVICE: Final = 2
_MAX_CACHED_SLOT_BYTES: Final = 16 << 20  # 16 MiB per slot (<= 128 MiB per 8-slot Staging)
_STAGING_LOCK: Final = threading.Lock()
_STAGING_POOL: Final[dict[tuple[str, int], list[Staging]]] = {}


def acquire_staging(nslot: int, device: wp.Device) -> Staging:
  """Borrows a cached pinned `Staging(nslot, device)` from the process pool, or creates one."""
  key = (str(device), nslot)
  with _STAGING_LOCK:
    bucket = _STAGING_POOL.get(key)
    if bucket:
      return bucket.pop()
  return Staging(nslot, device)


def release_staging(staging: Staging) -> None:
  """Returns an idle `Staging` to the process pool (bounded size; oversized slots dropped)."""
  if not staging.reset_for_reuse(max_slot_bytes=_MAX_CACHED_SLOT_BYTES):
    staging.free_buffers()
    return
  key = (str(staging.device), len(staging._buffers))
  with _STAGING_LOCK:
    bucket = _STAGING_POOL.setdefault(key, [])
    if len(bucket) < _MAX_CACHED_STAGING_PER_DEVICE:
      bucket.append(staging)
      return
  staging.free_buffers()


def clear_staging_pool() -> None:
  """Frees every pooled pinned `Staging` buffer (called at process exit)."""
  with _STAGING_LOCK:
    pooled = [s for bucket in _STAGING_POOL.values() for s in bucket]
    _STAGING_POOL.clear()
  for staging in pooled:
    staging.free_buffers()


atexit.register(clear_staging_pool)
if hasattr(os, "register_at_fork"):
  os.register_at_fork(after_in_child=_STAGING_POOL.clear)


def read_staged(path: Path, entry: texture_cache.Entry, staging: Staging) -> tuple[HostTexture, int] | None:
  """(host texture of disk entry `entry` read from `path`'s directory into a staging slot, the
  slot), or None (a missing or damaged texel file: the slot is released). The caller uploads it,
  then releases the slot (`Staging.release`)."""
  slot, buffer = staging.acquire(texture_cache.level_bytes(entry.texels))
  levels = texture_cache.load_levels(path.parent, entry.texels, into=buffer)
  if levels is None:
    staging.release(slot)
    return None
  return HostTexture(levels, entry.texels, entry.layout), slot
