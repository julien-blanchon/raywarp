"""The threaded decode of a scene's images, handed over in order.

Images are decoded on a thread pool while the caller stores them one after the other (a `.rayw`
file is written front to back). What the workers and the images waiting to be stored hold is
bounded by `DECODE_BYTES` (`decode_bytes`: top level, mip chain, float32 filtering copies); an
image larger than that decodes alone.
"""

from __future__ import annotations

import collections
import concurrent.futures
import dataclasses
import os
from collections.abc import Callable, Iterator, Sequence
from typing import Final

import numpy as np

from raywarp.scene.images.decode import ImageInfo, ImageSource, decode_base, image_nbytes
from raywarp.scene.images.mips import mip_chain, mip_count
from raywarp.scene.model.tables import texel_digest
from raywarp.scene.model.types import Column, Texels

# Working memory of the decodes in flight [bytes].
DECODE_BYTES: Final = 4 << 30
# Worker threads by default: the CPU count, at most this.
MAX_THREADS: Final = 32
# Bytes of a float32 component: mip filtering works on float32 copies of a level.
_F32_BYTES: Final = 4


def worker_count(threads: int | None) -> int:
  """Worker count: `threads` (at least 1), else (None) the CPU count, at most MAX_THREADS.

  Raises:
    ValueError: for a `threads` below 1.
  """
  if threads is None:
    return min(MAX_THREADS, os.cpu_count() or 1)
  if threads < 1:
    raise ValueError(f"worker threads must be at least 1 (None: the CPU count), got {threads}")
  return threads


def level_count(info: ImageInfo, *, mips: bool) -> int:
  """Stored levels of an image: its full mip chain when `mips`, else 1."""
  return mip_count(info.width, info.height) if mips else 1


def decode_bytes(info: ImageInfo, levels: int) -> int:
  """Estimated peak working memory of decoding an image and building its `levels` mip levels.

  The decode's own work at the source resolution first (`ImageInfo.decode_work`: the file's
  bytes, the full-size decoder output and its conversions, before any downscale). Then without
  mips: twice the top level (a decoder's output and its conversion to the stored layout).
  With mips: the top level, the mip chain, and the float32 copies `mips.downsample` filters
  with: the linear top level, its alpha in float64 and the filtered half, 2.1 float32 top levels
  measured on an sRGB RGBA8 image (tracemalloc): 2.5 are reserved.
  """
  top = image_nbytes(info, 1)
  if levels <= 1:
    return info.decode_work + 2 * top
  components = info.height * info.width * info.channels
  return info.decode_work + top + image_nbytes(info, levels) + (5 * components * _F32_BYTES) // 2


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class Decoded:
  """A decoded image: its mip levels, their content digest and the decode error ("": none)."""

  levels: list[Texels]
  digest: Column[np.uint8]
  error: str = ""


def is_constant_texels(texels: Texels) -> bool:
  """Whether every texel of `(h, w, c)` `texels` is bitwise equal to `texels[0, 0]`."""
  h, w = texels.shape[:2]
  if h <= 1 and w <= 1:
    return True
  v = texels.view(f"u{texels.itemsize}")
  first = v[0, 0]
  if not (np.array_equal(v[-1, -1], first) and np.array_equal(v[h // 2, w // 2], first)):
    return False
  return bool(np.all(v == v[:1, :1]))


def _decode(source: ImageSource, info: ImageInfo, *, mips: bool, fold: bool) -> Decoded:
  """`source` decoded, with its mip chain when `mips`; one texel of a constant image when `fold`."""
  base, error = decode_base(source, info)
  if fold and is_constant_texels(base):
    levels = [np.ascontiguousarray(base[:1, :1])]
  else:
    levels = mip_chain(base, level_count(info, mips=mips), transfer=source.transfer)
  return Decoded(levels=levels, digest=texel_digest(levels), error=error)


def decode_all(
  images: Sequence[tuple[ImageSource, ImageInfo, bool]], *, mips: bool, threads: int | None = None
) -> Iterator[Decoded]:
  """Each (source, layout, fold) of `images` decoded on `worker_count(threads)` threads, in order.

  Args:
    images: `fold`: store a constant image as one texel.
    mips: with full mip chains.
    threads: worker threads.
  """
  waiting: collections.deque[tuple[concurrent.futures.Future[Decoded], int]] = collections.deque()
  held = 0
  pool = concurrent.futures.ThreadPoolExecutor(worker_count(threads), thread_name_prefix="raywarp-image")
  try:
    for source, info, fold in images:
      need = decode_bytes(info, level_count(info, mips=mips))
      while waiting and held + need > DECODE_BYTES:
        done, nbytes = waiting.popleft()
        yield done.result()
        held -= nbytes
      waiting.append((pool.submit(_decode, source, info, mips=mips, fold=fold), need))
      held += need
    while waiting:
      yield waiting.popleft()[0].result()
  finally:
    pool.shutdown(cancel_futures=True)


def parallel_map[T, R](fn: Callable[[T], R], items: Sequence[T], threads: int | None) -> list[R]:
  """`[fn(x) for x in items]` on `worker_count(threads)` threads (in order)."""
  if not items:
    return []
  workers = worker_count(threads)
  if workers == 1 or len(items) == 1:
    return [fn(x) for x in items]
  with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
    return list(pool.map(fn, items))
