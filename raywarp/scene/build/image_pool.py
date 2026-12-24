"""The builder's images: registered once per source, probed and decoded at build.

An image is identified by its source and decode options (`ImageKey`): a file added twice is one
image. Files that are missing or of an unsupported format are reported and yield NO_IMAGE.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Hashable, Iterator, Mapping, Sequence
from typing import final

import numpy as np

from raywarp._base.threads import parallel_map
from raywarp.scene.images import blob, files
from raywarp.scene.images import decode as imaging
from raywarp.scene.images.mips import Transfer
from raywarp.scene.model import rayw
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.tables import DIGEST_BYTES, Images
from raywarp.scene.model.types import NO_IMAGE, Array, ImageId

# Image dedup key: (path, max size, transfer) for files, ("array", id, max size, transfer),
# ("derived", key), ("udim", set, max size, transfer).
type ImageKey = (
  tuple[str, int | None, Transfer]
  | tuple[str, int, int | None, Transfer]
  | tuple[str, tuple[Hashable, ...]]
  | tuple[str, imaging.UdimSet, int | None, Transfer]
)


def _file_paths(source: imaging.ImageSource) -> list[str]:
  """The files on disk `source` is decoded from."""
  if source.derived is not None:
    return [path for s in source.derived.sources for path in _file_paths(s)]
  if source.udim is not None:
    return [files.container(path) for _, path in source.udim.tiles]
  return [files.container(source.path)] if source.path else []


@final
class ImagePool:
  """The images registered so far.

  Attributes:
    sources: the images, in id order.
    report: where missing / unsupported files and decode failures are reported.
    dependencies: the image files (missing ones included), shared with the builder's.
  """

  def __init__(self, report: LoadReport, dependencies: set[str]) -> None:
    """An empty pool reporting into `report`, adding the files it reads to `dependencies`."""
    self.report = report
    self.dependencies = dependencies
    self.sources: list[imaging.ImageSource] = []
    self._keys: dict[ImageKey, ImageId] = {}

  def __len__(self) -> int:
    """Number of images."""
    return len(self.sources)

  def _register(self, key: ImageKey, source: imaging.ImageSource) -> ImageId:
    """Id of the image of `key`, registering `source` when new."""
    if key not in self._keys:
      self._keys[key] = ImageId(len(self.sources))
      self.sources.append(source)
    return self._keys[key]

  def _usable(self, path: str) -> bool:
    """Whether image file `path` exists and has a supported format (else reported); a dependency."""
    self.dependencies.add(files.container(path))
    if not files.is_file(path):
      self.report.missing_file(path, "a texture")
      return False
    if not imaging.supported(path):
      suffix = files.suffix(path)
      self.report.unreadable_file(path, f"not a supported image format ({suffix})", name=f"texture.unsupported_format{suffix}")
      return False
    return True

  def add(
    self, source: str | os.PathLike[str] | Array | imaging.UdimSet, *, max_size: int | None, transfer: Transfer
  ) -> ImageId:
    """`SceneBuilder.add_image`."""
    imaging.check_max_size(max_size, "add_image")
    if isinstance(source, imaging.UdimSet):
      return self._add_udim(source, max_size=max_size, transfer=transfer)
    if isinstance(source, np.ndarray):
      imaging.check_array(source, "add_image")
      array = imaging.ImageSource(array=source, max_size=max_size, transfer=transfer)
      return self._register(("array", id(source), max_size, transfer), array)
    path = files.absolute(os.fspath(source))
    key = (path, max_size, transfer)
    if key in self._keys:
      return self._keys[key]
    if not self._usable(path):
      return NO_IMAGE
    return self._register(key, imaging.ImageSource(path=path, max_size=max_size, transfer=transfer))

  def _add_udim(self, udim: imaging.UdimSet, *, max_size: int | None, transfer: Transfer) -> ImageId:
    """A UDIM set's atlas: NO_IMAGE when a tile is missing or of an unsupported format (reported);
    every tile is a dependency."""
    key = ("udim", udim, max_size, transfer)
    if key in self._keys:
      return self._keys[key]
    usable = [self._usable(path) for _, path in udim.tiles]  # every tile checked and recorded
    if not all(usable):
      return NO_IMAGE
    self.report.count("images.udim")
    return self._register(key, imaging.ImageSource(udim=udim, max_size=max_size, transfer=transfer))

  def add_derived(self, derived: imaging.Derived) -> ImageId:
    """`SceneBuilder.add_derived_image`.

    Raises:
      ValueError: for a source that is not an image file (an array or a derived image).
    """
    if any(not src.path for src in derived.sources):
      raise ValueError(f"add_derived_image {derived.key!r}: every source must be an image file (ImageSource.path)")
    key = ("derived", derived.key)
    if key in self._keys:
      return self._keys[key]
    if not all(self._usable(src.path) for src in derived.sources):
      return NO_IMAGE
    self.report.count("images.derived")
    return self._register(
      key, imaging.ImageSource(transfer="srgb" if derived.encoding == "srgb" else "linear", derived=derived)
    )

  def probe(self, threads: int | None) -> list[imaging.ImageInfo]:
    """Every image's layout from its header; counts and downscales reported."""
    with self.report.timer("build.image_probe"):
      infos = parallel_map(imaging.probe, self.sources, threads)
    self.report.count("images", len(infos))
    self.report.count("texels", sum(i.width * i.height for i in infos))
    for info, source in zip(infos, self.sources, strict=True):
      if info.factor > 1:
        self.report.approx("texture.downscaled", source.name)
    return infos

  def table(self, infos: list[imaging.ImageInfo]) -> Images:
    """The `Images` table of the probed images; the decode sets the columns of
    their texels (`levels`, `offset`, `digest`)."""
    n = len(infos)
    columns = {
      "width": [i.width for i in infos],
      "height": [i.height for i in infos],
      "channels": [i.channels for i in infos],
      "pixel": [int(i.pixel) for i in infos],
      "levels": [1] * n,
      "offset": [0] * n,
      "digest": np.zeros((n, DIGEST_BYTES), np.uint8),
    }
    return Images.from_columns(columns, {"paths": [source.name for source in self.sources]})

  def source_digests(self, fold: Sequence[bool]) -> list[str]:
    """What each image is decoded from (files with their size and mtime, options), as a digest:
    equal ones decode alike. "" for an array. `fold`: whether each image's constant is one texel."""
    states = {d.path: d for d in rayw.stat_files(path for s in self.sources for path in _file_paths(s))}

    def digest(i: int, source: imaging.ImageSource) -> str:
      """The digest of image `i`."""
      if source.array is not None:
        return ""
      identity = repr((source, [states[path] for path in _file_paths(source)], fold[i]))
      return hashlib.blake2b(identity.encode(), digest_size=DIGEST_BYTES).hexdigest()

    return [digest(i, source) for i, source in enumerate(self.sources)]

  def decode(  # noqa: PLR0913  # the layouts and keyword-only decode options
    self,
    infos: list[imaging.ImageInfo],
    *,
    digests: list[str],
    fold: Sequence[bool],
    known: Mapping[str, blob.Decoded],
    mips: bool,
    threads: int | None,
  ) -> Iterator[blob.Decoded]:
    """Every image in order: the one `known` holds by source digest (`source_digests`), else
    decoded (`blob.decode_all`); failures reported.

    A failed image's entry in `digests` is cleared: the next build tries (and reports) it again.
    """
    fresh = [i for i, digest in enumerate(digests) if digest not in known]
    self.report.count("images.decoded", len(fresh))
    decoded = blob.decode_all([(self.sources[i], infos[i], fold[i]) for i in fresh], mips=mips, threads=threads)
    for i, digest in enumerate(digests):
      if digest in known:
        yield known[digest]
        continue
      image = next(decoded)
      if image.error:
        digests[i] = ""
        self.report.unreadable_file(self.sources[i].name, image.error, name=imaging.report_key(image.error))
      yield image
