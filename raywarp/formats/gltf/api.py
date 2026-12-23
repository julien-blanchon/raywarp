"""`rw.formats.gltf.scene` / `load`: glTF 2.0 (.gltf / .glb) -> GpuScene / Scene.

`to_scene.read` reads the file into a `SceneBuilder`; with a cache, `load` keeps the built scene as
`<cache dir>/<stem>-<key>.rayw`, as `rw.formats.usd.load` does.
"""

from __future__ import annotations

import functools
import os
import typing
from pathlib import Path
from typing import TYPE_CHECKING, Final

from raywarp.cache import paths as cache_paths
from raywarp.cache.code_version import code_version
from raywarp.core.pipeline.upload.build import upload
from raywarp.core.pipeline.upload.options import DEFAULT_SCENE_OPTIONS, SceneOptions
from raywarp.scene.build import cached
from raywarp.scene.images import blob
from raywarp.scene.model import rayw
from raywarp.scene.model.scene import Scene

if TYPE_CHECKING:
  import warp as wp

  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene
  from raywarp.scene.lighting.rig import Lighting

# Third-party libraries whose versions enter the direct glTF `.rayw` cache key.
_GLTF_LIBRARIES: Final = ("Pillow", "numpy")

# The packages that decide what a glTF converts to: their digest is part of the cache key.
_CODE: Final = ("raywarp.formats.gltf", "raywarp.scene", "raywarp._base")

# The file suffixes of a glTF 2.0 asset (JSON or binary).
_SUFFIXES: Final = (".gltf", ".glb")


def _source(source: str | os.PathLike[str]) -> Path:
  """The path of glTF file `source`.

  Raises:
    ValueError: for a file that is not a .gltf / .glb (another format's would fail as bad JSON).
  """
  path = Path(source)
  if path.suffix.lower() not in _SUFFIXES:
    raise ValueError(f"{path}: not a glTF file (.gltf / .glb; a USD stage loads with rw.formats.usd.load)")
  return path


def _read_direct(source: Path, *, options: SceneOptions):
  """Direct glTF -> SceneBuilder read (`to_scene.read`)."""
  from raywarp.formats.gltf.to_scene import read  # noqa: PLC0415

  return read(source, options=options)


def _gltf_cache_key(source: Path, *, options: SceneOptions, mips: bool) -> rayw.CacheKey:
  """The `.rayw` cache key for direct glTF loading of `source`."""
  return rayw.CacheKey(
    adapter="gltf",
    source=os.path.abspath(os.fspath(source)),
    options={"max_texture_size": options.max_texture_size, "missing_files": options.missing_files, "mips": mips},
    code=code_version(*_CODE),
    libraries=rayw.installed_versions(*_GLTF_LIBRARIES),
  )


def _check_arguments(options: SceneOptions, *, threads: int | None, verify: rayw.Verify) -> None:
  """Validates `load` / `scene` arguments before reading."""
  if not isinstance(options, SceneOptions):
    raise TypeError(f"options must be a rw.SceneOptions, got {type(options).__module__}.{type(options).__name__}")
  blob.worker_count(threads)
  if verify not in typing.get_args(rayw.Verify.__value__):
    raise ValueError(f"verify must be one of {list(typing.get_args(rayw.Verify.__value__))}, got {verify!r}")


def load(  # noqa: PLR0913  # the source and keyword-only options
  source: str | os.PathLike[str],
  *,
  options: SceneOptions = DEFAULT_SCENE_OPTIONS,
  lighting: Lighting | None = None,
  cache: str | os.PathLike[str] | bool | None = True,  # a location, True (the cache directory) or None
  mips: bool = False,
  threads: int | None = None,
  verify: rayw.Verify = "files",
) -> Scene:
  """Loads a glTF 2.0 file directly into a canonical OpenPBR host `Scene` (with `.rayw` caching
  matching `rw.formats.usd.load`).

  Args:
    source: the .gltf / .glb file.
    options: the options every adapter shares (`rw.SceneOptions`).
    lighting: lights, ambient, environment maps and headlight added to the asset's.
    cache: cache directory, a `.rayw` file path, True (the default: the cache directory, as
      `rw.formats.usd.load`; no cache when $RAYWARP_CACHE_DIR is empty) or None (no cache).
    mips: store full mip chains in the scene.
    threads: image decode threads.
    verify: what a cached scene's freshness compares besides its key ("files" or "source").

  Raises:
    TypeError, ValueError: for invalid options, threads or verify.
    ValueError: for a file that is not a .gltf / .glb.
  """
  path = _source(source)
  _check_arguments(options, threads=threads, verify=verify)  # before any read
  location = cache_paths.location(cache)
  build = functools.partial(_read_direct, path, options=options)
  if location is None:
    host = build().build(mips=mips, threads=threads)
  else:
    key = _gltf_cache_key(path, options=options, mips=mips)
    host = cached.load(key, location, build, mips=mips, threads=threads, verify=verify)
  return host if lighting is None else host.with_lighting(lighting)


def scene(  # noqa: PLR0913  # the source and keyword-only options
  source: str | os.PathLike[str],
  *,
  options: SceneOptions = DEFAULT_SCENE_OPTIONS,
  lighting: Lighting | None = None,
  device: wp.DeviceLike = None,
  cache: str | os.PathLike[str] | bool | None = True,  # a location, True (the cache directory) or None
  mips: bool = False,
  threads: int | None = None,
  verify: rayw.Verify = "files",
) -> GpuScene[None]:
  """A glTF 2.0 file as a GpuScene on `device`: `load` (see its arguments), then `rw.upload` with
  `options` (the asset's poses are static)."""
  host = load(source, options=options, lighting=lighting, cache=cache, mips=mips, threads=threads, verify=verify)
  return upload(host, device, options=options)
