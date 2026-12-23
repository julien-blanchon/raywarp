r"""The `.rayw` scene cache: one file of raw arrays, loaded with a single memory map.

Layout (little endian)::

  [0, 16)        magic b"RAYW" + format version (uint32) + 8 reserved bytes
  [256, ...)     every array of the scene, raw C-order bytes, each 256-byte aligned
  ...            JSON header: {"version", "arrays": {name: [dtype, shape, offset]}, "report",
  "meta"}
  last 24 bytes  header offset (uint64), header length (uint64), b"RAYWEND\0"

The file is written front to back, the header last: the texel blob while its images decode. A crash
leaves no valid file: each writer writes its own temporary file
`<name>.tmp-<host>-<pid>-<token>` next to the destination and renames it into place on success;
`cache.paths.remove_stale` deletes the ones of crashed writers. A load reads the trailer and
header, maps the file once and takes a zero-copy view per array: its cost does not depend on the
object count.

Freshness (any adapter): a cached scene records what it was built from in its metadata, a
`CacheKey` (adapter, source file name, options, the digest of the converter's code, the versions
of the libraries it reads with) and its `Dependency` list (every file read, missing
ones included, with mtime and size, relative to the source's directory). `load_cached`
compares both, the files through one listing per directory (`list_files`: a network mount serves a
listing in one round trip, a stat each in one of their own). Read on another machine, a cached scene
stays fresh where its sources sit at another path but keep their names, sizes and mtimes.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import functools
import hashlib
import json
import math
import os
import stat
import struct
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import BinaryIO, Final, Literal, Self, final

import numpy as np

from raywarp.cache.paths import DEFAULT_DIR, cache_dir, hold, remove_stale, tmp_name
from raywarp.scene.model.types import ALIGN, Array, Json, itemsize

MAGIC: Final = b"RAYW"
END: Final = b"RAYWEND\0"
# Format version of `.rayw` files; bumped whenever the on-disk layout or schema changes.
VERSION: Final = 1
# The file name suffix.
SUFFIX: Final = ".rayw"
_TRAILER: Final = struct.Struct("<QQ8s")
# Parallel stats of a freshness check (network file systems serve several at a time).
STAT_THREADS: Final = 32
# What a freshness check compares with the files now: every dependency or the source (`fresh`).
type Verify = Literal["files", "source"]
# Array layout of a file: name -> [dtype string, shape, byte offset].
type Layout = dict[str, tuple[str, list[int], int]]


def align(n: int) -> int:
  """`n` rounded up to a multiple of ALIGN."""
  return (n + ALIGN - 1) // ALIGN * ALIGN


@final
class Writer:
  """Writes a `.rayw` file front to back: its arrays, then the header (`close`).

  A context manager: leaving it without `close` deletes the partial file.
  """

  def __init__(self, path: str | os.PathLike[str]) -> None:
    """Creates the temporary file of `path`."""
    self.path = Path(path)
    self.path.parent.mkdir(parents=True, exist_ok=True)
    remove_stale(self.path)
    self.tmp = self.path.with_name(tmp_name(self.path))  # same file system: an atomic rename
    self.layout: Layout = {}
    self._file = self.tmp.open("xb")
    self._end = 0

  def __enter__(self) -> Self:
    """Writes the magic."""
    self._put([np.frombuffer(MAGIC + struct.pack("<I", VERSION), np.uint8)])
    return self

  def __exit__(self, *error: object) -> None:
    """Deletes the partial file of a writer that did not `close`."""
    self._file.close()
    self.tmp.unlink(missing_ok=True)

  def _put(self, arrays: Iterable[Array]) -> None:
    """Appends the bytes of `arrays`, then zeros up to ALIGN."""
    for array in arrays:
      if array.nbytes:
        self._file.write(memoryview(np.ascontiguousarray(array)).cast("B"))
        self._end += array.nbytes
    padding = align(self._end) - self._end
    self._file.write(bytes(padding))
    self._end += padding

  def write(self, name: str, array: Array) -> None:
    """Appends array `name`."""
    self.layout[name] = (array.dtype.str, list(array.shape), self._end)
    self._put([array])

  def extend(self, name: str, parts: Sequence[Array]) -> int:
    """Appends the bytes of `parts` to byte array `name` (new, or the last one written); their
    offset in it, a multiple of ALIGN."""
    _, (size,), start = self.layout.setdefault(name, ("|u1", [0], self._end))
    if start + size != self._end:
      raise ValueError(f"{name}: only the last array of a file grows")
    self._put(parts)
    self.layout[name] = ("|u1", [self._end - start], start)
    return size

  def close(self, header: Mapping[str, Json]) -> None:
    """Appends the JSON header (plus the version and the array layout) and moves the file into
    place (no fsync: it is a cache)."""
    data = json.dumps({**header, "version": VERSION, "arrays": self.layout}, separators=(",", ":")).encode()
    self._file.write(data + _TRAILER.pack(self._end, len(data), END))
    self._file.close()
    self.tmp.replace(self.path)


def read_header(path: str | os.PathLike[str]) -> dict[str, Json]:
  """The JSON header of a `.rayw` file (raises ValueError if it is not a complete one of this
  format version)."""
  with Path(path).open("rb") as file:
    header, _, bin_version = _any_header(file)
  if bin_version != VERSION or header.get("version") != VERSION:
    raise ValueError(f"{path}: .rayw version ({bin_version}, {header.get('version')}) (expected {VERSION})")
  return header


def _any_header(file: BinaryIO) -> tuple[dict[str, Json], int, int]:
  """(JSON header, array-region end, binary header version) of an open `.rayw`, any format version
  (else ValueError).

  Read and map the same descriptor: an atomic replacement of its path must not mix generations.
  """
  head = file.read(8)
  if len(head) < 8 or head[:4] != MAGIC:
    raise ValueError(f"{file.name}: not a .rayw file")
  (bin_version,) = struct.unpack("<I", head[4:8])
  size = file.seek(0, os.SEEK_END)
  if size < ALIGN + _TRAILER.size:
    raise ValueError(f"{file.name}: truncated .rayw file")
  file.seek(-_TRAILER.size, os.SEEK_END)
  offset, length, end = _TRAILER.unpack(file.read(_TRAILER.size))
  if end != END or offset < ALIGN or offset + length != size - _TRAILER.size:
    raise ValueError(f"{file.name}: invalid .rayw header bounds")
  file.seek(offset)
  header = json.loads(file.read(length))
  if not isinstance(header, dict):
    raise ValueError(f"{file.name}: malformed .rayw header")
  return header, offset, bin_version


def _layout(header: Mapping[str, Json]) -> Layout:
  """The array layout of a header (ValueError when malformed)."""
  found = header.get("arrays")
  if not isinstance(found, dict):
    raise ValueError("a .rayw header without arrays")
  arrays: dict[str, Json] = found  # annotated: pyrefly loses the element type of a narrowed Json
  layout: Layout = {}
  for name, entry in arrays.items():
    match entry:
      case [str(dtype), list(shape), int(offset)] if type(offset) is int and all(type(n) is int and n >= 0 for n in shape):
        layout[name] = (dtype, [n for n in shape if isinstance(n, int)], offset)
      case _:
        raise ValueError(f"a .rayw header with a malformed array entry {name}")
  return layout


def load(path: str | os.PathLike[str]) -> tuple[dict[str, Array], dict[str, Json]]:
  """(arrays, header) of a `.rayw` file: one memory map, one zero-copy view per array."""
  with Path(path).open("rb") as file:
    header, data_end, bin_version = _any_header(file)
    if bin_version != VERSION or header.get("version") != VERSION:
      raise ValueError(f"{path}: .rayw version ({bin_version}, {header.get('version')}) (expected {VERSION})")
    hold(file)  # as long as the map lives
    mm = np.memmap(file, dtype=np.uint8, mode="r")
  return _views(path, header, data_end, mm), header


def load_cached(
  path: str | os.PathLike[str], key: CacheKey, *, verify: Verify = "files"
) -> tuple[dict[str, Array], dict[str, Json], bool] | None:
  """(arrays, header, whether its files are unchanged: `verify`, see `unchanged`) of `.rayw` file
  `path` when it was built for `key`, else None (also for a missing or malformed file)."""
  try:
    arrays, header = load(path)
  except (OSError, ValueError):
    return None
  meta = header.get("meta")
  entry = meta.get("cache") if isinstance(meta, dict) else None
  if not isinstance(meta, dict) or not isinstance(entry, dict) or entry.get("key") != key.to_json():
    return None
  with contextlib.suppress(OSError):  # a read-only cache
    os.utime(path, ns=(time.time_ns(), Path(path).stat().st_mtime_ns))  # its last use (`cache.prune`)
  return arrays, header, unchanged(meta, key, verify)


# Upper bound on the product of non-zero dimensions of a zero-element array (rejects absurd
# shapes like (0, 1 << 60) that pass nbytes == 0 <= data_end).
_MAX_EMPTY_STRIDE: Final = 1 << 30


def _validate_dtype_shape(path: str | os.PathLike[str], name: str, dtype_str: str, shape: list[int]) -> tuple[np.dtype, int]:
  """Validates an array's dtype string and shape; returns `(dtype, nbytes)`."""
  try:
    dtype = np.dtype(dtype_str)
  except TypeError as exc:
    raise ValueError(f"{path}: invalid dtype {dtype_str!r} of array {name}") from exc
  size = itemsize(dtype)
  if any(n > sys.maxsize for n in shape):
    raise ValueError(f"{path}: invalid shape {shape} of array {name}")
  nbytes = math.prod(shape) * size
  if nbytes == 0 and math.prod((n for n in shape if n > 0), start=1) > _MAX_EMPTY_STRIDE:
    raise ValueError(f"{path}: invalid empty shape {shape} of array {name}")
  hasobject = dtype.hasobject  # pyrefly: ignore[missing-attribute]  # numpy stubs omit this dtype flag
  if hasobject or size == 0:
    raise ValueError(f"{path}: invalid dtype of array {name}")
  return dtype, nbytes


def _views(path: str | os.PathLike[str], header: Mapping[str, Json], data_end: int, mm: Array) -> dict[str, Array]:
  """One zero-copy view per array of a header's layout into the file's memory map `mm`."""
  arrays: dict[str, Array] = {}
  for name, (dtype_str, shape, offset) in _layout(header).items():
    dtype, nbytes = _validate_dtype_shape(path, name, dtype_str, shape)
    if offset < ALIGN or offset % ALIGN or offset + nbytes > data_end:
      raise ValueError(f"{path}: invalid byte range of array {name}")
    arrays[name] = mm[offset : offset + nbytes].view(dtype).reshape(shape)
  return arrays


# Freshness ------------------------------------------------------------------------------------


@functools.cache
def installed_versions(*distributions: str) -> dict[str, str]:
  """Distribution name -> installed version ("none" when absent), from the `*.dist-info` (or
  `*.egg-info`) directories of `sys.path` (the first found, as the import system;
  `importlib.metadata` costs ~50 ms to import)."""
  want = {_normalized(d): d for d in distributions}
  found: dict[str, str] = {}
  for entry in sys.path:
    try:
      names = os.listdir(entry or ".")
    except OSError:
      continue
    for name in names:
      if name.endswith((".dist-info", ".egg-info")):
        project, _, version = name.removesuffix(".dist-info").removesuffix(".egg-info").partition("-")
        version = version.split("-py")[0]  # an .egg-info name may end in -py3.12
        key = _normalized(project)
        if key in want and want[key] not in found:
          found[want[key]] = version
  return {d: found.get(d, "none") for d in distributions}


def _normalized(name: str) -> str:
  """A distribution name normalized as in its `.dist-info` directory name (PEP 503 / 427)."""
  return "_".join(part for part in name.lower().replace("-", "_").replace(".", "_").split("_") if part)


@final
@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class CacheKey:
  """What a cached scene is built from, besides its files: compared on every load.

  Attributes:
    adapter: the adapter that read the source ("usd").
    source: absolute path of the source. Its directory is the root the dependencies are recorded
      relative to; only its file name is compared (a cached scene moved with its sources, or read
      on another machine mounting them elsewhere, stays fresh).
    options: the adapter and build options that change the scene (JSON values).
    code: the digest of the code that builds the scene (`cache.code_version`).
    libraries: distribution -> version of the third-party libraries the build reads with.
  """

  adapter: str
  source: str
  options: dict[str, Json]
  code: str
  libraries: dict[str, str] = dataclasses.field(default_factory=dict)

  @property
  def root(self) -> Path:
    """The directory the dependencies are recorded relative to (the source's)."""
    return Path(self.source).parent

  def to_json(self) -> dict[str, Json]:
    """The compared JSON form (stored in the scene metadata, `meta["cache"]["key"]`)."""
    libraries: dict[str, Json] = dict(self.libraries)
    return {
      "adapter": self.adapter,
      "source": Path(self.source).name,
      "options": self.options,
      "code": self.code,
      "libraries": libraries,
    }

  def file_name(self) -> str:
    """`<source stem>-<digest of the adapter, source path and options>.rayw`: a code or library
    change rebuilds the same file (`fresh` compares the whole key) instead of leaving a stale copy
    behind."""
    named = {"adapter": self.adapter, "source": self.source, "options": self.options}
    digest = hashlib.sha1(json.dumps(named, sort_keys=True).encode()).hexdigest()[:16]
    return f"{Path(self.source).stem}-{digest}{SUFFIX}"


def cache_file(
  key: CacheKey,
  cache: str | os.PathLike[str] | bool,  # noqa: FBT001 (a path or True: the adapters' `cache` option)
) -> Path:
  """The `.rayw` file of `key`: `cache` itself when it names one, else a file in directory `cache`.

  `cache` True means `cache_dir()` (DEFAULT_DIR when caching is off).
  """
  if isinstance(cache, bool):
    if not cache:
      raise ValueError("cache=False names no file")
    return (cache_dir() or Path(DEFAULT_DIR).expanduser()) / key.file_name()
  if os.fspath(cache).endswith(SUFFIX):
    return Path(cache).expanduser()
  return Path(cache).expanduser() / key.file_name()


@final
@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class Dependency:
  """A file a scene was read from: absolute path, mtime and size (-1, -1: missing when read)."""

  path: str
  mtime_ns: int
  size: int

  def to_json(self, root: Path) -> list[Json]:
    """[path, mtime_ns, size]: the path relative to `root` for a file under it, else absolute (a
    file outside the source's tree is the same file wherever the tree is mounted)."""
    try:
      relative = os.path.relpath(self.path, root)
    except ValueError:
      return [self.path, self.mtime_ns, self.size]
    inside = relative != os.pardir and not relative.startswith(os.pardir + os.sep)
    return [relative if inside else self.path, self.mtime_ns, self.size]


def _stat(path: str) -> Dependency:
  """The `Dependency` of `path` now (a missing or non-regular file is -1, -1)."""
  try:
    st = Path(path).stat()
  except OSError:
    return Dependency(path=path, mtime_ns=-1, size=-1)
  if not stat.S_ISREG(st.st_mode):
    return Dependency(path=path, mtime_ns=-1, size=-1)
  return Dependency(path=path, mtime_ns=st.st_mtime_ns, size=st.st_size)


def stat_files(paths: Iterable[str]) -> list[Dependency]:
  """`Dependency` of every path (sorted, unique), stat-ed in parallel (one synchronous pass)."""
  unique = sorted(set(paths))
  if len(unique) <= 1:
    return [_stat(p) for p in unique]
  with concurrent.futures.ThreadPoolExecutor(min(STAT_THREADS, len(unique))) as pool:
    return list(pool.map(_stat, unique))


def record(meta: dict[str, Json], key: CacheKey, dependencies: Iterable[str], *, since_ns: int) -> None:
  """Stores `key` and the current state of `dependencies` (absolute paths) in scene metadata
  `meta`, the paths of files under `key.root` relative to it (`Dependency.to_json`).

  `since_ns`: when the build started reading (`time.time_ns()`); a file modified since may have
  been read before its edit, so it is recorded as unknown (the next load rebuilds). File systems
  stamp times at their tick, never later: an edit made before the start is never flagged; one
  within a tick after it can be missed.
  """
  states = stat_files(dependencies)
  rows: list[Json] = [
    (Dependency(path=d.path, mtime_ns=-1, size=-1) if d.mtime_ns >= since_ns else d).to_json(key.root) for d in states
  ]
  meta["cache"] = {"key": key.to_json(), "dependencies": rows}


def recorded_dependencies(meta: Mapping[str, Json], root: Path) -> list[Dependency]:
  """The dependencies `record` stored in `meta`, as absolute paths (relative ones under `root`;
  none when it holds no cache record)."""
  entry = meta.get("cache")
  found = entry.get("dependencies") if isinstance(entry, dict) else None
  rows: list[Json] = found if isinstance(found, list) else []  # annotated as in `_layout`
  out: list[Dependency] = []
  for row in rows:
    match row:
      case [str(path), int(mtime), int(size)] if type(mtime) is int and type(size) is int:
        out.append(Dependency(path=os.path.normpath(os.path.join(root, path)), mtime_ns=mtime, size=size))
  return out


def unchanged(meta: dict[str, Json], key: CacheKey, verify: Verify = "files") -> bool:
  """Whether the dependencies recorded in `meta` are as they were.

  `verify`: "files" compares every recorded dependency with the files now; "source" only the source
  itself (one stat), for caches whose other inputs the caller has checked or knows immutable (e.g.
  prepared scenes checked against a read-only bucket listing): on a network mount a stat costs a
  round trip each (904 files: 0.25 to 14 s on a FUSE bucket mount).
  """
  recorded = recorded_dependencies(meta, key.root)
  entry = meta.get("cache")
  rows = entry.get("dependencies") if isinstance(entry, dict) else None
  if not isinstance(rows, list) or len(recorded) != len(rows):
    return False
  if verify == "source":
    source = os.path.normpath(key.source)
    recorded = [d for d in recorded if d.path == source]
    if len(recorded) != 1:
      return False
  return all(state == d for d, state in zip(recorded, list_files(d.path for d in recorded), strict=True))


def list_files(paths: Iterable[str]) -> list[Dependency]:
  """`Dependency` of every path (in order), read from one listing per directory, the directories
  listed in parallel.

  A network file system (FUSE bucket mounts) serves a listing with its entries' attributes in one
  round trip but each first stat of a file in a round trip of its own, which it does not overlap:
  904 files in 6 directories take 0.25 s listed and ~16 s stat-ed on a bucket mount.
  """
  wanted = list(paths)
  by_dir: dict[str, set[str]] = {}
  for p in wanted:
    by_dir.setdefault(os.path.dirname(p), set()).add(os.path.basename(p))
  if not by_dir:
    return []
  workers = min(STAT_THREADS, len(by_dir))
  with concurrent.futures.ThreadPoolExecutor(workers) as pool:
    listed = dict(zip(by_dir, pool.map(_listing, by_dir.items()), strict=True))
  missing = (-1, -1)
  out: list[Dependency] = []
  for p in wanted:
    mtime, size = listed[os.path.dirname(p)].get(os.path.basename(p), missing)
    out.append(Dependency(path=p, mtime_ns=mtime, size=size))
  return out


def _listing(item: tuple[str, set[str]]) -> dict[str, tuple[int, int]]:
  """The (mtime_ns, size) by name of the regular files among `names` in `directory` (symbolic
  links followed, as `_stat`); a directory that cannot be listed holds none."""
  directory, names = item
  out: dict[str, tuple[int, int]] = {}
  try:
    with os.scandir(directory) as entries:
      for entry in entries:
        if entry.name in names:
          with contextlib.suppress(OSError):
            st = entry.stat()
            if stat.S_ISREG(st.st_mode):
              out[entry.name] = (st.st_mtime_ns, st.st_size)
  except OSError:
    pass
  return out
