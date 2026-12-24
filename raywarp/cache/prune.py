"""Bounds raywarp's disk caches by deleting their least recently used entries.

The caches grow with every scene, setting and code version seen, and nothing in them is ever needed:
a deleted entry is a miss that rebuilds it. After writing entries a cache calls `keep_under_limit`,
which prunes them all together to MAX_BYTES, and first the bakes alone to MAX_BAKES: every edit
of a scene stores new ones, 25 to 140 MB, and only an undone edit reads the old ones again. A load
that finds its entries never prunes. By hand:

  raywarp cache prune --max-gb 5      # or raywarp.cache.prune.prune(max_bytes)

Pruned: the `.rayw` scenes, bakes, textures, emissive fits and MDL conversions. Never pruned:

* a scene a running process has mapped (`paths.hold`; the other entries are read whole);
* the OptiX programs' PTX, made once by the setup (about 12 MB): scenes would compile it again;
* OptiX's cache (its own bound, `core/trace/optix/context.py`) and Warp's kernels
  (`warp.clear_kernel_cache()`);
* locks, temporaries and whatever else lives in the directory.

An entry's last use is its newest access or modification time. Linux updates a file's access time
at least once a day (`relatime`); loading a `.rayw` scene or a bake always does.
"""

from __future__ import annotations

import contextlib
import dataclasses
import stat
from collections.abc import Iterator
from pathlib import Path
from typing import Final, final

from raywarp.cache.paths import cache_dir, remove_unused

# What the caches may hold together after a write.
MAX_BYTES: Final = 20 << 30
MAX_BAKES: Final = 5 << 30
# The directories of the pruned caches (the `.rayw` scenes lie beside them).
CACHES: Final = ("bakes", "textures", "emissive", "mdl")
_SKIPPED: Final = (".lock", ".partial", ".tmp")
_GB: Final = 1 << 30


@final
@dataclasses.dataclass(frozen=True, slots=True)
class Entry:
  """One cache entry: its file, bytes and last use [s since the epoch]."""

  path: Path
  size: int
  used: float


@final
@dataclasses.dataclass(frozen=True, slots=True)
class Pruned:
  """What `prune` did: entries and bytes removed, bytes kept."""

  removed: int
  freed: int
  kept: int

  def __str__(self) -> str:
    """E.g. "removed 12 entries (3.40 GB), 19.90 GB kept"."""
    return f"removed {self.removed} entries ({self.freed / _GB:.2f} GB), {self.kept / _GB:.2f} GB kept"


def keep_under_limit(written: Path) -> None:
  """Prunes the bakes to MAX_BAKES when file `written` is one, then all the caches to MAX_BYTES;
  nothing for a file outside the cache directory (a `.rayw` the caller named)."""
  root = cache_dir()
  if root is not None and written.is_relative_to(root):
    if written.is_relative_to(root / "bakes"):
      _trim(_entries(root / "bakes", "**/*"), MAX_BAKES)
    prune(MAX_BYTES, root)


def prune(max_bytes: int, root: Path | None = None) -> Pruned:
  """Deletes the least recently used entries of the caches under `root` (default `cache_dir()`)
  until they hold at most `max_bytes` (see the module doc).

  Raises:
    ValueError: a negative `max_bytes`, or caching off (`RAYWARP_CACHE_DIR=""`) without `root`.
  """
  if max_bytes < 0:
    raise ValueError(f"max_bytes must be >= 0, got {max_bytes}")
  root = root if root is not None else cache_dir()
  if root is None:
    raise ValueError("caching is off (RAYWARP_CACHE_DIR is empty): nothing to prune")
  return _trim(entries_of(root), max_bytes)


def _trim(found: Iterator[Entry], max_bytes: int) -> Pruned:
  """Deletes the least recently used entries of `found` until they hold at most `max_bytes`."""
  entries = sorted(found, key=lambda e: e.used)
  total = sum(e.size for e in entries)
  removed = freed = 0
  for e in entries:
    if total - freed <= max_bytes:
      break
    if remove_unused(e.path):
      removed, freed = removed + 1, freed + e.size
  return Pruned(removed, freed, total - freed)


def entries_of(root: Path) -> Iterator[Entry]:
  """The entries of the pruned caches under `root`."""
  yield from _entries(root, "*.rayw")
  for name in CACHES:
    yield from _entries(root / name, "**/*")


def _entries(folder: Path, pattern: str) -> Iterator[Entry]:
  """The files of `folder` matching `pattern`; locks, temporaries (`paths.tmp_name`), symlinks and
  files deleted meanwhile aside."""
  for p in folder.glob(pattern):
    if p.name.endswith(_SKIPPED) or ".tmp-" in p.name:
      continue
    with contextlib.suppress(OSError):
      st = p.lstat()
      if stat.S_ISREG(st.st_mode):
        yield Entry(p, st.st_size, max(st.st_atime, st.st_mtime))


def sizes(root: Path | None = None) -> dict[str, int]:
  """Bytes held under the cache directory `root` (default `cache_dir()`; {} with caching off), per
  top-level directory (the pruned caches, OptiX's cache `optix`, ...)
  and "rayw" for the `.rayw` files beside them; largest first."""
  root = root if root is not None else cache_dir()
  if root is None:
    return {}
  out = {"rayw": sum(e.size for e in _entries(root, "*.rayw"))}
  for d in root.glob("*/"):
    if not d.is_symlink():
      out[d.name] = sum(e.size for e in _entries(d, "**/*"))
  return dict(sorted(out.items(), key=lambda kv: -kv[1]))
