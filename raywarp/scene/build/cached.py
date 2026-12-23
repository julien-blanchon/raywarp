"""A scene read through its `.rayw` cache file: the one load path of every format."""

from __future__ import annotations

import os
import time
from collections.abc import Callable

from raywarp.cache.prune import keep_under_limit
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model import rayw
from raywarp.scene.model.scene import Scene


def load(
  key: rayw.CacheKey,
  cache: str | os.PathLike[str],
  read: Callable[[], SceneBuilder],
  *,
  mips: bool = False,
  threads: int | None = None,
  verify: rayw.Verify = "files",
) -> Scene:
  """The scene of `key`: memory-mapped from its file in `cache` while every file it was read from is
  unchanged, else read again and written there.

  A scene read again takes the images whose files did not change from the old file.

  Args:
    key: what the scene is built from, besides its files.
    cache: a cache directory, or a `.rayw` file.
    read: reads the source into a builder, its files recorded in `SceneBuilder.dependencies`.
    mips: store full mip chains (part of `key.options`).
    threads: image decode threads.
    verify: which files are compared (`rayw.unchanged`).
  """
  start, started = time.perf_counter(), time.time_ns()
  path = rayw.cache_file(key, cache)
  found = Scene.load_cached(path, key, verify=verify)
  previous, unchanged = (None, False) if found is None else found
  if previous is not None and unchanged:
    previous.report.timings["warm_load"] = time.perf_counter() - start
    return previous
  builder = read()
  rayw.record(builder.meta, key, builder.dependencies, since_ns=started)
  scene = builder.build(path, mips=mips, threads=threads, previous=previous)
  keep_under_limit(path)
  scene.report.timings["total"] = time.perf_counter() - start
  return scene
