"""The process's worker threads: one per core it may use, shared by all host work.

`parallel_map` runs independent host work (numpy, Pillow and hashing release the GIL) on them;
`device.launch_bands` runs the bands of a CPU launch on them. A call from a worker runs in place:
a worker never waits for another one. Work that blocks (a staging slot, a network drive) has
threads of its own.
"""

from __future__ import annotations

import concurrent.futures
import itertools
import os
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final, final


@final
class _Worker(threading.local):
  """Per-thread flag of the worker threads."""

  inside = False


_WORKER: Final = _Worker()


def in_worker() -> bool:
  """Whether the calling thread is one of the shared worker threads."""
  return _WORKER.inside


def _start_worker(mask: set[int] | None) -> None:
  """Initialiser of a worker thread: marks it and gives it the process's affinity `mask` (a new
  thread inherits its creator's, which may be a narrower-pinned one)."""
  _WORKER.inside = True
  if mask is not None and sys.platform == "linux":
    os.sched_setaffinity(0, mask)


@final
class WorkerPool:
  """The process's worker threads, one per core of its affinity, created on first use by any
  thread (sized and pinned by the process's mask, not the caller's) under a lock: concurrent
  first callers share one pool (an unlocked cache let each build its own, whose threads then
  idled for the process's life)."""

  def __init__(self) -> None:
    """No threads yet."""
    self._lock = threading.Lock()
    self._pool: concurrent.futures.ThreadPoolExecutor | None = None

  def get(self) -> concurrent.futures.ThreadPoolExecutor:
    """The pool (created by the first call)."""
    with self._lock:
      if self._pool is None:
        self._pool = concurrent.futures.ThreadPoolExecutor(
          process_cores(), thread_name_prefix="rw_worker", initializer=_start_worker, initargs=(_process_mask(),)
        )
      return self._pool

  def forget(self) -> None:
    """After a fork, in the child: none of the parent's threads (nor its lock state) exist there."""
    self._lock = threading.Lock()
    self._pool = None


# The worker threads live as long as the process (`concurrent.futures` joins them at exit).
POOL: Final = WorkerPool()

# A forked child has none of the parent's threads (and maybe other cores): it makes its own pool
# (POSIX; Windows has no fork). A later `os.fork()` from a multi-threaded process gets Python's
# (3.12+) DeprecationWarning; the child does not deadlock: it never waits on the parent's worker
# threads, nor on a lock a parent thread held while forking.
if sys.platform != "win32":
  os.register_at_fork(after_in_child=POOL.forget)


def _process_mask() -> set[int] | None:
  """The process's CPU affinity (its main thread's on Linux: `sched_getaffinity(0)` would be the
  calling thread's); None where the OS has none."""
  if sys.platform == "linux":
    return os.sched_getaffinity(os.getpid())
  return None


_CGROUP_QUOTA: Final = Path("/sys/fs/cgroup/cpu.max")  # "<microseconds or max> <period>": a container's CPU limit


def process_cores() -> int:
  """The cores this process may use: its affinity mask, and its container's CPU limit (Linux)."""
  mask = _process_mask()
  cores = len(mask) if mask is not None else os.cpu_count() or 1
  if _CGROUP_QUOTA.exists():
    quota, period = _CGROUP_QUOTA.read_text().split()
    if quota != "max":
      cores = min(cores, max(1, int(quota) // int(period)))
  return cores


# Threads that compile programs. More shorten nothing: a build waits for its longest program.
_COMPILERS: Final = 32


def compile_threads() -> int:
  """The threads of a pool that compiles programs, one per core up to `_COMPILERS`: a machine of
  many cores may still limit the threads of a container."""
  return min(_COMPILERS, process_cores())


def parallel_map[T, R](fn: Callable[[T], R], items: Sequence[T], threads: int | None = None) -> list[R]:
  """`[fn(x) for x in items]` on at most `threads` of the worker threads (None: all of them); in
  place for one item, on one core and from a worker thread. `fn` must not block on other work.

  Every started item ends before this returns or raises, Ctrl-C included (none still writes the
  caller's arrays); the error is that of the first failing item, as in a loop.
  """
  lanes = 1 if in_worker() else min(len(items), process_cores() if threads is None else min(threads, process_cores()))
  if lanes <= 1:
    return [fn(x) for x in items]
  return _in_lanes(fn, items, lanes, POOL.get())


# Seconds of `waiting_map`'s work done in place before it starts threads.
_IN_PLACE: Final = 0.005


def waiting_map[T, R](fn: Callable[[T], R], items: Sequence[T], threads: int) -> list[R]:
  """`parallel_map` for work that waits instead of computing (file systems, the network): on up to
  `threads` threads of its own, more than there are cores. The items that are done within
  `_IN_PLACE` need none: 500 stats of a local disk end before 32 threads have started."""
  done: list[R] = []
  start = time.perf_counter()
  while len(done) < len(items) and time.perf_counter() - start < _IN_PLACE:
    done.append(fn(items[len(done)]))
  rest = items[len(done) :]
  if not rest:
    return done
  lanes = min(threads, len(rest))
  with concurrent.futures.ThreadPoolExecutor(lanes) as pool:
    return done + _in_lanes(fn, rest, lanes, pool)


def _in_lanes[T, R](fn: Callable[[T], R], items: Sequence[T], lanes: int, pool: concurrent.futures.Executor) -> list[R]:
  """The results of `items`, taken one after the other by `lanes` tasks of `pool` (one future per
  lane: a future costs more than a short item)."""
  results: dict[int, R] = {}
  errors: dict[int, BaseException] = {}
  todo = itertools.count()  # each lane takes the next index: one step of a C iterator, atomic

  def lane() -> None:
    """Runs the next items until none is left or one failed (the ones before it are started)."""
    while not errors and (i := next(todo)) < len(items):
      try:
        results[i] = fn(items[i])
      except BaseException as e:  # noqa: BLE001  # re-raised by the caller
        errors[i] = e

  tasks = [pool.submit(lane) for _ in range(lanes)]
  try:
    concurrent.futures.wait(tasks)
  except BaseException as e:  # noqa: BLE001  # Ctrl-C: raised below, once the started items ended
    errors[-1] = e
    concurrent.futures.wait(tasks)
  if errors:
    raise errors[min(errors)]
  return [results[i] for i in range(len(items))]
