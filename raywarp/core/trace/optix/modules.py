"""OptiX modules: a program's PTX compiled by OptiX for this GPU, scene and settings.

OptiX keeps each compiled module in its own disk cache (`context.device_context`), so a module is
compiled once per machine and driver, and this process keeps the ones it created.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import sys
import threading
import time
from collections.abc import Generator, Sequence
from typing import TYPE_CHECKING, Final

from raywarp.cache.locks import locked
from raywarp.cache.paths import cache_dir
from raywarp.core.trace.optix import ptx
from raywarp.core.trace.optix.pipeline import curves_module, record_options

if TYPE_CHECKING:
  from raywarp.core.trace.optix.context import DeviceContext, OptixObject
  from raywarp.core.trace.optix.device.program_module import ProgramSource
  from raywarp.core.trace.optix.pipeline import ModuleRecord

type Job = tuple[ProgramSource, ModuleRecord]

# The modules of this process, by OptiX context, programs and compile options.
_MODULES: Final[dict[tuple[int, ProgramSource, ModuleRecord], OptixObject]] = {}
_LOCK: Final = threading.Lock()
_PROGRESS_FIRST_S: Final = 3.0
_PROGRESS_EVERY_S: Final = 30.0


def load(ctx: DeviceContext, jobs: Sequence[Job]) -> list[OptixObject]:
  """The OptiX module of each job (programs, compile options), the missing ones created at the same
  time."""
  missing = [job for job in dict.fromkeys(jobs) if (ctx.handle, *job) not in _MODULES]
  if missing:
    with concurrent.futures.ThreadPoolExecutor(len(missing), thread_name_prefix="rw_optix_module") as pool:
      for job, module in zip(missing, pool.map(lambda job: create(ctx, ptx.get(job[0]), job[1]), missing), strict=True):
        with _LOCK:
          kept = _MODULES.setdefault((ctx.handle, *job), module)
        if kept is not module:  # another thread created it meanwhile
          module.destroy()
  return [_MODULES[(ctx.handle, *job)] for job in jobs]


def create(ctx: DeviceContext, code: bytes, record: ModuleRecord) -> OptixObject:
  """The OptiX module of PTX `code` with options `record`. One process creates it at a time: the
  others wait, then read it from OptiX's disk cache."""
  name = hashlib.blake2b(code + repr(record).encode(), digest_size=12).hexdigest()
  root = cache_dir()
  lock = contextlib.nullcontext() if root is None else locked(root / "optix" / "locks" / f"{name}.lock")
  options = record_options(record)
  with lock, _progress(name):
    try:
      if not record.bound:  # the hit programs' module: a scene with curves also needs this one
        curves_module(ctx, options)
      return ctx.module(options.module, options.pipeline, code)
    except Exception as e:
      raise RuntimeError(f"OptiX could not create the program module: {e}") from e


@contextlib.contextmanager
def _progress(name: str) -> Generator[None]:
  """Says on stderr that module `name` compiles, once that takes longer than `_PROGRESS_FIRST_S`."""
  done = threading.Event()
  start = time.monotonic()

  def watch() -> None:
    wait = _PROGRESS_FIRST_S
    while not done.wait(wait):
      print(
        f"raywarp: compiling OptiX module {name[:8]} for this GPU driver, once ({time.monotonic() - start:.0f} s)...",
        file=sys.stderr,
        flush=True,
      )
      wait = _PROGRESS_EVERY_S

  thread = threading.Thread(target=watch, name="rw_optix_progress", daemon=True)
  thread.start()
  try:
    yield
  finally:
    done.set()
    thread.join()
