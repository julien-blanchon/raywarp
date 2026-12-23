"""Compiles the OptiX programs a wheel ships, so that an installed raywarp compiles none.

  python -m tools.release.optix_programs [-j N]

Writes the PTX of every program as `raywarp/data/optix/<key>.ptx.xz` (`ptx.SHIPPED`), which
`ptx.get` reads before it compiles. Run it before building the wheel; a program whose code changed
since has another key and is compiled on the user's machine.
"""

from __future__ import annotations

import argparse
import lzma
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import warp as wp

from raywarp.core.build.programs import optix_programs
from raywarp.core.trace.optix import ptx


def write(folder: Path, name: str, module: wp.Module) -> int:
  """Compiles `module` into `folder` as `name`; the file's bytes."""
  code = lzma.compress(ptx.compile_ptx(module), preset=9 | lzma.PRESET_EXTREME)
  path = folder / f"{name}.ptx.xz"
  path.write_bytes(code)
  return len(code)


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("-j", type=int, default=8, help="programs compiled at the same time")
  jobs = p.parse_args().j
  wp.init()
  start = time.perf_counter()
  modules = {}
  for source in optix_programs():
    module = source.define()
    modules[ptx.key(module)] = (source, module)
  shutil.rmtree(ptx.SHIPPED, ignore_errors=True)
  ptx.SHIPPED.mkdir(parents=True)
  total = 0
  with ThreadPoolExecutor(jobs) as pool:
    running = {pool.submit(write, ptx.SHIPPED, name, module): source for name, (source, module) in modules.items()}
    for done in as_completed(running):
      total += done.result()
      print(f"{time.perf_counter() - start:6.0f} s  {done.result() >> 10:5d} KB  {running[done]}", flush=True)
  print(f"{len(modules)} programs, {total / 1e6:.1f} MB")
  return 0


if __name__ == "__main__":
  sys.exit(main())
