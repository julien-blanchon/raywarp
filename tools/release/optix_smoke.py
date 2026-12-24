"""The release smoke of a built wheel's OptiX programs: the installed raywarp has every one of them
for the installed Warp, so that `raywarp warmup` compiles none. It needs no GPU.

  cd /tmp && python -I REPO/tools/release/optix_smoke.py

Run it once with each release of `raywarp/_warp_versions.py`. It asks for each program as the
warmup does, with the compiler replaced by an error, and exits non-zero when one is not in the
package.
"""

from __future__ import annotations

import sys

import warp as wp

from raywarp.core.build.programs import optix_programs
from raywarp.core.trace.optix import ptx


def _refuse(module: wp.Module) -> bytes:
  raise LookupError(f"{module.name} would be compiled")


def main() -> int:
  ptx.compile_ptx = _refuse
  sources = optix_programs()
  missing = []
  for source in sources:
    try:
      file = ptx.file(source)
    except LookupError:
      file = None
    # A file of the user's cache does not count: another machine has none.
    if file is None or ptx.SHIPPED not in file.parents:
      missing.append(source)
  for source in missing:
    print(f"not in the package for Warp {wp.config.version}: {source}")
  print(f"{len(sources) - len(missing)} of {len(sources)} OptiX programs shipped for Warp {wp.config.version}")
  return 1 if missing else 0


if __name__ == "__main__":
  sys.exit(main())
