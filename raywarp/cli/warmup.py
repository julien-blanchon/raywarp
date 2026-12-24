"""`raywarp warmup`: compile every program of raywarp for this machine, once.

  raywarp warmup [--device cuda:0]

Compiles what any scene and setting can ask for (`core/build/programs.py`) into Warp's and raywarp's
disk caches, for example in a Docker image (`RUN raywarp warmup`). It then writes a record of the
files it made, named by the digest of raywarp's sources, so that running it again ends at once.
An edited source has another digest: every program is looked up again, and those whose own code
changed are compiled.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING

from raywarp.cache.code_version import code_version
from raywarp.cache.paths import cache_dir, write_atomic
from raywarp.cli.common import Sub

if TYPE_CHECKING:
  import warp as wp


def register(sub: Sub) -> None:
  """Adds `warmup`."""
  p = sub.add_parser(
    "warmup",
    help="compile every program for this machine, once",
    description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  p.add_argument("--device", default="cuda:0", help="Warp device: cuda:0, cuda:N, or cpu (default: cuda:0)")
  p.set_defaults(run=run)


def run(args: argparse.Namespace) -> int:
  """Compiles every program, printing each one's time."""
  import warp as wp  # noqa: PLC0415

  from raywarp._base.threads import process_cores  # noqa: PLC0415
  from raywarp.core.build import programs  # noqa: PLC0415
  from raywarp.core.pipeline.platform.device import device_caps  # noqa: PLC0415
  from raywarp.core.trace.optix import ptx  # noqa: PLC0415

  if args.device.startswith("cuda") and not wp.get_cuda_device_count():
    raise SystemExit(f"device {args.device!r} requested, but no CUDA GPU is available (use --device cpu)")
  root = cache_dir()
  if root is None:
    raise SystemExit("raywarp's cache is off ($RAYWARP_CACHE_DIR is empty): nothing to keep the programs in")
  start = time.perf_counter()
  device = wp.get_device(args.device)
  optix = device_caps(device).optix.available
  record = root / "warmup" / f"{_setup_digest(device, optix=optix)}.json"
  if record.exists() and all(Path(file).exists() for file in json.loads(record.read_text())):
    print(f"every program is ready (checked in {time.perf_counter() - start:.1f} s)")
    return 0

  def warp_files(module: wp.Module) -> Path:
    wp.force_load(device=device, modules=[module], max_workers=0)
    return Path(wp.config.kernel_cache_dir or "") / module.get_module_identifier()

  # The OptiX programs take the longest, so they start first.
  jobs: dict[str, Callable[[], Path | None]] = {}
  if optix:
    jobs |= {str(source): lambda source=source: ptx.file(source) for source in programs.optix_programs()}
  jobs |= {module.name: lambda module=module: warp_files(module) for module in programs.warp_modules()}
  files: list[str] = []
  with ThreadPoolExecutor(process_cores(), thread_name_prefix="rw_warmup") as pool:
    running = {pool.submit(job): name for name, job in jobs.items()}
    for done in as_completed(running):
      files.append(str(done.result()))
      print(f"{time.perf_counter() - start:6.1f} s  {running[done]}", flush=True)
  write_atomic(record, lambda out: out.write(json.dumps(sorted(files)).encode()), "the record of a warmup")
  print(f"{len(jobs)} programs ready in {time.perf_counter() - start:.1f} s")
  return 0


def _setup_digest(device: wp.Device, *, optix: bool) -> str:
  """Digest of what decides the programs and their files: raywarp's sources, the installed packages
  (Warp, and those that enable parts of raywarp) and the device."""
  packages = sorted(f"{package.name} {package.version}" for package in importlib.metadata.distributions())
  parts = (code_version("raywarp"), packages, device.is_cuda, device.arch, optix)
  return hashlib.blake2b(repr(parts).encode(), digest_size=12).hexdigest()
