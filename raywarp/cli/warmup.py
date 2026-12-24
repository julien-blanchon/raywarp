"""`raywarp warmup`: compile every program of raywarp for this machine, once.

  raywarp warmup [--device cuda:0] [--software]

Compiles what any scene and setting can ask for (`core/build/programs.py`) into Warp's and raywarp's
disk caches. It needs the GPU the programs will run on: an image build without one can prepare the
CPU's programs only (`--device cpu`). It then writes a record of the
files it made, named by the digest of raywarp's sources, so that running it again ends at once.
An edited source has another digest: every program is looked up again, and those whose own code
changed are compiled.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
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
  p.add_argument(
    "--software",
    action="store_true",
    help="also compile the software traversal's pixel programs (several minutes; a device without OptiX always does)",
  )
  p.set_defaults(run=run)


def run(args: argparse.Namespace) -> int:
  """Compiles every program, printing each one's time."""
  import warp as wp  # noqa: PLC0415

  from raywarp._base.threads import compile_threads  # noqa: PLC0415
  from raywarp.core.build import programs  # noqa: PLC0415
  from raywarp.core.pipeline.platform.device import device_caps  # noqa: PLC0415
  from raywarp.core.trace.optix import modules, ptx  # noqa: PLC0415
  from raywarp.core.trace.optix.context import cache_location, device_context  # noqa: PLC0415

  if args.device.startswith("cuda") and not wp.get_cuda_device_count():
    raise SystemExit(f"device {args.device!r} requested, but no CUDA GPU is available (use --device cpu)")
  root = cache_dir()
  if root is None:
    raise SystemExit("raywarp's cache is off ($RAYWARP_CACHE_DIR is empty): nothing to keep the programs in")
  start = time.perf_counter()
  device = wp.get_device(args.device)
  caps = device_caps(device)
  optix = caps.optix.available
  software = args.software or not optix
  record = root / "warmup" / f"{_setup_digest(device, optix=optix, software=software)}.json"
  if record.exists() and all(Path(file).exists() for file in json.loads(record.read_text())):
    print(f"every program is ready (checked in {time.perf_counter() - start:.1f} s)")
    return 0

  def warp_files(module: wp.Module) -> Path:
    wp.force_load(device=device, modules=[module], max_workers=0)
    block = 1 if device.is_cpu else module.options["block_dim"]  # as `wp.launch` picks its variant
    return Path(wp.config.kernel_cache_dir or "") / module.get_module_identifier(block)

  def optix_module(job: modules.Job) -> None:
    modules.load(device_context(device), [job])

  # The OptiX programs take the longest, so they start first.
  jobs: dict[str, Callable[[], Path | None]] = {}
  if optix:
    jobs |= {str(source): lambda source=source: ptx.file(source) for source in programs.optix_programs()}
    compiled = programs.optix_modules(caps.arch)
    jobs |= {f"OptiX {k}: {job[0].program}": lambda job=job: optix_module(job) for k, job in enumerate(compiled, 1)}
  jobs |= {module.name: lambda module=module: warp_files(module) for module in programs.warp_modules(software_pixels=software)}
  # OptiX keeps its compiled modules in one database.
  files = [f"{cache_location(os.environ.get('OPTIX_CACHE_PATH'))}/optix7cache.db"] if optix else []
  with ThreadPoolExecutor(compile_threads(), thread_name_prefix="rw_warmup") as pool:
    running = {pool.submit(job): name for name, job in jobs.items()}
    for done in as_completed(running):
      if (file := done.result()) is not None:
        files.append(str(file))
      print(f"{time.perf_counter() - start:6.1f} s  {running[done]}", flush=True)
  write_atomic(record, lambda out: out.write(json.dumps(sorted(files)).encode()), "the record of a warmup")
  if not software:
    print("left out: the software traversal's pixel programs, for renderers with traversal='software' (--software adds them)")
  print(f"{len(jobs)} programs ready in {time.perf_counter() - start:.1f} s")
  return 0


def _setup_digest(device: wp.Device, *, optix: bool, software: bool) -> str:
  """Digest of what decides the programs and their files: raywarp's sources, the installed packages
  (Warp, and those that enable parts of raywarp), the device, its driver and the caches' folders."""
  import warp as wp  # noqa: PLC0415

  from raywarp.core.pipeline.platform.device import driver_version  # noqa: PLC0415

  packages = sorted(f"{package.name} {package.version}" for package in importlib.metadata.distributions())
  caches = (wp.config.kernel_cache_dir, os.environ.get("OPTIX_CACHE_PATH"))
  parts = (code_version("raywarp"), packages, device.is_cuda, device.arch, driver_version(), optix, software, caches)
  return hashlib.blake2b(repr(parts).encode(), digest_size=12).hexdigest()
