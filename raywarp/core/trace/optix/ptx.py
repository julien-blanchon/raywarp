"""PTX of the OptiX programs: shipped with raywarp, or compiled by NVRTC once per machine and kept
in raywarp's cache.

`start` prepares the PTX of a `ProgramSource` on a background thread and `get` waits for it, so
that several programs compile at the same time and beside the scene's structure builds. A thread
builds the programs' Warp module and takes its `key`, a hash of the code Warp generates from it. A
PTX file is named by its key: an edit that changes a program's code gives it a new key, and nothing
else does.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import lzma
import re
import tempfile
import threading
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Final, NamedTuple

import warp as wp

import raywarp.data
from raywarp.cache.locks import locked
from raywarp.cache.paths import cache_dir, write_atomic
from raywarp.core.trace.optix import api
from raywarp.core.trace.optix.device import intrinsics

if TYPE_CHECKING:
  from raywarp.core.trace.optix.device.program_module import ProgramSource

# The PTX's CUDA architecture: the first GPUs with RT cores. OptiX compiles the PTX for the GPU it
# runs on, so one PTX serves every GPU at full speed.
ARCH: Final = 75
# The PTX files a release ships, in a folder for each Warp release of `_warp_versions.py`
# (`tools/release/optix_programs.py`; a source tree has none).
SHIPPED: Final = Path(raywarp.data.__file__).parent / "optix"


class Compiled(NamedTuple):
  """A program's PTX and the file that keeps it (None: no cache)."""

  code: bytes
  file: Path | None


type Ptx = concurrent.futures.Future[Compiled]

# The PTX of this process's programs, by source.
_PTX: Final[dict[ProgramSource, Ptx]] = {}
_PTX_LOCK: Final = threading.Lock()
# Held while a Warp module is defined and hashed: modules defined at the same time race on the
# `wp.func`s they share and get other hashes than when defined alone.
_DEFINE_LOCK: Final = threading.Lock()
# A virtual register of NVRTC's PTX: its kind and its number.
_REGISTER: Final = re.compile(rb"%(p|rs|rd|r|fd|f)(\d+)\b")


def start(source: ProgramSource) -> Ptx:
  """The PTX of `source`, prepared on a background thread by the first call (again after a
  failure)."""
  with _PTX_LOCK:
    ptx = _PTX.get(source)
    if ptx is None or (ptx.done() and ptx.exception() is not None):
      ptx = _PTX[source] = concurrent.futures.Future()
      # Not a daemon: a process that ends inside NVRTC crashes, so leaving waits for the compile.
      threading.Thread(target=_prepare, args=(ptx, source), name="rw_optix_ptx").start()
    return ptx


def get(source: ProgramSource) -> bytes:
  """The PTX of `source` (waits for it, raises its failure)."""
  return start(source).result().code


def file(source: ProgramSource) -> Path | None:
  """The file that keeps the PTX of `source` (compiles it if missing; None: no cache)."""
  return start(source).result().file


def prepared() -> list[bytes]:
  """The PTX of every program this process has at hand."""
  with _PTX_LOCK:
    return [ptx.result().code for ptx in _PTX.values() if ptx.done() and ptx.exception() is None]


def key(module: wp.Module) -> str:
  """The cache key of `module`'s PTX: a hash of what NVRTC reads."""
  parts = (module.get_module_hash(), wp.config.version, intrinsics.PREAMBLE, api.VERSION, ARCH)
  return hashlib.blake2b(repr(parts).encode(), digest_size=16).hexdigest()


def _prepare(ptx: Ptx, source: ProgramSource) -> None:
  try:
    with _DEFINE_LOCK:
      module = source.define()
      name = key(module)
    ptx.set_result(_load(module, name))
  except BaseException as error:  # noqa: BLE001  # raised by `get`
    ptx.set_exception(error)


def shipped_file(name: str) -> Path:
  """Where a release keeps the PTX named `name` for the installed Warp."""
  return SHIPPED / wp.config.version / f"{name}.ptx.xz"


def _load(module: wp.Module, name: str) -> Compiled:
  """The PTX named `name`: shipped with raywarp, else cached, else compiled from `module` (by one
  process at a time)."""
  shipped = shipped_file(name)
  if shipped.exists():
    return Compiled(lzma.decompress(shipped.read_bytes()), shipped)
  root = cache_dir()
  if root is None:
    return Compiled(compile_ptx(module), None)
  path = root / "ptx" / f"{name}.ptx"
  with locked(path.with_suffix(".lock")):
    if path.exists():
      return Compiled(path.read_bytes(), path)
    ptx = compile_ptx(module)
    write_atomic(path, lambda file: file.write(ptx), "an OptiX program's PTX")
    return Compiled(ptx, path)


def compile_ptx(module: wp.Module) -> bytes:
  """`module` compiled to PTX by NVRTC, the same text each time (`renumbered`)."""
  # The include folder differs between installs, so it is set after the module was hashed.
  wp.set_module_options({"extra_build_options": intrinsics.build_options()}, module)
  with tempfile.TemporaryDirectory(prefix="raywarp_ptx_") as folder:
    return renumbered(wp.compile_aot_module(module, arch=ARCH, module_dir=folder, use_ptx=True)[0].read_bytes())


def renumbered(ptx: bytes) -> bytes:
  """`ptx` with each function's registers numbered in the order they appear.

  NVRTC swaps the numbers of two registers at random between compiles of one source, and OptiX
  compiles a program again when a byte of its PTX differs."""

  def function(body: bytes) -> bytes:
    numbers: defaultdict[bytes, dict[bytes, int]] = defaultdict(dict)

    def name(register: re.Match[bytes]) -> bytes:
      kind, number = register.groups()
      return b"%%%s%d" % (kind, numbers[kind].setdefault(number, len(numbers[kind]) + 1))

    return _REGISTER.sub(name, body)

  return b"\n}".join(map(function, ptx.split(b"\n}")))
