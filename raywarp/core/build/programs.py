"""Every program raywarp can ask a compiler for, listed from the code. `raywarp warmup` and the
release read it, so that none is forgotten.

One rule makes it work: whatever makes two builds of a program differ is an argument whose type has
few values (`bool`, an `Enum`, a `Literal`). `_calls` reads those types, and raises for an argument
it cannot list.
"""

from __future__ import annotations

import enum
import importlib
import inspect
import itertools
import pkgutil
import sys
import typing
from collections.abc import Callable, Iterator

import warp as wp

import raywarp
from raywarp.core.trace.optix.device.program_module import HIT_PROGRAMS, ProgramSource
from raywarp.core.trace.optix.device.thin_fast_programs import (
  FAST_ALPHA_TAIL,
  FAST_ALPHA_TAIL_REGISTERS,
  FAST_RAYGENS,
  FastPrograms,
  fast_max_registers,
  fast_raygen_name,
)
from raywarp.core.trace.optix.device.thin_fast_rich_programs import RICH_RAYGENS, RichPrograms
from raywarp.core.trace.optix.device.thin_programs import THIN_MAX_REGISTERS, THIN_RAYGENS, ThinPrograms
from raywarp.core.trace.optix.modules import Job
from raywarp.core.trace.optix.pipeline import ModuleRecord
from raywarp.core.trace.optix.pixel_versions import all_versions
from raywarp.core.trace.optix.software_pixels import pixel_module
from raywarp.core.trace.optix.thin_optix import hit_record, version_job


def optix_programs() -> list[ProgramSource]:
  """The OptiX programs of every scene and setting, those that compile longest first."""
  return [
    *(RichPrograms(name) for name in (*RICH_RAYGENS, HIT_PROGRAMS)),
    *(FastPrograms(name) for name in (*FAST_RAYGENS, HIT_PROGRAMS)),
    *(ThinPrograms(name) for name in (*THIN_RAYGENS, HIT_PROGRAMS)),
  ]


def optix_modules(arch: int) -> list[Job]:
  """What OptiX compiles from those programs for a GPU of `arch`: (program, compile options)."""
  rich = [version_job(version) for version in all_versions(arch)]
  fast: list[Job] = [(FastPrograms(FAST_ALPHA_TAIL), ModuleRecord(FAST_ALPHA_TAIL_REGISTERS))]
  for textured, coated in itertools.product((False, True), repeat=2):
    record = ModuleRecord(fast_max_registers(coated=coated, arch=arch))
    fast.append((FastPrograms(fast_raygen_name(textured=textured, coated=coated)), record))
  thin: list[Job] = [(ThinPrograms(name), ModuleRecord(THIN_MAX_REGISTERS)) for name in THIN_RAYGENS]
  hits = ((RichPrograms(HIT_PROGRAMS), rich), (FastPrograms(HIT_PROGRAMS), fast), (ThinPrograms(HIT_PROGRAMS), thin))
  shared: list[Job] = [(source, hit_record(record)) for source, raygens in hits for _, record in raygens]
  return list(dict.fromkeys([*rich, *fast, *thin, *shared]))


def warp_modules(*, software_pixels: bool) -> list[wp.Module]:
  """The Warp modules of every kernel in raywarp's installed parts (a simulator's integration needs
  that simulator). `software_pixels`: also the pixel programs without OptiX."""
  _import_all()
  kernels = [kernel for module in _python_modules() for kernel in vars(module).values() if isinstance(kernel, wp.Kernel)]
  kernels += [call() for factory in _kernel_factories() for call in _calls(factory)]
  modules = [pixel_module(name, cutouts=cutouts) for name in RICH_RAYGENS for cutouts in (False, True) if software_pixels]
  modules += [kernel.module for kernel in kernels]
  return list(dict.fromkeys(modules))


def _import_all() -> None:
  """Imports every module of raywarp whose own dependencies are installed."""
  for info in pkgutil.walk_packages(raywarp.__path__, "raywarp.", onerror=_missing_dependency):
    if not info.name.endswith("__main__"):
      try:
        importlib.import_module(info.name)
      except ModuleNotFoundError:
        _missing_dependency(info.name)


def _missing_dependency(_name: str) -> None:
  """Lets an import fail for a package that is not raywarp's, and raises any other failure again."""
  error = sys.exception()
  if not isinstance(error, ModuleNotFoundError) or (error.name or "").startswith("raywarp"):
    raise


def _python_modules() -> list[object]:
  return [module for name, module in sorted(sys.modules.items()) if name.startswith("raywarp.")]


def _kernel_factories() -> list[Callable[..., wp.Kernel]]:
  """The cached functions that build a kernel (`functools.cache`, `generic.specialize`), known by
  their return type `wp.Kernel` (`tests/unit/test_programs.py` checks that each states it)."""
  found = {
    id(value): value
    for module in _python_modules()
    for value in vars(module).values()
    if hasattr(value, "__wrapped__") and inspect.get_annotations(value.__wrapped__).get("return") == "wp.Kernel"
  }
  return list(found.values())


def _calls[R](function: Callable[..., R]) -> Iterator[Callable[[], R]]:
  """`function` with each combination of its arguments' values."""
  parameters = inspect.signature(function, eval_str=True).parameters
  for values in itertools.product(*(_values(function, p) for p in parameters.values())):
    yield lambda values=values: function(**dict(zip(parameters, values, strict=True)))


def _values(function: Callable[..., object], parameter: inspect.Parameter) -> tuple[object, ...]:
  """Every value of `parameter`, from its type."""
  kind = parameter.annotation
  if kind is bool:
    return (False, True)
  if isinstance(kind, type) and issubclass(kind, enum.Enum):
    return tuple(kind)
  if typing.get_origin(kind) is typing.Literal:
    return typing.get_args(kind)
  raise TypeError(f"{function}: the values of argument {parameter.name}: {kind} cannot be listed")
