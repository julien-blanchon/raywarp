"""Compile options of an OptiX module, and the program groups and records of an OptiX pipeline."""

from __future__ import annotations

import ctypes
import dataclasses
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp.core.trace.optix import api
from raywarp.core.trace.optix.device import intrinsics as device
from raywarp.core.trace.optix.gas import curve_build_flags

if TYPE_CHECKING:
  from raywarp.core.trace.optix.context import DeviceContext, OptixObject
  from raywarp.core.trace.optix.device import params as params_lib

# Launch indices of one optixLaunch (OptiX's limit: width * height * depth <= 2^30).
MAX_LAUNCH: Final = 1 << 30


@final
@dataclasses.dataclass(frozen=True, slots=True)
class CompileOptions:
  """A build's module and pipeline compile options, with the host arrays they point to.

  Attributes:
    module: OptixModuleCompileOptions (payload types, bound values, register cap).
    pipeline: OptixPipelineCompileOptions.
  """

  module: api.ModuleCompileOptions
  pipeline: api.PipelineCompileOptions


def compile_options(
  *,
  has_curves: bool,
  has_custom: bool,
  max_registers: int,
  bound: params_lib.BoundWords = (),
) -> CompileOptions:
  """The compile options of an OptiX module (`max_registers` 0: OptiX's default). Every module
  allows opacity micromaps: that costs no frame time where a scene has none."""
  flags = api.PRIMITIVE_TYPE_FLAGS_TRIANGLE
  flags |= api.PRIMITIVE_TYPE_FLAGS_CUSTOM if has_custom else 0
  flags |= api.PRIMITIVE_TYPE_FLAGS_ROUND_LINEAR if has_curves else 0
  pco = api.PipelineCompileOptions(
    usesMotionBlur=0,
    traversableGraphFlags=api.TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING,
    numPayloadValues=0,  # typed payloads: the module's `payloadTypes`
    numAttributeValues=device.NUM_ATTRIBUTE,
    exceptionFlags=api.EXCEPTION_FLAG_NONE,
    pipelineLaunchParamsVariableName=b"params",
    usesPrimitiveTypeFlags=flags,
    allowOpacityMicromaps=1,
  )
  # Payload type 0: camera / closest / occlusion traces; 1: translucent shadow traces.
  types = (device.payload_semantics(), device.shadow_payload_semantics())
  payload = (api.PayloadType * len(types))(*[api.PayloadType(len(sem), (ctypes.c_uint * len(sem))(*sem)) for sem in types])
  values = [ctypes.create_string_buffer(value, len(value)) for _, value in bound]
  entries = (api.ModuleCompileBoundValueEntry * max(len(bound), 1))()
  for entry, (offset, value), buf in zip(entries, bound, values, strict=False):
    entry.pipelineParamOffsetInBytes, entry.sizeInBytes = offset, len(value)
    entry.boundValuePtr = ctypes.cast(buf, ctypes.c_void_p)
    entry.annotation = f"params+{offset}".encode()
  mco = api.ModuleCompileOptions(
    maxRegisterCount=max_registers or api.COMPILE_DEFAULT_MAX_REGISTER_COUNT,
    optLevel=api.COMPILE_OPTIMIZATION_DEFAULT,
    debugLevel=api.COMPILE_DEBUG_LEVEL_NONE,
    numBoundValues=len(bound),
    numPayloadTypes=len(types),
    payloadTypes=payload,
  )
  mco.boundValues = entries
  # The bound values' bytes: `boundValuePtr` is a plain address, so `entries` does not hold them.
  entries._values = values  # pyrefly: ignore[missing-attribute]  # ctypes arrays take attributes
  return CompileOptions(module=mco, pipeline=pco)


def curves_module(ctx: DeviceContext, options: CompileOptions) -> int:
  """OptiX's built-in intersection module of linear curves (sphere and capsule instances) beside
  a module of `options` (owned by OptiX, kept in its disk cache)."""
  curve_options = api.BuiltinISOptions(
    builtinISModuleType=api.PRIMITIVE_TYPE_ROUND_LINEAR,
    usesMotionBlur=0,
    buildFlags=curve_build_flags(),
    curveEndcapFlags=0,  # round end caps (the default for linear curves)
  )
  return ctx.builtin_is_module(options.module, options.pipeline, curve_options)


@final
@dataclasses.dataclass(frozen=True, slots=True)
class ModuleRecord:
  """Compile options for one OptiX module of a PTX (`record_options`).

  Attributes:
    has_curves, has_custom, max_registers: as `compile_options`.
    bound: bound launch-parameter words, `(offset in bytes, hex bytes)`.
  """

  has_curves: bool
  has_custom: bool
  max_registers: int
  bound: tuple[tuple[int, str], ...]


def record_options(record: ModuleRecord) -> CompileOptions:
  """The compile options of a `ModuleRecord`."""
  return compile_options(
    has_curves=record.has_curves,
    has_custom=record.has_custom,
    max_registers=record.max_registers,
    bound=tuple((offset, bytes.fromhex(value)) for offset, value in record.bound),
  )


def _records(groups: list[OptixObject], device: wp.Device) -> wp.array[wp.uint8, [int]]:
  """The SBT records (headers only) of `groups`, on `device`."""
  header = api.SBT_RECORD_HEADER_SIZE
  out = np.zeros((len(groups), header), np.uint8)
  t = api.table()
  for g, row in zip(groups, out, strict=True):
    api.check(t.optixSbtRecordPackHeader(g.handle, row.ctypes.data), "optixSbtRecordPackHeader")
  return wp.array(out.reshape(-1), dtype=wp.uint8, device=device)


def _single(kind: int, module: OptixObject, entry: str) -> api.ProgramGroupDesc:
  """A raygen or miss program group description (`kind`) of `entry` in `module`."""
  desc = api.ProgramGroupDesc(kind=kind)
  one = desc.raygen if kind == api.PROGRAM_GROUP_KIND_RAYGEN else desc.miss
  one.module, one.entryFunctionName = module.handle, entry.encode()
  return desc


# (module handle, entry name) of a hit group's program (entry None: a built-in intersector).
type Program = tuple[int, str | None]


def _hitgroup(ch: Program | None, *, ah: Program | None = None, is_: Program | None = None) -> api.ProgramGroupDesc:
  """A hit group description: optional closest hit `ch`, any hit `ah` and intersection `is_`."""
  desc = api.ProgramGroupDesc(kind=api.PROGRAM_GROUP_KIND_HITGROUP)
  h = desc.hitgroup
  if ch is not None:
    h.moduleCH, h.entryFunctionNameCH = ch[0], (ch[1] or "").encode()
  if ah is not None:
    h.moduleAH, h.entryFunctionNameAH = ah[0], (ah[1] or "").encode()
  if is_ is not None:
    h.moduleIS = is_[0]
    h.entryFunctionNameIS = is_[1].encode() if is_[1] is not None else None
  return desc
