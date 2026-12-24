"""The OptiX pipelines (`OptixThinPipeline`, `OptixThinFastPipeline`, `OptixThinFastRichPipeline`)
and the `ThinTracer` that launches them (`OptixThinTracer`).

A pipeline is one raygen and the scene's hit programs. `ptx.py` compiles them to PTX, `modules.py`
has OptiX compile the PTX for the scene and settings, `_OptixPipelineBase._link` links the result.
"""

from __future__ import annotations

import abc
import copy
import ctypes
import dataclasses
import functools
import hashlib
import sys
import warnings
from typing import TYPE_CHECKING, Final, NamedTuple, Protocol, final

import numpy as np
import warp as wp

from raywarp._base.identity import Same
from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.output_layout import OUT_DEPTH, OUT_DIRECT, OUT_HDR, OUT_HDR_SQRT, OUT_INDIRECT
from raywarp.core.kernels.wf_common import (
  CAM_PINHOLE,
  THIN_REFLECT,
  THIN_SINGLE_CAM,
  THIN_TINTED_SHADOWS,
  ClosestBatch,
  ShadowBatch,
  WavefrontGeo,
)
from raywarp.core.pipeline.platform.device import device_caps, stream_handle
from raywarp.core.pipeline.platform.launches import struct_bytes
from raywarp.core.trace.optix import api, modules
from raywarp.core.trace.optix.context import OptixObject, address, set_stack_size
from raywarp.core.trace.optix.device import intrinsics as device_intrinsics
from raywarp.core.trace.optix.device import params as params_lib
from raywarp.core.trace.optix.device import thin_fast_common as _tf_common
from raywarp.core.trace.optix.device import thin_fast_programs, thin_fast_rich_programs, thin_programs
from raywarp.core.trace.optix.device.program_module import HIT_PROGRAMS, ProgramSource
from raywarp.core.trace.optix.device.thin_fast_programs import (
  FAST_ALPHA_BLEND,
  FAST_ALPHA_TAIL,
  FAST_FLEX,
  FAST_UNIFORM_MULTICAM,
  FastLaunchParams,
  FastPrograms,
  barrett_params,
  fast_anyhit_programs,
  fast_bound_entries,
  fast_geo_from,
  fast_max_registers,
  fast_raygen_name,
)
from raywarp.core.trace.optix.device.thin_fast_rich_programs import (
  AUX_PTRS_LEN,
  RICH_BOUNCE,
  RICH_CENTRED_FIRST,
  RICH_COATED,
  RICH_GLASS,
  RICH_GLASS_BOUNCE,
  RICH_GLASS_WALK,
  RICH_LIGHT_CAP,
  RICH_LIGHT_GRID,
  RICH_LIGHT_LINKING,
  RICH_LIGHT_PANELS,
  RICH_RAY_DOF,
  RICH_REFL,
  RICH_ROLLING_SHUTTER,
  RICH_SHADOW,
  RICH_SOFT_SHADOWS,
  RICH_TAA_MOTION,
  RICH_TEXTURED,
  RICH_VISIBLE_LIGHTS,
  RQ_CAPACITY,
  RQ_COAT_DIR,
  RQ_COAT_OPEN,
  RQ_COAT_WEIGHT,
  RQ_COUNT,
  RQ_COUNTS,
  RQ_GLASS_PIXEL,
  RQ_LAYER_CAP,
  RQ_LAYER_DIR,
  RQ_LAYER_ORIGIN,
  RQ_LAYER_PIXEL,
  RQ_LAYER_SHARE,
  RQ_NORMALS_HEAD,
  RQ_NOTHING,
  RQ_OPEN_SPR,
  RQ_ORIGIN_CONE,
  RQ_PIX_ID,
  RQ_PTRS_LEN,
  RQ_RAY_DIR,
  RQ_SHADOW_HEAD,
  RQ_SHADOW_LIT,
  RQ_SHADOW_MARK,
  RQ_SHADOW_ORIGIN,
  RQ_SHADOW_PIXEL,
  RQ_SHADOW_RAY,
  RQ_SHADOW_RAYS,
  RQ_SHADOW_REST,
  RQ_SHADOW_SHARE,
  RQ_SHADOW_SURFACE,
  RQ_SUM,
  RQ_SUM_CAP,
  RQ_SUM_PIXEL,
  RQ_UNSCALE,
  RQ_WT_CSPR,
  SHADOW_LAMPS,
  RichLaunchParams,
  RichPrograms,
  ShadowRest,
  ShadowSurface,
  rich_anyhit_programs,
  rich_bound_entries,
  rich_geo_from,
  rich_max_registers,
)
from raywarp.core.trace.optix.device.thin_programs import (
  THIN_CLOSEST_BATCH,
  THIN_MAX_REGISTERS,
  THIN_SHADOW_BATCH,
  ThinGeo,
  ThinLaunchParams,
  ThinPrograms,
  intersection_name,
  thin_anyhit_programs,
  thin_geo_from,
)
from raywarp.core.trace.optix.group import CURVES, HitGroups
from raywarp.core.trace.optix.pipeline import (
  MAX_LAUNCH,
  ModuleRecord,
  Program,
  _hitgroup,
  _records,
  _single,
  curves_module,
  record_options,
)
from raywarp.core.trace.optix.rich_post import (
  launch_filter_soft_shadows,
  make_precompute_rolling_shutter,
  make_resolve_pixels,
  make_write_rich_motion,
  make_zero_optix_refl_queue,
)

if TYPE_CHECKING:
  from collections.abc import Callable, Sequence

  from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays
  from raywarp.core.pipeline.cameras import CameraRig
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.shade.lights.punctual import Lights
  from raywarp.core.shade.materials.material import LayeredMaterials
  from raywarp.core.trace.context import FrameContext
  from raywarp.core.trace.optix import accel

# Most pixels one part of a frame renders at once: a whole 1080p image, or 16 worlds of 512x512.
# The per-pixel buffers are sized for one part, so this bounds their memory.
OPTIX_REFL_CHUNK_THREADS: Final = 4_194_304
# Reflection rays queued at once where a pixel can have several (52 to 76 bytes each).
# Room for every ray a part can have (4 per pixel) would double the queue's memory to save almost
# empty launches (at most 1 % of a frame of 64 worlds); the real number is known on the GPU only.
REFL_QUEUE_RAYS: Final = OPTIX_REFL_CHUNK_THREADS
# Most memory of the points with shadow rays: 16 worlds of 512x512 to a part in BALANCED (9 rays,
# 152 bytes each). A frame that shades more lamps exactly renders in smaller parts.
SHADOW_BYTES: Final = 5 << 27


def _shadow_point_bytes(rays: int, *, surface: bool, rest: bool, head: bool) -> int:
  """Memory of a point with `rays` shadow rays: mark, origin, three lights, 8 bytes a ray, and what
  `_ensure_refl_queue` adds."""
  size = wp.types.type_size_in_bytes
  return 4 + 12 + 3 * 8 + 8 * rays + surface * size(ShadowSurface) + rest * size(ShadowRest) + head * 12


@final
@dataclasses.dataclass
class _OptixReflQueueBufs:
  """What the pixel programs leave to the launches after them, and the table of the addresses.

  Reflection rays, one array per field: 52 bytes each, 16 more with a coat. `pixel_sum`: where the
  light of a pixel of several launches is summed, for the pixel in `sum_pixel`. Points with shadow
  rays: the arrays of `RQ_SHADOW_MARK` ..., with `shadow_rays` rays each."""

  capacity: int
  res_cap: int
  coated: bool
  split: bool
  count: wp.array1d[int]
  ray_count: wp.array1d[int]
  pix_id: wp.array1d[wp.vec2ui]
  unscale: wp.array1d[wp.float32]
  origin_cone: wp.array1d[wp.vec4]
  ray_dir: wp.array1d[wp.uint32]
  open_spr: wp.array1d[wp.vec4h]
  wt_cspr: wp.array1d[wp.vec4h]
  normals_head: wp.array1d[wp.vec2ui]
  coat_dir: wp.array1d[wp.uint32]
  coat_open: wp.array1d[wp.vec4h]
  coat_weight: wp.array1d[wp.uint32]
  pixel_sum: wp.array1d[wp.vec4]
  sum_pixel: wp.array1d[wp.vec2ui]
  layers: int
  layer_origin: wp.array1d[wp.vec4]
  layer_dir: wp.array1d[wp.uint32]
  layer_share: wp.array1d[wp.vec4h]
  layer_pixel: wp.array1d[wp.vec2i]
  glass_pixel: wp.array1d[wp.vec2i]
  shadow_rays: int
  shadow_surface: wp.array1d[ShadowSurface] | None
  shadow_rest: wp.array1d[ShadowRest] | None
  shadow_head: wp.array1d[wp.vec3] | None
  shadow_mark: wp.array1d[int]
  shadow_origin: wp.array1d[wp.vec3]
  shadow_pixel: wp.array1d[wp.vec2ui]
  shadow_lit: wp.array1d[wp.vec2ui]
  shadow_share: wp.array1d[wp.vec2ui]
  shadow_ray: wp.array1d[wp.vec2ui]
  ptrs: wp.array1d[wp.uint64]


type ThinPipelineLike = OptixThinPipeline | OptixThinFastPipeline | OptixThinFastRichPipeline
# Called with each OptiX launch of a captured frame: its pipelines and what enqueues it.
# Called with a pipeline and what makes its launch: the launch runs at each replay, and is made
# outside the capture.
type CutFn = Callable[[ThinPipelineLike, Callable[[], Callable[[wp.Stream], None]]], None]
type BoundEntries = tuple[tuple[int, str], ...]


@functools.cache
def _dummy_int(device_str: str) -> wp.array1d[int]:
  return wp.empty(0, dtype=int, device=wp.get_device(device_str))


@functools.cache
def _dummy_int2d(device_str: str) -> wp.array2d[int]:
  return wp.empty((0, 0), dtype=int, device=wp.get_device(device_str))


@functools.cache
def _dummy_u32(device_str: str) -> wp.array1d[wp.uint32]:
  return wp.empty(0, dtype=wp.uint32, device=wp.get_device(device_str))


@functools.cache
def _dummy_f32(device_str: str) -> wp.array1d[wp.float32]:
  return wp.empty(0, dtype=wp.float32, device=wp.get_device(device_str))


def _hit_record(raygen: ModuleRecord) -> ModuleRecord:
  """The compile options of the hit programs beside a raygen: without its constants, so that every
  scene and setting shares them (OptiX lets the modules of a pipeline bind different values)."""
  return dataclasses.replace(raygen, bound=())


@final
@dataclasses.dataclass(frozen=True, slots=True)
class _HitPrograms:
  """The miss and hit program groups of a scene, and their shader-table records."""

  options: api.PipelineCompileOptions
  misses: list[OptixObject]
  hitgroups: list[OptixObject]
  miss_records: wp.array[wp.uint8, [int]]
  hitgroup_records: wp.array[wp.uint8, [int]]


def _locked_exposure_bound(
  params: FastLaunchParams | RichLaunchParams,
  bound_fn: Callable[..., BoundEntries],
) -> BoundEntries:
  """Computes the bound-value entries for the locked inline auto-exposure transition
  (`skip_display: 1 -> 2`, clearing `OUT_HDR | OUT_HDR_SQRT`) without mutating `params`."""
  old_skip = params.env.params.skip_display
  old_bits = params.out.bits
  try:
    params.env.params.skip_display = 2
    params.out.bits = old_bits & ~(OUT_HDR | OUT_HDR_SQRT)
    return bound_fn(params)
  finally:
    params.env.params.skip_display = old_skip
    params.out.bits = old_bits


def _chunks(count: int) -> int:
  """The number of `optixLaunch` calls for `count` threads."""
  return (count + MAX_LAUNCH - 1) // MAX_LAUNCH


class _OptixPipelineBase:
  """OptiX pipelines of one launch-parameter struct over a scene: one per raygen and compile
  options, all with the scene's hit programs."""

  def __init__(
    self, scene: accel.OptixScene, device: wp.Device, *, hits: ProgramSource, anyhit: frozenset[str], params_size: int
  ) -> None:
    """No pipeline yet (`hits`: the `HIT_PROGRAMS` source, whose any-hit programs are `anyhit`)."""
    self.device = device
    self.scene = scene
    self._ctx = scene.ctx
    self._hits = hits
    self._anyhit = anyhit
    self._destroyed = False
    self._owned: list[OptixObject] = []
    self._hit_programs: dict[ModuleRecord, _HitPrograms] = {}
    self.pipelines: dict[str, OptixObject] = {}
    self.sbts: dict[str, api.ShaderBindingTable] = {}
    self._raygen_records: dict[str, wp.array[wp.uint8, [int]]] = {}
    self._params_size = params_size
    self._params_buf: dict[object, wp.array[wp.uint32, [int, int]]] = {}
    self._stored: dict[object, tuple[bytes, int] | None] = {}

  def _record(self, max_registers: int, bound: BoundEntries = ()) -> ModuleRecord:
    """The compile options of this scene's modules."""
    scene = self.scene
    return ModuleRecord(
      has_curves=scene.has_world_curves or scene.has_shared_curves,
      has_custom=bool(scene.primitive_types or scene.shared_primitive_types),
      max_registers=max_registers,
      bound=bound,
    )

  def _group(self, desc: api.ProgramGroupDesc, payload: api.PayloadType | None = None) -> OptixObject:
    g = self._ctx.program_group(desc, payload)
    self._owned.append(g)
    return g

  def _build_hit_programs(self, module: OptixObject, record: ModuleRecord) -> _HitPrograms:
    """The miss group of each ray type, and the scene's hit groups in SBT order (each: camera ray,
    shadow ray)."""
    options = record_options(record)
    types = options.module.payloadTypes
    misses = [
      self._group(_single(api.PROGRAM_GROUP_KIND_MISS, module, "__miss__render"), types[k])
      for k in range(device_intrinsics.RAY_TYPES)
    ]

    def program(name: str) -> Program:
      return module.handle, name

    def pair(closest: str, any_hit: str | None, intersect: tuple[Program, Program] | None = None) -> list[OptixObject]:
      camera, shadow = intersect or (None, None)
      camera_any, shadow_any = (program(any_hit), program(any_hit + "_shadow")) if any_hit in self._anyhit else (None, None)
      return [
        self._group(_hitgroup(program(closest), ah=camera_any, is_=camera), types[0]),
        self._group(_hitgroup(None, ah=shadow_any, is_=shadow), types[1]),
      ]

    hitgroups = pair("__closesthit__triangle", "__anyhit__triangle")
    curves = (curves_module(self._ctx, options), None) if record.has_curves else None
    for shared, kind in HitGroups.of(self.scene).members():
      suffix = "_shared" if shared else ""
      if kind == CURVES:
        assert curves is not None
        hitgroups += pair("__closesthit__curve" + suffix, "__anyhit__curve" + suffix, (curves, curves))
      else:
        camera, shadow = (program(intersection_name(kind, shared=shared, shadow=ray)) for ray in (False, True))
        hitgroups += pair("__closesthit__custom", None, (camera, shadow))
    return _HitPrograms(options.pipeline, misses, hitgroups, _records(misses, self.device), _records(hitgroups, self.device))

  def _link(self, token: str, source: ProgramSource, record: ModuleRecord) -> None:
    """Links the pipeline `token` of raygen `source`, compiled with `record`, and the scene's hit
    programs (`_hit_record`)."""
    if device_caps(self.device).capturing():
      raise RuntimeError(f"the OptiX pipeline {token} must be linked outside a capture first")
    hit_record = _hit_record(record)
    raygen_module, hit_module = modules.load(self._ctx, [(source, record), (self._hits, hit_record)])
    hits = self._hit_programs.get(hit_record)
    if hits is None:
      hits = self._hit_programs[hit_record] = self._build_hit_programs(hit_module, hit_record)
    raygen = self._group(_single(api.PROGRAM_GROUP_KIND_RAYGEN, raygen_module, source.program))
    self.pipelines[token] = self._link_pipeline(hits.options, [raygen, *hits.misses, *hits.hitgroups])
    self._raygen_records[token] = _records([raygen], self.device)
    self.sbts[token] = self._make_sbt(
      self._raygen_records[token], hits.miss_records, len(hits.misses), hits.hitgroup_records, len(hits.hitgroups)
    )

  def _link_pipeline(self, pco: api.PipelineCompileOptions, groups: list[OptixObject]) -> OptixObject:
    """Links a `maxTraceDepth=1` OptiX pipeline and sets its stack size."""
    pipe = self._ctx.pipeline(pco, api.PipelineLinkOptions(maxTraceDepth=1), groups)
    self._owned.append(pipe)
    stack = api.accumulate_stack_sizes([g.handle for g in groups], pipe.handle)
    dc_t, dc_s, cont = api.compute_stack_sizes(stack, 1, 0, 0)
    set_stack_size(pipe, dc_t, dc_s, cont, 2)
    return pipe

  @staticmethod
  def _make_sbt(
    rg_rec: wp.array[wp.uint8, [int]],
    miss_rec: wp.array[wp.uint8, [int]],
    n_miss: int,
    hg_rec: wp.array[wp.uint8, [int]],
    n_hg: int,
  ) -> api.ShaderBindingTable:
    header = api.SBT_RECORD_HEADER_SIZE
    return api.ShaderBindingTable(
      raygenRecord=address(rg_rec),
      missRecordBase=address(miss_rec),
      missRecordStrideInBytes=header,
      missRecordCount=n_miss,
      hitgroupRecordBase=address(hg_rec),
      hitgroupRecordStrideInBytes=header,
      hitgroupRecordCount=n_hg,
    )

  def dispatch(self, stream: wp.Stream, key: str, count: int, buf: wp.array[wp.uint32, [int, int]]) -> None:
    """Issues 1D `optixLaunch` chunks for `key` over `count` threads on `stream`."""
    launch_fn = api.table().optixLaunch
    pipe_h = self.pipelines[key].handle
    sbt_ref = ctypes.byref(self.sbts[key])
    cu_stream = stream_handle(stream)
    assert buf.ptr is not None
    base_ptr = int(buf.ptr)
    for c, first in enumerate(range(0, count, MAX_LAUNCH)):
      n = min(MAX_LAUNCH, count - first)
      ptr = base_ptr + c * self._params_size
      api.check(launch_fn(pipe_h, cu_stream, ptr, self._params_size, sbt_ref, n, 1, 1), "optixLaunch")

  @property
  def destroyed(self) -> bool:
    """Whether this pipeline has been destroyed."""
    return self._destroyed

  def _clear_extra_state(self) -> None:
    """Hook for subclasses to clear extra caches on `destroy()`."""

  def destroy(self) -> None:
    """Releases owned pipelines and program groups (process-cached OptiX modules stay cached)."""
    if self._destroyed:
      return
    self._destroyed = True
    owned, self._owned = self._owned, []
    for obj in reversed(owned):
      try:
        obj.destroy()
      except Exception as e:  # noqa: BLE001
        warnings.warn(f"destroying an OptiX object of {type(self).__name__} failed: {e}", stacklevel=2)
    self._hit_programs.clear()
    self.pipelines.clear()
    self.sbts.clear()
    self._raygen_records.clear()
    self._params_buf.clear()
    self._stored.clear()
    self._clear_extra_state()

  def __del__(self) -> None:
    """Shutdown-safe fallback cleanup if the owner did not call `destroy()` explicitly."""
    if sys is None or sys.is_finalizing():
      return
    if not getattr(self, "_destroyed", True):
      try:
        self.destroy()
      except Exception:  # noqa: BLE001
        pass


@final
class OptixThinPipeline(_OptixPipelineBase):
  """The pipelines of the ray batches: each raygen traces a batch of rays and stores the hits."""

  def __init__(self, scene: accel.OptixScene, device: wp.Device) -> None:
    """No pipeline yet: compiled and linked at their first launch."""
    super().__init__(
      scene,
      device,
      hits=ThinPrograms(HIT_PROGRAMS),
      anyhit=thin_anyhit_programs(),
      params_size=thin_programs.thin_params_size(),
    )

  def prepare(self, program: str, max_count: int = 1) -> None:
    """Links `program`'s pipeline and allocates what `launch` needs inside a CUDA graph capture, for
    up to `max_count` rays."""
    if program not in self.pipelines:
      self._link(program, ThinPrograms(program), self._record(THIN_MAX_REGISTERS))
    self._params(program, _chunks(max(max_count, 1)), captured=True)
    wp.load_module(params_lib.store_words.module, device=self.device)

  def _params(self, program: str, rows: int, *, captured: bool) -> wp.array[wp.uint32, [int, int]]:
    """The buffer of `program`'s launch parameters: captured launches have one of their own."""
    slot = (program, rows, captured)
    if slot not in self._params_buf:
      self._params_buf[slot] = wp.zeros((rows, self._params_size // 4), dtype=wp.uint32, device=self.device)
    return self._params_buf[slot]

  def launch(self, program: str, params: ThinLaunchParams, count: int, cut_fn: CutFn | None = None) -> None:
    """Stores `params` (unless they are those of the last launch) and launches `program` over
    `count` threads."""
    if count <= 0:
      return
    capturing = device_caps(self.device).capturing()
    if not capturing:
      self.prepare(program, count)
    rows = _chunks(count)
    slot = (program, rows, capturing)
    buf = self._params(program, rows, captured=capturing)
    key = None if capturing else (struct_bytes(params), count)
    if key is None or self._stored.get(slot) != key:
      words, nword, offset_word = params_lib.store_inputs(params)
      wp.launch(
        params_lib.store_words,
        dim=(rows, nword),
        inputs=[words, nword, offset_word, wp.int64(MAX_LAUNCH if rows > 1 else 0)],
        outputs=[buf],
        device=self.device,
      )
      self._stored[slot] = key
    if cut_fn is not None and capturing:
      cut_fn(self, lambda: lambda stream: self.dispatch(stream, program, count, buf))
    else:
      self.dispatch(wp.get_stream(self.device), program, count, buf)


@final
class _RecordedLaunch[Params: (FastLaunchParams, RichLaunchParams)]:
  """One launch of a captured frame, called at each replay: it has a parameter buffer of its own, so
  no other launch can change what it reads."""

  def __init__(self, pipeline: _OptixBoundPipelineBase[Params], token: str, params: Params, count: int) -> None:
    """Stores the values `params` holds now for `count` threads of the pipeline `token`."""
    self._pipeline = pipeline
    self._token = token
    self._count = count
    self._params = copy.copy(params)  # keeps the arrays the launch reads alive
    self._buf = pipeline.new_params(count)
    pipeline.store(params_lib.store_inputs(params), self._buf, wp.get_stream(self._buf.device))

  def __call__(self, stream: wp.Stream) -> None:
    """Enqueues the launch on `stream`."""
    self._pipeline.dispatch(stream, self._token, self._count, self._buf)


class _OptixBoundPipelineBase[Params: (FastLaunchParams, RichLaunchParams)](_OptixPipelineBase):
  """Pipelines that shade in their raygen, specialized to the frame: OptiX compiles each module with
  the launch parameters that rarely change (`bound_entries`) as constants."""

  def __init__(
    self,
    scene: accel.OptixScene,
    device: wp.Device,
    *,
    hits: ProgramSource,
    anyhit: frozenset[str],
    params_size: int,
    bound_entries: Callable[[Params], BoundEntries],
  ) -> None:
    super().__init__(scene, device, hits=hits, anyhit=anyhit, params_size=params_size)
    self._bound_entries = bound_entries
    self.last_token: str | None = None

  def _bounds(self, params: Params, bound: BoundEntries, *, prelink_locked_exposure: bool) -> list[BoundEntries]:
    """The constants a frame launches with: `bound`, then those of the locked exposure it may switch
    to inside a capture, where no module can be created."""
    if prelink_locked_exposure and params.env.params.skip_display == 1:
      return [bound, _locked_exposure_bound(params, self._bound_entries)]
    return [bound]

  def _ensure_pipeline(self, source: ProgramSource, max_registers: int, bound: BoundEntries) -> str:
    """The token of the pipeline of `source`, linked on first use."""
    record = self._record(max_registers, bound)
    token = f"{source.program}#{hashlib.blake2b(repr((source, record)).encode(), digest_size=8).hexdigest()}"
    if token not in self.pipelines:
      self._link(token, source, record)
    return token

  def create_modules(
    self, passes: Sequence[tuple[ProgramSource, int]], params: Params, bound: BoundEntries, *, prelink_locked_exposure: bool
  ) -> None:
    """Creates the missing OptiX modules of a frame's `passes` (raygen, register cap) at the same
    time; `launch` alone would create one pass's after the other's."""
    if device_caps(self.device).capturing():
      return
    bounds = self._bounds(params, bound, prelink_locked_exposure=prelink_locked_exposure)
    records = [(source, self._record(registers, b)) for source, registers in passes for b in bounds]
    modules.load(self._ctx, [*records, *((self._hits, _hit_record(record)) for _, record in records)])

  def launch(
    self,
    source: ProgramSource,
    params: Params,
    count: int,
    cut_fn: CutFn | None = None,
    *,
    max_registers: int,
    bound: BoundEntries,
    prelink_locked_exposure: bool = False,
  ) -> None:
    """Launches raygen `source` over `count` threads with `params` (its bound entries: `bound`).

    Inside a capture it is only handed to `cut_fn` (`_RecordedLaunch`).
    """
    if count <= 0:
      return
    token = self._ensure_pipeline(source, max_registers, bound)
    self.last_token = token
    if device_caps(self.device).capturing() and cut_fn is not None:
      cut_fn(self, lambda: _RecordedLaunch(self, token, params, count))  # pyrefly: ignore[bad-argument-type]
      return
    for other in self._bounds(params, bound, prelink_locked_exposure=prelink_locked_exposure)[1:]:
      self._ensure_pipeline(source, max_registers, other)
    slot = (token, _chunks(count))
    key = (struct_bytes(params), count)
    buf = self._params_buf.get(slot)
    if buf is None:
      buf = self._params_buf[slot] = self.new_params(count)
    if self._stored.get(slot) != key:
      self.store(params_lib.store_inputs(params), buf, wp.get_stream(self.device))
      self._stored[slot] = key
    self.dispatch(wp.get_stream(self.device), token, count, buf)

  def new_params(self, count: int) -> wp.array[wp.uint32, [int, int]]:
    """A parameter buffer for a launch over `count` threads: one row per `optixLaunch`."""
    return wp.zeros((_chunks(count), self._params_size // 4), dtype=wp.uint32, device=self.device)

  def store(self, words: params_lib.StoreInputs, buf: wp.array[wp.uint32, [int, int]], stream: wp.Stream) -> None:
    """Writes launch parameters into `buf`, each row starting at its own first thread."""
    chunk = wp.int64(MAX_LAUNCH if buf.shape[0] > 1 else 0)
    wp.launch(
      params_lib.store_words,
      dim=(buf.shape[0], words[1]),
      inputs=[*words, chunk],
      outputs=[buf],
      device=self.device,
      stream=stream,
    )

  def _clear_extra_state(self) -> None:
    self.last_token = None


@final
class OptixThinFastPipeline(_OptixBoundPipelineBase[FastLaunchParams]):
  """The pipelines of the fast programs (`thin_fast_programs`)."""

  def __init__(self, scene: accel.OptixScene, device: wp.Device) -> None:
    """No pipeline yet: compiled and linked at their first launch."""
    super().__init__(
      scene,
      device,
      hits=FastPrograms(HIT_PROGRAMS),
      anyhit=fast_anyhit_programs(),
      params_size=thin_fast_programs.fast_params_size(),
      bound_entries=fast_bound_entries,
    )


@final
class OptixThinFastRichPipeline(_OptixBoundPipelineBase[RichLaunchParams]):
  """The pipelines of the rich programs (`thin_fast_rich_programs`): reflections and glass."""

  def __init__(self, scene: accel.OptixScene, device: wp.Device) -> None:
    """No pipeline yet: compiled and linked at their first launch."""
    super().__init__(
      scene,
      device,
      hits=RichPrograms(HIT_PROGRAMS),
      anyhit=rich_anyhit_programs(),
      params_size=thin_fast_rich_programs.rich_params_size(),
      bound_entries=rich_bound_entries,
    )


def _can_lock_inline_exposure(ctx: FrameContext) -> bool:
  """Whether inline locked auto-exposure can flip `skip_display: 1 -> 2` before Frame 1 enters
  `FrameGraphs.render()` CUDA graph capture (preserves `prelink_locked_exposure=False` for manual
  exposure and TAA presets where `ctx.history is not None`)."""
  s = ctx.settings
  return (
    s.auto_exposure()
    and s.exposure.adaptation == "locked"
    and not s.deferred_without_auto()
    and ctx.history is None
    and s.outputs.hdr is None
  )


def _queued_layers(max_layers: int) -> int:
  """Surfaces per pixel the walk through glass can leave to light (it always leaves its last)."""
  return max(max_layers - 1, 1)


class CustomGeometry(NamedTuple):
  """Tables the OptiX hit programs read (empty ones without such geometry).

  Attributes:
    curves: instance of each curve of the per-world structures.
    primitives: type and instance of their custom primitives.
    shared_curves: `curves` of the shared structure.
    shared_primitives: `primitives` of the shared structure.
    face_normals: packed face normals of the meshes.
    translucent_boxes: bounds of the translucent shadow casters (None: none).
  """

  curves: wp.array
  primitives: wp.array
  shared_curves: wp.array
  shared_primitives: wp.array
  face_normals: wp.array
  translucent_boxes: wp.array | None


class PixelPrograms(Protocol):
  """Launches the pixel programs."""

  def create_modules(
    self,
    passes: Sequence[tuple[RichPrograms, int]],
    params: RichLaunchParams,
    bound: BoundEntries,
    *,
    prelink_locked_exposure: bool,
  ) -> None:
    """Compiles or loads what the frame's `passes` (program, register cap) need."""
    ...

  def launch(
    self,
    source: RichPrograms,
    params: RichLaunchParams,
    count: int,
    cut_fn: CutFn | None = None,
    *,
    max_registers: int,
    bound: BoundEntries,
    prelink_locked_exposure: bool = False,
  ) -> None:
    """Runs `source` for `count` threads."""
    ...


def _bundle_entries(rig: CameraRig) -> tuple[int, ...]:
  """The entries `AUX_BUNDLE_ORIGIN_PTR` ... `AUX_BUNDLE_LEN` of the cameras' own rays."""
  if rig.rays is None:
    return (0,) * 7
  origin, direction, adr, res, cone = rig.rays
  return (*(int(a.ptr or 0) for a in (origin, direction, cone, adr, res)), rig.ray_world_stride, int(origin.shape[0]))


class PixelRenderer(abc.ABC):
  """Renders frames with the pixel programs, traced by OptiX (`OptixThinTracer`) or by the software
  traversal (`SoftwarePixels`), and owns their buffers."""

  def __init__(self, device: wp.Device, cut_fn: CutFn | None = None) -> None:
    """A renderer on `device` that has rendered nothing yet; `cut_fn`: `OptixThinTracer`'s."""
    self.device = device
    self.cut_fn = cut_fn
    self._spp_accum: wp.array1d[wp.vec4] | None = None
    self._rich_vis_inst: wp.array1d[wp.int32] | None = None
    self._rich_vis_t: wp.array1d[wp.float32] | None = None
    self._rs_pos: wp.array1d[wp.vec3] | None = None
    self._rs_rot: wp.array1d[wp.mat33] | None = None
    self._soft_buf: wp.array1d[wp.uint32] | None = None
    self._unsh_buf: wp.array1d[wp.uint32] | None = None
    self._soft_meta: wp.array1d[wp.uint32] | None = None
    self._refl_queue: _OptixReflQueueBufs | None = None
    self._rich_aux_ptrs: wp.array1d[wp.uint64] | None = None
    self._rich_aux_key: tuple[int, ...] | None = None
    dev_str = str(wp.get_device(device))
    self._dummy_i = _dummy_int(dev_str)
    self._dummy_i2 = _dummy_int2d(dev_str)
    self._dummy_u32 = _dummy_u32(dev_str)
    self._dummy_f32 = _dummy_f32(dev_str)
    self._dummy_sums = wp.zeros(1, dtype=wp.vec4, device=device)
    self._dummy_rs_pos = wp.zeros(1, dtype=wp.vec3, device=device)
    self._dummy_rs_rot = wp.zeros(1, dtype=wp.mat33, device=device)
    # The launch parameters of the last frame, reused while nothing changed (building them takes
    # about 0.5 ms).
    self._rich_params_cache: tuple[tuple[object, ...], RichLaunchParams, BoundEntries, int, tuple[object, ...]] | None = None

  @abc.abstractmethod
  def pixel_programs(self) -> PixelPrograms:
    """The pixel programs of the scene, created on first use."""

  @abc.abstractmethod
  def custom_geometry(self) -> CustomGeometry:
    """What the hit programs read of curves, custom primitives and translucent casters."""

  @abc.abstractmethod
  def structures(self, ctx: FrameContext) -> tuple[int, ...]:
    """Identifies the traversal structures `launch_params` stores, beyond the frame's structs."""

  @abc.abstractmethod
  def launch_params(self, ctx: FrameContext, frame: Frame, geo: WavefrontGeo, mats: LayeredMaterials) -> RichLaunchParams:
    """Launch parameters holding the scene's geometry and materials."""

  @abc.abstractmethod
  def bound_params(self, p: RichLaunchParams) -> BoundEntries:
    """The parameters compiled into the programs."""

  def _ensure_spp_accum(self, need: int) -> wp.array1d[wp.vec4]:
    buf = self._spp_accum
    if buf is None or int(buf.shape[0]) < need:
      if device_caps(self.device).capturing():
        raise RuntimeError("multi-SPP accumulation buffer must be allocated outside a capture first")
      buf = wp.zeros(need, dtype=wp.vec4, device=self.device)
      self._spp_accum = buf
    return buf

  def _ensure_rich_vis_inst(self, need: int) -> wp.array1d[wp.int32]:
    vi = self._rich_vis_inst
    if vi is None or int(vi.shape[0]) < need:
      if device_caps(self.device).capturing():
        raise RuntimeError("rich primary-visibility instance buffer must be allocated outside a capture first")
      vi = wp.zeros(need, dtype=wp.int32, device=self.device)
      self._rich_vis_inst = vi
    return vi

  def _ensure_rich_vis_t(self, need: int) -> wp.array1d[wp.float32]:
    vt = self._rich_vis_t
    if vt is None or int(vt.shape[0]) < need:
      if device_caps(self.device).capturing():
        raise RuntimeError("rich primary-visibility depth buffer must be allocated outside a capture first")
      vt = wp.zeros(need, dtype=wp.float32, device=self.device)
      self._rich_vis_t = vt
    return vt

  def _ensure_rs_poses(self, need: int) -> tuple[wp.array1d[wp.vec3], wp.array1d[wp.mat33]]:
    rp, rr = self._rs_pos, self._rs_rot
    if rp is None or rr is None or int(rp.shape[0]) < need:
      if device_caps(self.device).capturing():
        raise RuntimeError("rolling-shutter pose buffer must be allocated outside a capture first")
      rp = wp.zeros(need, dtype=wp.vec3, device=self.device)
      rr = wp.zeros(need, dtype=wp.mat33, device=self.device)
      self._rs_pos = rp
      self._rs_rot = rr
    return rp, rr

  def _ensure_soft_filter_bufs(self, need: int) -> tuple[wp.array1d[wp.uint32], wp.array1d[wp.uint32], wp.array1d[wp.uint32]]:
    sb, ub, sm = self._soft_buf, self._unsh_buf, self._soft_meta
    if sb is None or ub is None or sm is None or int(sm.shape[0]) < need:
      if device_caps(self.device).capturing():
        raise RuntimeError("soft-shadow filter buffers must be allocated outside a capture first")
      sb = wp.zeros(need, dtype=wp.uint32, device=self.device)
      ub = wp.zeros(need, dtype=wp.uint32, device=self.device)
      sm = wp.zeros(need, dtype=wp.uint32, device=self.device)
      self._soft_buf = sb
      self._unsh_buf = ub
      self._soft_meta = sm
    return sb, ub, sm

  def _ensure_refl_queue(
    self,
    needed_rays: int,
    needed_res: int,
    *,
    coated: bool,
    layers: int,
    split: bool,
    sums: bool,
    shadow_rays: int,
    shadow_surface: bool,
    shadow_rest: bool,
    shadow_head: bool,
  ) -> _OptixReflQueueBufs:
    """The queues with room for `needed_rays` reflection rays, `needed_res` pixels and points, and
    `shadow_rays` rays a point (0: no shadows), reused between frames when large enough. `split`:
    with what the bounce program needs for the indirect output. `sums`: with the pixels that
    several launches add light to. `shadow_surface`, `shadow_rest`, `shadow_head`:
    with a `ShadowSurface`, a `ShadowRest`, the headlight's light for each point."""
    cap = max(needed_rays, 1)
    res_cap = max(needed_res, 1)
    rq = self._refl_queue
    capturing = device_caps(self.device).capturing()
    if (
      rq is not None
      and rq.capacity >= cap
      and rq.res_cap >= res_cap
      and (not coated or rq.coated)
      and (not split or rq.split)
      and (not sums or rq.pixel_sum.shape[0] >= res_cap)
      and rq.layers >= layers
      and rq.shadow_rays >= shadow_rays
      and (rq.shadow_surface is not None or not shadow_surface)
      and (rq.shadow_rest is not None or not shadow_rest)
      and (rq.shadow_head is not None or not shadow_head)
      and (
        capturing
        or (
          cap >= rq.capacity // 2
          and res_cap >= rq.res_cap // 2
          and (coated or not rq.coated)
          and layers >= rq.layers // 2
          and shadow_rays >= rq.shadow_rays // 2
          and shadow_surface == (rq.shadow_surface is not None)
          and shadow_rest == (rq.shadow_rest is not None)
          and shadow_head == (rq.shadow_head is not None)
        )
      )
    ):
      return rq
    if capturing:
      raise RuntimeError("2-pass OptiX reflection queue must be allocated outside a capture first")
    dev = self.device
    count = wp.zeros(RQ_COUNTS, dtype=int, device=dev)
    pix_id = wp.empty(cap, dtype=wp.vec2ui, device=dev)
    unscale = wp.empty(cap if split else 1, dtype=wp.float32, device=dev)
    origin_cone = wp.empty(cap, dtype=wp.vec4, device=dev)
    ray_dir = wp.empty(cap, dtype=wp.uint32, device=dev)
    open_spr = wp.empty(cap, dtype=wp.vec4h, device=dev)
    wt_cspr = wp.empty(cap, dtype=wp.vec4h, device=dev)
    normals_head = wp.empty(cap, dtype=wp.vec2ui, device=dev)
    coat_n = cap if coated else 1
    coat_dir = wp.empty(coat_n, dtype=wp.uint32, device=dev)
    coat_open = wp.empty(coat_n, dtype=wp.vec4h, device=dev)
    coat_weight = wp.zeros(coat_n, dtype=wp.uint32, device=dev)
    pixel_sum = wp.empty(res_cap if sums else 1, dtype=wp.vec4, device=dev)
    sum_pixel = wp.full(res_cap if sums else 1, wp.vec2ui(RQ_NOTHING, 0), dtype=wp.vec2ui, device=dev)
    layer_origin = wp.empty(max(layers, 1), dtype=wp.vec4, device=dev)
    layer_dir = wp.empty(max(layers, 1), dtype=wp.uint32, device=dev)
    layer_share = wp.empty(max(layers, 1), dtype=wp.vec4h, device=dev)
    layer_pixel = wp.empty(max(layers, 1), dtype=wp.vec2i, device=dev)
    glass_pixel = wp.empty(res_cap if layers else 1, dtype=wp.vec2i, device=dev)
    points = res_cap if shadow_rays else 1
    surfaces = wp.empty(points, dtype=ShadowSurface, device=dev) if shadow_surface else None
    rests = wp.empty(points, dtype=ShadowRest, device=dev) if shadow_rest else None
    heads = wp.empty(points, dtype=wp.vec3, device=dev) if shadow_head else None
    shadow_mark = wp.empty(points, dtype=int, device=dev)
    shadow_origin = wp.empty(points, dtype=wp.vec3, device=dev)
    shadow_pixel = wp.empty(points, dtype=wp.vec2ui, device=dev)
    shadow_lit = wp.empty(points, dtype=wp.vec2ui, device=dev)
    shadow_share = wp.empty(points, dtype=wp.vec2ui, device=dev)
    shadow_ray = wp.empty(points * max(shadow_rays, 1), dtype=wp.vec2ui, device=dev)
    table = {RQ_CAPACITY: cap, RQ_SUM_CAP: res_cap, RQ_LAYER_CAP: max(layers, 1), RQ_SHADOW_RAYS: shadow_rays}
    arrays = {
      RQ_COUNT: count,
      RQ_PIX_ID: pix_id,
      RQ_UNSCALE: unscale,
      RQ_ORIGIN_CONE: origin_cone,
      RQ_RAY_DIR: ray_dir,
      RQ_OPEN_SPR: open_spr,
      RQ_WT_CSPR: wt_cspr,
      RQ_NORMALS_HEAD: normals_head,
      RQ_COAT_DIR: coat_dir,
      RQ_COAT_OPEN: coat_open,
      RQ_COAT_WEIGHT: coat_weight,
      RQ_SUM: pixel_sum,
      RQ_SUM_PIXEL: sum_pixel,
      RQ_LAYER_ORIGIN: layer_origin,
      RQ_LAYER_DIR: layer_dir,
      RQ_LAYER_SHARE: layer_share,
      RQ_LAYER_PIXEL: layer_pixel,
      RQ_GLASS_PIXEL: glass_pixel,
      RQ_SHADOW_MARK: shadow_mark,
      RQ_SHADOW_ORIGIN: shadow_origin,
      RQ_SHADOW_LIT: shadow_lit,
      RQ_SHADOW_SHARE: shadow_share,
      RQ_SHADOW_PIXEL: shadow_pixel,
      RQ_SHADOW_SURFACE: surfaces,
      RQ_SHADOW_REST: rests,
      RQ_SHADOW_HEAD: heads,
      RQ_SHADOW_RAY: shadow_ray,
    }
    table |= {place: int(array.ptr or 0) if array is not None else 0 for place, array in arrays.items()}
    ptrs = wp.array([table[place] for place in range(RQ_PTRS_LEN)], dtype=wp.uint64, device=dev)
    rq = _OptixReflQueueBufs(
      capacity=cap,
      res_cap=res_cap,
      coated=coated,
      split=split,
      count=count,
      ray_count=count[:1],
      pix_id=pix_id,
      unscale=unscale,
      origin_cone=origin_cone,
      ray_dir=ray_dir,
      open_spr=open_spr,
      wt_cspr=wt_cspr,
      normals_head=normals_head,
      coat_dir=coat_dir,
      coat_open=coat_open,
      coat_weight=coat_weight,
      pixel_sum=pixel_sum,
      sum_pixel=sum_pixel,
      layers=layers,
      layer_origin=layer_origin,
      layer_dir=layer_dir,
      layer_share=layer_share,
      layer_pixel=layer_pixel,
      glass_pixel=glass_pixel,
      shadow_rays=shadow_rays,
      shadow_surface=surfaces,
      shadow_rest=rests,
      shadow_head=heads,
      shadow_mark=shadow_mark,
      shadow_origin=shadow_origin,
      shadow_pixel=shadow_pixel,
      shadow_lit=shadow_lit,
      shadow_share=shadow_share,
      shadow_ray=shadow_ray,
      ptrs=ptrs,
    )
    self._refl_queue = rq
    return rq

  def trim(
    self,
    *,
    need_refl: bool = False,
    need_soft: bool = False,
    need_vis: bool = False,
    need_vis_t: bool = False,
    need_spp: bool = False,
    need_rs: bool = False,
  ) -> None:
    """Releases unused inline-tier companion buffers outside CUDA graph capture."""
    if device_caps(self.device).capturing():
      return
    freed = False
    if not need_refl and self._refl_queue is not None:
      self._refl_queue = None
      freed = True
    if not need_soft and (self._soft_buf is not None or self._unsh_buf is not None or self._soft_meta is not None):
      self._soft_buf = None
      self._unsh_buf = None
      self._soft_meta = None
      freed = True
    if not need_vis and self._rich_vis_inst is not None:
      self._rich_vis_inst = None
      freed = True
    if not need_vis_t and self._rich_vis_t is not None:
      self._rich_vis_t = None
      freed = True
    if not need_spp and self._spp_accum is not None:
      self._spp_accum = None
      freed = True
    if not need_rs and (self._rs_pos is not None or self._rs_rot is not None):
      self._rs_pos = None
      self._rs_rot = None
      freed = True
    if freed:
      self._rich_params_cache = None

  def render_inline_rich(  # noqa: C901, PLR0915 (populates/caches direct __constant__ RichLaunchParams)
    self,
    ctx: FrameContext,
    frame: Frame,
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    out: OutputArrays,
    trace_flags: int,
    *,
    textured: bool,
    coated: bool,
    spp: int = 1,
    reflections: bool = False,
    glass: bool = False,
    has_primary_glass: bool | None = None,
    area_lights: bool = False,
    cam_model: int = CAM_PINHOLE,
    centred_first: bool = False,
    has_flex: bool = False,
    light_grid: bool = False,
    light_cap: bool = False,
    hit_light_cap: bool = False,
    light_panels: bool = False,
    light_linking: bool = False,
    soft_shadows: bool = False,
    soft_filter: bool = False,
    shadows: bool = False,
    rolling_shutter: bool = False,
    seed: wp.array1d[wp.int32] | None = None,
  ) -> None:
    """Renders one eligible rich frame via the split LAZY `raywarp_optix_thin_fast_{refl,glass}`
    module. Caches steady-state `RichLaunchParams` across unchanged eager frames."""
    pipe = self.pixel_programs()
    ncam = cams.nrender
    uniform_tiled = ncam >= 1 and len(ctx.cameras.sizes) == ncam and len(set(ctx.cameras.sizes)) == 1
    need_motion = ctx.history is not None
    use_rs = rolling_shutter and ctx.history is not None and ncam > 0
    ray_dof = ctx.settings.post.dof_aperture > 0.0
    flags = trace_flags
    if uniform_tiled:
      flags |= THIN_SINGLE_CAM
      if ncam > 1:
        flags |= FAST_UNIFORM_MULTICAM
    if has_flex:
      flags |= FAST_FLEX
    if reflections:
      flags |= THIN_REFLECT
    if textured:
      flags |= RICH_TEXTURED
    if coated:
      flags |= RICH_COATED
    if need_motion:
      flags |= RICH_TAA_MOTION
    if spp > 1 and centred_first:
      flags |= RICH_CENTRED_FIRST
    if light_grid:
      flags |= RICH_LIGHT_GRID
    if light_cap:
      flags |= RICH_LIGHT_CAP
    if light_panels:
      flags |= RICH_LIGHT_PANELS
    if soft_shadows:
      flags |= RICH_SOFT_SHADOWS
    if use_rs:
      flags |= RICH_ROLLING_SHUTTER
    if lit.nvisible > 0:
      flags |= RICH_VISIBLE_LIGHTS
    if ray_dof:
      flags |= RICH_RAY_DOF
    if light_linking:
      flags |= RICH_LIGHT_LINKING

    curve_arr, prim_arr, shared_curve_arr, shared_prim_arr, fn_arr, boxes = self.custom_geometry()

    use_soft_filter = soft_filter and ncam > 0
    sf_samples = 2 if ctx.settings.shadows.samples == 2 else 1
    p_soft_filter = sf_samples if use_soft_filter else 0

    samples = spp * spp
    if uniform_tiled:
      w, h = ctx.cameras.sizes[0]
      tiles_x = (w + 7) // 8
      tiles_y = (h + 3) // 4
      tiles_per_world = tiles_x * tiles_y
      threads_per_world = ncam * tiles_per_world * 32
      total_threads = ctx.nunit * threads_per_world
    else:
      w = h = tiles_x = tiles_per_world = 0
      threads_per_world = ctx.nray
      total_threads = ctx.nunit * threads_per_world

    primary_glass = glass if has_primary_glass is None else has_primary_glass
    see_through = primary_glass and total_threads > 0
    use_2pass_refl = reflections and total_threads > 0
    # The most shadow rays of a point: its listed lamps and the one fading in.
    shadow_rays = min(lit.nlight, geo.rt.light_cap + 1) if light_cap else lit.nlight
    shadow_rays = shadow_rays if shadows and total_threads > 0 else 0
    if shadow_rays and lit.nlight > SHADOW_LAMPS:
      raise ValueError(f"{lit.nlight} lights: a scene with shadows can have at most {SHADOW_LAMPS}")
    cloth = (geo.bits2 & toggles.LAYER_FUZZ) != 0
    area = (lit.bits & toggles.CLASS_AREA) != 0
    shadow_surface = shadow_rays > 0 and (use_soft_filter or soft_shadows or area or cloth)
    shadow_rest = shadow_rays > 0 and (light_grid or light_cap)
    shadow_head = shadow_rays > 0 and (out.bits & OUT_DIRECT) != 0
    queues = use_2pass_refl or see_through or shadow_rays > 0
    can_use_out_depth = (
      bool(out.bits & OUT_DEPTH) and ncam > 0 and all((wt & kernel_structs.WANT_DEPTH) != 0 for wt in ctx.cameras.wants[:ncam])
    )
    need_vis_t = need_motion and ctx.history is not None and not can_use_out_depth
    self.trim(
      need_refl=queues,
      need_soft=use_soft_filter,
      need_vis=need_motion,
      need_vis_t=need_vis_t,
      need_spp=samples > 1,
      need_rs=use_rs,
    )

    sums = self._ensure_spp_accum(ctx.nworld * ctx.nray) if samples > 1 else self._dummy_sums

    # A part holds whole worlds where one fits, so no buffer of a part is shared between two.
    point_bytes = _shadow_point_bytes(shadow_rays, surface=shadow_surface, rest=shadow_rest, head=shadow_head)
    chunk_lim = min(OPTIX_REFL_CHUNK_THREADS, SHADOW_BYTES // point_bytes) if shadow_rays else OPTIX_REFL_CHUNK_THREADS
    if threads_per_world > 0 and threads_per_world <= chunk_lim:
      chunk_worlds = max(1, min(ctx.nunit, chunk_lim // threads_per_world))
      chunk_threads = chunk_worlds * threads_per_world
    else:
      chunk_worlds = 1 if ctx.nunit > 0 else 0
      chunk_threads = min(total_threads, chunk_lim) if total_threads > 0 else 0
    chunk_pix = min(total_threads, chunk_threads) if total_threads > 0 else 0
    chunk_buf_npix = max(chunk_worlds * ctx.nray, 1)

    vis_inst: wp.array1d[wp.int32] | None = None
    vis_t_arr = self._dummy_f32
    vis_inst_ptr = 0
    vis_t_ptr = 0
    jitter_ptr = 0
    if need_motion and ctx.history is not None:
      tmp = ctx.history.struct
      vis_inst = self._ensure_rich_vis_inst(chunk_buf_npix)
      vis_inst_ptr = int(vis_inst.ptr or 0)
      if need_vis_t:
        vis_t_arr = self._ensure_rich_vis_t(chunk_buf_npix)
        vis_t_ptr = int(vis_t_arr.ptr or 0)
      jitter_ptr = int(tmp.jitter.ptr or 0) if ctx.settings.taa_enabled() else 0

    seed_ptr = 0
    temporal_frame_ptr = 0
    if soft_shadows or use_soft_filter:
      seed_ptr = int(seed.ptr or 0) if seed is not None else 0
      temporal_frame_ptr = int(ctx.history.struct.frame.ptr or 0) if ctx.history is not None else 0

    soft_buf: wp.array1d[wp.uint32] | None = None
    unsh_buf: wp.array1d[wp.uint32] | None = None
    soft_meta: wp.array1d[wp.uint32] | None = None
    soft_buf_ptr = 0
    unsh_buf_ptr = 0
    soft_meta_ptr = 0
    if use_soft_filter:
      soft_buf, unsh_buf, soft_meta = self._ensure_soft_filter_bufs(chunk_buf_npix)
      soft_buf_ptr = int(soft_buf.ptr or 0)
      unsh_buf_ptr = int(unsh_buf.ptr or 0)
      soft_meta_ptr = int(soft_meta.ptr or 0)

    rs_pos_arr = self._dummy_rs_pos
    rs_rot_arr = self._dummy_rs_rot
    rs_stride = 0
    rs_pos_ptr = 0
    rs_rot_ptr = 0
    rs_ncam = 0
    if use_rs and ctx.history is not None:
      tmp_rs = ctx.history.struct
      max_h = max(h for _w, h in ctx.cameras.sizes)
      need_rs = max(ctx.nworld * ncam * max_h, 1)
      rs_pos_arr, rs_rot_arr = self._ensure_rs_poses(need_rs)
      wp.launch(
        make_precompute_rolling_shutter(),
        dim=ctx.nunit * ncam * max_h,
        inputs=[cams, tmp_rs.prev_camera, tmp_rs.count, ctx.nunit, ncam, max_h],
        outputs=[rs_pos_arr, rs_rot_arr],
        device=self.device,
      )
      rs_stride = max_h
      rs_pos_ptr = int(rs_pos_arr.ptr or 0)
      rs_rot_ptr = int(rs_rot_arr.ptr or 0)
      rs_ncam = ncam

    rq: _OptixReflQueueBufs | None = None
    refl_queue_ptr = 0
    # The reflection rays of a pixel: at most one at each surface it shades. The queue has room for
    # a launch's, up to `REFL_QUEUE_RAYS`: beyond, it is traced several times.
    pixel_rays = 1 + _queued_layers(env.params.max_layers) if see_through else 1
    ray_cap = min(chunk_pix * pixel_rays, max(chunk_pix, REFL_QUEUE_RAYS)) if use_2pass_refl else 1
    if queues:
      rq = self._ensure_refl_queue(
        needed_rays=ray_cap,
        needed_res=chunk_pix,
        coated=coated,
        layers=chunk_pix * _queued_layers(env.params.max_layers) if see_through else 0,
        split=(out.bits & OUT_INDIRECT) != 0,
        sums=use_2pass_refl or glass,
        shadow_rays=shadow_rays,
        shadow_surface=shadow_surface,
        shadow_rest=shadow_rest,
        shadow_head=shadow_head,
      )
      refl_queue_ptr = int(rq.ptrs.ptr or 0)
    trans_aabb_ptr = int(boxes.ptr or 0) if (glass and boxes is not None) else 0

    aux_vals = (
      int(fn_arr.ptr or 0),
      int(fn_arr.shape[0]),
      int(sums.ptr or 0) if samples > 1 else 0,
      jitter_ptr,
      vis_inst_ptr,
      vis_t_ptr,
      seed_ptr,
      temporal_frame_ptr,
      rs_pos_ptr,
      rs_rot_ptr,
      rs_stride,
      rs_ncam,
      soft_buf_ptr,
      unsh_buf_ptr,
      soft_meta_ptr,
      refl_queue_ptr,
      int(curve_arr.ptr or 0),
      int(curve_arr.shape[0]),
      int(prim_arr.ptr or 0),
      int(prim_arr.shape[1]),
      int(shared_curve_arr.ptr or 0),
      int(shared_curve_arr.shape[0]),
      int(shared_prim_arr.ptr or 0),
      int(shared_prim_arr.shape[1]),
      trans_aabb_ptr,
      *_bundle_entries(ctx.cameras),
    )
    if self._rich_aux_ptrs is None:
      if device_caps(self.device).capturing():
        raise RuntimeError("rich aux pointer table must be allocated outside a capture first")
      self._rich_aux_ptrs = wp.zeros(AUX_PTRS_LEN, dtype=wp.uint64, device=self.device)
      self._rich_aux_key = None
    if self._rich_aux_key != aux_vals:
      if device_caps(self.device).capturing():
        raise RuntimeError("rich aux pointer table changed during CUDA graph capture")
      wp.copy(self._rich_aux_ptrs, wp.array(np.array(aux_vals, dtype=np.uint64), dtype=wp.uint64, device="cpu"))
      self._rich_aux_key = aux_vals
    aux_ptrs_addr = int(self._rich_aux_ptrs.ptr or 0)

    rich_key = (
      self.structures(ctx),
      id(geo),
      id(mats),
      id(lit),
      id(cams),
      id(env),
      id(out),
      int(geo.rt_handle),
      int(geo.rt_shared),
      geo.bits,
      geo.bits2,
      geo.rt.flags,
      geo.rt.budget,
      geo.rt.hit_light_cap,
      hit_light_cap,
      lit.nlight,
      lit.bits,
      lit.nvisible,
      ncam,
      ctx.nunit,
      ctx.nray,
      env.bits,
      env.params.skip_display,
      env.params.lighting_flags,
      env.params.rt.flags,
      env.params.rt.glossy,
      out.bits,
      out.half,
      flags,
      cam_model,
      spp,
      p_soft_filter,
      uniform_tiled,
      w,
      h,
      aux_ptrs_addr,
    )
    cached_r = self._rich_params_cache
    if cached_r is not None and cached_r[0] == rich_key:
      p, bound, total_threads = cached_r[1], cached_r[2], cached_r[3]
      p.offset = wp.int64(0)
      p.unit_offset = 0
    else:
      p = self.launch_params(ctx, frame, geo, mats)
      if not hit_light_cap and p.geo.rt.hit_light_cap != 0:
        rt_copy = copy.copy(p.geo.rt)
        rt_copy.hit_light_cap = 0
        p.geo.rt = rt_copy
      p.lit = _tf_common.rich_lights_from(lit)
      p.cams = _tf_common.inline_cameras_from(cams)
      p.env = _tf_common.rich_env_from(env)
      p.out = _tf_common.rich_out_from(out)
      p.aux_ptrs = wp.uint64(aux_ptrs_addr)
      p.offset = wp.int64(0)
      p.nunit = ctx.nunit
      p.unit_offset = 0
      p.nray = ctx.nray
      p.trace_flags = flags & ~THIN_TINTED_SHADOWS
      p.tinted_shadows = flags & THIN_TINTED_SHADOWS
      p.cam_model = cam_model
      p.spp = spp
      p.soft_filter = p_soft_filter
      if uniform_tiled:
        m_tiles, s_tiles = barrett_params(max(tiles_per_world, 1))
        m_ncam, s_ncam = barrett_params(max(ncam, 1))
        m_tx, s_tx = barrett_params(max(tiles_x, 1))
        p.single_cam_w = w
        p.single_cam_h = h
        p.tiles_x = tiles_x
        p.tiles_per_world = tiles_per_world
        p.tile_ncam = ncam
        p.total_threads = total_threads
        p.barrett_m_tiles = wp.uint32(m_tiles)
        p.barrett_m_ncam = wp.uint32(m_ncam)
        p.barrett_m_tx = wp.uint32(m_tx)
        p.barrett_m_nray = wp.uint32(0)
        p.barrett_s_tile = wp.uint32((s_tiles & 0xFF) | ((s_ncam & 0xFF) << 8) | ((s_tx & 0xFF) << 16))
      else:
        m_nray, s_nray = barrett_params(max(ctx.nray, 1))
        p.single_cam_w = 0
        p.single_cam_h = 0
        p.tiles_x = 1
        p.tiles_per_world = 1
        p.tile_ncam = 1
        p.total_threads = total_threads
        p.barrett_m_tiles = wp.uint32(0)
        p.barrett_m_ncam = wp.uint32(0)
        p.barrett_m_tx = wp.uint32(0)
        p.barrett_m_nray = wp.uint32(m_nray)
        p.barrett_s_tile = wp.uint32((s_nray & 0xFF) << 24)
      bound = self.bound_params(p)
      self._rich_params_cache = (rich_key, p, bound, total_threads, (geo, mats, lit, cams, env, out))

    prelink_locked = _can_lock_inline_exposure(ctx)
    prog = RICH_GLASS if glass else RICH_REFL
    arch = int(getattr(device_caps(self.device), "arch", 0))
    textured = ctx.effective.textures
    max_regs = rich_max_registers(
      program=prog,
      coated=coated,
      area_lights=area_lights,
      light_grid=light_grid,
      arch=arch,
      textured=textured,
    )
    sw0 = ctx.cameras.sizes[0][0] if uniform_tiled else 0
    sh0 = ctx.cameras.sizes[0][1] if uniform_tiled else 0
    k_motion = make_write_rich_motion(ctx.camera_model) if (need_motion and ctx.history is not None) else None
    if total_threads > 0 and chunk_worlds > 0:
      bounce_prog = RICH_GLASS_BOUNCE if glass else RICH_BOUNCE
      bounce_regs = (
        rich_max_registers(
          program=bounce_prog,
          coated=coated,
          area_lights=area_lights,
          light_grid=light_grid,
          arch=arch,
          textured=textured,
        )
        if use_2pass_refl
        else 0
      )
      k_res_glass = make_resolve_pixels() if use_2pass_refl or see_through else None
      walk_regs = rich_max_registers(program=RICH_GLASS_WALK, coated=coated, arch=arch)
      shadow_regs = rich_max_registers(program=RICH_SHADOW, coated=coated, arch=arch)
      passes = [(RichPrograms(prog), max_regs)]
      if shadow_rays:
        passes.append((RichPrograms(RICH_SHADOW), shadow_regs))
      if see_through:
        passes.append((RichPrograms(RICH_GLASS_WALK), walk_regs))
      if use_2pass_refl:
        passes.append((RichPrograms(bounce_prog), bounce_regs))
      pipe.create_modules(passes, p, bound, prelink_locked_exposure=prelink_locked)

      def launch(program: str, registers: int, count: int) -> None:
        pipe.launch(
          RichPrograms(program),
          p,
          count,
          self.cut_fn,
          max_registers=registers,
          bound=bound,
          prelink_locked_exposure=prelink_locked,
        )

      queued = 0  # the most rays the reflection queue can hold now

      def launch_surfaces(count: int, most: int) -> None:
        """Lights `count` surfaces and traces their shadow rays. Each queues at most one reflection
        ray (all of them at most `most` with those queued before): the queue is traced first if it
        has no room for them."""
        nonlocal queued
        if use_2pass_refl and min(queued + count, most) > ray_cap:
          assert rq is not None
          launch(bounce_prog, bounce_regs, queued)
          wp.launch(make_zero_optix_refl_queue(), dim=1, inputs=[rq.ray_count], device=self.device)
          queued = 0
        launch(prog, max_regs, count)
        if shadow_rays:
          launch(RICH_SHADOW, shadow_regs, count)
        queued = min(queued + count, most)

      for u0 in range(0, ctx.nunit, chunk_worlds):
        u_cnt = min(chunk_worlds, ctx.nunit - u0)
        world_chunk_threads = u_cnt * threads_per_world
        world_base_off = u0 * threads_per_world
        p.unit_offset = u0
        sub_off = 0
        while sub_off < world_chunk_threads:
          n_chunk = min(chunk_lim, world_chunk_threads - sub_off)
          p.offset = wp.int64(world_base_off + sub_off)
          for sample in range(samples):
            p.sample = sample
            if rq is not None and (use_2pass_refl or see_through):
              wp.launch(make_zero_optix_refl_queue(), dim=1, inputs=[rq.count], device=self.device)
            queued = 0
            most = n_chunk * pixel_rays
            launch_surfaces(n_chunk, most)
            if see_through:
              launch(RICH_GLASS_WALK, walk_regs, n_chunk)
              left = n_chunk * _queued_layers(env.params.max_layers)
              part = min(left, ray_cap) if use_2pass_refl else left
              part = min(part, chunk_pix) if shadow_rays else part
              for first in range(0, left, part):
                p.layers_from = first + 1
                launch_surfaces(min(part, left - first), most)
              p.layers_from = 0
            if use_2pass_refl:
              launch(bounce_prog, bounce_regs, queued)
            if k_res_glass is not None:
              assert rq is not None
              wp.launch(
                k_res_glass,
                dim=min(rq.res_cap, n_chunk),
                inputs=[cams, env, rq.sum_pixel, rq.pixel_sum, sums, sample, samples],
                outputs=[out],
                device=self.device,
              )
          p.sample = 0
          sub_off += n_chunk
        if use_soft_filter:
          assert soft_buf is not None and unsh_buf is not None and soft_meta is not None
          launch_filter_soft_shadows(
            ctx,
            cams,
            out,
            soft_buf,
            unsh_buf,
            soft_meta,
            sf_samples,
            self.device,
            unit_offset=u0,
            nunit=u_cnt,
          )
        if k_motion is not None and ctx.history is not None:
          assert vis_inst is not None
          wp.launch(
            k_motion,
            dim=(u_cnt, ctx.nray),
            inputs=[geo, cams, vis_inst, vis_t_arr, rs_pos_arr, rs_rot_arr, rs_stride, ncam, ctx.nray, sw0, sh0, u0],
            outputs=[out, ctx.history.struct],
            device=self.device,
          )
      p.offset = wp.int64(0)
      p.unit_offset = 0

  def close(self) -> None:
    """Releases the buffers."""
    self._spp_accum = None
    self._rich_vis_inst = None
    self._rich_vis_t = None
    self._rs_pos = None
    self._rs_rot = None
    self._soft_buf = None
    self._unsh_buf = None
    self._soft_meta = None
    self._refl_queue = None
    self._rich_aux_ptrs = None
    self._rich_aux_key = None
    self._rich_params_cache = None


@final
class OptixThinTracer(PixelRenderer):
  """OptiX: the pixel programs, the lean program of plain frames and the ray batches of the bake,
  the light grid and the ray queries."""

  def __init__(
    self,
    scene: accel.OptixScene,
    device: wp.Device,
    cut_fn: CutFn | None = None,
  ) -> None:
    """Wraps `scene` on `device`; pipelines are created on first use. `cut_fn`: called before each
    launch."""
    super().__init__(device, cut_fn)
    self.scene = scene
    self._pipeline: OptixThinPipeline | None = None
    self._fast_pipeline: OptixThinFastPipeline | None = None
    self._rich_pipeline: OptixThinFastRichPipeline | None = None
    self._alpha_tile: wp.array1d[wp.uint8] | None = None
    self._thin_geo_cache: tuple[tuple[object, ...], ThinGeo] | None = None
    self._fast_params_cache: tuple[tuple[object, ...], FastLaunchParams, BoundEntries, int, tuple[object, ...]] | None = None

  def custom_geometry(self) -> CustomGeometry:
    """The scene's tables."""
    sc = self.scene
    return CustomGeometry(
      curves=sc.worlds.curve_instance if sc.has_world_curves else self._dummy_i,
      primitives=sc.worlds.prim_code if sc.primitive_types else self._dummy_i2,
      shared_curves=sc.shared.curve_instance if sc.has_shared_curves else self._dummy_i,
      shared_primitives=sc.shared.prim_code if sc.shared_primitive_types else self._dummy_i2,
      face_normals=sc.tables.meshes.face_normal if sc.has_mesh else self._dummy_u32,
      translucent_boxes=sc.translucent_aabb,
    )

  def pipeline(self) -> OptixThinPipeline:
    """Returns (lazily building if needed) the thin OptiX pipeline."""
    if self._pipeline is None:
      if device_caps(self.device).capturing():
        raise RuntimeError("a wavefront OptiX pipeline is needed inside a capture: render once outside it first")
      self._pipeline = OptixThinPipeline(self.scene, self.device)
    return self._pipeline

  def fast_pipeline(self) -> OptixThinFastPipeline:
    """Returns (lazily building if needed) the core 1-SPP inline fast-path OptiX pipeline."""
    if self._fast_pipeline is None:
      if device_caps(self.device).capturing():
        raise RuntimeError("an inline fast OptiX pipeline is needed inside a capture: render once outside it first")
      self._fast_pipeline = OptixThinFastPipeline(self.scene, self.device)
    return self._fast_pipeline

  def pixel_programs(self) -> OptixThinFastRichPipeline:
    """Returns (lazily building if needed) the lazy rich companion OptiX pipeline."""
    if self._rich_pipeline is None:
      if device_caps(self.device).capturing():
        raise RuntimeError("a lazy rich OptiX pipeline is needed inside a capture: render once outside it first")
      self._rich_pipeline = OptixThinFastRichPipeline(self.scene, self.device)
    return self._rich_pipeline

  def _thin_geo(self, geo: WavefrontGeo) -> ThinGeo:
    key = (Same(geo), geo.bits, geo.bits2, int(geo.rt_handle), int(geo.rt_shared))
    cached = self._thin_geo_cache
    if cached is not None and cached[0] == key:
      return cached[1]
    tg = thin_geo_from(geo)
    self._thin_geo_cache = (key, tg)
    return tg

  def _batch_params(self, geo: WavefrontGeo, trace_flags: int) -> ThinLaunchParams:
    p = ThinLaunchParams()
    p.geo = self._thin_geo(geo)
    p.curve_instance, p.prim_code, p.shared_curve_instance, p.shared_prim_code, p.face_normal, _boxes = self.custom_geometry()
    p.offset = wp.int64(0)
    p.trace_flags = trace_flags
    return p

  def trace_closest_batch(
    self,
    ctx: FrameContext,  # noqa: ARG002
    frame: Frame,  # noqa: ARG002
    geo: WavefrontGeo,
    trace_flags: int,
    cb: ClosestBatch,
    *,
    max_count: int,
  ) -> None:
    """Traces the first `max_count` rays of `cb`, one per thread."""
    p = self._batch_params(geo, trace_flags)
    p.closest_batch = cb
    self.pipeline().launch(THIN_CLOSEST_BATCH, p, min(cb.capacity, max_count), self.cut_fn)

  def trace_shadow_batch(
    self,
    ctx: FrameContext,  # noqa: ARG002
    frame: Frame,  # noqa: ARG002
    geo: WavefrontGeo,
    trace_flags: int,
    sq: ShadowBatch,
    *,
    max_count: int,
  ) -> None:
    """Traces the first `max_count` rays of `sq`, one per thread."""
    p = self._batch_params(geo, trace_flags)
    p.shadow_batch = sq
    self.pipeline().launch(THIN_SHADOW_BATCH, p, min(sq.capacity, max_count), self.cut_fn)

  def render_inline_fast(  # noqa: PLR0915 (populates/caches direct __constant__ FastLaunchParams)
    self,
    ctx: FrameContext,
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    out: OutputArrays,
    trace_flags: int,
    *,
    textured: bool,
    coated: bool,
    has_flex: bool = False,
    alpha_blend: bool = False,
  ) -> None:
    """Renders one core 1-SPP pinhole PBR (opaque or simple non-refractive alpha-blend, or
    geometry-only depth/seg) frame in ONE single bound `optixLaunch` via `raywarp_optix_thin_fast`
    (never touches `thin_fast_rich`). Caches steady-state `FastLaunchParams` across eager frames."""
    self.trim()
    if not alpha_blend and self._alpha_tile is not None and not device_caps(self.device).capturing():
      self._alpha_tile = None
      self._fast_params_cache = None
    pipe = self.fast_pipeline()
    ncam = cams.nrender
    uniform_tiled = ncam >= 1 and len(ctx.cameras.sizes) == ncam and len(set(ctx.cameras.sizes)) == 1
    flags = trace_flags
    if uniform_tiled:
      flags |= THIN_SINGLE_CAM
      if ncam > 1:
        flags |= FAST_UNIFORM_MULTICAM
    if has_flex:
      flags |= FAST_FLEX
    if alpha_blend:
      flags |= FAST_ALPHA_BLEND

    if uniform_tiled:
      w, h = ctx.cameras.sizes[0]
      tiles_x = (w + 7) // 8
      tiles_y = (h + 3) // 4
      tiles_per_world = tiles_x * tiles_y
      total_threads = ctx.nunit * ncam * tiles_per_world * 32
    else:
      w = h = tiles_x = tiles_per_world = 0
      total_threads = ctx.nunit * ctx.nray

    alpha_ptr = 0
    alpha_len = 0
    if alpha_blend:
      need_tiles = max((total_threads + 31) // 32, 1)
      alpha_tile = self._ensure_alpha_tile(need_tiles)
      alpha_tile.zero_()
      alpha_ptr = int(alpha_tile.ptr or 0)
      alpha_len = int(alpha_tile.shape[0])

    curve_arr, prim_arr, shared_curve_arr, shared_prim_arr, fn_arr, _boxes = self.custom_geometry()

    fast_key = (
      id(geo),
      id(mats),
      id(lit),
      id(cams),
      id(env),
      id(out),
      int(geo.rt_handle),
      int(geo.rt_shared),
      geo.bits,
      geo.bits2,
      geo.rt.flags,
      geo.rt.budget,
      lit.nlight,
      lit.bits,
      ncam,
      ctx.nunit,
      ctx.nray,
      env.bits,
      env.params.skip_display,
      env.params.lighting_flags,
      env.params.rt.flags,
      out.bits,
      out.half,
      flags,
      uniform_tiled,
      w,
      h,
      alpha_ptr,
      alpha_len,
      int(curve_arr.ptr or 0),
      int(prim_arr.ptr or 0),
      int(shared_curve_arr.ptr or 0),
      int(shared_prim_arr.ptr or 0),
      int(fn_arr.ptr or 0),
    )
    cached = self._fast_params_cache
    if cached is not None and cached[0] == fast_key:
      p, bound, total_threads = cached[1], cached[2], cached[3]
    else:
      p = FastLaunchParams()
      p.geo = fast_geo_from(geo, mats)
      p.lit = _tf_common.fast_lights_from(lit)
      p.cams = _tf_common.inline_cameras_from(cams)
      p.env = _tf_common.fast_env_from(env)
      p.out = _tf_common.fast_out_from(out)
      p.curve_instance = curve_arr
      p.prim_code = prim_arr
      p.shared_curve_instance = shared_curve_arr
      p.shared_prim_code = shared_prim_arr
      p.face_normal = fn_arr
      p.offset = wp.int64(0)
      p.nunit = ctx.nunit
      p.nray = ctx.nray
      p.trace_flags = flags
      if uniform_tiled:
        m_tiles, s_tiles = barrett_params(max(tiles_per_world, 1))
        m_ncam, s_ncam = barrett_params(max(ncam, 1))
        m_tx, s_tx = barrett_params(max(tiles_x, 1))
        p.single_cam_w = w
        p.single_cam_h = h
        p.tiles_x = tiles_x
        p.tiles_per_world = tiles_per_world
        p.tile_ncam = ncam
        p.total_threads = total_threads
        p.barrett_m_tiles = wp.uint32(m_tiles)
        p.barrett_s_tiles = wp.uint32(s_tiles)
        p.barrett_m_ncam = wp.uint32(m_ncam)
        p.barrett_s_ncam = wp.uint32(s_ncam)
        p.barrett_m_tx = wp.uint32(m_tx)
        p.barrett_s_tx = wp.uint32(s_tx)
        p.barrett_m_nray = wp.uint32(0)
        p.barrett_s_nray = wp.uint32(0)
      else:
        m_nray, s_nray = barrett_params(max(ctx.nray, 1))
        p.single_cam_w = 0
        p.single_cam_h = 0
        p.tiles_x = 1
        p.tiles_per_world = 1
        p.tile_ncam = 1
        p.total_threads = total_threads
        p.barrett_m_tiles = wp.uint32(0)
        p.barrett_s_tiles = wp.uint32(0)
        p.barrett_m_ncam = wp.uint32(0)
        p.barrett_s_ncam = wp.uint32(0)
        p.barrett_m_tx = wp.uint32(0)
        p.barrett_s_tx = wp.uint32(0)
        p.barrett_m_nray = wp.uint32(m_nray)
        p.barrett_s_nray = wp.uint32(s_nray)
      p.alpha_tile_ptr = wp.uint64(alpha_ptr)
      p.alpha_tile_len = alpha_len
      bound = fast_bound_entries(p)
      self._fast_params_cache = (fast_key, p, bound, total_threads, (geo, mats, lit, cams, env, out))

    prog = fast_raygen_name(textured=textured, coated=coated)
    arch = int(getattr(device_caps(self.device), "arch", 0))
    passes: list[tuple[ProgramSource, int]] = [(FastPrograms(prog), fast_max_registers(coated=coated, arch=arch))]
    if alpha_blend:
      passes.append((FastPrograms(FAST_ALPHA_TAIL), 112))
    prelink_locked = _can_lock_inline_exposure(ctx)
    pipe.create_modules(passes, p, bound, prelink_locked_exposure=prelink_locked)
    for source, registers in passes:
      pipe.launch(
        source,
        p,
        total_threads,
        self.cut_fn,
        max_registers=registers,
        bound=bound,
        prelink_locked_exposure=prelink_locked,
      )

  def structures(self, ctx: FrameContext) -> tuple[int, ...]:
    """Nothing: the frame's geometry struct holds the handles."""
    del ctx
    return ()

  def launch_params(self, ctx: FrameContext, frame: Frame, geo: WavefrontGeo, mats: LayeredMaterials) -> RichLaunchParams:
    """Launch parameters holding the scene's geometry and materials."""
    del ctx, frame
    p = RichLaunchParams()
    p.geo = rich_geo_from(geo, mats)
    return p

  def bound_params(self, p: RichLaunchParams) -> BoundEntries:
    """The parameters OptiX compiles into the programs."""
    return rich_bound_entries(p)

  def _ensure_alpha_tile(self, need: int) -> wp.array1d[wp.uint8]:
    arr = self._alpha_tile
    if arr is None or int(arr.shape[0]) < need:
      if device_caps(self.device).capturing():
        raise RuntimeError("fast alpha-tile buffer must be allocated outside a capture first")
      arr = wp.zeros(need, dtype=wp.uint8, device=self.device)
      self._alpha_tile = arr
    return arr

  def close(self) -> None:
    """Destroys the pipelines and releases the buffers."""
    if self._pipeline is not None:
      self._pipeline.destroy()
      self._pipeline = None
    if self._fast_pipeline is not None:
      self._fast_pipeline.destroy()
      self._fast_pipeline = None
    if self._rich_pipeline is not None:
      self._rich_pipeline.destroy()
      self._rich_pipeline = None
    self._alpha_tile = None
    self._thin_geo_cache = None
    self._fast_params_cache = None
    super().close()
