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
from raywarp.core.kernels.abi.output_layout import OUT_DEPTH, OUT_DIRECT, OUT_INDIRECT
from raywarp.core.kernels.wf_common import (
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
from raywarp.core.trace.optix.device.hits import anyhit_programs, intersection_name
from raywarp.core.trace.optix.device.program_module import HIT_PROGRAMS, ProgramSource
from raywarp.core.trace.optix.device.thin_fast_common import FAST_FLEX, barrett_params
from raywarp.core.trace.optix.device.thin_fast_programs import (
  FAST_ALPHA_BLEND,
  FAST_ALPHA_TAIL,
  FAST_ALPHA_TAIL_REGISTERS,
  FAST_UNIFORM_MULTICAM,
  FastLaunchParams,
  FastPrograms,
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
  SHADOW_LAMPS,
  RichLaunchParams,
  RichPrograms,
  rich_geo_from,
)
from raywarp.core.trace.optix.device.thin_programs import (
  THIN_CLOSEST_BATCH,
  THIN_MAX_REGISTERS,
  THIN_SHADOW_BATCH,
  ThinGeo,
  ThinLaunchParams,
  ThinPrograms,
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
from raywarp.core.trace.optix.pixel_queues import PixelQueues, QueueSize, shadow_point_bytes
from raywarp.core.trace.optix.pixel_versions import RichVersion, handled_struct, rich_bound_entries, rich_version, used_kinds
from raywarp.core.trace.optix.rich_post import (
  launch_filter_soft_shadows,
  make_precompute_rolling_shutter,
  make_resolve_pixels,
  make_write_rich_motion,
  make_zero_optix_refl_queue,
)
from raywarp.core.trace.optix.scene_constants import scene_constants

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


type ThinPipelineLike = OptixThinPipeline | OptixThinFastPipeline | OptixThinFastRichPipeline
# Called with a pipeline and what makes its launch: the launch runs at each replay, and is made
# outside the capture.
type CutFn = Callable[[ThinPipelineLike, Callable[[], Callable[[wp.Stream], None]]], None]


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
def version_job(version: RichVersion) -> modules.Job:
  """The OptiX module of `version` (cached: every launch asks for it)."""
  bound = rich_bound_entries(version.handled) + version.constants
  return RichPrograms(version.program), ModuleRecord(max_registers=version.max_registers, bound=bound)


@functools.cache
def _token(job: modules.Job) -> str:
  """The name of the pipeline of `job`."""
  return f"{job[0].program}#{hashlib.blake2b(repr(job).encode(), digest_size=8).hexdigest()}"


def hit_record(raygen: ModuleRecord) -> ModuleRecord:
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


def _chunks(count: int) -> int:
  """The number of `optixLaunch` calls for `count` threads."""
  return (count + MAX_LAUNCH - 1) // MAX_LAUNCH


class _OptixPipelineBase:
  """OptiX pipelines of one launch-parameter struct over a scene: one per raygen and compile
  options, all with the scene's hit programs."""

  def __init__(
    self, scene: accel.OptixScene, device: wp.Device, *, hits: ProgramSource, cutouts: bool, params_size: int
  ) -> None:
    """No pipeline yet (`hits`: the `HIT_PROGRAMS` source; `cutouts`: with the alpha test)."""
    self.device = device
    self.scene = scene
    self._ctx = scene.ctx
    self._hits = hits
    self._anyhit = anyhit_programs(cutouts=cutouts)
    self._destroyed = False
    self._owned: list[OptixObject] = []
    self._hit_programs: dict[ModuleRecord, _HitPrograms] = {}
    self.pipelines: dict[str, OptixObject] = {}
    self.sbts: dict[str, api.ShaderBindingTable] = {}
    self._raygen_records: dict[str, wp.array[wp.uint8, [int]]] = {}
    self._params_size = params_size
    self._params_buf: dict[object, wp.array[wp.uint32, [int, int]]] = {}
    self._stored: dict[object, tuple[bytes, int] | None] = {}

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
    curves = (curves_module(self._ctx, options), None) if self.scene.has_world_curves or self.scene.has_shared_curves else None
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
    programs (`hit_record`)."""
    if device_caps(self.device).capturing():
      raise RuntimeError(f"the OptiX pipeline {token} must be linked outside a capture first")
    shared = hit_record(record)
    raygen_module, hit_module = modules.load(self._ctx, [(source, record), (self._hits, shared)])
    hit_programs = self._hit_programs.get(shared)
    if hit_programs is None:
      hit_programs = self._hit_programs[shared] = self._build_hit_programs(hit_module, shared)
    raygen = self._group(_single(api.PROGRAM_GROUP_KIND_RAYGEN, raygen_module, source.program))
    self.pipelines[token] = self._link_pipeline(hit_programs.options, [raygen, *hit_programs.misses, *hit_programs.hitgroups])
    self._raygen_records[token] = _records([raygen], self.device)
    self.sbts[token] = self._make_sbt(
      self._raygen_records[token],
      hit_programs.miss_records,
      len(hit_programs.misses),
      hit_programs.hitgroup_records,
      len(hit_programs.hitgroups),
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
      cutouts=True,
      params_size=thin_programs.thin_params_size(),
    )

  def prepare(self, program: str, max_count: int = 1) -> None:
    """Links `program`'s pipeline and allocates what `launch` needs inside a CUDA graph capture, for
    up to `max_count` rays."""
    if program not in self.pipelines:
      self._link(program, ThinPrograms(program), ModuleRecord(max_registers=THIN_MAX_REGISTERS))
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
  """Pipelines that shade in their raygen, one per program and compile options."""

  def __init__(
    self, scene: accel.OptixScene, device: wp.Device, *, hits: ProgramSource, cutouts: bool, params_size: int
  ) -> None:
    super().__init__(scene, device, hits=hits, cutouts=cutouts, params_size=params_size)
    self.last_token: str | None = None

  def _ensure_pipeline(self, job: modules.Job) -> str:
    """The token of the pipeline of `job`, linked on first use."""
    source, record = job
    token = _token(job)
    if token not in self.pipelines:
      self._link(token, source, record)
    return token

  def load(self, jobs: Sequence[modules.Job]) -> None:
    """Loads the missing OptiX modules of a frame's passes at the same time (`launch_job` alone
    would load one after the other)."""
    if device_caps(self.device).capturing():
      return
    modules.load(self._ctx, [*jobs, *((self._hits, hit_record(record)) for _, record in jobs)])

  def launch_job(self, job: modules.Job, params: Params, count: int, cut_fn: CutFn | None = None) -> None:
    """Launches the raygen of `job` over `count` threads with `params`.

    Inside a capture it is only handed to `cut_fn` (`_RecordedLaunch`).
    """
    if count <= 0:
      return
    token = self._ensure_pipeline(job)
    self.last_token = token
    if device_caps(self.device).capturing() and cut_fn is not None:
      cut_fn(self, lambda: _RecordedLaunch(self, token, params, count))  # pyrefly: ignore[bad-argument-type]
      return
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
      cutouts=False,
      params_size=thin_fast_programs.fast_params_size(),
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
      cutouts=True,
      params_size=thin_fast_rich_programs.rich_params_size(),
    )

  def create_modules(self, versions: Sequence[RichVersion], params: RichLaunchParams) -> None:
    """Loads the missing OptiX modules of `versions` at the same time."""
    del params
    self.load([version_job(v) for v in versions])

  def launch(self, version: RichVersion, params: RichLaunchParams, count: int, cut_fn: CutFn | None = None) -> None:
    """Launches the program of `version` over `count` threads with `params`."""
    params.handled = handled_struct(version.handled)
    self.launch_job(version_job(version), params, count, cut_fn)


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
  """

  curves: wp.array
  primitives: wp.array
  shared_curves: wp.array
  shared_primitives: wp.array
  face_normals: wp.array


class ThreadGrid(NamedTuple):
  """How a launch's threads map to pixels.

  Cameras of one size are cut in tiles of 8 x 4 pixels, one tile per 32 threads: neighbouring rays
  run together. Other cameras take one thread per ray."""

  tiled: bool
  width: int
  height: int
  tiles_x: int
  tiles: int  # of a camera
  threads: int  # of a world

  @staticmethod
  def of(ctx: FrameContext, ncam: int) -> ThreadGrid:
    """The grid of `ctx`'s `ncam` cameras."""
    sizes = ctx.cameras.sizes
    if ncam < 1 or len(sizes) != ncam or len(set(sizes)) != 1:
      return ThreadGrid(False, 0, 0, 1, 1, ctx.nray)
    width, height = sizes[0]
    tiles_x = (width + 7) // 8
    tiles = tiles_x * ((height + 3) // 4)
    return ThreadGrid(True, width, height, tiles_x, tiles, ncam * tiles * 32)

  def flags(self, ncam: int) -> int:
    """The `trace_flags` bits of the grid."""
    if not self.tiled:
      return 0
    return THIN_SINGLE_CAM | (FAST_UNIFORM_MULTICAM if ncam > 1 else 0)

  def store(self, p: FastLaunchParams | RichLaunchParams, ctx: FrameContext, ncam: int) -> tuple[int, int, int, int]:
    """Writes the grid into `p`. Returns the shifts of its divisions (`barrett_params`): by the
    tiles of a camera, the cameras, the tiles of a row, the rays of a world."""
    none = (0, 0)
    by_tiles, by_ncam, by_row, by_nray = none, none, none, none
    if self.tiled:
      by_tiles, by_ncam, by_row = barrett_params(max(self.tiles, 1)), barrett_params(ncam), barrett_params(max(self.tiles_x, 1))
    else:
      by_nray = barrett_params(max(ctx.nray, 1))
    p.nunit = ctx.nunit
    p.nray = ctx.nray
    p.total_threads = ctx.nunit * self.threads
    p.single_cam_w = self.width
    p.single_cam_h = self.height
    p.tiles_x = self.tiles_x
    p.tiles_per_world = self.tiles
    p.tile_ncam = ncam if self.tiled else 1
    p.barrett_m_tiles = wp.uint32(by_tiles[0])
    p.barrett_m_ncam = wp.uint32(by_ncam[0])
    p.barrett_m_tx = wp.uint32(by_row[0])
    p.barrett_m_nray = wp.uint32(by_nray[0])
    return by_tiles[1], by_ncam[1], by_row[1], by_nray[1]


def _pointer(array: wp.array | None) -> int:
  """The address of `array`, 0 without one."""
  return int(array.ptr or 0) if array is not None else 0


class PixelPrograms(Protocol):
  """Launches the pixel programs."""

  def create_modules(self, versions: Sequence[RichVersion], params: RichLaunchParams) -> None:
    """Loads what the frame's passes need."""
    ...

  def launch(self, version: RichVersion, params: RichLaunchParams, count: int, cut_fn: CutFn | None = None) -> None:
    """Runs the program of `version` for `count` threads."""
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
    self._buffers: dict[str, wp.array] = {}  # `_buffer`
    self._queues: PixelQueues | None = None
    self._rich_aux_ptrs: wp.array1d[wp.uint64] | None = None
    self._rich_aux_key: tuple[int, ...] | None = None
    dev_str = str(wp.get_device(device))
    self._dummy_i = _dummy_int(dev_str)
    self._dummy_i2 = _dummy_int2d(dev_str)
    self._dummy_u32 = _dummy_u32(dev_str)
    # The launch parameters of the last frame, reused while nothing changed (building them takes
    # about 0.5 ms).
    self._rich_params_cache: tuple[tuple[object, ...], RichLaunchParams, tuple[object, ...]] | None = None

  @abc.abstractmethod
  def pixel_programs(self) -> PixelPrograms:
    """The pixel programs of the scene, created on first use."""

  @abc.abstractmethod
  def custom_geometry(self) -> CustomGeometry:
    """What the hit programs read of curves and custom primitives."""

  @abc.abstractmethod
  def structures(self, ctx: FrameContext) -> tuple[int, ...]:
    """Identifies the traversal structures `launch_params` stores, beyond the frame's structs."""

  @abc.abstractmethod
  def launch_params(self, ctx: FrameContext, frame: Frame, geo: WavefrontGeo, mats: LayeredMaterials) -> RichLaunchParams:
    """Launch parameters holding the scene's geometry and materials."""

  def _buffer(self, name: str, dtype: type, need: int) -> wp.array:
    """The buffer `name` with room for `need` entries, reused between frames."""
    held = self._buffers.get(name)
    if held is None or held.shape[0] < need:
      if device_caps(self.device).capturing():
        raise RuntimeError(f"the buffer {name} must be allocated outside a capture first")
      held = self._buffers[name] = wp.zeros(need, dtype=dtype, device=self.device)
    return held

  def _pixel_queues(self, need: QueueSize) -> PixelQueues:
    """Queues with room for `need`, reused between frames unless much too large."""
    held = self._queues
    capturing = device_caps(self.device).capturing()
    if held is not None and held.size.holds(need) and (capturing or not held.size.wastes(need)):
      return held
    if capturing:
      raise RuntimeError("the pixel queues must be allocated outside a capture first")
    self._queues = PixelQueues(need, self.device)
    return self._queues

  def _keep(self, *buffers: str, queues: bool = False) -> None:
    """Releases the buffers but `buffers`, and the queues, outside a capture."""
    if device_caps(self.device).capturing():
      return
    unused = self._buffers.keys() - set(buffers)
    if unused or (self._queues is not None and not queues):
      self._rich_params_cache = None
    for name in unused:
      del self._buffers[name]
    if not queues:
      self._queues = None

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
    spp: int,
    reflections: bool,
    glass: bool,
    has_primary_glass: bool,
    cam_model: int,
    centred_first: bool,
    has_flex: bool,
    light_grid: bool,
    light_cap: bool,
    hit_light_cap: bool,
    light_panels: bool,
    light_linking: bool,
    soft_shadows: bool,
    soft_filter: bool,
    shadows: bool,
    rolling_shutter: bool,
    seed: wp.array1d[wp.int32] | None,
  ) -> None:
    """Renders a frame with the pixel programs. The launch parameters of an unchanged frame are
    reused."""
    pipe = self.pixel_programs()
    ncam = cams.nrender
    grid = ThreadGrid.of(ctx, ncam)
    history = ctx.history
    use_rs = rolling_shutter and history is not None and ncam > 0
    flags = trace_flags | grid.flags(ncam)
    for bit, on in {
      FAST_FLEX: has_flex,
      THIN_REFLECT: reflections,
      RICH_TEXTURED: textured,
      RICH_COATED: coated,
      RICH_TAA_MOTION: history is not None,
      RICH_CENTRED_FIRST: spp > 1 and centred_first,
      RICH_LIGHT_GRID: light_grid,
      RICH_LIGHT_CAP: light_cap,
      RICH_LIGHT_PANELS: light_panels,
      RICH_SOFT_SHADOWS: soft_shadows,
      RICH_ROLLING_SHUTTER: use_rs,
      RICH_VISIBLE_LIGHTS: lit.nvisible > 0,
      RICH_RAY_DOF: ctx.settings.post.dof_aperture > 0.0,
      RICH_LIGHT_LINKING: light_linking,
    }.items():
      if on:
        flags |= bit

    curve_arr, prim_arr, shared_curve_arr, shared_prim_arr, fn_arr = self.custom_geometry()

    use_soft_filter = soft_filter and ncam > 0
    sf_samples = 2 if ctx.settings.shadows.samples == 2 else 1
    p_soft_filter = sf_samples if use_soft_filter else 0

    samples = spp * spp
    threads_per_world = grid.threads
    total_threads = ctx.nunit * threads_per_world

    see_through = has_primary_glass and total_threads > 0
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
    need_vis_t = history is not None and not can_use_out_depth
    used = {
      "vis_inst": history is not None,
      "vis_t": need_vis_t,
      "soft_shadowed": use_soft_filter,
      "soft_unshadowed": use_soft_filter,
      "soft_meta": use_soft_filter,
      "sums": samples > 1,
      "rs_pos": use_rs,
      "rs_rot": use_rs,
    }
    self._keep(*(name for name, on in used.items() if on), queues=queues)
    sums = self._buffer("sums", wp.vec4, ctx.nworld * ctx.nray) if samples > 1 else None

    # A part holds whole worlds where one fits, so no buffer of a part is shared between two.
    point_bytes = shadow_point_bytes(shadow_rays, surface=shadow_surface, rest=shadow_rest, head=shadow_head)
    chunk_lim = min(OPTIX_REFL_CHUNK_THREADS, SHADOW_BYTES // point_bytes) if shadow_rays else OPTIX_REFL_CHUNK_THREADS
    if threads_per_world > 0 and threads_per_world <= chunk_lim:
      chunk_worlds = max(1, min(ctx.nunit, chunk_lim // threads_per_world))
      chunk_threads = chunk_worlds * threads_per_world
    else:
      chunk_worlds = 1 if ctx.nunit > 0 else 0
      chunk_threads = min(total_threads, chunk_lim) if total_threads > 0 else 0
    chunk_pix = min(total_threads, chunk_threads) if total_threads > 0 else 0
    chunk_buf_npix = max(chunk_worlds * ctx.nray, 1)

    vis_inst = self._buffer("vis_inst", wp.int32, chunk_buf_npix) if history is not None else None
    vis_t = self._buffer("vis_t", wp.float32, chunk_buf_npix) if need_vis_t else None
    jitter = history.struct.jitter if history is not None and ctx.settings.taa_enabled() else None
    soft = soft_shadows or use_soft_filter
    soft_bufs: tuple[wp.array, ...] = ()
    if use_soft_filter:
      soft_bufs = tuple(self._buffer(n, wp.uint32, chunk_buf_npix) for n in ("soft_shadowed", "soft_unshadowed", "soft_meta"))

    rs_pos = rs_rot = None
    rs_rows = 0
    if use_rs:
      assert history is not None
      rs_rows = max(h for _w, h in ctx.cameras.sizes)
      need_rs = max(ctx.nworld * ncam * rs_rows, 1)
      rs_pos, rs_rot = self._buffer("rs_pos", wp.vec3, need_rs), self._buffer("rs_rot", wp.mat33, need_rs)
      wp.launch(
        make_precompute_rolling_shutter(),
        dim=ctx.nunit * ncam * rs_rows,
        inputs=[cams, history.struct.prev_camera, history.struct.count, ctx.nunit, ncam, rs_rows],
        outputs=[rs_pos, rs_rot],
        device=self.device,
      )

    # The reflection rays of a pixel: at most one at each surface it shades. The queue has room for
    # a launch's, up to `REFL_QUEUE_RAYS`: beyond, it is traced several times.
    pixel_rays = 1 + _queued_layers(env.params.max_layers) if see_through else 1
    ray_cap = min(chunk_pix * pixel_rays, max(chunk_pix, REFL_QUEUE_RAYS)) if use_2pass_refl else 1
    rq: PixelQueues | None = None
    if queues:
      rq = self._pixel_queues(
        QueueSize(
          rays=max(ray_cap, 1),
          pixels=max(chunk_pix, 1),
          coated=coated,
          split=(out.bits & OUT_INDIRECT) != 0,
          sums=use_2pass_refl or glass,
          layers=chunk_pix * _queued_layers(env.params.max_layers) if see_through else 0,
          shadow_rays=shadow_rays,
          shadow_surface=shadow_surface,
          shadow_rest=shadow_rest,
          shadow_head=shadow_head,
        )
      )

    aux_vals = (
      _pointer(fn_arr),
      int(fn_arr.shape[0]),
      _pointer(sums),
      _pointer(jitter),
      _pointer(vis_inst),
      _pointer(vis_t),
      _pointer(seed) if soft else 0,
      _pointer(history.struct.frame) if soft and history is not None else 0,
      _pointer(rs_pos),
      _pointer(rs_rot),
      rs_rows,
      ncam if use_rs else 0,
      *(tuple(map(_pointer, soft_bufs)) or (0, 0, 0)),
      _pointer(rq.table) if rq is not None else 0,
      _pointer(curve_arr),
      int(curve_arr.shape[0]),
      _pointer(prim_arr),
      int(prim_arr.shape[1]),
      _pointer(shared_curve_arr),
      int(shared_curve_arr.shape[0]),
      _pointer(shared_prim_arr),
      int(shared_prim_arr.shape[1]),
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
      grid,
      aux_ptrs_addr,
    )
    if self._rich_params_cache is not None and self._rich_params_cache[0] == rich_key:
      p = self._rich_params_cache[1]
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
      p.unit_offset = 0
      p.trace_flags = flags & ~THIN_TINTED_SHADOWS
      p.tinted_shadows = flags & THIN_TINTED_SHADOWS
      p.cam_model = cam_model
      p.spp = spp
      p.soft_filter = p_soft_filter
      by_tiles, by_ncam, by_row, by_nray = grid.store(p, ctx, ncam)
      p.barrett_s_tile = wp.uint32(by_tiles | by_ncam << 8 | by_row << 16 | by_nray << 24)
      self._rich_params_cache = (rich_key, p, (geo, mats, lit, cams, env, out))

    prog = RICH_GLASS if glass else RICH_REFL
    kinds = used_kinds(p)
    arch = device_caps(self.device).arch
    if total_threads > 0 and chunk_worlds > 0:
      bounce_prog = RICH_GLASS_BOUNCE if glass else RICH_BOUNCE
      k_res_glass = make_resolve_pixels() if use_2pass_refl or see_through else None
      names = [prog]
      if shadow_rays:
        names.append(RICH_SHADOW)
      if see_through:
        names.append(RICH_GLASS_WALK)
      if use_2pass_refl:
        names.append(bounce_prog)
      versions = {name: rich_version(name, kinds, arch=arch) for name in names}
      if ctx.settings.performance.scene_compile:
        constants = scene_constants(p)
        versions = {name: dataclasses.replace(version, constants=constants) for name, version in versions.items()}
      pipe.create_modules(list(versions.values()), p)

      def launch(program: str, count: int) -> None:
        pipe.launch(versions[program], p, count, self.cut_fn)

      queued = 0  # the most rays the reflection queue can hold now

      def launch_surfaces(count: int, most: int) -> None:
        """Lights `count` surfaces and traces their shadow rays. Each queues at most one reflection
        ray (all of them at most `most` with those queued before): the queue is traced first if it
        has no room for them."""
        nonlocal queued
        if use_2pass_refl and min(queued + count, most) > ray_cap:
          assert rq is not None
          launch(bounce_prog, queued)
          wp.launch(make_zero_optix_refl_queue(), dim=1, inputs=[rq.ray_count], device=self.device)
          queued = 0
        launch(prog, count)
        if shadow_rays:
          launch(RICH_SHADOW, count)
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
              launch(RICH_GLASS_WALK, n_chunk)
              left = n_chunk * _queued_layers(env.params.max_layers)
              part = min(left, ray_cap) if use_2pass_refl else left
              part = min(part, chunk_pix) if shadow_rays else part
              for first in range(0, left, part):
                p.layers_from = first + 1
                launch_surfaces(min(part, left - first), most)
              p.layers_from = 0
            if use_2pass_refl:
              launch(bounce_prog, queued)
            if k_res_glass is not None:
              assert rq is not None
              wp.launch(
                k_res_glass,
                dim=min(rq.size.pixels, n_chunk),
                inputs=[cams, env, rq.sum_pixel, rq.pixel_sum, sums, sample, samples],
                outputs=[out],
                device=self.device,
              )
          p.sample = 0
          sub_off += n_chunk
        if use_soft_filter:
          launch_filter_soft_shadows(
            ctx,
            cams,
            out,
            soft_bufs[0],
            soft_bufs[1],
            soft_bufs[2],
            sf_samples,
            self.device,
            unit_offset=u0,
            nunit=u_cnt,
          )
        if history is not None:
          motion_inputs = [vis_inst, vis_t, rs_pos, rs_rot, rs_rows, ncam, ctx.nray, grid.width, grid.height, u0]
          wp.launch(
            make_write_rich_motion(ctx.camera_model),
            dim=(u_cnt, ctx.nray),
            inputs=[geo, cams, *motion_inputs],
            outputs=[out, history.struct],
            device=self.device,
          )
      p.offset = wp.int64(0)
      p.unit_offset = 0

  def close(self) -> None:
    """Releases the buffers."""
    self._buffers.clear()
    self._queues = None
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
    self._thin_geo_cache: tuple[tuple[object, ...], ThinGeo] | None = None
    self._fast_params_cache: tuple[tuple[object, ...], FastLaunchParams, tuple[object, ...]] | None = None

  def custom_geometry(self) -> CustomGeometry:
    """The scene's tables."""
    sc = self.scene
    return CustomGeometry(
      curves=sc.worlds.curve_instance if sc.has_world_curves else self._dummy_i,
      primitives=sc.worlds.prim_code if sc.primitive_types else self._dummy_i2,
      shared_curves=sc.shared.curve_instance if sc.has_shared_curves else self._dummy_i,
      shared_primitives=sc.shared.prim_code if sc.shared_primitive_types else self._dummy_i2,
      face_normals=sc.tables.meshes.face_normal if sc.has_mesh else self._dummy_u32,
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
    p.curve_instance, p.prim_code, p.shared_curve_instance, p.shared_prim_code, p.face_normal = self.custom_geometry()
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

  def render_inline_fast(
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
    has_flex: bool,
    alpha_blend: bool,
  ) -> None:
    """Renders a plain frame of pinhole cameras with one launch of the fast programs, and a second
    one for its see-through surfaces (`alpha_blend`). The launch parameters of an unchanged frame
    are reused."""
    self._keep(*(("alpha_tile",) if alpha_blend else ()))
    pipe = self.fast_pipeline()
    ncam = cams.nrender
    grid = ThreadGrid.of(ctx, ncam)
    total_threads = ctx.nunit * grid.threads
    flags = trace_flags | grid.flags(ncam)
    if has_flex:
      flags |= FAST_FLEX
    if alpha_blend:
      flags |= FAST_ALPHA_BLEND

    alpha_ptr = alpha_len = 0
    if alpha_blend:
      alpha_tile = self._buffer("alpha_tile", wp.uint8, max((total_threads + 31) // 32, 1))
      alpha_tile.zero_()
      alpha_ptr = _pointer(alpha_tile)
      alpha_len = int(alpha_tile.shape[0])

    curve_arr, prim_arr, shared_curve_arr, shared_prim_arr, fn_arr = self.custom_geometry()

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
      grid,
      alpha_ptr,
      alpha_len,
      _pointer(curve_arr),
      _pointer(prim_arr),
      _pointer(shared_curve_arr),
      _pointer(shared_prim_arr),
      _pointer(fn_arr),
    )
    if self._fast_params_cache is not None and self._fast_params_cache[0] == fast_key:
      p = self._fast_params_cache[1]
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
      p.trace_flags = flags
      by_tiles, by_ncam, by_row, by_nray = grid.store(p, ctx, ncam)
      p.barrett_s_tiles = wp.uint32(by_tiles)
      p.barrett_s_ncam = wp.uint32(by_ncam)
      p.barrett_s_tx = wp.uint32(by_row)
      p.barrett_s_nray = wp.uint32(by_nray)
      p.alpha_tile_ptr = wp.uint64(alpha_ptr)
      p.alpha_tile_len = alpha_len
      self._fast_params_cache = (fast_key, p, (geo, mats, lit, cams, env, out))

    record = ModuleRecord(max_registers=fast_max_registers(coated=coated, arch=device_caps(self.device).arch))
    jobs: list[modules.Job] = [(FastPrograms(fast_raygen_name(textured=textured, coated=coated)), record)]
    if alpha_blend:
      jobs.append((FastPrograms(FAST_ALPHA_TAIL), ModuleRecord(max_registers=FAST_ALPHA_TAIL_REGISTERS)))
    if ctx.settings.performance.scene_compile:
      constants = scene_constants(p)
      jobs = [(source, dataclasses.replace(record, bound=constants)) for source, record in jobs]
    pipe.load(jobs)
    for job in jobs:
      pipe.launch_job(job, p, total_threads, self.cut_fn)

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
    self._thin_geo_cache = None
    self._fast_params_cache = None
    super().close()
