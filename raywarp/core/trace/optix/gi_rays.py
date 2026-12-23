"""The rays of the indirect light's bake: the light grid's, the placement's and the probes'.

Each kind runs in batches: `wf_gi` kernels start the rays, `ThinTracer` traces them, other `wf_gi`
kernels read the hits. `BakeRays` holds the buffers of a batch.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp._base.identity import Same
from raywarp.core.kernels import wf_gi
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.structs import EnvironmentArrays
from raywarp.core.kernels.probe import _PROBE_LAYERS
from raywarp.core.kernels.wf_common import WF_MODULE_OPTIONS, ShadowBatch, reset_counter_kernel
from raywarp.core.pipeline.gpu_scene.gpu_scene import shadow_transmit
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.shade.gi import groups as gi_groups
from raywarp.core.shade.gi import kernels as gi_kernels
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.trace import frame_structs
from raywarp.core.trace.optix.device.thin_programs import THIN_CLOSEST_BATCH, THIN_SHADOW_BATCH
from raywarp.core.trace.optix.dispatch import (
  _alloc_closest_batch,
  _copy_struct,
  _materials_from_layered,
  _new_chunk,
  _wavefront_trace_flags,
  _wavefront_word,
  build_wavefront_structs,
)

if TYPE_CHECKING:
  from collections.abc import Callable

  from raywarp.core.kernels.wf_common import ClosestBatch
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.shade.gi.relight import RelightTracer
  from raywarp.core.shade.gi.volume import ProbeInputs
  from raywarp.core.trace.context import FrameContext
  from raywarp.core.trace.optix.wavefront import WavefrontRenderer

wp.set_module_options(dict(WF_MODULE_OPTIONS))

# Rays of one batch of placement rays.
_PLACEMENT_BATCH: Final = 1 << 18


def _shadow_batch(rows: int, queue: int, dev: wp.Device) -> ShadowBatch:
  """A shadow queue of `queue` rays that add to `rows` rows; what only camera rays use is empty."""
  sq = ShadowBatch()
  sq.ray0 = wp.zeros(queue, dtype=wp.vec4, device=dev)
  sq.weight = wp.zeros(queue, dtype=wp.vec3, device=dev)
  sq.meta = wp.zeros(queue, dtype=wp.vec3i, device=dev)
  sq.count = wp.zeros(1, dtype=wp.int32, device=dev)
  sq.capacity = queue
  sq.accum_hdr = wp.zeros(rows, dtype=wp.vec3, device=dev)
  sq.accum_direct = wp.zeros(rows, dtype=wp.vec3, device=dev)
  sq.accum_indirect = wp.zeros(1, dtype=wp.vec3, device=dev)
  sq.budget_vis = wp.zeros(1, dtype=wp.vec3, device=dev)
  sq.shadow_aov = wp.zeros(rows, dtype=wp.float32, device=dev)
  sq.primary_scale = wp.zeros(1, dtype=wp.float32, device=dev)
  sq.soft_filter = 0
  sq.soft_pen_param = wp.zeros(1, dtype=wp.vec4, device=dev)
  sq.soft_pix_dst = wp.zeros(1, dtype=wp.int32, device=dev)
  sq.soft_accum = wp.zeros(1, dtype=wp.vec3, device=dev)
  sq.soft_unsh = wp.zeros(1, dtype=wp.vec3, device=dev)
  sq.soft_pen_acc = wp.zeros(1, dtype=wp.vec2, device=dev)
  sq.soft_state_bits = wp.zeros(1, dtype=wp.uint32, device=dev)
  sq.soft_geom = wp.zeros(1, dtype=wp.uint32, device=dev)
  sq.soft_pix_info = wp.zeros(1, dtype=wp.vec4, device=dev)
  return sq


def _layer_rays(n: int, dev: wp.Device) -> wf_gi.LayerRays:
  rays = wf_gi.LayerRays()
  rays.world = wp.zeros(n, dtype=wp.int32, device=dev)
  rays.origin = wp.zeros(n, dtype=wp.vec3, device=dev)
  rays.direction = wp.zeros(n, dtype=wp.vec3, device=dev)
  rays.length = wp.zeros(n, dtype=wp.float32, device=dev)
  rays.travelled = wp.zeros(n, dtype=wp.float32, device=dev)
  rays.dist = wp.zeros(n, dtype=wp.float32, device=dev)
  rays.flags = wp.zeros(n, dtype=wp.int32, device=dev)
  return rays


def _probe_rays(n: int, dev: wp.Device) -> wf_gi.ProbeRays:
  probe = wf_gi.ProbeRays()
  probe.stream = wp.zeros(n, dtype=wp.int32, device=dev)
  probe.throughput = wp.zeros(n, dtype=wp.float32, device=dev)
  probe.tint = wp.zeros(n, dtype=wp.vec3, device=dev)
  probe.sky = wp.zeros(n, dtype=wp.float32, device=dev)
  probe.weight = wp.zeros(n, dtype=wp.vec3, device=dev)
  probe.at = wp.zeros(n, dtype=wp.float32, device=dev)
  probe.normals = wp.zeros(n, dtype=wp.vec2ui, device=dev)
  return probe


@final
class BakeRays:
  """The buffers of one batch of bake rays. They only grow: a recorded graph keeps its arrays."""

  def __init__(self, device: wp.Device) -> None:
    """Buffers for one ray on `device`."""
    self.device = device
    self.closest = _alloc_closest_batch(1, device)
    self.reverse = _alloc_closest_batch(1, device)
    self.layers = _layer_rays(1, device)
    self.probe = _probe_rays(1, device)
    self.shadow = _shadow_batch(1, 1, device)

  def ensure(self, *, closest: int = 0, layers: int = 0, probe: int = 0, reverse: int = 0) -> None:
    """Room for this many rays of each kind."""
    if self.closest.capacity < closest:
      self.closest = _alloc_closest_batch(closest, self.device)
    if self.reverse.capacity < reverse:
      self.reverse = _alloc_closest_batch(reverse, self.device)
    if self.layers.flags.shape[0] < layers:
      self.layers = _layer_rays(layers, self.device)
    if self.probe.stream.shape[0] < probe:
      self.probe = _probe_rays(probe, self.device)

  def ensure_shadow(self, rows: int, queue: int) -> None:
    """Room for `queue` shadow rays that add to `rows` rows."""
    have = self.shadow.accum_hdr.shape[0], self.shadow.capacity
    if have[0] < rows or have[1] < queue:
      self.shadow = _shadow_batch(max(rows, have[0]), max(queue, have[1]), self.device)


@final
class _Scene:
  """One frame's structs for the bake's rays, and the two ways to trace them."""

  def __init__(self, wf: WavefrontRenderer, ctx: FrameContext, frame: Frame, *, cached: bool = False) -> None:
    """Builds the structs of `frame` (`cached`: those of the last call, if nothing changed)."""
    self.wf = wf
    self.ctx = ctx
    self.frame = frame
    build = wf._get_structs(ctx, frame) if cached else build_wavefront_structs(ctx, frame, wf.scene)
    self.geo, self.mats, _lit, self.cams, _env, _out = build
    self.chunk = _new_chunk(wf.device)
    self.chunk.spp = 1
    self.chunk.trace_flags = _wavefront_trace_flags(ctx, wf.scene, centred=False, bake=True)

  def lit_by(self, lit: Lights, env: EnvironmentArrays) -> tuple[Lights, EnvironmentArrays]:
    """`lit` and `env` for these structs. One shadow ray per light: a probe averages many rays."""
    self.geo = _copy_struct(self.geo)
    self.geo.rt = _copy_struct(self.geo.rt)
    self.geo.rt.shadow_samples = 1
    word = _wavefront_word(self.ctx, self.wf.scene) & ~toggles.GEO_ALL
    lit = _copy_struct(lit)
    toggles.store(lit, word)
    env = _copy_struct(env)
    env.params = _copy_struct(env.params)
    toggles.store(env, word)
    env.params.rt = self.geo.rt
    return lit, env

  def closest(self, rays: ClosestBatch, n: int) -> None:
    """Traces the queued rays (at most `n`)."""
    self.wf.tracer.trace_closest_batch(self.ctx, self.frame, self.geo, self.cams, self.chunk, rays, max_count=n)

  def shadows(self, rays: ShadowBatch, n: int) -> None:
    """Traces the queued shadow rays (at most `n`), each adding its light to its row."""
    self.wf.tracer.trace_shadow_batch(self.ctx, self.frame, self.geo, self.cams, self.chunk, rays, max_count=n)


@wp.kernel(enable_backward=False)
def _set_count_kernel(count: wp.array1d[wp.int32], value: int):
  """Sets a 1-element queue counter on the device (CUDA-graph-safe)."""
  count[0] = value


@final
class PlacementTracer:
  """Traces the rays that decide where probes stand and what they see (`volume.PlacementRays`)."""

  def __init__(self, wf: WavefrontRenderer, ctx: FrameContext, frame: Frame, colors: wp.array[wp.vec4, [int, int]]) -> None:
    """Placement in `frame`, its instances colored `colors`."""
    self.scene = _Scene(wf, ctx, dataclasses.replace(frame, instance_color=colors))
    self.mats = _materials_from_layered(self.scene.mats)
    self.rays = wf._gi_scratch()
    self.device = wf.device
    # OptiX does not report the far side of a curve: such scenes trace each ray backwards too.
    self.two_ways = wf.scene is not None and (wf.scene.has_world_curves or wf.scene.has_shared_curves)

  def _trace(self, n: int) -> None:
    geo, fwd, rev, dev = self.scene.geo, self.rays.closest, self.rays.reverse, self.device
    wp.launch(_set_count_kernel, dim=1, inputs=[fwd.count, n], device=dev)
    self.scene.closest(fwd, n)
    if self.two_ways:
      wp.launch(wf_gi.make_backface_emit(), dim=n, inputs=[geo, fwd], outputs=[rev], device=dev)
      wp.launch(_set_count_kernel, dim=1, inputs=[rev.count, n], device=dev)
      self.scene.closest(rev, n)
      wp.launch(wf_gi.make_backface_merge(), dim=n, inputs=[rev], outputs=[fwd], device=dev)

  def _through_glass(
    self,
    launch: gi_kernels.StaticLaunch | gi_kernels.WallsLaunch | gi_kernels.AoLaunch,
    n: int,
    per_unit: int,
    start: wp.Kernel,
    finish: wp.Kernel,
  ) -> None:
    """Traces `per_unit` rays of each of `n` units to the first surface that is not glass."""
    rays, dev = self.rays, self.device
    batch = min(n, _PLACEMENT_BATCH // per_unit)
    room = batch * per_unit
    rays.ensure(closest=room, layers=room, reverse=room if self.two_ways else 0)
    for first in range(0, n, max(batch, 1)):
      units = min(batch, n - first)
      count = units * per_unit
      wp.launch(start, dim=count, inputs=[launch, first], outputs=[rays.layers], device=dev)
      for _ in range(gi_kernels.SEE_THROUGH_LAYERS):
        wp.launch(wf_gi.make_emit(), dim=count, inputs=[rays.layers], outputs=[rays.closest], device=dev)
        self._trace(count)
        inputs = [self.scene.geo, self.mats, launch.see_through, rays.closest]
        wp.launch(wf_gi.make_free_step(), dim=count, inputs=inputs, outputs=[rays.layers], device=dev)
      wp.launch(finish, dim=units, inputs=[launch, first, rays.layers], device=dev)

  def survey(self, launch: gi_kernels.SurveyLaunch, n: int) -> None:
    """`n` (ray, point) units of a survey."""
    rays, dev = self.rays, self.device
    room = min(n, _PLACEMENT_BATCH)
    rays.ensure(closest=room, reverse=room if self.two_ways else 0)
    for first in range(0, n, _PLACEMENT_BATCH):
      count = min(_PLACEMENT_BATCH, n - first)
      wp.launch(wf_gi.make_survey_emit(), dim=count, inputs=[launch, first], outputs=[rays.closest], device=dev)
      self._trace(count)
      inputs = [self.scene.geo, self.mats, launch, first, rays.closest]
      wp.launch(wf_gi.make_survey_finish(), dim=count, inputs=inputs, device=dev)

  def static(self, launch: gi_kernels.StaticLaunch, n: int) -> None:
    """`n` (ray, probe) units of the static bake."""
    self._through_glass(launch, n, 1, wf_gi.make_static_start(), wf_gi.make_static_finish())

  def walls(self, launch: gi_kernels.WallsLaunch, n: int) -> None:
    """`n` texels of the ambient cube's walls."""
    self._through_glass(launch, n, wf_gi.WALL_RAYS, wf_gi.make_walls_start(), wf_gi.make_walls_finish())

  def ao(self, launch: gi_kernels.AoLaunch, n: int) -> None:
    """`n` listed texels of contact occlusion."""
    self._through_glass(launch, n, gi_kernels.AO_RAYS, wf_gi.make_ao_start(), wf_gi.make_ao_finish())


def _has_static_transparency(ctx: FrameContext) -> bool:
  """Whether any static (non-dynamic) instance needs multi-layer pass-through in GI relight."""
  if not ctx.effective.transparency:
    return False
  dyn = np.asarray(ctx.layout.dynamic, bool).copy()
  for mask in ctx.layout.groups.values():
    dyn |= np.asarray(mask, bool)
  sc = ctx.scene
  tx = shadow_transmit(sc)
  static_tx = tx.size > 0 and bool(np.any(np.any(tx > 0.0, axis=-1) & (~dyn[: len(tx)])))
  sc_caps = sc.capabilities
  pw_alpha = "instance.color" in ctx.per_world_fields or "material.base_color" in ctx.per_world_fields
  return static_tx or sc_caps.transmissive or sc_caps.alpha_map or pw_alpha


# Most rays and shadow-queue entries (40 B each) of one batch of probe rays: a batch costs a fixed
# number of launches, which was most of a bake's time with small batches.
_PROBE_BATCH_RAYS: Final = 1 << 19
_PROBE_BATCH_SHADOWS: Final = 1 << 22


# The per-world fields that give each world shadow rays of its own.
_LIGHT_GEOMETRY: Final = frozenset(
  {f"light.{name}" for name in ("pos", "dir", "size", "radius", "axis", "type", "shape", "cast_shadow")} | {"instance.material"}
)
_LIGHT_TABLES: Final = frozenset(name.replace(".", "_") for name in _LIGHT_GEOMETRY)

# Layers of a relight ray: glass, then what is behind it.
_RELIGHT_LAYERS: Final = 2
# Most visibilities (shared rays x lights) kept for all worlds.
_SHARED_VISIBILITIES: Final = 1 << 19


def _own_rays(ctx: FrameContext, frame: Frame) -> bool:
  """Whether each world traces rays of its own: past glass, or cut-outs that differ by world."""
  layered = _has_static_transparency(ctx) and ctx.params.max_layers > 1
  return layered or (ctx.effective.alpha_cutout and frame_structs.opacity_varies(ctx, frame))


def _same_shadows(ctx: FrameContext, frame: Frame, *, in_place: bool) -> bool:
  """Whether every world casts the same shadows: nothing they depend on is declared per world or
  has a row per world. A simulator gives every lamp a pose per world, moved or not: `in_place`
  says that they are all where world 0's are."""
  per_light = [getattr(frame, name) for name in sorted(_LIGHT_TABLES - (gi_groups.LIGHT_POSES if in_place else frozenset()))]
  return (
    _LIGHT_GEOMETRY.isdisjoint(ctx.per_world_fields)
    and all(t.shape[0] <= 1 for t in per_light)
    and not ctx.effective.translucent_shadows
  )


def shares_shadows(ctx: FrameContext, frame: Frame) -> bool:
  """Whether worlds whose lamps are at the same places can share their shadow rays."""
  return not _own_rays(ctx, frame) and _same_shadows(ctx, frame, in_place=True)


def _whole_samples(total: int, nray: int, most: int) -> int:
  """The rays of one batch of `total`: whole samples of `nray` rays, `most` rays at most."""
  return max(nray, min(total, most) // nray * nray)


def _probe_batch(n: int, shadows_per_hit: int) -> int:
  """The rays of one batch of `n` probe rays that queue at most `shadows_per_hit` shadow rays."""
  return max(1, min(n, _PROBE_BATCH_RAYS, _PROBE_BATCH_SHADOWS // shadows_per_hit))


@final
class ProbeTracer:
  """Traces and lights the rays of the bake (the `GiRays` protocol) over one frame."""

  def __init__(
    self,
    wf: WavefrontRenderer,
    ctx: FrameContext,
    frame: Frame,
    *,
    prepare_structures: Callable[[Frame, wp.array[wp.vec4, [int, int]]], None] | None = None,
  ) -> None:
    """`prepare_structures`: builds what the rays hit, for a frame and its instance colors."""
    self.wf = wf
    self.ctx = ctx
    self.frame = frame
    self._prepare_structures = prepare_structures
    self._last_prepared: tuple[Same, Same] | None = None

  @property
  def _shadowed(self) -> bool:
    return self.ctx.effective.shadows and self.wf._cached_caps(self.ctx).n_casters > 0

  @property
  def _casters(self) -> int:
    return max(1, self.wf._cached_caps(self.ctx).n_casters)

  @property
  def _per_hit(self) -> int:
    """The shadow rays a hit queues at most."""
    return min(self._casters, wf_gi.EXACT_LIGHTS)

  def prepare(self, n_rays: int) -> None:
    """Links, allocates and compiles what `n_rays` probe rays need: a later update may run in a
    recorded graph, where none of it can happen, though the bake itself came from the disk."""
    if n_rays <= 0:
      return
    batch = _probe_batch(n_rays, self._per_hit)
    if hasattr(self.wf.tracer, "pipeline"):
      pipe = self.wf.tracer.pipeline()
      if hasattr(pipe, "prepare"):
        pipe.prepare(THIN_CLOSEST_BATCH, batch)
        if self._shadowed:
          pipe.prepare(THIN_SHADOW_BATCH, batch * self._per_hit)
    _new_chunk(self.wf.device)
    rays = self.wf._gi_scratch()
    rays.ensure(closest=batch, layers=batch, probe=batch)
    rays.ensure_shadow(batch, batch * self._per_hit)
    for kernel in (*wf_gi.probe_kernels(), _set_count_kernel, reset_counter_kernel):
      wp.load_module(kernel.module, device=self.wf.device)

  def _ensure_structures(self, source: Frame, colors: wp.array[wp.vec4, [int, int]]) -> None:
    """Builds what the rays hit, once for the same frame and colors."""
    if self._prepare_structures is None:
      return
    key = (Same(source), Same(colors))
    if self._last_prepared != key:
      self._prepare_structures(source, colors)
      self._last_prepared = key

  def _light_layer(
    self,
    scene: _Scene,
    lit: Lights,
    env: EnvironmentArrays,
    spread: float,
    updates: wp.array1d[wp.int32],
    n: int,
    *,
    record: bool,
    read_count: bool,
  ) -> None:
    """Traces the queued rays, lights their hits, then traces the shadow rays those queued
    (`read_count`: launches just as many, which waits for the device)."""
    rays = self.wf._gi_scratch()
    dev = self.wf.device
    scene.closest(rays.closest, n)
    wp.launch(reset_counter_kernel, dim=1, inputs=[], outputs=[rays.shadow.count], device=dev)
    wp.launch(
      wf_gi.make_shade_layer(),
      dim=n,
      inputs=[scene.geo, scene.mats, lit, env, rays.closest, spread, updates, int(record)],
      outputs=[rays.layers, rays.probe, rays.shadow],
      device=dev,
    )
    if not self._shadowed:
      return
    queued = int(host_copy(rays.shadow.count)[0]) if read_count else n * self._per_hit
    if queued > rays.shadow.capacity:
      raise RuntimeError(f"the probe bake queued {queued} shadow rays, room for {rays.shadow.capacity}")
    scene.shadows(rays.shadow, queued)

  def probe(
    self,
    launch: gi_kernels.ProbeLaunch,
    n: int,
    *,
    source: Frame,
    colors: wp.array[wp.vec4, [int, int]],
    lit: Lights,
    env: EnvironmentArrays,
  ) -> None:
    """Traces and lights `n` (group, ray, probe) units of an update."""
    if n <= 0:
      return
    self._ensure_structures(source, colors)
    scene = _Scene(self.wf, self.ctx, dataclasses.replace(source, instance_color=colors))
    lit, env = scene.lit_by(lit, env)
    dev = self.wf.device
    batch = _probe_batch(n, self._per_hit)
    rays = self.wf._gi_scratch()
    rays.ensure(closest=batch, layers=batch, probe=batch)
    rays.ensure_shadow(batch, batch * self._per_hit)
    # Few rays pass the first surface, so a bake reads how many shadow rays each layer queued. An
    # update reads nothing back (it may be in a recorded graph).
    bake = launch.hits.at.shape[0] > 0
    layers = _PROBE_LAYERS * self.ctx.params.max_layers if self.ctx.effective.transparency else 1
    for first in range(0, n, batch):
      count = min(batch, n - first)
      started = [rays.layers, rays.probe, rays.shadow]
      wp.launch(wf_gi.make_probe_start(), dim=count, inputs=[env, launch, first], outputs=started, device=dev)
      for _ in range(layers):
        wp.launch(wf_gi.make_emit(), dim=count, inputs=[rays.layers], outputs=[rays.closest], device=dev)
        wp.launch(_set_count_kernel, dim=1, inputs=[rays.closest.count, count], device=dev)
        self._light_layer(scene, lit, env, launch.spread, launch.updates, count, record=True, read_count=bake)
      wp.launch(wf_gi.make_probe_finish(), dim=count, inputs=[env, launch, *started, first], device=dev)

  def placement(self, colors: wp.array[wp.vec4, [int, int]]) -> PlacementTracer:
    """The placement's rays over geometry of these colors."""
    self._ensure_structures(self.frame, colors)
    return PlacementTracer(self.wf, self.ctx, self.frame, colors)

  def _relight_layers(
    self, scene: _Scene, launch: gi_kernels.RelightLaunch, lit: Lights, env: EnvironmentArrays, rows: int
  ) -> None:
    """Each world traces its own rays: glass in front of a surface, or cut-outs, may differ between
    worlds."""
    rays = self.wf._gi_scratch()
    dev = self.wf.device
    nray = launch.dirs.shape[0]
    total = rows * launch.ncell * launch.nsample * nray
    batch = _whole_samples(total, nray, (1 << 19) // max(1, self._per_hit // 4))
    rays.ensure(closest=batch, layers=batch, probe=batch)
    rays.ensure_shadow(batch, batch * self._per_hit)
    no_updates = wp.empty(0, dtype=wp.int32, device=dev)
    for first in range(0, total, batch):
      n = min(batch, total - first)
      started = [rays.layers, rays.probe, rays.shadow]
      wp.launch(wf_gi.make_relight_start(), dim=n, inputs=[env, launch, first], outputs=started, device=dev)
      for _ in range(_RELIGHT_LAYERS):
        wp.launch(wf_gi.make_emit(), dim=n, inputs=[rays.layers], outputs=[rays.closest], device=dev)
        wp.launch(wf_gi.set_relight_count, dim=1, inputs=[launch, first, n], outputs=[rays.closest.count], device=dev)
        self._light_layer(scene, lit, env, launch.spread, no_updates, n, record=False, read_count=False)
      wp.launch(wf_gi.make_relight_finish(), dim=n // nray, inputs=[env, launch, rays.shadow, first], device=dev)

  def _relight_shared(
    self, scene: _Scene, launch: gi_kernels.RelightLaunch, lit: Lights, env: EnvironmentArrays, rows: int
  ) -> None:
    """The worlds share world 0's rays, and while no light moves in any of them its shadow rays."""
    rays = self.wf._gi_scratch()
    dev = self.wf.device
    nray = launch.dirs.shape[0]
    base = launch.ncell * launch.nsample * nray
    visibilities = base * max(1, lit.nlight)
    shared = visibilities <= _SHARED_VISIBILITIES and self._lights_stand_still(scene.frame)
    batch = _whole_samples(rows * base, nray, 1 << 20 if shared else (1 << 20) // max(1, self._per_hit // 4))
    rays.ensure(closest=base)
    if shared:
      rays.ensure_shadow(max(visibilities, batch), base * self._casters)
    else:
      rays.ensure_shadow(batch, batch * self._per_hit)

    wp.launch(wf_gi.make_relight_base_emit(), dim=base, inputs=[env, launch], outputs=[rays.closest], device=dev)
    wp.launch(wf_gi.set_relight_count, dim=1, inputs=[launch, 0, base], outputs=[rays.closest.count], device=dev)
    scene.closest(rays.closest, base)
    if shared and self._shadowed:
      wp.launch(reset_counter_kernel, dim=1, inputs=[], outputs=[rays.shadow.count], device=dev)
      inputs = [scene.geo, scene.mats, lit, env, launch, rays.closest]
      wp.launch(wf_gi.make_relight_base_shadows(), dim=base, inputs=inputs, outputs=[rays.shadow], device=dev)
      scene.shadows(rays.shadow, base * self._casters)
    shade = wf_gi.make_relight_shade(shared_shadows=shared)
    for first in range(0, rows * base, batch):
      n = min(batch, rows * base - first)
      if not shared:
        wp.launch(reset_counter_kernel, dim=1, inputs=[], outputs=[rays.shadow.count], device=dev)
      inputs = [scene.geo, scene.mats, lit, env, launch, rays.closest, first]
      wp.launch(shade, dim=n, inputs=inputs, outputs=[rays.shadow], device=dev)
      if self._shadowed and not shared:
        scene.shadows(rays.shadow, n * self._per_hit)
      wp.launch(wf_gi.make_relight_finish(), dim=n // nray, inputs=[env, launch, rays.shadow, first], device=dev)

  def _lights_stand_still(self, frame: Frame) -> bool:
    """Whether every world casts the same shadows (`_same_shadows`)."""
    return _same_shadows(self.ctx, frame, in_place=self.ctx.lights_in_place)

  def relight_tracer(self, *, source: Frame, colors: wp.array[wp.vec4, [int, int]]) -> RelightTracer:
    """The tracer of each world's own light over geometry of these colors."""

    def trace(launch: gi_kernels.RelightLaunch, inputs: ProbeInputs, lit: Lights, rows: int) -> None:
      if rows * launch.ncell * launch.nsample * launch.dirs.shape[0] <= 0:
        return
      self._ensure_structures(source, colors)
      same = colors is source.instance_color
      frame = source if same else dataclasses.replace(source, instance_color=colors)
      scene = _Scene(self.wf, self.ctx, frame, cached=same)
      # A light slot is baked with the scene's own emission off.
      if inputs.mats.material_emission is not scene.mats.material_emission:
        scene.mats = _copy_struct(scene.mats)
        scene.mats.material_emission = inputs.mats.material_emission
      lit, env = scene.lit_by(lit, inputs.env)
      if _own_rays(self.ctx, source):
        self._relight_layers(scene, launch, lit, env, rows)
      else:
        self._relight_shared(scene, launch, lit, env, rows)

    return trace
