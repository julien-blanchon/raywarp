"""The renderer of both tracers (`WavefrontRenderer`): picks the pixel programs of a frame, and
traces the ray batches of the indirect light's bake, the light grid and the ray queries
(`ThinTracer`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Protocol, final

import warp as wp

from raywarp.core.kernels import wf_common, wf_gi
from raywarp.core.kernels.abi.output_layout import OUT_DEPTH, OUT_FIRST, OUT_SEG
from raywarp.core.kernels.wf_common import WAVEFRONT_FEATURES, reset_counter_kernel, shading_outputs
from raywarp.core.pipeline.platform.device import device_caps
from raywarp.core.trace.optix import rich_post
from raywarp.core.trace.optix.dispatch import (
  _cached_static_scene_caps,
  _derive_scene_caps,
  _has_reflective,
  _max_rays_per_caster,
  _rich_cam_model_id,
  _wavefront_trace_flags,
  build_wavefront_structs,
  casts_shadows,
  inline_fast_tier,
  pixel_raygens,
)
from raywarp.core.trace.optix.gi_rays import BakeRays, ProbeTracer, _set_count_kernel
from raywarp.core.trace.optix.software_pixels import SoftwarePixels, pixel_kernel
from raywarp.core.trace.optix.thin_optix import OptixThinTracer

if TYPE_CHECKING:
  from collections.abc import Callable

  from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays
  from raywarp.core.kernels.wf_common import ClosestBatch, ShadowBatch, WavefrontGeo
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.shade.lights import flood
  from raywarp.core.shade.lights.punctual import Lights
  from raywarp.core.shade.materials.material import LayeredMaterials
  from raywarp.core.trace.context import FrameContext
  from raywarp.core.trace.optix import accel
  from raywarp.core.trace.optix.dispatch import _SceneCaps
  from raywarp.core.trace.optix.thin_optix import PixelRenderer

# Outputs of the first sample alone: with several samples it goes through the pixel's centre.
_SHADING_AOV_BITS: Final = shading_outputs(WAVEFRONT_FEATURES)


class ThinTracer(Protocol):
  """Traces batches of rays, with OptiX or the software traversal."""

  def trace_closest_batch(
    self,
    ctx: FrameContext,
    frame: Frame,
    geo: WavefrontGeo,
    trace_flags: int,
    cb: ClosestBatch,
    *,
    max_count: int,
  ) -> None:
    """Traces the first `max_count` rays of `cb` into `cb.vis`."""

  def trace_shadow_batch(
    self,
    ctx: FrameContext,
    frame: Frame,
    geo: WavefrontGeo,
    trace_flags: int,
    sq: ShadowBatch,
    *,
    max_count: int,
  ) -> None:
    """Traces the first `max_count` rays of `sq`, each adding its light to its row."""

  def close(self) -> None:
    """Releases tracer-owned pipelines and device buffers."""


@final
class WavefrontRenderer:
  """Renders frames with the pixel programs of its tracer, and traces ray batches."""

  def __init__(self, device: wp.Device, tracer: ThinTracer, scene: accel.OptixScene | None = None) -> None:
    """A renderer on `device`; programs compile on first use."""
    self.device = device
    self.tracer = tracer
    self.scene = scene
    self.pixels: PixelRenderer = tracer if isinstance(tracer, OptixThinTracer) else SoftwarePixels(device)
    self._struct_cache: (
      tuple[
        Frame,
        tuple[tuple[int, int], int, int, int, int],
        tuple[WavefrontGeo, LayeredMaterials, Lights, Cameras, EnvironmentArrays, OutputArrays],
      ]
      | None
    ) = None
    self._caps_cache: tuple[tuple[int, int], _SceneCaps] | None = None
    self._gi_buf: BakeRays | None = None

  def _gi_scratch(self) -> BakeRays:
    if self._gi_buf is None:
      self._gi_buf = BakeRays(self.device)
    return self._gi_buf

  def _cached_caps(self, ctx: FrameContext) -> _SceneCaps:
    cached = self._caps_cache
    if cached is not None and cached[0] == ctx.generation:
      return cached[1]
    caps = _derive_scene_caps(ctx, _cached_static_scene_caps(ctx))
    self._caps_cache = (ctx.generation, caps)
    return caps

  def _get_structs(
    self, ctx: FrameContext, frame: Frame
  ) -> tuple[WavefrontGeo, LayeredMaterials, Lights, Cameras, EnvironmentArrays, OutputArrays]:
    if self.scene is not None:
      handles = (self.scene.worlds.handle, self.scene.shared.handle)
    elif ctx.software.bvh is not None:
      handles = (int(ctx.software.bvh.deformables.parts.ptr or 0), 0)
    else:
      handles = (0, 0)
    tex_ptr = int(ctx.scene.texture_array.ptr or 0)
    tex_ver = int(getattr(ctx.scene, "texture_version", 0))
    key = (ctx.generation, handles[0], handles[1], tex_ptr, tex_ver)
    cached = self._struct_cache
    if cached is not None and cached[1] == key and frame.same(cached[0]):
      return cached[2]
    built = build_wavefront_structs(ctx, frame, self.scene)
    self._struct_cache = (frame, key, built)
    return built

  def grid_tracer(
    self,
    ctx: FrameContext,
    frame: Frame,
    *,
    prepare: Callable[[], None] | None = None,
  ):
    """Returns a `GridTracer` closure executing light-grid visibility via `self.tracer`."""
    geos: list[WavefrontGeo] = []  # built at the first launch, for all rounds
    dev = self.device

    def tracer(lit: Lights, g: flood.Pass, npair: int) -> None:
      if npair <= 0:
        return
      if not geos:
        if prepare is not None:
          prepare()
        geos.append(build_wavefront_structs(ctx, frame, self.scene)[0])
      trace_flags = _wavefront_trace_flags(ctx, self.scene, centred=False, bake=True)
      rays = self._gi_scratch()
      batch_pairs = min(npair, 1 << 17)
      rays.ensure_shadow(batch_pairs, batch_pairs * 5)
      k_emit = wf_gi.make_grid_emit()
      k_fin = wf_gi.make_grid_finish()
      for first in range(0, npair, batch_pairs):
        cnt = min(batch_pairs, npair - first)
        wp.launch(reset_counter_kernel, dim=1, inputs=[], outputs=[rays.shadow.count], device=dev)
        wp.launch(k_emit, dim=cnt, inputs=[lit, g, first], outputs=[rays.shadow], device=dev)
        self.tracer.trace_shadow_batch(ctx, frame, geos[0], trace_flags, rays.shadow, max_count=cnt * 5)
        wp.launch(k_fin, dim=cnt, inputs=[g, first, rays.shadow], device=dev)

    return tracer

  def gi_tracer(
    self,
    ctx: FrameContext,
    frame: Frame,
    *,
    prepare_structures: Callable[[Frame, wp.array[wp.vec4, [int, int]]], None] | None = None,
  ) -> ProbeTracer:
    """Returns a `ProbeTracer` routing GI placement and probe bake through `self.tracer`."""
    return ProbeTracer(self, ctx, frame, prepare_structures=prepare_structures)

  def render(self, ctx: FrameContext, frame: Frame, seed: wp.array[wp.int32, [1]]) -> None:
    """Renders one frame. On a GPU the CPU never waits for it, so a CUDA graph can capture it."""
    geo, mats, lit, cams, env, out = self._get_structs(ctx, frame)
    caps = self._cached_caps(ctx)
    out_bits = out.bits
    eff = ctx.effective
    if not eff.gi and self._gi_buf is not None and not device_caps(self.device).capturing():
      self._gi_buf = None
    spp = ctx.settings.aa.spp if eff.any_rgb else 1
    has_reflective = caps.has_reflective
    max_rays_per_caster = caps.max_rays_per_caster

    tier = inline_fast_tier(ctx, out_bits=out_bits, has_reflective=has_reflective, max_rays_per_caster=max_rays_per_caster)
    if tier == "fast" and isinstance(self.tracer, OptixThinTracer):
      self.tracer.render_inline_fast(
        ctx,
        geo,
        mats,
        lit,
        cams,
        env,
        out,
        _wavefront_trace_flags(ctx, self.scene, centred=False),
        textured=eff.any_rgb and (eff.textures or eff.vertex_colors),
        coated=eff.any_rgb and (eff.clearcoat or eff.coat_layer),
        has_flex=ctx.scene.deformables.count > 0,
        alpha_blend=eff.transparency,
      )
      return

    centred_first = spp > 1 and (
      ctx.history is not None or bool(out_bits & (_SHADING_AOV_BITS | OUT_FIRST | OUT_DEPTH | OUT_SEG))
    )
    trace_flags = _wavefront_trace_flags(ctx, self.scene, centred=centred_first)
    has_primary_glass = eff.any_rgb and (eff.transparency or eff.transmissive or eff.refraction or eff.glass_shapes)
    has_glass = has_primary_glass or (eff.any_rgb and eff.shadows and (eff.translucent_shadows or eff.tinted_shadows))
    has_light_grid = eff.any_rgb and not eff.unlit and eff.culling and ctx.light_grid is not None
    has_light_cap = eff.any_rgb and not eff.unlit and eff.light_cap > 0 and (has_light_grid or ctx.scene.nlight > eff.light_cap)
    has_hit_light_cap = (
      eff.any_rgb
      and not eff.unlit
      and eff.hit_light_cap > 0
      and eff.glossy > 0
      and has_reflective
      and (has_light_grid or ctx.scene.nlight > eff.hit_light_cap)
    )
    has_soft_filter = (
      ctx.settings.soft_shadow_filter() and eff.any_rgb and not eff.unlit and eff.shadows and caps.has_soft_casters and spp == 1
    )
    has_soft_shadows = (
      (not has_soft_filter)
      and eff.any_rgb
      and not eff.unlit
      and eff.shadows
      and caps.has_soft_casters
      and (eff.shadow_samples > 1 or max_rays_per_caster > 1)
    )
    has_ray_rs = ctx.settings.sensor.ray_rolling_shutter and ctx.settings.sensor.rolling_shutter > 0.0
    self.pixels.render_inline_rich(
      ctx,
      frame,
      geo,
      mats,
      lit,
      cams,
      env,
      out,
      trace_flags,
      textured=eff.any_rgb and (eff.textures or eff.vertex_colors),
      coated=eff.any_rgb and not eff.unlit and (eff.clearcoat or eff.coat_layer),
      spp=spp,
      reflections=eff.any_rgb and not eff.unlit and eff.glossy > 0 and has_reflective,
      glass=has_glass,
      has_primary_glass=has_primary_glass,
      area_lights=eff.any_rgb and not eff.unlit and eff.area_lights,
      cam_model=_rich_cam_model_id(ctx),
      centred_first=centred_first,
      has_flex=ctx.scene.deformables.count > 0,
      light_grid=has_light_grid,
      light_cap=has_light_cap,
      hit_light_cap=has_hit_light_cap,
      light_panels=eff.any_rgb and not eff.unlit and eff.light_panels,
      light_linking=eff.any_rgb and not eff.unlit and (eff.light_linking or ctx.tables.linking_active),
      soft_shadows=has_soft_shadows,
      soft_filter=has_soft_filter,
      shadows=casts_shadows(ctx),
      rolling_shutter=has_ray_rs,
      seed=seed,
    )

  def close(self) -> None:
    """Releases the tracer's pipelines and buffers, and drops references."""
    self.tracer.close()
    self.pixels.close()
    self.scene = None
    self._struct_cache = None
    self._caps_cache = None
    self._gi_buf = None


def active_kernels(ctx: FrameContext, *, gi: bool, culling: bool, need_relight: bool) -> list[wp.Kernel]:
  """The Warp kernels that `ctx`'s first frame launches (`WavefrontRenderer.render`, the light grid
  and the bake), for `warmup.start` to compile in parallel."""
  eff = ctx.effective
  out: list[wp.Kernel] = [*wp.get_module(wf_common.__name__).kernels.values(), _set_count_kernel]
  has_reflective = _has_reflective(ctx)
  software = ctx.features.traversal == "software"
  tier = inline_fast_tier(
    ctx,
    out_bits=ctx.buffers.layout.bits,
    has_reflective=has_reflective,
    max_rays_per_caster=_max_rays_per_caster(ctx),
  )
  if tier == "rich" or software:
    if ctx.history is not None or ctx.features.history:
      out.append(rich_post.make_write_rich_motion(ctx.camera_model))
    if ctx.settings.sensor.ray_rolling_shutter and ctx.settings.sensor.rolling_shutter > 0.0:
      out.append(rich_post.make_precompute_rolling_shutter())
    if ctx.settings.soft_shadow_filter() and ctx.settings.aa.spp == 1:
      out.append(rich_post.make_filter_soft_shadows())
    glass = eff.transparency or eff.transmissive or eff.refraction or eff.glass_shapes
    if casts_shadows(ctx) or (eff.any_rgb and (glass or (eff.glossy > 0 and has_reflective))):
      out.append(rich_post.make_zero_optix_refl_queue())
      out.append(rich_post.make_resolve_pixels())
  if software:
    out.extend(pixel_kernel(name, cutouts=eff.alpha_cutout) for name in pixel_raygens(ctx))
  if culling:
    out.extend(wf_gi.grid_kernels())
  if gi:
    out.extend(wf_gi.bake_kernels(relight=need_relight))
  return out
