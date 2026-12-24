"""One Wavefront OptiX build of a Renderer (`OptixRenderer`): acceleration structures and thin-trace
wavefront renderer (`WavefrontRenderer` + `OptixThinTracer`).

A frame, enqueued on Warp's stream without host synchronisation: the structures' writes and
refits (`accel.OptixScene`, once per frame: light-grid, GI, area-shadow, and camera
passes share them) followed by `WavefrontRenderer` executing primary/secondary/shadow traces
through the single fixed thin-trace OptiX module (`thin_optix.py`).

CUDA graphs: stream capture cannot record OptiX calls (see `graph.py`). Inside `Renderer.capture`
the Warp kernels of a frame are captured as usual and the capture is cut at the OptiX calls
(refits, `optixLaunch`), which `RenderGraph.launch` enqueues between the graph segments.
"""

from __future__ import annotations

import dataclasses
import threading
import weakref
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp._base.identity import Same
from raywarp.core.pipeline.platform.device import device_caps, host_copy
from raywarp.core.trace import omm_sources
from raywarp.core.trace.optix import accel, graph, ptx
from raywarp.core.trace.optix.device.program_module import HIT_PROGRAMS, ProgramSource
from raywarp.core.trace.optix.device.thin_fast_programs import FAST_ALPHA_TAIL, FastPrograms, fast_raygen_name
from raywarp.core.trace.optix.device.thin_fast_rich_programs import (
  RichPrograms,
)
from raywarp.core.trace.optix.device.thin_programs import THIN_CLOSEST_BATCH, THIN_SHADOW_BATCH, ThinPrograms
from raywarp.core.trace.optix.dispatch import _has_reflective, _max_rays_per_caster, inline_fast_tier, pixel_raygens
from raywarp.core.trace.optix.thin_optix import OptixThinTracer
from raywarp.core.trace.optix.wavefront import WavefrontRenderer

if TYPE_CHECKING:
  from collections.abc import Callable

  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.shade.gi.volume import GiRays
  from raywarp.core.trace.backend import GridTracer
  from raywarp.core.trace.context import FrameContext
  from raywarp.core.trace.optix.thin_optix import ThinPipelineLike


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class SpecKey:
  """What an OptixRenderer is built for (`spec_key`; it is rebuilt when this changes)."""

  nworld: int
  cut_all: bool  # every instance with a material may be cut out (`_cut_all`)
  micromaps: bool  # cut-out meshes may get opacity micromaps (`omm_sources.allowed`)


# The tables that decide which instances are cut out (`accel.cut_instances`).
_CUT_TABLES: Final = frozenset({"material.alpha_cutoff", "instance.material"})


def _cut_all(ctx: FrameContext) -> bool:
  """Whether every instance with a material may be cut out: its cutoffs or material ids are
  per-world declarations, or live binding slots (MuJoCo's `geom_matid`: a write moves a geom onto
  a cut-out material without a rebuild), so the build cannot know the cut-out set."""
  varying = _CUT_TABLES & (ctx.per_world_fields | set(ctx.scene.binding.slots(None)))
  if "material.alpha_cutoff" in varying:
    return True
  if not varying:
    return False
  cutoff = ctx.scene.tables.get("material.alpha_cutoff")
  return cutoff is not None and cutoff.shape[-1] > 0 and _any_cutoff(cutoff)


# Whether a static cutoff table holds a cutoff > 0, per table (read back once: `_cut_all` runs at
# every frame's `spec_key`).
_CUTOFFS_LOCK: Final = threading.RLock()
_CUTOFFS: Final[weakref.WeakKeyDictionary[wp.array, bool]] = weakref.WeakKeyDictionary()


def _any_cutoff(cutoff: wp.array) -> bool:
  """Whether the static table `cutoff` has a cutoff > 0 (cached per table)."""
  with _CUTOFFS_LOCK:
    found = _CUTOFFS.get(cutoff)
    if found is not None:
      return found
  has_cutoff = bool(np.any(host_copy(cutoff) > 0.0))
  with _CUTOFFS_LOCK:
    _CUTOFFS[cutoff] = has_cutoff
    return has_cutoff


def spec_key(ctx: FrameContext) -> SpecKey:
  """What an OptixRenderer is built for (rebuilt only when world count or acceleration-structure
  flags change; runtime settings, camera model, `aa.spp`, and outputs never rebuild it)."""
  return SpecKey(
    nworld=ctx.nworld,
    cut_all=_cut_all(ctx),
    micromaps=omm_sources.allowed(ctx),
  )


def _frame_programs(ctx: FrameContext) -> list[ProgramSource]:
  """The OptiX programs the first frame launches (one missing here compiles at its launch)."""
  eff = ctx.effective
  tier = inline_fast_tier(
    ctx,
    out_bits=ctx.buffers.layout.bits,
    has_reflective=_has_reflective(ctx),
    max_rays_per_caster=_max_rays_per_caster(ctx),
  )
  programs: list[ProgramSource] = []
  if eff.gi or eff.culling:
    programs += [ThinPrograms(name) for name in (THIN_CLOSEST_BATCH, THIN_SHADOW_BATCH, HIT_PROGRAMS)]
  if tier == "fast":
    raygen = fast_raygen_name(
      textured=eff.any_rgb and (eff.textures or eff.vertex_colors), coated=eff.any_rgb and (eff.clearcoat or eff.coat_layer)
    )
    programs += [FastPrograms(raygen), FastPrograms(HIT_PROGRAMS)]
    if eff.transparency:
      programs.append(FastPrograms(FAST_ALPHA_TAIL))
  else:
    programs += [RichPrograms(name) for name in pixel_raygens(ctx)]
    programs.append(RichPrograms(HIT_PROGRAMS))
  return programs


@final
class OptixRenderer:
  """Acceleration structures and Wavefront thin-trace renderer of a `Renderer`.

  Attributes:
    key: the build's spec (`spec_key`).
    scene: the acceleration structures (`accel.OptixScene`, None after `close`).
    wavefront: the `WavefrontRenderer` backed by `OptixThinTracer` (None after `close`).
    rendered: a frame was rendered with this build.
    fresh: the structures hold the current frame (written and built once per frame).
    closed: released (`close`); graphs captured with it raise.
  """

  def __init__(self, ctx: FrameContext) -> None:
    """Builds the acceleration structures and sets up the thin-trace `WavefrontRenderer`."""
    self.key = spec_key(ctx)
    self.device = ctx.scene.device
    caps = device_caps(self.device)
    if caps.kind == "cuda" and not caps.capturing():
      # The programs' PTX compiles while the acceleration structures below are built.
      for source in _frame_programs(ctx):
        ptx.start(source)
    scene = ctx.scene
    alpha_varies = bool((set(scene.binding.slots(None)) | ctx.per_world_fields) & {"instance.color", "material.base_color"})
    scene_obj = accel.OptixScene(
      scene,
      ctx.nworld,
      ctx.layout,
      device=self.device,
      mesh_used=ctx.tables.mesh_used,
      mesh_frame=None if scene.meshes.frames is None else scene.meshes.frames.astype(np.float32),
      alpha_cutout=True,
      translucent_shadows=True,
      cut_all=self.key.cut_all,
      opacity_micromaps=self.key.micromaps,
      alpha_varies=alpha_varies,
    )
    self.scene: accel.OptixScene | None = scene_obj
    self.rendered = self.fresh = self.closed = False
    self._unbuilt = False
    self._apart: tuple[Same, Same] | None = None
    self.wavefront: WavefrontRenderer | None = self._new_wavefront(scene_obj)
    self._geometry: WavefrontRenderer | None = None  # the pixel-centre geometry's, made when first traced

  def _new_wavefront(self, scene: accel.OptixScene) -> WavefrontRenderer:
    """A tracer of `scene` with launch parameters and work buffers of its own."""
    me = weakref.proxy(self)  # the tracer is this renderer's: a strong reference back would be a cycle
    tracer = OptixThinTracer(scene, self.device, cut_fn=lambda pipeline, make_launch: me._cut_thin(pipeline, make_launch))
    return WavefrontRenderer(self.device, tracer, scene=scene)

  def _open_scene(self) -> accel.OptixScene:
    """The acceleration structures (raises after `close`)."""
    if self.scene is None:
      raise RuntimeError("the OptiX renderer was closed")
    return self.scene

  def _open_wavefront(self) -> WavefrontRenderer:
    """The wavefront renderer (raises after `close`)."""
    if self.wavefront is None:
      raise RuntimeError("the OptiX renderer was closed")
    return self.wavefront

  def _cut_thin(self, pipeline: ThinPipelineLike, make_launch: Callable[[], Callable[[wp.Stream], None]]) -> None:
    """Cuts a CUDA graph capture around the OptiX launch of `pipeline` that `make_launch` makes."""
    segments = graph.recording(wp.get_stream(self.device))
    if segments is None:
      raise RuntimeError("an OptiX launch is captured only inside Renderer.capture (OptixBackend.prepare)")
    sc0 = self._open_scene()
    handle = sc0.worlds.handle
    shared_handle = sc0.shared.handle
    build, self._unbuilt = self._unbuilt, False
    apart = build and self._apart is not None

    def make_work() -> Callable[[wp.Stream], None]:
      launch = make_launch()

      def work(stream: wp.Stream) -> None:
        sc = self._open_scene()
        if apart:
          sc.rebuild_apart(stream)
        elif build:
          sc.build(stream)
        if build and (sc.worlds.handle != handle or sc.shared.handle != shared_handle):
          raise RuntimeError("the OptiX IAS handle changed after the graph was captured")
        launch(stream)

      return work

    def check() -> str | None:
      if self.closed or self.scene is None:
        return "the OptiX renderer of this graph was rebuilt or closed since the capture: capture again"
      if pipeline.destroyed:
        return "the OptiX thin pipeline of this graph was released: capture again"
      if self.scene.worlds.handle != handle or self.scene.shared.handle != shared_handle:
        return "the OptiX IAS handle changed after the graph was captured"
      return None

    segments.cut(make_work, check=check)

  def begin_frame(self) -> None:
    """A new frame: its first `refresh` writes and builds the structures."""
    self.fresh = False
    self._apart = None

  def refresh(self, ctx: FrameContext, frame: Frame) -> None:
    """Writes and builds the structures for this frame, once (the build is left to the frame's
    first cut in a capture, `_cut_thin`)."""
    if self.fresh:
      return
    sc = self._open_scene()
    sc.rebuild_every = ctx.settings.performance.rebuild_every
    sc.write(frame, visibility=ctx.features.visibility, poses_unchanged=ctx.static_poses)
    self._apart = None
    capturing = device_caps(self.device).capturing()
    self._unbuilt = capturing and sc.needs_build
    if not capturing:
      sc.build(wp.get_stream(self.device))
    self.fresh = True

  def _bake_structures(self, ctx: FrameContext, frame: Frame, colors: wp.array[wp.vec4, [int, int]]) -> None:
    """Writes and builds the structures of `frame` with the probe geometry's instance colors
    `colors`, once per frame and colors; inside a capture the build is left to `_cut_thin`."""
    if colors is frame.instance_color:
      self.refresh(ctx, frame)
      return
    key = (Same(frame), Same(colors))
    if self._apart == key:
      return
    apart = dataclasses.replace(frame, instance_color=colors)
    sc = self._open_scene()
    sc.rebuild_every = ctx.settings.performance.rebuild_every
    if device_caps(self.device).capturing():
      sc.write(apart, visibility=ctx.features.visibility)
      self._unbuilt = True
    else:
      sc.build_apart(apart, wp.get_stream(self.device), visibility=ctx.features.visibility)
    self._apart = key
    self.fresh = False

  def grid_tracer(self, ctx: FrameContext, frame: Frame, see_through: bool) -> GridTracer | None:
    """The light grid's visibility test traced via `WavefrontRenderer` over world 0 of `frame`."""
    if device_caps(self.device).capturing():
      return None

    def _prepare() -> None:
      if see_through:
        self._open_scene().build_apart(frame, wp.get_stream(self.device), visibility=ctx.features.visibility)
        self.fresh, self._apart = False, None
      else:
        self.refresh(ctx, frame)

    return self._open_wavefront().grid_tracer(ctx, frame, prepare=_prepare)

  def gi_tracer(self, ctx: FrameContext, frame: Frame) -> GiRays:
    """The GI bake's rays traced via `WavefrontRenderer` over `_bake_structures`."""
    return self._open_wavefront().gi_tracer(
      ctx, frame, prepare_structures=lambda src, cols: self._bake_structures(ctx, src, cols)
    )

  def render(self, ctx: FrameContext, frame: Frame, seed: wp.array[wp.int32, [1]]) -> None:
    """Updates the acceleration structures and traces a frame."""
    self.refresh(ctx, frame)
    self.rendered = True
    self._open_wavefront().render(ctx, frame, seed)

  def render_geometry(self, ctx: FrameContext, frame: Frame, seed: wp.array[wp.int32, [1]]) -> None:
    """Traces the frame's structures again for the geometry outputs of `ctx`. Its tracer is not the
    image's: both keep their launch parameters from frame to frame."""
    self.refresh(ctx, frame)
    if self._geometry is None:
      self._geometry = self._new_wavefront(self._open_scene())
    self._geometry.render(ctx, frame, seed)

  def close(self) -> None:
    """Releases the OptiX acceleration structures and Wavefront renderer (waits for the device)."""
    if self.closed:
      return
    self.closed = True
    wp.synchronize_device(self.device)
    if self.wavefront is not None:
      self.wavefront.close()
      self.wavefront = None
    if self._geometry is not None:
      self._geometry.close()
      self._geometry = None
    if self.scene is not None:
      close_scene = getattr(self.scene, "close", None)
      if callable(close_scene):
        close_scene()
      self.scene = None
