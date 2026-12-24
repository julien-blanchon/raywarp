"""`Display`: the stages that turn a renderer's linear image into its color outputs.

In frame order: contact AO, TAA, automatic exposure, bloom, grading and the display
transform (`core/post/display/deferred.py` launches them, fused where it can), then the sensor
effects and the 3D LUT. Each stage exists only while the settings use it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, final

import warp as wp

from raywarp.core.pipeline.worlds.tables import PerWorldTables
from raywarp.core.post.aa.taa import Taa
from raywarp.core.post.display import deferred
from raywarp.core.post.grading import transform
from raywarp.core.post.grading.lut import Lut3DPass
from raywarp.core.post.sensor import effects
from raywarp.core.shade.ao import contact
from raywarp.core.trace import frame_structs

if TYPE_CHECKING:
  from collections.abc import Callable

  from raywarp.core.kernels.abi.structs import OutputArrays
  from raywarp.core.outputs.render_outputs import Buffers
  from raywarp.core.pipeline.cameras import CameraRig
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene
  from raywarp.core.pipeline.stages.upscale import Upscale
  from raywarp.core.pipeline.worlds.sharing import Layout
  from raywarp.core.post.exposure.auto import AutoExposure
  from raywarp.core.trace.context import FrameContext, RendererTables
  from raywarp.settings import RenderSettings
  from raywarp.settings.imaging import Grading


@final
class Display:
  """The display stages of one renderer.

  Attributes:
    imaging: the deferred display and its exposure state; None while the trace writes the display
      color itself.
    taa: the temporal anti-aliasing, from the traced images to the outputs' size.
    proxies: the moving instances as the contact AO sees them.
    sensor: the camera sensor's effects.
    lut: the 3D LUT (`Lut3DPass.enabled`).
  """

  def __init__(
    self,
    scene: GpuScene,
    layout: Layout,
    rig: CameraRig,
    per_world: PerWorldTables,
    tables: RendererTables,
    settings: RenderSettings,
    *,
    declared: frozenset[str],
  ) -> None:
    """No stage yet (`configure`); `declared`: the per-world fields."""
    self.imaging: deferred.Imaging | None = None
    self.taa: Taa | None = None
    self.proxies: contact.ProxySet | None = None
    self.ambient: wp.array[wp.float16, [int, int]] | None = None  # while anything moves
    self.sensor: effects.Sensor | None = None
    self._scene, self._layout, self._rig = scene, layout, rig
    self._per_world, self._tables = per_world, tables
    self._nworld = per_world.nworld
    self._settings = settings
    self._declared = declared
    self._declares_look = not declared.isdisjoint(transform.LOOK_FIELDS)
    self._declares_grading = any(name.startswith("grading.") for name in declared)
    self._declares_sensor = not declared.isdisjoint(effects.PER_WORLD_FIELDS)
    self._proxies_sizes: list[tuple[int, int]] = []
    self._handoff: deferred.DeferredHandoff | None = None
    self._lut_done = False  # an earlier stage of the frame applied the LUT
    grading = settings.grading
    self.lut = Lut3DPass(
      rig.device, self._nworld, rig.sizes, strength=grading.lut_strength, input_space=grading.lut_input_space
    )
    self._lut_settings: Grading | None = None  # the grading `lut` follows (`set_lut` may differ)

  @property
  def auto(self) -> AutoExposure | None:
    """The automatic exposure, while it is on."""
    return self.imaging.auto if self.imaging is not None else None

  @property
  def only_meters(self) -> bool:
    """Whether the automatic exposure is the only reason for a stage here."""
    sensor = self.sensor is not None and self.sensor.color_on
    return not (self._settings.deferred_without_auto() or self._declares_look or sensor or self.lut.enabled)

  # Settings --------------------------------------------------------------------------------------

  def configure(self, settings: RenderSettings, *, decals: bool, trace_sizes: list[tuple[int, int]]) -> None:
    """Makes the stages `settings` use and drops the others; `decals`: the renderer shows decals;
    `trace_sizes`: the traced images' sizes.

    Raises:
      ValueError: for sensor effects the cameras or the outputs cannot have.
    """
    self.write_settings(settings)
    out = settings.outputs
    shows = out.rgb is not None or out.luminance is not None
    log_lut = self.lut.enabled and self.lut.input_space == "log_hdr"
    deferred_on = settings.deferred_display() or (shows and (self._declares_look or decals or log_lut))
    self._configure_sensor(settings, deferred_on=deferred_on, shows=shows)
    if not settings.taa_enabled():
      self.taa = None
    elif self.taa is None or self.taa.traced_sizes != trace_sizes:
      self.taa = Taa(self._rig.device, self._nworld, trace_sizes, self._rig.sizes)
    if not deferred_on:
      self.imaging = self.proxies = self.ambient = self._handoff = None
      return
    if self.imaging is None or self.imaging.traced_sizes != trace_sizes:
      self.imaging = deferred.Imaging(self._rig.device, self._nworld, trace_sizes, self._rig.sizes)
    self.imaging.configure(settings, need_exposed=self.sensor is not None and self.sensor.pixel_color_on)
    if settings.contact_ao() <= 0.0:
      self.proxies = self.ambient = None
    elif self.proxies is None or self._proxies_sizes != trace_sizes:
      self.proxies = contact.ProxySet(self._scene, self._layout, self._nworld, trace_sizes)
      self._proxies_sizes = list(trace_sizes)
      pixels = sum(w * h for w, h in trace_sizes)
      device = self._rig.device
      self.ambient = wp.zeros((self._nworld, pixels), dtype=wp.float16, device=device) if self.proxies.count else None
      if self.proxies.raw_count > contact.MAX_PROXIES:
        kind = f"gpu.contact_ao(under the {contact.MAX_PROXIES} largest moving shapes of a view)"
        self._scene.report.approx(kind, f"{self.proxies.raw_count} moving shapes")

  def write_settings(self, settings: RenderSettings) -> bool:
    """Takes settings that need the same stages and buffers: writes the values the kernels read
    from GPU memory. Whether an array was replaced (a LUT of another size): captured graphs read
    the old one."""
    self._settings = settings
    if self.imaging is not None:
      self.imaging.settings = settings
    for name, value in {**transform.defaults(settings), **effects.defaults(settings)}.items():
      self._per_world.defaults[name].assign([value])
    self._tables.grading.configure(settings, per_world=self._declares_look)
    return self._follow_lut(settings.grading)

  def _follow_lut(self, grading: Grading) -> bool:
    """Applies the LUT settings that changed; a LUT given by `Renderer.set_lut` stays otherwise.
    Whether the LUT's arrays were replaced."""
    before = self._lut_settings
    if grading.lut != (before.lut if before is not None else None):
      try:
        replaced = self.lut.set(grading.lut, strength=grading.lut_strength, input_space=grading.lut_input_space)
      except (OSError, ValueError) as e:
        raise type(e)(f"grading.lut={grading.lut!r} (a built-in look or a .cube file): {e}") from e
      self._lut_settings = grading
      return replaced
    self._lut_settings = grading
    if before is not None:
      if grading.lut_strength != before.lut_strength:
        self.lut.set_strength(grading.lut_strength)
      if grading.lut_input_space != before.lut_input_space:
        self.lut.set_input_space(grading.lut_input_space)
    return False

  def _configure_sensor(self, settings: RenderSettings, *, deferred_on: bool, shows: bool) -> None:
    """The sensor's pass, while an effect is on or declared per world."""
    rig = self._rig
    distorted = rig.distortion or "camera.distortion" in self._declared
    pinhole = rig.rays is None and not distorted and all(c.projection == "perspective" for c in rig.specs)
    effects.check_cameras(settings, perspective=pinhole)
    if self._declares_sensor and not shows:
      raise ValueError("per-world sensor fields act on the color: request outputs.rgb or outputs.luminance")
    if not (settings.sensor.color() or self._declares_sensor or settings.sensor.depth != "off"):
      self.sensor = None
      return
    self.sensor = self.sensor or effects.Sensor(rig.device, self._nworld, rig.sizes)
    self.sensor.configure(
      settings,
      per_world=self._declares_sensor,
      noise_per_world="sensor.noise" in self._declared,
      deferred_on=deferred_on,
    )

  def reset(self, worlds: wp.array[bool, [int]] | None) -> None:
    """Restarts the masked worlds' (None: all) TAA history, metered exposure and sensor noise
    sequence (device work only)."""
    if self.taa is not None:
      self.taa.reset(worlds)
    if self.imaging is not None:
      self.imaging.reset(worlds)
    if self.sensor is not None:
      self.sensor.reset(worlds)

  # Frame -----------------------------------------------------------------------------------------

  def skip_deferred(self) -> None:
    """The frame's trace wrote the display color: only the sensor effects and the LUT follow."""
    self._handoff = None
    self._lut_done = False

  def run_deferred(
    self,
    ctx: FrameContext,
    frame: Frame,
    upscale: Upscale | None,
    *,
    meter: bool,
    references: Callable[[FrameContext], wp.array[wp.vec3, [int]]],
  ) -> None:
    """Writes the display color from the traced linear image of the frame (`ctx`: at the outputs'
    resolution; `upscale`: the smaller traced images); `meter`: with the automatic exposure's
    metering; `references`: `TraceBackend.world_references`."""
    imaging = self.imaging
    if imaging is None:
      self.skip_deferred()
      return
    settings = self._settings
    pixels = self.sensor is not None and self.sensor.pixel_color_on  # the sensor displays the color
    sensor_lut = pixels and self.lut.enabled and self.lut.input_space == "log_hdr"
    self._lut_done = self.lut.enabled and not pixels
    images, rig = (ctx.buffers, self._rig) if upscale is None else (upscale.buffers, upscale.rig)
    out = ctx.buffers.struct(ctx.output_tables())
    traced = images.struct(ctx.output_tables())
    ao = self._contact_ao(ctx, frame, rig, references)
    fused = None
    if (
      deferred.can_fuse_taa(settings, sensor_pixel_on=pixels, per_world_aberration="sensor.aberration" in self._declared)
      and self.taa is not None
      and ctx.history is not None
    ):
      fused = deferred.FusedTaa(self.taa, ctx.history.struct, traced, self._rig.lens)

    def antialiased() -> deferred.Source:
      """Runs the TAA; the source of its image."""
      return self._antialiased(imaging, ctx, frame, traced, rig)

    separate = self.taa is not None and fused is None
    self._handoff = imaging.run(
      self._source(imaging, ctx, images, rig, frame),
      frame_structs.environment(ctx, frame),
      out,
      ao,
      traced=traced,
      jitter=ctx.history.struct.jitter if separate and ctx.history is not None else None,
      intrinsics=frame.camera_intrinsics,
      pre_display=antialiased if separate else None,
      fused_taa=fused,
      lut=self.lut if self._lut_done else None,
      handoff_lut=self.lut if sensor_lut else None,
      force_graded=self._declares_grading,
      skip_auto=not meter,
    )

  def _source(
    self, imaging: deferred.Imaging, ctx: FrameContext, buffers: Buffers, rig: CameraRig, frame: Frame
  ) -> deferred.Source:
    """The linear image of `buffers`, of cameras `rig`."""
    return deferred.source(
      kind=deferred.source_kind(buffers.layout),
      flat=buffers.flat,
      exposure=frame.exposure,
      lens_table=rig.lens,
      worlds=ctx.tables.launch_worlds,
      world_skip=ctx.tables.world_skip,
      placeholders=imaging.placeholders,
    )

  def _antialiased(
    self,
    imaging: deferred.Imaging,
    ctx: FrameContext,
    frame: Frame,
    traced: OutputArrays,
    rig: CameraRig,
  ) -> deferred.Source:
    """The TAA over the linear image of `traced`, of cameras `rig`; the source of its image."""
    if self.taa is None or ctx.history is None:
      raise RuntimeError("TAA needs the temporal history")
    self.taa.run(
      traced,
      ctx.history.struct,
      frame.exposure,
      rig.lens,
      self._rig.lens,
      auto_scale=imaging.auto.scale if imaging.auto is not None else None,
      worlds=ctx.tables.launch_worlds,
    )
    return deferred.source(
      kind=deferred.exposure_source.HDR_TAA_SQRT16,
      exposure=frame.exposure,
      lens_table=self._rig.lens,
      worlds=ctx.tables.launch_worlds,
      world_skip=ctx.tables.world_skip,
      placeholders=imaging.placeholders,
      taa_history=self.taa.history,
      taa_frame=ctx.history.struct.frame,
    )

  def _contact_ao(
    self,
    ctx: FrameContext,
    frame: Frame,
    rig: CameraRig,
    references: Callable[[FrameContext], wp.array[wp.vec3, [int]]],
  ) -> tuple[float, contact.Proxies] | None:
    """The contact AO's strength and the frame's proxies in each camera's view (None: off, or
    nothing moves). `rig`: the cameras of the traced images."""
    if self.proxies is None or not self.proxies.count:
      return None
    proxies = self.proxies.gather(frame, rig.lens, ctx.camera_model, self._rig.pos, self._rig.rot, references(ctx))
    return float(self._settings.contact_ao()), proxies

  def write_hdr(self, ctx: FrameContext) -> None:
    """Fills a requested "hdr" output with TAA's average (`ctx`: at the outputs' resolution). Until
    then its memory holds the traced image, which nothing reads after this."""
    if self.taa is None or ctx.history is None or self._settings.outputs.hdr is None:
      return
    out = ctx.buffers.struct(ctx.output_tables())
    self.taa.write_hdr(out, ctx.buffers.flat["hdr"], ctx.history.struct, self._rig.lens, ctx.tables.launch_worlds)

  def run_sensor(self, ctx: FrameContext, frame: Frame, seed: wp.array[wp.int32, [1]]) -> None:
    """The sensor effects and the LUT over the outputs (`ctx`: at their resolution)."""
    out = ctx.buffers.struct(ctx.output_tables())
    if self.sensor is not None:
      self.sensor.run(
        out,
        ctx.camera_struct(frame),
        seed=seed,
        motion=ctx.buffers.motion,
        world={name: self._per_world.renderer_field(name) for name in effects.PER_WORLD_FIELDS},
        skip=ctx.tables.world_skip,
        handoff=self._handoff,
        exposure=frame.exposure,
      )
      self._lut_done = self._lut_done or self.sensor.lut_fused
    requested = self._settings.outputs
    if self.lut.enabled and not self._lut_done and (requested.rgb is not None or requested.luminance is not None):
      self.lut.run(out, self._rig.lens, ctx.tables.launch_worlds)
