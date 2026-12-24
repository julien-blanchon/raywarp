"""`Renderer`: the public entry point that renders nworld worlds x ncam cameras of a GpuScene.

`render(sim)` resolves the scene's slots for the call (binding + per-world overrides), poses the
cameras, refits the scene BVH (or the OptiX structures) and launches the render kernels specialised
on the resolved `Features` (process-global kernel cache). It never synchronises the host. Its
parts: `cameras.CameraRig`, `tables.PerWorldTables`, `baked.Baked` (light grid, GI, sky),
`validator.Validator` (the per-frame checks), `graph` (CUDA graphs) and the trace backend
(`trace_backend.TraceBackend`), which reads the renderer's state as a `context.FrameContext`.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Final, Self

import numpy as np
import warp as wp

from raywarp._base import arguments
from raywarp._base.identity import Same
from raywarp._base.types import CameraSlot
from raywarp.core.build.variants.resolve import RenderCaps, resolve_features
from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.outputs import first_image
from raywarp.core.outputs.render_outputs import Buffers, RenderOutputs, shadow_light
from raywarp.core.pipeline import bake_keys, feature_costs, graph, profiler
from raywarp.core.pipeline import warm as warming
from raywarp.core.pipeline.baked import Baked
from raywarp.core.pipeline.cameras import CameraRig, camera_specs
from raywarp.core.pipeline.controls import RendererControls
from raywarp.core.pipeline.debug import RendererDebug
from raywarp.core.pipeline.frame import ATTRIBUTES, FIELDS, Frame, fields_changing
from raywarp.core.pipeline.gpu_scene.binding import Slots
from raywarp.core.pipeline.gpu_scene.gpu_scene import CameraSpec, GpuScene, shadow_casters
from raywarp.core.pipeline.platform import tuning
from raywarp.core.pipeline.platform.device import device_caps, host_copy
from raywarp.core.pipeline.stages.decals import DecalInput, Decals, check_decal_outputs, decal_table
from raywarp.core.pipeline.stages.display import Display
from raywarp.core.pipeline.stages.exposure_hold import ExposureHold, LeftOut
from raywarp.core.pipeline.stages.geometry import PixelCentres, geometry_settings
from raywarp.core.pipeline.stages.upscale import Upscale
from raywarp.core.pipeline.warmup import CompileStatus
from raywarp.core.pipeline.worlds import sharing
from raywarp.core.pipeline.worlds.active import ActiveWorlds
from raywarp.core.pipeline.worlds.selection import Worlds, WorldSelection
from raywarp.core.pipeline.worlds.tables import PerWorldTables, renderer_defaults
from raywarp.core.pipeline.worlds.watch import Watch, watched
from raywarp.core.post.grading import color, transform
from raywarp.core.post.grading import lut as lut_lib
from raywarp.core.post.temporal import history as history_lib
from raywarp.core.shade import gi as gi_lib
from raywarp.core.shade.lights.linking import leaving_out
from raywarp.core.trace import backend as trace_backend
from raywarp.core.trace import queries
from raywarp.core.trace.context import FrameContext, RendererTables, SoftwareScene
from raywarp.core.trace.software_backend import SoftwareBackend
from raywarp.scene.model.scene import Scene
from raywarp.settings import FloatOutput, NormalOutput, Outputs, RenderSettings
from raywarp.settings.fields import exposure_from_ev100
from raywarp.settings.outputs import internal_sqrt_hdr

if TYPE_CHECKING:
  import concurrent.futures
  from pathlib import Path

  from raywarp._base.dims import AnyDeviceArray
  from raywarp.core.trace.backend import TraceBackend
  from raywarp.core.trace.optix.wavefront import WavefrontRenderer

# Display-relative colours kept per renderer (`_display_linear`: background and fog colours by
# tone mapper): a dataset generator cycling a few dozen keeps every one; 12 B each.
DISPLAY_COLORS: Final = 256


class Renderer[S](RendererControls[S]):
  """Renders nworld worlds x ncam cameras of a GpuScene.

  Args:
    scene: the GpuScene (shared by any number of renderers).
    nworld: number of worlds.
    cameras: CameraSpecs or scene camera names / indices (one of them: that camera alone); None
      renders every scene camera.
    resolution: (width, height) of the cameras in pixels (a `CameraSpec.resolution` overrides it).
    settings: RenderSettings (None: the defaults, `RenderSettings()`).
    output_arrays: caller arrays the kernels write instead of allocated buffers (`bind_outputs`).
    per_world: what is randomised per world (`sharing.PerWorld`): geometry fields make the matched
      instances per world (the rest of the static scenery is shared by every world, stored and
      traced once), appearance fields get per-world tables (`per_world[field]`). Only declared
      fields can be written per world, and the declaration (not the writes) decides what is
      compiled in (`resolve.resolve_features`).

  Attributes:
    outputs: the requested outputs, dense (nworld, ncam, H, W) arrays written by every render.
    camera_pose: (nworld, ncam) transforms of the free cameras (mount None), written in place.
    cameras: the CameraSpecs, one per camera.
    layout: which instances are shared and where poses live (`sharing.Layout`).
    per_world_fields: the per-world appearance fields declared (qualified names).
    features: what the settings resolve to (`resolve.Resolution.effective`; the kernels compile
      their tier's build, `context().features`).

  A context manager: `with Renderer(...) as r:` closes it on exit (`close`). One thread at a time:
  a Renderer is not thread-safe (its own background compiles are). Several Renderers on several
  threads are: each is built, rendered and closed on any thread, beside the others and the
  caller's own Warp work. Its device work goes to the device's current stream (Warp's), which
  raywarp never changes (no `wp.ScopedStream`, no `array.numpy()`: `device.host_copy`), and a
  Warp module loads on one thread at a time (`module_lock`).
  """

  def __init__(  # noqa: PLR0913, PLR0915  # keyword-only: the public constructor
    self,
    scene: GpuScene[S],
    *,
    nworld: int,
    cameras: Sequence[CameraSpec | str | int] | CameraSpec | str | int | None = None,
    resolution: tuple[int, int],
    settings: RenderSettings | None = None,
    output_arrays: Mapping[str, AnyDeviceArray] | None = None,
    per_world: sharing.PerWorld | None = None,
  ) -> None:
    """Builds the renderer's tables, resolves its Features once and starts compiling its kernels.

    Raises:
      ValueError: for nworld or a resolution that is not an integer >= 1 (a bool, a float), a
        deformable material outside the scene's, invalid cameras, settings whose groups do not fit
        together (`RenderSettings.check`) or settings the scene or device cannot render
        (`resolve.resolve_features`).
      TypeError: for a scene that is not a GpuScene (a host `Scene`: `rw.upload` it first),
        settings that are not a RenderSettings or per_world not a PerWorld.
    """
    if not isinstance(scene, GpuScene):
      hint = ": upload it first (rw.upload(scene))" if isinstance(scene, Scene) else ""
      raise TypeError(f"scene must be a GpuScene, got {type(scene).__name__}{hint}")
    nworld = arguments.check_int("nworld", nworld, low=1)
    width, height = arguments.check_resolution("resolution", resolution)
    if settings is not None and not isinstance(settings, RenderSettings):
      raise TypeError(
        f"settings must be a RenderSettings, got {type(settings).__name__} (a preset: rw.RenderSettings().replace(rw.FAST))"
      )
    if per_world is not None and not isinstance(per_world, sharing.PerWorld):
      raise TypeError(f"per_world must be a PerWorld, got {type(per_world).__name__}")
    self.scene = scene
    self.device = wp.get_device(scene.device)
    self.nworld = nworld
    self.width, self.height = width, height
    self.settings = settings if settings is not None else RenderSettings()
    self.per_world_fields = frozenset(per_world.fields()) if per_world is not None else frozenset()
    self.settings.check(self.per_world_fields)
    self._declares_look = not self.per_world_fields.isdisjoint(transform.LOOK_FIELDS)
    self._has_per_world_gi = any(gi_lib.gi_slot(name) for name in self.per_world_fields)
    self._dynamic_lights = per_world.light_ids(scene.source_lights) if per_world is not None else ()
    self._per_world_decl = per_world
    self._backend: TraceBackend = SoftwareBackend()
    self._closed = False
    self._stage: Callable[[profiler.Stage], None] = profiler.no_stage  # `profile` swaps in a timer
    self._first_image_checked = False  # `first_image.check` ran (the first render outside a capture)
    self._baked = Baked()
    self._history: history_lib.History | None = None
    self._centres: PixelCentres | None = None  # the geometry outputs beside a TAA image
    self._hold = ExposureHold()
    self._free_camera_moved = True  # a free camera pose may differ from the last frame's
    self._upscale: Upscale | None = None
    self._cut_dist = _cut_distance(scene)
    self._selection = WorldSelection(nworld, self.device)
    self._frame_static_poses = False
    self._inputs: list[dict[str, AnyDeviceArray]] = []  # the last frames' distinct `_graph_arrays`, last used last
    # `render`'s CUDA graphs (none on a device without graph capture: every frame eager).
    self._graphs: graph.FrameGraphs[S] | None = graph.FrameGraphs() if device_caps(self.device).graphs else None
    self.cameras = camera_specs(scene, cameras)
    self.ncam = len(self.cameras)
    self._has_free_cameras = any(c.mount is None for c in self.cameras)
    self._setup(output_arrays, per_world)
    rig = self._rig
    # `_configure`'s host-read results kept across `update_settings` (no read, no allocation when
    # what they depend on is unchanged): the potential shadow casters, the display-relative
    # colours by (sRGB, tone mapper), the shadow transmittance's mode.
    self._casters: np.ndarray[[int], np.dtype[np.bool_]] | None = None
    self._display_colors: dict[tuple[tuple[float, float, float], int], wp.vec3] = {}
    self._transmit_mode: str | None = None
    self._caps = RenderCaps(
      scene=scene,
      layout=self.layout,
      ncam=self.ncam,
      bundle=rig.rays is not None,
      distortion=rig.distortion,
      nworld=self.nworld,
      npix=rig.nray,
    )
    alpha_decl = per_world is not None and per_world.alpha
    accel_fields = fields_changing("shape") | (fields_changing("opacity") if alpha_decl else frozenset())
    poses = self._per_world.poses
    self._static_scene_poses = (
      (poses is None or poses.pos.shape[1] == 0)
      and not (self.per_world_fields & accel_fields)
      and not any(self.layout.groups[g].any() for g in ("pose", "size", "mesh", "visible"))
      and not self.scene.binding.slots(None)
    )
    light_fields = {name for name in fields_changing("lights") if FIELDS[name].columns == "light"}
    sun_fields = fields_changing("lights") - light_fields  # the environment's suns are packed lights too
    self._per_world_lights_or_env = bool(self.per_world_fields & light_fields) or (
      self._tables.light_pack.has_suns and bool(self.per_world_fields & sun_fields)
    )
    # Light attribute of the frame -> the arrays nobody writes it can hold (`_lights_are_static`).
    self._static_lights: dict[str, frozenset[Same]] = {
      ATTRIBUTES[name]: frozenset(
        Same(a)
        for a in (
          scene.tables.get(name),
          self._per_world.placeholders.get(name),
          self._per_world.panels_off if name == "light.active" else None,
        )
        if a is not None
      )
      for name in light_fields
    }
    try:
      self._configure()
      self._declare_per_world()
      self._start_compiles()
    except BaseException as error:
      # Nothing else can release what was made (a backend's compiles): no Renderer
      # is returned, and the garbage collector releases no native OptiX object.
      try:
        self.close()
      except Exception as cleanup:  # noqa: BLE001  # the construction's error is the one raised
        error.add_note(f"releasing the partly built renderer failed too: {cleanup!r}")
      raise

  def _declare_per_world(self) -> None:
    """The declared per-world tables (their first values need the resolved ambient source) and
    the validation of their ranges, the camera rays and poses."""
    geometry = [f"instance.{g}" for g in ("size", "mesh") if self.layout.groups[g].any()]
    self._rig.check_declared(self.per_world_fields)
    lit = self.settings.lighting.emissive_lights
    # With the glass on: the tables outlive `transparency.enabled` (`write_colors` applies it).
    scene_slots = self._per_world.scene_slots(self.scene, None, emissive_lights=lit, glass=True)
    for field in sorted(self.per_world_fields) + geometry:
      self._per_world.declare(field, scene_slots=scene_slots, env_lit=self.features.env_lit)
    self._per_world.declare_live(scene_slots)
    self._per_world.keep_starts()
    self._warn_unshadowed_lights()
    self._watch.validator.ranges = self._per_world.ranges()
    if self._rig.rays is not None:
      self._watch.validator.invalid_rays = self._rig.invalid_rays
    self._watch.validator.camera_poses = (self._rig.pos, self._rig.rot)
    self._watch.validator.prepare()

  def _warn_unshadowed_lights(self) -> None:
    """Warns when per-world light places or shapes switch the light grid of the scene off
    (`Baked.grid_for`) and it has more lights than are shaded exactly: the others then shine through
    walls."""
    reach = sorted(self.per_world_fields & fields_changing("light_reach"))
    if not reach or self._dynamic_lights or not (self.features.culling and self.features.light_cap):
      return
    warnings.warn(
      f"per-world {', '.join(reach)} switches the light grid off: of the {self.scene.nlight} lights, those beyond the "
      f"{self.features.light_cap} strongest at a point (lighting.max_exact) light it through walls. "
      "PerWorld(dynamic_lights=[ids of the lights that change]) keeps the grid; those lights then give no indirect light",
      RuntimeWarning,
      stacklevel=4,
    )

  @staticmethod
  def warm(  # noqa: PLR0913  # the constructor's keyword-only arguments
    scene: GpuScene[S],
    *,
    nworld: int,
    cameras: Sequence[CameraSpec | str | int] | None = None,
    resolution: tuple[int, int],
    settings: RenderSettings | None = None,
    per_world: sharing.PerWorld | None = None,
    sim: S | None = None,
  ) -> concurrent.futures.Future[warming.Warmed]:
    """Prepares the renderer `Renderer(scene, ...)` of the same arguments ahead, in the
    background: its Warp and OptiX modules (compiled, created and loaded), its bakes and
    structures, one frame of `sim` (the state the run's first frame renders; None: a host
    scene). Everything lands in the caches: a renderer of this configuration then starts at once,
    in this process or a later one. Returns at once (`raywarp/core/pipeline/warm.py`); many warms
    run together, an identical one still running is shared. `.result()`: the steps' seconds and the
    cache entries they added (`Warmed`); it raises what the constructor or the frame raised.
    Warms take turns on the device with each other only: start them before the run's own
    device work, or wait for them.
    """
    config = warming.Config(
      renderer=Renderer,
      nworld=nworld,
      resolution=resolution,
      cameras=cameras,
      settings=settings,
      per_world=per_world,
      sim=sim,
    )
    return warming.warm(scene, config)

  def __enter__(self) -> Self:
    """The renderer (`close` on exit)."""
    return self

  def __exit__(self, _kind: object, error: BaseException | None, _trace: object) -> None:
    """Closes the renderer (`close`); an `error` of the block stays the one that is raised."""
    try:
      self.close()
    except ValueError as invalid:
      if error is None:
        raise
      error.add_note(f"the last frame was invalid too: {invalid}")

  def _setup(self, output_arrays: Mapping[str, AnyDeviceArray] | None, per_world: sharing.PerWorld | None) -> None:
    """The device tables of the constructor: cameras, outputs, layout, pose buffers, validation."""
    scene = self.scene
    binding = scene.binding
    self._rig = CameraRig(scene, self.cameras, nworld=self.nworld, width=self.width, height=self.height)
    bound = dict(output_arrays) if output_arrays is not None else None
    distorted = "camera.distortion" in self.per_world_fields
    self._decals = Decals(self._rig, nworld=self.nworld, distorted=distorted, device=self.device)
    self._buffers = self._new_buffers(self._output_buffers(self.settings), bound)
    scene.deformables.check_materials(scene.nmaterial)
    self._names = sharing.instance_names(scene)
    binding_slots = binding.slots(None)
    self.layout = layout = sharing.decide(
      scene,
      binding,
      spec=per_world,
      slots={**scene.tables, **binding_slots},
    )
    if per_world is not None and per_world.mesh:
      scene.meshes.use_all()  # per-world meshes may show any mesh: every mesh gets its BLAS
    self._tables = RendererTables.build(scene, layout, self.nworld)  # (its `mesh_used` after use_all)
    if scene.surface_ext is not None:
      self._tables.surface_ext = scene.surface_ext
    self._active = ActiveWorlds(self.nworld, self._tables.world_skip)
    self._emission_varies = bake_keys.emission_varies(scene, self.per_world_fields)
    self._seed = wp.zeros(1, dtype=wp.int32, device=self.device)
    mesh_bvh_id = wp.zeros(max(scene.meshes.nmesh, 1), dtype=wp.uint64, device=self.device)
    self._software = SoftwareScene(bvh=None, mesh_bvh_id=mesh_bvh_id)
    defaults = renderer_defaults(scene, self._rig, ev100=self.settings.exposure.render_ev100())
    self._per_world = PerWorldTables.build(
      scene,
      nworld=self.nworld,
      layout=layout,
      names=self._names,
      declared=self.per_world_fields,
      defaults=defaults,
      mount=self._live_mounts(),
    )
    self._watch = Watch(scene, layout, self._names, watched(scene, layout, binding_slots, self.per_world_fields))
    self._display = Display(
      scene, layout, self._rig, self._per_world, self._tables, self.settings, declared=self.per_world_fields
    )

  def _trace_rig(self) -> CameraRig:
    """The cameras the trace uses: the upscaling's small ones, else the outputs'."""
    return self._upscale.rig if self._upscale is not None else self._rig

  def _trace_buffers(self) -> Buffers:
    """The buffers the trace writes: the upscaling's small ones, else the outputs'."""
    return self._upscale.buffers if self._upscale is not None else self._buffers

  def _touch_free_camera(self) -> None:
    """The free cameras may have moved: the next frame looks for a cut and meters."""
    self._free_camera_moved = True
    if self._has_free_cameras and self._hold.left_out == "metering":
      self._release_exposure()
      self._changed()

  def set_clip(
    self,
    *,
    znear: float | None = None,
    zfar: float | None = None,
    camera: CameraSlot | None = None,
  ) -> None:
    """`RendererControls.set_clip`, for the upscaling's cameras too."""
    super().set_clip(znear=znear, zfar=zfar, camera=camera)
    if self._upscale is not None:
      self._upscale.rig.set_clip(znear, zfar, camera)

  def _live_mounts(self) -> np.ndarray[[int], np.dtype[np.int32]]:
    """(ncam,) the scene camera whose live lens tables (`Binding.cameras`) each rig camera reads:
    a camera that is its scene camera as authored (by name); -1 for free cameras and for specs of
    their own (another projection, field of view or lens on a mounted pose keeps its values; ray
    bundles and mount offsets, which no authored camera has, are compared first: arrays have no
    truth value)."""
    names, authored = self.scene.camera_names, self.scene.cameras

    def live_mount(c: CameraSpec) -> int:
      """The index of `c`'s scene camera when `c` is it as authored, else -1."""
      if c.mount is None or c.rays is not None or c.local is not None or authored.get(c.mount) != c:
        return -1
      return names.index(c.mount)

    return np.array([live_mount(c) for c in self.cameras], np.int32)

  def _new_buffers(self, outputs: Outputs, arrays: Mapping[str, AnyDeviceArray] | None) -> Buffers:
    """The output buffers of `outputs` (bound to `arrays` where given; `Buffers`); sets the shadow
    light."""
    self._shadow_light = shadow_light(self.scene, outputs.shadow)
    self._rig.set_outputs(self.settings.outputs, depth_with_rgb=self.settings.depth_with_rgb())
    requested = self.settings.outputs
    return Buffers(outputs, nworld=self.nworld, sizes=self._rig.sizes, device=self.device, arrays=arrays, requested=requested)

  def _start_compiles(self) -> None:
    """Starts compiling the first frame's kernels in the background (the OptiX programs too).

    The first render waits for them; until then the caller's own work (scene setup, simulation)
    overlaps the compile.
    """
    self._backend.prepare(self.context(), wait=False)

  # Settings --------------------------------------------------------------------------------------

  def update_settings(self, changes: Mapping[str, object] | None = None, /, **groups: object) -> None:
    """Changes any settings, with the arguments of `RenderSettings.replace`: a dict of "group.field"
    values (`update_settings({"shadows.samples": 2})`, a preset: `update_settings(rw.FAST)`), whole
    groups by keyword, or both.

    Compile-time fields switch to the matching cached kernel; the baked structures rebuild on the
    next render when what they were built for changed (`bake_keys.grid_key` / `probe_key`: their
    Features and the fields whose metadata names them). Changing `outputs` reallocates the output
    buffers (a new `outputs` object); `exposure.mode` / `exposure.ev100` reset the default exposure
    (not a per-world override). Captured graphs become stale (a call that changes nothing does
    nothing). No device read but for a background / fog colour or tone mapper not seen before (one
    solve each, kept): the potential shadow casters are counted again only when
    `lighting.emissive_lights` changes (the validation catches a new one). A change that fails to
    configure (e.g. a feature the scene cannot render) raises and leaves the renderer on its
    previous settings. A field the kernels read from GPU memory (`FieldInfo.in_memory`: exposure,
    grading, fog, lens, sensor response) is only written there and keeps captured graphs, unless
    its value turns a stage on or off.

    Raises:
      ValueError: for an unknown or invalid setting, groups that do not fit together
        (`RenderSettings.check`), or a setting the scene or device cannot render.
      TypeError: for a group that is not an instance of its class.
      RuntimeError: after `close`.
    """
    self._check_open("update_settings")
    old, buffers = self.settings, self._buffers
    new = old.replace(changes, **groups)
    if new == old:
      return  # nothing changed: no reconfiguration (captured graphs stay valid)
    new.check(self.per_world_fields)
    if new.lighting.emissive_lights != old.lighting.emissive_lights:
      self._casters = None  # the scene's light slots change (its emissive lights): counted again
    try:
      if old.differs_in_memory_only(new):
        self._write_settings(new)
      else:
        self._apply_settings(old, new)
    except Exception:
      # Back to the settings that configured (and their buffers): no half-applied state.
      self._apply_settings(new, old, buffers=buffers)
      raise

  def _write_settings(self, settings: RenderSettings) -> None:
    """Takes settings that differ from the current ones in GPU memory only."""
    self.settings = settings
    self._write_defaults()
    self._set_lens_optics()
    if self._display.write_settings(settings):
      self._changed()

  def _apply_settings(self, old: RenderSettings, new: RenderSettings, *, buffers: Buffers | None = None) -> None:
    """Switches from settings `old` to `new`: their output buffers (`buffers` when given, else new
    ones keeping the bindings of the buffers that stay on), then every stage (`_configure`)."""
    kinds = self._output_buffers(new)
    replaced = new.outputs != old.outputs or kinds != self._output_buffers(old)
    self.settings = new
    if buffers is not None:
      self._shadow_light = shadow_light(self.scene, kinds.shadow)
      self._buffers = buffers
    elif replaced:
      self._replace_buffers(kinds)
    # Also when only the contact AO or TAA changed: depth/seg ride on RGB cameras.
    self._rig.set_outputs(new.outputs, depth_with_rgb=new.depth_with_rgb())
    self._configure()
    # Toggling GI, the environment or the glass changes the image at once: the old one must
    # not ghost.
    toggled = new.gi.enabled != old.gi.enabled or new.environment.enabled != old.environment.enabled
    if toggled or new.shows_glass != old.shows_glass:
      if self._history is not None:
        self._history.reset(None)
      self._display.reset(None)

  def _replace_buffers(self, kinds: Outputs) -> None:
    """New output buffers of `kinds`; the caller arrays bound to outputs that stay on are kept."""
    on = Buffers.bindable(self.settings.outputs)
    self._buffers = self._new_buffers(kinds, {k: a for k, a in self._buffers.bound.items() if k in on})

  def compile_status(self) -> CompileStatus:
    """What the renderer's kernels are doing: the modules still compiling in the background (the
    next render waits for them), how many its kernels need and the seconds since they started.
    A host read: no device work."""
    warm = self._backend.warm
    pending, modules, elapsed = warm.status() if warm is not None else ((), 0, 0.0)
    return CompileStatus(
      pending=pending,
      modules=modules,
      elapsed_s=elapsed,
    )

  def wait_compiles(self) -> None:
    """Waits, without device work, for what the constructor started in the background: the
    first frame's Warp modules and the OptiX modules its first frame binds (`compile_status`).
    The first `render` then starts at once; compile failures are raised by it. Another thread
    may use the device meanwhile (`raywarp.warm` waits so between its device steps)."""
    self._check_open("wait_compiles")
    self._backend.join_background()

  def update_gi(self, sim: S | None = None, *, updates: int = 1) -> None:
    """Runs `updates` GI probe updates now (periodic hysteresis), e.g. after changing the lights.

    A no-op without GI (gi.enabled). The volume is baked first if it does not exist yet. The
    probes trace `sim`'s poses: the scene structures are refit to them first, as a render does
    (it counts as a frame of `performance.rebuild_every`).

    Raises:
      ValueError: for `updates` that is not an integer >= 1, or sim's world count not nworld.
      RuntimeError: after `close`.
    """
    self._check_open("update_gi")
    updates = arguments.check_int("updates", updates, low=1)
    if not self.settings.gi.enabled:
      return
    self._check_sim(sim)
    self._backend.prepare(self.context())  # after the background compiles
    if not self.features.gi:
      return
    self._device_writes(sim)
    frame = self._frame(sim)
    self._pack_lights(frame)
    ctx = self.context()
    self._backend.refit(ctx, frame)  # the probes' rays meet the frame's poses
    baked = self._baked.generation
    self._baked.probes(ctx, frame, self._backend, force=updates)
    if self._baked.generation != baked:
      self._changed()  # a new volume: captured graphs read the old one

  def _device_writes(self, sim: S | None) -> None:
    """The device writes before a frame's slots are read: the binding's tables (`write_tables`)
    and poses, its live camera tables (`LiveCameras`), the lights its instances carry
    (`write_lights`), the per-world colors with its hiding (`write_colors`) and the derived
    per-world fields (`derived_fields.py`)."""
    self._frame_static_poses = sim is None and self._static_scene_poses
    t = self._per_world
    self.scene.binding.write_tables(sim)
    if t.poses is not None:
      self.scene.binding.write(t.poses, sim)
    if t.live_cameras is not None:
      t.live_cameras.write(self.scene.binding.cameras(sim))
    t.write_lights(self.scene, sim)
    t.write_colors(self.scene, sim, glass=self.settings.shows_glass)
    t.derived.derive(lambda: t.instance_material(self.scene, sim))

  def _display_linear(self, srgb: tuple[float, float, float]) -> wp.vec3:
    """Linear radiance x exposure that the display transform shows as the sRGB color `srgb` (one
    device solve and host read per new (color, tone mapper); kept for the renderer's life, at most
    DISPLAY_COLORS of them)."""
    key = (srgb, self._params.tone_mapper)
    found = self._display_colors.get(key)
    if found is None:
      linear = color.inverse_display_transform(
        color.srgb_to_linear(np.asarray(srgb, dtype=np.float64)), self._params.tone_mapper
      )
      if len(self._display_colors) >= DISPLAY_COLORS:
        self._display_colors.pop(next(iter(self._display_colors)))
      found = self._display_colors[key] = wp.vec3(*linear)
    return found

  def _configure(self) -> None:
    """Resolves Features and Params from the settings (`resolve_features`, host only) and
    reconfigures every stage of the frame for them."""
    self._changed()
    s = self.settings
    self._configure_upscale()
    self._tables.light_pack.invalidate()
    if self._casters is None:
      self._casters = shadow_casters(self._scene_slots(None), self.per_world_fields)
    resolve = functools.partial(
      resolve_features,
      caps=dataclasses.replace(self._caps, npix=self._trace_rig().nray),
      per_world_decl=self._per_world_decl,
      device=device_caps(self.device),
      casters=int(self._casters.sum()) + len(self.scene.environment.suns),  # the suns cast shadows
    )
    resolved = resolve(s)
    shadowed_gi = resolved.effective.gi and resolved.effective.shadows
    if shadowed_gi and leaving_out(self.scene.shadow_link_mask, self.scene.inst_shadow_link_mask):
      raise ValueError(
        "indirect light does not support shadow linking: a light of the scene leaves instances out of its shadows "
        "(USD collection:shadowLink), and the baked indirect light would have them cast it. Set gi.enabled=False, "
        "or remove the shadow links from the scene"
      )
    geometry = geometry_settings(s)
    self._centres = PixelCentres(geometry, resolve(geometry)) if geometry is not None else None
    self.features, self._params, self._build = resolved.effective, resolved.params, resolved.features
    if self._decals.active and self._build.out_word != 0:
      self._build = dataclasses.replace(self._build, out_word=self._buffers.layout.word)
    self._relight = resolved.relight
    self._camera_model = resolved.camera
    self._arm_casters(self._casters)
    self._set_lens_optics()
    self._configure_materials()
    backend = trace_backend.named(self.features.traversal)
    if type(self._backend) is not backend:
      self._backend.close()
      self._backend = backend()
    self._background = self._display_linear(s.environment.background_color)
    self._write_defaults()
    self._display.configure(s, decals=self._decals.active, trace_sizes=self._trace_rig().sizes)
    self._configure_history()
    if not self.features.gi and self._baked.gi is not None:
      self._baked.drop_probes(gi_lib.Reason.SETTINGS)
      self._baked.generation += 1
    self._release_exposure()
    self._backend.configure(self.context())

  def _configure_upscale(self) -> None:
    """The smaller traced images while `aa.scale` < 1."""
    s = self.settings
    if not s.upscales():
      self._upscale = None
      return
    written = self._written_outputs(s)
    if self._upscale is None or self._upscale.scale != s.aa.scale:
      self._upscale = Upscale(self.scene, self._rig, s, written, nworld=self.nworld)
    else:
      self._upscale.configure(s, written)

  def _set_lens_optics(self) -> None:
    """Writes the depth of field and the traced rolling shutter into the lens tables, in place."""
    post, sensor = self.settings.post, self.settings.sensor
    for rig in (self._rig,) if self._upscale is None else (self._rig, self._upscale.rig):
      rig.set_lens_optics(
        aperture_radius=post.dof_aperture,
        focus_distance=post.dof_focus_distance,
        rolling_shutter=sensor.rolling_shutter if sensor.ray_rolling_shutter else 0.0,
      )

  def _configure_materials(self) -> None:
    """The material tables the resolved kernels read."""
    # The relight build's carrier (`resolve.relight_build`: every material lobe) reads them too.
    build, tables = self._build, self._tables
    carrier = build if self._relight is None else self._relight
    tables.prepare_layers(self.scene, enabled=build.layered or carrier.layered)
    self._per_world.derived.specular_weight = build.specular_weight
    self._report_material_limits()
    translucent = self.settings.shadows.translucent
    if self._transmit_mode != translucent:
      tables.shadow_transmit = RendererTables.transmittance(self.scene, translucent)
      self._transmit_mode = translucent

  def _write_defaults(self) -> None:
    """Writes the settings' exposure and fog, the rows of the worlds that do not declare them, in
    place (captured graphs read them; `Display.write_settings` writes the others)."""
    fog, defaults = self.settings.atmosphere, self._per_world.defaults
    defaults["exposure"].assign([exposure_from_ev100(self.settings.exposure.render_ev100())])
    defaults["fog.color"].assign([self._display_linear(fog.color)])
    defaults["fog.range"].assign([wp.vec3(fog.start, fog.end, fog.haze)])

  def _report_material_limits(self) -> None:
    """Records in the scene's load report (once per entry) what the resolved configuration drops
    or approximates of the scene's materials."""
    f, scene, report = self.features, self.scene, self.scene.report
    if f.live_material_uv and scene.material_uv is not None:
      missing = scene.material_uv.missing_second
      key = "gpu.material.swap_uv_set1_missing(set 0 used)"
      if missing and key not in report.dropped:
        report.drop(key, f"core mesh {missing[0]}", len(missing))
    if f.diffuse_roughness and "material.base_diffuse_roughness" in self.per_world_fields:
      mixed = np.flatnonzero(scene.derive_inputs.diffuse_source[:, 1] == 0.0)
      key = "gpu.material.base_diffuse_roughness(declared on transmission fallback)"
      if len(mixed) and key not in report.dropped:
        report.drop(key, f"material row {int(mixed[0])}", len(mixed))
    key = "gpu.material.base_diffuse_roughness(probe GI retains Lambert convolution)"
    if f.diffuse_roughness and f.gi and key not in report.approximated:
      report.approx(key)
    key = "gpu.material.base_diffuse_roughness(disabled by settings)"
    if scene.capabilities.diffuse_roughness and self.settings.openpbr.diffuse_roughness is False and key not in report.dropped:
      report.drop(key)

  def set_lut(
    self,
    lut: str | Path | lut_lib.CubeLUT | np.ndarray | AnyDeviceArray | None,
    *,
    strength: float | None = None,
    domain_min: tuple[float, float, float] | None = None,
    domain_max: tuple[float, float, float] | None = None,
    world_indices: Sequence[int] | np.ndarray | AnyDeviceArray | None = None,
    input_space: lut_lib.LutInputSpace | None = None,
  ) -> None:
    """Installs, swaps or clears the 3D color-grading LUT; no kernel is compiled. A LUT of the same
    (M, N) as the current one is written in place and keeps captured graphs.

    Args:
      lut: preset name (`"identity"`, `"filmic"`, `"warm"`, `"cool"`, `"high_contrast"`,
        `"vintage"`, `"bleach_bypass"`, `"robotics_night"`), `.cube` file path, `CubeLUT`,
        `(N, N, N, 3)` single LUT or `(M, N, N, N, 3)` multi-world LUT bank (`np.ndarray` or
        contiguous Warp `vec3` array indexed as `[b, g, r]`), or `None` to disable.
      strength: blend factor in `[0, 1]` (None keeps the current LUT strength).
      domain_min: optional `(r, g, b)` input domain lower bound override.
      domain_max: optional `(r, g, b)` input domain upper bound override.
      world_indices: optional `(nworld,)` int32 per-world LUT index map (None uses `world % M`).
      input_space: `"display"` (sRGB display RGB, default) or `"log_hdr"` (log2-encoded
        scene-linear HDR fused into `deferred_display`).

    Raises:
      RuntimeError: after `close`.
      ValueError, TypeError, FileNotFoundError: for invalid LUT inputs, paths or parameters.
    """
    self._check_open("set_lut")
    current = self._display.lut
    log_hdr = (input_space or current.input_space) == "log_hdr"
    if log_hdr and lut is not None and not self._trace_buffers().layout.has("hdr"):
      raise ValueError(
        "log_hdr LUT input_space requires an HDR render pass "
        "(e.g. Grading(lut=..., lut_input_space='log_hdr'), auto exposure, or Outputs including 'hdr')"
      )
    changed = current.set(
      lut,
      strength=strength,
      domain_min=domain_min,
      domain_max=domain_max,
      world_indices=world_indices,
      input_space=input_space,
    )
    if changed:
      self._configure()  # the stages follow the LUT's input space

  def _configure_history(self) -> None:
    """(Re)allocates the motion output's state when its layout changed (a new one starts empty)."""
    if not (f := self._build).history:
      self._history = None
      return
    bufs, h = self._trace_buffers(), self._history
    motion, npixel = bufs.motion, self._trace_rig().nray
    status = bufs.layout.has("flow_status")
    if h is not None and h.adopt(f, motion, status=status, npixel=npixel):
      return
    self._history = history_lib.History(
      f,
      nworld=self.nworld,
      ncam=self.ncam,
      npixel=npixel,
      motion=motion,
      status=status,
      device=self.device,
    )

  def reset_worlds(self, worlds: Worlds | None = None) -> None:
    """Restarts the temporal state of `worlds` (None: all): the motion history, TAA, metered
    exposure, sensor noise sequence and GI relight state, so they render as on their first frame.
    Call it on episode resets, camera cuts, teleports and changes of randomised values.

    Args:
      worlds: a (nworld,) bool mask or (k,) integer world ids, as a Warp array (no host read, may
        be recorded in a CUDA graph), a NumPy array or a Python sequence.

    Raises:
      TypeError, ValueError: for another type, shape, dtype or device, or ids out of range.
      RuntimeError: after `close`.
    """
    self._check_open("reset_worlds")
    if worlds is None:
      self._reset_worlds(None)
      return
    mask = self._selection.mask(worlds)
    if mask is not None:
      self._reset_worlds(mask)

  def _reset_worlds(self, worlds: wp.array[bool, [int]] | None) -> None:
    """Restarts the masked worlds' temporal state (None: all; device work only, may be recorded in
    a CUDA graph)."""
    if self._history is not None:
      self._backend.prepare(self.context())  # after the background compiles
      self._history.reset(worlds)
    self._display.reset(worlds)
    gi = self._baked.gi
    if gi is not None and gi.relight is not None:
      gi.relight.request(worlds)
    if device_caps(self.device).capturing():
      return
    if gi is not None:
      self._baked.mark_reset()
    if self._hold.left_out != "nothing":
      self._hold.count_reset(some_worlds=worlds is not None and self.nworld > 1)
      self._release_exposure()
      self._changed()

  # Frame -----------------------------------------------------------------------------------------

  @property
  def debug(self) -> RendererDebug[S]:
    """The read-only views of the renderer's internal state (`debug.RendererDebug`: one
    frame's kernel-field arrays, history length, GI volume and re-bake log, graph version)."""
    return RendererDebug(self)

  def _lights_are_static(self, frame: Frame) -> bool:
    """Whether every light and sun-env table read by `LightPack.pack` is immutable."""
    if self._per_world_lights_or_env:
      return False
    for attr, allowed in self._static_lights.items():
      if Same(getattr(frame, attr)) not in allowed:
        return False
    if self._tables.light_pack.has_suns:
      d = self._per_world.defaults
      if any(getattr(frame, ATTRIBUTES[name]) is not d[name] for name in ("env.id", "env.intensity", "env.yaw")):
        return False
    return True

  def _pack_lights(self, frame: Frame) -> None:
    """Packs the frame's lights (`shade/lights/pack.py`) before anything reads them."""
    if self._tables.light_pack.pack(
      frame,
      len(self.scene.environment.maps.table),
      env_lit=self.features.env_lit,
      static=self._lights_are_static(frame),
      worlds=self._tables.launch_worlds,
    ):
      self._changed()  # a new packed table (rows changed): kernel structs and graphs are stale

  def _arm_casters(self, casters: np.ndarray[[int], np.dtype[np.bool_]]) -> None:
    """Checks the frames' lights against the potential `casters` while one more would turn the
    shadow budget on (`validator_kernels.Word.CASTERS`), else not."""
    cap, f = self.settings.shadows.max_casters or 0, self.features
    armed = f.shadows and (
      (f.budget == 0 and 0 < cap < len(casters) and not casters.all()) or (len(casters) > 0 and not casters.any())
    )
    v = self._watch.validator
    v.casters = wp.array(casters, dtype=bool, device=self.device) if armed else None

  def _poll_validation(self, sim: S | None) -> None:
    """Acts on an earlier frame's validation word: re-resolves the Features for a new shadow
    caster (`watch.Watch.poll` raises for the errors)."""
    self._watch.poll(sim, lambda: self._frame(sim), self.features)
    if self._watch.new_casters:
      self._watch.new_casters = False
      self._casters = None  # counted again from the frame's tables
      self._configure()  # the budget follows the casters (graphs are stale if it changed)
      self._backend.prepare(self.context())

  def context(self, *, full_res: bool = False) -> FrameContext[S]:
    """The renderer's state as its trace backend and the struct builders read it (`full_res=True`:
    always use the HR camera rig & output buffers, e.g. for `pick_pixel` / sensor / LUT)."""
    b = self._baked
    return FrameContext(
      scene=self.scene,
      layout=self.layout,
      settings=self.settings,
      features=self._build,
      params=self._params,
      effective=self.features,
      relight=self._relight,
      camera_model=self._camera_model,
      nworld=self.nworld,
      cameras=self._rig if full_res else self._trace_rig(),
      buffers=self._buffers if full_res else self._trace_buffers(),
      history=self._history,
      left=self._display.taa.left if self._display.taa is not None else None,
      ambient=self._display.ambient,
      software=self._software,
      tables=self._tables,
      light_grid=b.grid,
      gi=b.gi,
      background=self._background,
      per_world_fields=self.per_world_fields,
      per_world_starts=self._per_world.starts,
      dynamic_lights=self._dynamic_lights,
      carried_lights=carried.moving if (carried := self._per_world.carried_lights) is not None else (),
      generation=(self._generation, b.generation),
      shadow_light=self._shadow_light,
      reference_exposure=self._per_world.defaults["exposure"],
      emission_varies=self._emission_varies,
      view_exposure=self._display.auto.view if self._display.auto is not None else None,
      static_poses=self._frame_static_poses,
    )

  def render(
    self,
    sim: S | None = None,
    *,
    seed: int | wp.array[wp.int32, [1]] = 0,
    active: wp.array[wp.int32, [int]] | None = None,
  ) -> RenderOutputs:
    """Renders the current frame of `sim` (e.g. mujoco_warp.Data) into `outputs`.

    On a CUDA device the frame's GPU work is a CUDA graph (`graph.FrameGraphs`): the second frame
    whose inputs repeat (the arrays it reads, `_graph_arrays`: the simulator's and the per-world
    tables; the seed array; no setting or table replaced since) is recorded, and every later frame
    with those inputs replays it. Other frames run eagerly: the first one, and after a change.
    Arrays written in place (simulator state, `camera_pose`, per-world tables) keep the graph;
    swapping a few simulator buffers keeps one graph per buffer. `capture` records a whole loop
    step instead (simulation + render + policy).

    The first render of every world outside a graph capture reads back up to 16 worlds of the
    display color once and warns for a camera whose image is blown out or black (`first_image`).
    The first render also waits for its own validation. No other render synchronizes with the host:
    an error in its inputs is raised by the next render, or by `close`.

    Args:
      sim: the simulator state the scene's binding reads (MuJoCo: the mjw.Data).
      seed: random seed of stochastic effects: a signed int32 or a one-element int32 array
        on this renderer's device. Array contents are read by the rendering kernels and can be
        updated by captured device work. The caller owns ordering of those writes.
      active: the worlds to render, a (k,) int32 device array of distinct world ids (1 <= k <=
        nworld; -1 entries are holes); None renders every world. The launch covers k units, the
        listed worlds packed first: a short list launches fewer threads, and a fixed (nworld,)
        array written in place (e.g. `where(done, -1, arange(nworld))`, also inside a captured
        graph) renders only the listed worlds with no host round trip or recompile. Worlds not
        listed are skipped: their outputs keep their values (a dense (nworld, ...) output, its
        rows of skipped worlds untouched) and their per-world post passes and temporal state
        pause; a world listed again after a skip restarts its temporal state (`reset_worlds`).
        An id out of [0, nworld) is not rendered and a repeated id is rendered once; either makes
        the next validated render raise (`tuning.validate_every`).

    Returns:
      `outputs`.

    Raises:
      ValueError: when sim's world count differs from the renderer's, for a seed outside the
        32-bit range (it would wrap: two seeds, one image), an `active` array of another dtype,
        shape or device, or for an error that validation (`worlds/validator.py`) found in the
        previous frame, or in this one when it is the first.
      TypeError: for an `active` that is not a Warp array.
      RuntimeError: after `close`.
    """
    self._check_open("render")
    seed_array = self._seed_array(seed)
    self._check_sim(sim)
    if sim is not None:
      self._last_sim = sim
    self._use_active(active)
    graphs = self._graphs
    capturing = device_caps(self.device).capturing()
    if not capturing:
      if self._baked.needs_reset_check(has_per_world_gi=self._has_per_world_gi):
        self._device_writes(sim)  # the check compares this call's values, the derived tables' too
        if self._baked.check_reset_overflow(self._frame(sim), self.device):
          self._changed()
    if graphs is None or capturing:
      self.eager_frame(sim, seed_array, polled=False)
    else:
      graphs.render(self, sim, seed_array)
    if not capturing:
      self._renders += 1  # a recorded frame counts at its replays (`graph.RenderGraph.launch`)
      if self._renders == 1:  # many scripts render once: no next frame would report its errors
        wp.synchronize_device(self.device)
        self._poll_validation(sim)
    if not self._first_image_checked and not capturing and active is None:
      self._first_image_checked = True
      first_image.check(self.outputs, self.nworld)
    return self.outputs

  def profile(self, sim: S | None = None, *, warmup: int = 1, repeats: int = 3, features: bool = False) -> profiler.Profile:
    """Where a frame's time and this renderer's memory go: `print(r.profile(sim))`.

    Renders `warmup` frames, then `repeats` measured ones, launching every kernel from Python (a
    normal frame on CUDA replays a recorded graph: the same device work, less host time).

    `features`: also what each feature this scene uses costs, with the setting that turns it off
    (`feature_costs.FeatureCosts`). A second renderer beside this one measures it: that takes the
    memory of this one again, and some seconds; this renderer is not touched.

    Raises:
      ValueError: for a negative `warmup`, `repeats` below 1, or a `sim` of another world count.
      MemoryError: with `features`, when the device has no room for the second renderer.
      RuntimeError: after `close`.
    """
    self._check_open("profile")
    warmup = arguments.check_int("profile: warmup", warmup, low=0)
    repeats = arguments.check_int("profile: repeats", repeats, low=1)
    self._check_sim(sim)
    self._use_active(None)
    seed = self._seed_array(0)
    for _ in range(warmup):
      self.eager_frame(sim, seed, polled=False)
    timer = profiler.StageTimer(self.device)
    self._stage = timer
    try:
      for _ in range(repeats):
        self.eager_frame(sim, seed, polled=False)
        timer(None)
    finally:
      self._stage = profiler.no_stage
    self._renders += warmup + repeats
    return profiler.Profile(
      device=str(self.device),
      traversal=self.features.traversal,
      nworld=self.nworld,
      resolutions=tuple(self._rig.sizes),
      stages=timer.times(repeats),
      memory=profiler.memory(self),
      features=feature_costs.measure(self, sim) if features else None,
    )

  def _replayed(self) -> None:
    """Counts a frame of a `capture` graph's replay (`graph.Replayable`; `camera_info`'s frame
    index)."""
    self._renders += 1

  def _use_active(self, active: wp.array[wp.int32, [int]] | None) -> None:
    """Takes the render's active worlds (`ActiveWorlds.use`): a new list length or skip table
    rebuilds the kernel structs (and graphs); back to every world, the skipped ones restart their
    temporal state and any pending invalid-id flag is drained and checked before detaching."""
    a = self._active
    before = a.skip
    if not a.use(active):
      return
    self._tables.world_skip, self._tables.launch_worlds = a.skip, a.units
    self._watch.validator.set_world_ids(a.invalid if active is not None else None)
    self._release_exposure()
    self._changed()
    if active is None:
      bad = 0
      if not device_caps(self.device).capturing():
        bad = int(host_copy(a.invalid)[0])
      a.invalid.zero_()
      self._reset_worlds(before)
      if bad:
        raise ValueError(
          "render(active=...) ids must be distinct world ids in [0, nworld) or -1 (a hole); "
          "an invalid or repeated id is not rendered meanwhile"
        )

  def eager_frame(self, sim: S | None, seed: wp.array[wp.int32, [1]], *, polled: bool) -> None:
    """Enqueues the frame's work (recorded when the device's stream is capturing); `polled`: the
    host checks of `_before_replay` already ran for it (`graph.FrameGraphs`)."""
    if sim is not None:
      self._last_sim = sim
    stage = self._stage
    backend = self._backend
    stage("prepare")
    # Builds / compiles what the frame needs, after the constructor's background compiles: no
    # launch before them (a launch would wait for its module's load anyway: `module_lock`).
    backend.prepare(self.context())
    if not polled and not device_caps(self.device).capturing():
      self._before_replay(sim)
    stage("scene")
    if self._active.ids is not None:
      self._active.update()
      self._reset_worlds(self._active.resumed)
    self._device_writes(sim)
    slots = self._scene_slots(sim)
    frame = self._per_world.frame(slots, env_lit=self.features.env_lit)
    self._pack_lights(frame)
    look = {name: self._per_world.renderer_field(name) for name in transform.LOOK_FIELDS}
    self._tables.grading.prepare(look, worlds=self._tables.launch_worlds)
    stage("cameras")
    self._pose_cameras(slots)
    if self._history is not None:
      stage("history")
      self._begin_history(self._history, frame)
    stage("accel")
    ctx = self.context()  # after the validation's refits
    backend.refit(ctx, frame)
    stage("bakes")
    ctx = self._bake(ctx, frame)
    stage("trace")
    backend.launch(ctx, frame, seed)
    stage("display")
    full = ctx if self._upscale is None else self.context(full_res=True)
    self._decals.run(frame, self._buffers, skip=self._tables.world_skip, worlds=self._tables.launch_worlds)
    self._run_display(full, frame)
    if self._centres is not None:
      stage("geometry")
      self._centres.run(full, frame, seed, backend)
    if self._history is not None:
      self._display.write_hdr(full)
      self._history.end(frame, self._rig.pos, self._rig.rot, world_skip=self._tables.world_skip)
    stage("sensor")
    self._display.run_sensor(full, frame, seed)
    self._free_camera_moved = False
    stage("checks")
    capturing = device_caps(self.device).capturing()
    every = tuning.current().validate_every
    self._watch.end(sim, frame, self.features, every=every, capturing=capturing)

  def _pose_cameras(self, slots: Slots) -> None:
    """Writes the frame's camera poses."""
    self._rig.pose(slots.get("camera.pos"), slots.get("camera.rot"))

  def _begin_history(self, history: history_lib.History, frame: Frame) -> None:
    """The frame's motion vectors' inputs and the camera cuts, which restart a view's history and
    exposure."""
    auto = self._display.auto
    varying = {"camera.fovy", "camera.pos", "camera.rot"}
    history.begin(
      frame,
      self._rig.pos,
      self._rig.rot,
      taa=self.settings.taa_enabled(),
      scale=self.settings.aa.scale,
      auto_valid=auto.valid if auto is not None else None,
      auto_view=auto.view if auto is not None else None,
      world_skip=self._tables.world_skip,
      cut_dist=self._cut_dist,
      static_cameras=self._frame_static_poses and not self._has_free_cameras and self.per_world_fields.isdisjoint(varying),
      lights_vary=self._emission_varies or "env.intensity" in self.per_world_fields,
    )

  def _run_display(self, full: FrameContext[S], frame: Frame) -> None:
    """Writes the display color (`full`: the context at the outputs' resolution), unless the trace
    did under a held exposure."""
    left_out = self._hold.left_out
    if left_out == "display":
      self._display.skip_deferred()
      return
    meter = left_out == "nothing" or self._can_leave_out() == "nothing"
    self._display.run_deferred(full, frame, self._upscale, meter=meter, references=self._backend.world_references)
    self._hold_exposure()

  def _bake(self, ctx: FrameContext[S], frame: Frame) -> FrameContext[S]:
    """The frame's probe work and light grid (`baked.Baked`); the context with the structures
    rebuilt this frame (a replacement makes captured graphs stale)."""
    baked = self._baked.generation
    self._baked.probes(ctx, frame, self._backend)
    self._baked.grid_for(self._baked.current(ctx), frame, self._backend)
    if self._baked.generation == baked:
      return ctx
    self._changed()
    return self.context()

  # Batched GPU ray queries (zero recompile; reuses WavefrontRenderer thin tracer) -----------------

  def _prepare_query_frame(self, call: str, sim: S | None) -> tuple[WavefrontRenderer, FrameContext[S], Frame]:
    """Prepares poses, camera rig, and acceleration structures for a batched ray query without
    recompiling any kernels."""
    self._check_open(call)
    self._check_sim(sim)
    self._backend.prepare(self.context())
    self._device_writes(sim)
    slots = self._scene_slots(sim)
    frame = self._per_world.frame(slots, env_lit=self.features.env_lit)
    self._pose_cameras(slots)
    ctx = self.context(full_res=True)
    self._backend.refit(ctx, frame)
    wf = self._backend.wavefront_renderer(ctx, frame)
    return wf, ctx, frame

  def probe_rays(
    self,
    origins: AnyDeviceArray | np.ndarray | Sequence[Sequence[float]] | Sequence[float],
    directions: AnyDeviceArray | np.ndarray | Sequence[Sequence[float]] | Sequence[float],
    *,
    world_ids: int | np.integer | AnyDeviceArray | np.ndarray | Sequence[int] | None = None,
    max_dist: float | AnyDeviceArray | np.ndarray | Sequence[float] = queries.DEFAULT_MAX_DIST,
    cull: bool = True,
    sim: S | None = None,
  ) -> queries.RayHits:
    """Traces a batch of arbitrary `(origin, direction)` rays against the current scene using the
    active Wavefront thin tracer (OptiX hardware or Software BVH) with zero recompiles."""
    wf, ctx, frame = self._prepare_query_frame("probe_rays", sim)
    return queries.probe_rays_batched(
      wf,
      ctx,
      frame,
      origins,
      directions,
      world_ids=world_ids,
      max_dist=max_dist,
      cull=cull,
    )

  def pick_pixel(
    self,
    px: int | np.integer | AnyDeviceArray | np.ndarray | Sequence[int],
    py: int | np.integer | AnyDeviceArray | np.ndarray | Sequence[int],
    *,
    camera: int | str | AnyDeviceArray | np.ndarray | Sequence[int] = 0,
    world_ids: int | np.integer | AnyDeviceArray | np.ndarray | Sequence[int] | None = None,
    sim: S | None = None,
  ) -> queries.RayHits:
    """Traces batched primary camera picking rays for pixel coordinates `(px, py)` using the active
    Wavefront thin tracer with zero recompiles."""
    wf, ctx, frame = self._prepare_query_frame("pick_pixel", sim)
    cam_names = tuple(c.mount or "" for c in self.cameras)
    return queries.pick_pixel_batched(
      wf,
      ctx,
      frame,
      px,
      py,
      camera=camera,
      world_ids=world_ids,
      camera_names=cam_names,
    )

  def sample_free_space(
    self,
    centers: AnyDeviceArray | np.ndarray | Sequence[Sequence[float]] | Sequence[float] | None = None,
    *,
    bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    count: int | None = None,
    seed: int = 0,
    world_ids: int | np.integer | AnyDeviceArray | np.ndarray | Sequence[int] | None = None,
    n_directions: int = 26,
    clearance: float | AnyDeviceArray | np.ndarray | Sequence[float] = 0.0,
    max_dist: float = queries.DEFAULT_MAX_DIST,
    sim: S | None = None,
  ) -> queries.FreeSpaceSamples:
    """Evaluates batched robotics free-space clearance and inside-geometry status at candidate 3D
    points using unculled Fibonacci-sphere ray fans with zero recompiles."""
    wf, ctx, frame = self._prepare_query_frame("sample_free_space", sim)
    return queries.sample_free_space_batched(
      wf,
      ctx,
      frame,
      centers,
      bounds=bounds,
      count=count,
      seed=seed,
      world_ids=world_ids,
      n_directions=n_directions,
      clearance=clearance,
      max_dist=max_dist,
    )

  @property
  def free_space(self) -> queries.FreeSpace:
    """Returns a `FreeSpace` sampler bound to this renderer (`r.free_space.sample(...)`)."""
    return queries.FreeSpace(self)

  def _seed_array(self, seed: int | wp.array[wp.int32, [1]]) -> wp.array[wp.int32, [1]]:
    """The renderer's seed array, holding `seed` (written at every render, recorded in a capture):
    the launch parameters keep its address, so no array of the caller goes into them."""
    if isinstance(seed, wp.array):
      if seed.dtype != wp.int32 or seed.shape != (1,) or seed.device != self.device:
        raise ValueError(f"seed must be an int32 array of shape (1,) on {self.device}")
      wp.copy(self._seed, seed)
    else:
      self._seed.fill_(arguments.check_int("seed", seed, low=arguments.SEED_MIN, high=arguments.SEED_MAX))
    return self._seed

  def _output_buffers(self, settings: RenderSettings) -> Outputs:
    """The outputs with a full-size buffer: with `aa.scale < 1` the trace's internal images are
    smaller (`Upscale`)."""
    return settings.outputs if settings.upscales() else self._written_outputs(settings)

  def _written_outputs(self, settings: RenderSettings) -> Outputs:
    """The outputs the render kernels write: the requested ones and the internal ones the stages
    after the trace read."""
    out = settings.written_outputs()
    if self._declares_look and settings.outputs.has_color and out.hdr is None:
      out = dataclasses.replace(out, hdr=internal_sqrt_hdr())
    if not self._decals.active:
      return out
    if settings.upscales():
      raise ValueError("decals need aa.scale=1.0: they are painted at the outputs' resolution")
    requested = settings.outputs
    check_decal_outputs(settings)
    return dataclasses.replace(
      out,
      hdr=requested.hdr or FloatOutput(),
      position=requested.position or FloatOutput(),
      normal=requested.normal or NormalOutput(frame="shading"),
    )

  def set_decals(self, decals: DecalInput) -> None:
    """Shows projected box decals (`core/post/decals.py`) or, with None or no decal, removes them.
    Decals of the same shape as the current ones are written in place and keep captured graphs.

    Args:
      decals: k `Decal` structs of every world (a sequence or a 1D array), or a (1 or nworld, k)
        table of them.

    Raises:
      RuntimeError: after `close`.
      TypeError, ValueError: for invalid decals, or requested outputs they cannot read
        (`check_decal_outputs`).
    """
    self._check_open("set_decals")
    table = decal_table(decals, self.nworld)
    if table is not None:
      check_decal_outputs(self.settings)
    was_active, before = self._decals.active, self._output_buffers(self.settings)
    replaced = self._decals.set(table)
    if self._decals.active != was_active:
      kinds = self._output_buffers(self.settings)
      if kinds != before:
        self._replace_buffers(kinds)
      self._configure()
    elif replaced:
      self._changed()

  def _hold_exposure(self) -> None:
    """After a metered frame: leaves out what the next frames need not run, once every camera with
    a color output has its exposure in every world (a host read, until it holds)."""
    auto, hold = self._display.auto, self._hold
    if auto is None or hold.left_out != "nothing" or not hold.allowed or device_caps(self.device).capturing():
      return
    left_out = self._can_leave_out()
    if left_out == "nothing":
      return
    metered = host_copy(auto.valid) == 1  # 2: nothing lit was seen yet
    colored = [bool(wants & kernel_structs.WANT_RGB) for wants in self._rig.wants]
    if any(colored) and metered[:, colored].all():
      hold.start(left_out, auto)
      self._params.skip_display = self._skip_display()
      self._changed()

  def _can_leave_out(self) -> LeftOut:
    """What a frame may leave out under a locked exposure that every view has."""
    s = self.settings
    if not s.auto_exposure() or s.exposure.adaptation != "locked" or self._active.ids is not None:
      return "nothing"
    # With a temporal history the device may find a camera cut, and meters that view again.
    if self._display.only_meters and not self._decals.active and self._history is None and s.outputs.hdr is None:
      return "display"
    return "metering" if self._views_are_fixed() else "nothing"

  def _views_are_fixed(self) -> bool:
    """Whether no camera can move, zoom or change its exposure in this frame."""
    varying = {"camera.fovy", "camera.pos", "camera.rot", "exposure", "exposure.ev100"}
    fixed = self._frame_static_poses and self.per_world_fields.isdisjoint(varying)
    return fixed and not (self._has_free_cameras and self._free_camera_moved)

  def _release_exposure(self) -> None:
    """The next frame meters its views (the caller drops the captured graphs: `_changed`)."""
    self._hold.left_out = "nothing"
    self._params.skip_display = self._skip_display()

  def _skip_display(self) -> int:
    """`Params.skip_display`: who writes the display color: the trace (0; 2: with the exposure each
    view keeps), or the deferred display (1)."""
    if self._hold.left_out == "display":
      return 2
    return int(self._display.imaging is not None)

  # Graphs ----------------------------------------------------------------------------------------

  def _graph_arrays(self, sim: S | None) -> dict[str, AnyDeviceArray]:
    """Name -> array of every input of a frame of `sim`: what a captured graph must find
    unchanged. An earlier frame's dict while its arrays are the same objects: the caller then
    compares nothing (`graph.FrameGraphs`)."""
    slots = self._scene_slots(sim) | self._per_world.overrides
    arrays: dict[str, AnyDeviceArray] = {name: a for name in ATTRIBUTES if (a := slots.get(name)) is not None}
    arrays.update(self.scene.binding.sources(sim))
    arrays["scene.texture_array"] = self.scene.texture_array
    arrays["scene.tex_size"] = self.scene.tex_size
    arrays["scene.tex_layout"] = self.scene.tex_layout
    if self._tables.surface_ext is not None:
      arrays["material.surface_ext"] = self._tables.surface_ext
    if self._active.ids is not None:
      arrays["render.active"] = self._active.ids
    lut = self._display.lut
    if lut.enabled and lut.table is not None:
      arrays |= {"grading.lut_table": lut.table, "grading.lut_params": lut.params, "grading.lut_indices": lut.world_indices}
    if self._decals.table is not None:
      arrays["post.decals"] = self._decals.table
    arrays = next((kept for kept in self._inputs if _same_arrays(kept, arrays)), arrays)
    self._inputs = [*(kept for kept in self._inputs if kept is not arrays), arrays][-graph.CAPACITY :]
    return arrays

  def _before_replay(self, sim: S | None) -> None:
    """The host work of a frame a graph cannot replay: the validation word's poll, the binding's
    host staging (`Binding.stage`) and the GI groups' overflow (a world's inputs matching no baked
    group: graphs become stale, the next eager frame re-bakes). Never synchronises the device."""
    if self._hold.outdated(self._display.auto):
      self._release_exposure()
      self._changed()
    self._poll_validation(sim)
    self.scene.binding.stage(sim)
    if self._baked.overflowed():
      self._changed()

  def _prepare_capture(self) -> None:
    """Makes the frames follow what a replay changes on the device (`reset_worlds` in the caller's
    step, per-world light and material writes), which no host code sees: they meter every time and
    their GI relights by itself."""
    self._hold.forbid()
    self._release_exposure()
    if self.settings.gi.enabled:
      self._baked.prepare_for_capture(per_world_fields=self.per_world_fields)
    self._changed()

  def capture(
    self,
    step: Callable[[], None] | None = None,
    sim: S | None = None,
    *,
    seed: int | wp.array[wp.int32, [1]] = 0,
    active: wp.array[wp.int32, [int]] | None = None,
    after: Callable[[], None] | None = None,
    arrays: graph.ArraySource | None = None,
  ) -> graph.RenderGraph[S]:
    """Captures `step()` + `render(sim)` + optional `after()` after one eager run.

    `render` alone already replays its own graph (see `render`): capture fuses the caller's
    simulation and policy work into the same graph, one launch per loop step.

    With traversal="optix" the graph is cut around the OptiX calls, which stream capture cannot
    record (`core/trace/optix/graph.py`); `step` may render other renderers too.
    A device `seed` is read on every replay; `step` may write it. An integer initializes a
    graph-owned scalar, independent of subsequent eager renders. The default remains fixed 0;
    no hidden random-number advance occurs. `graph.seed` exposes the captured scalar.
    `active` (`render`'s) is read on every replay: `step` or the caller may write its ids in place.

    `after` can consume this iteration's image and write actions for the next simulator step.
    Use the application's shared Warp/Torch CUDA stream and preallocated capture-safe operations.
    `arrays` returns named external arrays used by the callbacks (policy inputs, weights, actions,
    simulator scratch). The graph retains their owners and checks names, addresses, shapes,
    strides, dtype and device on replay. Return current bindings, not a permanently cached map
    after replacing storage. Unlisted external resources remain the caller's responsibility.
    Capture preparation executes work; restore simulation, controls and history before comparing
    eager and replayed trajectories. The graph retains both callback closures until released.

    Raises:
      RuntimeError: on a device without graph capture (CPU), or after `close`.
    """
    self._check_open("capture")
    own_seed = self._seed_array(seed)  # checked before anything is recorded
    seed_array = seed if isinstance(seed, wp.array) else wp.clone(own_seed)

    def work() -> None:
      """One frame: simulation, current observation, then policy/actions."""
      if step is not None:
        step()
      self.render(sim, seed=seed_array, active=active)
      if after is not None:
        after()

    owners: dict[str, object] | None = None
    recorded: dict[str, graph.Fingerprint] | None = None

    self._prepare_capture()

    def before_record() -> None:
      """External storage owned and fingerprinted after warmup, before recording can refer to it."""
      nonlocal owners, recorded
      if arrays is not None:
        owners = dict(arrays())
        recorded = {name: graph.fingerprint(array) for name, array in owners.items()}

    segments = graph.capture(self.device, work, before_record=before_record)
    if arrays is not None and recorded is not None:
      graph.check_arrays(arrays(), recorded, "caller during capture")
    return graph.RenderGraph(self, segments, sim, seed=seed_array, arrays=arrays, work=work, owners=owners)

  def close(self) -> None:
    """Invalidates captured graphs and releases the backend and GPU sub-objects; the renderer
    cannot render afterwards. Idempotent.

    Raises:
      ValueError: for an error in the last frame's inputs, once everything is released.
    """
    if self._closed:
      return
    self._closed = True
    if self.device.is_cuda:
      wp.synchronize_device(self.device)
    try:
      self._watch.poll(self._last_sim, lambda: self._frame(self._last_sim), self.features)
    finally:
      self._release()

  def _release(self) -> None:
    """Releases what the renderer holds (`close`)."""
    self._changed()
    if self._graphs is not None:
      self._graphs.clear()
    self._backend.close()
    self._watch.close()
    self._baked.drop_probes()
    self._baked.drop_grid()
    self._upscale = None
    self._last_sim = None
    self._history = None
    self._inputs.clear()
    self._closed_semantic_labels = self._tables.semantics.labels
    # Gone, not None: a use after `close` that `_check_open` missed raises AttributeError.
    del self._buffers, self._per_world, self._tables, self._rig, self._software
    del self._display, self._decals, self._active, self._seed


def _same_arrays(a: Mapping[str, AnyDeviceArray], b: Mapping[str, AnyDeviceArray]) -> bool:
  """Whether both hold the same array objects under the same names."""
  return len(a) == len(b) and all(a.get(name) is array for name, array in b.items())


def _cut_distance(scene: GpuScene) -> float:
  """Scale-aware single-frame camera translation teleport threshold [m] (host-only, once)."""
  if len(scene.rendered) == 0:
    return 5.0
  pos = np.asarray(scene.init_pose.pos, dtype=np.float64)[scene.rendered]
  rad = np.asarray(scene.bound_radius, dtype=np.float64)[scene.rendered]
  valid = np.all(np.isfinite(pos), axis=1) & np.isfinite(rad) & (rad > 0.0) & (rad < 1.0e4)
  if not np.any(valid):
    return 5.0
  p = pos[valid]
  r = rad[valid]
  lo = (p - r[:, None]).min(axis=0)
  hi = (p + r[:, None]).max(axis=0)
  span = math.sqrt(float(np.sum((hi - lo) ** 2)))
  return min(max(2.5, 0.25 * span), 6.0)
