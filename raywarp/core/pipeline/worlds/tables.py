"""Per-world tables of a Renderer: the values a Renderer lets each world change (colors, lights,
poses, ...), with the renderer-level defaults and the `InstanceColumns` views of selected instances.

Every per-world field is declared at construction (`sharing.PerWorld`): its (nworld, n) table is
allocated there as a copy of the current value, and the declaration (not the writes) decides what
is compiled in (`resolve.resolve_features`), so writing a table never reconfigures. Writes
are in place: a captured CUDA graph keeps reading the same tables.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp._base.named import construct_named
from raywarp._base.types import NOPENPBR_TEXROLE, NTEXROLE, TEX_IDENTITY, tex_affine
from raywarp.core.kernels.generic import device_generic
from raywarp.core.pipeline.derive import fields as derived_fields
from raywarp.core.pipeline.derive.fields import DERIVED_FIELDS, DERIVED_SLOTS, SHADING_SLOT, SHININESS_SLOT, DerivedTables
from raywarp.core.pipeline.frame import ATTRIBUTES, FIELDS, Frame
from raywarp.core.pipeline.gpu_scene.gpu_scene import scene_tables
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.pipeline.worlds import sharing
from raywarp.core.pipeline.worlds.carried_lights import CarriedLights
from raywarp.core.pipeline.worlds.validator import Range
from raywarp.settings.fields import exposure_from_ev100

if TYPE_CHECKING:
  from shape_extensions import IntVar

  from raywarp._base.dims import AnyDeviceArray, AnyHostArray, Ids
  from raywarp.core.pipeline.cameras import CameraRig
  from raywarp.core.pipeline.derive.fields import DerivedSlot
  from raywarp.core.pipeline.gpu_scene.binding import PoseBuffers, Slots
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


def renderer_defaults[S](scene: GpuScene[S], rig: CameraRig, *, ev100: float) -> Slots:
  """The fields the renderer gives when they are not declared per world, one row each, on the
  scene's device: the exposure, the scene's environment, the cameras; the look, fog and sensor rows
  are zero until the Renderer writes them from its settings."""
  env = scene.environment
  dev = scene.device
  world = {name: wp.zeros(1, dtype=f.dtype, device=dev) for name, f in FIELDS.items() if f.columns == "world"}
  return world | {
    "exposure": wp.array([exposure_from_ev100(ev100)], dtype=float, device=dev),
    "ambient": wp.array([env.ambient], dtype=wp.vec3, device=dev),
    "env.intensity": wp.array([env.intensity], dtype=float, device=dev),
    "env.yaw": wp.array([env.yaw], dtype=float, device=dev),
    "camera.fovy": rig.fovy,
    "camera.intrinsics": rig.intrinsics,
    "camera.distortion": rig.coefficients,
  }


def _components(table: AnyDeviceArray) -> wp.array[float, [int, int]]:
  """A (rows, n x components) float32 view of a contiguous float-based (rows, ...) table: what
  `check_range` reads (a (rows,) table: (rows, 1)). The view borrows the table's memory: the
  caller keeps the table alive (`PerWorldTables.overrides`).

  Raises:
    TypeError: for a table whose elements are not float32 components.
  """
  inner = _inner_shape(table.dtype)
  scalar = getattr(table.dtype, "_wp_scalar_type_", table.dtype)
  if scalar is not wp.float32 or not table.is_contiguous:
    raise TypeError(f"range check: a contiguous float32-based table, got {table.dtype}")
  rows = table.shape[0]
  width = table.size // max(rows, 1) * math.prod(inner)
  view = wp.array(ptr=table.ptr, dtype=float, shape=(rows, width), device=table.device)
  view._ref = table  # noqa: SLF001  # keep underlying allocation alive as long as the view lives
  return view


def placeholders[S](scene: GpuScene[S], nworld: int) -> Slots:
  """The neutral values of the fields a scene may leave out (`FieldSpec.neutral`), one per
  instance / material / light: a kernel compiled with a field's reader finds every column the
  scene has."""
  shapes = {
    "instance": (1, max(scene.ninstance, 1)),
    "material": (1, max(scene.nmaterial, 1)),
    "light": (1, max(scene.source_lights, 1)),
    "shared": (1,),
    "mount": (nworld, 1),
    "flex": (nworld, 0),
  }
  out: Slots = {}
  for name in ATTRIBUTES:
    spec = FIELDS[name]
    if spec.empty:
      out[name] = wp.empty((1, 0), dtype=spec.dtype, device=scene.device)
    elif spec.neutral is not None:
      out[name] = wp.full(shapes[spec.columns], spec.neutral, dtype=spec.dtype, device=scene.device)
  return out


# Light fields a simulator binding supplies per call only (MuJoCo: d.light_xpos / d.light_xdir).
_SIMULATOR_LIGHT: Final = frozenset({"light.pos", "light.dir"})


def _declare_hint(field: str) -> str:
  """How to declare per-world `field`: the `sharing.PerWorld` group, with instance patterns for the
  geometry fields."""
  if field in sharing.FIELD_GROUP:
    return f"declare it: Renderer(..., per_world=rw.PerWorld({sharing.FIELD_GROUP[field]}=[...]))"
  columns = FIELDS[field].columns
  group = {"instance": "material", "world": "env"}.get(columns, columns)
  return f"declare it: Renderer(..., per_world=rw.PerWorld({group}=[{field!r}]))"


@wp.kernel
@device_generic
def _scatter[T](
  # In:
  values: wp.array2d[T],
  columns: wp.array1d[int],
  # Out:
  table: wp.array2d[T],
) -> None:
  """table[w, columns[k]] = values[w (or row 0), k]."""
  w, k = wp.tid()
  table[w, columns[k]] = values[w % values.shape[0], k]


@wp.kernel
@device_generic
def _gather[T](
  # In:
  table: wp.array2d[T],
  columns: wp.array1d[int],
  # Out:
  values: wp.array2d[T],
) -> None:
  """values[w, k] = table[w, columns[k]]."""
  w, k = wp.tid()
  values[w, k] = table[w, columns[k]]


@wp.kernel
def _keep_hidden(
  # In:
  color: wp.array2d[wp.vec4],
  live: wp.array2d[wp.vec4],
  # Out:
  shown_out: wp.array2d[wp.vec4],
) -> None:
  """Instance i's color in world w: the per-world table's `color`, its alpha 0 where the
  binding's `live` color hides the instance (`Binding.hides_by_color`; rows 1 or nworld)."""
  w, i = wp.tid()
  c = color[w % color.shape[0], i]
  if live[w % live.shape[0], i][3] == 0.0:
    c = wp.vec4(c[0], c[1], c[2], 0.0)
  shown_out[w, i] = c


@wp.kernel
def _glass_off(
  # In:
  color: wp.array2d[wp.vec4],
  factor: wp.array2d[wp.vec4],
  # Out:
  shown_out: wp.array2d[wp.vec4],
) -> None:
  """Material i's color in world w with `transparency.enabled=False` (`GlassOff.factor`)."""
  w, i = wp.tid()
  shown_out[w, i] = wp.cw_mul(color[w, i], factor[0, i])


# The dtypes of the instance tables `InstanceColumns` views (ids, scalars and the derived fields'
# floats, sizes and positions, colors, rotations): `_scatter` / `_gather` are declared for each
# here, so their module is one fixed module (compiled once per device) and a write never
# compiles an overload.
COLUMN_DTYPES: Final = (wp.int32, wp.float32, wp.vec3, wp.vec4, wp.mat33)


def _declare_overloads() -> None:
  """Declares `_scatter` and `_gather` for every dtype of `COLUMN_DTYPES` (at import)."""
  for dtype in COLUMN_DTYPES:
    table, columns = wp.array2d(dtype=dtype), wp.array1d(dtype=int)
    wp.overload(_scatter, {"values": table, "columns": columns, "table": table})
    wp.overload(_gather, {"table": table, "columns": columns, "values": table})


_declare_overloads()


@final
class InstanceColumns[NWorld: IntVar, NColumn: IntVar]:
  """Per-world values of some instances: columns `columns` of the (nworld, n) `array`.

  `assign(values)` writes (nworld or 1, len(columns)) values with one device scatter kernel (a
  Warp array on the renderer's device: graph-capturable, no host round trip; NumPy values are
  copied to the device first); `numpy()` reads them (a gather kernel and a copy of the columns).

  Attributes:
    array: the renderer's per-world table.
    columns: (ncolumn,) its columns of the matched instances; `names` their instance names.
  """

  def __init__(self, array: AnyDeviceArray, columns: Ids[NColumn], names: Sequence[str]) -> None:
    """A view of `columns` of `array`.

    Raises:
      TypeError: for a table dtype outside `COLUMN_DTYPES`.
    """
    if array.dtype not in COLUMN_DTYPES:
      raise TypeError(f"InstanceColumns: no scatter / gather for dtype {array.dtype} (COLUMN_DTYPES)")
    self.array = array
    self.columns: Ids[NColumn] = np.asarray(columns, np.int32)
    self.names = tuple(names)
    # The columns on the device (one placeholder entry when there is none: no empty array).
    host = self.columns if len(self.columns) else np.zeros(1, np.int32)
    self._columns = wp.array(host, dtype=int, device=array.device)

  @property
  def shape(self) -> tuple[int, int]:
    """(nworld, len(columns))."""
    return (self.array.shape[0], len(self.columns))

  def numpy(self) -> AnyHostArray:
    """(nworld, len(columns), ...) values (a host read)."""
    device = self.array.device
    out = wp.empty(self.shape, dtype=self.array.dtype, device=device)
    if len(self.columns):
      wp.launch(_gather, dim=self.shape, inputs=[self.array, self._columns], outputs=[out], device=device)
    return host_copy(out)

  def assign(self, values: AnyDeviceArray | AnyHostArray) -> None:
    """Writes (nworld or 1, len(columns), ...) values (NumPy ones may broadcast to that shape).

    Raises:
      ValueError: for a Warp array of another dtype, device or shape.
    """
    if not len(self.columns):
      return
    device = self.array.device
    source = self._checked(values) if isinstance(values, wp.array) else self._uploaded(values)
    wp.launch(_scatter, dim=self.shape, inputs=[source, self._columns], outputs=[self.array], device=device)

  def _checked(self, values: AnyDeviceArray) -> AnyDeviceArray:
    """`values` when it is a (nworld or 1, ncolumn) array of the table's dtype and device."""
    a = self.array
    same = values.dtype == a.dtype and values.device == a.device
    if same and tuple(values.shape[1:]) == (len(self.columns),) and values.shape[0] in (1, a.shape[0]):
      return values
    raise ValueError(f"InstanceColumns.assign needs a (nworld or 1, {len(self.columns)}) {a.dtype} array on {a.device}")

  def _uploaded(self, values: AnyHostArray) -> AnyDeviceArray:
    """NumPy `values` broadcast to (nworld, ncolumn, ...) on the table's device (flat elements,
    e.g. 9 floats per mat33, are reshaped; (ncolumn, 3) vec3 values are every world's)."""
    inner = _inner_shape(self.array.dtype)
    v = np.asarray(values)
    if inner and v.shape[-len(inner) :] != inner:
      shape: tuple[int, ...] = (*v.shape[:-1], *inner)
      v = v.reshape(shape)  # flat elements
    full = np.ascontiguousarray(np.broadcast_to(v, self.shape + inner))
    return wp.array(full, dtype=self.array.dtype, device=self.array.device)


@final
class LiveCameras:
  """The mounted cameras' "camera.fovy" / "camera.intrinsics" from the binding's live
  scene-camera tables (`Binding.cameras`: MuJoCo's `m.cam_fovy` / `m.cam_intrinsic`, batched per
  world or edited in place), gathered every frame into Renderer-owned (rows, ncam) tables that
  start as the rig's defaults (free cameras keep theirs). One launch per field and frame (two
  with free cameras beside mounted ones); a declared per-world field wins over them.

  Attributes:
    defaults: field -> the rig's (1, ncam) table.
    tables: field -> the gathered (rows, ncam) table of the last `write` (rows: the live table's).
  """

  def __init__(self, defaults: Mapping[str, AnyDeviceArray], mount: Ids[int]) -> None:
    """The gather of the rig cameras mounted on scene cameras `mount` (ncam,) (-1: free)."""
    self.defaults = dict(defaults)
    mount = np.asarray(mount, np.int32)
    device = next(iter(self.defaults.values())).device
    rig = np.flatnonzero(mount >= 0).astype(np.int32)
    self._all_mounted = len(rig) == len(mount)
    self._scene_cols = wp.array(mount[rig], dtype=int, device=device)
    self._rig_cols = wp.array(rig, dtype=int, device=device)
    self.tables: dict[str, AnyDeviceArray] = {}
    self._gathered: dict[str, AnyDeviceArray] = {}

  def write(self, live: Mapping[str, AnyDeviceArray]) -> None:
    """Gathers the mounted columns of each live table (device work; a table of another row count
    than the last allocates its buffers, once)."""
    for field, source in live.items():
      default = self.defaults.get(field)
      if default is None:
        continue
      table, gathered = self._buffers(field, default, int(source.shape[0]))
      dim = gathered.shape
      wp.launch(_gather, dim=dim, inputs=[source, self._scene_cols], outputs=[gathered], device=source.device)
      if gathered is not table:
        wp.launch(_scatter, dim=dim, inputs=[gathered, self._rig_cols], outputs=[table], device=source.device)

  def _buffers(self, field: str, default: AnyDeviceArray, rows: int) -> tuple[AnyDeviceArray, AnyDeviceArray]:
    """The (rows, ncam) table of `field` and the (rows, nmounted) gather target (the table
    itself when every camera is mounted)."""
    table = self.tables.get(field)
    if table is None or table.shape[0] != rows:
      values = np.repeat(host_copy(default)[:1], rows, axis=0)
      table = self.tables[field] = wp.array(values, dtype=default.dtype, device=default.device)
      self._gathered[field] = (
        table if self._all_mounted else wp.empty((rows, self._scene_cols.shape[0]), dtype=default.dtype, device=default.device)
      )
    return table, self._gathered[field]


def _inner_shape(dtype: type) -> tuple[int, ...]:
  """The NumPy trailing shape of one element of `dtype` (() for scalars, (3,) for vec3, ...).

  Warp has no public accessor: its vector / matrix types carry their shape as `_shape_`.
  """
  shape = getattr(dtype, "_shape_", None)
  return tuple(shape) if shape else ()


def _check_overridable(field: str) -> None:
  """Raises ValueError for a pose or an unknown per-world field."""
  if field in DERIVED_SLOTS:
    raise ValueError(f"{field} is derived per frame from {DERIVED_SLOTS[field]}: declare and write that")
  if field not in FIELDS:
    known = sorted(name for name, spec in FIELDS.items() if spec.declarable and name not in DERIVED_SLOTS)
    raise ValueError(f"unknown per-world field {field!r}; one of {known}")
  if not FIELDS[field].declarable:
    raise ValueError(f"{field} is a pose: write it through the simulator state or camera_pose")


def _panels_off(scene: GpuScene) -> wp.array[bool, [int, int]] | None:
  """The scene's "light.active" table with the emissive-panel lights off (None: no panel light)."""
  panels = scene.light_instance >= 0
  active = scene.tables.get("light.active")
  if not np.any(panels) or active is None:
    return None
  values = host_copy(active).copy()
  values[:, panels] = False
  return wp.array(values, dtype=bool, device=active.device)


@final
class PerWorldTables:
  """The per-world tables of a Renderer (see the module docstring) and its own slot buffers.

  Attributes:
    overrides: declared field -> its (nworld, n) table (wins over the scene / binding value).
    starts: declared field or derived slot -> its first row as declared (`keep_starts`).
    defaults: the values the renderer gives (`renderer_defaults`), written in place by it.
    placeholders: the values of the fields the scene leaves out (`placeholders`).
    poses: the renderer's pose buffers of per-world instances (pose-writing bindings).
    visible: the (nworld, nvisible) "instance.visible" table by `Layout.visible_slot` (None when
      not declared).
    shared_table: the shared pose table of a compact layout ("shared.pos", "shared.rot").
    panels_off: the scene's "light.active" with its emissive-panel lights off
      (`lighting.emissive_lights`; None without panel lights).
    carried_lights: the lights that follow their emissive instance (`CarriedLights`; None: every
      one is where the scene has it).
    derived: the declared derived fields (`derived_fields.py`; their emission tint maps).
  """

  def __init__(  # noqa: PLR0913  # keyword-only: the tables of `build`
    self,
    *,
    nworld: int,
    layout: sharing.Layout,
    names: Sequence[str],
    defaults: Slots,
    placeholders: Slots,
    poses: PoseBuffers | None,
    visible: wp.array[int, [int, int]] | None,
    derived: DerivedTables,
  ) -> None:
    """No override yet (`declare` adds them)."""
    self.nworld = nworld
    self.mapped_diffuse = False
    self.derived = derived
    self.layout = layout
    self.names = tuple(names)
    self.defaults = defaults
    self.placeholders = placeholders
    self._no_ambient = wp.zeros_like(defaults["ambient"])
    self.poses = poses
    self.visible = visible
    self.overrides: dict[str, AnyDeviceArray] = {}
    self.starts: dict[str, AnyDeviceArray] = {}
    # The column views `get` made, by (field, patterns) (`bind` replaces a table: cleared).
    self._views: dict[tuple[str, object], InstanceColumns] = {}
    self.shared_table: tuple[wp.array[wp.vec3, [int]], wp.array[wp.mat33, [int]]] | None = None
    self.panels_off: wp.array[bool, [int, int]] | None = None
    self.live_cameras: LiveCameras | None = None
    self.carried_lights: CarriedLights | None = None
    # The per-world instance colors with the binding's hiding (`write_colors`; None: not
    # declared, or a binding that hides nothing) and the frame's slots it replaces.
    self.shown_color: wp.array[wp.vec4, [int, int]] | None = None
    # The per-world material colors without glass (`write_colors`; None: not declared, or no glass).
    self.glass_off_color: wp.array[wp.vec4, [int, int]] | None = None
    self.composed: dict[str, AnyDeviceArray] = {}
    self._version: int = 0
    self._frame_cache: tuple[tuple[object, ...], tuple[object, ...], Frame] | None = None

  def _bump_version(self) -> None:
    """Invalidates the steady-state `frame()` cache when overrides or composed slots change."""
    self._version += 1
    self._frame_cache = None

  @staticmethod
  def build(  # noqa: PLR0913  # keyword-only
    scene: GpuScene,
    *,
    nworld: int,
    layout: sharing.Layout,
    names: Sequence[str],
    declared: frozenset[str],
    defaults: Slots,
    mount: Ids[int],
  ) -> PerWorldTables:
    """The tables of a renderer of `scene` on the scene's device: its binding's pose buffers
    (`Binding.allocate`), the shared pose table (compact layouts), the visibility table
    (declared), the panel switch, the derived fields' (`declared`: the per-world fields; `names`:
    the instance names), the live camera tables of the cameras that are scene cameras `mount`
    (ncam,) as authored (-1: none; `LiveCameras`, when the binding has live ones)."""
    binding = scene.binding
    dev = scene.device
    visible = wp.ones((nworld, layout.nvisible), dtype=int, device=dev) if layout.nvisible else None
    poses = binding.allocate(nworld, layout.columns, device=dev)
    derived = DerivedTables(scene, declared)
    t = PerWorldTables(
      nworld=nworld,
      layout=layout,
      names=names,
      defaults=defaults,
      placeholders=placeholders(scene, nworld),
      poses=poses,
      visible=visible,
      derived=derived,
    )
    t.mapped_diffuse = "material.base_diffuse_roughness" in declared and bool(
      declared & {"material.texture", "material.tex_affine"}
    )
    if layout.compact:
      k = max(len(layout.shared), 1)
      pos, rot = wp.zeros(k, dtype=wp.vec3, device=dev), wp.zeros(k, dtype=wp.mat33, device=dev)
      t.shared_table = (pos, rot)
      if len(layout.shared):
        binding.write_shared(layout.shared, pos=pos, rot=rot, sim=None)
    t.panels_off = _panels_off(scene)
    t.carried_lights = CarriedLights.of(scene, layout, nworld, t.shared_poses())
    if "instance.color" in declared and binding.hides_by_color:
      t.shown_color = wp.zeros((nworld, scene.ninstance), dtype=wp.vec4, device=dev)
    if "material.base_color" in declared and scene.glass_off is not None:
      t.glass_off_color = wp.zeros((nworld, scene.nmaterial), dtype=wp.vec4, device=dev)
    if np.any(np.asarray(mount) >= 0) and binding.cameras(None):
      t.live_cameras = LiveCameras({field: defaults[field] for field in ("camera.fovy", "camera.intrinsics")}, mount)
    return t

  def shared_poses(self) -> tuple[wp.array[wp.vec3, [int]], wp.array[wp.mat33, [int]]]:
    """The shared instances' poses of a compact layout (a placeholder without shared instances)."""
    return self.shared_table or (self.placeholders["shared.pos"], self.placeholders["shared.rot"])

  def write_lights[S](self, scene: GpuScene[S], sim: S | None) -> None:
    """Places the lights that follow their instance at the call's poses (`carried_lights`)."""
    if self.carried_lights is not None and self.poses is not None:
      self.carried_lights.write({**scene.tables, **scene.binding.slots(sim)}, self.poses, self.shared_poses())

  def scene_slots[S](self, scene: GpuScene[S], sim: S | None, *, emissive_lights: bool, glass: bool) -> Slots:
    """The slots of a call without the per-world overrides (scene tables < binding < own
    buffers); `glass`: `scene_tables`."""
    slots: Slots = {**scene_tables(scene, glass=glass), **scene.binding.slots(sim)}
    if self.poses is not None:
      slots["instance.pos"], slots["instance.rot"] = self.poses.pos, self.poses.rot
    if self.shared_table is not None:
      slots["shared.pos"], slots["shared.rot"] = self.shared_table
    if self.carried_lights is not None:
      slots.update(self.carried_lights.slots)
    if self.visible is not None:
      slots["instance.visible"] = self.visible
    if not emissive_lights and self.panels_off is not None:
      slots["light.active"] = self.panels_off
    if self.derived.emission_maps is not None:
      slots["material.texture"], slots["material.tex_affine"] = self.derived.emission_maps
    slots.update(self.derived.material_inputs())
    return slots

  def instance_material[S](self, scene: GpuScene[S], sim: S | None) -> AnyDeviceArray | None:
    """The call's `instance.material` table (the per-world one when declared; None: none)."""
    over = self.overrides.get("instance.material")
    if over is not None:
      return over
    return self._slot_table(scene, scene.binding.slots(sim), "instance.material")

  def write_colors[S](self, scene: GpuScene[S], sim: S | None, *, glass: bool) -> None:
    """The call's per-world colors with what hides instances applied: the binding's hiding
    (`shown_color`: the pooled objects a world does not show stay hidden whatever the table says),
    when it serves colors this call, and without `glass` the clear glass' (`GlassOff`)."""
    composed: dict[str, AnyDeviceArray] = {}
    live = None if self.shown_color is None else scene.binding.slots(sim).get("instance.color")
    if self.shown_color is not None and live is not None:
      inputs = [self.overrides["instance.color"], live]
      wp.launch(_keep_hidden, dim=self.shown_color.shape, inputs=inputs, outputs=[self.shown_color], device=scene.device)
      composed["instance.color"] = self.shown_color
    if self.glass_off_color is not None and scene.glass_off is not None and not glass:
      out = self.glass_off_color
      inputs = [self.overrides["material.base_color"], scene.glass_off.factor]
      wp.launch(_glass_off, dim=out.shape, inputs=inputs, outputs=[out], device=scene.device)
      composed["material.base_color"] = out
    if composed.keys() != self.composed.keys():
      self.composed = composed
      self._bump_version()

  def _slot_table[S](self, scene: GpuScene[S], live: Slots, field: str) -> AnyDeviceArray | None:
    """The call's table of slot `field`: the colors with the binding's hiding (`write_colors`),
    the per-world one when declared, else the binding's `live` slot, else the scene's (None:
    none)."""
    over = self.composed[field] if field in self.composed else self.overrides.get(field)
    if over is not None:
      return over
    return live.get(field, scene.tables.get(field))

  def renderer_field(self, field: str) -> AnyDeviceArray:
    """The table of field `field` a frame reads when the renderer gives its default
    (`FieldSpec.from_settings`): the per-world one, else the live scene cameras' (`LiveCameras`),
    else the default row."""
    live = self.live_cameras.tables if self.live_cameras is not None else {}
    return self.overrides.get(field, live.get(field, self.defaults[field]))

  def frame(self, slots: Slots, *, env_lit: bool) -> Frame:
    """The arrays of a call (`frame.Frame`), `slots` those of its scene and binding (`scene_slots`).
    The previous result while every array is the same object (a steady state)."""
    live = self.live_cameras.tables if self.live_cameras is not None else {}
    cache_key: tuple[object, ...] = (
      self._version,
      env_lit,
      id(live.get("camera.fovy")),
      id(live.get("camera.intrinsics")),
      tuple((name, id(arr)) for name, arr in slots.items()),
    )
    cached = self._frame_cache
    if cached is not None and cached[0] == cache_key:
      return cached[2]
    # The environment is the ambient term of the scenes it lights.
    ambient = {"ambient": self._no_ambient} if env_lit else {}
    arrays = {**self.placeholders, **self.defaults, **ambient, **live, **slots, **self.overrides, **self.composed}
    out = construct_named(Frame, {attribute: arrays.get(name) for name, attribute in ATTRIBUTES.items()})
    self._frame_cache = (cache_key, tuple(slots.values()), out)
    return out

  def declare(self, field: str, *, scene_slots: Slots, env_lit: bool) -> AnyDeviceArray:
    """Allocates the per-world table of `field`, starting as its current value.

    Raises:
      ValueError: for an unknown or pose field, or a slot the scene does not have (a material field
        of a scene without materials, a light field of one without lights).
    """
    _check_overridable(field)
    materials = scene_slots.get("material.base_color")
    if field.startswith("material.") and materials is not None and not materials.shape[1]:
      raise ValueError(f'{field} varies nothing: the scene has no materials (its colors are "instance.color")')
    lights = scene_slots.get("light.color")
    if field.startswith("light.") and lights is not None and not lights.shape[1]:
      sky = ": its light is the environment map, vary env=['intensity', 'yaw'] instead" if env_lit else ""
      raise ValueError(f"{field} varies nothing: the scene has no lights{sky}")
    if field in DERIVED_FIELDS:
      return self._declare_derived(field, scene_slots)
    if not FIELDS[field].from_settings:
      base = scene_slots.get(field)
      if field == "material.base_diffuse_roughness" and (base is None or base.shape[1] == 0):
        if materials is None:
          raise ValueError("diffuse roughness requires prepared material rows")
        array = wp.zeros((self.nworld, materials.shape[1]), dtype=float, device=materials.device)
        self.overrides[field] = array
        self._bump_version()
        return array
      if base is None:
        live = " (here it follows the simulator's state: randomise it there, e.g. MuJoCo's batched m.light_pos / m.light_dir)"
        raise ValueError(f"{field} is not available on this scene" + (live if field in _SIMULATOR_LIGHT else ""))
    else:
      base = self._no_ambient if field == "ambient" and env_lit else self.defaults[field]
    array = self.overrides[field] = self._rows(
      base, extra_texture_role=self.mapped_diffuse and field in {"material.texture", "material.tex_affine"}
    )
    if field == "instance.material" and self.derived.select_shading:
      self._declare_slot(SHADING_SLOT, scene_slots)
    self._bump_version()
    return array

  def declare_live(self, scene_slots: Slots) -> None:
    """After the declared fields: the slots derived from the binding's live inputs
    (`derived_fields.reads_shininess`: the roughness from MuJoCo's batched shininess)."""
    if self.derived.shininess:
      self._declare_slot(SHININESS_SLOT, scene_slots)

  def keep_starts(self) -> None:
    """After every declaration, before the user's first write: keeps the first row of each table."""
    self.starts = {field: wp.clone(table[:1]) for field, table in self.overrides.items()}

  def _rows(self, base: AnyDeviceArray, *, extra_texture_role: bool = False) -> AnyDeviceArray:
    """A (nworld, ...) copy of the scene's `base` table: one row repeated, nworld rows as they
    are, K rows (1 < K < nworld: MuJoCo Warp's batched model) tiled as world % K, as the
    kernels read them; more rows than worlds would discard authored worlds, none leaves a world
    without values (both raise, before any read-back)."""
    if not 0 < base.shape[0] <= self.nworld:
      raise ValueError(f"per-world source needs 1 to {self.nworld} world rows; got {base.shape[0]}")
    values = host_copy(base)
    if extra_texture_role and base.shape[2] == NTEXROLE:
      if base.dtype is wp.int32:
        expanded = np.full((base.shape[0], base.shape[1], NOPENPBR_TEXROLE), -1, np.int32)
      elif base.dtype is tex_affine:
        expanded = np.tile(TEX_IDENTITY, (base.shape[0], base.shape[1], NOPENPBR_TEXROLE, 1, 1))
      else:
        raise TypeError("optional texture roles require int32 ids or tex_affine rows")
      expanded[:, :, :NTEXROLE] = values
      values = expanded
    if values.shape[0] != self.nworld:
      values = values[np.arange(self.nworld) % values.shape[0]]
    return wp.array(np.ascontiguousarray(values), dtype=base.dtype, device=base.device)

  def ranges(self) -> list[Range]:
    """The valid values of every declared table (`FieldSpec.limits`), for the validation. Not the
    derived slots': the validation checks the inputs they come from."""
    ranges = []
    for field, table in self.overrides.items():
      limits = FIELDS[field].limits
      if limits is not None and table.size and field not in self.derived.slots:
        ranges.append(Range(field, _components(table), *limits))
    return ranges

  def bind(self, field: str, array: AnyDeviceArray) -> bool:
    """Makes caller storage `array` the declared appearance / environment table of `field`
    (nothing copied or read); whether it replaced the table (False: already bound).

    Raises:
      ValueError: for a geometry or undeclared field, a column view, or an array of another
        shape, dtype or device, or not contiguous.
    """
    if field in sharing.FIELD_GROUP:
      raise ValueError("bind_per_world does not replace geometry storage; write the declared geometry views in place")
    _check_overridable(field)
    current = self.get(field, None)
    if isinstance(current, InstanceColumns):
      raise ValueError("bind_per_world requires a complete appearance or environment table")
    if array.shape != current.shape or array.dtype != current.dtype or array.device != current.device:
      raise ValueError(f"bind_per_world({field!r}) needs shape {current.shape}, dtype {current.dtype} on {current.device}")
    if not array.is_contiguous:
      raise ValueError("bind_per_world requires contiguous storage")
    if current is array:
      return False
    self.overrides[field] = array
    self.derived.bind(field, array)
    self._views.clear()
    self._bump_version()
    return True

  def _declare_slot(self, d: DerivedSlot, scene_slots: Slots) -> None:
    """Allocates derived slot `d` once (shared by material selection and the derived fields'
    inputs)."""
    if d.slot in self.overrides:
      return
    base = scene_slots.get(d.slot)
    if base is None and d.slot == "instance.shading":  # MuJoCo has no initial shading bits.
      base = wp.zeros((1, len(self.names)), dtype=int, device=self.derived.device)
    if base is None:
      raise ValueError(f"derived {d.slot} is not available on this scene")
    self.overrides[d.slot] = self._rows(base)
    self.derived.add_slot(d, self.overrides[d.slot], base)
    self._bump_version()

  def _declare_derived(self, field: str, scene_slots: Slots) -> AnyDeviceArray:
    """The user table of derived `field`, after the (nworld, n) tables of the slots it feeds."""
    for d in derived_fields.slots_of(field):
      self._declare_slot(d, scene_slots)
    array = self.overrides[field] = self.derived.declare(field, self.nworld)
    self._bump_version()
    return array

  def get(self, field: str, instances: sharing.Patterns | None) -> AnyDeviceArray | InstanceColumns:
    """`Renderer.per_world.columns(field, instances)` (see its docstring). A column view is made
    once per (field, patterns) and kept (its device column ids are allocated and uploaded once:
    a training loop may ask for it every step).

    Raises:
      ValueError: for an undeclared field, or instances given for a non-instance field.
    """
    patterns = (instances,) if instances is None or isinstance(instances, (str, int, np.integer)) else tuple(instances)
    key = (field, patterns)
    view = self._views.get(key)
    if view is None:
      view = self._get(field, instances)
      if isinstance(view, InstanceColumns):
        self._views[key] = view
    return view

  def _get(self, field: str, instances: sharing.Patterns | None) -> AnyDeviceArray | InstanceColumns:
    """`get`, uncached."""
    if field in sharing.FIELD_GROUP:
      return self._geometry(field, instances)
    array = self.overrides.get(field) if field not in DERIVED_SLOTS and field not in self.derived.slots else None
    if array is None:
      _check_overridable(field)
      raise ValueError(f"per_world[{field!r}]: not declared; {_declare_hint(field)}")
    if instances is None:
      return array
    if not field.startswith("instance."):
      raise ValueError(f"per_world.columns({field!r}, instances): only instance fields take instances")
    idx = np.flatnonzero(sharing.match(self.names, instances, f"per_world.columns({field!r})"))
    return InstanceColumns(array, idx.astype(np.int32), [self.names[int(i)] for i in idx])

  def _geometry(self, field: str, instances: sharing.Patterns | None) -> AnyDeviceArray | InstanceColumns:
    """The per-world geometry table of `field` (instances' poses, sizes, meshes, visibility)."""
    if field == "instance.visible":
      return self._visible(instances)
    layout = self.layout
    mask = (
      np.ones(len(self.names), bool)
      if instances is None
      else sharing.match(self.names, instances, f"per_world.columns({field!r})")
    )
    sharing.check_request(layout, self.names, field=field, mask=mask)
    idx = np.flatnonzero(mask)
    names = [self.names[int(i)] for i in idx]
    cols = np.asarray(layout.pose_slot, np.int64)[idx] if layout.compact else idx
    if field in ("instance.pos", "instance.rot"):
      array = self._pose_table(field, idx)
    else:
      array = self.overrides.get(field)
      if array is None:
        raise ValueError(f"per_world[{field!r}]: not declared; {_declare_hint(field)}")
      cols = idx
    if instances is None:
      return array
    return InstanceColumns(array, np.asarray(cols, np.int32), names)

  def _visible(self, instances: sharing.Patterns | None) -> InstanceColumns:
    """The visibility columns of the matched instances (default: every declared one)."""
    field = "instance.visible"
    if self.visible is None:
      raise ValueError(f"per_world[{field!r}]: not declared; {_declare_hint(field)}")
    slot = self.layout.visible_slot
    mask = slot >= 0 if instances is None else sharing.match(self.names, instances, f"per_world.columns({field!r})")
    sharing.check_request(self.layout, self.names, field=field, mask=mask)
    idx = np.flatnonzero(mask)
    return InstanceColumns(self.visible, slot[idx].astype(np.int32), [self.names[int(i)] for i in idx])

  def _pose_table(self, field: str, idx: np.ndarray[[int], np.dtype[np.intp]]) -> AnyDeviceArray:
    """The renderer's position / rotation buffer of static per-world instances `idx`.

    Raises:
      ValueError: for poses that come from the simulator state.
    """
    if self.poses is None:
      raise ValueError(
        f"per_world.columns({field!r}): this scene's poses come from the simulator state (MuJoCo: declare the "
        "geom with PerWorld(pose=[...]) and write d.geom_xpos / d.geom_xmat per world)"
      )
    moved = idx[self.layout.dynamic[idx]]
    if len(moved):
      listed = ", ".join(repr(self.names[int(i)]) for i in moved[:5])
      raise ValueError(f"per_world.columns({field!r}): {listed} {'is' if len(moved) == 1 else 'are'} posed by the simulator")
    return self.poses.pos if field == "instance.pos" else self.poses.rot


@final
class PerWorldView(Mapping[str, "AnyDeviceArray | InstanceColumns"]):
  """`Renderer.per_world`: the declared per-world tables by qualified field name, owned by the
  renderer and written in place (`r.per_world["material.base_color"].assign(colors)`).

  `view[field]` is the field's (nworld, n) table ("instance.visible": the columns of every
  declared instance); `columns(field, instances)` the columns of the instances matching
  `PerWorld` patterns. The keys are the declared tables (per-world poses: `columns`);
  `print(view)` lists them with their shapes. What each field holds: `PerWorldTables.get`.
  """

  def __init__(self, tables: PerWorldTables) -> None:
    """The view of a Renderer's `tables`."""
    self._tables = tables

  def __getitem__(self, field: str) -> AnyDeviceArray | InstanceColumns:
    """The table of `field` (KeyError for an undeclared or unknown field, with what to
    declare)."""
    t = self._tables
    if field in ("instance.size", "instance.mesh") and field in t.overrides:
      return t.overrides[field]  # the whole (nworld, ninstance) table, shared columns included
    try:
      return t.get(field, None)
    except ValueError as e:
      raise KeyError(str(e)) from e

  def columns(self, field: str, instances: sharing.Patterns | None = None) -> InstanceColumns:
    """The columns of instance field `field` of the instances matching `instances` (None: every
    declared one, for "instance.visible").

    Raises:
      ValueError: for an undeclared field, a non-instance field, or patterns matching nothing
        declared.
    """
    view = self._tables.get(field, instances)
    if not isinstance(view, InstanceColumns):
      raise ValueError(f"per_world.columns({field!r}): pass instance patterns (or use per_world[{field!r}])")
    return view

  def __iter__(self) -> Iterator[str]:
    """The declared fields, sorted."""
    t = self._tables
    names = set(t.overrides) - set(DERIVED_SLOTS) - set(t.derived.slots)
    return iter(sorted(names | ({"instance.visible"} if t.visible is not None else set())))

  def __len__(self) -> int:
    """How many fields are declared."""
    return sum(1 for _ in self)

  def __repr__(self) -> str:
    """The declared fields with their table shapes."""
    rows = ", ".join(f"{k!r}: {tuple(self[k].shape)}" for k in self)
    return f"PerWorldView({{{rows}}})"
