"""Scene files on the device, and the cheapest way to follow an edit of them (`UsdStage.update`)."""

from __future__ import annotations

import copy
import dataclasses
import os
import time
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any, final

import mujoco
import mujoco_warp as mjw
import numpy as np
import raywarp as rw
import raywarp.formats.gltf
import raywarp.formats.gltf.to_scene
import raywarp.formats.usd
import raywarp.integrations.mujoco
import warp as wp
from pxr import Sdf, Tf, Usd, UsdGeom, UsdLux, UsdShade
from raywarp.cache.paths import cache_dir
from raywarp.core.pipeline.upload.environment import cameras
from raywarp.scene.model.table import Table

type Stamp = tuple[int, int, int, int] | None  # None: no such file

# A path of a stage, whether USD composed it again, and the fields that changed.
type Change = tuple[Sdf.Path, bool, list[str]]

# The columns of each host table an object's place decides, those a plain value of a light or a material decides, and
# those that only point into others.
_PLACE = {"instances": "xform", "lights": "xform", "cameras": "xform", "environments": "rotation"}
_LIGHT = {"intensity", "exposure", "color", "color_temperature"}
_VALUES = {
  "lights": _LIGHT | {"radius", "width", "height", "length", "angle", "diffuse", "specular", "cone_angle", "cone_softness"},
  "environments": _LIGHT | {"illuminance"},
  "materials": {
    *("base_weight", "base_color", "base_metalness", "specular_weight", "specular_color", "specular_roughness", "specular_ior"),
    *("transmission_weight", "transmission_color", "coat_weight", "coat_roughness", "coat_ior"),
    *("emission_luminance", "emission_color", "tex_scale", "tex_bias"),
  },
}
_NUMBERS = {Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.Double, Sdf.ValueTypeNames.Color3f, Sdf.ValueTypeNames.Float3}
_POINTERS = ("mesh", "material", "prim", "body", "label", "segment", "instance", "texture")


@final
class Clock:
  """The seconds of each step since `start`."""

  def __init__(self) -> None:
    """Started."""
    self.start()

  def start(self) -> None:
    """Forgets the steps so far."""
    self.seconds: dict[str, float] = {}
    self._last = time.perf_counter()

  def step(self, name: str) -> None:
    """Counts the time since the last step for `name`."""
    now = time.perf_counter()
    self.seconds[name] = self.seconds.get(name, 0.0) + now - self._last
    self._last = now


class Reload(Exception):
  """The edit has no short cut: read the scene again."""


def stamps(files: Iterable[str]) -> dict[str, Stamp]:
  """What tells each file from an edited one: its times, size and inode."""

  def stamp(path: str) -> Stamp:
    try:
      s = os.stat(path)
    except OSError:
      return None
    return s.st_mtime_ns, s.st_ctime_ns, s.st_size, s.st_ino

  return {path: stamp(path) for path in files}


def _check_same_files(files: dict[str, Stamp]) -> None:
  """Checks that `files`, which were just read, are not half old and half new."""
  if stamps(files) != files:
    raise ValueError("the scene's files changed while they were read: render again")


@final
@dataclasses.dataclass
class Loaded:
  """A scene on the device.

  Attributes:
    gpu: the device scene.
    sim: the state its poses are read from (MuJoCo; None: a USD stage).
    files: every file it was read from, as it was just before.
    way: how it was made (`session.Answer.way`).
  """

  gpu: rw.GpuScene
  sim: mjw.Data | None
  files: dict[str, Stamp]
  way: str = "reload"


@final
class Mjcf:
  """An MJCF model at its initial state; any edit reads it again, which is fast."""

  def __init__(self, path: Path, device: wp.Device) -> None:
    """The model of file `path`; nothing is read yet."""
    self.path, self.device = path, device
    self.clock = Clock()

  def load(self) -> Loaded:
    """Reads the model."""
    files = stamps(mujoco.mju_getXMLDependencies(str(self.path)))
    mujoco.mj_clearCache(mujoco.mj_getCache())  # it compares file times in whole seconds
    model = mujoco.MjModel.from_xml_path(str(self.path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    self.clock.step("read")
    with wp.ScopedDevice(self.device):
      m, d = mjw.put_model(model), mjw.put_data(model, data)
      gpu = rw.integrations.mujoco.scene(model, m, d)
      wp.synchronize()
    self.clock.step("upload")
    _check_same_files(files)
    return Loaded(gpu, d, files)

  def update(self, before: Loaded) -> Loaded:
    """The scene after no edit.

    Raises:
      Reload: after any edit.
    """
    if stamps(before.files) != before.files:
      raise Reload("a file of the MJCF model changed")
    return dataclasses.replace(before, way="unchanged")


@final
class Gltf:
  """A glTF file; any edit reads it again, with the images and meshes that did not change."""

  def __init__(self, path: Path, device: wp.Device) -> None:
    """The scene of file `path`; nothing is read yet."""
    self.path, self.device = path, device
    self.clock = Clock()
    self.assets = rw.AssetCache()
    self.host: rw.Scene | None = None

  def load(self) -> Loaded:
    """Reads the file."""
    root = stamps([str(self.path)])
    builder = rw.formats.gltf.to_scene.read(self.path)
    files = stamps(builder.dependencies) | root
    self.clock.step("read")
    host = builder.build(previous=self.host)
    self.clock.step("build")
    _check_same_files(files)
    own = dataclasses.replace(host, report=copy.deepcopy(host.report))
    gpu = rw.upload(own, self.device, assets=self.assets)
    wp.synchronize_device(self.device)
    self.clock.step("upload")
    self.host = host
    return Loaded(gpu, None, files)

  def update(self, before: Loaded) -> Loaded:
    """The scene after no edit.

    Raises:
      Reload: after any edit.
    """
    if stamps(before.files) != before.files:
      raise Reload("a file of the glTF scene changed")
    return dataclasses.replace(before, way="unchanged")


@final
class UsdStage:
  """A USD stage: kept open to learn what an edit changed."""

  def __init__(self, path: Path, device: wp.Device) -> None:
    """The stage of file `path`; nothing is read yet."""
    self.path, self.device = path, device
    # USD then names the values an edit of a binary file changed, not only the file; it reads such files whole.
    Sdf.Layer.SetDetachedLayerRules(Sdf.Layer.DetachedLayerRules().IncludeAll())
    self.clock = Clock()
    self.assets = rw.AssetCache()
    self.host: rw.Scene | None = None  # as it is on the device
    self.builder: rw.SceneBuilder | None = None
    self.stage: Usd.Stage | None = None
    self.files: dict[str, Stamp] = {}  # of the last good read
    self.layers: dict[str, tuple[Stamp, Sdf.Layer]] = {}  # the USD files parsed, each as it was then

  def load(self) -> Loaded:
    """Reads the whole stage; the last scene gives the images, the meshes and the USD files that did not change."""
    self.stage = self.builder = None
    root = str(self.path)
    before = stamps({*self.files, root})
    self.layers = {path: kept for path, kept in self.layers.items() if before.get(path) == kept[0]}
    if held := {layer.realPath for layer in Sdf.Layer.GetLoadedLayers()} & (before.keys() - self.layers.keys()):
      raise RuntimeError(f"{min(held)} is open elsewhere in this process: USD would not read the file again")
    # USD skips a sublayer or reference it cannot parse: here a broken edit is an error.
    for path in before.keys() - self.layers.keys():
      if Usd.Stage.IsSupportedFile(path) and Path(path).is_file():
        self.layers[path] = before[path], _layer(path)
    stage = Usd.Stage.Open(root)
    builder = rw.formats.usd.read(stage, mdl_cache=cache_dir())  # as raywarp loads: MDL materials baked once
    self.clock.step("read")
    files = {path: before.get(path, stamp) for path, stamp in stamps({*builder.dependencies, root}).items()}
    host = builder.build(previous=self.host)
    self.clock.step("build")
    _check_same_files(files)
    gpu = self._upload(host)
    self.host, self.builder, self.files, self.stage = host, builder, files, stage
    used = {layer.realPath for layer in stage.GetUsedLayers()} & files.keys()
    self.layers = {path: (files[path], _layer(path)) for path in used}  # the stage's own list does not keep them open
    for error in stage.GetCompositionErrors():
      warnings.warn(str(error), stacklevel=2)
    return Loaded(gpu, None, files)

  def update(self, before: Loaded) -> Loaded:
    """The scene after no edit, one of texture files only, or one that only moved objects.

    Raises:
      Reload: for any other edit.
    """
    files = stamps(before.files)
    if files == before.files:
      return dataclasses.replace(before, way="unchanged")
    if self.host is None or self.stage is None or self.builder is None:
      raise Reload("the last read failed")
    changed = {path for path, stamp in files.items() if stamp != before.files[path]}
    layers = {layer.realPath: layer for layer in self.stage.GetUsedLayers()}
    if not changed & layers.keys():
      way, host = "textures", self._textures(self.host, self.builder, changed)
    elif changed <= layers.keys():
      changes = _parse_again(self.stage, [layers[path] for path in changed])
      self.layers |= {path: (files[path], _layer(path)) for path in changed}
      way, host = "moved", self._moved(self.host, self.stage, *_edited(self.stage, changes))
    else:
      raise Reload("layers and other files changed")
    if stamps(files) != files:
      raise Reload("the files changed again meanwhile")
    only_cameras = all(table is self.host.tables()[name] for name, table in host.tables().items() if name != "cameras")
    gpu = _with_cameras(before.gpu, host) if only_cameras else self._upload(host)
    self.clock.step("upload")
    self.host = host
    return Loaded(gpu, None, files, way)

  def _upload(self, host: rw.Scene) -> rw.GpuScene:
    """`host` on the device; the upload adds to a copy of its report, as `host` is uploaded again."""
    own = dataclasses.replace(host, report=copy.deepcopy(host.report))
    self.clock.step("read")
    gpu = rw.upload(own, self.device, assets=self.assets)
    wp.synchronize_device(self.device)
    self.clock.step("upload")
    return gpu

  def _textures(self, host: rw.Scene, builder: rw.SceneBuilder, changed: set[str]) -> rw.Scene:
    """`host` with the changed image files decoded again."""
    if other := sorted(changed - set(host.images.paths.tolist())):
      raise Reload(f"{Path(other[0]).name} is not a plain texture")
    if any(name.startswith("mdl.") or name == "mtlx.generated" for name in host.report.counts):
      raise Reload("the stage has materials baked from textures")
    if any(material.displacement is not None for material in builder.materials):
      raise Reload("the stage has displacement maps")
    self.clock.step("read")
    new = builder.build(previous=host)
    self.clock.step("build")
    values = {column: getattr(host.materials, column) for column in _VALUES["materials"]}  # edited since the last full read
    materials = dataclasses.replace(new.materials, **values)
    return dataclasses.replace(host, images=new.images, textures=new.textures, materials=materials, meta=new.meta)

  def _moved(self, host: rw.Scene, stage: Usd.Stage, prims: list[Sdf.Path], looks: set[str]) -> rw.Scene:
    """`host` with the new places and values of `prims` and of the materials `looks`, read from a stage of these alone."""
    views = [stage.GetPrimAtPath(p) for p in prims]
    only_cameras = not looks and all(prim.IsA(UsdGeom.Camera) and not prim.GetAllChildren() for prim in views)
    if not only_cameras and any("[" in path for path in host.instances.paths.tolist()):
      raise Reload("the stage has point instancers")
    names, shown = _paths(host, "materials", stage), _paths(host, "instances", stage)
    users = {names[row]: path for row, path in zip(host.instances.material.tolist(), shown, strict=True) if row >= 0}
    whole = [_outer_instance(stage, look) for look in looks]
    views += [prim for prim in map(stage.GetPrimAtPath, whole) if prim.IsInstance()]
    mask = Usd.StagePopulationMask([*prims, *_shared_materials(views), *whole, *(users[p] for p in looks if p in users)])
    part = Usd.Stage.OpenMasked(stage.GetRootLayer(), mask)
    part.ExpandPopulationMask()  # their materials
    builder = rw.formats.usd.read(part, mdl_cache=cache_dir())
    self.clock.step("read")
    known = () if self.builder is None else self.builder.materials
    if looks and any(material.displacement is not None for material in (*known, *builder.materials)):
      raise Reload("the stage has displacement")
    new = builder.build(previous=host)
    self.clock.step("build")
    tables: dict[str, Any] = {}  # as `dataclasses.replace` takes them
    for name in ("cameras",) if only_cameras else (*_PLACE, "materials"):
      old_table, new_table = host.tables()[name], new.tables()[name]
      old_paths, new_paths = _paths(host, name, stage), _paths(new, name, part)
      edited = looks if name == "materials" else {str(p) for p in prims}
      rows = sorted((i for i, path in enumerate(old_paths) if _under(path, edited)), key=old_paths.__getitem__)
      picks = sorted((i for i, path in enumerate(new_paths) if _under(path, edited)), key=new_paths.__getitem__)
      if [old_paths[i] for i in rows] != [new_paths[i] for i in picks]:
        raise Reload("the edited objects are not the same ones")
      if name == "instances":
        _check_same_things(host, new, rows, picks)
      if name in ("environments", "materials"):
        _check_same_textures(host, new, name, rows, picks)
      tables[name] = _with_rows(name, old_table, rows, new_table, picks)
    return dataclasses.replace(host, **tables)


def _with_rows[T: Table](name: str, old: T, rows: list[int], new: Table, picks: list[int]) -> T:
  """The host table `old` with the places and values that `picks` of `new` have in its `rows`.

  Raises:
    Reload: when another column changed, or a value became zero or was.
  """
  columns: dict[str, np.ndarray] = {}
  for column in old.SCHEMA.keys() - {*_POINTERS, "tex", "extras"}:
    was, now = getattr(old, column)[rows], getattr(new, column)[picks]
    if np.array_equal(was, now):
      continue
    if column in _VALUES.get(name, ()):
      if any(np.any(a) != np.any(b) for a, b in zip(was, now, strict=True)):
        raise Reload(f"{name}.{column} becomes zero, or was")  # it may turn a feature of the scene on or off
    elif column != _PLACE.get(name):
      raise Reload(f"the edit changes {name}.{column}")
    columns[column] = np.array(getattr(old, column))
    columns[column][rows] = now
  return dataclasses.replace(old, **columns) if columns else old


def _under(path: str, prims: set[str]) -> bool:
  """Whether `path` is one of `prims` or below one."""
  while path and path not in prims:
    path = path.rpartition("/")[0]
  return bool(path)


def _check_same_textures(host: rw.Scene, new: rw.Scene, name: str, rows: list[int], picks: list[int]) -> None:
  """Checks that rows of the materials or environments read the same images the same way and have the same rarer values."""

  def used(scene: rw.Scene, row: int) -> list[object]:
    table: Any = scene.tables()[name]
    ids = table.tex[row].tolist() if name == "materials" else [table.texture[row]]
    found: list[object] = []
    look = scene.textures
    for k in ids:
      found.append((scene.images.digest[look.image[k]].tobytes(), look.colorspace[k], *look.wrap[k]) if k >= 0 else None)
    if name == "materials" and (extra := table.extras[row]) >= 0:
      extras = scene.material_extras
      if row in extras.tex_material:
        raise Reload("the material has more textures")
      found += [getattr(extras, c)[extra].tolist() for c in extras.SCHEMA if not c.startswith(("tex", "uv_"))]
    return found

  if any(used(host, i) != used(new, k) for i, k in zip(rows, picks, strict=True)):
    raise Reload(f"the edit changes a texture or a rarer value of the {name}")


def _shared_materials(prims: list[Usd.Prim]) -> set[Sdf.Path]:
  """The materials of the instances in `prims`: USD does not follow the bindings inside of an instance."""
  found: set[Sdf.Path] = set()
  for root in prims:
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
      if prim.IsInstanceProxy():
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if material:
          found.add(material.GetPath())
  return found


def _with_cameras(gpu: rw.GpuScene, host: rw.Scene) -> rw.GpuScene:
  """`gpu` with the places of the cameras of `host`, which else is the same scene."""
  views = cameras(host, copy.deepcopy(host.report))
  places = {
    "camera.pos": wp.array(views.pos[None], dtype=wp.vec3, device=gpu.device),
    "camera.rot": wp.array(views.rot[None], dtype=wp.mat33, device=gpu.device),
  }
  return dataclasses.replace(gpu, tables={**gpu.tables, **places})


def _layer(path: str) -> Sdf.Layer:
  """The USD file `path`.

  Raises:
    ValueError: when it cannot be read; it names the file.
  """
  try:
    layer = Sdf.Layer.FindOrOpen(path)
  except Tf.ErrorException as error:
    reasons = [str(e.commentary).strip("'\n") for e in error.args]
    raise ValueError(f"{path} cannot be read: {'; '.join(reasons)}") from None
  if layer is None:
    raise ValueError(f"{path} cannot be read")
  return layer


def _parse_again(stage: Usd.Stage, layers: list[Sdf.Layer]) -> list[Change]:
  """Reads the edited `layers` of `stage` again; what USD says that changed."""
  changes: list[Change] = []

  def listen(notice: Usd.Notice.ObjectsChanged, _: Usd.Stage) -> None:
    changes.extend((path, True, []) for path in notice.GetResyncedPaths())
    changes.extend((path, False, notice.GetChangedFields(path)) for path in notice.GetChangedInfoOnlyPaths())

  key = Tf.Notice.Register(Usd.Notice.ObjectsChanged, listen, stage)
  try:
    if not all(layer.Reload(force=True) for layer in layers):
      raise Reload("a layer could not be read")
  except Tf.ErrorException:
    raise Reload("a layer could not be read") from None
  finally:
    key.Revoke()
  return changes


def _edited(stage: Usd.Stage, changes: list[Change]) -> tuple[list[Sdf.Path], set[str]]:
  """The prims of which `changes` names a place, or a number of a light, and the materials of which it names a number.

  Raises:
    Reload: when it names anything else.
  """
  prims: dict[Sdf.Path, None] = {}
  looks: set[str] = set()
  for path, resynced, fields in changes:
    if not resynced and not fields:
      continue  # nothing of its own changed: USD names the root and every instance on each edit
    prim = stage.GetPrimAtPath(path.GetPrimPath())
    if not path.IsPropertyPath() or not prim:
      raise Reload(f"{path} changed")
    attribute = prim.GetAttribute(path.name)
    number = (
      path.name.startswith("inputs:")
      and bool(attribute)
      and attribute.GetTypeName() in _NUMBERS
      and not attribute.HasAuthoredConnections()
      and "connectionPaths" not in fields
    )
    look = prim
    while look and not look.IsA(UsdShade.Material):
      look = look.GetParent()
    if number and look and prim.IsA(UsdShade.Shader) and not prim.IsInstanceProxy():
      looks.add(str(_place(look)))
    elif prim.IsInPrototype() or prim.IsInstanceProxy():
      raise Reload(f"{path} is shared by instances")
    elif (path.name.startswith(("xformOp:", "xformOpOrder")) and prim.IsA(UsdGeom.Xformable)) or (
      number and prim.HasAPI(UsdLux.LightAPI) and not prim.IsA(UsdGeom.Gprim)
    ):
      prims[path.GetPrimPath()] = None
    else:
      raise Reload(f"{path} changed")
  if not prims and not looks:
    raise Reload("USD names no changed object")
  return Sdf.Path.RemoveDescendentPaths(list(prims)), looks


def _place(prim: Usd.Prim) -> Sdf.Path:
  """The path of `prim`; of one that instances share, the first it has in them: USD numbers what they share anew at each
  opening.

  Raises:
    Reload: when USD does not know all of them.
  """
  path = prim.GetPath()
  if not prim.IsInPrototype():
    return path
  root = path.GetPrefixes()[0]
  instances = prim.GetStage().GetPrimAtPath(root).GetInstances()
  if not all(instances):
    raise Reload("USD lost an instance")  # seen after a half-written file
  shown = [_place(i) for i in instances if not i.IsAbstract()]
  return path.ReplacePrefix(root, min(shown, default=root))


def _outer_instance(stage: Usd.Stage, path: str) -> Sdf.Path:
  """The outermost instance that holds the prim `path`; the prim itself when none does."""
  return next((p for p in Sdf.Path(path).GetPrefixes() if stage.GetPrimAtPath(p).IsInstance()), Sdf.Path(path))


def _paths(host: rw.Scene, table: str, stage: Usd.Stage) -> list[str]:
  """The prim path of each row of a host table, which `stage` was read into; of a material its `_place`."""
  if table == "instances":
    paths = host.instances.paths.tolist()
    return [paths[i] for i in host.instances.prim]
  names = {"lights": host.lights.paths, "environments": host.environments.paths, "cameras": host.cameras.names}
  if table == "materials":
    paths = host.materials.names.tolist()
    return [str(_place(stage.GetPrimAtPath(path))) if path.startswith("/__Prototype_") else path for path in paths]
  return names[table].tolist()


def _check_same_things(host: rw.Scene, new: rw.Scene, rows: list[int], picks: list[int]) -> None:
  """Checks that the moved instances still show the same meshes with the same materials."""
  if not rows:
    return  # a light or a camera
  old_mesh, new_mesh = host.instances.mesh[rows], new.instances.mesh[picks]
  shown = old_mesh >= 0
  same = np.array_equal(shown, new_mesh >= 0) and all(
    np.array_equal(getattr(host.meshes, c)[old_mesh[shown]], getattr(new.meshes, c)[new_mesh[shown]])
    for c in ("vert_num", "tri_num", "normal_num", "uv_num", "color_num", "aabb")
  )
  old_material, new_material = host.instances.material[rows], new.instances.material[picks]
  for column in host.materials.SCHEMA.keys() - {"tex", "extras"}:
    same &= np.array_equal(getattr(host.materials, column)[old_material], getattr(new.materials, column)[new_material])
  if not same:
    raise Reload("the move changes a mesh or a material")


def source(path: Path, device: wp.Device) -> Mjcf | Gltf | UsdStage:
  """The source of scene file `path`, by its suffix.

  Raises:
    ValueError: for a suffix that is not USD, glTF or MJCF.
  """
  if path.suffix.lower() in (".usd", ".usda", ".usdc", ".usdz"):
    return UsdStage(path, device)
  if path.suffix.lower() in (".gltf", ".glb"):
    return Gltf(path, device)
  if path.suffix.lower() in (".xml", ".mjcf"):
    return Mjcf(path, device)
  raise ValueError(f"{path.name}: not a USD, glTF or MJCF file")
