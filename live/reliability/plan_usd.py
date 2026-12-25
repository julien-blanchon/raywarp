"""The edits of a USD scene, chosen from what its camera sees.

The scene is a sublayer of a new root file, `live.usda`: an edit is written there, or into the file that holds the value."""

from __future__ import annotations

import dataclasses
import io
import itertools
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from reliability.files import Edit, Mirror
from reliability.sight import Sight

ROOT, TEXTURE = "live.usda", "live_added.png"
# Shader inputs that change what is seen.
_VALUE = re.compile(r"colou?r|albedo|tint|rough|metal|opacity|weight|specular|reflect|emiss|coat|transmission|diffuse", re.I)
_SHAPE = ("points", "size", "radius", "height")
_RASTER = (".png", ".jpg", ".jpeg", ".tga", ".bmp", ".tif", ".tiff")
TRIES = 4  # edits of one kind, until one shows


def write_root(mirror: Mirror, scene: Path) -> Path:
  """Writes `live.usda` beside `scene`, with its stage settings; its place among the originals."""
  old = Sdf.Layer.FindOrOpen(str(mirror.of(scene)))
  root = Sdf.Layer.CreateAnonymous(".usda")
  root.subLayerPaths.append(f"./{scene.name}")
  for key in old.pseudoRoot.ListInfoKeys():
    if key not in ("subLayers", "subLayerOffsets", "primChildren"):
      root.pseudoRoot.SetInfo(key, old.pseudoRoot.GetInfo(key))
  stage = Usd.Stage.Open(str(mirror.of(scene)))
  if not any(prim.HasAPI(UsdLux.LightAPI) for prim in stage.TraverseAll()):  # an object alone: nothing would show
    dome = Sdf.CreatePrimInLayer(root, "/LiveDome")
    dome.specifier, dome.typeName = Sdf.SpecifierDef, "DomeLight"
    Sdf.AttributeSpec(dome, "inputs:intensity", Sdf.ValueTypeNames.Float).default = 1.0
  path = scene.with_name(ROOT)
  root.Export(str(mirror.of(path)))
  return path


def _bytes(layer: Sdf.Layer, folder: Path) -> bytes:
  """The file `layer` would be saved as."""
  out = folder / f"export{Path(layer.realPath).suffix}"
  kind = Sdf.UsdFileFormat.GetUnderlyingFormatForLayer(layer) if out.suffix == ".usd" else ""
  layer.Export(str(out), args={"format": str(kind)} if kind else {})
  data = out.read_bytes()
  out.unlink()
  return data


class Planner:
  """Edits of one stage."""

  def __init__(self, mirror: Mirror, root: Path, sight: Sight, folder: Path) -> None:
    """Opens the stage of `root`; new files go to `folder`."""
    self.mirror, self.root, self.sight, self.folder = mirror, root, sight, folder
    self.stage = Usd.Stage.Open(str(mirror.of(root)))
    self.layer = self.stage.GetRootLayer()
    self.stage.SetEditTarget(self.layer)
    self.count = 0

  @property
  def seen(self) -> Iterator[tuple[Usd.Prim, np.ndarray]]:
    """The seen objects and their bounds. A prim ends when its file is read again (`saved`): each is looked up when asked."""
    for path, box in self.sight.objects:
      if prim := self.stage.GetPrimAtPath(path.split("[")[0]):
        yield prim, box

  def keep(self, data: bytes) -> str:
    """Stores the content of an edited file."""
    self.count += 1
    path = self.folder / f"edit{self.count}"
    path.write_bytes(data)
    return str(path)

  def saved(self, layer: Sdf.Layer) -> dict[str, str | None]:
    """The changed `layer` as a file of an edit; the layer is as before then."""
    name = str(self.mirror.original(Path(layer.realPath)))
    files: dict[str, str | None] = {name: self.keep(_bytes(layer, self.folder))}
    layer.Reload(force=True)
    return files

  def moves(self) -> Iterator[Edit]:
    """An object moved in the root file."""
    done: set[Sdf.Path] = set()
    for prim, box in self.seen:
      while prim.IsInstanceProxy():
        prim = prim.GetParent()
      if prim.GetPath() in done or not prim.IsA(UsdGeom.Xformable):
        continue
      done.add(prim.GetPath())
      form = UsdGeom.Xformable(prim)
      if op := self._place(form):
        op.GetAttr().Set(self._moved(op.GetAttr().Get(), prim, box))
      else:
        form.AddTranslateOp(opSuffix="live").Set(Gf.Vec3d(*self._shift(prim, box)))
      yield Edit("move an object", str(prim.GetPath()), self.saved(self.layer))

  def moves_below(self) -> Iterator[Edit]:
    """An object moved in the file that holds its place."""
    for prim, box in self.seen:
      own = prim
      while own and own.IsA(UsdGeom.Xformable) and not self._place(UsdGeom.Xformable(own)):
        own = own.GetParent()
      if not own or not own.IsA(UsdGeom.Xformable):
        continue
      op = self._place(UsdGeom.Xformable(own))
      assert op is not None
      yield from self._below("move in a lower file", op.GetAttr(), self._moved(op.GetAttr().Get(), own, box))

  @staticmethod
  def _place(form: UsdGeom.Xformable) -> UsdGeom.XformOp | None:
    """The op that places `form`."""
    kinds = (UsdGeom.XformOp.TypeTranslate, UsdGeom.XformOp.TypeTransform)
    return next((op for op in form.GetOrderedXformOps() if op.GetOpType() in kinds and not op.IsInverseOp()), None)

  def _shift(self, prim: Usd.Prim, box: np.ndarray) -> np.ndarray:
    """A move by a third of the object's size, in its parent's frame."""
    parent = np.array(UsdGeom.Xformable(prim).ComputeParentToWorldTransform(Usd.TimeCode.EarliestTime())).T
    world = np.append(self.sight.to_stage(0.35 * max(float(np.max(box[1] - box[0])), 0.02) * self.sight.side), 0.0)
    return (np.linalg.pinv(parent) @ world)[:3]

  def _moved(self, value: object, prim: Usd.Prim, box: np.ndarray) -> object:
    """The value of a place op after the move."""
    shift = self._shift(prim, box)
    if isinstance(value, (Gf.Matrix4d, Gf.Matrix4f)):
      matrix = np.array(value)
      matrix[3, :3] += shift
      return type(value)(matrix.tolist())
    return type(value)(*(np.array(value, float) + shift).tolist())

  def _below(self, kind: str, attr: Usd.Attribute, value: object) -> Iterator[Edit]:
    """`attr` set to `value` in the file its present value comes from."""
    spec = next((s for s in attr.GetPropertyStack(Usd.TimeCode.Default()) if s.HasInfo("default")), None)
    if spec is None or spec.layer == self.layer or spec.HasInfo("timeSamples"):
      return
    if not Path(spec.layer.realPath).is_relative_to(self.mirror.root):
      return  # named by its full path: the original itself
    layer = spec.layer
    what = f"{layer.GetDisplayName()} {spec.path}"
    spec.default = value
    yield Edit(kind, what, self.saved(layer))

  def shapes(self) -> Iterator[Edit]:
    """The points (or size) of a seen shape, in the file that holds them."""
    for prim, _ in self.seen:
      for name in _SHAPE:
        value = prim.GetAttribute(name).Get() if prim.HasAttribute(name) else None
        if value is None or (name == "points" and not len(value)):
          continue
        if name == "points":
          points = np.array(value)
          middle = points.mean(axis=0)
          new: object = type(value).FromNumpy(((points - middle) * 0.7 + middle).astype(points.dtype))
        else:
          new = value * 0.7
        yield from self._below("points in a lower file", prim.GetAttribute(name), new)
        break

  def _materials(self) -> Iterator[Sdf.Path]:
    """The materials of the seen objects, most seen first."""
    done: set[Sdf.Path] = set()
    for prim, _ in self.seen:
      material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
      if material and material.GetPath() not in done:
        done.add(material.GetPath())
        yield material.GetPath()

  def materials(self) -> Iterator[Edit]:
    """A value of the two most seen materials, then a new material on a seen object, then other values."""
    values = [list(self._values(material)) for material in list(self._materials())[:4]]
    first = [edits[0] for edits in values if edits]
    yield from first[:2]
    yield from self._painted()
    yield from first[2:]
    yield from itertools.chain.from_iterable(edits[1:] for edits in values)

  def _values(self, material: Sdf.Path) -> Iterator[Edit]:
    """The values of a material, colours first, each changed in the file that holds it."""
    found: list[tuple[bool, Sdf.Path]] = []
    whole = Usd.PrimRange(self.stage.GetPrimAtPath(material), Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate))
    for prim in whole:
      for attr in prim.GetAuthoredAttributes():
        if attr.GetName().startswith("inputs:") and _VALUE.search(attr.GetName()) and not attr.HasAuthoredConnections():
          found.append((not isinstance(attr.Get(), Gf.Vec3f), attr.GetPath()))
    for _, path in sorted(found, key=lambda entry: entry[0])[:TRIES]:
      attr = self.stage.GetPrimAtPath(path.GetPrimPath()).GetAttribute(path.name)
      value = attr.Get()
      if isinstance(value, float):
        yield from self._below("material value", attr, 1.0 - value if 0.0 <= value <= 1.0 else value * 0.5)
      elif isinstance(value, Gf.Vec3f):
        yield from self._below("material value", attr, Gf.Vec3f(0.9, 0.1, 0.5) if value[1] > 0.3 else Gf.Vec3f(0.1, 0.8, 0.3))

  def values(self) -> Iterator[Edit]:
    """Other values of the lights and the seen materials, one kind each: also those that turn a lamp off, or make a
    material glass or a lamp. Not all of them show."""
    for path in self._lamps()[:1]:
      for name, value in (("intensity", 0.0), ("color", Gf.Vec3f(1.0, 0.4, 0.1)), ("exposure", 1.0)):
        light = UsdLux.LightAPI(self.stage.GetPrimAtPath(path))
        light.GetPrim().CreateAttribute(f"inputs:{name}", light.GetInput(name).GetTypeName()).Set(value)
        yield Edit(f"light {name} {value}", str(path), self.saved(self.layer), quiet=True)
    done: set[str] = set()
    for material in list(self._materials())[:4]:
      for edit in self._values(material):
        name = edit.what.rpartition(":")[2]
        if name not in done and len(done) < 2 * TRIES:
          done.add(name)
          yield dataclasses.replace(edit, kind=f"material {name}", quiet=True)
    for material in list(self._materials())[:4]:
      for prim in Usd.PrimRange(self.stage.GetPrimAtPath(material), Usd.TraverseInstanceProxies()):
        if UsdShade.Shader(prim).GetIdAttr().Get() == "UsdPreviewSurface" and not prim.IsInstanceProxy():
          path = prim.GetPath()
          for name, kind, value in (
            ("opacity", Sdf.ValueTypeNames.Float, 0.3),
            ("emissiveColor", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(4.0, 3.0, 2.0)),
          ):
            UsdShade.Shader(self.stage.GetPrimAtPath(path)).CreateInput(name, kind).Set(value)
            yield Edit(f"material {name} {value}", str(path), self.saved(self.layer), quiet=True)
          return

  def _painted(self) -> Iterator[Edit]:
    """A new material on the most seen object, or on the instance it is in."""
    for prim, _ in self.seen:
      while prim.IsInstanceProxy():
        prim = prim.GetParent()
      if prim:
        look = UsdShade.Material.Define(self.stage, "/LiveLook")
        shader = UsdShade.Shader.Define(self.stage, "/LiveLook/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.9, 0.1, 0.5))
        look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        binding = UsdShade.MaterialBindingAPI.Apply(prim)
        for purpose in (
          UsdShade.Tokens.allPurpose,
          UsdShade.Tokens.preview,
          UsdShade.Tokens.full,
        ):  # a scene's own may have one
          binding.Bind(look, UsdShade.Tokens.strongerThanDescendants, purpose)
        yield Edit("material value", f"a new material on {prim.GetPath()}", self.saved(self.layer))
        return

  def textures(self) -> Iterator[Edit]:
    """A texture file of a seen material; else the one of an added mesh."""
    found: dict[str, None] = {}
    for path in self._materials():
      whole = Usd.PrimRange(self.stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate))
      for attr in itertools.chain.from_iterable(prim.GetAttributes() for prim in whole):
        value = attr.Get() if attr.GetTypeName() == Sdf.ValueTypeNames.Asset else None
        if value and value.resolvedPath:
          found[value.resolvedPath] = None
    for path in (*found, *self.sight.images):
      place = Path(path)
      if place.suffix.lower() in _RASTER and place.is_file() and place.is_relative_to(self.mirror.root):
        yield Edit("texture file", place.name, {str(self.mirror.original(place)): self.keep(inverted(place))})
    picture = str(self.root.with_name(TEXTURE))
    with_mesh = self.added().files
    yield Edit("texture file", TEXTURE, {picture: self.keep(checker(1))}, before=with_mesh)

  def added(self, texture: str = TEXTURE) -> Edit:
    """A textured mesh in front of the camera, in the root file."""
    mesh = UsdGeom.Mesh.Define(self.stage, "/LiveAdded")
    corners = np.array([self.sight.to_stage(p, point=True) for p in self.sight.square], np.float32)
    mesh.CreatePointsAttr([Gf.Vec3f(*p.tolist()) for p in corners])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateDoubleSidedAttr(True)
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    uv.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
    look = UsdShade.Material.Define(self.stage, "/LiveAdded/Look")
    shader = UsdShade.Shader.Define(self.stage, "/LiveAdded/Look/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    image = UsdShade.Shader.Define(self.stage, "/LiveAdded/Look/Image")
    image.CreateIdAttr("UsdUVTexture")
    image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{texture}")
    where = UsdShade.Shader.Define(self.stage, "/LiveAdded/Look/Where")
    where.CreateIdAttr("UsdPrimvarReader_float2")
    where.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(where.ConnectableAPI(), "result")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(image.ConnectableAPI(), "rgb")
    look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(look)
    files = self.saved(self.layer)
    if texture == TEXTURE:
      files = {str(self.root.with_name(TEXTURE)): self.keep(checker(0)), **files}
    return Edit("add a mesh", "/LiveAdded", files)

  def deletes(self) -> Iterator[Edit]:
    """A seen object switched off in the root file."""
    for prim, _ in self.seen:
      while prim.IsInstanceProxy():
        prim = prim.GetParent()
      prim.SetActive(False)
      yield Edit("delete a mesh", str(prim.GetPath()), self.saved(self.layer))

  def _lamps(self) -> list[Sdf.Path]:
    """The lights that are not hidden."""
    lights = [prim for prim in self.stage.Traverse() if prim.HasAPI(UsdLux.LightAPI)]
    return [p.GetPath() for p in lights if UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.invisible]

  def lights(self) -> Iterator[Edit]:
    """The intensity of a light in the root file; without lights a new one."""
    for path in self._lamps():
      if prim := self.stage.GetPrimAtPath(path):
        attr = UsdLux.LightAPI(prim).GetIntensityAttr()
        attr.Set((attr.Get() or 1.0) * 3.0)
        yield Edit("light", str(prim.GetPath()), self.saved(self.layer))
    light = UsdLux.SphereLight.Define(self.stage, "/LiveLight")
    size = float(np.linalg.norm(self.sight.to_stage(self.sight.side))) * self.sight.distance
    light.CreateRadiusAttr(0.05 * size)
    light.CreateIntensityAttr(1000.0)
    UsdGeom.XformCommonAPI(light).SetTranslate(Gf.Vec3d(*self.sight.to_stage(self.sight.eye, point=True).tolist()))
    yield Edit("light", "a new light", self.saved(self.layer))

  def cameras(self) -> Iterator[Edit]:
    """The scene's camera moved in the root file."""
    if isinstance(self.sight.camera, str):
      prim = self.stage.GetPrimAtPath(self.sight.camera)
      while prim.IsInstanceProxy():
        prim = prim.GetParent()
      form = UsdGeom.Xformable(prim)
      box = np.array([[0.0] * 3, [0.5 * self.sight.distance] * 3])
      if op := self._place(form):
        op.GetAttr().Set(self._moved(op.GetAttr().Get(), prim, box))
      else:
        form.AddTranslateOp(opSuffix="live").Set(Gf.Vec3d(*self._shift(prim, box)))
      yield Edit("move the camera", str(prim.GetPath()), self.saved(self.layer))
    yield Edit("move the camera", "--camera", {}, look=self.sight.other_view())

  def mistakes(self, scene: Path) -> Iterator[Edit]:
    """Edits that cannot be read."""
    root = str(self.root)
    text = self.mirror.of(self.root).read_bytes()
    yield Edit(
      "broken syntax", ROOT, {root: self.keep(text + b'\ndef Mesh "Broken" {\n  point3f[] points = [(0, 0\n')}, wrong=True
    )
    yield Edit("missing texture", "nowhere.png", self.added("nowhere.png").files, wrong=True)
    missing = b'\ndef Xform "Missing" (\n  references = @./nowhere.usda@\n)\n{\n}\n'
    yield Edit("missing reference", "nowhere.usda", {root: self.keep(text + missing)}, wrong=True)
    whole = self.mirror.of(scene).read_bytes()
    yield Edit("half a file", scene.name, {str(scene): self.keep(whole[: len(whole) // 2])}, wrong=True, in_place=True)


def inverted(path: Path) -> bytes:
  """An image file with other colours."""
  with Image.open(path) as image:
    pixels = np.asarray(image)
    top = 65535 if pixels.dtype == np.uint16 else 255
    if image.mode in ("L", "RGB", "RGBA", "I;16"):
      new = pixels.copy()
      new[..., :3] = top - new[..., :3]
      out = Image.fromarray(new, image.mode) if image.mode == "I;16" else Image.fromarray(new)
    else:  # a palette
      out = Image.fromarray(255 - np.asarray(image.convert("RGB")))
    data = io.BytesIO()
    out.save(data, image.format, **({"quality": 95} if image.format == "JPEG" else {}))
  return data.getvalue()


def checker(seed: int) -> bytes:
  """A small coloured picture."""
  pixels = np.random.default_rng(seed).integers(0, 255, (8, 8, 3), np.uint8).repeat(16, 0).repeat(16, 1)
  data = io.BytesIO()
  Image.fromarray(pixels).save(data, "PNG")
  return data.getvalue()
