"""The edits of an MJCF model and of a glTF file, as `plan_usd.py`: a new root `live.xml` includes the model."""

from __future__ import annotations

import base64
import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from pathlib import Path

import mujoco
import numpy as np

from reliability.files import Edit, Mirror
from reliability.plan_usd import TEXTURE, checker, inverted
from reliability.sight import Sight

ROOT = "live.xml"
_RASTER = (".png", ".jpg", ".jpeg", ".tga", ".bmp")


def write_root(mirror: Mirror, scene: Path) -> Path:
  """Writes `live.xml` beside `scene`, a copy; its place among the originals. No file with an `include` of it: MuJoCo
  does not find the mesh of a `flexcomp` of an included model."""
  path = scene.with_name(ROOT)
  mirror.save(path, scene.read_bytes())
  return path


def _numbers(element: ET.Element, name: str, default: str) -> np.ndarray:
  """A vector attribute."""
  return np.array(element.get(name, default).split(), float)


def _text(values: np.ndarray) -> str:
  """A vector attribute's text."""
  return " ".join(f"{v:.6g}" for v in values)


class Mjcf:
  """Edits of one model."""

  def __init__(self, mirror: Mirror, root: Path, sight: Sight, folder: Path) -> None:
    """Reads the model's files; new files go to `folder`."""
    self.mirror, self.root, self.sight, self.folder = mirror, root, sight, folder
    self.count = 0
    files = [Path(p) for p in mujoco.mju_getXMLDependencies(str(mirror.of(root)))]
    self.others = [p for p in files if p.suffix != ".xml"]
    self.texts = {p: p.read_bytes() for p in files if p.suffix == ".xml"}

  def keep(self, data: bytes) -> str:
    """Stores the content of an edited file."""
    self.count += 1
    path = self.folder / f"edit{self.count}"
    path.write_bytes(data)
    return str(path)

  def _each(self, kind: str, find: str, change: Callable[[ET.Element, ET.Element | None], str | None]) -> Iterator[Edit]:
    """An edit for every element `find` that `change` can change (it names what, or None) and MuJoCo accepts."""
    for path, text in self.texts.items():
      total = len(ET.fromstring(text).findall(find))
      for k in range(total):
        tree = ET.fromstring(text, ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
        element = tree.findall(find)[k]
        parent = next((p for p in tree.iter() if element in list(p)), None)
        what = change(element, parent)
        if what is None:
          continue
        data = ET.tostring(tree)
        edit = Edit(kind, f"{path.name} {what}", {str(self.mirror.original(path)): self.keep(data)})
        if self._good(path, text, data):
          yield edit

  def _good(self, path: Path, old: bytes, new: bytes) -> bool:
    """Whether MuJoCo takes the edited file."""
    path.unlink()
    path.write_bytes(new)
    try:
      mujoco.MjModel.from_xml_path(str(self.mirror.of(self.root)))
    except ValueError:
      return False
    finally:
      path.write_bytes(old)
    return True

  def moves(self) -> Iterator[Edit]:
    """A body of the world moved, else a shape."""
    shift = 0.15 * self.sight.distance * self.sight.side

    def move(element: ET.Element, _: ET.Element | None) -> str | None:
      if element.get("fromto"):
        return None
      element.set("pos", _text(_numbers(element, "pos", "0 0 0") + shift))
      return f"{element.tag} {element.get('name', '')}"

    for find in ("worldbody/body", "worldbody/geom", "worldbody/frame/geom", "worldbody/replicate"):
      yield from self._each("move an object", find, move)

  def materials(self) -> Iterator[Edit]:
    """The colour of a material, else of a shape."""

    def colour(element: ET.Element, _: ET.Element | None) -> str | None:
      green = _numbers(element, "rgba", "1 1 1 1")[1] > 0.3
      element.set("rgba", "0.9 0.1 0.5 1" if green else "0.1 0.8 0.3 1")
      return f"{element.tag} {element.get('name', '')}"

    for find in ("asset/material", ".//geom"):
      yield from self._each("material value", find, colour)

  def textures(self) -> Iterator[Edit]:
    """A picture of the model; else the one of an added mesh."""
    for place in self.others:
      if place.suffix.lower() in _RASTER:
        yield Edit("texture file", place.name, {str(self.mirror.original(place)): self.keep(inverted(place))})
    picture = str(self._folders()[1] / TEXTURE)
    yield Edit("texture file", TEXTURE, {picture: self.keep(checker(1))}, before=self.added().files)

  def added(self, texture: str = TEXTURE) -> Edit:
    """A textured mesh in front of the camera, in the root file."""
    a, b, _, d = self.sight.square
    middle, half = self.sight.square.mean(axis=0), 0.5 * float(np.linalg.norm(b - a))
    right, up = (b - a) / (2 * half), (d - a) / (2 * half)
    # A flat box with texture coordinates on its front, its frame the camera's.
    corners = [(x, y, z) for z in (0.05, -0.05) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    obj = "".join(f"v {x * half:.6g} {y * half:.6g} {z * half:.6g}\n" for x, y, z in corners)
    obj += "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
    for face in ((1, 2, 3, 4), (6, 5, 8, 7), (5, 1, 4, 8), (2, 6, 7, 3), (4, 3, 7, 8), (5, 6, 2, 1)):
      a, b, c, d = (f"{v}/{k}" for k, v in enumerate(face, 1))
      obj += f"f {a} {b} {c}\nf {a} {c} {d}\n"
    # MuJoCo looks for them in the model's own mesh and texture folders.
    meshes, pictures = self._folders()
    text = f"""<mujoco>
  {self._content()}
  <asset>
    <texture name="live_added" type="2d" file="{texture}"/>
    <material name="live_added" texture="live_added"/>
    <mesh name="live_added" file="live_added.obj"/>
  </asset>
  <worldbody>
    <geom name="live_added" type="mesh" mesh="live_added" material="live_added" pos="{_text(middle)}"
      xyaxes="{_text(np.concatenate([right, up]))}" contype="0" conaffinity="0" group="1" mass="0"/>
  </worldbody>
</mujoco>
"""
    files: dict[str, str | None] = {str(meshes / "live_added.obj"): self.keep(obj.encode())}
    if texture == TEXTURE:
      files[str(pictures / TEXTURE)] = self.keep(checker(0))
    return Edit("add a mesh", "live_added", {**files, str(self.root): self.keep(text.encode())})

  def _folders(self) -> tuple[Path, Path]:
    """The model's mesh and texture folders (the last `compiler` element that names one)."""
    meshes = pictures = ""
    for text in self.texts.values():
      for compiler in ET.fromstring(text).iter("compiler"):
        both = compiler.get("assetdir", "")
        meshes = compiler.get("meshdir", both) or meshes
        pictures = compiler.get("texturedir", both) or pictures
    return self.root.parent / meshes, self.root.parent / pictures

  def _content(self) -> str:
    """What the root file has."""
    return "".join(ET.tostring(part).decode() for part in ET.fromstring(self.mirror.of(self.root).read_bytes()))

  def deletes(self) -> Iterator[Edit]:
    """A shape removed."""

    def remove(element: ET.Element, parent: ET.Element | None) -> str:
      assert parent is not None
      parent.remove(element)
      return f"geom {element.get('name') or element.get('mesh') or ''}"

    yield from self._each("delete a mesh", ".//geom", remove)

  def lights(self) -> Iterator[Edit]:
    """The colour of a light; without lights a new one."""

    def dim(element: ET.Element, _: ET.Element | None) -> str:
      element.set("diffuse", _text(0.3 * _numbers(element, "diffuse", "0.7 0.7 0.7")))
      return f"{element.tag} {element.get('name', '')}"

    for find in (".//light", "visual/headlight"):
      yield from self._each("light", find, dim)
    light = f'<light pos="{_text(self.sight.eye)}" dir="{_text(self.sight.forward)}" diffuse="0.8 0.8 0.8"/>'
    text = f"<mujoco>{self._content()}<worldbody>{light}</worldbody></mujoco>"
    yield Edit("light", "a new light", {str(self.root): self.keep(text.encode())})

  def moves_below(self) -> Iterator[Edit]:
    """None: every move of an MJCF model is in the file that holds the place."""
    yield from ()

  def shapes(self) -> Iterator[Edit]:
    """The points of a mesh file."""
    for place in self.others:
      data = place.read_bytes()
      if place.suffix.lower() == ".obj":
        scale = lambda m: b"v " + b" ".join(b"%.6g" % (0.7 * float(v)) for v in m[1].split()[:3])  # noqa: E731
        new = re.sub(rb"^v ([^\n]+)", scale, data, flags=re.M)
      elif place.suffix.lower() == ".stl" and len(data) == 84 + 50 * int.from_bytes(data[80:84], "little"):
        faces = np.frombuffer(data, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84).copy()
        faces["v"] *= 0.7
        new = data[:84] + faces.tobytes()
      else:
        continue
      yield Edit("points in a lower file", place.name, {str(self.mirror.original(place)): self.keep(new)})

  def cameras(self) -> Iterator[Edit]:
    """The scene's camera moved in its file, else the one of the command."""
    if isinstance(self.sight.camera, str):

      def move(element: ET.Element, _: ET.Element | None) -> str:
        shift = 0.05 * self.sight.distance * np.ones(3)
        element.set("pos", _text(_numbers(element, "pos", "0 0 0") + shift))
        return f"camera {element.get('name', '')}"

      yield from self._each("move the camera", ".//camera", move)
    yield Edit("move the camera", "--camera", {}, look=self.sight.other_view())

  def mistakes(self, _: Path) -> Iterator[Edit]:
    """Edits that cannot be read."""
    root, text = str(self.root), self.mirror.of(self.root).read_text()
    yield Edit(
      "broken syntax", ROOT, {root: self.keep(text.replace("</mujoco>", '<worldbody><geom size="').encode())}, wrong=True
    )
    yield Edit("missing texture", "nowhere.png", self.added("nowhere.png").files, wrong=True)
    missing = text.replace("</mujoco>", '<include file="nowhere.xml"/></mujoco>')
    yield Edit("missing reference", "nowhere.xml", {root: self.keep(missing.encode())}, wrong=True)
    yield Edit("half a file", ROOT, {root: self.keep(text[: len(text) // 2].encode())}, wrong=True, in_place=True)


def lit(data: bytes) -> bytes:
  """A glTF file (JSON) with a sun, when it has no light: nothing would show."""
  scene = json.loads(data)
  if not scene.get("extensions", {}).get("KHR_lights_punctual"):
    sun = {"type": "directional", "intensity": 3.0}
    scene.setdefault("extensions", {})["KHR_lights_punctual"] = {"lights": [sun]}
    scene.setdefault("extensionsUsed", []).append("KHR_lights_punctual")
    node = {"extensions": {"KHR_lights_punctual": {"light": 0}}, "rotation": [-0.5, 0.2, 0.1, 0.836]}
    scene["nodes"].append(node)
    scene["scenes"][scene.get("scene", 0)]["nodes"].append(len(scene["nodes"]) - 1)
  return json.dumps(scene).encode()


class Gltf:
  """Edits of one glTF file (JSON)."""

  def __init__(self, mirror: Mirror, root: Path, sight: Sight, folder: Path) -> None:
    """Reads the file; new files go to `folder`."""
    self.mirror, self.root, self.sight, self.folder = mirror, root, sight, folder
    self.count = 0
    self.text = mirror.of(root).read_text()

  def keep(self, data: bytes) -> str:
    """Stores the content of an edited file."""
    self.count += 1
    path = self.folder / f"edit{self.count}"
    path.write_bytes(data)
    return str(path)

  def _edit(self, kind: str, what: str, scene: dict[str, object], *, wrong: bool = False) -> Edit:
    """The root file with JSON `scene`."""
    return Edit(kind, what, {str(self.root): self.keep(json.dumps(scene).encode())}, wrong=wrong)

  def moves(self) -> Iterator[Edit]:
    """A node with a mesh moved."""
    for k, node in enumerate(json.loads(self.text)["nodes"]):
      if "mesh" in node and "matrix" not in node:
        scene = json.loads(self.text)
        scene["nodes"][k]["translation"] = (np.array(node.get("translation", [0, 0, 0]), float) + 0.5).tolist()
        yield self._edit("move an object", node.get("name", str(k)), scene)

  def materials(self) -> Iterator[Edit]:
    """The base colour of a material."""
    for k, material in enumerate(json.loads(self.text)["materials"]):
      scene = json.loads(self.text)
      scene["materials"][k].setdefault("pbrMetallicRoughness", {})["baseColorFactor"] = [0.9, 0.1, 0.5, 1.0]
      yield self._edit("material value", material.get("name", str(k)), scene)

  def textures(self) -> Iterator[Edit]:
    """A picture of the scene."""
    for path in self.sight.images:
      place = Path(path)
      if place.suffix.lower() in _RASTER and place.is_file() and place.is_relative_to(self.mirror.root):
        yield Edit("texture file", place.name, {str(self.mirror.original(place)): self.keep(inverted(place))})

  def added(self) -> Edit:
    """A mesh in front of the camera."""
    scene = json.loads(self.text)
    points = np.array([self.sight.to_stage(p, point=True) for p in self.sight.square], np.float32)
    data = points.tobytes() + np.array([0, 1, 2, 0, 2, 3], np.uint16).tobytes()
    uri = "data:application/octet-stream;base64," + base64.b64encode(data).decode()
    scene["buffers"].append({"byteLength": len(data), "uri": uri})
    buffer, view, accessor = len(scene["buffers"]) - 1, len(scene["bufferViews"]), len(scene["accessors"])
    scene["bufferViews"] += [
      {"buffer": buffer, "byteLength": 48},
      {"buffer": buffer, "byteOffset": 48, "byteLength": 12},
    ]
    low, high = points.min(axis=0).tolist(), points.max(axis=0).tolist()
    scene["accessors"] += [
      {"bufferView": view, "componentType": 5126, "count": 4, "type": "VEC3", "min": low, "max": high},
      {"bufferView": view + 1, "componentType": 5123, "count": 6, "type": "SCALAR"},
    ]
    scene["meshes"].append({"primitives": [{"attributes": {"POSITION": accessor}, "indices": accessor + 1}]})
    scene["nodes"].append({"mesh": len(scene["meshes"]) - 1, "name": "live_added"})
    scene["scenes"][scene.get("scene", 0)]["nodes"].append(len(scene["nodes"]) - 1)
    return self._edit("add a mesh", "live_added", scene)

  def deletes(self) -> Iterator[Edit]:
    """A node without its mesh."""
    for k, node in enumerate(json.loads(self.text)["nodes"]):
      if "mesh" in node:
        scene = json.loads(self.text)
        del scene["nodes"][k]["mesh"]
        yield self._edit("delete a mesh", node.get("name", str(k)), scene)

  def lights(self) -> Iterator[Edit]:
    """The intensity of a light."""
    for k in range(len(json.loads(self.text).get("extensions", {}).get("KHR_lights_punctual", {}).get("lights", []))):
      scene = json.loads(self.text)
      light = scene["extensions"]["KHR_lights_punctual"]["lights"][k]
      light["intensity"] = 3.0 * light.get("intensity", 1.0)
      yield self._edit("light", light.get("name", str(k)), scene)

  def moves_below(self) -> Iterator[Edit]:
    """None: a glTF file has no lower scene file."""
    yield from ()

  def shapes(self) -> Iterator[Edit]:
    """None: its points are in one binary file, which is not edited by hand."""
    yield from ()

  def cameras(self) -> Iterator[Edit]:
    """The camera of the command."""
    yield Edit("move the camera", "--camera", {}, look=self.sight.other_view())

  def mistakes(self, scene: Path) -> Iterator[Edit]:
    """Edits that cannot be read."""
    yield Edit(
      "broken syntax", scene.name, {str(self.root): self.keep(b'{"asset": {"version": "2.0"}, "nodes": [')}, wrong=True
    )
    images = json.loads(self.text)
    images["images"][0] = {"uri": "nowhere.png"}
    yield self._edit("missing texture", "nowhere.png", images, wrong=True)
    buffers = json.loads(self.text)
    buffers["buffers"][0]["uri"] = "nowhere.bin"
    yield self._edit("missing reference", "nowhere.bin", buffers, wrong=True)
    half = Edit(
      "half a file",
      scene.name,
      {str(self.root): self.keep(self.text.encode()[: len(self.text) // 2])},
      wrong=True,
      in_place=True,
    )
    yield half
