"""One small scene as USD and as MJCF files, and the edits a user makes to it, one after the other.

`World` is the scene as data; `usd` / `mjcf` give its files (the first one is opened) and `write`
writes only the files an edit changed, as an editor does. Every texture and mesh file keeps its size
when its values change."""

from __future__ import annotations

import copy
import dataclasses
import io
import os
from collections.abc import Callable
from pathlib import Path
from typing import Final

import numpy as np
from PIL import Image

type Point = tuple[float, ...]
type Files = dict[str, bytes]


@dataclasses.dataclass
class Mesh:
  """A triangle mesh with one UV and one normal per point."""

  points: list[Point]
  uvs: list[Point]
  normals: list[Point]
  tris: list[Point]


@dataclasses.dataclass
class Thing:
  """A mesh placed in the scene with a material."""

  mesh: str
  pos: Point
  material: str


def _pyramid(height: float) -> Mesh:
  """A pyramid on a unit square, its normals pointing outwards."""
  points: list[Point] = [(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0), (0.0, 0.0, height)]
  uvs: list[Point] = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.5, 0.5)]
  normals: list[Point] = [(-0.6, -0.6, 0.529), (0.6, -0.6, 0.529), (0.6, 0.6, 0.529), (-0.6, 0.6, 0.529), (0.0, 0.0, 1.0)]
  return Mesh(points, uvs, normals, [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (0, 2, 1), (0, 3, 2)])


def _texels(seed: int, height: int, width: int, channels: int = 3) -> np.ndarray:
  """Random (height, width, channels) texels."""
  return np.random.default_rng(seed).integers(0, 256, (height, width, channels), dtype=np.uint8)


@dataclasses.dataclass
class World:
  """The scene: things on a floor under a lamp and a sky."""

  meshes: dict[str, Mesh] = dataclasses.field(default_factory=lambda: {"low": _pyramid(0.6), "high": _pyramid(1.1)})
  things: dict[str, Thing] = dataclasses.field(
    default_factory=lambda: {"a": Thing("low", (-0.7, 0.0, 0.0), "wood"), "b": Thing("high", (0.7, 0.0, 0.0), "paint")}
  )
  paint: Point = (0.7, 0.2, 0.1)
  roughness: float = 0.4
  wood: np.ndarray = dataclasses.field(default_factory=lambda: _texels(1, 8, 8, 4))
  sky: np.ndarray = dataclasses.field(default_factory=lambda: _texels(2, 8, 16))
  lamp: float = 3.0


def _png(texels: np.ndarray) -> bytes:
  """An uncompressed PNG: its size does not depend on its texels."""
  out = io.BytesIO()
  Image.fromarray(texels).save(out, "PNG", compress_level=0)
  return out.getvalue()


def _rows(rows: list[Point]) -> str:
  """USD tuples."""
  return ", ".join(f"({', '.join(map(str, r))})" for r in rows)


def usd(w: World) -> Files:
  """The scene as a USD stage, its lights in a sublayer; the wood is cut out by its alpha."""
  prims, newline = [], "\n  "
  for name, t in w.things.items():
    m = w.meshes[t.mesh]
    prims.append(f"""def Mesh "{name}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
      point3f[] points = [{_rows(m.points)}]
      int[] faceVertexCounts = {[3] * len(m.tris)}
      int[] faceVertexIndices = {[i for t in m.tris for i in t]}
      normal3f[] normals = [{_rows(m.normals)}] (interpolation = "vertex")
      texCoord2f[] primvars:st = [{_rows(m.uvs)}] (interpolation = "vertex")
      uniform token subdivisionScheme = "none"
      double3 xformOp:translate = {t.pos}
      uniform token[] xformOpOrder = ["xformOp:translate"]
      rel material:binding = </World/{t.material}>
    }}""")
  scene = f"""#usda 1.0
(defaultPrim = "World"
 metersPerUnit = 1
 upAxis = "Z"
 subLayers = [@lights.usda@])
def Xform "World" {{
  def Cube "floor" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    double3 xformOp:scale = (3, 3, 0.05)
    double3 xformOp:translate = (0, 0, -0.05)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    rel material:binding = </World/paint>
  }}
  {newline.join(prims)}
  def Material "paint" {{
    token outputs:surface.connect = </World/paint/s.outputs:surface>
    def Shader "s" {{
      uniform token info:id = "UsdPreviewSurface"
      color3f inputs:diffuseColor = {w.paint}
      float inputs:roughness = {w.roughness}
      token outputs:surface
    }}
  }}
  def Material "wood" {{
    token outputs:surface.connect = </World/wood/s.outputs:surface>
    def Shader "s" {{
      uniform token info:id = "UsdPreviewSurface"
      color3f inputs:diffuseColor.connect = </World/wood/t.outputs:rgb>
      float inputs:opacity.connect = </World/wood/t.outputs:a>
      float inputs:opacityThreshold = 0.4
      token outputs:surface
    }}
    def Shader "t" {{
      uniform token info:id = "UsdUVTexture"
      asset inputs:file = @wood.png@
      float2 inputs:st.connect = </World/wood/st.outputs:result>
      float3 outputs:rgb
      float outputs:a
    }}
    def Shader "st" {{
      uniform token info:id = "UsdPrimvarReader_float2"
      string inputs:varname = "st"
      float2 outputs:result
    }}
  }}
}}
"""
  lights = f"""#usda 1.0
def Scope "Lights" {{
  def DistantLight "lamp" {{
    float inputs:intensity = {w.lamp}
    float inputs:angle = 1
    float3 xformOp:rotateXYZ = (30, 20, 0)
    uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
  }}
  def DomeLight "sky" {{
    asset inputs:texture:file = @sky.png@
  }}
}}
"""
  return {"scene.usda": scene.encode(), "lights.usda": lights.encode(), "wood.png": _png(w.wood), "sky.png": _png(w.sky)}


def _obj(m: Mesh) -> bytes:
  """An OBJ file of fixed-width numbers."""
  lines = [f"{tag} " + " ".join(f"{x:+.4f}" for x in row) for tag, rows in (("v", m.points), ("vt", m.uvs), ("vn", m.normals)) for row in rows]  # fmt: skip
  lines += ["f " + " ".join(f"{int(i) + 1}/{int(i) + 1}/{int(i) + 1}" for i in tri) for tri in m.tris]
  return "\n".join(lines).encode() + b"\n"


def mjcf(w: World) -> Files:
  """The scene as an MJCF model, its lamp in an include file, its meshes in OBJ files (the sky,
  which an MJCF file cannot light the scene with, for `rw.Lighting`)."""
  paint = " ".join(map(str, w.paint))
  geoms = "".join(
    f'<geom name="{name}" type="mesh" mesh="{t.mesh}" pos="{" ".join(map(str, t.pos))}" material="{t.material}"/>'
    for name, t in w.things.items()
  )
  scene = f"""<mujoco>
  <include file="lights.xml"/>
  <asset>
    <texture name="wood" type="2d" file="wood.png"/>
    <material name="wood" texture="wood"/>
    <material name="paint" rgba="{paint} 1" roughness="{w.roughness}"/>
    {"".join(f'<mesh name="{name}" file="{name}.obj"/>' for name in w.meshes)}
  </asset>
  <worldbody><geom name="floor" type="plane" size="3 3 0.1" material="paint"/>{geoms}</worldbody>
</mujoco>
"""
  lamp = " ".join([str(w.lamp / 5.0)] * 3)
  lights = f"""<mujoco>
  <visual><headlight active="0"/></visual>
  <worldbody><light type="directional" pos="0 0 4" dir="0.3 0.4 -1" diffuse="{lamp}"/></worldbody>
</mujoco>
"""
  meshes = {f"{name}.obj": _obj(m) for name, m in w.meshes.items()}
  return {
    "scene.xml": scene.encode(),
    "lights.xml": lights.encode(),
    "wood.png": _png(w.wood),
    "sky.png": _png(w.sky),
    **meshes,
  }


def write(files: Files, folder: Path, *, keep_mtime: bool = False) -> Path:
  """Writes the files that changed into `folder` (`keep_mtime`: with the time they had); the scene's
  file."""
  folder.mkdir(parents=True, exist_ok=True)
  for name, data in files.items():
    path = folder / name
    if not path.exists():
      path.write_bytes(data)
    elif path.read_bytes() != data:
      before = path.stat()
      path.write_bytes(data)
      if keep_mtime:
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
  return folder / next(iter(files))


@dataclasses.dataclass(frozen=True)
class Edit:
  """One edit: what it does to the scene, whether the image must change, whether the files keep
  their times."""

  name: str
  apply: Callable[[World], object]
  visible: bool = True
  keep_mtime: bool = False


def _add(w: World) -> None:
  """A new mesh and a thing showing it."""
  w.meshes["wide"] = _pyramid(0.3)
  w.things["c"] = Thing("wide", (0.0, -0.9, 0.0), "wood")


def _second_user(w: World) -> None:
  """Another thing with a mesh in use."""
  w.things["d"] = Thing("low", (0.0, 1.0, 0.0), "paint")


def _rename(w: World) -> None:
  """Thing a is now called z, at its place in the file."""
  w.things = {"z" if name == "a" else name: t for name, t in w.things.items()}


def _swap(w: World) -> None:
  """The meshes and things in the opposite order."""
  w.meshes = dict(reversed(w.meshes.items()))
  w.things = dict(reversed(w.things.items()))


def _set(**values: object) -> Callable[[World], None]:
  """Sets fields of the scene."""
  return lambda w: vars(w).update(values)


def _move(w: World) -> None:
  """Thing b elsewhere."""
  w.things["b"].pos = (0.5, 0.3, 0.2)


def _mesh(**values: object) -> Callable[[World], None]:
  """Sets fields of the mesh thing a shows."""
  return lambda w: vars(w.meshes["low"]).update(values)


_LOW: Final = _pyramid(0.6)
EDITS: Final = (
  Edit("move an object", _move),
  Edit("add an object with its mesh", _add),
  Edit("a second user of a mesh", _second_user),
  Edit("rename an object", _rename, visible=False),
  Edit("mesh points", _mesh(points=_pyramid(0.8).points)),
  Edit("mesh UVs", _mesh(uvs=[(v, 0.5 * u) for u, v in _LOW.uvs])),
  Edit("mesh normals", _mesh(normals=[(0.0, 0.0, 1.0)] * 5)),
  Edit("mesh topology", _mesh(tris=_LOW.tris[1:])),
  Edit("swap the order of meshes and objects", _swap, visible=False),
  Edit("material values", _set(paint=(0.1, 0.3, 0.8), roughness=0.2)),
  Edit("texture texels", _set(wood=_texels(3, 8, 8, 4))),
  Edit("texture texels, same time", _set(wood=_texels(4, 8, 8, 4)), keep_mtime=True),
  Edit("lamp in the sublayer or include", _set(lamp=5.0)),
  Edit("sky", _set(sky=_texels(5, 8, 16))),
  Edit("sky, same time", _set(sky=_texels(6, 8, 16)), keep_mtime=True),
  Edit("mesh points, same time", _mesh(points=_pyramid(0.7).points), keep_mtime=True),
  Edit("remove an object", lambda w: w.things.pop("b")),
)


def walk() -> list[tuple[Edit, World]]:
  """The scene after each edit, from the scene as it is; then the last edit undone, then all."""
  worlds = [World()]
  for edit in EDITS:
    w = copy.deepcopy(worlds[-1])
    edit.apply(w)
    worlds.append(w)
  steps = [(Edit("as it is", _set(), visible=False), worlds[0]), *zip(EDITS, worlds[1:], strict=True)]
  return [*steps, (Edit("undo", _set()), worlds[-2]), (Edit("undo all", _set()), worlds[0])]
