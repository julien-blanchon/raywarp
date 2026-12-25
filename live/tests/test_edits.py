"""After every edit the session's image is the one a session that never saw the scene renders."""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
from pxr import Sdf, Usd

from raywarp_live import sources
from raywarp_live.session import Look, Session, View

# The edit walk of raywarp's own tests.
_WALK = Path(__file__).parents[2] / "tests/fixtures/edit_walk.py"
_SPEC = importlib.util.spec_from_file_location("edit_walk", _WALK)
assert _SPEC is not None and _SPEC.loader is not None
edit_walk = importlib.util.module_from_spec(_SPEC)
sys.modules["edit_walk"] = edit_walk
_SPEC.loader.exec_module(edit_walk)

LOOK = Look(
  View((0.0, -3.0, 2.0), (0.0, 0.0, 0.2), 50.0),
  (48, 32),
  {"gi.max_probes": 32, "gi.rays": 16, "gi.bake_updates": 2},
)
# The way of every edit that is not a reload.
USD_WAYS = {
  "move an object": "moved",
  "material values": "moved",
  "lamp in the sublayer or include": "moved",
  "texture texels": "textures",
  "texture texels, same time": "textures",
  "sky": "textures",
  "sky, same time": "textures",
}
MJCF_WAYS = {"sky": "unchanged", "sky, same time": "unchanged"}  # no MJCF file names the walk's sky


@pytest.mark.parametrize(("files", "ways"), [(edit_walk.usd, USD_WAYS), (edit_walk.mjcf, MJCF_WAYS)], ids=["usd", "mjcf"])
def test_every_edit_shows_as_in_a_new_process(files, ways, monkeypatch, tmp_path):
  wrong = []
  last = None
  session = Session(edit_walk.write(files(edit_walk.World()), tmp_path / "scene"), LOOK)
  for k, (edit, world) in enumerate(edit_walk.walk()):
    monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path / "cache"))
    edit_walk.write(files(world), tmp_path / "scene", keep_mtime=edit.keep_mtime)
    answer = session.render()
    print(edit.name, answer)
    monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path / f"empty{k}"))
    new = Session(edit_walk.write(files(world), tmp_path / f"copy{k}"), LOOK)
    new.render()
    assert session.image is not None
    assert new.image is not None
    if not np.array_equal(session.image, new.image):
      wrong.append(f"{edit.name}: another image after {answer.way}")
    if edit.visible and answer.way != "unchanged" and last is not None and np.array_equal(session.image, last):
      wrong.append(f"{edit.name}: nothing to see")
    if answer.way != ways.get(edit.name, "reload"):
      wrong.append(f"{edit.name}: {answer.way} ({answer.why})")
    last = session.image
  assert wrong == []


@pytest.mark.parametrize(
  ("files", "name"), [(edit_walk.usd, "scene.usda"), (edit_walk.usd, "lights.usda"), (edit_walk.mjcf, "scene.xml")]
)
@pytest.mark.parametrize("broken", [b"#usda 1.0\ndef Mesh {", b"not a scene"])
def test_a_broken_edit_keeps_the_last_scene(files, name, broken, tmp_path):
  world = files(edit_walk.World())
  session = Session(edit_walk.write(world, tmp_path), LOOK)
  session.render()
  good = session.image
  (tmp_path / name).write_bytes(broken)
  for _ in range(2):  # asking again changes nothing
    with pytest.raises((ValueError, mujoco.FatalError), match=name):
      session.render()
    assert session.image is good
  (tmp_path / name).write_bytes(world[name])
  assert session.render().way == "reload"
  np.testing.assert_array_equal(session.image, good)


def test_a_stage_open_elsewhere_is_an_error(tmp_path):
  path = edit_walk.write(edit_walk.usd(edit_walk.World()), tmp_path)
  stage = Usd.Stage.Open(str(path))
  with pytest.raises(RuntimeError, match="open elsewhere"):
    Session(path, LOOK).render()
  del stage


def test_another_look_is_a_new_image_of_the_same_scene(tmp_path):
  path = edit_walk.write(edit_walk.usd(edit_walk.World()), tmp_path)
  session = Session(path, LOOK)
  session.render()
  first = session.image
  other = dataclasses.replace(
    LOOK, camera=View((2.0, -2.0, 2.0), (0.0, 0.0, 0.2)), settings={**LOOK.settings, "gi.enabled": False}
  )
  assert session.render(look=other).way == "look"
  second = session.image
  assert session.render(look=LOOK).way == "look"
  np.testing.assert_array_equal(session.image, first)
  assert session.render().way == "unchanged"
  del session
  new = Session(path, other)
  new.render()
  np.testing.assert_array_equal(second, new.image)


CAMERA_STAGE = """#usda 1.0
def PointInstancer "Many" {
  rel prototypes = </Many/Ball>
  int[] protoIndices = [0, 0]
  point3f[] positions = [(-1, 0, 0), (1, 0, 0)]
  def Sphere "Ball" {
    double radius = 0.7
  }
}
def DomeLight "Sky" {
  float inputs:intensity = 1
}
def Camera "Eye" {
  float2 clippingRange = (0.1, 100)
  %s
}
"""


def test_a_moved_camera_uploads_nothing_else(tmp_path, monkeypatch):
  look = dataclasses.replace(LOOK, camera="/Eye")
  scene = tmp_path / "scene.usda"
  scene.write_text(CAMERA_STAGE % "")
  session = Session(scene, look)
  session.render()
  monkeypatch.setattr(sources.rw, "upload", None)
  images: list[np.ndarray] = []
  for z in (6, 9):  # the first edit also adds the order of the operations
    place = f'double3 xformOp:translate = (0, 0, {z})\n  uniform token[] xformOpOrder = ["xformOp:translate"]'
    scene.write_text(CAMERA_STAGE % place)
    assert session.render().way == "moved"
    assert session.image is not None
    images.append(session.image)
  monkeypatch.undo()
  del session
  new = Session(scene, look)
  new.render()
  np.testing.assert_array_equal(images[1], new.image)
  assert not np.array_equal(images[0], images[1])


def test_a_file_that_did_not_change_stays_parsed(tmp_path, monkeypatch):
  lower, scene = tmp_path / "lower.usda", tmp_path / "scene.usda"
  lower.write_text(CAMERA_STAGE % "")
  root = '#usda 1.0\n(subLayers = [@./lower.usda@])\nover "Sky" {\n  float inputs:intensity = %s\n}\n'
  scene.write_text(root % 1)
  session = Session(scene, LOOK)
  session.render()
  parsed: list[str] = []
  read = sources._layer

  def layer(path: str) -> Sdf.Layer:
    if Sdf.Layer.Find(path) is None:
      parsed.append(Path(path).name)
    return read(path)

  monkeypatch.setattr(sources, "_layer", layer)
  scene.write_text(root % 2)
  assert session.render().way == "reload"
  assert parsed == []  # but the root, by USD, to say what changed
  scene.write_text("#usda 1.0\ndef {")
  with pytest.raises(ValueError, match=r"scene\.usda"):
    session.render()
  assert parsed == ["scene.usda"]
  lower.write_text((CAMERA_STAGE % "").replace("0.7", "0.9"))
  scene.write_text(root % 3)
  session.render()
  assert sorted(parsed) == ["lower.usda", "scene.usda", "scene.usda"]
  image = session.image
  del session
  new = Session(scene, LOOK)
  new.render()
  np.testing.assert_array_equal(image, new.image)


INSTANCE_STAGE = """#usda 1.0
def Scope "Kinds" {
  class Xform "Ball" {
    def Sphere "Shape" (prepend apiSchemas = ["MaterialBindingAPI"]) {
      double radius = 0.7
      rel material:binding = </Red>
    }
  }
}
def Material "Red" {
  token outputs:surface.connect = </Red/Shader.outputs:surface>
  def Shader "Shader" {
    uniform token info:id = "UsdPreviewSurface"
    color3f inputs:diffuseColor = (0.8, 0.1, 0.1)
    token outputs:surface
  }
}
def Xform "One" (
  instanceable = true
  prepend inherits = </Kinds/Ball>
) {
  double3 xformOp:translate = (%s, 0, 0)
  uniform token[] xformOpOrder = ["xformOp:translate"]
}
def DomeLight "Sky" {
  float inputs:intensity = 1
}
"""


def test_a_moved_instance_keeps_its_material(tmp_path):
  scene = tmp_path / "scene.usda"
  scene.write_text(INSTANCE_STAGE % 0)
  session = Session(scene, LOOK)
  session.render()
  scene.write_text(INSTANCE_STAGE % 0.5)
  answer = session.render()
  assert (answer.way, answer.why) == ("moved", "")
  image = session.image
  del session
  new = Session(scene, LOOK)
  new.render()
  np.testing.assert_array_equal(image, new.image)


VALUE_STAGE = """#usda 1.0
def Material "Look" {{
  token outputs:surface.connect = </Look/Shader.outputs:surface>
  token outputs:displacement.connect = </Look/Shader.outputs:displacement>
  def Shader "Shader" {{
    uniform token info:id = "UsdPreviewSurface"
    float inputs:displacement = {height}
    token outputs:displacement
    color3f inputs:diffuseColor = {color}
    color3f inputs:emissiveColor = {emission}
    float inputs:roughness = {roughness}
    float inputs:metallic = {metal}
    float inputs:opacity = {opacity}
    token outputs:surface
  }}
}}
def Material "Other" {{
  token outputs:surface.connect = </Other/Shader.outputs:surface>
  def Shader "Shader" {{
    uniform token info:id = "UsdPreviewSurface"
    token outputs:surface
  }}
}}
def Cube "Box" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
  double size = 0.8
  rel material:binding = </{bound}>
}}
def Sphere "Ball" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
  double radius = 0.4
  rel material:binding = </Other>
  double3 xformOp:translate = (0.8, 0, 0)
  uniform token[] xformOpOrder = ["xformOp:translate"]
}}
def SphereLight "Lamp" {{
  color3f inputs:color = {tint}
  float inputs:intensity = {lamp}
  float inputs:radius = {radius}
  double3 xformOp:translate = (0, -1, 2)
  uniform token[] xformOpOrder = ["xformOp:translate"]
}}
def DomeLight "Sky" {{
  float inputs:intensity = {sky}
}}
"""
VALUES: dict[str, object] = {
  **{"color": (0.8, 0.1, 0.1), "emission": (0, 0, 0), "roughness": 0.4, "metal": 0.5, "opacity": 1, "bound": "Look"},
  **{"tint": (1, 1, 1), "lamp": 30, "radius": 0.1, "sky": 0.5, "height": 0},
}


def test_values_give_the_scene_of_a_full_read(tmp_path):
  steps: list[tuple[str, dict[str, object]]] = [
    ("moved", {"color": (0.1, 0.8, 0.3), "roughness": 0.9}),
    ("moved", {"metal": 0.9}),
    ("moved", {"lamp": 90, "tint": (1, 0.5, 0.2), "radius": 0.2}),
    ("moved", {"sky": 1.5}),
    ("reload", {"lamp": 0}),  # off, and on again
    ("reload", {}),
    ("reload", {"metal": 0}),
    ("reload", {"opacity": 0.3}),
    ("reload", {"emission": (4, 3, 2)}),  # now a lamp itself
    ("reload", {"height": 0.1}),
    ("reload", {"height": 0.2}),
    ("reload", {"bound": "Other"}),
    ("reload", {}),
  ]
  first = VALUE_STAGE.format(**VALUES)
  _check_steps(tmp_path / "scene.usda", first, [(way, VALUE_STAGE.format(**{**VALUES, **values})) for way, values in steps])


def _check_steps(scene: Path, first: str, steps: list[tuple[str, str]]) -> None:
  """Checks the way each text of `scene` is followed, one after the other, and that each gives every table of a full read."""
  scene.write_text(first)
  session = Session(scene, LOOK)
  session.render()
  for k, (way, text) in enumerate(steps):
    scene.write_text(text)
    answer = session.render()
    assert (k, answer.way) == (k, way), answer.why
    assert isinstance(session.source, sources.UsdStage)
    made, image = session.source.host, session.image
    session.source.stage, session.source.layers = None, {}  # a new session may read the files
    session.source.files = {}
    new = Session(scene, LOOK)
    new.render()
    assert isinstance(new.source, sources.UsdStage)
    assert made is not None
    assert new.source.host is not None
    for name, table in new.source.host.tables().items():
      for column in table.SCHEMA.keys() - ({"names"} if name == "materials" else set()):
        np.testing.assert_array_equal(getattr(made.tables()[name], column), getattr(table, column), f"{k} {name}.{column}")
    np.testing.assert_array_equal(image, new.image)
    del new
    session = Session(scene, LOOK)
    session.render()


def _shared(**new: str) -> str:
  """Balls that share a copy (One, Two), a copy with a colour of its own (Three), and a copy inside of a copy (Four, Five)."""
  colors = {"wood": "(0.8, 0.1, 0.1)", "own": "(0.1, 0.7, 0.1)", "cork": "(0.7, 0.7, 0.2)", "paint": "(0.1, 0.1, 0.8)", **new}

  def look(name: str) -> str:
    shader = (
      f'uniform token info:id = "UsdPreviewSurface"\n color3f inputs:diffuseColor = {colors[name]}\n token outputs:surface'
    )
    out = "token outputs:surface.connect = <Shader.outputs:surface>"
    return f'def Material "{name}" {{\n {out}\n def Shader "Shader" {{\n {shader}\n }}\n}}'

  def ball(name: str, y: float, bound: str) -> str:
    place = f'double3 xformOp:translate = (0, {y}, 0)\n uniform token[] xformOpOrder = ["xformOp:translate"]'
    values = f"double radius = 0.4\n {place}\n rel material:binding = <{bound}>"
    return f'def Sphere "{name}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{\n {values}\n}}'

  def copy(name: str, kind: str, x: float) -> str:
    place = f'double3 xformOp:translate = ({x}, 0, 0)\n uniform token[] xformOpOrder = ["xformOp:translate"]'
    return f'def Xform "{name}" (\n instanceable = true\n prepend inherits = </{kind}>\n) {{\n {place}\n}}'

  own = f"color3f inputs:diffuseColor = {colors['own']}"
  return "\n".join(
    (
      '#usda 1.0\ndef DomeLight "Sky" {\n float inputs:intensity = 1\n}',
      look("paint"),
      f'class Xform "Ball" {{\n{ball("A", 0, "/Ball/wood")}\n{ball("B", 0.8, "/paint")}\n{look("wood")}\n}}',
      f'class Xform "Other" (\n prepend inherits = </Ball>\n) {{\n over "wood" {{\n over "Shader" {{\n {own}\n }}\n }}\n}}',
      f'class Xform "Core" {{\n{ball("C", -0.8, "/Core/cork")}\n{look("cork")}\n}}',
      f'class Xform "Pair" {{\n{copy("Inner", "Core", 0)}\n{copy("Ball", "Ball", 0)}\n}}',
      *(copy(name, kind, x) for name, kind, x in (("One", "Ball", -2), ("Two", "Ball", -1), ("Three", "Other", 0))),
      *(copy(name, "Pair", x) for name, x in (("Four", 1), ("Five", 2))),
    )
  )


def test_a_shared_material_changes_where_a_full_read_changes_it(tmp_path):
  scene = tmp_path / "scene.usda"
  first = _shared()
  steps = [("moved", _shared(**{name: "(0.2, 0.6, 0.7)"})) for name in ("wood", "own", "cork", "paint")]
  steps += [
    ("reload", _shared(wood="(0.5, 0.5, 0.5)", cork="(0.3, 0.2, 0.1)").replace("(-1, 0, 0)", "(-1, 0, 0.5)")),  # and moved
    (
      "reload",
      first.replace(
        "inherits = </Ball>\n) {\n double3 xformOp:translate = (-1,",
        "inherits = </Other>\n) {\n double3 xformOp:translate = (-1,",
      ),
    ),
  ]
  _check_steps(scene, first, steps)


MDL = """mdl 1.6;
import ::df::*;
import ::math::*;
import ::state::*;
export material Waves() = let {
  float r = math::saturate(math::sin(state::texture_coordinate(0).x * 6.0) * 0.2 + 0.5);
} in material(surface: material_surface(scattering: df::diffuse_reflection_bsdf(tint: color(r))));
"""
MDL_STAGE = """#usda 1.0
def Material "Look" {
  token outputs:mdl:surface.connect = </Look/Shader.outputs:out>
  def Shader "Shader" {
    uniform token info:implementationSource = "sourceAsset"
    uniform asset info:mdl:sourceAsset = @./Waves.mdl@
    uniform token info:mdl:sourceAsset:subIdentifier = "Waves"
    token outputs:out
  }
}
def Mesh "Quad" (prepend apiSchemas = ["MaterialBindingAPI"]) {
  int[] faceVertexCounts = [4]
  int[] faceVertexIndices = [0, 1, 2, 3]
  point3f[] points = [(-1, -1, 0), (1, -1, 0), (1, 1, %s), (-1, 1, 0)]
  texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (interpolation = "vertex")
  rel material:binding = </Look>
}
def DomeLight "Sky" {
  float inputs:intensity = 1
}
"""


def test_an_edit_bakes_no_material_it_already_has(tmp_path, monkeypatch):
  from raywarp.formats.usd.materials.mdl import converter

  monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path / "cache"))
  jobs, convert = [], converter.convert
  monkeypatch.setattr(converter, "convert", lambda ctx, made, *rest: (jobs.append(len(made)), convert(ctx, made, *rest))[1])
  (tmp_path / "Waves.mdl").write_text(MDL)
  scene = tmp_path / "scene.usda"
  scene.write_text(MDL_STAGE % 0)
  session = Session(scene, LOOK)
  session.render()
  scene.write_text(MDL_STAGE % 1)
  assert session.render().way == "reload"
  assert jobs == [1]
  (tmp_path / "Waves.mdl").write_text(MDL.replace("6.0", "9.0"))
  session.render()
  assert jobs == [1, 1]
