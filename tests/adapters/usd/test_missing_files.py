"""A file a stage names that cannot be found or read: one error listing them all, or the load
report."""

from pathlib import Path

import numpy as np
import pytest

import raywarp as rw
import raywarp.formats.usd

_REPORT = rw.SceneOptions(missing_files="report")

_STAGE = """#usda 1.0
(
  subLayers = [@./no_layer.usda@]
)
def Xform "World" {
  def Mesh "Ref" (references = @./no_ref.usda@) {}
  def Xform "Pay" (payload = @./no_payload.usd@</X>) {}
  def Sphere "Ball" {}
  def DomeLight "Dome" {
    asset inputs:texture:file = @../hdri/sky.hdr@
  }
  def DomeLight "Plain" {
    asset inputs:texture:file = @@
  }
}
"""


def test_every_missing_file_is_named_in_one_error(tmp_path: Path) -> None:
  """A stage rendered without its sky, references, payloads and sublayers, in silence."""
  path = tmp_path / "scene.usda"
  path.write_text(_STAGE)
  with pytest.raises(FileNotFoundError) as error:
    rw.formats.usd.load(path, cache=None)
  text = str(error.value)
  assert "4 file(s)" in text
  assert "/World/Dome: ../hdri/sky.hdr" in text and f"/World/Ref: {tmp_path}/no_ref.usda" in text
  assert "no_payload.usd" in text and "no_layer.usda" in text


def test_a_missing_layer_is_named_as_the_stage_names_it(tmp_path: Path) -> None:
  """A layer (or folder) with "@" in its name was cut at it, and a URL shown inside the scene's
  folder."""
  folder = tmp_path / "at@home"
  folder.mkdir()
  path = folder / "scene.usda"
  path.write_text("""#usda 1.0
(
  subLayers = [@@@./su@b.usda@@@]
)
def Xform "A" (references = @@@./go@ne.usda@@@</R>) {}
def Xform "B" (references = @omniverse://host/x/gone.usd@</R>) {}
def Sphere "Ball" {}
""")
  scene = rw.formats.usd.load(path, cache=tmp_path, options=_REPORT)
  names = {f"{folder}/su@b.usda", f"{folder}/go@ne.usda", "omniverse://host/x/gone.usd"}
  assert set(scene.report.missing) == names and scene.ninstance == 1
  (folder / "go@ne.usda").write_text('#usda 1.0\ndef Xform "R" {\n  def Sphere "S" {}\n}\n')
  scene = rw.formats.usd.load(path, cache=tmp_path, options=_REPORT)  # not the cached one
  assert set(scene.report.missing) == names - {f"{folder}/go@ne.usda"} and scene.ninstance == 2


def test_a_cached_scene_without_its_files_still_raises(tmp_path: Path) -> None:
  """The scene loaded and cached without its files is not the one a default load returns."""
  path = tmp_path / "scene.usda"
  path.write_text(_STAGE)
  for _ in range(2):  # built, then from the cache
    scene = rw.formats.usd.load(path, cache=tmp_path, options=_REPORT)
    assert len(scene.report.missing) == 4 and scene.ninstance == 1
  with pytest.raises(FileNotFoundError):
    rw.formats.usd.load(path, cache=tmp_path)


_UNREADABLE = """#usda 1.0
def Xform "World" {
  def Mesh "Quad" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (interpolation = "vertex")
    rel material:binding = </World/Looks/M>
  }
  def DomeLight "Ball" {
    asset inputs:texture:file = @./ball.png@
    token inputs:texture:format = "angular"
  }
  def DomeLight "Sky" {
    asset inputs:texture:file = @./sky.xyz@
  }
  def Scope "Looks" {
    def Material "M" {
      token outputs:surface.connect = </World/Looks/M/S.outputs:surface>
      def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor.connect = </World/Looks/M/T.outputs:rgb>
        token outputs:surface
      }
      def Shader "T" {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @./wall.png@
        float3 outputs:rgb
      }
    }
  }
}
"""


def test_every_unreadable_image_is_named_in_one_error(tmp_path: Path) -> None:
  """A damaged texture was grey and a damaged sky dark, with a line in the load report only. The
  load that accepts them is another cache entry, and a refused one leaves none."""
  path = tmp_path / "scene.usda"
  path.write_text(_UNREADABLE)
  for name in ("wall.png", "ball.png", "sky.xyz"):
    (tmp_path / name).write_bytes(b"not an image")
  cache = tmp_path / "cache"
  with pytest.raises(ValueError, match=r"3 file\(s\) that cannot be read") as error:
    rw.formats.usd.load(path, cache=cache)
  for name in ("wall.png", "ball.png", "sky.xyz", 'missing_files="report"'):
    assert name in str(error.value)
  assert not list(cache.glob("*.rayw"))
  for _ in range(2):  # built, then from the cache
    scene = rw.formats.usd.load(path, cache=cache, options=_REPORT)
    assert {Path(p).name for p in scene.report.unreadable} == {"wall.png", "ball.png", "sky.xyz"}
    np.testing.assert_array_equal(scene.images.level(0, 0)[..., :3], 128)  # the wall, mid-grey
  with pytest.raises(ValueError, match="cannot be read"):
    rw.formats.usd.load(path, cache=cache)
