"""`.rayw` freshness (B26): key (source, options, code version) and dependencies, missing files
included."""

from __future__ import annotations

import os

import numpy as np
import pytest
from rw_helpers import bind, new_stage, preview_material, quad, write_png

pytest.importorskip("pxr")

import raywarp as rw
import raywarp.formats.usd
from raywarp.core.pipeline.textures import formats
from raywarp.scene.model import rayw


def _scene(tmp_path, name="scene.usda", nquad=1):
  """A stage of `nquad` quads in tmp_path/assets, the cache directory tmp_path/cache."""
  assets = tmp_path / "assets"
  assets.mkdir(exist_ok=True)
  stage = new_stage(assets, name)
  for i in range(nquad):
    quad(stage, f"/Q{i}")
  stage.Save()
  return stage, assets / name, tmp_path / "cache"


def _warm(scene) -> bool:
  return "warm_load" in scene.report.timings


def test_in_place_edit_rebuilds(tmp_path):
  _, src, cache = _scene(tmp_path)
  rw.formats.usd.load(src, cache=cache)
  assert _warm(rw.formats.usd.load(src, cache=cache))
  folder = os.stat(src.parent)
  with open(src, "a") as f:
    f.write("\n# edited in place\n")
  st = os.stat(src)
  # A distinct stamp before the rebuild starts: a future one reads as edited during the read
  # (`cache.record` since_ns), recorded unknown, and the next load would rebuild again.
  os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns - 10**9))
  os.utime(src.parent, ns=(folder.st_atime_ns, folder.st_mtime_ns))  # the directory looks unchanged
  assert not _warm(rw.formats.usd.load(src, cache=cache))
  assert _warm(rw.formats.usd.load(src, cache=cache))


def test_same_size_edit_rebuilds(tmp_path):
  """An edit that keeps the file's size (a changed digit) is seen by its modification time alone."""
  _, src, cache = _scene(tmp_path)
  rw.formats.usd.load(src, cache=cache)
  assert _warm(rw.formats.usd.load(src, cache=cache))
  st = os.stat(src)
  text = src.read_text()
  edited = text.replace("(0, 0, 0)", "(0, 0, 1)", 1)
  assert edited != text and len(edited) == len(text)
  src.write_text(edited)
  os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns - 10**9))  # distinct and in the past (see above)
  assert os.stat(src).st_size == st.st_size
  assert not _warm(rw.formats.usd.load(src, cache=cache))


_STAGE = """#usda 1.0
(subLayers = [@later.usda@, @broken.usda@])
def Sphere "ball" (prepend apiSchemas = ["MaterialBindingAPI"]) {
  rel material:binding = </wood>
}
def "part" (references = @part.usda@) {
}
def SphereLight "lamp" (prepend apiSchemas = ["ShapingAPI"]) {
  asset inputs:shaping:ies:file = @lamp.ies@
}
def Material "wood" {
  token outputs:surface.connect = </wood/s.outputs:surface>
  def Shader "s" {
    uniform token info:id = "UsdPreviewSurface"
    color3f inputs:diffuseColor.connect = </wood/t.outputs:rgb>
    token outputs:surface
  }
  def Shader "t" {
    uniform token info:id = "UsdUVTexture"
    asset inputs:file = @wood.<UDIM>.png@
    float3 outputs:rgb
  }
}
"""
_LAYER = '#usda 1.0\n(defaultPrim = "B")\ndef Cube "B" {}\n'
_PNG = np.zeros((4, 4, 3), np.uint8)


@pytest.mark.parametrize(
  "edit",
  [
    lambda d: (d / "later.usda").write_text(_LAYER),
    lambda d: (d / "broken.usda").write_text(_LAYER),
    lambda d: (d / "part.usda").write_text(_LAYER),
    lambda d: write_png(d / "wood.1002.png", _PNG),
    lambda d: (d / "lamp.tlt").write_text("1\n2\n0 90\n1 0.5\n"),
  ],
  ids=["missing sublayer", "broken sublayer", "missing reference", "new UDIM tile", "IES tilt file"],
)
def test_a_file_the_stage_only_names_indirectly_rebuilds(tmp_path, edit):
  src = tmp_path / "scene.usda"
  src.write_text(_STAGE)
  (tmp_path / "broken.usda").write_text("not a stage")
  write_png(tmp_path / "wood.1001.png", _PNG)
  (tmp_path / "lamp.tlt").write_text("1\n2\n0 90\n1 1.0\n")
  (tmp_path / "lamp.ies").write_text("IESNA:LM-63-2002\nTILT=lamp.tlt\n1 1000 1 2 1 1 2 0 0 0\n1 1 10\n0 90\n0\n100 50\n")
  options = rw.SceneOptions(missing_files="report")

  def load() -> rw.Scene:
    return rw.formats.usd.load(src, cache=tmp_path / "cache", options=options)

  load()
  assert _warm(load())
  edit(tmp_path)
  assert not _warm(load())


def test_explicit_cache_file_is_keyed_by_source_and_options(tmp_path):
  """B26: an explicit `cache="x.rayw"` was reused whatever the source and options."""
  _, src, _ = _scene(tmp_path)
  path = tmp_path / "x.rayw"
  rw.formats.usd.load(src, cache=path)
  assert _warm(rw.formats.usd.load(src, cache=path))
  assert not _warm(rw.formats.usd.load(src, cache=path, options=rw.SceneOptions(textures=formats.TextureStorage(max_size=64))))
  _, other, _ = _scene(tmp_path, "other.usda", nquad=2)
  again = rw.formats.usd.load(other, cache=path)
  assert not _warm(again) and again.ninstance == 2


def test_missing_texture_is_a_dependency(tmp_path):
  """B26: a texture missing at build time did not invalidate the cache once it appeared."""
  stage, src, cache = _scene(tmp_path)
  from pxr import Sdf, UsdShade

  mat, shader = preview_material(stage, "/Looks/M")
  tex = UsdShade.Shader.Define(stage, "/Looks/M/Tex")
  tex.CreateIdAttr("UsdUVTexture")
  tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("./tex/base.png")
  shader.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI().CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
  bind(stage.GetPrimAtPath("/Q0"), mat)
  stage.Save()
  options = rw.SceneOptions(missing_files="report")
  cold = rw.formats.usd.load(src, cache=cache, options=options)
  assert cold.nimage == 0
  assert _warm(rw.formats.usd.load(src, cache=cache, options=options))
  (src.parent / "tex").mkdir()
  write_png(src.parent / "tex" / "base.png", np.full((2, 2, 3), 200, np.uint8))
  again = rw.formats.usd.load(src, cache=cache, options=options)
  assert not _warm(again) and again.nimage == 1


def test_converter_change_rebuilds(tmp_path, monkeypatch):
  """The digest of the converter's code is part of the key."""
  _, src, cache = _scene(tmp_path)
  rw.formats.usd.load(src, cache=cache)
  assert _warm(rw.formats.usd.load(src, cache=cache))
  from raywarp.formats.usd import api

  monkeypatch.setattr(api, "CODE", (*api.CODE, "raywarp.cache"))
  assert not _warm(rw.formats.usd.load(src, cache=cache))


def test_stat_files_records_missing_files(tmp_path):
  (tmp_path / "a.png").write_bytes(b"x")
  deps = rayw.stat_files([str(tmp_path / "b.png"), str(tmp_path / "a.png"), str(tmp_path)])
  assert [(os.path.relpath(d.path, tmp_path), d.size) for d in deps] == [(".", -1), ("a.png", 1), ("b.png", -1)]


def test_asset_cache_resolves_as_usd(tmp_path):
  """Cached asset-path resolution gives USD's resolved paths (and falls back where it cannot)."""
  from pxr import Sdf

  from raywarp.formats.usd import util

  (tmp_path / "tex").mkdir()
  (tmp_path / "tex" / "a.png").write_bytes(b"x")
  (tmp_path / "b.png").write_bytes(b"x")
  stage = new_stage(tmp_path)
  prim = stage.DefinePrim("/P")
  values = ["./tex/a.png", "tex/a.png", "b.png", "./missing.png", str(tmp_path / "b.png"), "../nope/c.png", ""]
  attrs = []
  for i, v in enumerate(values):
    a = prim.CreateAttribute(f"inputs:f{i}", Sdf.ValueTypeNames.Asset)
    a.Set(Sdf.AssetPath(v))
    attrs.append(a)
  with util.asset_cache():
    for a in attrs:
      for _ in range(2):  # resolved, then cached
        got, ref = util.get(a), a.Get()
        assert isinstance(got, Sdf.AssetPath), a.GetName()
        assert (got.path, got.resolvedPath) == (ref.path, ref.resolvedPath), a.GetName()


def test_asset_cache_resolves_backslash_paths(tmp_path):
  """A Windows-separator path (3ds Max exports) resolves like its `/` form; a missing one stays a
  dependency under its `/` form."""
  from pxr import Sdf

  from raywarp.formats.usd import util

  (tmp_path / "textures").mkdir()
  (tmp_path / "textures" / "wall.png").write_bytes(b"x")
  stage = new_stage(tmp_path)
  prim = stage.DefinePrim("/P")
  found = prim.CreateAttribute("inputs:file", Sdf.ValueTypeNames.Asset)
  found.Set(Sdf.AssetPath("textures\\wall.png"))
  gone = prim.CreateAttribute("inputs:gone", Sdf.ValueTypeNames.Asset)
  gone.Set(Sdf.AssetPath("textures\\gone.png"))
  with util.asset_cache() as cache:
    for _ in range(2):  # resolved, then cached
      got = util.get(found)
      assert isinstance(got, Sdf.AssetPath)
      assert (got.path, got.resolvedPath) == ("textures\\wall.png", str(tmp_path / "textures" / "wall.png"))
      missing = util.get(gone)
      assert isinstance(missing, Sdf.AssetPath) and not missing.resolvedPath
  layer = gone.GetPropertyStack()[0].layer
  assert cache.missing == {os.path.normpath(layer.ComputeAbsolutePath("textures/gone.png"))}


def test_replaced_file_rebuilds(tmp_path):
  """A source saved through a new file (most editors) is seen by the warm load."""
  stage, src, cache = _scene(tmp_path)
  rw.formats.usd.load(src, cache=cache)
  quad(stage, "/Q2")
  tmp = src.parent / "scene.tmp.usda"
  stage.GetRootLayer().Export(str(tmp))
  os.replace(tmp, src)
  again = rw.formats.usd.load(src, cache=cache)
  assert not _warm(again) and again.ninstance == 2


def test_verify_source_checks_only_the_stage_file(tmp_path):
  """`verify="source"` (prepared caches checked otherwise) compares the stage file alone: an edited
  texture keeps the cache, an edited stage does not; the default compares every file."""
  stage, src, cache = _scene(tmp_path)
  write_png(src.parent / "base.png", np.full((4, 4, 3), 90, np.uint8))
  from pxr import Sdf, UsdShade

  mat, shader = preview_material(stage, "/Looks/M")
  tex = UsdShade.Shader.Define(stage, "/Looks/M/Tex")
  tex.CreateIdAttr("UsdUVTexture")
  tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("./base.png")
  shader.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI().CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
  bind(stage.GetPrimAtPath("/Q0"), mat)
  stage.Save()
  rw.formats.usd.load(src, cache=cache)
  write_png(src.parent / "base.png", np.full((8, 8, 3), 10, np.uint8))
  assert _warm(rw.formats.usd.load(src, cache=cache, verify="source"))
  assert not _warm(rw.formats.usd.load(src, cache=cache))
  with open(src, "a") as f:
    f.write("\n# edited\n")
  assert not _warm(rw.formats.usd.load(src, cache=cache, verify="source"))


def test_an_edit_decodes_only_the_changed_images(tmp_path):
  """A scene read again takes the images whose files did not change from its old file, and is the
  scene a first read builds; an image that failed to decode is tried again."""
  from pxr import Sdf, UsdShade

  stage, src, cache = _scene(tmp_path, nquad=3)
  rng = np.random.default_rng(0)

  def paint(name: str) -> None:
    """Writes other pixels to a texture file."""
    write_png(src.parent / name, rng.integers(0, 256, (8, 8, 3), dtype=np.uint8))

  names = ("a.png", "b.png", "broken.png")
  for i, name in enumerate(names):
    paint(name)
    material, shader = preview_material(stage, f"/Looks/M{i}")
    texture = UsdShade.Shader.Define(stage, f"/Looks/M{i}/Tex")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{name}")
    rgb = texture.ConnectableAPI().CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.GetInput("diffuseColor").ConnectToSource(rgb)
    bind(stage.GetPrimAtPath(f"/Q{i}"), material)
  (src.parent / "broken.png").write_bytes(b"\x89PNG\r\n\x1a\n")
  stage.Save()
  accept = rw.SceneOptions(missing_files="report")
  first = rw.formats.usd.load(src, cache=cache, mips=True, options=accept)
  assert first.report.counts["images.decoded"] == 3
  paint("b.png")
  again = rw.formats.usd.load(src, cache=cache, mips=True, options=accept)
  assert again.report.counts["images.decoded"] == 2 and again.report.dropped == first.report.dropped
  fresh = rw.formats.usd.load(src, cache=tmp_path / "other", mips=True, options=accept)
  assert {k: v.tobytes() for k, v in again.arrays().items()} == {k: v.tobytes() for k, v in fresh.arrays().items()}
