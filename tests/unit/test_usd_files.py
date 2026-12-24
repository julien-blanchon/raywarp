"""USD stages: lights, materials, instancing, and broken input."""

from __future__ import annotations

import builtins
import dataclasses
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdShade

import raywarp as rw
from raywarp.formats.usd.materials import mtlx_direct
from raywarp.formats.usd.materials.context import MeshNeeds, ShadeContext, StageFrame
from raywarp.formats.usd.materials.mdl import bake as mdl_bake
from raywarp.formats.usd.materials.mdl import dag as mdl_dag
from raywarp.formats.usd.materials.mdl import load as mdl_load
from raywarp.formats.usd.materials.mdl import memo as mdl_memo
from raywarp.formats.usd.materials.mdl import ops as mdl_ops
from raywarp.formats.usd.materials.mdl.converter import ERROR as MDL_ERROR
from raywarp.formats.usd.materials.mdl.values import Lin, Node, TexDecl, TexTerm, UnsupportedError, UvMap
from raywarp.scene.build import displacement
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.images import mips
from raywarp.scene.model.material import Material
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.types import AlphaMode, InstanceFlags, MaterialFlags, Slot, TextureId, TextureRef


def _write_png(path: Path, arr: np.ndarray) -> Path:
  Image.fromarray(arr).save(path)
  return path


def _unit_quad(mesh: UsdGeom.Mesh, z: float = 0.0) -> None:
  """Gives `mesh` one unit square, facing +Z at height `z`."""
  mesh.CreatePointsAttr([(0, 0, z), (1, 0, z), (1, 1, z), (0, 1, z)])
  mesh.CreateFaceVertexCountsAttr([4])
  mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])


def _bind_broken_mdl(stage: Usd.Stage, path: str, mdl_name: str, inputs: dict[str, tuple[Sdf.ValueTypeName, object]]) -> None:
  mesh = UsdGeom.Mesh.Define(stage, f"{path}_mesh")
  mesh.CreatePointsAttr([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
  mesh.CreateFaceVertexCountsAttr([4])
  mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
  mat = UsdShade.Material.Define(stage, path)
  sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
  sh.SetSourceAsset(Sdf.AssetPath(mdl_name), "mdl")
  sh.SetSourceAssetSubIdentifier("MissingMat", "mdl")
  for name, (vtype, val) in inputs.items():
    sh.CreateInput(name, vtype).Set(val)
  mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
  UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


class _NoBaker:
  def convert(self, ctx: ShadeContext, shader: UsdShade.Shader) -> tuple[rw.Material, MeshNeeds]:
    raise AssertionError("unexpected baker call")

  def dependencies(self) -> list[str]:
    return []


def _shade_ctx() -> ShadeContext:
  return ShadeContext(
    builder=SceneBuilder(),
    report=LoadReport(),
    max_texture_size=None,
    time=Usd.TimeCode.Default(),
    baker=_NoBaker(),
    frame=StageFrame(meters_per_unit=1.0, stage_from_scene=np.eye(3, dtype=np.float64)),
    contexts=("mtlx",),
  )


ROOT = Path(__file__).resolve().parents[2]


SCENES = ROOT / "tests" / "data" / "scenes"


def _block_materialx(monkeypatch: pytest.MonkeyPatch) -> None:
  """Makes the `MaterialX` package missing."""
  from raywarp.formats.usd import materials

  monkeypatch.setitem(sys.modules, "MaterialX", None)
  monkeypatch.delitem(sys.modules, "raywarp.formats.usd.materials.materialx", raising=False)
  monkeypatch.delattr(materials, "materialx", raising=False)


REPO = Path(__file__).resolve().parents[2]


CUTOUTS_USDA = REPO / "tests" / "data" / "scenes" / "cutouts.usda"


def test_usd_mirrored_light_and_dome_pole_axis_and_light_linking(tmp_path: Path) -> None:
  """Mirrored lights/domes stay right-handed, DomeLight honors inputs:poleAxis, and light linking
  uses longest-prefix specificity + safely ignores synthetic PointInstancer light paths."""
  pytest.importorskip("pxr")
  from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

  from raywarp.formats.usd.stage import lux

  stage = Usd.Stage.CreateNew(str(tmp_path / "lux.usda"))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)

  # Mirrored RectLight (negative X scale -> det < 0).
  rect = UsdLux.RectLight.Define(stage, "/World/MirroredRect")
  rect.CreateIntensityAttr(5.0)
  rect.AddScaleOp().Set(Gf.Vec3f(-1.0, 1.0, 1.0))

  # Mirrored plain DomeLight with inputs:poleAxis = "Z".
  dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
  dome.CreateIntensityAttr(1.0)
  dome.GetPrim().CreateAttribute("inputs:poleAxis", Sdf.ValueTypeNames.Token).Set("Z")
  dome.AddScaleOp().Set(Gf.Vec3f(-1.0, 1.0, 1.0))

  # Geometry for light-linking longest-prefix specificity test:
  # includeRoot=True, exclude /World/Room, re-include /World/Room/Lamp.
  UsdGeom.Xform.Define(stage, "/World/Room")
  UsdGeom.Cube.Define(stage, "/World/Room/Chair")
  UsdGeom.Cube.Define(stage, "/World/Room/Lamp")
  UsdGeom.Cube.Define(stage, "/World/Other")

  rect_prim = rect.GetPrim()
  rect_prim.CreateAttribute("collection:lightLink:includeRoot", Sdf.ValueTypeNames.Bool).Set(True)
  rect_prim.CreateRelationship("collection:lightLink:excludes").SetTargets([Sdf.Path("/World/Room")])
  rect_prim.CreateRelationship("collection:lightLink:includes").SetTargets([Sdf.Path("/World/Room/Lamp")])

  # PointInstancer emitting a light (synthetic path /World/PI[0]/Spot).
  proto_root = UsdGeom.Xform.Define(stage, "/World/Protos/SpotProto")
  spot = UsdLux.SphereLight.Define(stage, "/World/Protos/SpotProto/Spot")
  spot.CreateIntensityAttr(2.0)
  pi = UsdGeom.PointInstancer.Define(stage, "/World/PI")
  pi.CreatePrototypesRel().SetTargets([proto_root.GetPath()])
  pi.CreateProtoIndicesAttr([0])
  pi.CreatePositionsAttr([Gf.Vec3f(1, 0, 0)])
  stage.Save()

  builder = rw.formats.usd.read(tmp_path / "lux.usda")
  scene = builder.build()

  # All emitted lights & environments must be right-handed (det > 0).
  assert len(scene.lights) == 2
  for li in range(len(scene.lights)):
    assert float(np.linalg.det(scene.lights.xform[li, :, :3])) > 0.99
  assert len(scene.environments) == 1
  assert float(np.linalg.det(scene.environments.rotation[0])) > 0.99
  # DomeLight with inputs:poleAxis="Z" and X-mirror matches _EXR_Z after X-flip.
  np.testing.assert_allclose(scene.environments.rotation[0], lux._EXR_Z, atol=1e-6)

  # Light linking masks: Lamp and Other lit by MirroredRect, Chair excluded.
  paths = scene.instances.paths.tolist()
  ll = scene.meta["light_linking"]
  assert isinstance(ll, dict)
  inst_masks = ll["inst_light_link"]
  light_masks = ll["light_link"]
  assert isinstance(inst_masks, list) and isinstance(light_masks, list)
  rect_idx = next(i for i, p in enumerate(scene.lights.paths.tolist()) if p == "/World/MirroredRect")
  bit = light_masks[rect_idx]
  assert isinstance(bit, int)
  by_path = {p: int(m) for p, m in zip(paths, inst_masks, strict=True) if isinstance(m, int)}
  assert bool(by_path["/World/Room/Lamp"] & bit) is True
  assert bool(by_path["/World/Other"] & bit) is True
  assert bool(by_path["/World/Room/Chair"] & bit) is False


def test_usd_mdl_black_specular_gives_zero_weight() -> None:
  """MDL _specular with black tint (0, 0, 0) sets specular_weight=0.0 instead of 1.0."""
  from raywarp.formats.usd.materials.mdl import surface

  class _FakeWriter:
    def __init__(self) -> None:
      self.mat = Material()
      self.fields: dict[str, tuple[str, float]] = {}

    def const(self, path: str, n: int):
      if path == "ior":
        return (1.5, 1.5, 1.5)
      if path.endswith(".weight"):
        return (1.0,)
      if path.endswith(".grazing_reflectivity"):
        return (1.0,)
      return None

    def mean(self, path: str, n: int, default: float):
      if path.endswith(".normal_reflectivity"):
        return (0.04,)
      if path.endswith(".layer.tint"):
        return (0.0, 0.0, 0.0)
      return (default,) * n

    def set(self, **kw) -> None:
      import dataclasses

      self.mat = dataclasses.replace(self.mat, **kw)

    def field(self, field: str, slot, path: str, *, kind: str, factor: float = 1.0, extra=None) -> None:
      del slot, kind, extra
      self.fields[field] = (path, factor)

    def report(self, *args, **kwargs) -> None:
      del args, kwargs

  w = _FakeWriter()
  found = SimpleNamespace(specular="s", metal=None, transmission=None)
  surface._specular(w, found)  # type: ignore[arg-type]
  assert w.fields["specular_weight"][1] == pytest.approx(0.0)


def test_usd_preview_specular_workflow_uses_colorspace_decode(tmp_path: Path) -> None:
  """`bake_specular_workflow` converts non-sRGB color spaces via colorspace.decode."""
  pytest.importorskip("pxr")
  from pxr import Sdf, Usd, UsdGeom, UsdShade

  # 50% encoded grey: gamma 2.2 -> 0.5**2.2 ≈ 0.2176, whereas linear would leave 0.5.
  _write_png(tmp_path / "diff.png", np.full((4, 4, 3), 128, np.uint8))
  _write_png(tmp_path / "spec.png", np.full((4, 4, 3), 0, np.uint8))

  stage = Usd.Stage.CreateNew(str(tmp_path / "specwf.usda"))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  mesh = UsdGeom.Mesh.Define(stage, "/World/M")
  mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
  mesh.CreateFaceVertexCountsAttr([3])
  mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
  pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
  pv.Set([(0, 0), (1, 0), (0, 1)])

  mat = UsdShade.Material.Define(stage, "/World/Mat")
  surf = UsdShade.Shader.Define(stage, "/World/Mat/Surf")
  surf.CreateIdAttr("UsdPreviewSurface")
  surf.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
  mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")

  st = UsdShade.Shader.Define(stage, "/World/Mat/ST")
  st.CreateIdAttr("UsdPrimvarReader_float2")
  st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

  td = UsdShade.Shader.Define(stage, "/World/Mat/Diff")
  td.CreateIdAttr("UsdUVTexture")
  td_file = td.CreateInput("file", Sdf.ValueTypeNames.Asset)
  td_file.Set("./diff.png")
  td_file.GetAttr().SetColorSpace("g22_rec709_scene")
  td.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
  surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(td.ConnectableAPI(), "rgb")

  ts = UsdShade.Shader.Define(stage, "/World/Mat/Spec")
  ts.CreateIdAttr("UsdUVTexture")
  ts.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("./spec.png")
  ts.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
  ts.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
  surf.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(ts.ConnectableAPI(), "rgb")

  UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
  stage.Save()

  scene = rw.formats.usd.read(tmp_path / "specwf.usda").build()
  mid = int(scene.instances.material[0])
  base_tex = int(scene.materials.tex[mid, Slot.BASE_COLOR])
  assert base_tex >= 0
  rgb_u8 = scene.images.level(int(scene.textures.image[base_tex]))[0, 0, :3]
  # 0.502**2.2 ≈ 0.2195 -> /0.96 ≈ 0.2286 -> sRGB u8 ~131 (NOT ~188 if decoded linearly).
  assert 125 <= int(rgb_u8[0]) <= 136


def test_usd_udim_caps_out_of_range_tiles(tmp_path: Path) -> None:
  """UDIM tile listing caps valid tiles to 1001..1100 so tex_9999.png cannot OOM."""
  pytest.importorskip("pxr")
  from pxr import Usd

  from raywarp.formats.usd.materials import udim

  _write_png(tmp_path / "tex_1001.png", np.full((4, 4, 3), 200, np.uint8))
  _write_png(tmp_path / "tex_9999.png", np.full((4, 4, 3), 100, np.uint8))
  stage = Usd.Stage.CreateNew(str(tmp_path / "u.usda"))
  tiles = udim.tile_set("./tex_<UDIM>.png", stage.GetRootLayer(), (0.0, 0.0, 0.0, 1.0))
  assert tiles is not None
  assert tiles.grid == (1, 1)
  assert len(tiles.tiles) == 1


def test_usd_mesh_rejects_negative_counts_and_nan_points(tmp_path: Path) -> None:
  """Negative faceVertexCounts and non-finite points are cleanly dropped instead of crashing."""
  pytest.importorskip("pxr")
  from pxr import Usd, UsdGeom

  stage = Usd.Stage.CreateNew(str(tmp_path / "bad_mesh.usda"))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

  # Negative faceVertexCounts summing to len(indices) == 3.
  m1 = UsdGeom.Mesh.Define(stage, "/World/NegCounts")
  m1.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
  m1.CreateFaceVertexCountsAttr([-3, 6])
  m1.CreateFaceVertexIndicesAttr([0, 1, 2])

  # Non-finite points.
  m2 = UsdGeom.Mesh.Define(stage, "/World/NanPoints")
  m2.CreatePointsAttr([(0, 0, 0), (float("nan"), 0, 0), (0, 1, 0)])
  m2.CreateFaceVertexCountsAttr([3])
  m2.CreateFaceVertexIndicesAttr([0, 1, 2])

  # One valid mesh so stage still produces geometry.
  m3 = UsdGeom.Mesh.Define(stage, "/World/Good")
  m3.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
  m3.CreateFaceVertexCountsAttr([3])
  m3.CreateFaceVertexIndicesAttr([0, 1, 2])
  stage.Save()

  scene = rw.formats.usd.read(tmp_path / "bad_mesh.usda").build()
  assert scene.ninstance == 1
  assert "Mesh.invalid_topology" in scene.report.dropped
  assert "Mesh.points.non_finite" in scene.report.dropped


def test_usd_invisible_instanceable_point_instancer_prototype_pruned(tmp_path: Path) -> None:
  """An invisible instanceable PointInstancer prototype does not emit instances."""
  pytest.importorskip("pxr")
  from pxr import Gf, Usd, UsdGeom

  stage = Usd.Stage.CreateNew(str(tmp_path / "pi_inv.usda"))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  src = stage.CreateClassPrim("/ClassProto")
  UsdGeom.Cube.Define(stage, "/ClassProto/Box")

  proto = stage.DefinePrim("/World/Protos/HiddenInst", "Xform")
  proto.GetReferences().AddInternalReference(src.GetPath())
  proto.SetInstanceable(True)
  UsdGeom.Imageable(proto).CreateVisibilityAttr(UsdGeom.Tokens.invisible)

  pi = UsdGeom.PointInstancer.Define(stage, "/World/PI")
  pi.CreatePrototypesRel().SetTargets([proto.GetPath()])
  pi.CreateProtoIndicesAttr([0])
  pi.CreatePositionsAttr([Gf.Vec3f(0, 0, 0)])
  stage.Save()

  scene = rw.formats.usd.read(tmp_path / "pi_inv.usda").build()
  assert scene.ninstance == 0


def test_usd_preview_semi_opaque_plastic_and_binary_fence_mask(tmp_path: Path) -> None:
  """A colored dielectric of constant opacity is blended, a black one a clear thin wall, and a
  binary wire-fence opacity texture without `opacityThreshold` builds as `AlphaMode.MASK`, a
  smooth gradient as `AlphaMode.BLEND`."""
  pytest.importorskip("pxr")
  from pxr import Sdf, Usd, UsdGeom, UsdShade

  import raywarp.formats.usd

  # Create a binary chain-link fence PNG (0 and 255 with tiny edge) and a smooth gradient PNG.
  fence = np.zeros((64, 64, 4), dtype=np.uint8)
  fence[:, :, :3] = 180
  fence[::8, :, 3] = 255
  fence[:, ::8, 3] = 255
  fence_path = tmp_path / "fence.png"
  Image.fromarray(fence, "RGBA").save(fence_path)

  grad = np.zeros((64, 64, 4), dtype=np.uint8)
  grad[:, :, :3] = 200
  grad[:, :, 3] = np.linspace(0, 255, 64, dtype=np.uint8)[None, :]
  grad_path = tmp_path / "grad.png"
  Image.fromarray(grad, "RGBA").save(grad_path)

  stage = Usd.Stage.CreateNew(str(tmp_path / "preview_ops.usda"))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

  def _make_mat(name: str, tex_path: Path | None = None, **vals: float | tuple[float, float, float]) -> object:
    mat = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    s = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/S")
    s.CreateIdAttr("UsdPreviewSurface")
    for k, v in vals.items():
      if isinstance(v, tuple):
        s.CreateInput(k, Sdf.ValueTypeNames.Color3f).Set(v)
      else:
        s.CreateInput(k, Sdf.ValueTypeNames.Float).Set(float(v))
    if tex_path is not None:
      t = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/Tex")
      t.CreateIdAttr("UsdUVTexture")
      t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(tex_path))
      t.CreateOutput("a", Sdf.ValueTypeNames.Float)
      s.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(t.ConnectableAPI(), "a")
    mat.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return mat

  plastic = _make_mat("SemiOpaquePlastic", diffuseColor=(0.2, 0.4, 0.8), opacity=0.85, ior=1.5, roughness=0.1, metallic=0.0)
  clear_glass = _make_mat("ClearGlass", diffuseColor=(0.0, 0.0, 0.0), opacity=0.15, ior=1.5, roughness=0.05, metallic=0.0)
  fence_mat = _make_mat("WireFence", tex_path=fence_path, diffuseColor=(0.3, 0.3, 0.3), roughness=0.4)
  grad_mat = _make_mat("SoftGrad", tex_path=grad_path, diffuseColor=(0.8, 0.8, 0.8), roughness=0.4)

  for i, m in enumerate((plastic, clear_glass, fence_mat, grad_mat)):
    q = UsdGeom.Mesh.Define(stage, f"/World/Q{i}")
    _unit_quad(q, z=i)
    UsdShade.MaterialBindingAPI.Apply(q.GetPrim()).Bind(m)

  builder = raywarp.formats.usd.read(stage)
  mats = {m.name: m for m in builder.materials}
  modes = dict(zip(mats, builder.build().materials.ext_alpha_mode.tolist(), strict=True))

  pm = mats["/World/Looks/SemiOpaquePlastic"]
  assert pm.ext.alpha_mode == AlphaMode.BLEND
  assert pm.geometry_opacity == pytest.approx(0.85) and pm.transmission_weight == 0.0

  gm = mats["/World/Looks/ClearGlass"]
  assert gm.transmission_weight == pytest.approx(0.85)
  assert gm.geometry_thin_walled is True
  assert gm.ext.alpha_mode == AlphaMode.OPAQUE

  assert modes["/World/Looks/WireFence"] == AlphaMode.MASK
  assert mats["/World/Looks/WireFence"].ext.alpha_cutoff == pytest.approx(0.5)
  assert modes["/World/Looks/SoftGrad"] == AlphaMode.BLEND


def test_broken_mdl_returns_visible_magenta_error_without_silent_guess(tmp_path) -> None:
  """Failed MDL shaders (whether or not inputs are authored) visibly return `#FF00FF` `baker.ERROR`
  instead of silently masking broken compiles with scraped parameter guesses."""
  stage_path = tmp_path / "mdl_fallback_p0_9.usda"
  stage = Usd.Stage.CreateNew(str(stage_path))
  _bind_broken_mdl(
    stage,
    "/Looks/CanisterGlass",
    "MissingOmniGlass.mdl",
    {
      "glass_color": (Sdf.ValueTypeNames.Color3f, (0.85, 0.92, 0.90)),
      "frosting_roughness": (Sdf.ValueTypeNames.Float, 0.08),
      "glass_ior": (Sdf.ValueTypeNames.Float, 1.52),
      "thin_walled": (Sdf.ValueTypeNames.Bool, True),
    },
  )
  _bind_broken_mdl(
    stage,
    "/Looks/BrushedSurface",
    "MissingOmniSurface.mdl",
    {
      "diffuse_reflection_color": (Sdf.ValueTypeNames.Color3f, (0.3, 0.35, 0.4)),
      "specular_reflection_roughness": (Sdf.ValueTypeNames.Float, 0.25),
      "metalness": (Sdf.ValueTypeNames.Float, 0.9),
    },
  )
  _bind_broken_mdl(stage, "/Looks/EmptyBroken", "Nowhere.mdl", {})
  stage.GetRootLayer().Save()

  builder = rw.formats.usd.read(stage_path)
  mats = {m.name: m for m in builder._materials}

  assert mats["/Looks/CanisterGlass"].base_color == MDL_ERROR.base_color
  assert mats["/Looks/BrushedSurface"].base_color == MDL_ERROR.base_color
  assert mats["/Looks/EmptyBroken"].base_color == MDL_ERROR.base_color
  assert "material.mdl_fallback_inputs" not in builder.report.approximated


def test_usd_preview_surface_opacity_is_coverage_or_clear_glass(tmp_path: Path) -> None:
  pytest.importorskip("pxr")
  from pxr import Sdf, Usd, UsdGeom, UsdShade

  import raywarp.formats.usd

  stage = Usd.Stage.CreateNew(str(tmp_path / "glass.usda"))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  mesh = UsdGeom.Mesh.Define(stage, "/World/Pane")
  _unit_quad(mesh)

  def _make_mat(name: str, **vals: float | str | tuple[float, float, float]) -> object:
    mat = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    s = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/S")
    s.CreateIdAttr("UsdPreviewSurface")
    for k, v in vals.items():
      if isinstance(v, tuple):
        s.CreateInput(k, Sdf.ValueTypeNames.Color3f).Set(v)
      elif isinstance(v, str):
        s.CreateInput(k, Sdf.ValueTypeNames.Token).Set(v)
      else:
        s.CreateInput(k, Sdf.ValueTypeNames.Float).Set(float(v))
    mat.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return mat

  # A constant opacity below 1 with a diffuse color: coverage (the diffuse share, what is behind).
  glass = _make_mat("Glass", diffuseColor=(0.9, 0.96, 1.0), opacity=0.15, ior=1.52, roughness=0.02, metallic=0.0)
  # No diffuse share: a clear thin wall.
  solid = _make_mat("SolidGlass", opacity=0.0, ior=1.52, roughness=0.01, metallic=0.0)
  black_glass = _make_mat("BlackGlass", diffuseColor=(0.0, 0.0, 0.0), opacity=0.15, ior=1.5, roughness=0.05, metallic=0.0)
  veil = _make_mat("Presence", diffuseColor=(1.0, 1.0, 1.0), opacity=0.3, ior=1.5, roughness=0.05, opacityMode="presence")
  rough = _make_mat("Rough", diffuseColor=(0.8, 0.8, 0.8), opacity=0.4, ior=1.5, roughness=0.5)

  for i, m in enumerate((glass, solid, black_glass, veil, rough)):
    q = UsdGeom.Mesh.Define(stage, f"/World/Q{i}")
    _unit_quad(q, z=i)
    UsdShade.MaterialBindingAPI.Apply(q.GetPrim()).Bind(m)

  builder = raywarp.formats.usd.read(stage)
  mats = {m.name: m for m in builder.materials}

  sm = mats["/World/Looks/SolidGlass"]
  assert sm.transmission_weight == pytest.approx(1.0)
  assert sm.transmission_color == pytest.approx((1.0, 1.0, 1.0))
  assert sm.geometry_thin_walled is True
  assert sm.ext.alpha_mode == rw.scene.AlphaMode.OPAQUE

  bm = mats["/World/Looks/BlackGlass"]
  assert bm.transmission_weight == pytest.approx(0.85)
  assert bm.transmission_color == pytest.approx((1.0, 1.0, 1.0))
  assert bm.geometry_thin_walled is True
  assert bm.ext.alpha_mode == rw.scene.AlphaMode.OPAQUE

  for name, opacity in (("Glass", 0.15), ("Presence", 0.3), ("Rough", 0.4)):
    m = mats[f"/World/Looks/{name}"]
    assert m.transmission_weight == 0.0 and m.geometry_opacity == pytest.approx(opacity), name
    assert m.ext.alpha_mode == rw.scene.AlphaMode.BLEND, name


def test_materialx_uv_aliases_and_mdl_version_clamp(tmp_path: Path) -> None:
  pxr = pytest.importorskip("pxr")
  pytest.importorskip("MaterialX")
  from raywarp.formats.usd.materials import materialx
  from raywarp.scene.model.report import LoadReport

  _write_png(tmp_path / "albedo.png", np.full((2, 2, 3), 200, np.uint8))

  for uv_name, expected_idx in (("UVMap", 0), ("st0", 0), ("map1", 0), ("UVW", 0), ("st_1", 1), ("UVMap.001", 1), ("map2", 1)):
    stage = pxr.Usd.Stage.CreateNew(str(tmp_path / f"uv_{uv_name}.usda"))
    mat = pxr.UsdShade.Material.Define(stage, "/Looks/M")
    surf = pxr.UsdShade.Shader.Define(stage, "/Looks/M/S")
    surf.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
    img = pxr.UsdShade.Shader.Define(stage, "/Looks/M/Img")
    img.CreateIdAttr("ND_image_color3")
    img.CreateInput("file", pxr.Sdf.ValueTypeNames.Asset).Set("albedo.png")
    uv = pxr.UsdShade.Shader.Define(stage, "/Looks/M/UV")
    uv.CreateIdAttr("ND_geompropvalue_vector2")
    uv.CreateInput("geomprop", pxr.Sdf.ValueTypeNames.String).Set(uv_name)
    img.CreateInput("texcoord", pxr.Sdf.ValueTypeNames.Float2).ConnectToSource(
      uv.CreateOutput("out", pxr.Sdf.ValueTypeNames.Float2)
    )
    surf.CreateInput("base_color", pxr.Sdf.ValueTypeNames.Color3f).ConnectToSource(
      img.CreateOutput("out", pxr.Sdf.ValueTypeNames.Color3f)
    )
    mat.CreateSurfaceOutput("mtlx").ConnectToSource(surf.CreateOutput("out", pxr.Sdf.ValueTypeNames.Token))

    report = LoadReport()
    net = materialx.from_shader(surf, report)
    materialx.generate(net, report, surf.GetPrim())
    node = net.document.getNode("UV")
    assert node.getCategory() == "texcoord" and node.getInputValue("index") == expected_idx
    assert not any(k.startswith("mtlx.geomprop:") for k in report.dropped), (uv_name, report.dropped)

  # MDL 1.11+ generated by MaterialX 1.39.6+ clamps cleanly to vendored 1.10.
  src_111 = (
    "mdl 1.11;\n"
    "using ::materialx::stdlib_1_11 import *;\n"
    "using ::materialx::pbrlib_1_11 import *;\n"
    "export material mtlx_material() = material();\n"
  )
  clamped = materialx._clamp_mdl_version(src_111)
  assert "mdl 1.10;" in clamped
  assert "::materialx::stdlib_1_10" in clamped
  assert "::materialx::pbrlib_1_10" in clamped
  assert "1_11" not in clamped


def test_materialx_direct_standard_surface_and_udim_without_materialx_pkg(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  pytest.importorskip("pxr")
  from pxr import Sdf, Usd, UsdGeom, UsdShade

  import raywarp.formats.usd

  _write_png(tmp_path / "base.1001.png", np.full((4, 4, 3), (220, 40, 40), np.uint8))
  _write_png(tmp_path / "base.1002.png", np.full((4, 4, 3), (40, 220, 40), np.uint8))

  stage = Usd.Stage.CreateNew(str(tmp_path / "blender_mtlx.usda"))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

  def _quad(name: str, mat: object) -> None:
    m = UsdGeom.Mesh.Define(stage, f"/World/{name}")
    _unit_quad(m)
    pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("UVMap", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)

  # Glass + SSS + Anisotropy + Sheen Standard Surface with sibling UsdPreviewSurface.
  mat_glass = UsdShade.Material.Define(stage, "/World/Looks/GlassSS")
  ss = UsdShade.Shader.Define(stage, "/World/Looks/GlassSS/SS")
  ss.CreateIdAttr("ND_standard_surface_surfaceshader")
  ss.CreateInput("transmission", Sdf.ValueTypeNames.Float).Set(1.0)
  ss.CreateInput("transmission_color", Sdf.ValueTypeNames.Color3f).Set((0.8, 0.95, 1.0))
  ss.CreateInput("specular_IOR", Sdf.ValueTypeNames.Float).Set(1.52)
  ss.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).Set(0.03)
  ss.CreateInput("specular_anisotropy", Sdf.ValueTypeNames.Float).Set(0.4)
  ss.CreateInput("subsurface", Sdf.ValueTypeNames.Float).Set(0.25)
  ss.CreateInput("sheen", Sdf.ValueTypeNames.Float).Set(0.5)
  ss.CreateInput("sheen_color", Sdf.ValueTypeNames.Color3f).Set((0.9, 0.7, 0.5))
  mat_glass.CreateSurfaceOutput("mtlx").ConnectToSource(ss.CreateOutput("out", Sdf.ValueTypeNames.Token))
  # Lossy sibling UsdPreviewSurface (opacity=1.0) should NOT win over MaterialX!
  prev = UsdShade.Shader.Define(stage, "/World/Looks/GlassSS/Preview")
  prev.CreateIdAttr("UsdPreviewSurface")
  prev.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((1.0, 1.0, 1.0))
  mat_glass.CreateSurfaceOutput().ConnectToSource(prev.CreateOutput("surface", Sdf.ValueTypeNames.Token))
  _quad("GlassQ", mat_glass)

  # Textured OpenPBR with UDIM + UVMap geompropvalue.
  mat_udim = UsdShade.Material.Define(stage, "/World/Looks/UdimPBR")
  pbr = UsdShade.Shader.Define(stage, "/World/Looks/UdimPBR/PBR")
  pbr.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
  uv = UsdShade.Shader.Define(stage, "/World/Looks/UdimPBR/UV")
  uv.CreateIdAttr("ND_geompropvalue_vector2")
  uv.CreateInput("geomprop", Sdf.ValueTypeNames.String).Set("UVMap")
  img = UsdShade.Shader.Define(stage, "/World/Looks/UdimPBR/Img")
  img.CreateIdAttr("ND_image_color3")
  img.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("base.<UDIM>.png")
  img.CreateInput("texcoord", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.CreateOutput("out", Sdf.ValueTypeNames.Float2))
  pbr.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(img.CreateOutput("out", Sdf.ValueTypeNames.Color3f))
  mat_udim.CreateSurfaceOutput("mtlx").ConnectToSource(pbr.CreateOutput("out", Sdf.ValueTypeNames.Token))
  _quad("UdimQ", mat_udim)
  stage.GetRootLayer().Save()

  # Simulate environment where MaterialX Python package is NOT installed.
  real_import = builtins.__import__

  def _no_mtlx(name: str, *args, **kwargs):
    if name == "MaterialX" or name.startswith("MaterialX.") or name == "raywarp.formats.usd.materials.materialx":
      raise ModuleNotFoundError("No module named 'MaterialX'", name="MaterialX")
    return real_import(name, *args, **kwargs)

  monkeypatch.setattr(builtins, "__import__", _no_mtlx)
  monkeypatch.delitem(sys.modules, "raywarp.formats.usd.materials.materialx", raising=False)

  builder = raywarp.formats.usd.read(str(tmp_path / "blender_mtlx.usda"))
  mats = {m.name: m for m in builder.materials}

  g = mats["/World/Looks/GlassSS"]
  assert g.transmission_weight == pytest.approx(1.0)
  assert g.transmission_color == pytest.approx((0.8, 0.95, 1.0))
  assert g.specular_ior == pytest.approx(1.52)
  assert g.specular_roughness == pytest.approx(0.03)
  assert g.extras is not None
  assert g.extras.specular_roughness_anisotropy == pytest.approx(0.4)
  assert builder.report.approximated["mtlx.subsurface(its color blended into the base color)"] == 1
  assert g.extras.fuzz_weight == pytest.approx(0.5)
  assert g.extras.fuzz_color == pytest.approx((0.9, 0.7, 0.5))

  u = mats["/World/Looks/UdimPBR"]
  ref = u.texture(rw.scene.Slot.BASE_COLOR)
  assert ref is not None
  assert ref.uv_xform[0][0] == pytest.approx(0.5)  # 2-column UDIM atlas (1001, 1002)
  assert ref.uv_xform[1][1] == pytest.approx(1.0)
  assert builder.report.counts["mtlx.image.udim"] >= 1


def test_materialx_udim_scales_texcoord_in_mdl_generator(tmp_path: Path) -> None:
  pxr = pytest.importorskip("pxr")
  pytest.importorskip("MaterialX")
  from raywarp.formats.usd.materials import materialx
  from raywarp.scene.model.report import LoadReport

  _write_png(tmp_path / "tile.1001.png", np.full((2, 2, 3), 180, np.uint8))
  _write_png(tmp_path / "tile.1002.png", np.full((2, 2, 3), 90, np.uint8))

  stage = pxr.Usd.Stage.CreateNew(str(tmp_path / "udim_mtlx.usda"))
  mat = pxr.UsdShade.Material.Define(stage, "/Looks/M")
  surf = pxr.UsdShade.Shader.Define(stage, "/Looks/M/S")
  surf.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
  img = pxr.UsdShade.Shader.Define(stage, "/Looks/M/Img")
  img.CreateIdAttr("ND_image_color3")
  img.CreateInput("file", pxr.Sdf.ValueTypeNames.Asset).Set("tile.<UDIM>.png")
  surf.CreateInput("base_color", pxr.Sdf.ValueTypeNames.Color3f).ConnectToSource(
    img.CreateOutput("out", pxr.Sdf.ValueTypeNames.Color3f)
  )
  mat.CreateSurfaceOutput("mtlx").ConnectToSource(surf.CreateOutput("out", pxr.Sdf.ValueTypeNames.Token))
  stage.GetRootLayer().Save()

  report = LoadReport()
  udims: dict[tuple[str, str], object] = {}
  net = materialx.from_shader(surf, report, udims=udims)  # type: ignore[arg-type]
  assert len(net.udims) == 1
  out = materialx.generate(net, report, surf.GetPrim())
  assert len(out.inputs) == 1
  assert "mtlx.image.udim" not in report.dropped
  assert report.counts["mtlx.image.udim"] == 1


def test_authored_first_uses_asset_cache_for_backslash_and_missing(tmp_path: Path) -> None:
  pytest.importorskip("pxr")
  from pxr import Sdf, Usd, UsdLux

  from raywarp.formats.usd import util

  tex_dir = tmp_path / "textures"
  tex_dir.mkdir()
  target = _write_png(tex_dir / "sky.png", np.full((2, 2, 3), 128, np.uint8))

  stage = Usd.Stage.CreateNew(str(tmp_path / "dome.usda"))
  dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
  dome.CreateTextureFileAttr(Sdf.AssetPath(r"textures\sky.png"))
  missing_dome = UsdLux.DomeLight.Define(stage, "/World/Missing")
  missing_dome.CreateTextureFileAttr(Sdf.AssetPath("textures/does_not_exist.hdr"))
  stage.GetRootLayer().Save()

  report = rw.scene.LoadReport()
  with util.asset_cache() as cache:
    resolved = util.asset_value(dome.GetPrim(), ("inputs:texture:file",), Usd.TimeCode.Default(), report)
    missing = util.asset_value(missing_dome.GetPrim(), ("inputs:texture:file",), Usd.TimeCode.Default(), report)
    assert Path(resolved) == target
    assert missing == "" and list(report.missing) == ["textures/does_not_exist.hdr"]
    assert any(p.endswith("textures/does_not_exist.hdr") for p in cache.missing)


def test_non_latlong_dome_under_rtx_legacy_uses_exr_latlong_frame(tmp_path: Path) -> None:
  pxr = pytest.importorskip("pxr")
  import raywarp.formats.usd
  from raywarp.formats.usd.options import Dialect, Options
  from raywarp.formats.usd.stage.lux import _EXR_Z

  _write_png(tmp_path / "ball.png", np.full((8, 8, 3), 200, np.uint8))
  stage = pxr.Usd.Stage.CreateNew(str(tmp_path / "legacy_ball.usda"))
  pxr.UsdGeom.SetStageUpAxis(stage, pxr.UsdGeom.Tokens.z)
  dome = pxr.UsdLux.DomeLight.Define(stage, "/World/Dome")
  dome.CreateTextureFileAttr("ball.png")
  dome.CreateTextureFormatAttr("mirroredBall")
  stage.GetRootLayer().Save()

  scene = raywarp.formats.usd.read(stage, adapter=Options(lux_dialect=Dialect.RTX_LEGACY)).build()
  np.testing.assert_allclose(scene.environments.rotation[0], _EXR_Z, atol=1e-5)


def test_upload_preserves_usd_camera_lens_distortion(tmp_path: Path) -> None:
  pxr = pytest.importorskip("pxr")
  import raywarp.formats.usd

  stage = pxr.Usd.Stage.CreateNew(str(tmp_path / "fisheye.usda"))
  pxr.UsdGeom.SetStageUpAxis(stage, pxr.UsdGeom.Tokens.z)
  cam = pxr.UsdGeom.Camera.Define(stage, "/World/FisheyeCam")
  p = cam.GetPrim()
  p.CreateAttribute("omni:lensdistortion:model", pxr.Sdf.ValueTypeNames.Token).Set("opencvFisheye")
  p.CreateAttribute("omni:lensdistortion:opencvFisheye:fx", pxr.Sdf.ValueTypeNames.Float).Set(320.0)
  p.CreateAttribute("omni:lensdistortion:opencvFisheye:fy", pxr.Sdf.ValueTypeNames.Float).Set(320.0)
  p.CreateAttribute("omni:lensdistortion:opencvFisheye:cx", pxr.Sdf.ValueTypeNames.Float).Set(320.0)
  p.CreateAttribute("omni:lensdistortion:opencvFisheye:cy", pxr.Sdf.ValueTypeNames.Float).Set(240.0)
  from pxr import Gf

  p.CreateAttribute("omni:lensdistortion:opencvFisheye:imageSize", pxr.Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(640, 480))
  p.CreateAttribute("omni:lensdistortion:opencvFisheye:k1", pxr.Sdf.ValueTypeNames.Float).Set(-0.08)
  p.CreateAttribute("omni:lensdistortion:opencvFisheye:k2", pxr.Sdf.ValueTypeNames.Float).Set(0.015)

  host = raywarp.formats.usd.read(stage).build()
  gpu = rw.upload(host, device="cpu")
  spec = gpu.cameras["/World/FisheyeCam"]
  assert spec.projection == "fisheye"
  assert spec.distortion is not None
  assert spec.distortion[0] == pytest.approx(-0.08)
  assert spec.distortion[1] == pytest.approx(0.015)


def test_stage_reader_collects_collection_bound_materials_for_prefetch(tmp_path: Path) -> None:
  pxr = pytest.importorskip("pxr")
  from raywarp.formats.usd.materials.mdl.baker import SdkBaker
  from raywarp.formats.usd.options import Options
  from raywarp.formats.usd.stage.reader import StageReader

  stage = pxr.Usd.Stage.CreateNew(str(tmp_path / "coll.usda"))
  world = pxr.UsdGeom.Xform.Define(stage, "/World").GetPrim()
  q = pxr.UsdGeom.Mesh.Define(stage, "/World/Q")
  _unit_quad(q)
  mat = pxr.UsdShade.Material.Define(stage, "/World/Looks/ColMat")
  col = pxr.Usd.CollectionAPI.Apply(world, "things")
  col.CreateIncludesRel().AddTarget("/World/Q")
  pxr.UsdShade.MaterialBindingAPI.Apply(world).Bind(col, mat, "things")

  reader = StageReader(stage, options=Options(), baker=SdkBaker(), max_texture_size=None)
  reader._scan()
  assert pxr.Sdf.Path("/World/Looks/ColMat") in reader.shade.bound


def test_usd_point_instancer_singular_prototype_world_transform() -> None:
  """PointInstancer prototype under a zero-scaled parent loads without LinAlgError."""
  pxr = pytest.importorskip("pxr")

  stage = pxr.Usd.Stage.CreateInMemory()
  pxr.UsdGeom.SetStageUpAxis(stage, pxr.UsdGeom.Tokens.z)
  pxr.UsdGeom.SetStageMetersPerUnit(stage, 1.0)

  hidden = pxr.UsdGeom.Xform.Define(stage, "/Protos")
  hidden.AddScaleOp().Set(pxr.Gf.Vec3f(0.0, 0.0, 0.0))
  proto = pxr.UsdGeom.Xform.Define(stage, "/Protos/Item")
  cube = pxr.UsdGeom.Cube.Define(stage, "/Protos/Item/Box")
  cube.AddTranslateOp().Set(pxr.Gf.Vec3d(0.0, 0.0, 1.0))

  pi = pxr.UsdGeom.PointInstancer.Define(stage, "/Instancer")
  pi.CreatePrototypesRel().SetTargets([proto.GetPath()])
  pi.CreateProtoIndicesAttr([0, 0])
  pi.CreatePositionsAttr([pxr.Gf.Vec3f(1.0, 0.0, 0.0), pxr.Gf.Vec3f(3.0, 0.0, 0.0)])

  scene = rw.formats.usd.read(stage).build()
  assert scene.ninstance == 2
  xs = sorted(float(scene.instances.xform[i][0, 3]) for i in range(2))
  zs = [float(scene.instances.xform[i][2, 3]) for i in range(2)]
  np.testing.assert_allclose(xs, [1.0, 3.0], atol=1e-5)
  np.testing.assert_allclose(zs, [1.0, 1.0], atol=1e-5)


def test_stored_z_strict_matching(tmp_path: Path) -> None:
  """`ops.stored_z` only matches unit-strength `1 - (2r-1)^2 - (2g-1)^2` and rejects non-unit
  strength, arbitrary expressions, and non-unit-Z blue channels."""
  uv = UvMap(0, (1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
  wrap = (0, 0)
  rgb_tex = TexDecl(str(tmp_path / "nrm.png"))
  r = Lin({TexTerm(rgb_tex, 0, uv, wrap): 2.0}, c=-1.0)
  g = Lin({TexTerm(rgb_tex, 1, uv, wrap): 2.0}, c=-1.0)
  valid_expr = Node("math::max", Node("-", Node("-", Lin(c=1.0), Node("*", r, r)), Node("*", g, g)), Lin(c=0.0))

  res = mdl_ops.stored_z(valid_expr, has_unit_z=lambda _t: True)
  assert isinstance(res, Lin) and res.c == -1.0 and res.terms[TexTerm(rgb_tex, 2, uv, wrap)] == 2.0

  # Rejects when blue channel check fails (e.g., 2-ch RG/BC5 or packed normal+roughness).
  with pytest.raises(UnsupportedError):
    mdl_ops.stored_z(valid_expr, has_unit_z=lambda _t: False)

  # Rejects non-unit strength `(4r - 2)^2`.
  r_scaled = Lin({TexTerm(rgb_tex, 0, uv, wrap): 4.0}, c=-2.0)
  scaled_expr = Node("-", Node("-", Lin(c=1.0), Node("*", r_scaled, r_scaled)), Node("*", g, g))
  with pytest.raises(UnsupportedError):
    mdl_ops.stored_z(scaled_expr, has_unit_z=lambda _t: True)

  # Rejects arbitrary non-sphere expression `r + g`.
  with pytest.raises(UnsupportedError):
    mdl_ops.stored_z(Node("+", r, g), has_unit_z=lambda _t: True)


def test_mdl_bake_window_hdr_peak_and_memo(tmp_path: Path) -> None:
  """A flipped UV window stays ordered, a constant HDR emission keeps its peak, stale memos go."""
  # V-flip `_window` keeps min <= max.
  vflip = UvMap(0, (1.0, 0.0, 0.0, 0.0, -1.0, 1.0))
  u0, u1, v0, v1 = mdl_bake._window(vflip)
  assert u0 <= u1 and v0 <= v1
  pos = mdl_bake._positive_uv(vflip)
  assert pos.rows == (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

  # Constant HDR emission in `_finish` preserves peak and normalized color ratio.
  dom = mdl_bake.Domain((0.0, 1.0, 0.0, 1.0), 0, ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), 1, exact=True)
  job = mdl_bake._Job(
    path="surface.emission.emission",
    domain=dom,
    kind="emission",
    mean=False,
    varies=False,
    key="k",
    cached=None,
    gamuts=(),
  )
  baked = mdl_bake._finish(job, np.array([[[100.0, 50.0, 20.0]]], dtype=np.float64))
  assert baked.peak == pytest.approx(100.0)
  assert baked.const == pytest.approx((1.0, 0.5, 0.2))

  # `memo.read` guards empty dep `[]`; `memo.prune` removes stale `.npy` / `.nonfinite`.
  mdl_dir = tmp_path / "mdl"
  mdl_dir.mkdir(parents=True)
  bad_json = mdl_dir / "bad.json"
  bad_json.write_text('{"deps": [[]]}')
  assert mdl_memo.read(bad_json, mdl_memo.Stats()) is None

  stale_npy = mdl_dir / "stale.npy"
  stale_nf = mdl_dir / "stale.nonfinite"
  fresh_npy = mdl_dir / "fresh.npy"
  stale_npy.write_bytes(b"old")
  stale_nf.write_bytes(b"")
  fresh_npy.write_bytes(b"new")
  old_t = time.time() - 10 * 86400
  os.utime(stale_npy, (old_t, old_t))
  os.utime(stale_nf, (old_t, old_t))
  mdl_memo.prune(tmp_path)
  assert not stale_npy.exists() and not stale_nf.exists() and fresh_npy.exists()


def test_mtlx_direct_sheen_power_orphan_cleanup_preview_and_displacement(tmp_path: Path) -> None:
  """Verifies `mtlx_direct` textured `sheen_roughness ** 0.4` and orphan texture cleanup on
  failure, `preview._is_binary_opacity_mask` on 1-ch greyscale `outputs:a`, and
  `displacement._uv` guards."""
  # Create a constant 0.25 greyscale PNG (`0.25 ** 0.4 ~= 0.5743`).
  tex_path = tmp_path / "sr.png"
  Image.fromarray(np.full((4, 4), 64, dtype=np.uint8), mode="L").save(tex_path)

  # 1. Textured sheen_roughness derives `** 0.4`.
  stage = Usd.Stage.CreateInMemory()
  mat_prim = UsdShade.Material.Define(stage, "/M")
  surf = UsdShade.Shader.Define(stage, "/M/S")
  surf.CreateIdAttr("ND_standard_surface_surfaceshader")
  img = UsdShade.Shader.Define(stage, "/M/Img")
  img.CreateIdAttr("ND_image_float")
  img.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex_path)))
  img_out = img.CreateOutput("out", Sdf.ValueTypeNames.Float)
  surf.CreateInput("sheen", Sdf.ValueTypeNames.Float).Set(1.0)
  surf.CreateInput("sheen_roughness", Sdf.ValueTypeNames.Float).ConnectToSource(img_out)
  mat_prim.CreateSurfaceOutput("mtlx").ConnectToSource(surf.ConnectableAPI(), "out")
  ctx = _shade_ctx()
  res = mtlx_direct.convert(ctx, surf)
  assert res is not None
  m, _ = res
  assert m.extras is not None and any(k == "fuzz_roughness" for k, _ in m.extras.textures)
  built = ctx.builder.build()
  assert len(built.images) == 1
  out_texels = built.images.level(0, 0).astype(np.float32) / 255.0
  np.testing.assert_allclose(out_texels, (64.0 / 255.0) ** 0.4, atol=2e-2)

  # 2. Failed mtlx_direct conversion leaves zero orphan textures/images in builder.
  stage2 = Usd.Stage.CreateInMemory()
  surf2 = UsdShade.Shader.Define(stage2, "/M2/S")
  surf2.CreateIdAttr("ND_standard_surface_surfaceshader")
  img2 = UsdShade.Shader.Define(stage2, "/M2/Img")
  img2.CreateIdAttr("ND_image_color3")
  img2.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex_path)))
  surf2.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(
    img2.CreateOutput("out", Sdf.ValueTypeNames.Color3f)
  )
  # Connect an unsupported node to coat so conversion fails AFTER base_color was visited.
  bad = UsdShade.Shader.Define(stage2, "/M2/Bad")
  bad.CreateIdAttr("ND_noise3d_float")
  surf2.CreateInput("coat", Sdf.ValueTypeNames.Float).ConnectToSource(bad.CreateOutput("out", Sdf.ValueTypeNames.Float))
  ctx2 = _shade_ctx()
  assert mtlx_direct.convert(ctx2, surf2) is None
  sc2 = ctx2.builder.build()
  assert len(sc2.images) == 0 and len(sc2.textures) == 0

  # 3. The alpha of an image without one is 1: a 1-channel cut-out read as alpha is none.
  mask = np.zeros((8, 8, 1), np.uint8)
  mask[:, 4:] = 255
  assert not mips.is_cutout(mask, 3, 1.0, 0.0)
  assert mips.is_cutout(mask, 0, 1.0, 0.0)

  # 4. `displacement._uv` & `_gather_corners`: rejects `uv_set >= 2` and `-1` UV indices loudly,
  # while `_gather_corners` safely substitutes defaults for `-1` non-displacement attribute indices.
  sb = SceneBuilder()
  sb.add_mesh(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    [[0, 1, 2]],
    uvs=[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
  )
  mv = sb.build().meshes.get(0)
  with pytest.raises(ValueError, match="UV sets 0 and 1"):
    displacement._uv(mv, TextureRef(texture=TextureId(0), uv_set=2))
  mv_bad = dataclasses.replace(mv, uv_idx=np.array([[-1, 1, 2]], dtype=np.int32))
  with pytest.raises(ValueError, match="missing or out-of-range"):
    displacement._uv(mv_bad, TextureRef(texture=TextureId(0), uv_set=0))
  gathered = displacement._gather_corners(
    np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
    np.array([[-1, 0, 1]], dtype=np.int32),
    (0.0, 0.0),
  )
  np.testing.assert_allclose(gathered[0], [[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]])


def test_openpbr_mtlx_prefers_direct_and_preserves_coat_and_normal() -> None:
  pytest.importorskip("pxr")
  import raywarp.formats.usd as usd

  builder = usd.read(SCENES / "layered_coat.usda")
  assert builder.report.counts["mtlx.direct"] >= 7
  mats = {m.name: m for m in builder.materials}
  blue = mats["/World/Looks/BlueIor20"]
  assert blue.coat_ior == pytest.approx(2.0, abs=1e-4)
  assert blue.extras is not None
  assert blue.extras.coat_color == pytest.approx((0.3, 0.55, 1.0), abs=1e-3)
  assert blue.extras.coat_darkening == pytest.approx(1.0, abs=1e-4)
  assert (blue.ext.flags & int(MaterialFlags.COAT_GLTF)) == 0
  assert blue.texture(Slot.GEOMETRY_NORMAL) is not None

  d0 = mats["/World/Looks/Darkening0"]
  d1 = mats["/World/Looks/Darkening1"]
  assert d0.extras is not None and d0.extras.coat_darkening == pytest.approx(0.0, abs=1e-4)
  d1_darkening = d1.extras.coat_darkening if d1.extras is not None else 1.0
  assert d1_darkening == pytest.approx(1.0, abs=1e-4)


def test_usd_single_sided_emissives_do_not_force_double_sided(tmp_path: Path) -> None:
  pytest.importorskip("pxr")
  from pxr import Sdf, Usd, UsdGeom, UsdShade

  import raywarp.formats.usd as usd

  scene = usd.read(SCENES / "reflections.usda").build()
  inst_flags = {path: int(scene.instances.flags[i]) for i, path in enumerate(scene.instances.paths)}
  for glow in ("/World/Glow0", "/World/Glow1", "/World/Glow2"):
    assert not (inst_flags[glow] & int(InstanceFlags.DOUBLE_SIDED)), glow
  assert inst_flags["/World/Floor"] & int(InstanceFlags.DOUBLE_SIDED)

  # Authored doubleSided=True on an emissive or explicit Options(double_sided=True) still sets it.
  stage = Usd.Stage.CreateNew(str(tmp_path / "emissive.usda"))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  mat = UsdShade.Material.Define(stage, "/Looks/E")
  sh = UsdShade.Shader.Define(stage, "/Looks/E/S")
  sh.CreateIdAttr("UsdPreviewSurface")
  sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set((10.0, 10.0, 10.0))
  mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("surface", Sdf.ValueTypeNames.Token))
  for name, ds in (("Single", False), ("Double", True)):
    m = UsdGeom.Mesh.Define(stage, f"/{name}")
    _unit_quad(m)
    m.CreateDoubleSidedAttr(ds)
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
  stage.Save()

  s_default = usd.read(stage).build()
  f_def = {p: int(s_default.instances.flags[i]) for i, p in enumerate(s_default.instances.paths)}
  assert not (f_def["/Single"] & int(InstanceFlags.DOUBLE_SIDED))
  assert f_def["/Double"] & int(InstanceFlags.DOUBLE_SIDED)

  s_forced = usd.read(stage, adapter=usd.Options(double_sided=True)).build()
  f_forced = {p: int(s_forced.instances.flags[i]) for i, p in enumerate(s_forced.instances.paths)}
  assert f_forced["/Single"] & int(InstanceFlags.DOUBLE_SIDED)


def test_a_materialx_shader_without_the_package_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  pxr = pytest.importorskip("pxr")
  import raywarp.formats.usd as usd

  stage = pxr.Usd.Stage.CreateNew(str(tmp_path / "mtlx_no_pkg.usda"))
  pxr.UsdGeom.SetStageUpAxis(stage, pxr.UsdGeom.Tokens.z)
  mesh = pxr.UsdGeom.Mesh.Define(stage, "/Q")
  _unit_quad(mesh)

  # Unsupported ND_* shader + sibling UsdPreviewSurface must NOT silently fall back to preview!
  mat = pxr.UsdShade.Material.Define(stage, "/Looks/M")
  sh = pxr.UsdShade.Shader.Define(stage, "/Looks/M/GltfPbr")
  sh.CreateIdAttr("ND_gltf_pbr_surfaceshader")
  sh.CreateInput("base_color", pxr.Sdf.ValueTypeNames.Color3f).Set((0.8, 0.2, 0.1))
  mat.CreateSurfaceOutput("mtlx").ConnectToSource(sh.CreateOutput("out", pxr.Sdf.ValueTypeNames.Token))
  prev = pxr.UsdShade.Shader.Define(stage, "/Looks/M/Preview")
  prev.CreateIdAttr("UsdPreviewSurface")
  prev.CreateInput("diffuseColor", pxr.Sdf.ValueTypeNames.Color3f).Set((0.2, 0.2, 0.2))
  mat.CreateSurfaceOutput().ConnectToSource(prev.CreateOutput("surface", pxr.Sdf.ValueTypeNames.Token))
  pxr.UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
  stage.GetRootLayer().Save()

  _block_materialx(monkeypatch)
  with pytest.raises(ImportError, match=r"ND_gltf_pbr_surfaceshader.*materialx.*raywarp\[usd\]"):
    usd.read(stage)


def test_mdl_null_swig_handle_guards() -> None:
  """`mdl/bake._bake`, `mdl/dag.Dag.bake_uniform`, and `mdl/load.compile_material` fail cleanly
  when SWIG returns NULL / invalid handles instead of dereferencing NULL."""

  class _BadTile:
    def is_valid_interface(self) -> bool:
      return True

    def get_data_numpy(self) -> None:
      return None

  class _BadCanvas:
    def is_valid_interface(self) -> bool:
      return True

    def get_tile(self) -> _BadTile:
      return _BadTile()

  class _FakeBaker:
    def is_valid_interface(self) -> bool:
      return True

    def get_pixel_type(self) -> str:
      return "Color"

    def bake_texture(self, *_args: object) -> int:
      return 0

  api_null_canvas = types.SimpleNamespace(
    images=types.SimpleNamespace(create_canvas=lambda *_a: None),
    distiller=types.SimpleNamespace(create_baker=lambda *_a: _FakeBaker()),
    bake_on_cpu=None,
  )
  assert (
    mdl_bake._bake(api_null_canvas, _FakeBaker(), (0.0, 1.0, 0.0, 1.0), 4)  # pyrefly: ignore[bad-argument-type]
    is None
  )

  api_null_view = types.SimpleNamespace(
    images=types.SimpleNamespace(create_canvas=lambda *_a: _BadCanvas()),
    distiller=types.SimpleNamespace(create_baker=lambda *_a: _FakeBaker()),
    bake_on_cpu=None,
  )
  assert (
    mdl_bake._bake(api_null_view, _FakeBaker(), (0.0, 1.0, 0.0, 1.0), 4)  # pyrefly: ignore[bad-argument-type]
    is None
  )

  dag = object.__new__(mdl_dag.Dag)
  dag.api = api_null_view  # pyrefly: ignore[bad-assignment]
  dag.material = None  # pyrefly: ignore[bad-assignment]
  assert dag.bake_uniform("surface") is None

  # compile_material with NULL execution context or NULL IMaterial_instance
  class _ValidCall:
    def is_valid_interface(self) -> bool:
      return True

    def get_interface(self, _iface: object) -> None:
      return None

  class _ValidCtx:
    def is_valid_interface(self) -> bool:
      return True

    def set_option(self, *_a: object) -> int:
      return 0

  class _Rc:
    value = 0

  fn = types.SimpleNamespace(create_function_call=lambda _args, _rc: _ValidCall())
  session_null_ctx = types.SimpleNamespace(
    api=types.SimpleNamespace(
      bindings=types.SimpleNamespace(ReturnCode=_Rc, IMaterial_instance=object),
      factory=types.SimpleNamespace(create_execution_context=lambda: None),
      instance_compilation=0,
    )
  )
  err_ctx = mdl_load.compile_material(session_null_ctx, fn, None, 1.0)  # pyrefly: ignore[bad-argument-type]
  assert isinstance(err_ctx, str) and "execution context" in err_ctx

  session_null_inst = types.SimpleNamespace(
    api=types.SimpleNamespace(
      bindings=types.SimpleNamespace(ReturnCode=_Rc, IMaterial_instance=object),
      factory=types.SimpleNamespace(create_execution_context=lambda: _ValidCtx()),
      instance_compilation=0,
    )
  )
  err_inst = mdl_load.compile_material(session_null_inst, fn, None, 1.0)  # pyrefly: ignore[bad-argument-type]
  assert isinstance(err_inst, str) and "IMaterial_instance" in err_inst


def test_warm_rayw_usd_load_does_not_import_pxr_in_clean_subprocess(tmp_path: Path) -> None:
  """Warm `rw_usd.load(..., cache=...)` hits `.rayw` without ever importing `pxr`."""
  if not CUTOUTS_USDA.is_file():
    pytest.skip("cutouts.usda fixture missing")
  env = {**os.environ, "RAYWARP_CACHE_DIR": str(tmp_path)}

  # Cold pass populates `.rayw` in tmp_path.
  cold_code = (
    "import raywarp.formats.usd as rw_usd\n"
    f"sc = rw_usd.load({str(CUTOUTS_USDA)!r}, cache={str(tmp_path)!r})\n"
    "assert len(sc.instances) > 0\n"
  )
  subprocess.run([sys.executable, "-c", cold_code], env=env, cwd=REPO, check=True)

  # Warm pass in a brand-new Python process MUST NOT import `pxr`!
  warm_code = (
    "import json, sys\n"
    "import raywarp.formats.usd as rw_usd\n"
    f"sc = rw_usd.load({str(CUTOUTS_USDA)!r}, cache={str(tmp_path)!r})\n"
    "print(json.dumps({'pxr_loaded': 'pxr' in sys.modules, 'ninst': len(sc.instances)}))\n"
  )
  res = subprocess.run([sys.executable, "-c", warm_code], env=env, cwd=REPO, capture_output=True, text=True, check=True)
  info = json.loads(res.stdout.strip().splitlines()[-1])
  assert info["pxr_loaded"] is False, "Warm .rayw load leaked `import pxr`!"
  assert info["ninst"] > 0
