"""What the USD adapter once read wrongly: axes, channels, bindings, purposes, lights, cameras."""

from __future__ import annotations

import math

import numpy as np
import pytest
from rw_helpers import bind, new_stage, preview_material, quad, write_hdr, write_png
from rw_helpers import material_named as _material

pytest.importorskip("pxr")

from pxr import Sdf, UsdGeom, UsdLux, UsdShade

import raywarp as rw
import raywarp.formats.usd
from raywarp.scene.lighting.derive import derive_lights

S = rw.scene.Slot


def _instance(scene: rw.Scene, path: str) -> int:
  inst = scene.instances
  return next(i for i in range(scene.ninstance) if inst.paths[int(inst.prim[i])] == path)


@pytest.mark.parametrize(("axis", "width_axis", "length_axis"), [("X", 2, 1), ("Y", 0, 2), ("Z", 0, 1)])
def test_b31_plane_width_and_length_follow_the_axis(tmp_path, axis, width_axis, length_axis):
  """UsdGeomPlane: width along X (axis X: Z), length along Y (axis Y: Z)."""
  stage = new_stage(tmp_path)
  plane = UsdGeom.Plane.Define(stage, "/Plane")
  plane.CreateAxisAttr(axis)
  plane.CreateWidthAttr(10.0)
  plane.CreateLengthAttr(4.0)
  s = rw.formats.usd.read(stage).build()
  i = _instance(s, "/Plane")
  inst = s.instances
  # World extent of the plane's two half sizes along their local axes (X: size 0, Y: size 1).
  half_x = np.abs(inst.xform[i, :, 0]) * inst.size[i, 0]
  half_y = np.abs(inst.xform[i, :, 1]) * inst.size[i, 1]
  extent = half_x + half_y
  assert extent[width_axis] == pytest.approx(5.0) and extent[length_axis] == pytest.approx(2.0)
  np.testing.assert_allclose(np.abs(inst.xform[i, :, 2]), np.eye(3)["XYZ".index(axis)], atol=1e-6)


def test_b32_single_channel_scale_and_bias_come_from_that_channel(tmp_path):
  """UsdUVTexture outputs:g = texel.g * scale.g + bias.g: the slot stores that channel's factors."""
  stage = new_stage(tmp_path)
  write_png(tmp_path / "orm.png", np.zeros((2, 2, 3), np.uint8))
  mat, shader = preview_material(stage, "/Looks/M")
  tex = UsdShade.Shader.Define(stage, "/Looks/M/ORM")
  tex.CreateIdAttr("UsdUVTexture")
  tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("orm.png")
  tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((0.1, 0.5, 0.25, 1.0))
  tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set((0.01, 0.2, 0.3, 0.0))
  shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(), "g")
  shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(), "b")
  bind(quad(stage, "/Q"), mat)
  m = _material(rw.formats.usd.read(stage), "/Looks/M")
  rough, metal = m.texture(S.SPECULAR_ROUGHNESS), m.texture(S.BASE_METALNESS)
  assert rough.channel == 1 and rough.scale[0] == pytest.approx(0.5) and rough.bias[0] == pytest.approx(0.2)
  assert metal.channel == 2 and metal.scale[0] == pytest.approx(0.25) and metal.bias[0] == pytest.approx(0.3)


def test_b39_normalize_divides_by_the_surface_area(tmp_path):
  """UsdLux normalize: luminance / world surface area (sphere 4 pi r^2, cylinder 2 pi r l)."""
  stage = new_stage(tmp_path)
  sphere = UsdLux.SphereLight.Define(stage, "/Sphere")
  sphere.CreateRadiusAttr(0.5)
  sphere.CreateIntensityAttr(100.0)
  sphere.CreateNormalizeAttr(True)
  cyl = UsdLux.CylinderLight.Define(stage, "/Cyl")
  cyl.CreateRadiusAttr(0.1)
  cyl.CreateLengthAttr(2.0)
  cyl.CreateIntensityAttr(100.0)
  cyl.CreateNormalizeAttr(True)
  disk = UsdLux.DiskLight.Define(stage, "/Disk")
  disk.CreateRadiusAttr(0.5)
  disk.CreateIntensityAttr(100.0)
  disk.CreateNormalizeAttr(True)
  sun = UsdLux.DistantLight.Define(stage, "/Sun")
  sun.CreateIntensityAttr(100.0)
  sun.CreateNormalizeAttr(True)
  s = rw.formats.usd.read(stage).build()
  li = derive_lights(s.lights)
  by = {li.paths[i]: i for i in range(s.nlight)}
  np.testing.assert_allclose(li.radiance[by["/Sphere"]], 100.0 / (4.0 * math.pi * 0.25), rtol=1e-6)
  np.testing.assert_allclose(li.radiance[by["/Cyl"]], 100.0 / (2.0 * math.pi * 0.1 * 2.0), rtol=1e-6)
  np.testing.assert_allclose(li.radiance[by["/Disk"]], 100.0 / (math.pi * 0.25), rtol=1e-6)
  np.testing.assert_allclose(li.radiance[by["/Sun"]], 100.0)  # illuminance [lux]
  assert not any("normalize" in k for k in s.report.approximated)


def test_b40_missing_texture_uses_the_fallback(tmp_path):
  """UsdUVTexture `fallback` (default (0, 0, 0, 1)) when its file does not resolve, not white."""
  stage = new_stage(tmp_path)
  mat, shader = preview_material(stage, "/Looks/M")
  tex = UsdShade.Shader.Define(stage, "/Looks/M/Base")
  tex.CreateIdAttr("UsdUVTexture")
  tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("missing.png")
  tex.CreateInput("fallback", Sdf.ValueTypeNames.Float4).Set((0.2, 0.4, 0.6, 1.0))
  shader.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI(), "rgb")
  rough = UsdShade.Shader.Define(stage, "/Looks/M/Rough")
  rough.CreateIdAttr("UsdUVTexture")
  rough.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("missing_too.png")
  shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(rough.ConnectableAPI(), "r")
  bind(quad(stage, "/Q"), mat)
  m = _material(rw.formats.usd.read(stage), "/Looks/M")
  assert m.base_color == pytest.approx((0.2, 0.4, 0.6)) and m.texture(S.BASE_COLOR) is None
  assert m.specular_roughness == 0.0 and m.texture(S.SPECULAR_ROUGHNESS) is None  # the default fallback's red


def test_b40_clearcoat_roughness_default(tmp_path):
  """UsdPreviewSurface clearcoatRoughness defaults to 0.01; no coat, no coat flags."""
  stage = new_stage(tmp_path)
  bind(quad(stage, "/Q"), preview_material(stage, "/Looks/M", clearcoat=1.0)[0])
  bind(quad(stage, "/Plain"), preview_material(stage, "/Looks/Plain")[0])
  builder = rw.formats.usd.read(stage)
  m, plain = _material(builder, "/Looks/M"), _material(builder, "/Looks/Plain")
  assert not plain.ext.flags & (rw.scene.MaterialFlags.COAT_GLTF | rw.scene.MaterialFlags.COAT_BASE_NORMAL)
  assert m.coat_weight == 1.0 and m.coat_roughness == pytest.approx(0.01)
  # glTF's coat: IOR 1.5, the base unchanged under it (canonical_design.md §1.4), over the base's
  # mapped normal (UsdPreviewSurface's one `normal` input shades every lobe).
  assert m.coat_ior == 1.5 and m.ext.flags & rw.scene.MaterialFlags.COAT_GLTF
  assert m.ext.flags & rw.scene.MaterialFlags.COAT_BASE_NORMAL


def test_preview_specular_workflow_dielectric_is_an_openpbr_weight(tmp_path):
  """A constant dielectric specularColor: F0 = specular_weight x 0.04 x specular_color."""
  from pxr import Sdf

  stage = new_stage(tmp_path)
  mat, shader = preview_material(stage, "/Looks/M", color=(0.3, 0.3, 0.3))
  shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
  shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set((0.02, 0.01, 0.02))
  bind(quad(stage, "/Q"), mat)
  m = _material(rw.formats.usd.read(stage), "/Looks/M")
  assert m.base_metalness == 0.0 and m.base_color == pytest.approx((0.3, 0.3, 0.3))
  assert m.specular_weight == pytest.approx(0.5) and m.specular_color == pytest.approx((1.0, 0.5, 1.0))


def test_b40_render_visibility_prunes_render_purpose(tmp_path):
  """UsdGeomVisibilityAPI renderVisibility = invisible hides the render-purpose subtree."""
  stage = new_stage(tmp_path)
  group = UsdGeom.Xform.Define(stage, "/Render")
  group.CreatePurposeAttr(UsdGeom.Tokens.render)
  UsdGeom.VisibilityAPI.Apply(group.GetPrim()).CreateRenderVisibilityAttr(UsdGeom.Tokens.invisible)
  quad(stage, "/Render/Q")
  quad(stage, "/Shown")
  s = rw.formats.usd.read(stage).build()
  assert s.ninstance == 1 and s.report.counts["pruned.render_visibility"] == 1


def test_b40_mesh_light_api_makes_an_emissive_surface(tmp_path):
  """MeshLightAPI: the mesh emits intensity * 2^exposure * color [nits] (normalize: / area)."""
  stage = new_stage(tmp_path)
  mat, _ = preview_material(stage, "/Looks/M", (0.5, 0.5, 0.5))
  mesh = quad(stage, "/Panel", 2.0)
  bind(mesh, mat)
  UsdLux.MeshLightAPI.Apply(mesh.GetPrim())
  light = UsdLux.LightAPI(mesh.GetPrim())
  light.CreateIntensityAttr(10.0)
  light.CreateExposureAttr(1.0)
  light.CreateColorAttr((1.0, 0.5, 0.25))
  builder = rw.formats.usd.read(stage)
  s = builder.build()
  m = builder.materials[int(s.instances.material[0])]
  np.testing.assert_allclose(np.asarray(m.emission_color) * m.emission_luminance, [20.0, 10.0, 5.0], rtol=1e-6)
  assert m.base_color == pytest.approx((0.5, 0.5, 0.5))


@pytest.mark.parametrize("mpu", [1.0, 0.01])
def test_normalize_divides_by_the_area_in_stage_units(tmp_path, mpu):
  """`normalize` divides by the world area in stage units (UsdLux), for lights and mesh lights."""
  stage = new_stage(tmp_path, mpu=mpu)
  size = 2.0 / mpu
  mesh = quad(stage, "/Panel", size)
  UsdLux.MeshLightAPI.Apply(mesh.GetPrim())
  light = UsdLux.LightAPI(mesh.GetPrim())
  light.CreateIntensityAttr(40.0)
  light.CreateNormalizeAttr(True)
  rect = UsdLux.RectLight.Define(stage, "/Rect")
  rect.CreateWidthAttr(size)
  rect.CreateHeightAttr(size)
  rect.CreateIntensityAttr(40.0)
  rect.CreateNormalizeAttr(True)
  builder = rw.formats.usd.read(stage)
  s = builder.build()
  m = builder.materials[int(s.instances.material[0])]
  expected = 40.0 / size**2
  np.testing.assert_allclose(np.asarray(m.emission_color) * m.emission_luminance, [expected] * 3, rtol=1e-6)
  radiance = derive_lights(s.lights).radiance
  np.testing.assert_allclose(radiance[list(s.lights.paths).index("/Rect")], [expected] * 3, rtol=1e-6)


def test_camera_exposure_is_read_into_the_camera_lens(tmp_path):
  """A camera's exposure [stops] reaches the `.rayw` file and its `CameraSpec.exposure`."""
  import warp as wp

  stage = new_stage(tmp_path)
  cam = UsdGeom.Camera.Define(stage, "/Cam")
  cam.CreateExposureAttr(2.0)
  plain = UsdGeom.Camera.Define(stage, "/Plain")
  s = rw.formats.usd.read(stage).build()
  assert not s.report.dropped
  path = tmp_path / "scene.rayw"
  s.save(path)
  loaded = rw.Scene.load(path)
  names = loaded.cameras.names.tolist()
  expected = float(np.log2(cam.ComputeLinearExposureScale()))
  assert loaded.cameras.exposure[names.index("/Cam")] == pytest.approx(expected)
  assert loaded.cameras.exposure[names.index("/Plain")] == pytest.approx(float(np.log2(plain.ComputeLinearExposureScale())))
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(loaded)
  assert gpu.cameras["/Cam"].exposure == pytest.approx(expected)


@pytest.mark.parametrize("schema", ["DomeLight_1", "DomeLight"])
@pytest.mark.parametrize(("pole", "expected"), [("Y", [0, 1, 0]), ("Z", [0, 0, 1]), ("scene", [0, 0, 1])])
def test_b40_dome_light_1_pole_axis(tmp_path, schema, pole, expected):
  """poleAxis: Y, Z, or "scene" (the stage's up axis); Houdini authors it on a DomeLight too."""
  stage = new_stage(tmp_path)
  write_hdr(tmp_path / "sky.hdr", np.full((4, 8, 3), 0.5))
  dome = stage.DefinePrim("/Dome", schema)
  dome.CreateAttribute("inputs:texture:file", Sdf.ValueTypeNames.Asset).Set("sky.hdr")
  dome.CreateAttribute("poleAxis", Sdf.ValueTypeNames.Token).Set(pole)
  s = rw.formats.usd.read(stage).build()
  rot = s.environments.rotation[0]
  # The core's environment pole is its local +Z.
  np.testing.assert_allclose(rot @ np.array([0.0, 0.0, 1.0]), expected, atol=1e-6)
  assert not s.report.approximated


@pytest.mark.parametrize(
  ("kit", "rotate_x", "expected"),
  [(True, None, [0, -1, 0]), (True, 270.0, [0, 0, 1]), (False, None, [0, 0, 1]), (False, 270.0, [0, 1, 0])],
)
def test_b60_y_up_dome_pole(tmp_path, kit, rotate_x, expected):
  """A dome's pole is its local +Z in a Kit layer (RTX legacy), its local +Y in UsdLux."""
  stage = new_stage(tmp_path, up="Y")
  if kit:
    stage.GetRootLayer().customLayerData = {"omni_layer": {}}
  write_hdr(tmp_path / "sky.hdr", np.full((4, 8, 3), 0.5))
  dome = UsdLux.DomeLight.Define(stage, "/Dome")
  dome.CreateTextureFileAttr(Sdf.AssetPath("sky.hdr"))
  if rotate_x is not None:
    dome.AddRotateXOp().Set(rotate_x)
  s = rw.formats.usd.read(stage).build()
  np.testing.assert_allclose(s.environments.rotation[0] @ np.array([0.0, 0.0, 1.0]), expected, atol=1e-6)


@pytest.mark.parametrize(
  ("attrs", "column", "expected", "reported"),
  [
    ({"focalLength": 0.0}, "focal_length", 50.0, "focalLength"),
    ({"horizontalAperture": math.nan}, "horizontal_aperture", 20.955, "horizontalAperture"),
    ({"verticalApertureOffset": math.inf}, "vertical_offset", 0.0, "verticalApertureOffset"),
    ({"focusDistance": -3.0}, "focus_distance", 0.0, "focusDistance"),
    ({"fStop": -1.0}, "fstop", 0.0, "fStop"),  # the Automotive Material Library's: no depth of field
    ({"clippingRange": (5.0, 2.0)}, "far", 0.0, "clippingRange.far"),  # 0: unbounded
    ({"clippingRange": (5.0, 2.0)}, "near", 5.0, "clippingRange.far"),
    ({"clippingRange": (-1.0, 100.0)}, "near", 1.0, "clippingRange.near"),
    ({"clippingRange": (math.nan, 100.0)}, "near", 1.0, "clippingRange.near"),
    ({"exposure:fStop": 0.0}, "exposure", 0.0, "exposure"),  # an infinite linear scale: 0 stops
    ({"projection": "orthographic", "focalLength": 0.0}, "focal_length", 50.0, None),  # not used: silent
  ],
)
def test_camera_invalid_values_default_and_report(tmp_path, attrs, column, expected, reported):
  """Nonsense in a camera reads as UsdGeom's default, reported; the stage loads."""
  stage = new_stage(tmp_path)
  cam = UsdGeom.Camera.Define(stage, "/Cam").GetPrim()
  for name, value in attrs.items():
    if name == "exposure:fStop":
      cam.CreateAttribute(name, Sdf.ValueTypeNames.Float)
    cam.GetAttribute(name).Set(value)
  s = rw.formats.usd.read(stage).build()
  assert getattr(s.cameras, column)[0] == pytest.approx(expected) and not s.report.dropped
  assert dict(s.report.approximated) == ({f"Camera.{reported}.clamped": 1} if reported else {})
  if reported == "clippingRange.near":
    assert s.cameras.far[0] == pytest.approx(100.0)
  if reported == "fStop":
    assert "/Cam: -1.0" in s.report.examples["Camera.fStop.clamped"]


def test_camera_with_a_non_finite_transform_is_dropped_and_reported(tmp_path):
  """A camera the builder rejects (a NaN transform) is dropped and reported; the stage loads."""
  stage = new_stage(tmp_path)
  UsdGeom.Camera.Define(stage, "/Bad").AddTranslateOp().Set((math.nan, 0.0, 0.0))
  UsdGeom.Camera.Define(stage, "/Good")
  s = rw.formats.usd.read(stage).build()
  assert s.cameras.names.tolist() == ["/Good"]
  assert s.report.dropped["camera.invalid"] == 1 and s.report.examples["camera.invalid"].startswith("/Bad")


def test_orthographic_camera_focal_length_is_not_validated(tmp_path):
  """An orthographic camera does not use its focal length: 0 loads silently."""
  stage = new_stage(tmp_path)
  cam = UsdGeom.Camera.Define(stage, "/Cam")
  cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
  cam.CreateFocalLengthAttr(0.0)
  s = rw.formats.usd.read(stage).build()
  assert s.ncamera == 1 and not s.report.approximated and not s.report.dropped


def test_stronger_than_descendants_wins_across_native_instances_and_point_instancers(tmp_path):
  """`strongerThanDescendants` overrides the bindings inside instances and prototypes."""
  stage = new_stage(tmp_path)
  m_inner, _ = preview_material(stage, "/Looks/Inner", (0.1, 0.2, 0.9))
  m_strong, _ = preview_material(stage, "/Looks/Strong", (0.9, 0.1, 0.1))
  m_weak, _ = preview_material(stage, "/Looks/Weak", (0.1, 0.9, 0.1))
  # Prototype with a mesh that has its own material binding.
  UsdGeom.Xform.Define(stage, "/Proto")
  mesh = quad(stage, "/Proto/Q")
  UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(m_inner)
  # Native instance 1: weaker binding on instance -> inner wins.
  i_weak = UsdGeom.Xform.Define(stage, "/InstWeak")
  i_weak.GetPrim().GetReferences().AddInternalReference("/Proto")
  i_weak.GetPrim().SetInstanceable(True)
  UsdShade.MaterialBindingAPI.Apply(i_weak.GetPrim()).Bind(m_weak, bindingStrength=UsdShade.Tokens.weakerThanDescendants)
  # Native instance 2: strongerThanDescendants on ancestor -> strong wins!
  grp = UsdGeom.Xform.Define(stage, "/StrongGroup")
  UsdShade.MaterialBindingAPI.Apply(grp.GetPrim()).Bind(m_strong, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
  i_strong = UsdGeom.Xform.Define(stage, "/StrongGroup/InstStrong")
  i_strong.GetPrim().GetReferences().AddInternalReference("/Proto")
  i_strong.GetPrim().SetInstanceable(True)
  # PointInstancer with strongerThanDescendants -> strong wins over prototype's own binding!
  UsdGeom.Scope.Define(stage, "/PIProtos")
  pi_mesh = quad(stage, "/PIProtos/Item")
  UsdShade.MaterialBindingAPI.Apply(pi_mesh.GetPrim()).Bind(m_inner)
  pi = UsdGeom.PointInstancer.Define(stage, "/PI")
  pi.CreatePrototypesRel().AddTarget("/PIProtos/Item")
  pi.CreateProtoIndicesAttr([0])
  pi.CreatePositionsAttr([(0.0, 0.0, 0.0)])
  UsdShade.MaterialBindingAPI.Apply(pi.GetPrim()).Bind(m_strong, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
  s = rw.formats.usd.read(stage).build()
  by_path = {
    s.instances.paths[int(s.instances.prim[i])]: tuple(s.materials.base_color[int(s.instances.material[i])])
    for i in range(s.ninstance)
  }
  assert by_path["/InstWeak/Q"] == pytest.approx((0.1, 0.2, 0.9), abs=1e-5)
  assert by_path["/StrongGroup/InstStrong/Q"] == pytest.approx((0.9, 0.1, 0.1), abs=1e-5)
  assert by_path["/PI[0]"] == pytest.approx((0.9, 0.1, 0.1), abs=1e-5)


def test_material_binding_purposes(tmp_path):
  """`full` wins over the all-purpose binding and over `preview`; `preview` is the last resort."""
  stage = new_stage(tmp_path)
  mats = {name: preview_material(stage, f"/Looks/{name}")[0] for name in ("allPurpose", "preview", "full")}
  cases = {"/OnlyPreview": ("preview",), "/Both": ("preview", "full"), "/Full": ("allPurpose", "full")}
  for path, purposes in cases.items():
    api = UsdShade.MaterialBindingAPI.Apply(quad(stage, path).GetPrim())
    for purpose in purposes:
      api.Bind(mats[purpose], materialPurpose=getattr(UsdShade.Tokens, purpose))
  s = rw.formats.usd.read(stage).build()
  for path, purposes in cases.items():
    assert s.materials.names[int(s.instances.material[_instance(s, path)])] == f"/Looks/{purposes[-1]}"


def test_options_time_propagates_to_shader_inputs(tmp_path):
  """Time-sampled shader inputs evaluate at `Options.time` (or `EarliestTime` when None)."""
  from pxr import Usd

  stage = new_stage(tmp_path)
  mat, shader = preview_material(stage, "/Looks/Anim")
  inp = shader.GetInput("diffuseColor")
  inp.GetAttr().ClearDefault()
  inp.Set((1.0, 0.0, 0.0), Usd.TimeCode(0.0))
  inp.Set((0.0, 1.0, 0.0), Usd.TimeCode(10.0))
  bind(quad(stage, "/Q"), mat)
  s0 = rw.formats.usd.read(stage, adapter=rw.formats.usd.Options(time=0.0)).build()
  s10 = rw.formats.usd.read(stage, adapter=rw.formats.usd.Options(time=10.0)).build()
  s_earliest = rw.formats.usd.read(stage).build()
  assert tuple(s0.materials.base_color[0]) == pytest.approx((1.0, 0.0, 0.0), abs=1e-5)
  assert tuple(s10.materials.base_color[0]) == pytest.approx((0.0, 1.0, 0.0), abs=1e-5)
  assert tuple(s_earliest.materials.base_color[0]) == pytest.approx((1.0, 0.0, 0.0), abs=1e-5)


def test_prototype_purpose_and_inherited_render_visibility(tmp_path):
  """Prototypes inherit purpose and render visibility; an ancestor's purpose wins."""
  stage = new_stage(tmp_path)
  # Prototype with an unauthored mesh.
  UsdGeom.Xform.Define(stage, "/Proto")
  quad(stage, "/Proto/M")
  # Instance with purpose = "render" under purposes=("render",): must NOT be pruned as "default"!
  inst = UsdGeom.Xform.Define(stage, "/RenderInst")
  inst.GetPrim().GetReferences().AddInternalReference("/Proto")
  inst.GetPrim().SetInstanceable(True)
  inst.CreatePurposeAttr(UsdGeom.Tokens.render)
  # Non-default ancestor purpose ("render") wins over descendant's authored "proxy".
  rgrp = UsdGeom.Xform.Define(stage, "/RenderGrp")
  rgrp.CreatePurposeAttr(UsdGeom.Tokens.render)
  child_proxy = quad(stage, "/RenderGrp/ChildMarkedProxy")
  child_proxy.CreatePurposeAttr(UsdGeom.Tokens.proxy)
  # Inherited renderVisibility = invisible on a default-purpose ancestor hides default child,
  # while keeping proxy child when "proxy" is in purposes.
  hidden = UsdGeom.Xform.Define(stage, "/HiddenDefault")
  UsdGeom.VisibilityAPI.Apply(hidden.GetPrim()).CreateRenderVisibilityAttr(UsdGeom.Tokens.invisible)
  quad(stage, "/HiddenDefault/DefChild")
  pchild = quad(stage, "/HiddenDefault/ProxyChild")
  pchild.CreatePurposeAttr(UsdGeom.Tokens.proxy)
  # 1. purposes=("render",): keeps /RenderInst/M and /RenderGrp/ChildMarkedProxy.
  s_render = rw.formats.usd.read(stage, adapter=rw.formats.usd.Options(purposes=("render",))).build()
  assert sorted(s_render.instances.paths.tolist()) == ["/RenderGrp/ChildMarkedProxy", "/RenderInst/M"]
  # 2. Default purposes=("default", "render"): hides /HiddenDefault/DefChild (default purpose!).
  s_def = rw.formats.usd.read(stage).build()
  assert "/HiddenDefault/DefChild" not in s_def.instances.paths.tolist()
  assert "/RenderInst/M" in s_def.instances.paths.tolist()
  assert "/RenderGrp/ChildMarkedProxy" in s_def.instances.paths.tolist()
  # 3. purposes=("default", "render", "proxy"): still hides DefChild, keeps ProxyChild!
  s_all = rw.formats.usd.read(stage, adapter=rw.formats.usd.Options(purposes=("default", "render", "proxy"))).build()
  paths_all = s_all.instances.paths.tolist()
  assert "/HiddenDefault/DefChild" not in paths_all
  assert "/HiddenDefault/ProxyChild" in paths_all


def test_geom_subset_uv0_mismatch_is_reported(tmp_path):
  """Two GeomSubsets whose materials read different primary UV sets report `Mesh.uv_set0:...`."""
  stage = new_stage(tmp_path)
  write_png(tmp_path / "t.png", np.full((2, 2, 3), 128, np.uint8))

  def uv_mat(name: str, varname: str) -> UsdShade.Material:
    mat, surface = preview_material(stage, f"/Looks/{name}")
    reader = UsdShade.Shader.Define(stage, f"/Looks/{name}/R")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set(varname)
    tex = UsdShade.Shader.Define(stage, f"/Looks/{name}/T")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("t.png")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    surface.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI(), "rgb")
    return mat

  mesh = UsdGeom.Mesh.Define(stage, "/M")
  mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0), (2, 1, 0)])
  mesh.CreateFaceVertexCountsAttr([4, 4])
  mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 1, 4, 5, 2])
  api = UsdGeom.PrimvarsAPI(mesh)
  for pv in ("st", "map1"):
    api.CreatePrimvar(pv, Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set([(0, 0)] * 6)
  sub0 = UsdGeom.Subset.Define(stage, "/M/S0")
  sub0.CreateFamilyNameAttr(UsdShade.Tokens.materialBind)
  sub0.CreateIndicesAttr([0])
  bind(sub0, uv_mat("M0", "st"))
  sub1 = UsdGeom.Subset.Define(stage, "/M/S1")
  sub1.CreateFamilyNameAttr(UsdShade.Tokens.materialBind)
  sub1.CreateIndicesAttr([1])
  bind(sub1, uv_mat("M1", "map1"))
  builder = rw.formats.usd.read(stage)
  assert builder.report.dropped["Mesh.uv_set0:map1(the mesh's first set is st)"] == 1


def test_missing_material_binding_api_warning_collapsed_and_cached(tmp_path):
  """A binding without MaterialBindingAPI resolves; one report line replaces the Tf warnings."""
  from pxr import Tf

  stage = new_stage(tmp_path)
  mat, _ = preview_material(stage, "/Looks/Green", (0.1, 0.85, 0.2))
  grp = UsdGeom.Xform.Define(stage, "/Group")
  # Author material:binding relationship directly without applying MaterialBindingAPI.
  grp.GetPrim().CreateRelationship("material:binding").AddTarget(mat.GetPath())
  for i in range(10):
    quad(stage, f"/Group/Q{i}")

  with Tf.DiagnosticTrap() as trap:
    builder = rw.formats.usd.read(stage)
    scene = builder.build()
  assert not any("MaterialBindingAPI is not applied" in str(m) for m in trap)
  assert scene.ninstance == 10
  for i in range(10):
    col = tuple(scene.materials.base_color[int(scene.instances.material[i])])
    assert col == pytest.approx((0.1, 0.85, 0.2), abs=1e-5)
  assert builder.report.counts.get("usd.binding.missing_api_schema", 0) >= 1


def test_mdl_failure_returns_visible_error_material_without_silent_fallback(tmp_path):
  """An MDL shader that does not compile shows ERROR, never a sibling preview or guessed inputs."""
  from raywarp.formats.usd.materials.mdl.converter import ERROR as MDL_ERROR

  stage = new_stage(tmp_path)
  # Case 1: broken MDL + sibling UsdPreviewSurface -> visible ERROR (not silently masked).
  m1 = UsdShade.Material.Define(stage, "/Looks/MdlWithPreview")
  mdl1 = UsdShade.Shader.Define(stage, "/Looks/MdlWithPreview/Mdl")
  mdl1.SetSourceAsset(Sdf.AssetPath("nonexistent_broken.mdl"), "mdl")
  mdl1.SetSourceAssetSubIdentifier("BrokenMat", "mdl")
  m1.CreateSurfaceOutput("mdl").ConnectToSource(mdl1.ConnectableAPI(), "out")
  prev = UsdShade.Shader.Define(stage, "/Looks/MdlWithPreview/Preview")
  prev.CreateIdAttr("UsdPreviewSurface")
  prev.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((0.2, 0.4, 0.8))
  m1.CreateSurfaceOutput().ConnectToSource(prev.ConnectableAPI(), "surface")
  bind(quad(stage, "/Q1"), m1)

  # Case 2: broken MDL only, with authored diffuse_color_constant -> visible ERROR (not guessed).
  m2 = UsdShade.Material.Define(stage, "/Looks/MdlAuthoredOnly")
  mdl2 = UsdShade.Shader.Define(stage, "/Looks/MdlAuthoredOnly/Mdl")
  mdl2.SetSourceAsset(Sdf.AssetPath("nonexistent_broken.mdl"), "mdl")
  mdl2.SetSourceAssetSubIdentifier("BrokenMat", "mdl")
  mdl2.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set((0.7, 0.5, 0.1))
  mdl2.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.25)
  m2.CreateSurfaceOutput("mdl").ConnectToSource(mdl2.ConnectableAPI(), "out")
  bind(quad(stage, "/Q2"), m2)

  s = rw.formats.usd.read(stage, options=rw.SceneOptions(missing_files="report")).build()
  assert list(s.report.missing) == ["nonexistent_broken.mdl"]
  by_path = {
    s.instances.paths[int(s.instances.prim[i])]: s.materials.base_color[int(s.instances.material[i])]
    for i in range(s.ninstance)
  }
  assert tuple(by_path["/Q1"]) == pytest.approx(MDL_ERROR.base_color, abs=1e-4)
  assert tuple(by_path["/Q2"]) == pytest.approx(MDL_ERROR.base_color, abs=1e-4)
  assert "material.mdl_fallback_surface" not in s.report.approximated
  assert "material.mdl_fallback_inputs" not in s.report.approximated


def test_an_mdl_module_under_a_hyphenated_directory_is_named(tmp_path):
  from raywarp.formats.usd.materials.mdl import modules

  file = tmp_path / "Aperdata-SimReady-Kitchen-01" / "TestMat.mdl"
  file.parent.mkdir()
  file.write_text("mdl 1.7;")
  ref = modules._under(file, tmp_path)
  assert ref is not None and ref.name == "::Aperdata-SimReady-Kitchen-01::TestMat"
