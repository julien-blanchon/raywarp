"""Writes a scene's missing format from its original: USD to MJCF for the simulators' renderers,
MJCF to USD for OVRTX. What the target cannot hold is left out here and stated in the report
(README.md, "Where the scenes differ")."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

import raywarp as rw
import raywarp.formats.usd
from benchmarks.scene import Scene
from raywarp.scene.model.lights import Lights
from raywarp.scene.model.types import LightKind, Slot

# The simulators' renderers have no indirect light and no sky light: a constant stands in for both.
AMBIENT = 0.15
# Materials that let more light through than this are glass, which these renderers draw opaque.
GLASS = 0.5


def export(scene: Scene) -> None:
  """Writes every format in `scene.files` that lives under `export/`."""
  if scene.original == "usd":
    usd_to_mjcf(scene, scene.folder() / scene.files["mjcf"])
  else:
    mjcf_to_usd(scene, scene.folder() / scene.files["usd"])


# --- USD to MJCF ---------------------------------------------------------------------------------


def usd_to_mjcf(scene: Scene, path: Path) -> None:
  """One static OBJ mesh per instance, in world space; base colour (and its texture), specular
  strength and emission per material; every sun, sphere, spot and area light as a MuJoCo light."""
  host = raywarp.formats.usd.load(scene.file("usd"))
  shutil.rmtree(path.parent, ignore_errors=True)
  (path.parent / "assets").mkdir(parents=True)
  spec = mujoco.MjSpec()
  spec.modelfiledir = str(path.parent)
  spec.compiler.meshdir = spec.compiler.texturedir = "assets"
  headlight, black = spec.visual.headlight, np.zeros(3, np.float32)
  headlight.ambient, headlight.diffuse, headlight.specular = np.full(3, AMBIENT, np.float32), black, black
  materials: set[int] = set()
  glass = 0
  for i in range(host.ninstance):
    material = int(host.instances.material[i])
    if host.materials.transmission_weight[material] > GLASS:
      glass += 1
      continue
    if material not in materials:
      materials.add(material)
      add_material(spec, host, material, path.parent / "assets")
    write_obj(path.parent / "assets" / f"i{i}.obj", host, i, material)
    # "shell": the mass of an open surface is defined; nothing here moves.
    spec.add_mesh(name=f"i{i}", file=f"i{i}.obj", inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    spec.worldbody.add_geom(
      type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"i{i}", material=f"m{material}", contype=0, conaffinity=0, group=2
    )
  for i in range(host.nlight):
    add_light(spec, host.lights, i, scene.ev100)
  path.write_text(spec.to_xml())
  model = mujoco.MjModel.from_xml_path(str(path))
  print(f"{path}: {model.ngeom} meshes, {model.nmeshface} triangles, {model.ntex} textures, {model.nlight} lights")
  print(f"left out: {glass} glass objects")


def add_material(spec: mujoco.MjSpec, host: rw.Scene, index: int, folder: Path) -> None:
  """Material `index` as MuJoCo's Phong material, its base colour texture saved as a PNG."""
  table = host.materials
  color = table.base_color[index] * table.base_weight[index]
  material = spec.add_material(
    name=f"m{index}",
    rgba=[*np.clip(color, 0.0, 1.0).tolist(), 1.0],
    specular=0.5,
    shininess=1.0 - float(table.specular_roughness[index]),
    emission=1.0 if table.emission_luminance[index] > 0.0 else 0.0,
  )
  texture = int(table.tex[index, Slot.BASE_COLOR])
  if texture >= 0:
    image = int(host.textures.image[texture])
    if not (folder / f"t{image}.png").exists():
      pixels = host.images.level(image)
      Image.fromarray(np.repeat(pixels, 3, axis=2) if pixels.shape[2] == 1 else pixels[..., :3]).save(folder / f"t{image}.png")
      spec.add_texture(name=f"t{image}", type=mujoco.mjtTexture.mjTEXTURE_2D, file=f"t{image}.png")
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"t{image}"


def write_obj(path: Path, host: rw.Scene, instance: int, material: int) -> None:
  """Instance `instance`'s triangles in world space, with its normals and its base colour texture
  coordinates."""
  mesh = host.meshes.get(int(host.instances.mesh[instance]))
  xform = np.asarray(host.instances.xform[instance], np.float64)
  linear, offset = xform[:, :3], xform[:, 3]
  tris = mesh.tris[:, ::-1] if np.linalg.det(linear) < 0.0 else mesh.tris
  flip = slice(None, None, -1) if np.linalg.det(linear) < 0.0 else slice(None)
  corners = [tris + 1]
  with path.open("w") as f:
    np.savetxt(f, mesh.points @ linear.T + offset, fmt="v %.6g %.6g %.6g")
    if len(mesh.uvs):
      uv = host.materials.uv_xform[material, Slot.BASE_COLOR]
      np.savetxt(f, mesh.uvs @ uv[:, :2].T + uv[:, 2], fmt="vt %.6g %.6g")
      corners.append(mesh.uv_idx[:, flip] + 1)
    if len(mesh.normals):
      normals = mesh.normals @ np.linalg.inv(linear)
      np.savetxt(f, normals / np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-9), fmt="vn %.5g %.5g %.5g")
      corners.append(mesh.normal_idx[:, flip] + 1)
    corner = "%d" + ("/%d" if len(mesh.uvs) else "/" if len(mesh.normals) else "") + ("/%d" if len(mesh.normals) else "")
    # corners[attribute][triangle, corner] -> one row "v/t/n v/t/n v/t/n" per triangle
    np.savetxt(f, np.stack(corners, axis=2).reshape(len(tris), -1), fmt=f"f {corner} {corner} {corner}")


def add_light(spec: mujoco.MjSpec, lights: Lights, i: int, ev100: float) -> None:
  """UsdLux light `i` as a MuJoCo light with the same brightness on the surfaces it faces, at the
  scene's exposure: a MuJoCo light of colour c adds c x albedo to the image, an illuminance E adds
  E / pi x albedo."""
  strength = lights.intensity[i] * 2.0 ** lights.exposure[i] / math.pi / 2.0**ev100
  backward, position = lights.xform[i, :, 2], lights.xform[i, :, 3]
  kind, attenuation, cutoff = mujoco.mjtLightType.mjLIGHT_SPOT, [0.0, 0.0, 1.0], 90.0  # falls with distance squared
  match lights.kind[i]:
    case LightKind.DISTANT:  # intensity in lux
      kind, attenuation = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, [1.0, 0.0, 0.0]
    case LightKind.RECT:  # intensity in nits, times the area: candela along the axis
      strength *= lights.width[i] * lights.height[i]
    case LightKind.SPHERE:
      strength *= math.pi * lights.radius[i] ** 2
      if lights.cone_angle[i] < 90.0:
        cutoff = float(lights.cone_angle[i])
      else:
        kind = mujoco.mjtLightType.mjLIGHT_POINT
    case other:
      raise ValueError(f"light {lights.paths[i]}: MuJoCo has no {LightKind(other).name} light")
  spec.worldbody.add_light(
    type=kind,
    pos=position.tolist(),
    dir=(-backward).tolist(),
    diffuse=(strength * lights.color[i]).tolist(),
    specular=[0.0] * 3,
    attenuation=attenuation,
    cutoff=cutoff,
    exponent=1.0,
    castshadow=True,
  )


# --- MJCF to USD ---------------------------------------------------------------------------------


def mjcf_to_usd(scene: Scene, path: Path) -> None:
  """The model in its first keyframe: every visible mesh, box and plane, UsdPreviewSurface
  materials, directional lights, and the ambient term as a uniform dome."""
  model = mujoco.MjModel.from_xml_path(str(scene.file("mjcf")))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  path.parent.mkdir(exist_ok=True)
  stage = Usd.Stage.CreateNew(str(path))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)
  materials = [preview_surface(stage, model, i) for i in range(model.nmat)]
  for g in np.flatnonzero(model.geom_group <= 2).tolist():  # MuJoCo's visible groups
    shape = geom_mesh(stage, f"/World/g{g}", model, g)
    shape.AddTransformOp().Set(matrix(data.geom_xmat[g].reshape(3, 3), data.geom_xpos[g]))
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(materials[int(model.geom_matid[g])])
  white = 2.0**scene.ev100  # luminance: a light of colour 1 shows a white surface as 1 (see `add_light`)
  for i in range(model.nlight):
    if model.light_type[i] != mujoco.mjtLightType.mjLIGHT_DIRECTIONAL:
      raise ValueError("only directional MuJoCo lights have an exact USD form")
    light = UsdLux.DistantLight.Define(stage, f"/World/light{i}")
    light.CreateIntensityAttr(math.pi * white)
    light.CreateAngleAttr(0.5)  # the sun's
    light.CreateNormalizeAttr(True)  # the intensity is the illuminance in lux, whatever the angle
    light.CreateColorAttr(Gf.Vec3f(*model.light_diffuse[i].tolist()))
    light.AddTransformOp().Set(matrix(facing(-data.light_xdir[i]), np.zeros(3)))
  dome = UsdLux.DomeLight.Define(stage, "/World/ambient")
  dome.CreateIntensityAttr(white)
  dome.CreateColorAttr(Gf.Vec3f(*model.vis.headlight.ambient.tolist()))
  stage.GetRootLayer().Save()
  print(f"{path}: {model.ngeom} geoms, {model.nmat} materials, {model.nlight} lights")


def preview_surface(stage: Usd.Stage, model: mujoco.MjModel, index: int) -> UsdShade.Material:
  """MuJoCo material `index`, which must be untextured, as raywarp reads it."""
  if (model.mat_texid[index] >= 0).any():
    raise ValueError("textured MuJoCo materials are not exported")
  material = UsdShade.Material.Define(stage, f"/World/Looks/m{index}")
  shader = UsdShade.Shader.Define(stage, f"/World/Looks/m{index}/Surface")
  shader.CreateIdAttr("UsdPreviewSurface")
  shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*model.mat_rgba[index, :3].tolist()))
  shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0 - float(model.mat_shininess[index]))
  material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
  return material


def geom_mesh(stage: Usd.Stage, path: str, model: mujoco.MjModel, g: int) -> UsdGeom.Gprim:
  """Geom `g` in its own frame."""
  match model.geom_type[g]:
    case mujoco.mjtGeom.mjGEOM_BOX:
      box = UsdGeom.Cube.Define(stage, f"{path}/box")
      box.CreateSizeAttr(2.0)
      box.AddScaleOp().Set(Gf.Vec3f(*model.geom_size[g].tolist()))
      return UsdGeom.Xform.Define(stage, path)
    case mujoco.mjtGeom.mjGEOM_PLANE:
      x, y = model.geom_size[g, :2].tolist()
      points = [(-x, -y, 0.0), (x, -y, 0.0), (x, y, 0.0), (-x, y, 0.0)]
      faces, normals = np.array([[0, 1, 2], [0, 2, 3]]), np.tile((0.0, 0.0, 1.0), (6, 1))
    case mujoco.mjtGeom.mjGEOM_MESH:
      m = model.geom_dataid[g]
      vertices = slice(model.mesh_vertadr[m], model.mesh_vertadr[m] + model.mesh_vertnum[m])
      rows = slice(model.mesh_faceadr[m], model.mesh_faceadr[m] + model.mesh_facenum[m])
      points, faces = model.mesh_vert[vertices], model.mesh_face[rows]
      normals = model.mesh_normal[model.mesh_normaladr[m] + model.mesh_facenormal[rows].ravel()]
    case kind:
      raise ValueError(f"geom type {kind} is not exported")
  mesh = UsdGeom.Mesh.Define(stage, path)
  mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.array(points, np.float32)))
  mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
  mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.array(faces.ravel(), np.int32)))
  mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
  mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.array(normals, np.float32)))
  mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
  return mesh


def matrix(rotation: np.ndarray, position: np.ndarray) -> Gf.Matrix4d:
  """A USD transform (row vectors) from a rotation matrix (column vectors) and a position."""
  m = np.eye(4)
  m[:3, :3], m[3, :3] = rotation.T, position
  return Gf.Matrix4d(m.tolist())


def facing(z: np.ndarray) -> np.ndarray:
  """A rotation whose third column is `z`."""
  x = np.cross((0.0, 1.0, 0.0) if abs(z[1]) < 0.9 else (1.0, 0.0, 0.0), z)
  x = x / math.hypot(*x)
  return np.stack([x, np.cross(z, x), z], axis=1)
