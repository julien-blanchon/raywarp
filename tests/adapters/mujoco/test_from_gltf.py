"""`raywarp.integrations.mujoco.from_gltf` on a synthetic glTF quad."""

from __future__ import annotations

import copy

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp

import raywarp as rw
import raywarp.integrations.mujoco

pygltflib = pytest.importorskip("pygltflib", reason="needs pygltflib")
from fixtures.gltf import quad_glb

from raywarp.integrations.mujoco.from_gltf import convert  # after the importorskip


def _model(tmp_path, edit=None, *, normalize=None, **quad) -> mujoco.MjModel:
  """The converted model of `quad_glb(**quad)`, its glTF document changed by `edit`."""
  quad_glb(tmp_path / "quad.glb", **quad)
  if edit is not None:
    doc = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
    edit(doc)
    doc.save_binary(str(tmp_path / "quad.glb"))
  return mujoco.MjModel.from_xml_path(str(convert(tmp_path / "quad.glb", tmp_path / "out", normalize=normalize)))


def _texture(m: mujoco.MjModel, role: str) -> int:
  """The texture of material 0's `role` layer (-1: none)."""
  return int(m.mat_texid[0][getattr(mujoco.mjtTextureRole, f"mjTEXROLE_{role}")])


def _world_vertices(m: mujoco.MjModel) -> np.ndarray:
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  adr, num = m.mesh_vertadr[0], m.mesh_vertnum[0]
  return m.mesh_vert[adr : adr + num] @ d.geom_xmat[0].reshape(3, 3).T + d.geom_xpos[0]


def test_a_quads_material_axes_and_texcoords(tmp_path):
  m = _model(tmp_path)
  assert m.nmat == 1
  np.testing.assert_allclose(m.mat_metallic, [0.25])
  np.testing.assert_allclose(m.mat_roughness, [0.75])
  assert m.mat_specular[0] == 0.5  # w = 1 at ior 1.5: MuJoCo's default
  assert min(_texture(m, role) for role in ("RGB", "NORMAL", "ORM")) >= 0 and _texture(m, "EMISSIVE") == -1
  # ORM packs occlusion (R) with glTF metallicRoughness green / blue.
  adr = int(m.tex_adr[_texture(m, "ORM")])
  np.testing.assert_array_equal(m.tex_data[adr : adr + 3], [50, 100, 200])
  # glTF (x, y, z) -> MuJoCo (x, -z, y); node translation y=2 becomes z=2.
  verts = _world_vertices(m)
  np.testing.assert_allclose(verts.min(axis=0), [0, 0, 2], atol=1e-6)
  np.testing.assert_allclose(verts.max(axis=0), [1, 0, 3], atol=1e-6)
  # MuJoCo stores texcoords with glTF's top-left origin.
  assert sorted(map(tuple, m.mesh_texcoord.round(6))) == [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]


@pytest.mark.parametrize("normalize", [None, 0.5])
def test_negative_scale_keeps_outward_winding(tmp_path, normalize):
  m = _model(tmp_path, normalize=normalize, scale=(-1.0, 1.0, 1.0))

  # Mirroring flips handedness; the converter flips the winding so the face normal follows the
  # (inverse-transpose transformed) vertex normal, which stays glTF +z -> MuJoCo -y.
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  face = m.mesh_face[m.mesh_faceadr[0]]
  verts = m.mesh_vert[m.mesh_vertadr[0] :][:4] @ d.geom_xmat[0].reshape(3, 3).T
  n = np.cross(verts[face[1]] - verts[face[0]], verts[face[2]] - verts[face[0]])
  assert n[1] < 0.0

  if normalize is not None:
    extent = np.ptp(_world_vertices(m), axis=0)
    assert extent.max() == pytest.approx(normalize)


def test_texture_transform_is_baked_into_uvs(tmp_path):
  """KHR_texture_transform: uv' = T(offset) R(rotation) S(scale) uv, in glTF's UV space."""
  offset, rotation, scale = (0.5, 0.25), np.pi / 2, (2.0, 3.0)
  m = _model(tmp_path, texture_transform={"offset": list(offset), "rotation": rotation, "scale": list(scale)})
  c, s = np.cos(rotation), np.sin(rotation)
  expected = []
  for u, v in [(0, 1), (1, 1), (1, 0), (0, 0)]:
    su, sv = scale[0] * u, scale[1] * v
    expected.append((round(c * su + s * sv + offset[0], 5), round(-s * su + c * sv + offset[1], 5)))
  assert sorted(map(tuple, m.mesh_texcoord.round(5))) == sorted(expected)


@pytest.mark.parametrize(("transmission", "alpha"), [(0.5, 0.5), (1.0, 0.2)])
def test_transmission_becomes_translucent(tmp_path, transmission, alpha):
  m = _model(tmp_path, material_extensions={"KHR_materials_transmission": {"transmissionFactor": transmission}})
  assert m.mat_rgba[0, 3] == pytest.approx(alpha)


def test_blend_base_color_keeps_its_alpha_channel(tmp_path):
  """MuJoCo keeps `nchannel` (default 3) channels of a file: an RGBA one needs nchannel="4"."""
  m = _model(tmp_path, lambda doc: setattr(doc.materials[0], "alphaMode", "BLEND"))
  rgba = _texture(m, "RGBA")
  assert rgba >= 0 and m.tex_nchannel[rgba] == 4


def test_mask_writes_an_opacity_layer_and_its_cutoff(tmp_path):
  """The cutoff MJCF has no field for goes into a custom numeric that raywarp's adapter reads."""

  def edit(doc) -> None:
    doc.materials[0].alphaMode, doc.materials[0].alphaCutoff = "MASK", 0.3

  m = _model(tmp_path, edit)
  assert _texture(m, "OPACITY") >= 0 and _texture(m, "RGB") >= 0 and m.mat_rgba[0, 3] == 1.0
  with wp.ScopedDevice("cpu"):
    scene = rw.integrations.mujoco.scene(m, mjw.put_model(m))
  assert scene.capabilities.alpha_cutout
  np.testing.assert_allclose(scene.tables["material.alpha_cutoff"].numpy(), [[0.3]], rtol=1e-6)


def test_shared_images_are_written_once(tmp_path):
  def edit(doc) -> None:
    doc.materials.append(copy.deepcopy(doc.materials[0]))
    doc.materials[1].pbrMetallicRoughness.metallicFactor = 0.9  # another material, same images
    doc.meshes[0].primitives.append(copy.deepcopy(doc.meshes[0].primitives[0]))
    doc.meshes[0].primitives[1].material = 1

  m = _model(tmp_path, edit)
  assert m.nmat == 2 and m.ntex == 3  # base color, normal, ORM: once each
  np.testing.assert_array_equal(m.mat_texid[0], m.mat_texid[1])
  assert len(list((tmp_path / "out" / "textures").glob("*.png"))) == 3


def test_emissive_strength_becomes_the_emission_scalar(tmp_path):
  """KHR_materials_emissive_strength goes to MJCF `emission`, not clipped into 8 bits."""
  strength = {"KHR_materials_emissive_strength": {"emissiveStrength": 7.5}}
  m = _model(tmp_path, lambda doc: setattr(doc.materials[0], "emissiveFactor", [1.0, 0.5, 0.25]), material_extensions=strength)
  np.testing.assert_allclose(m.mat_emission, [7.5])
  assert _texture(m, "EMISSIVE") >= 0


def test_constant_emissive_on_a_primitive_without_uvs_is_readable(tmp_path):
  """The color is a 1 x 1 texture, never sampled on a mesh without UVs: it gets constant ones."""

  def edit(doc) -> None:
    doc.meshes[0].primitives[0].attributes.TEXCOORD_0 = None
    mat = doc.materials[0]
    mat.pbrMetallicRoughness.baseColorTexture = mat.pbrMetallicRoughness.metallicRoughnessTexture = None
    mat.normalTexture = mat.occlusionTexture = None
    mat.emissiveFactor = [0.2, 0.4, 1.0]

  m = _model(tmp_path, edit)
  adr, num = m.mesh_texcoordadr[0], m.mesh_texcoordnum[0]
  assert adr >= 0 and num > 0
  uv = m.mesh_texcoord[adr : adr + num]
  np.testing.assert_array_equal(uv, np.broadcast_to(uv[0], uv.shape))  # one constant texel


def test_ior_and_specular_factor_set_the_reflectance(tmp_path):
  """MuJoCo's specular is 0.5 sqrt(w) x 5 |ior - 1| / (ior + 1); ior 0 is the Fresnel-1 mode."""
  extensions = {"KHR_materials_ior": {"ior": 2.0}, "KHR_materials_specular": {"specularFactor": 0.64}}
  m = _model(tmp_path, material_extensions=extensions)
  np.testing.assert_allclose(m.mat_specular[0], 0.5 * 0.8 * 5.0 / 3.0, rtol=1e-5)
  assert _model(tmp_path, material_extensions={"KHR_materials_ior": {"ior": 0.0}}).mat_specular[0] == 1.0
  with pytest.raises(ValueError, match=r"ior 0\.5"):
    _model(tmp_path, material_extensions={"KHR_materials_ior": {"ior": 0.5}})


def test_punctual_lights_and_what_mjcf_cannot_carry(tmp_path, capsys):
  """Lights keep pose and units; what MJCF cannot hold is printed and listed in its header."""
  quad_glb(tmp_path / "quad.glb")
  doc = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
  doc.samplers = [pygltflib.Sampler(wrapS=33071, wrapT=33648)]
  doc.textures[0].sampler = 0
  material = doc.materials[0]
  material.doubleSided = True
  material.extensions = {**(material.extensions or {}), "KHR_materials_emissive_strength": {"emissiveStrength": 4.0}}
  doc.extensions = {
    "KHR_lights_punctual": {
      "lights": [
        {"type": "point", "color": [1.0, 0.5, 0.25], "intensity": 50.0, "range": 8.0},
        {"type": "spot", "intensity": 20.0, "spot": {"innerConeAngle": 0.2, "outerConeAngle": 0.5}},
        {"type": "directional", "intensity": 3.0},
      ]
    }
  }
  base = len(doc.nodes)
  doc.nodes += [
    pygltflib.Node(translation=[1.0, 2.0, 3.0], extensions={"KHR_lights_punctual": {"light": 0}}),
    pygltflib.Node(translation=[0.0, 4.0, 0.0], extensions={"KHR_lights_punctual": {"light": 1}}),
    pygltflib.Node(rotation=[-0.7071068, 0.0, 0.0, 0.7071068], extensions={"KHR_lights_punctual": {"light": 2}}),
  ]
  doc.scenes[0].nodes += [base, base + 1, base + 2]
  doc.extensionsUsed = [*(doc.extensionsUsed or []), "KHR_lights_punctual", "KHR_materials_emissive_strength"]
  doc.save_binary(str(tmp_path / "lit.glb"))
  xml = convert(tmp_path / "lit.glb", tmp_path / "out")
  m = mujoco.MjModel.from_xml_path(str(xml))
  assert m.nlight == 3
  np.testing.assert_allclose(m.light_pos[0], [1.0, -3.0, 2.0], atol=1e-6)  # glTF Y-up -> Z-up
  np.testing.assert_allclose(m.light_diffuse[0], [1.0, 0.5, 0.25])
  np.testing.assert_allclose(m.light_intensity, [50.0, 20.0, 3.0])
  np.testing.assert_allclose(m.light_cutoff[1], np.degrees(0.5), rtol=1e-5)
  np.testing.assert_allclose(m.light_dir[0], [0.0, 1.0, 0.0], atol=1e-6)  # glTF -Z -> Z-up +Y
  np.testing.assert_allclose(m.light_dir[2], [0.0, 0.0, -1.0], atol=1e-5)  # turned to point down
  text = xml.read_text()
  printed = capsys.readouterr().out
  for needle in ("doubleSided", "wrap clamp, mirror", "innerConeAngle", "emissive_strength 4"):
    assert needle in text and needle in printed, needle
