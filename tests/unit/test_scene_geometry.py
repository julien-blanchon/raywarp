"""Scene building: displacement, emissive meshes, scaled meshes, table checks."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import numpy as np
import pytest
from fixtures.poses import at

import raywarp as rw
from raywarp._base.types import TEX_IDENTITY, UV_IDENTITY
from raywarp.core.pipeline.upload import meshes as mesh_upload
from raywarp.scene import Light
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.build.displacement import DisplacementOptions
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.lighting import emissive
from raywarp.scene.model import ies as ies_io
from raywarp.scene.model.lights import LightKind, Shaping
from raywarp.scene.model.material import Displacement, Material
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.scene import Camera
from raywarp.scene.model.types import CHANNEL_G, InstanceKind, Slot, TextureRef

REPO = Path(__file__).resolve().parents[2]


IES_DIR = REPO / "tests" / "data" / "scenes" / "ies"


def _textured_scene(
  *,
  reflective: bool = False,
  ies_n: int = 0,
  light_linking: bool = False,
  stretched: bool = False,
  emissive_panel: bool = False,
) -> rw.Scene:
  b = SceneBuilder()
  img = np.zeros((8, 8, 4), dtype=np.uint8)
  img[..., :3] = 160
  img[::2, ::2, 0] = 230
  img[..., 3] = 255
  tex = b.add_texture(img)
  mat = b.add_material(
    Material(
      base_color=(0.8, 0.8, 0.8),
      specular_roughness=0.15 if reflective else 0.75,
      textures=((Slot.BASE_COLOR, TextureRef(tex)),),
    )
  )
  pts = np.array(
    [
      [-0.5, -0.5, 0.0],
      [0.5, -0.5, 0.0],
      [0.5, 0.5, 0.0],
      [-0.5, 0.5, 0.0],
    ],
    dtype=np.float32,
  )
  tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
  uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
  mesh = b.add_mesh(pts, tris, uvs=uvs)
  b.add_instance(
    InstanceKind.MESH,
    mesh=mesh,
    material=mat,
    xform=at((0.0, 0.0, 0.0), scale=(2.0, 1.0, 1.0) if stretched else (1.0, 1.0, 1.0)),
  )
  if emissive_panel:
    m_em = b.add_material(Material(base_color=(1.0, 1.0, 1.0), emission_color=(1.0, 0.95, 0.9), emission_luminance=25.0))
    b.add_instance(InstanceKind.MESH, mesh=mesh, material=m_em, xform=at((0.0, 0.0, 2.5)))
  if ies_n > 0:
    down_txt = ies_io.read(str(IES_DIR / "downlight_1995.ies"))
    for k in range(ies_n):
      b.add_light(
        Light(
          kind=LightKind.SPHERE,
          intensity=200.0,
          radius=0.05,
          xform=at((float(k % 10) - 4.5, float(k // 10) - 2.0, 3.0)),
          shaping=Shaping(cone_angle=180.0, ies=down_txt, ies_normalize=True),
        )
      )
  else:
    b.add_light(Light.sun((0.2, -0.4, -1.0), illuminance=5.0))
  if light_linking:
    b.set_light_linking(light_link=[0x1], shadow_link=[0x1], inst_light_link=[0x1], inst_shadow_link=[0x1])
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.4))
  b.add_camera("main", Camera(xform=at((0.0, -3.0, 1.5)), focal_length=24.0))
  return b.build()


def test_zero_scale_mesh_node_stays_zero_not_inflated_to_unit() -> None:
  """A mesh instance with scale=[0,0,0] keeps zero scale in bake_stretches and instance_poses."""
  sb = SceneBuilder()
  pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
  tris = np.array([[0, 1, 2]], np.int32)
  mesh = sb.add_mesh(pts, tris)
  zero_xf = np.zeros((3, 4), np.float32)
  zero_xf[:, 3] = [1.0, 2.0, 3.0]
  flat_xf = np.array([[1, 0, 0, 4], [0, 1, 0, 5], [0, 0, 0, 6]], np.float32)
  sb.add_instance(InstanceKind.MESH, mesh=mesh, xform=zero_xf, path="/World/hidden")
  sb.add_instance(InstanceKind.MESH, mesh=mesh, xform=flat_xf, path="/World/flat")
  scene = sb.build()

  report = LoadReport()
  baked = mesh_upload.bake_stretches(scene, scaled=True, report=report, paths=scene.instances.paths.tolist())
  # Zero-scale node stays 0.0 (not inflated to 1.0!).
  np.testing.assert_array_equal(baked.instances.xform[0, :, :3], np.zeros((3, 3), np.float32))
  poses = mesh_upload.instance_poses(baked)
  np.testing.assert_array_equal(poses.rot[0], np.zeros((3, 3), np.float32))
  # Non-zero flat [1, 1, 0] node is still reported and left unscaled (unit rotation).
  assert "gpu.instance.degenerate_mesh_scale(unscaled)" in report.approximated
  np.testing.assert_allclose(baked.instances.xform[1, :, :3], np.eye(3, dtype=np.float32), atol=1e-5)


def test_emissive_mirrored_mesh_flips_winding_and_a_box_over_it_hides_it() -> None:
  """Mirrored emissive mesh panel faces outward (+Z after X-reflection of CCW quad), and a box
  moved over the panel hides its light, though the fit is remembered."""
  b = rw.SceneBuilder()
  pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
  tris = np.array([[0, 1, 2], [0, 2, 3]], np.int32)  # CCW normal = +Z
  mesh = b.add_mesh(pts, tris)
  emat = b.add_material(Material(emission_color=(1.0, 1.0, 1.0), emission_luminance=10.0))
  dmat = b.add_material(Material(base_color=(0.5, 0.5, 0.5)))
  # Mirror along X: det < 0. Physical outward normal of the quad is STILL +Z!
  mirror = np.array([[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], np.float32)
  b.add_instance(InstanceKind.MESH, mesh=mesh, material=emat, xform=mirror, path="/World/Panel")
  b.add_instance(InstanceKind.BOX, material=dmat, size=(1.0, 1.0, 1.0), xform=at((5.0, 0.0, 0.0)))
  s1 = b.build()

  with_lights = emissive.add_panel_lights(s1)
  assert len(with_lights.lights) == 1
  # Rect light emits along its -Z axis, so -xform[:, 2] must point toward +Z.
  emit_dir = -with_lights.lights.xform[0, :, 2]
  assert emit_dir[2] > 0.99

  boxes = s1.instances
  xform = boxes.xform.copy()
  xform[1, :, 3] = 0.0
  moved = dataclasses.replace(s1, instances=dataclasses.replace(boxes, xform=xform))
  assert len(emissive.add_panel_lights(moved).lights) == 0


def test_displacement_uses_channel_scale_bias_and_linear_transfer() -> None:
  """Displacement uses amount.scale[channel] / bias[channel] and linear transfer for linear tex."""
  b = rw.SceneBuilder(displacement_options=DisplacementOptions(mode="true", max_level=0))
  pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
  tris = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
  uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
  mesh = b.add_mesh(pts, tris, uvs=uvs, uv_idx=tris)

  # Image with R=0, G=128 (~0.502), B=0; registered with default sRGB transfer on add_image,
  # then bound as LIN_REC709 texture on CHANNEL_G with scale[0]=0, scale[1]=2.0, bias[1]=0.1!
  img_arr = np.zeros((2, 2, 4), np.uint8)
  img_arr[..., 1] = 128
  img_arr[..., 3] = 255
  img_id = b.add_image(img_arr, transfer="srgb")
  tex_id = b.add_texture(img_id, colorspace=ColorSpace.LIN_REC709)
  ref = TextureRef(tex_id, channel=CHANNEL_G, scale=(0.0, 2.0, 0.0, 0.0), bias=(0.0, 0.1, 0.0, 0.0))
  mat = b.add_material(Material(displacement=Displacement(amount=ref)))
  b.add_instance(InstanceKind.MESH, mesh=mesh, material=mat)

  scene = b.build()
  displaced = scene.meshes.get(int(scene.instances.mesh[0]))
  expected_z = (128.0 / 255.0) * 2.0 + 0.1
  np.testing.assert_allclose(displaced.points[:, 2], expected_z, atol=1e-4)


def test_emissive_buried_test_skips_zero_size_and_singular_boxes() -> None:
  """Zero-thickness or singular boxes hide no emissive light."""
  from raywarp.scene.lighting.emissive import _in_a_box
  from raywarp.scene.model.lights import Lights

  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  # Zero-thickness box at origin in XY plane.
  b.add_instance("box", material=mat, size=(5.0, 5.0, 0.0), xform=at((0.0, 0.0, 0.0)))
  # Singular linear transform box.
  singular = np.zeros((3, 4), dtype=np.float32)
  singular[0, 0] = 1.0
  b.add_instance("box", material=mat, size=(1.0, 1.0, 1.0), xform=singular)
  scene = b.build()

  light = rw.Light(kind=rw.scene.LightKind.RECT, xform=at((0.0, 0.0, 10.0)))
  assert not _in_a_box(scene, Lights.from_records([light], bodies=[-1])).any()


def test_displacement_all_degenerate_mesh_keeps_valid_mesh_id() -> None:
  """All-degenerate displaced mesh keeps a valid mesh id and never writes NO_MESH (-1)."""
  from raywarp.scene.build.displacement import DisplacementOptions, displaced_mesh
  from raywarp.scene.model.material import Displacement
  from raywarp.scene.model.report import LoadReport
  from raywarp.scene.model.types import NO_MESH

  b = rw.SceneBuilder(displacement_options=DisplacementOptions(mode="true", max_level=2))
  # Triangle whose vertices are within welding tolerance -> collapses to degenerate after welding.
  pts = np.array([[0.0, 0.0, 0.0], [1e-15, 0.0, 0.0], [0.0, 1e-15, 0.0]], dtype=np.float32)
  tris = np.array([[0, 1, 2]], dtype=np.int32)
  uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
  mesh_id = b.add_mesh(pts, tris, uvs=uvs)
  tex = b.add_texture(np.full((4, 4, 4), 128, dtype=np.uint8), colorspace="data")
  mat = b.add_material(
    rw.Material(
      name="disp_degen",
      displacement=Displacement(amount=rw.scene.TextureRef(tex, channel=0)),
    )
  )
  b.add_instance("mesh", mesh=mesh_id, material=mat, xform=at((0.0, 0.0, 0.0)))
  scene = b.build()
  assert int(scene.instances.mesh[0]) == int(mesh_id)
  assert int(scene.instances.mesh[0]) != int(NO_MESH)

  # Direct displaced_mesh call also returns cleanly without crashing.
  report = LoadReport()
  out_pts, out_tris, _ = displaced_mesh(
    scene.meshes.get(0),
    rw.scene.TextureRef(tex, channel=0),
    np.full((4, 4), 0.5, dtype=np.float32),
    wrap=(0, 0),
    level=1,
    report=report,
  )
  assert len(out_pts) == 0 and len(out_tris) == 0


def test_validate_scene_checks_material_tex_fk_and_image_alignment() -> None:
  """Scene.from_arrays validates Materials.tex, MaterialExtras.tex*, and Images.offset."""
  b = rw.SceneBuilder()
  img = np.full((2, 2, 4), 1.0, dtype=np.float32)
  tex = b.add_texture(img, colorspace="linear")
  b.add_material(
    rw.Material(
      textures=((rw.scene.Slot.BASE_COLOR, rw.scene.TextureRef(tex)),),
      extras=rw.scene.OpenPbrExtras(textures=(("fuzz_color", rw.scene.TextureRef(tex)),)),
    )
  )
  scene = b.build()
  base_arrays = scene.arrays()

  # Out-of-bounds Materials.tex
  bad = {k: v.copy() for k, v in base_arrays.items()}
  bad["materials.tex"][0, 0] = 99
  with pytest.raises(ValueError, match=re.escape("Materials.tex")):
    rw.Scene.from_arrays(bad)

  # Out-of-bounds MaterialExtras.tex
  bad = {k: v.copy() for k, v in base_arrays.items()}
  bad["material_extras.tex"][0] = 99
  with pytest.raises(ValueError, match=re.escape("MaterialExtras.tex")):
    rw.Scene.from_arrays(bad)

  # Out-of-bounds MaterialExtras.tex_material
  bad = {k: v.copy() for k, v in base_arrays.items()}
  bad["material_extras.tex_material"][0] = 5
  with pytest.raises(ValueError, match=re.escape("MaterialExtras.tex_material")):
    rw.Scene.from_arrays(bad)

  # Out-of-bounds MaterialExtras.tex_input
  bad = {k: v.copy() for k, v in base_arrays.items()}
  bad["material_extras.tex_input"][0] = 999
  with pytest.raises(ValueError, match=re.escape("MaterialExtras.tex_input")):
    rw.Scene.from_arrays(bad)

  # Misaligned Images.offset (float32 image has itemsize 4; offset 1 is misaligned)
  bad = {k: v.copy() for k, v in base_arrays.items()}
  bad["images.data"] = np.concatenate([bad["images.data"], np.zeros(8, dtype=np.uint8)])
  bad["images.offset"][0] = 1
  with pytest.raises(ValueError, match="itemsize"):
    rw.Scene.from_arrays(bad)


def test_bake_stretches_keeps_the_pools_it_does_not_change() -> None:
  """An unmirrored stretch copies points only: the triangles and UVs stay the same buffers."""
  scene = _textured_scene(stretched=True, emissive_panel=True)
  baked, _xf = mesh_upload.bake_stretches_with_transforms(scene, scaled=True, report=scene.report, paths=["inst0", "inst1"])
  assert len(baked.meshes.points) > len(scene.meshes.points)
  assert np.shares_memory(baked.meshes.tris, scene.meshes.tris)
  assert np.shares_memory(baked.meshes.uvs, scene.meshes.uvs)


def test_identity_matrices_are_read_only() -> None:
  """`UV_IDENTITY` and `TEX_IDENTITY` cannot be mutated in place."""
  assert not UV_IDENTITY.flags["WRITEABLE"]
  assert not TEX_IDENTITY.flags["WRITEABLE"]
  with pytest.raises(ValueError, match="read-only"):
    UV_IDENTITY[0, 0] = 2.0
  with pytest.raises(ValueError, match="read-only"):
    TEX_IDENTITY[0, 0] = 2.0
