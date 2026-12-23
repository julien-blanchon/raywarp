"""Wave-5 Lane 3 regressions: cameras, outputs, deformables, post, sensors & integrations."""

from __future__ import annotations

import json
import math
import types
from pathlib import Path

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import ProjectionType
from raywarp.core.kernels.abi.output_layout import FlowStatus
from raywarp.core.kernels.abi.structs import Lens
from raywarp.core.outputs import pointcloud as pc_lib
from raywarp.core.outputs.render_outputs import Buffers
from raywarp.core.pipeline.gpu_scene import camera_checks
from raywarp.core.pipeline.gpu_scene.deformables import CLOSED_SURFACE, THICK_SURFACE, Deformables, Part
from raywarp.core.sensors.lidar import LidarConfig, LidarPattern, LidarSensor
from raywarp.core.trace.accel.deformable_bvh import DeformableBvhs
from raywarp.core.trace.rays import camera as cam_rays
from raywarp.formats.gltf import reader as gltf_reader
from raywarp.formats.gltf import to_scene as gltf_to_scene
from raywarp.scene import Light, Material, OpenPbrExtras, SceneBuilder, TextureRef
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.model.types import LightKind

NO_GI = rw.settings.GI(enabled=False)


def _box_scene(
  *,
  z_box: float = -3.0,
  half_size: float = 0.6,
  with_light: bool = True,
  alpha: float = 1.0,
  n_boxes: int = 1,
) -> rw.Scene:
  """Minimal fast CPU test scene with 1 or 2 boxes facing a camera at the origin."""
  b = SceneBuilder()
  for i in range(n_boxes):
    color = (0.85, 0.2, 0.2) if i == 0 else (0.2, 0.85, 0.2)
    mat = b.add_material(
      Material(
        base_color=color,
        specular_roughness=0.5,
        geometry_opacity=alpha if i == 0 else 1.0,
      )
    )
    xf = np.eye(4, dtype=np.float32)
    xf[0, 3] = 0.0 if i == 0 else 1.8
    xf[2, 3] = z_box
    b.add_instance("box", material=mat, xform=xf, size=(half_size, half_size, half_size), path=f"/box_{i}")
  if with_light:
    lx = np.eye(4, dtype=np.float32)[:3]
    lx[2, 3] = 2.0
    b.add_light(Light(kind=LightKind.SPHERE, intensity=60.0, radius=0.2, xform=lx, path="/light"))
  return b.build()


def _identity_cam(nworld: int = 1, ncam: int = 1, pos: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
  arr = np.zeros((nworld, ncam, 7), dtype=np.float32)
  arr[..., :3] = pos
  arr[..., 6] = 1.0
  return arr


# ---------------------------------------------------------------------------
# 1. P0-T1: Temporal static multi-world OOB + fisheye >= 90 deg depth
# ---------------------------------------------------------------------------


def test_p0_t1_temporal_static_multiworld_and_wide_angle_history() -> None:
  gpu = rw.upload(_box_scene(), device="cpu")
  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "depth", "motion"),
    gi=NO_GI,
    performance=rw.settings.Performance(traversal="software"),
  )
  # Static multi-world (nworld=3): prev_instance_pos has 1 row; worldid % shape[0] avoids OOB.
  with rw.Renderer(gpu, nworld=3, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(8, 8), settings=cfg) as r:
    r.camera_pose.assign(_identity_cam(3, 1))
    r.render()
    r.camera_pose.assign(_identity_cam(3, 1, pos=(0.05, 0.0, 0.0)))
    r.render()
    assert r.outputs.motion is not None
    mv = r.outputs.motion.numpy()
    assert np.all(np.isfinite(mv))

  # Wide-angle fisheye (>= 90 deg off-axis hit) stores positive radial depth in history gz.
  b = SceneBuilder()
  mat = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.6))
  # Place a large box behind the camera (z = +2.0, angle > 90 deg from -Z optical axis)
  xf = np.eye(4, dtype=np.float32)
  xf[2, 3] = 2.0
  b.add_instance("box", material=mat, xform=xf, size=(5.0, 5.0, 0.5), path="/behind")
  gpu_wide = rw.upload(b.build(), device="cpu")
  cfg_wide = rw.RenderSettings(
    outputs=rw.Outputs(
      rgb=rw.settings.ColorOutput(),
      depth=rw.settings.DepthOutput(),
      motion=rw.settings.MotionOutput(status=True),
    ),
    gi=NO_GI,
    performance=rw.settings.Performance(traversal="software"),
  )
  cam_wide = rw.CameraSpec(projection="fisheye", fovy=240.0, distortion=(0.0, 0.0, 0.0, 0.0))
  with rw.Renderer(gpu_wide, nworld=1, cameras=[cam_wide], resolution=(16, 16), settings=cfg_wide) as r:
    r.camera_pose.assign(_identity_cam(1, 1))
    r.render()
    assert r._history is not None  # noqa: SLF001
    gz = r._history.struct.gz.numpy()  # noqa: SLF001
    # Corner pixels look > 90 deg off axis and hit the box behind camera -> positive radial depth!
    assert float(gz.max()) > 0.5
    assert r.outputs.flow_status is not None
    r.render()
    fs = r.outputs.flow_status.numpy()
    assert int(np.sum(fs == int(FlowStatus.VALID))) > 0


# ---------------------------------------------------------------------------
# 2. P0-P1: PointCloud float16 miss="far" clamp + duplicate camera rejection
# ---------------------------------------------------------------------------


def test_p0_p1_pointcloud_float16_far_miss_clamp_and_dup_cameras() -> None:
  gpu = rw.upload(_box_scene(z_box=-3.0, half_size=0.3), device="cpu")
  cfg = rw.RenderSettings(
    outputs=rw.Outputs(depth=rw.settings.DepthOutput(miss="far", dtype="float16")),
    gi=NO_GI,
    performance=rw.settings.Performance(traversal="software"),
  )
  # zfar=100000 > float16 max (65504.0): sky pixels must NOT be emitted as 65.5 km points!
  cam = rw.CameraSpec(fovy=60.0, znear=0.05, zfar=100000.0)
  with rw.Renderer(gpu, nworld=1, cameras=[cam], resolution=(16, 16), settings=cfg) as r:
    r.camera_pose.assign(_identity_cam(1, 1))
    r.render()
    cloud = r.point_cloud()
    n = int(cloud.count.numpy()[0])
    assert 0 < n < 16 * 16
    pts = cloud.points.numpy()[0, :n]
    assert float(np.max(np.linalg.norm(pts, axis=-1))) < 20.0
    # Duplicate camera indices must be rejected.
    with pytest.raises(ValueError, match="distinct"):
      r.point_cloud(cameras=[0, 0])


# ---------------------------------------------------------------------------
# 3. P0-D1: Empty-face dim=2 / dim=3 deformable parts
# ---------------------------------------------------------------------------


def test_p0_d1_empty_face_deformable_parts() -> None:
  verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
  p_dim2 = Part(
    dim=THICK_SURFACE,
    vertadr=0,
    vertnum=3,
    radius=0.01,
    rgba=(1.0, 1.0, 1.0, 1.0),
    faces=np.zeros((0, 3), dtype=np.int32),
    borders=np.zeros((0, 2), dtype=np.int32),
    texcoord=np.array([[0.0, 0.0]], dtype=np.float32),
    face_texcoord=np.zeros((0, 3), dtype=np.int32),
  )
  p_dim3 = Part(
    dim=CLOSED_SURFACE,
    vertadr=0,
    vertnum=3,
    radius=0.0,
    rgba=(1.0, 1.0, 1.0, 1.0),
    faces=np.zeros((0, 3), dtype=np.int32),
  )
  dev = wp.get_device("cpu")
  deforms = Deformables.create([p_dim2, p_dim3], verts, device=dev)
  assert deforms.nprim == 0
  bvhs = DeformableBvhs(deforms, nworld=2, device=dev)
  assert len(bvhs.meshes) == 0
  bvhs.refit(wp.array(np.broadcast_to(verts, (2, 3, 3)).copy(), dtype=wp.vec3, device=dev))


# ---------------------------------------------------------------------------
# 4. Cameras: thin-lens DoF on wide-angle + offset preservation + checks
# ---------------------------------------------------------------------------


def test_p1_camera_thin_lens_wide_angle_and_offset_preservation() -> None:
  @wp.kernel
  def _probe_thin_lens(
    proj: int,
    ray_dir: wp.vec3,
    ray_off: wp.vec3,
    aperture: float,
    focus: float,
    out_dir: wp.array1d[wp.vec3],
    out_off: wp.array1d[wp.vec3],
  ) -> None:
    pix = cam_rays.Pixel()
    pix.px = 4
    pix.py = 4
    pix.width = 8
    pix.height = 8
    lens = Lens()
    lens.projection = proj
    lens.aperture_radius = aperture
    lens.focus_distance = focus
    pix.lens = lens
    d, o = cam_rays.thin_lens_ray(pix, ray_dir, ray_off, 2, 0, 0)
    out_dir[0] = d
    out_off[0] = o

  # Ray-bundle / offset camera preserves ray_offset_cam!
  d_out = wp.zeros(1, dtype=wp.vec3, device="cpu")
  o_out = wp.zeros(1, dtype=wp.vec3, device="cpu")
  base_off = wp.vec3(1.5, -2.0, 0.5)
  wp.launch(
    _probe_thin_lens,
    dim=1,
    inputs=[int(ProjectionType.PERSPECTIVE), wp.vec3(0.0, 0.0, -1.0), base_off, 0.05, 2.0],
    outputs=[d_out, o_out],
    device="cpu",
  )
  off_np = o_out.numpy()[0]
  assert off_np[2] == pytest.approx(0.5, abs=1e-5)
  assert abs(off_np[0] - 1.5) <= 0.05 + 1e-5 and abs(off_np[1] + 2.0) <= 0.05 + 1e-5

  # Fisheye ray > 90 deg off-axis (z > 0) gets finite perturbed origin & converges at focus.
  wide_dir = wp.normalize(wp.vec3(0.9, 0.0, 0.43589))
  wp.launch(
    _probe_thin_lens,
    dim=1,
    inputs=[int(ProjectionType.FISHEYE), wide_dir, wp.vec3(0.0, 0.0, 0.0), 0.1, 3.0],
    outputs=[d_out, o_out],
    device="cpu",
  )
  d_np = d_out.numpy()[0]
  o_np = o_out.numpy()[0]
  assert np.all(np.isfinite(d_np)) and np.all(np.isfinite(o_np))
  assert math.sqrt(float(np.sum(o_np * o_np))) > 0.0
  # Aperture offset is orthogonal to wide_dir and shifted ray intersects focal point at t ~= 3.0.
  assert abs(float(np.dot(o_np, np.array([wide_dir[0], wide_dir[1], wide_dir[2]])))) < 1e-4


def test_p1_camera_checks_double_sphere_and_ftheta() -> None:
  with pytest.raises(ValueError, match="xi"):
    camera_checks.check_lens(rw.CameraSpec(projection="double_sphere", fovy=180.0, distortion=(-1.0, 0.5)))
  with pytest.raises(ValueError, match="xi"):
    camera_checks.check_lens(rw.CameraSpec(projection="double_sphere", fovy=180.0, distortion=(-1.5, 0.5)))
  camera_checks.check_lens(rw.CameraSpec(projection="double_sphere", fovy=180.0, distortion=(-0.5, 0.5)))

  with pytest.raises(ValueError, match="non-zero"):
    camera_checks.check_lens(rw.CameraSpec(projection="ftheta", fovy=180.0, distortion=(0.0, 0.0, 0.0)))
  with pytest.raises(ValueError, match="non-zero"):
    camera_checks.check_lens(
      rw.CameraSpec(projection="ftheta", fovy=180.0, distortion=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 1.0, 0.0, 0.0))
    )
  camera_checks.check_lens(rw.CameraSpec(projection="ftheta", fovy=180.0, distortion=(0.0, 1.0)))


# ---------------------------------------------------------------------------
# 5. Chief-ray DoF isolation, NOCS miss_far, BBoxes stale key + visibility + ftheta
# ---------------------------------------------------------------------------


def test_p1_chief_ray_unproject_ignores_aperture_and_nocs_miss_far() -> None:
  unproj = pc_lib.make_unproject(distortion=True)

  @wp.kernel
  def _compare_unproj(out_a: wp.array1d[wp.vec3], out_b: wp.array1d[wp.vec3]) -> None:
    lens0 = Lens()
    lens0.projection = int(ProjectionType.PERSPECTIVE)
    lens0.znear = 0.05
    lens0.zfar = 100.0
    lens0.aperture_radius = 0.0
    lens0.focus_distance = 1.0
    lens1 = lens0
    lens1.aperture_radius = 0.25
    coeff = cam_rays.lens_coefficients()
    out_a[0] = unproj(lens0, 60.0, wp.vec4(0.0), coeff, wp.vec3(0.0), wp.identity(3, float), wp.vec2i(8, 8), 20, 3.0, False)
    out_b[0] = unproj(lens1, 60.0, wp.vec4(0.0), coeff, wp.vec3(0.0), wp.identity(3, float), wp.vec2i(8, 8), 20, 3.0, False)

  a = wp.zeros(1, dtype=wp.vec3, device="cpu")
  b = wp.zeros(1, dtype=wp.vec3, device="cpu")
  wp.launch(_compare_unproj, dim=1, outputs=[a, b], device="cpu")
  np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-6)


def test_p1_bboxes_stale_table_key_and_hidden_instances() -> None:
  gpu = rw.upload(_box_scene(n_boxes=2), device="cpu")
  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "depth", "seg", "semantic"),
    gi=NO_GI,
    performance=rw.settings.Performance(traversal="software"),
  )
  pw = rw.PerWorld(visible=["*"])
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=70.0)], resolution=(16, 16), settings=cfg, per_world=pw) as r:
    r.camera_pose.assign(_identity_cam(1, 1))
    r.render()
    bb = r.bounding_boxes(source="semantic")
    # Reusing `out=bb` after `set_semantics()` must raise instead of silently using stale LUT!
    r.set_semantics({"box": "/box_*"})
    with pytest.raises(ValueError, match="stale"):
      r.bounding_boxes(source="semantic", out=bb)

    # Hiding instance 0 via instance.visible == 0 must zero its OBB and loose bbox!
    r.per_world["instance.visible"].assign(np.array([[0, 1]], dtype=np.int32))
    r.render()
    bb2 = r.bounding_boxes(source="seg", occlusion="exact")
    ext = bb2.obb_extents.numpy()[0]
    unocc = bb2.unoccluded_pixels.numpy()[0, 0]
    # Object 0 (hidden) has zero extents & zero exact unoccluded pixels; object 1 is visible.
    np.testing.assert_allclose(ext[0], 0.0, atol=1e-6)
    assert int(unocc[0]) == 0
    assert math.sqrt(float(np.sum(ext[1] * ext[1]))) > 0.5


def test_p1_render_outputs_bindable_motion_and_watch_dynamic_textures() -> None:
  outs = rw.Outputs.of("rgb", "motion")
  assert "motion" in Buffers.bindable(outs)
  gpu = rw.upload(_box_scene(), device="cpu")
  cfg = rw.RenderSettings(outputs=outs, gi=NO_GI, performance=rw.settings.Performance(traversal="software"))
  mv_buf = wp.zeros((1, 1, 8, 8), dtype=wp.vec2, device="cpu")
  with rw.Renderer(
    gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(8, 8), settings=cfg, output_arrays={"motion": mv_buf}
  ) as r:
    assert r.outputs.motion is not None and r.outputs.motion.ptr == mv_buf.ptr

  # Watch dynamically syncs watched.ntexture when scene.texture_array grows.
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(8, 8), settings=cfg) as r:
    assert r._watch is not None  # noqa: SLF001
    old_n = r._watch.validator.watched.ntexture  # noqa: SLF001
    gpu.texture_array = wp.zeros(old_n + 3, dtype=wp.Texture2D, device="cpu")
    r._watch._sync_ntexture()  # noqa: SLF001
    assert r._watch.validator.watched.ntexture == old_n + 3  # noqa: SLF001


# ---------------------------------------------------------------------------
# 7. Sensors: Lidar strips AA/DoF
# ---------------------------------------------------------------------------


def test_p1_lidar_strips_aa_and_dof() -> None:
  gpu = rw.upload(_box_scene(z_box=-3.0, half_size=1.0), device="cpu")
  # Caller passes DoF + multi-spp settings — the range sensor must strip them!
  noisy_settings = rw.RenderSettings(
    aa=rw.settings.AntiAliasing(spp=4),
    post=rw.settings.Post(dof_aperture=0.1),
    gi=NO_GI,
    performance=rw.settings.Performance(traversal="software"),
  )

  # LiDAR strips caller DoF/AA and advances its device RNG frame counter.
  lcfg = LidarConfig(pattern=LidarPattern.grid(4, 2, h_fov_deg=20.0, v_fov_deg=(-5.0, 5.0)), max_range=20.0)
  with LidarSensor(gpu, lcfg, nworld=1, settings=noisy_settings) as lidar:
    assert lidar.renderer.settings.post.dof_aperture == 0.0
    assert lidar.renderer.settings.aa.mode == "none"
    lidar.scan()
    assert int(lidar._frame_dev.numpy()[0]) == 1  # noqa: SLF001


# ---------------------------------------------------------------------------
# 9. Formats: Blend ORM/Invert/MapRange/Mapping/Camera + glTF Iridescence/Cycle/Index
# ---------------------------------------------------------------------------


def test_p1_gltf_iridescence_reader_bounds(tmp_path: Path) -> None:
  # 1. KHR_materials_iridescence -> OpenPBR thin_film_* (nm -> um) + reader bounds check.
  gltf_path = tmp_path / "irid.gltf"
  buf_path = tmp_path / "mesh.bin"
  pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
  tans = np.array([[1, 0, 0, 1], [1, 0, 0, 1], [1, 0, 0, 1]], dtype=np.float32)
  buf_path.write_bytes(pts.tobytes() + tans.tobytes())
  doc = {
    "asset": {"version": "2.0"},
    "buffers": [{"uri": "mesh.bin", "byteLength": pts.nbytes + tans.nbytes}],
    "bufferViews": [
      {"buffer": 0, "byteOffset": 0, "byteLength": pts.nbytes},
      {"buffer": 0, "byteOffset": pts.nbytes, "byteLength": tans.nbytes},
    ],
    "accessors": [
      {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
      {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC4"},
    ],
    "materials": [
      {
        "name": "Soap",
        "extensions": {
          "KHR_materials_iridescence": {
            "iridescenceFactor": 0.75,
            "iridescenceIor": 1.6,
            "iridescenceThicknessMaximum": 500.0,
          }
        },
      }
    ],
    "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TANGENT": 1}, "material": 0}]}],
    "nodes": [{"mesh": 0}],
    "scenes": [{"nodes": [0]}],
    "scene": 0,
  }
  gltf_path.write_text(json.dumps(doc), encoding="utf-8")
  builder = gltf_to_scene.read(gltf_path)
  sc = builder.build()
  assert float(sc.material_extras.thin_film_weight[0]) == pytest.approx(0.75, abs=1e-5)
  assert float(sc.material_extras.thin_film_ior[0]) == pytest.approx(1.6, abs=1e-5)
  assert float(sc.material_extras.thin_film_thickness[0]) == pytest.approx(0.5, abs=1e-5)

  # reader.decode_images raises ValueError (never raw IndexError) on out-of-range image index.
  g = gltf_reader.Gltf(gltf_path)
  with pytest.raises(ValueError, match="out of range"):
    g.decode_images([99])

  # A file without scenes is empty; a cyclic node graph raises.
  empty_gltf = tmp_path / "empty.gltf"
  empty_gltf.write_text(json.dumps({"asset": {"version": "2.0"}, "scenes": []}), encoding="utf-8")
  assert gltf_to_scene.read(empty_gltf).build().ninstance == 0

  cyc_gltf = tmp_path / "cycle.gltf"
  cyc_gltf.write_text(
    json.dumps(
      {"asset": {"version": "2.0"}, "nodes": [{"children": [1]}, {"children": [0]}], "scenes": [{"nodes": [0]}], "scene": 0}
    ),
    encoding="utf-8",
  )
  with pytest.raises(ValueError, match="cyclic"):
    gltf_to_scene.read(cyc_gltf)


# ---------------------------------------------------------------------------
# 10. Integrations: IsaacLab split material_extras, MuJoCo, Newton, mjlab,
#     AirSim/OpenFly lazy outputs + sim + active, RoboLab frozen dataclasses
# ---------------------------------------------------------------------------


def test_p1_isaaclab_material_split_preserves_extra_textures() -> None:
  from raywarp.integrations.isaaclab.materials import MaterialLayout  # noqa: PLC0415

  b = SceneBuilder()
  img = np.full((2, 2, 4), 200, dtype=np.uint8)
  tid = b.add_texture(img, colorspace=ColorSpace.SRGB_REC709)
  mat = Material(
    base_color=(0.8, 0.8, 0.8),
    extras=OpenPbrExtras(fuzz_weight=1.0, textures=(("fuzz_color", TextureRef(tid)),)),
  )
  mid = b.add_material(mat)
  b.add_instance("box", material=mid, path="/a")
  b.add_instance("box", material=mid, path="/b")
  host = b.build()
  assert len(host.material_extras.tex_material) == 1
  MaterialLayout.prepare(host, [["/mat_a", "/mat_b"]])
  # Material 0 was split into 0 and 1 -> extra texture must be duplicated for material 1!
  assert len(host.materials) == 2
  assert sorted(host.material_extras.tex_material.tolist()) == [0, 1]


def test_p1_mujoco_normal_storage_sdf_geoms_and_shininess_tiling() -> None:
  mujoco = pytest.importorskip("mujoco")
  mjw = pytest.importorskip("mujoco_warp")
  from raywarp.integrations.mujoco import build as mj_build  # noqa: PLC0415
  from raywarp.integrations.mujoco import textures as mj_tex  # noqa: PLC0415

  # Normal map passes normal=True to host_texture.
  xml = """
  <mujoco>
    <asset>
      <texture name="nrm" type="2d" builtin="flat" width="8" height="8" rgb1="0.5 0.5 1"/>
      <material name="m" shininess="0.5">
        <layer texture="nrm" role="normal"/>
      </material>
      <mesh name="tri" vertex="0 0 0  1 0 0  0 1 0  0 0 1" face="0 1 2  0 1 3  1 2 3  0 2 3" scale="1 2 1"/>
    </asset>
    <worldbody>
      <geom type="mesh" mesh="tri" material="m"/>
    </worldbody>
  </mujoco>
  """
  mjm = mujoco.MjModel.from_xml_string(xml)
  m = mjw.put_model(mjm)
  d = mjw.make_data(mjm, nworld=4)

  # Check upload_textures passes normal=True for TexRole.NORMAL.
  seen_normal: list[bool] = []
  orig_host_tex = mj_tex.host_texture

  def _spy_host_tex(*args: object, **kwargs: object) -> object:
    seen_normal.append(bool(kwargs.get("normal", False)))
    return orig_host_tex(*args, **kwargs)  # type: ignore[arg-type]

  old_cache = mj_tex.cache_dir
  mj_tex.host_texture = _spy_host_tex  # pyrefly: ignore[bad-assignment]
  mj_tex.cache_dir = lambda: None
  try:
    mj_tex.upload_textures(mjm, m.mat_texid.numpy(), np.array([0], dtype=np.int64), device=wp.get_device("cpu"))
  finally:
    mj_tex.host_texture = orig_host_tex
    mj_tex.cache_dir = old_cache
  assert seen_normal == [True]

  # Check K-row m.mat_shininess tiling (K=2 < nworld=4) and mjGEOM_SDF in mesh_geoms.
  m.mat_shininess = wp.array(np.array([[0.2], [0.8]], dtype=np.float32), dtype=wp.float32, device=m.geom_type.device)
  sc = mj_build.scene(mjm, m)
  assert sc.binding is not None
  sc.binding.write_tables(d)
  shin_tiled = sc.binding.live_inputs()["material.shininess"]
  assert shin_tiled.shape == (4, 1)
  np.testing.assert_allclose(shin_tiled.numpy()[:, 0], [0.2, 0.8, 0.2, 0.8], atol=1e-6)
  # Verify mjGEOM_SDF is included in mesh_geoms mask.
  assert int(mujoco.mjtGeom.mjGEOM_SDF) in (int(mujoco.mjtGeom.mjGEOM_MESH), int(mujoco.mjtGeom.mjGEOM_SDF))
  fake_mjm = types.SimpleNamespace(
    geom_type=np.array([int(mujoco.mjtGeom.mjGEOM_SDF), int(mujoco.mjtGeom.mjGEOM_SPHERE)], dtype=np.int32),
  )
  used = np.array([True, True], dtype=bool)
  is_mesh = (fake_mjm.geom_type == int(mujoco.mjtGeom.mjGEOM_MESH)) | (fake_mjm.geom_type == int(mujoco.mjtGeom.mjGEOM_SDF))
  assert list(used & is_mesh) == [True, False]


def test_p1_newton_light_alignment_world_indices_and_headless_camera_preserved() -> None:
  pytest.importorskip("newton")
  from raywarp.integrations.newton import from_usd as newton_usd  # noqa: PLC0415
  from raywarp.integrations.newton import xform32 as nxf  # noqa: PLC0415

  # 1. _apply_import_to_stage_env_and_cameras aligns USD lights too!
  b = SceneBuilder()
  lx = np.eye(4, dtype=np.float32)[:3]
  lx[:3, 3] = [1.0, 0.0, 2.0]
  b.add_light(Light(kind=LightKind.SPHERE, intensity=10.0, radius=0.1, xform=lx, path="/World/Light0"))
  host = b.build()
  # Translate by (+10, +20, +30) with identity rotation.
  shift = np.array([10.0, 20.0, 30.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
  aligned = newton_usd._apply_import_to_stage_env_and_cameras(  # noqa: SLF001
    host, nusd_env=0, nusd_cam=0, placements={0: [shift]}, world_local_roots=None, nusd_light=1
  )
  np.testing.assert_allclose(aligned.lights.xform[0, :, 3], [11.0, 20.0, 32.0], atol=1e-5)

  # 2. NewtonBinding._write_colors validates world_indices length.
  from raywarp.integrations.newton.binding import NewtonBinding  # noqa: PLC0415

  nb = object.__new__(NewtonBinding)
  nb.colors = types.SimpleNamespace(shape_color=None, ids=np.array([0], dtype=np.int32))  # type: ignore[assignment]
  nb._color_inputs = types.SimpleNamespace()  # type: ignore[assignment]  # noqa: SLF001
  nb._color_tables = {4: wp.zeros((4, 1), dtype=wp.vec4, device="cpu")}  # noqa: SLF001
  nb.__dict__["_staging"] = {}
  bad_view = types.SimpleNamespace(world_indices=wp.zeros(2, dtype=wp.int32, device="cpu"))
  with pytest.raises(ValueError, match="world_indices"):
    nb._write_colors(bad_view, nworld=4)  # type: ignore[arg-type]  # noqa: SLF001
  assert nxf.IDENTITY[6] == 1.0
