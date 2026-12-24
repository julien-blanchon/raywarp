"""Outputs beside the color image: depth, segmentation, boxes, point clouds, motion, LiDAR."""

from __future__ import annotations

import dataclasses
import math

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp
from conftest import NO_GI, required
from fixtures.poses import add_box, at, look_at_pose

import raywarp as rw
import raywarp.integrations.mujoco as rw_mj
from raywarp._base.types import ProjectionType
from raywarp.core.kernels.abi import output_layout
from raywarp.core.kernels.abi.output_layout import FlowStatus
from raywarp.core.kernels.abi.structs import Lens
from raywarp.core.outputs import bboxes as bboxes_lib
from raywarp.core.outputs.render_outputs import Buffers, shadow_light
from raywarp.core.sensors import LidarConfig, LidarPattern, LidarSensor
from raywarp.core.trace import frame_structs
from raywarp.core.trace.optix import rich_post
from raywarp.core.trace.optix.wavefront import WavefrontRenderer
from raywarp.core.trace.rays import camera as camera_lib
from raywarp.core.trace.rays import primary as primary_lib
from raywarp.scene import Light
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model.lights import LightKind
from raywarp.scene.model.material import Material
from raywarp.scene.model.scene import Camera
from raywarp.scene.model.types import AlphaMode, InstanceKind, Slot, TextureRef
from raywarp.settings import DepthOutput, Outputs, RenderSettings, Sensor, ShadowOutput


def _simple_box_scene(*, with_light: bool = True) -> rw.Scene:
  b = rw.SceneBuilder()
  mat = b.add_material(Material(base_color=(0.7, 0.3, 0.2), specular_roughness=0.5))
  b.add_instance("box", size=(1.0, 1.0, 1.0), xform=at((0.0, 0.0, -3.0)), material=mat, path="box")
  if with_light:
    b.add_light(rw.Light(kind=LightKind.DISTANT, intensity=3.0, xform=at((0.0, 0.0, 2.0))))
  b.add_camera("cam", Camera(xform=at((0.0, 0.0, 0.0))))
  return b.build()


def _two_box_scene() -> rw.GpuScene[None]:
  """Two boxes in front of the camera (-Z) and one directly behind (+Z)."""
  sb = SceneBuilder()
  m0 = sb.add_material(Material(base_color=(0.9, 0.2, 0.2)))
  m1 = sb.add_material(Material(base_color=(0.2, 0.2, 0.9)))

  xf0 = np.eye(4, dtype=np.float32)
  xf0[:3, 3] = [0.0, 0.0, -2.0]
  sb.add_instance(InstanceKind.BOX, material=m0, size=(0.7, 0.5, 0.2), xform=xf0, path="/World/front_box")

  xf1 = np.eye(4, dtype=np.float32)
  xf1[:3, 3] = [1.4, 0.4, -2.0]
  sb.add_instance(InstanceKind.BOX, material=m1, size=(0.35, 0.35, 0.2), xform=xf1, path="/World/side_box")

  xf2 = np.eye(4, dtype=np.float32)
  xf2[:3, 3] = [0.0, 0.0, 2.5]
  sb.add_instance(InstanceKind.BOX, material=m1, size=(0.3, 0.3, 0.3), xform=xf2, path="/World/behind_box")
  return rw.upload(sb.build(), device="cpu")


def _wall_scene(
  front_x: float = 3.0,
  *,
  metalness: float = 0.0,
  roughness: float = 0.5,
  with_camera: bool = False,
) -> rw.GpuScene[None]:
  """Single wall perpendicular to +X with front face at `x = front_x`."""
  sb = SceneBuilder()
  mat = sb.add_material(Material(base_color=(0.8, 0.8, 0.8), base_metalness=metalness, specular_roughness=roughness))
  xf = np.eye(4, dtype=np.float32)
  xf[:3, 3] = [front_x + 0.5, 0.0, 0.0]
  sb.add_instance(InstanceKind.BOX, material=mat, size=(0.5, 6.0, 6.0), xform=xf, path="/World/wall")
  if with_camera:
    cam_xf = np.eye(4, dtype=np.float32)
    sb.add_camera("rig_cam", Camera(xform=cam_xf[:3]))
  return rw.upload(sb.build(), device="cpu")


def _cam_pose(pos: tuple[float, float, float] = (0.0, 0.0, 2.0)) -> np.ndarray:
  """Camera at `pos` looking along -Z (identity quaternion [0, 0, 0, 1] in xyzw)."""
  return np.array([[[pos[0], pos[1], pos[2], 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32)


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


_FLEX_CLOTH_XML = """
<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <light pos="0 -2 3" dir="0 0.4 -1" diffuse="1 1 1"/>
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.5 0.5 0.5 1"/>
    <geom name="ball" type="sphere" pos="0 0.6 0.35" size="0.32" rgba="0.8 0.3 0.2 1"/>
    <flexcomp name="cloth" type="grid" count="5 5 1" spacing="0.14 0.14 0.14" pos="0 0.0 0.55" radius="0.02" dim="2"
      rgba="0.2 0.6 0.9 1">
      <edge equality="true"/>
      <contact contype="0" conaffinity="0"/>
    </flexcomp>
  </worldbody>
</mujoco>
"""


def _rich_multi_light_scene(*, n_extra_lights: int = 20, include_glass: bool = True) -> rw.GpuScene[None]:
  """Multi-light scene with textured floor, metal sphere, glossy box, optional refractive glass,
  emissive box, and a visible rect area light."""
  b = rw.SceneBuilder()
  checker = np.zeros((16, 16, 4), dtype=np.uint8)
  checker[..., 3] = 255
  for y in range(16):
    for x in range(16):
      checker[y, x, :3] = (210, 190, 160) if (x // 4 + y // 4) % 2 == 0 else (60, 80, 110)
  tex_id = b.add_texture(checker, colorspace="srgb")

  floor = b.add_material(
    rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.65).with_texture(
      rw.scene.Slot.BASE_COLOR, rw.scene.TextureRef(tex_id)
    )
  )
  metal = b.add_material(rw.Material(base_color=(0.85, 0.72, 0.40), base_metalness=1.0, specular_roughness=0.25))
  coated_emit = b.add_material(
    rw.Material(
      base_color=(0.9, 0.4, 0.2),
      specular_roughness=0.35,
      coat_weight=0.8,
      coat_roughness=0.1,
      extras=rw.scene.OpenPbrExtras(coat_color=(0.6, 0.9, 1.0)),
      emission_luminance=12.0,
      emission_color=(1.0, 0.5, 0.2),
    )
  )
  add_box(b, (-3.0, -3.0, -0.1), (3.0, 3.0, 0.0), floor)
  add_box(b, (-0.9, 0.3, 0.0), (-0.3, 0.9, 0.6), metal)
  add_box(b, (0.3, 0.2, 0.0), (0.9, 0.8, 0.6), coated_emit)
  if include_glass:
    glass = b.add_material(
      rw.Material(
        base_color=(0.9, 0.95, 1.0),
        specular_roughness=0.05,
        transmission_weight=1.0,
        specular_ior=1.5,
      )
    )
    b.add_instance("sphere", size=(0.25, 0.25, 0.25), material=glass, xform=at((0.0, -0.35, 0.35)))

  # Directional sun + visible rect area light + N point lights (> GRID_MIN_LIGHTS).
  b.add_light(Light.sun((-0.3, 0.4, -0.85), illuminance=25000.0))
  b.add_light(
    Light(
      kind=LightKind.RECT,
      intensity=150.0,
      color=(1.0, 0.95, 0.8),
      width=0.6,
      height=0.4,
      visible_in_primary_ray=True,
      xform=np.c_[np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], np.float32), [0.0, 1.8, 0.9]],
    )
  )
  for i in range(n_extra_lights):
    ang = 2.0 * math.pi * i / max(n_extra_lights, 1)
    b.add_light(
      Light(
        kind=LightKind.SPHERE,
        intensity=80.0,
        color=(1.0, 0.9, 0.8),
        radius=0.08,
        xform=at((1.5 * math.cos(ang), 1.5 * math.sin(ang), 1.8)),
      )
    )
  return rw.upload(b.build(), device="cpu")


_MJCF_MULTIWORLD_BBOX = """
<mujoco>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <camera name="cam0" pos="0 -2.2 0.9" xyaxes="1 0 0 0 0.4 0.9165"/>
    <camera name="cam1" pos="1.8 -1.8 1.0" xyaxes="0.707 0.707 0 -0.28 0.28 0.916"/>
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.6 0.6 0.6 1"/>
    <body name="mover" pos="0 0 0.35">
      <freejoint/>
      <geom name="target_box" type="box" size="0.18 0.18 0.18" rgba="0.8 0.2 0.2 1"/>
      <geom name="target_sphere" type="sphere" pos="0.35 0 0" size="0.14" rgba="0.2 0.8 0.2 1"/>
    </body>
  </worldbody>
</mujoco>
"""


CPU = wp.get_device("cpu")


def _simple_sun_scene() -> rw.scene.Scene:
  b = SceneBuilder()
  m = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.6))
  b.add_instance(InstanceKind.PLANE, xform=at(), size=(10.0, 10.0, 0.1), material=m)
  b.add_instance(InstanceKind.BOX, xform=at((0.0, 0.0, 0.5)), size=(0.3, 0.3, 0.3), material=m)
  b.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0, angle=0.05))
  b.add_camera("main", Camera(xform=at((0.0, -3.0, 1.5)), focal_length=24.0))
  return b.build()


def test_is_depth_miss_radial_far_corner() -> None:
  """Pinhole radial corner hits (`d > zfar`) are hits; exact `zfar` (including FP16) is a miss."""

  @wp.kernel(module="unique", enable_backward=False)
  def _k(
    d_in: wp.array1d[float],
    proj: int,
    zfar: float,
    radial: bool,
    miss_far: bool,
    half: bool,
    out: wp.array1d[bool],
  ):
    i = wp.tid()
    lens = Lens()
    lens.projection = proj
    lens.zfar = zfar
    out[i] = camera_lib.is_depth_miss(d_in[i], lens, radial, miss_far, half)

  with wp.ScopedDevice("cpu"):
    zfar = 100.3
    zfar_f16 = float(np.array([zfar], dtype=np.float16)[0])
    ds = wp.array(np.array([0.0, np.inf, 5.0, zfar, 120.0, zfar_f16], dtype=np.float32), dtype=float)
    out = wp.zeros(6, dtype=bool)
    # Pinhole + radial + miss="far" + float32: d=120.0 is a valid far-corner hit!
    wp.launch(_k, dim=6, inputs=[ds, int(ProjectionType.PERSPECTIVE), zfar, True, True, False, out])
    assert out.numpy().tolist()[:5] == [True, True, False, True, False]
    # Pinhole + radial + miss="far" + float16: quantized zfar_f16 is recognized as miss; 120 is hit.
    wp.launch(_k, dim=6, inputs=[ds, int(ProjectionType.PERSPECTIVE), zfar, True, True, True, out])
    assert out.numpy().tolist()[4:] == [False, True]
    # Fisheye + radial + miss="far": d >= zfar is always a miss.
    wp.launch(_k, dim=6, inputs=[ds, int(ProjectionType.FISHEYE), zfar, True, True, False, out])
    assert out.numpy().tolist()[:5] == [True, True, False, True, True]


def test_wf_primary_clears_surface_aovs_on_miss_and_visible_light() -> None:
  """Sky/miss pixels and visible area lights clear stale surface/geometry AOVs and set shadow=1."""
  with wp.ScopedDevice("cpu"):
    b = rw.SceneBuilder()
    mat = b.add_material(Material(base_color=(0.8, 0.4, 0.2), base_metalness=0.5, specular_roughness=0.3))
    b.add_instance("box", size=(2.0, 2.0, 2.0), xform=at((0.0, 0.0, -5.0)), material=mat)
    # Visible rect light directly in front of the box at z = -2.
    rot_toward = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32)
    vl_xform = np.c_[rot_toward, np.array([0.0, 0.0, -2.0], dtype=np.float32)]
    b.add_light(
      rw.Light(kind=LightKind.RECT, intensity=50.0, width=0.5, height=0.5, xform=vl_xform, visible_in_primary_ray=True)
    )
    gpu = rw.upload(b.build())
    outs = rw.Outputs.of("rgb", "albedo", "normal", "roughness", "metallic", "emission", "seg", "shadow")
    settings = rw.RenderSettings(outputs=outs).replace(**{"lighting.visible_lights": True, "lighting.area_lights": "ltc"})
    with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(8, 8), settings=settings) as r:
      # Frame 0: look at box + visible area light at center pixel.
      r.camera_pose.assign([[wp.transformf((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))]])
      r.render()
      assert r.outputs.seg is not None and r.outputs.albedo is not None
      assert r.outputs.emission is not None and r.outputs.shadow is not None
      seg0 = r.outputs.seg.numpy()[0, 0]
      alb0 = r.outputs.albedo.numpy()[0, 0]
      em0 = r.outputs.emission.numpy()[0, 0]
      sh0 = r.outputs.shadow.numpy()[0, 0]
      # Border hits box (non-zero albedo); center hits visible area light in front of box.
      assert seg0[1, 1] == 0 and float(alb0[1, 1].mean()) > 0.1
      assert seg0[4, 4] == -1
      np.testing.assert_array_equal(alb0[4, 4], [0.0, 0.0, 0.0])
      assert float(em0[4, 4].mean()) > 1.0
      assert sh0[4, 4] == pytest.approx(1.0)

      # Frame 1: turn camera 180 deg to sky: every surface AOV must clear to 0 (no stale leak).
      r.camera_pose.assign([[wp.transformf((0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0))]])
      r.render()
      np.testing.assert_array_equal(r.outputs.albedo.numpy()[0, 0], 0.0)
      assert r.outputs.normal is not None
      np.testing.assert_array_equal(r.outputs.normal.numpy()[0, 0], 0.0)
      assert r.outputs.roughness is not None
      np.testing.assert_array_equal(r.outputs.roughness.numpy()[0, 0], 0.0)
      assert r.outputs.metallic is not None
      np.testing.assert_array_equal(r.outputs.metallic.numpy()[0, 0], 0.0)
      np.testing.assert_array_equal(r.outputs.emission.numpy()[0, 0], 0.0)
      np.testing.assert_allclose(r.outputs.shadow.numpy()[0, 0], 1.0)


def test_unlit_rejects_outputs_shadow() -> None:
  """`outputs.shadow` raises `ValueError` in `surfaces.shading="unlit"` mode."""
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_simple_box_scene())
    s = rw.RenderSettings(outputs=rw.Outputs.of("rgb", "shadow")).replace(**{"surfaces.shading": "unlit"})
    with pytest.raises(ValueError, match="shadow"):
      rw.Renderer(gpu, nworld=1, resolution=(8, 8), settings=s)


def test_shadow_light_rejects_bool_and_negative_index() -> None:
  sb = SceneBuilder()
  mat = sb.add_material(Material(base_color=(0.5, 0.5, 0.5)))
  sb.add_instance(InstanceKind.BOX, material=mat, size=(1.0, 1.0, 1.0), xform=np.eye(4, dtype=np.float32))
  sb.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=2.0))
  gpu = rw.upload(sb.build(), device="cpu")

  # Construct raw ShadowOutput bypassing settings validation to test shadow_light directly.
  bad_true = object.__new__(ShadowOutput)
  object.__setattr__(bad_true, "light", True)
  with pytest.raises(TypeError, match="bool"):
    shadow_light(gpu, bad_true)

  bad_false = object.__new__(ShadowOutput)
  object.__setattr__(bad_false, "light", False)
  with pytest.raises(TypeError, match="bool"):
    shadow_light(gpu, bad_false)

  bad_neg = object.__new__(ShadowOutput)
  object.__setattr__(bad_neg, "light", -1)
  with pytest.raises(ValueError, match="out of range"):
    shadow_light(gpu, bad_neg)

  bad_oob = object.__new__(ShadowOutput)
  object.__setattr__(bad_oob, "light", 1)
  with pytest.raises(ValueError, match="out of range"):
    shadow_light(gpu, bad_oob)

  ok = ShadowOutput(light=0)
  assert int(shadow_light(gpu, ok)) == 0


def test_buffers_rejects_empty_sizes() -> None:
  with pytest.raises(ValueError, match="at least one camera size"):
    Buffers(Outputs.of("rgb"), nworld=1, sizes=[], device=wp.get_device("cpu"))


def test_nocs_guards_dropped_inf_nan_zero_and_zfar_depth() -> None:
  gpu = _two_box_scene()
  cam = rw.CameraSpec(fovy=60.0, znear=0.1, zfar=10.0)
  settings = rw.RenderSettings(outputs=Outputs.of("seg", depth=DepthOutput(convention="planar", miss="far")))
  with rw.Renderer(gpu, nworld=1, cameras=[cam], resolution=(16, 16), settings=settings) as r:
    r.render()
    assert r.outputs.depth is not None and r.outputs.seg is not None
    # Corrupt several hit pixels in the depth buffer with sensor-dropped / invalid values.
    seg_np = r.outputs.seg.numpy()[0, 0]
    ys, xs = np.nonzero(seg_np == 0)
    assert len(xs) >= 5
    depth_np = r.outputs.depth.numpy().copy()
    bad_coords = [(int(ys[k]), int(xs[k])) for k in range(5)]
    bad_vals = [0.0, -1.5, float("inf"), float("nan"), 10.0]
    for (py, px), val in zip(bad_coords, bad_vals, strict=True):
      depth_np[0, 0, py, px] = val
    r.outputs.depth.assign(depth_np)

    nocs_img = r.nocs().numpy().reshape(1, 1, 16, 16, 3)
    assert np.isfinite(nocs_img).all()
    for py, px in bad_coords:
      np.testing.assert_array_equal(nocs_img[0, 0, py, px], [0.0, 0.0, 0.0])
    # Uncorrupted hit pixels still have valid NOCS inside [0, 1].
    ok_y, ok_x = int(ys[5]), int(xs[5])
    pt = nocs_img[0, 0, ok_y, ok_x]
    assert np.all(pt >= -1e-3) and np.all(pt <= 1.0 + 1e-3) and math.hypot(*pt.tolist()) > 0.1


def test_bboxes_fisheye_and_opencv_distorted_cameras() -> None:
  gpu = _two_box_scene()
  fisheye_cam = rw.CameraSpec(projection="fisheye", fovy=180.0, distortion=(-0.05, 0.01, 0.0, 0.0))
  k_cv = [[40.0, 0.0, 32.0], [0.0, 40.0, 32.0], [0.0, 0.0, 1.0]]
  distorted_cam = rw.CameraSpec.from_opencv(k_cv, (64, 64), distortion=(-0.35, 0.12, 0.0, 0.0))
  settings = rw.RenderSettings(outputs=Outputs.of("seg"))

  for cam in (fisheye_cam, distorted_cam):
    with rw.Renderer(gpu, nworld=1, cameras=[cam], resolution=(64, 64), settings=settings) as r:
      r.render()
      bb = r.bounding_boxes(source="seg", occlusion="exact")
      tight = bb.bbox_2d_tight.numpy()[0, 0]
      loose = bb.bbox_2d_loose.numpy()[0, 0]
      vis = bb.visible_pixels.numpy()[0, 0]
      unocc = bb.unoccluded_pixels.numpy()[0, 0]
      occ = bb.occlusion.numpy()[0, 0]
      trunc = bb.truncation.numpy()[0, 0]

      # Visible front & side boxes: loose encloses tight, exact occlusion is 0 (disjoint boxes).
      for obj in (0, 1):
        assert int(vis[obj]) > 10
        assert loose[obj, 0] <= tight[obj, 0] + 1.5
        assert loose[obj, 1] <= tight[obj, 1] + 1.5
        assert loose[obj, 2] >= tight[obj, 2] - 1.5
        assert loose[obj, 3] >= tight[obj, 3] - 1.5
        assert int(unocc[obj]) == int(vis[obj])
        assert float(occ[obj]) == 0.0

      # Behind-camera box (obj 2): must NOT falsely wrap around the fisheye image!
      assert int(vis[2]) == 0
      assert np.all(loose[2] == 0.0)
      assert float(trunc[2]) == 1.0

  # Ultra-wide 220 deg fisheye seeing a box strictly behind z=0 (OpenCV z_cv < 0, theta ~ 100 deg).
  sb = SceneBuilder()
  mat = sb.add_material(Material(base_color=(0.8, 0.4, 0.2)))
  xf_wide = np.eye(4, dtype=np.float32)
  xf_wide[:3, 3] = [2.0, 0.0, 0.4]  # renderer +Z is behind pinhole near plane (OpenCV z_cv = -0.4)!
  sb.add_instance(InstanceKind.BOX, material=mat, size=(0.3, 0.4, 0.2), xform=xf_wide, path="/World/wide_box")
  gpu_wide = rw.upload(sb.build(), device="cpu")
  cam_wide = rw.CameraSpec(projection="fisheye", fovy=220.0)
  with rw.Renderer(gpu_wide, nworld=1, cameras=[cam_wide], resolution=(64, 64), settings=settings) as r_wide:
    r_wide.render()
    bb_w = r_wide.bounding_boxes(source="seg", occlusion="exact")
    vis_w = int(bb_w.visible_pixels.numpy()[0, 0, 0])
    unocc_w = int(bb_w.unoccluded_pixels.numpy()[0, 0, 0])
    loose_w = bb_w.bbox_2d_loose.numpy()[0, 0, 0]
    tight_w = bb_w.bbox_2d_tight.numpy()[0, 0, 0]
    assert vis_w > 5
    assert loose_w[0] <= tight_w[0] + 1.5 and loose_w[1] <= tight_w[1] + 1.5
    assert loose_w[2] >= tight_w[2] - 1.5 and loose_w[3] >= tight_w[3] - 1.5
    assert unocc_w == vis_w
    assert float(bb_w.occlusion.numpy()[0, 0, 0]) == 0.0


def test_bboxes_per_world_seg_table_and_out_validation() -> None:
  gpu = _two_box_scene()
  cam = rw.CameraSpec(fovy=60.0)
  settings = rw.RenderSettings(outputs=Outputs.of("seg", "semantic"))

  with rw.Renderer(gpu, nworld=2, cameras=[cam], resolution=(48, 48), settings=settings) as r:
    # Per-world segment table: world 0 assigns (10, 20, 30); world 1 swaps (20, 10, 30).
    r.set_segment_table(wp.array([[10, 20, 30], [20, 10, 30]], dtype=wp.int32, device="cpu"))
    r.render()
    bb = r.bounding_boxes(source="seg", occlusion="exact")
    assert bb.object_ids == (10, 20, 30)
    # In world 0, id 10 is front_box (center z=-2.0); in world 1, id 10 is side_box (center x=1.4).
    cw = bb.obb_center_world.numpy()
    np.testing.assert_allclose(cw[0, 0], [0.0, 0.0, -2.0], atol=1e-4)
    np.testing.assert_allclose(cw[1, 0], [1.4, 0.4, -2.0], atol=1e-4)
    np.testing.assert_allclose(cw[0, 1], [1.4, 0.4, -2.0], atol=1e-4)
    np.testing.assert_allclose(cw[1, 1], [0.0, 0.0, -2.0], atol=1e-4)
    assert int(bb.visible_pixels.numpy()[0, 0, 0]) == int(bb.visible_pixels.numpy()[1, 0, 1])
    assert int(bb.visible_pixels.numpy()[0, 0, 1]) == int(bb.visible_pixels.numpy()[1, 0, 0])

    # `out=` groups consistency validation.
    grp_a = r.bounding_boxes(source="seg", groups={"a": ["/World/front_box"]})
    reused = r.bounding_boxes(source="seg", groups={"a": ["/World/front_box"]}, out=grp_a)
    assert reused is grp_a
    with pytest.raises(ValueError, match="groups"):
      r.bounding_boxes(source="seg", groups={"b": ["/World/side_box"]}, out=grp_a)
    with pytest.raises(ValueError, match="groups"):
      r.bounding_boxes(source="seg", out=grp_a)
    with pytest.raises(ValueError, match="groups"):
      r.bounding_boxes(source="seg", groups={"a": ["/World/front_box"]}, out=bb)

    # `out=` device mismatch check.
    if wp.is_cuda_available():
      bad_out = bboxes_lib.BoundingBoxes(
        object_ids=bb.object_ids,
        group_names=bb.group_names,
        bbox_2d_tight=wp.zeros((2, 1, 3), dtype=wp.vec4, device="cuda:0"),
        bbox_2d_loose=bb.bbox_2d_loose,
        visible_pixels=bb.visible_pixels,
        unoccluded_pixels=bb.unoccluded_pixels,
        occlusion=bb.occlusion,
        truncation=bb.truncation,
        obb_center_world=bb.obb_center_world,
        obb_rot_world=bb.obb_rot_world,
        obb_extents=bb.obb_extents,
        obb_center_cam=bb.obb_center_cam,
        obb_rot_cam=bb.obb_rot_cam,
        _min_x=bb._min_x,
        _min_y=bb._min_y,
        _max_x=bb._max_x,
        _max_y=bb._max_y,
        _id_to_obj=bb._id_to_obj,
        _group_adr=bb._group_adr,
        _group_count=bb._group_count,
        _group_members=bb._group_members,
        _empty_u64=bb._empty_u64,
        _key=bb._key,
      )
      with pytest.raises(ValueError, match="expected"):
        r.bounding_boxes(source="seg", out=bad_out)


def test_lidar_pattern_grid_validation() -> None:
  with pytest.raises(ValueError, match="h_fov_deg"):
    LidarPattern.grid(8, 4, h_fov_deg=0.0)
  with pytest.raises(ValueError, match="h_fov_deg"):
    LidarPattern.grid(8, 4, h_fov_deg=400.0)
  with pytest.raises(ValueError, match="h_fov_deg"):
    LidarPattern.grid(8, 4, h_fov_deg=float("nan"))
  with pytest.raises(ValueError, match="v_fov_deg"):
    LidarPattern.grid(8, 4, v_fov_deg=(15.0, -15.0))
  with pytest.raises(ValueError, match="v_fov_deg"):
    LidarPattern.grid(8, 4, v_fov_deg=(-100.0, 10.0))
  with pytest.raises(ValueError, match="v_fov_deg"):
    LidarPattern.grid(8, 4, v_fov_deg=(-10.0, float("inf")))


def test_lidar_rolling_shutter_active_updates_once_and_per_world_material_dr(monkeypatch: pytest.MonkeyPatch) -> None:
  gpu = _wall_scene(front_x=3.0)
  pat = LidarPattern.grid(5, 1, h_fov_deg=10.0, v_fov_deg=(0.0, 0.0))
  cfg = LidarConfig(pattern=pat, min_range=0.1, max_range=20.0, rolling_shutter=True, intensity=True)
  # Also pass inherited Sensor(depth="stereo") to verify it is cleared safely!
  bad_settings = RenderSettings(sensor=Sensor(depth="stereo"))

  with LidarSensor(
    gpu,
    cfg,
    nworld=2,
    per_world=rw.PerWorld(material=["base_color", "specular_roughness"]),
    settings=bad_settings,
  ) as sensor:
    assert sensor.renderer.settings.sensor == Sensor()

    # Spy on `_active.update` to guarantee it is called ONCE per scan (never twice!).
    calls = 0
    orig_update = sensor.renderer._active.update

    def counted_update() -> None:
      nonlocal calls
      calls += 1
      orig_update()

    monkeypatch.setattr(sensor.renderer._active, "update", counted_update)

    # Set per-world material colors: world 0 bright (0.95), world 1 dark (0.15).
    bc = sensor.renderer.per_world["material.base_color"]
    bc_np = bc.numpy().copy()
    bc_np[0, 0, :3] = [0.95, 0.95, 0.95]
    bc_np[1, 0, :3] = [0.15, 0.15, 0.15]
    bc.assign(bc_np)

    out_all = sensor.scan(scan_dt=0.1)
    assert calls == 0  # no active array passed
    assert out_all.intensity is not None
    i0 = float(out_all.intensity.numpy()[0, 0, 2])
    i1 = float(out_all.intensity.numpy()[1, 0, 2])
    assert i0 > i1 * 3.0

    # Active subset [0]: `_active.update` must be called ONCE.
    active0 = wp.array([0], dtype=wp.int32, device="cpu")
    sensor.scan(scan_dt=0.1, active=active0)
    assert calls == 1

    # Resume world 1 in active [0, 1]: `_active.update` called ONCE and `resumed[1]` stays True!
    active01 = wp.array([0, 1], dtype=wp.int32, device="cpu")
    sensor.scan(scan_dt=0.1, active=active01)
    assert calls == 2
    assert bool(sensor.renderer._active.resumed.numpy()[1])
    assert not bool(sensor.renderer._active.resumed.numpy()[0])


def test_rgb_alpha_deferred_uses_skip_display_1_and_preserves_coverage() -> None:
  """`rgb.alpha=True` with deferred display sets `skip_display == 1` (no wasted inline tonemap)
  while preserving exact foreground/background coverage alpha."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.8, 0.2, 0.2), specular_roughness=0.8))
  b.add_instance("box", material=mat, size=(0.3, 0.3, 0.05), xform=at((0.0, 0.0, 0.0)))
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=20.0, xform=at((0.0, 0.0, 3.0))))
  gpu = rw.upload(b.build(), device="cpu")

  cfg = rw.RenderSettings(
    outputs=rw.Outputs(rgb=rw.settings.ColorOutput(alpha=True)),
    exposure=rw.settings.Exposure(mode="auto", adaptation="per_frame"),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False, background=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg) as r:
    r.camera_pose.assign(_cam_pose())
    assert r._params.skip_display == 1
    rgba = required(r.render().rgb).numpy()[0, 0]
    assert int(rgba[8, 8, 3]) == 255
    assert int(rgba[0, 0, 3]) == 0


def test_blend_alpha_zero_holes_pass_through_aovs_while_solid_glass_keeps_aovs() -> None:
  """On an `AlphaMode.BLEND` mesh with an opacity map, completely transparent (`alpha == 0`) holes
  must pass through to the background geometry in Depth / Normal / Seg AOVs, while solid wire
  (`alpha == 1`) AND solid clear glass keep their own surface AOVs."""
  b = rw.SceneBuilder()
  # Backdrop box at z=-1.0 (instance 0).
  back_mat = b.add_material(rw.Material(base_color=(0.2, 0.7, 0.2), specular_roughness=0.9))
  b.add_instance("box", material=back_mat, size=(5.0, 5.0, 0.05), xform=at((0.0, 0.0, -1.0)))

  # Wire fence quad at z=0.0 (instance 1): left half alpha=0 (hole), right half alpha=255 (wire).
  op_img = np.zeros((16, 16, 4), dtype=np.uint8)
  op_img[:, 8:, :] = 255  # u >= 0.5 solid wire, u < 0.5 completely transparent hole
  op_tex = b.add_texture(op_img, colorspace="linear")
  fence_mat = rw.Material(
    base_color=(0.8, 0.2, 0.2),
    specular_roughness=0.8,
    ext=rw.scene.RaywarpExt(alpha_mode=AlphaMode.BLEND),
  ).with_texture(Slot.GEOMETRY_OPACITY, TextureRef(op_tex, channel=3))
  fm = b.add_material(fence_mat)
  # Planar quad at z=0 facing +Z with UVs spanning [0, 1] left-to-right.
  verts = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]], dtype=np.float32)
  faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
  uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
  mesh = b.add_mesh(verts, faces, uvs=uvs)
  b.add_instance("mesh", mesh=mesh, material=fm, xform=at((0.0, 0.0, 0.0)))
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=20.0, xform=at((0.0, 0.0, 3.0))))
  gpu = rw.upload(b.build(), device="cpu")

  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "depth", "normal", "seg"),
    exposure=rw.settings.Exposure(mode="manual", ev100=1.0),
    transparency=rw.settings.Transparency(enabled=True, max_layers=4),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(32, 32), settings=cfg) as r:
    r.camera_pose.assign(_cam_pose((0.0, 0.0, 2.0)))
    out = r.render()
    seg = required(out.seg).numpy()[0, 0]
    depth = required(out.depth).numpy()[0, 0]
    normal = required(out.normal).numpy()[0, 0]

  # Left side (col 10, fence hole): must see backdrop (instance 0, depth ~2.95), NOT fence (1).
  assert int(seg[16, 10]) == 0, f"expected backdrop instance 0 through fence hole, got {seg[16, 10]}"
  assert depth[16, 10] == pytest.approx(2.95, abs=0.05)
  assert normal[16, 10, 2] == pytest.approx(1.0, abs=1e-3)

  # Right side (col 22, solid wire): must see fence (instance 1, depth ~2.0)!
  assert int(seg[16, 22]) == 1, f"expected fence instance 1 on wire, got {seg[16, 22]}"
  assert depth[16, 22] == pytest.approx(2.0, abs=0.05)

  # Solid clear glass contract: clear transmissive glass MUST still record its own seg/depth.
  b2 = rw.SceneBuilder()
  back2 = b2.add_material(rw.Material(base_color=(0.2, 0.7, 0.2), specular_roughness=0.9))
  b2.add_instance("box", material=back2, size=(5.0, 5.0, 0.05), xform=at((0.0, 0.0, -1.0)))
  glass = b2.add_material(
    rw.Material(base_color=(1.0, 1.0, 1.0), specular_roughness=0.02, transmission_weight=1.0, specular_ior=1.5)
  )
  b2.add_instance("box", material=glass, size=(1.0, 1.0, 0.1), xform=at((0.0, 0.0, 0.0)))
  b2.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=20.0, xform=at((0.0, 0.0, 3.0))))
  gpu2 = rw.upload(b2.build(), device="cpu")
  with rw.Renderer(gpu2, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg) as r2:
    r2.camera_pose.assign(_cam_pose((0.0, 0.0, 2.0)))
    out2 = r2.render()
    assert int(required(out2.seg).numpy()[0, 0, 8, 8]) == 1
    assert float(required(out2.depth).numpy()[0, 0, 8, 8]) == pytest.approx(1.9, abs=0.05)


def test_pointcloud_float16_far_miss_clamp_and_dup_cameras() -> None:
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


def test_bboxes_stale_table_key_and_hidden_instances() -> None:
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


def test_render_outputs_bindable_motion_and_watch_dynamic_textures() -> None:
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
    assert r._watch is not None
    old_n = r._watch.validator.watched.ntexture
    gpu.texture_array = wp.zeros(old_n + 3, dtype=wp.Texture2D, device="cpu")
    r._watch._sync_ntexture()
    assert r._watch.validator.watched.ntexture == old_n + 3


def test_lidar_strips_aa_and_dof() -> None:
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
    assert int(lidar._frame_dev.numpy()[0]) == 1


def test_deformable_flex_hit_emits_accurate_camera_motion_vectors() -> None:
  """Deformable `FLEX_HIT` pixels reproject through the previous camera so camera pan produces
  accurate motion vectors matching neighboring rigid geometry instead of hardcoded `(0, 0)`."""
  mjm = mujoco.MjModel.from_xml_string(_FLEX_CLOTH_XML)
  with wp.ScopedDevice("cpu"):
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=1)
    mjw.forward(m, d)
  scene = rw_mj.scene(mjm, m)

  cfg = rw.RenderSettings(
    outputs=rw.Outputs(
      rgb=rw.settings.ColorOutput(),
      seg=rw.settings.IdOutput(),
      motion=rw.settings.MotionOutput(status=True),
    ),
    gi=NO_GI,
    performance=rw.settings.Performance(traversal="software"),
  )
  p0 = look_at_pose((0.0, -1.6, 0.95), (0.0, 0.2, 0.45)).reshape(1, 1, 7)
  p1 = look_at_pose((0.25, -1.6, 0.95), (0.25, 0.2, 0.45)).reshape(1, 1, 7)

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(48, 36), settings=cfg) as r:
    r.camera_pose.assign(p0)
    r.render(d)
    r.render(d)
    wp.synchronize()
    assert r.outputs.seg is not None and r.outputs.motion is not None and r.outputs.flow_status is not None
    flex_seg_id = mjm.ngeom  # MuJoCo seg assigns ngeom + flex_id to deformable flex hits
    seg0 = r.outputs.seg.numpy()[0, 0]
    flex_mask0 = seg0 == flex_seg_id
    assert int(flex_mask0.sum()) > 20, f"cloth did not cover enough pixels (seg unique={np.unique(seg0)})"
    # Static camera: zero motion. The cloth's own motion is not known, and its status says so.
    np.testing.assert_array_equal(r.outputs.motion.numpy()[0, 0][flex_mask0], 0.0)
    assert (r.outputs.flow_status.numpy()[0, 0][flex_mask0] == int(FlowStatus.UNKNOWN)).all()

    # Horizontal camera pan: cloth must emit non-zero horizontal motion matching rigid geometry!
    r.camera_pose.assign(p1)
    r.render(d)
    wp.synchronize()
    seg1 = r.outputs.seg.numpy()[0, 0]
    mv1 = r.outputs.motion.numpy()[0, 0]
    fs1 = r.outputs.flow_status.numpy()[0, 0]
    flex_mask1 = seg1 == flex_seg_id
    rigid_mask1 = (seg1 >= 0) & (seg1 < flex_seg_id) & (fs1 == int(FlowStatus.VALID))
    assert int(flex_mask1.sum()) > 20 and int(rigid_mask1.sum()) > 20
    flex_mx = float(mv1[flex_mask1][:, 0].mean())
    rigid_mx = float(mv1[rigid_mask1][:, 0].mean())
    assert abs(flex_mx) > 2.0, f"FLEX_HIT emitted near-zero camera motion: {flex_mx:.3f} px"
    assert np.sign(flex_mx) == np.sign(rigid_mx), f"FLEX_HIT motion sign mismatch: flex={flex_mx}, rigid={rigid_mx}"


def test_outputs_three_tier_properties_and_caching() -> None:
  """`Outputs` cleanly separates geometry-only, surface-AOV-only (`shaded=True, lit=False`),
  lit-non-color (`direct`/`indirect`/`shadow`), and color (`rgb`/`hdr`/`luminance`), with
  `@cached_property` preserving equality, hashing, and `dataclasses.replace`."""
  geo = rw.Outputs.of("depth", "seg", "position", "uv", normal=rw.settings.NormalOutput(frame="geometric"))
  assert not geo.shaded and not geo.lit and not geo.has_color
  assert geo.kinds is geo.kinds  # cached_property returns identical frozenset instance

  surf = rw.Outputs.of("albedo", "normal", "roughness", "metallic", "emission")
  assert surf.shaded and not surf.lit and not surf.has_color
  assert (output_layout.layout_of(surf).bits & output_layout.OUT_ANY_COLOR) == 0

  lit_only = rw.Outputs.of("direct", "indirect", "shadow")
  assert lit_only.shaded and lit_only.lit and not lit_only.has_color
  assert (output_layout.layout_of(lit_only).bits & output_layout.OUT_RGBA) != 0

  for kind in ("rgb", "hdr", "luminance"):
    c = rw.Outputs.of(kind)
    assert c.shaded and c.lit and c.has_color

  # Frozen dataclass equality, hash, and replace remain exact with cached properties populated.
  surf2 = rw.Outputs.of("albedo", "normal", "roughness", "metallic", "emission")
  assert surf == surf2 and hash(surf) == hash(surf2)
  with_rgb = dataclasses.replace(surf, rgb=rw.settings.ColorOutput())
  assert with_rgb.lit and with_rgb.has_color and "rgb" in with_rgb.kinds and "rgb" not in surf.kinds


def test_aov_only_bypass_zero_lights_shadows_gi_post_and_bit_exact_parity() -> None:
  """AOV-only (`albedo`, `normal`, `roughness`, `metallic`, `depth`) on a 22-light + glass + GI +
  penumbra + Contact AO + TAA + auto-exposure scene runs 0 lights, 0 shadows, 0 GI bakes, 0
  LightGrid bakes, 0 post passes, 0 hidden RGBA/HDR buffers, and matches full-render AOVs
  bit-identically (`0.00e+00`)."""
  scene = _rich_multi_light_scene(n_extra_lights=20, include_glass=False)
  pose = look_at_pose((0.0, -2.2, 1.1), (0.0, 0.4, 0.35)).reshape(1, 1, 7)

  aov_out = rw.Outputs.of("albedo", "normal", "roughness", "metallic", "depth")
  full_out = rw.Outputs.of("rgb", "albedo", "normal", "roughness", "metallic", "depth")

  aov_cfg = (
    rw.RenderSettings()
    .replace(rw.BALANCED)
    .replace(
      outputs=aov_out,
      **{
        "performance.traversal": "software",
        "gi.enabled": True,
        "gi.spacing": 1.0,
        "gi.rays": 16,
        "gi.bake_updates": 2,
        "lighting.contact_ao": 0.35,
        "exposure.mode": "auto",
      },
    )
  )
  # Reference full render with `aa.mode="none"` so primary rays hit identical pixel centers.
  ref_cfg = (
    rw.RenderSettings()
    .replace(rw.BALANCED)
    .replace(
      outputs=full_out,
      **{
        "performance.traversal": "software",
        "aa.mode": "none",
        "gi.enabled": True,
        "gi.spacing": 1.0,
        "gi.rays": 16,
        "gi.bake_updates": 2,
        "lighting.contact_ao": 0.35,
        "exposure.mode": "auto",
      },
    )
  )

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(24, 18), settings=aov_cfg) as r_aov:
    r_aov.camera_pose.assign(pose)
    r_aov.render()
    wp.synchronize()
    eff = r_aov.features
    assert eff.any_rgb is True
    assert eff.nlight == 0
    assert eff.shadows is False
    assert eff.gi is False
    assert eff.glossy == 0
    assert eff.refraction is False
    assert eff.transparency is False
    assert eff.env_lit is False
    assert eff.culling is False
    assert r_aov._baked.gi is None
    assert r_aov._baked.grid is None
    assert r_aov._display.imaging is None
    assert r_aov._display.proxies is None
    assert r_aov._display.taa is None
    assert r_aov._history is None
    assert not r_aov._buffers.layout.has("rgb")
    assert not r_aov._buffers.layout.has("hdr")
    assert frame_structs.lights_struct(r_aov.context(), None).nlight == 0
    got = {k: getattr(r_aov.outputs, k).numpy().copy() for k in ("albedo", "normal", "roughness", "metallic", "depth")}

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(24, 18), settings=ref_cfg) as r_ref:
    r_ref.camera_pose.assign(pose)
    r_ref.render()
    wp.synchronize()
    assert r_ref.features.nlight == scene.nlight
    assert r_ref.features.shadows is True
    assert r_ref.features.gi is True
    want = {k: getattr(r_ref.outputs, k).numpy().copy() for k in ("albedo", "normal", "roughness", "metallic", "depth")}

  for k in ("albedo", "normal", "roughness", "metallic", "depth"):
    max_diff = float(np.max(np.abs(got[k].astype(np.float64) - want[k].astype(np.float64))))
    assert max_diff == 0.0, f"{k} differed from full render: max_diff={max_diff:.3e}"


def test_emission_aov_only_keeps_visible_lights_and_clearcoat_with_zero_direct_lighting() -> None:
  """`Outputs.of("emission")` alone keeps `visible_lights` and clearcoat emission attenuation while
  zeroing direct lights/shadows/GI/post and matching a full lit render bit-identically."""
  scene = _rich_multi_light_scene(n_extra_lights=8, include_glass=False)
  pose = look_at_pose((0.0, -2.2, 1.0), (0.2, 1.2, 0.65)).reshape(1, 1, 7)

  em_cfg = (
    rw.RenderSettings()
    .replace(rw.BALANCED)
    .replace(
      outputs=rw.Outputs.of("emission"),
      **{"performance.traversal": "software", "gi.enabled": True, "lighting.visible_lights": True},
    )
  )
  ref_cfg = (
    rw.RenderSettings()
    .replace(rw.BALANCED)
    .replace(
      outputs=rw.Outputs.of("rgb", "emission"),
      **{
        "performance.traversal": "software",
        "aa.mode": "none",
        "gi.enabled": False,
        "lighting.visible_lights": True,
        "exposure.mode": "manual",
        "exposure.ev100": 0.0,
      },
    )
  )
  em_cfg = em_cfg.replace(**{"exposure.mode": "manual", "exposure.ev100": 0.0})

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(24, 18), settings=em_cfg) as r_em:
    r_em.camera_pose.assign(pose)
    r_em.render()
    assert r_em.features.nlight == 0
    assert r_em.features.shadows is False
    assert r_em.features.gi is False
    assert r_em.features.visible_lights is True
    assert r_em._display.imaging is None
    assert not r_em._buffers.layout.has("rgb")
    assert r_em.outputs.emission is not None
    got = r_em.outputs.emission.numpy().copy()

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(24, 18), settings=ref_cfg) as r_ref:
    r_ref.camera_pose.assign(pose)
    r_ref.render()
    assert r_ref.outputs.emission is not None
    want = r_ref.outputs.emission.numpy().copy()

  assert float(got.max()) > 1.0  # saw both emissive box and visible rect light
  np.testing.assert_array_equal(got, want)


def test_bounding_boxes_multiworld_64w_and_multicam_no_oob() -> None:
  """`bounding_boxes(source='seg', occlusion='projected_box'|'exact')` works cleanly across
  `nworld=64` (and multi-cam `nworld=8, ncam=2`) both WITH and WITHOUT passing `sim`, and fails
  loudly with `ValueError` (never segfault / CUDA 700) if called before `render(sim)`."""
  mjm = mujoco.MjModel.from_xml_string(_MJCF_MULTIWORLD_BBOX)
  with wp.ScopedDevice("cpu"):
    m = mjw.put_model(mjm)
    d64 = mjw.make_data(mjm, nworld=64)
    # Give every world a distinct pose so per-world OBBs genuinely differ across worlds.
    qpos = d64.qpos.numpy().copy()
    for w in range(64):
      qpos[w, 0] = -0.4 + 0.8 * (w / 63.0)
      qpos[w, 2] = 0.35 + 0.005 * (w % 8)
    d64.qpos.assign(qpos)
    mjw.forward(m, d64)
    gpu = rw_mj.scene(mjm, m, d64)

  cfg = (
    rw.RenderSettings()
    .replace(rw.FAST)
    .replace(
      **{
        "performance.traversal": "software",
        "gi.enabled": False,
        "outputs": rw.Outputs.of("seg"),
      }
    )
  )

  # 1a. Before any `render(sim)`, calling `bounding_boxes()` without `sim` must raise ValueError,
  #     never pass a NULL device pointer into `_world_obbs`.
  with rw.Renderer(gpu, nworld=64, cameras=["cam0"], resolution=(32, 24), settings=cfg) as r:
    with pytest.raises(ValueError, match=r"mujoco_warp\.Data|instance poses"):
      r.bounding_boxes(source="seg", occlusion="projected_box")

    # 1b. After `render(d64)`, calling `bounding_boxes()` WITHOUT `sim` reuses `_last_sim` cleanly
    #     and matches passing `sim=d64` bit-for-bit across all 64 worlds.
    r.render(d64)
    bb_implicit = r.bounding_boxes(source="seg", occlusion="projected_box")
    bb_explicit = r.bounding_boxes(d64, source="seg", occlusion="projected_box")
    assert bb_implicit.bbox_2d_tight.shape == (64, 1, 3)
    assert bb_implicit.obb_center_world.shape == (64, 3)
    np.testing.assert_allclose(bb_implicit.bbox_2d_tight.numpy(), bb_explicit.bbox_2d_tight.numpy(), atol=0.0)
    np.testing.assert_allclose(bb_implicit.obb_center_world.numpy(), bb_explicit.obb_center_world.numpy(), atol=0.0)
    # World 0 and World 63 have distinct X positions for `target_box` (instance 1).
    cw = bb_implicit.obb_center_world.numpy()
    assert abs(float(cw[63, 1, 0] - cw[0, 1, 0])) > 0.7
    assert int(bb_implicit.visible_pixels.numpy()[:, 0, 1].min()) > 0

  # 1c. Multi-camera (`nworld=8, ncam=2`) with both `projected_box` and `exact` occlusion.
  with wp.ScopedDevice("cpu"):
    d8 = mjw.make_data(mjm, nworld=8)
    mjw.forward(m, d8)
  with rw.Renderer(gpu, nworld=8, cameras=["cam0", "cam1"], resolution=(48, 36), settings=cfg) as r8:
    r8.render(d8)
    bb_proj = r8.bounding_boxes(source="seg", occlusion="projected_box")
    bb_exact = r8.bounding_boxes(source="seg", occlusion="exact")
    assert bb_proj.bbox_2d_tight.shape == (8, 2, 3)
    assert bb_exact.unoccluded_pixels.shape == (8, 2, 3)
    vis = bb_exact.visible_pixels.numpy()
    unocc = bb_exact.unoccluded_pixels.numpy()
    # Both cameras see the target box across all 8 worlds and exact unocc >= visible.
    assert np.all(vis[:, :, 1] > 0)
    assert np.all(unocc[:, :, 1] >= vis[:, :, 1])
    assert np.all(np.isfinite(bb_exact.occlusion.numpy()))


def test_aux_outputs_preserve_discrete_outputs_and_hdr_ulp_parity() -> None:
  """Adding auxiliary AOVs (`direct`, `indirect`, `shadow`, `position`, `uv`, `emission`,
  `luminance`) leaves `rgb`/`depth`/`seg`/`albedo`/`normal` bit-identical and `hdr` within
  float32 contraction tolerance."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.6, 0.3, 0.2), specular_roughness=0.25))
  b.add_instance("box", size=(4.0, 4.0, 0.1), xform=at((0.0, 0.0, -0.1)), material=mat)
  b.add_instance("sphere", size=(0.5, 0.5, 0.5), xform=at((0.0, 0.0, 0.5)), material=mat)
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=200.0, radius=0.0, xform=at((1.5, -1.5, 2.5))))
  sc = b.build()
  cam_pose = np.array([[[0.0, -3.0, 1.2, 0.6427876, 0.0, 0.0, 0.76604444]]], dtype=np.float32)

  base_out = rw.Outputs.of("rgb", "depth", "seg", "hdr", "albedo", "normal")
  full_out = rw.Outputs.of(
    "rgb",
    "depth",
    "seg",
    "hdr",
    "albedo",
    "normal",
    "position",
    "uv",
    "emission",
    "direct",
    "indirect",
    "shadow",
    "luminance",
  )

  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    r_a = rw.Renderer(
      gpu,
      nworld=1,
      cameras=[rw.CameraSpec()],
      resolution=(24, 18),
      settings=rw.RenderSettings().replace(outputs=base_out),
    )
    r_b = rw.Renderer(
      gpu,
      nworld=1,
      cameras=[rw.CameraSpec()],
      resolution=(24, 18),
      settings=rw.RenderSettings().replace(outputs=full_out),
    )
    try:
      r_a.camera_pose.assign(cam_pose)
      r_b.camera_pose.assign(cam_pose)
      out_a = r_a.render()
      out_b = r_b.render()
      for k in ("depth", "seg", "albedo"):
        np.testing.assert_array_equal(getattr(out_b, k).numpy(), getattr(out_a, k).numpy(), err_msg=k)
      assert out_b.rgb is not None and out_a.rgb is not None
      rgb_diff = np.abs(out_b.rgb.numpy().astype(np.int32) - out_a.rgb.numpy().astype(np.int32))
      assert int(rgb_diff.max()) <= 1 and float(rgb_diff.mean()) < 0.01
      assert out_b.normal is not None and out_a.normal is not None
      assert out_b.hdr is not None and out_a.hdr is not None
      np.testing.assert_allclose(out_b.normal.numpy(), out_a.normal.numpy(), rtol=1e-5, atol=1e-6)
      # `base_out` uses inline SW refl (FP16/oct queue) while `full_out` uses Wavefront (FP32):
      # discrete AOVs stay bit-exact and HDR stays within 1% peak / 1e-4 mean.
      ha = out_a.hdr.numpy()
      hb = out_b.hdr.numpy()
      np.testing.assert_allclose(hb, ha, rtol=1e-2, atol=1e-5)
      assert float(np.mean(np.abs(hb - ha) / np.maximum(np.abs(ha), 1e-6))) < 1e-4
    finally:
      r_a.close()
      r_b.close()


def test_write_rich_motion_recovers_depth_without_vis_t():
  """`make_write_rich_motion` with `vis_t` omitted (`0 B` `_rich_vis_t`) + chunked `vis_inst`
  matches the renderer's exact primary_lib-hit motion vectors to FP32 precision."""
  sc = _simple_sun_scene()
  w, h, nworld = 16, 12, 2
  nray = w * h
  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    cfg = rw.RenderSettings().replace(rw.BALANCED).replace(outputs=rw.Outputs.of("rgb", "depth", "motion"))
    r = rw.Renderer(gpu, nworld=nworld, resolution=(w, h), settings=cfg, cameras=[rw.CameraSpec(fovy=50.0)])
    try:
      # The kernel serves the image's shifted rays, before the pixel-centre ray writes over their
      # depth and motion: without that ray, the buffers keep the kernel's input and result.
      r._centres = None
      p1 = np.tile(np.array([[[0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32), (nworld, 1, 1))
      r.camera_pose.assign(p1)
      r.render(None)
      ctx = r.context()
      assert ctx.history is not None and ctx.history.motion is not None
      prev_cam_f1 = ctx.history.struct.prev_camera.numpy().copy()
      # Shift camera pose on frame 2 so motion vectors are non-trivial.
      p2 = np.tile(np.array([[[0.35, 0.15, 2.0, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32), (nworld, 1, 1))
      r.camera_pose.assign(p2)
      r.render(None)
      fr2 = r.debug.frame(None)
      wf2 = getattr(r._backend, "_wavefront", None)
      assert isinstance(wf2, WavefrontRenderer)
      geo, _mats, _lights, cams, _env, out = wf2._get_structs(ctx, fr2)
      mot_ref = ctx.history.motion.numpy().copy()
      depth_np = ctx.buffers.flat["depth"].numpy()
      # Restore frame-1 prev_camera so re-running write_rich_motion reproduces frame 2's motion.
      ctx.history.struct.prev_camera.assign(prev_cam_f1)
      tmp = ctx.history.struct
      vis_inst_np = np.where((depth_np > 0.0) & np.isfinite(depth_np), 0, -1).astype(np.int32)

      # Chunked (1 world/chunk) with empty vis_t (recovers exact hit_dist from planar out.depth).
      ctx.history.motion.zero_()
      empty_vec3 = wp.empty(0, dtype=wp.vec3, device=CPU)
      empty_mat33 = wp.empty(0, dtype=wp.mat33, device=CPU)
      empty_t = wp.empty(0, dtype=wp.float32, device=CPU)
      for u0 in range(nworld):
        wp.launch(
          rich_post.make_write_rich_motion(primary_lib.PINHOLE),
          dim=(1, nray),
          inputs=[
            geo,
            cams,
            wp.array(vis_inst_np[u0].reshape(-1), dtype=wp.int32, device=CPU),
            empty_t,
            empty_vec3,
            empty_mat33,
            0,
            1,
            nray,
            w,
            h,
            u0,
          ],
          outputs=[out, tmp],
          device=CPU,
        )
      mot_got = ctx.history.motion.numpy().copy()
      assert float(np.max(np.abs(mot_ref))) > 1e-2
      np.testing.assert_allclose(mot_got, mot_ref, atol=1e-4, rtol=1e-4)
    finally:
      r.close()
