"""Targeted hardening tests for outputs (`bboxes`, `ground_truth`, `render_outputs`) and sensors
(`lidar`)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.outputs import bboxes as bboxes_lib
from raywarp.core.outputs.render_outputs import Buffers, shadow_light
from raywarp.core.sensors import (
  LidarConfig,
  LidarPattern,
  LidarSensor,
)
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model.material import Material
from raywarp.scene.model.types import Camera, InstanceKind
from raywarp.settings import DepthOutput, Outputs, RenderSettings, Sensor, ShadowOutput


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


# ---------------------------------------------------------------------------
# render_outputs.py (P0 #11, P2 #12)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# ground_truth.py (P0 #10)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# bboxes.py (P0 #4, P0 #5)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# lidar.py (Critic B + P0 #13 + P2 #12)
# ---------------------------------------------------------------------------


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
