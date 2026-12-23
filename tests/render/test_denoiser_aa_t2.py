"""Tier 2 Track 4 tests: per-world RL episode reset and lightweight 1-spp TAA."""

from __future__ import annotations

import numpy as np
import warp as wp
from conftest import NO_GI, required

import raywarp as rw
from raywarp.core.trace.optix.device import params as optix_params


def _psnr(img: np.ndarray, ref: np.ndarray) -> float:
  """Peak signal-to-noise ratio [dB] for float images in [0, 1]."""
  mse = float(np.mean((img - ref) ** 2))
  if mse <= 1e-12:
    return 100.0
  return float(10.0 * np.log10(1.0 / mse))


def _look_at_quat(eye: np.ndarray, target: np.ndarray, up: np.ndarray | None = None) -> np.ndarray:
  """Warp quaternion `(x, y, z, w)` orienting camera `-z` from `eye` toward `target`."""
  up_v = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up is None else np.asarray(up, dtype=np.float64)
  fwd = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
  fwd_norm = float(np.sqrt(np.dot(fwd, fwd)))
  fwd = fwd / fwd_norm
  right = np.cross(fwd, up_v)
  right_norm = float(np.sqrt(np.dot(right, right)))
  if right_norm < 1e-6:
    right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
  else:
    right = right / right_norm
  true_up = np.cross(right, fwd)
  rot = np.column_stack([right, true_up, -fwd]).astype(np.float32)
  q = wp.quat_from_matrix(wp.mat33(*rot.ravel().tolist()))
  return np.array([q[0], q[1], q[2], q[3]], dtype=np.float32)


def _pose(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  """7-float `[px, py, pz, qx, qy, qz, qw]` camera transform."""
  e = np.array(eye, dtype=np.float32)
  q = _look_at_quat(e, np.array(target, dtype=np.float32))
  return np.concatenate([e, q])


def _two_wall_scene() -> rw.Scene:
  """Red wall at +y and green wall at -y under uniform ambient lighting (teleport/reset test)."""
  b = rw.SceneBuilder()
  red = b.add_material(rw.Material(base_color=(0.9, 0.05, 0.05), specular_roughness=0.8))
  green = b.add_material(rw.Material(base_color=(0.05, 0.9, 0.05), specular_roughness=0.8))
  floor = b.add_material(rw.Material(base_color=(0.4, 0.4, 0.4), specular_roughness=0.8))
  b.add_instance("plane", size=(10.0, 10.0, 0.0), material=floor)
  b.add_instance("box", size=(4.0, 0.1, 3.0), xform=np.c_[np.eye(3), [0.0, 2.0, 1.5]], material=red)
  b.add_instance("box", size=(4.0, 0.1, 3.0), xform=np.c_[np.eye(3), [0.0, -2.0, 1.5]], material=green)
  sky = np.full((8, 16, 3), 1.0, dtype=np.float32)
  return b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0))


def _diagonal_edge_scene() -> rw.Scene:
  """High-contrast rotated dark box over a bright floor for static-edge TAA PSNR measurement."""
  b = rw.SceneBuilder()
  bright = b.add_material(rw.Material(base_color=(0.95, 0.95, 0.95), specular_roughness=0.9))
  dark = b.add_material(rw.Material(base_color=(0.04, 0.04, 0.06), specular_roughness=0.9))
  b.add_instance("plane", size=(10.0, 10.0, 0.0), material=bright)
  ang = np.deg2rad(23.0)
  c, s = float(np.cos(ang)), float(np.sin(ang))
  rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
  b.add_instance("box", size=(0.55, 0.35, 0.2), xform=np.c_[rot, [0.0, 0.0, 0.2]], material=dark)
  sky = np.full((8, 16, 3), 1.0, dtype=np.float32)
  return b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0))


def test_optix_launch_params_stay_within_limit() -> None:
  """`ThinLaunchParams` stays well within `THIN_PARAMS_LIMIT` (<= 8192 B)."""
  from raywarp.core.trace.optix.device import thin_programs

  thin_sz = wp.types.type_size_in_bytes(thin_programs.ThinLaunchParams)
  assert thin_sz <= thin_programs.THIN_PARAMS_LIMIT <= optix_params.PARAMS_LIMIT


def test_aa_mode_helpers() -> None:
  """`aa.mode` selects none or TAA via one unified setting."""
  assert rw.settings.AntiAliasing(mode="taa").taa_enabled()
  assert not rw.settings.AntiAliasing().taa_enabled()


def test_taa_improves_static_edge_psnr_and_has_zero_static_motion() -> None:
  """1-spp TAA improves PSNR on a static high-contrast diagonal silhouette vs 1-spp baseline and
  outputs exact zero motion vectors on a static camera."""
  with wp.ScopedDevice("cpu"):
    scene = rw.upload(_diagonal_edge_scene())
    cam = rw.CameraSpec(fovy=45.0)
    pose = _pose((0.0, -1.8, 1.6), (0.0, 0.0, 0.1)).reshape(1, 1, 7)

    base = rw.RenderSettings(
      gi=NO_GI,
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      performance=rw.settings.Performance(traversal="software"),
    )
    ref_settings = base.replace(
      outputs=rw.Outputs.of("rgb"),
      aa=rw.settings.AntiAliasing(spp=4, mode="none"),
    )
    spp1_settings = base.replace(
      outputs=rw.Outputs.of("rgb"),
      aa=rw.settings.AntiAliasing(spp=1, mode="none"),
    )
    taa_settings = base.replace(
      outputs=rw.Outputs.of("rgb", "motion"),
      aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
    )

    with rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(48, 48), settings=ref_settings) as r_ref:
      r_ref.camera_pose.assign(pose)
      r_ref.render()
      ref_rgb = required(r_ref.outputs.rgb).numpy()[0, 0, ..., :3].astype(np.float32) / 255.0

    with rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(48, 48), settings=spp1_settings) as r_1:
      r_1.camera_pose.assign(pose)
      r_1.render()
      spp1_rgb = required(r_1.outputs.rgb).numpy()[0, 0, ..., :3].astype(np.float32) / 255.0

    with rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(48, 48), settings=taa_settings) as r_taa:
      r_taa.camera_pose.assign(pose)
      for _ in range(16):
        r_taa.render()
      taa_rgb = required(r_taa.outputs.rgb).numpy()[0, 0, ..., :3].astype(np.float32) / 255.0
      motion = required(r_taa.outputs.motion).numpy()[0, 0]

    # Exact zero motion on a static camera & static scene despite Halton sub-pixel jitter!
    assert float(np.max(np.abs(motion))) == 0.0, f"expected zero static motion, got max={np.max(np.abs(motion))}"

    psnr_1spp = _psnr(spp1_rgb, ref_rgb)
    psnr_taa = _psnr(taa_rgb, ref_rgb)
    assert psnr_taa > psnr_1spp + 2.0, f"expected TAA PSNR gain > 2 dB: 1-spp={psnr_1spp:.2f} dB, TAA={psnr_taa:.2f} dB"


def test_taa_preserves_high_hdr_50000_nit_without_clipping() -> None:
  """TAA log-luminance compression preserves physical outdoor HDR (>= 50,000 nits) across frames
  without hard-clipping at 10,000 nits or introducing banding."""
  with wp.ScopedDevice("cpu"):
    b = rw.SceneBuilder()
    sun_wall = b.add_material(
      rw.Material(
        base_color=(0.0, 0.0, 0.0), specular_roughness=1.0, emission_luminance=50000.0, emission_color=(1.0, 0.95, 0.85)
      )
    )
    b.add_instance("box", size=(6.0, 0.1, 6.0), xform=np.c_[np.eye(3), [0.0, 2.0, 0.0]], material=sun_wall)
    scene = rw.upload(b.build())
    cam = rw.CameraSpec(fovy=50.0)
    pose = _pose((0.0, 0.0, 0.0), (0.0, 2.0, 0.0)).reshape(1, 1, 7)

    taa_settings = rw.RenderSettings(
      gi=NO_GI,
      outputs=rw.Outputs.of("rgb", "hdr"),
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
      performance=rw.settings.Performance(traversal="software"),
    )
    with rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(24, 24), settings=taa_settings) as r_taa:
      r_taa.camera_pose.assign(pose)
      for _ in range(6):
        r_taa.render()
      hdr = required(r_taa.outputs.hdr).numpy()[0, 0, 6:18, 6:18]

    assert np.isfinite(hdr).all()
    # Must preserve ~50,000 nits faithfully (old Reinhard inverse hard-clipped at ~10,000 nits!).
    np.testing.assert_allclose(hdr[..., 0], 50000.0, rtol=1e-2)
    np.testing.assert_allclose(hdr[..., 1], 47500.0, rtol=1e-2)
    np.testing.assert_allclose(hdr[..., 2], 42500.0, rtol=1e-2)


def test_multiworld_rl_episode_reset_zeroes_only_reset_world() -> None:
  """Resetting world 0 (`reset_worlds([True, False])`) and teleporting world 0 produces zero
  ghosting from its pre-reset view while world 1 retains accumulated history."""
  with wp.ScopedDevice("cpu"):
    scene = rw.upload(_two_wall_scene())
    settings = rw.RenderSettings(
      gi=NO_GI,
      outputs=rw.Outputs.of("rgb", "hdr"),
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      aa=rw.settings.AntiAliasing(mode="taa"),
      performance=rw.settings.Performance(traversal="software"),
    )
    red_pose = _pose((0.0, 0.0, 1.2), (0.0, 2.0, 1.2))
    green_pose = _pose((0.0, 0.0, 1.2), (0.0, -2.0, 1.2))

    # Fresh 1-frame green reference (no prior history at all).
    with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(32, 32), settings=settings) as ref_r:
      ref_r.camera_pose.assign(green_pose.reshape(1, 1, 7))
      ref_r.render()
      fresh_green = required(ref_r.outputs.hdr).numpy()[0, 0].copy()

    # 2-world renderer: both worlds start looking at the red wall for 5 frames.
    with rw.Renderer(scene, nworld=2, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(32, 32), settings=settings) as r:
      poses = np.stack([red_pose, red_pose], axis=0).reshape(2, 1, 7)
      r.camera_pose.assign(poses)
      for _ in range(5):
        r.render()

      # Reset ONLY world 0, teleport world 0 to the green wall; keep world 1 static on red wall.
      r.reset_worlds(wp.array([True, False], dtype=wp.bool))
      assert r._history is not None
      flags = r._history.struct.reset_history.numpy()
      assert int(flags[0]) == 1 and int(flags[1]) == 0

      poses[0, 0] = green_pose
      r.camera_pose.assign(poses)
      r.render()

      # Reset flag cleared after the frame finishes.
      flags_after = r._history.struct.reset_history.numpy()
      assert int(flags_after[0]) == 0 and int(flags_after[1]) == 0

      hdr = required(r.outputs.hdr).numpy()
      w0_center = hdr[0, 0, 8:24, 8:24]
      ref_center = fresh_green[8:24, 8:24]
      # World 0 matches fresh green frame (zero red ghosting!).
      np.testing.assert_allclose(w0_center, ref_center, rtol=1e-4, atol=1e-4)
      assert float(w0_center[..., 1].mean()) > 5.0 * float(w0_center[..., 0].mean())

      # World 1 kept its accumulated history length (>= 6 frames) and remains red!
      w1_center = hdr[1, 0, 8:24, 8:24]
      assert float(w1_center[..., 0].mean()) > 5.0 * float(w1_center[..., 1].mean())
      assert r._display.taa is not None
      cur_slot_w0 = int((r._history.struct.frame.numpy()[0] - 1) % 2)
      cur_slot_w1 = int((r._history.struct.frame.numpy()[1] - 1) % 2)
      frames = r._display.taa.record.numpy().reshape(2, 2, 32, 32) % 32
      assert int(np.median(frames[0, cur_slot_w0, 8:24, 8:24])) == 1
      assert int(np.median(frames[1, cur_slot_w1, 8:24, 8:24])) >= 6
