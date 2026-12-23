"""W9 R2-A7 regression tests:
`equirect_360` (`CameraSpec(rays=...)` / `BUNDLE`) Contact AO projection & 360-degree parity.
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp

import raywarp as rw
from raywarp.core.shade.reflections import fade as refl_fade
from raywarp.scene.model.xform import quat_from_matrix

NO_GI = rw.settings.GI(enabled=False)


def _look_at(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  e = np.asarray(eye, np.float64)
  t = np.asarray(target, np.float64)
  fwd = t - e
  fwd = fwd / math.sqrt(float(np.sum(fwd * fwd)))
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
  right = right / math.sqrt(float(np.sum(right * right)))
  up = np.cross(right, fwd)
  q = quat_from_matrix(np.column_stack([right, up, -fwd]))
  return np.array([e[0], e[1], e[2], q[0], q[1], q[2], q[3]], dtype=np.float32)


def _make_equirect_rays(width: int, height: int) -> np.ndarray:
  """360x180 equirectangular camera-frame rays (`u=0.5 -> -z`, `u=0.75 -> +x`, `u=0/1 -> +z`)."""
  u = (np.arange(width).astype(np.float32) + 0.5) / float(width)
  v = (np.arange(height).astype(np.float32) + 0.5) / float(height)
  uu, vv = np.meshgrid(u, v)
  yaw = (uu - 0.5) * (2.0 * np.pi)
  pitch = (0.5 - vv) * np.pi
  cp = np.cos(pitch)
  rays = np.zeros((height, width, 2, 3), dtype=np.float32)
  rays[..., 1, 0] = np.sin(yaw) * cp
  rays[..., 1, 1] = np.sin(pitch)
  rays[..., 1, 2] = -np.cos(yaw) * cp
  return rays


# ---------------------------------------------------------------------------
# equirect_360 (`CameraSpec(rays=...)` / BUNDLE) Contact AO parity
# ---------------------------------------------------------------------------


def test_equirect_360_bundle_camera_contact_ao_accurate_all_around() -> None:
  """`CameraSpec(rays=...)` sets `proxies.is_bundle == 1` (bypassing `fast_pinhole`), leaves
  dynamic box faces unoccluded (no phantom pinhole shadow), and produces accurate Contact AO at
  0 deg, +/-95 deg off-axis, and 180 deg rear in both full-res and half-res TAA modes."""
  r_cam = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
  q = quat_from_matrix(r_cam)
  pose = np.array([[[0.0, 0.0, 0.5, q[0], q[1], q[2], q[3]]]], dtype=np.float32)

  b = rw.SceneBuilder()
  floor_m = b.add_material(rw.Material(base_color=(0.65, 0.65, 0.65), specular_weight=0.0, specular_roughness=1.0))
  box_m = b.add_material(rw.Material(base_color=(0.8, 0.2, 0.2), specular_weight=0.0, specular_roughness=1.0))
  b.add_instance("box", size=(6.0, 6.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=floor_m)
  ang = float(np.radians(95.0))
  b.add_instance("box", size=(0.18, 0.18, 0.18), xform=np.c_[np.eye(3), [0.0, 1.2, 0.18]], material=box_m, path="box_front")
  b.add_instance(
    "box",
    size=(0.18, 0.18, 0.18),
    xform=np.c_[np.eye(3), [1.2 * np.sin(ang), 1.2 * np.cos(ang), 0.18]],
    material=box_m,
    path="box_right95",
  )
  b.add_instance(
    "box",
    size=(0.18, 0.18, 0.18),
    xform=np.c_[np.eye(3), [-1.2 * np.sin(ang), 1.2 * np.cos(ang), 0.18]],
    material=box_m,
    path="box_left95",
  )
  b.add_instance("box", size=(0.18, 0.18, 0.18), xform=np.c_[np.eye(3), [0.0, -1.2, 0.18]], material=box_m, path="box_rear")
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.5))
  scene = rw.upload(b.build(), device="cpu")

  width, height = 128, 64
  cam = rw.CameraSpec(rays=_make_equirect_rays(width, height))
  dyn_names = ["box_front", "box_right95", "box_left95", "box_rear"]

  def _run(ao: float, taa: bool) -> tuple[np.ndarray, np.ndarray, int]:
    cfg = rw.RenderSettings(
      outputs=rw.Outputs.of("rgb", "seg"),
      gi=NO_GI,
      aa=rw.settings.AntiAliasing(spp=1, mode="taa" if taa else "none"),
      lighting=rw.settings.Lights(camera_light=False, contact_ao=ao),
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      performance=rw.settings.Performance(traversal="software"),
    )
    with rw.Renderer(
      scene,
      nworld=1,
      cameras=[cam],
      resolution=(width, height),
      settings=cfg,
      per_world=rw.PerWorld(pose=dyn_names),
    ) as r:
      r.camera_pose.assign(pose)
      r.render()
      wp.synchronize()
      assert r.outputs.rgb is not None and r.outputs.seg is not None
      is_bundle = r._display.proxies.proxies.is_bundle if r._display.proxies is not None else 0  # noqa: SLF001
      return r.outputs.rgb.numpy()[0, 0, ..., :3].astype(np.float32), r.outputs.seg.numpy()[0, 0].copy(), is_bundle

  u = (np.arange(width) + 0.5) / float(width)
  yaw_deg = (u - 0.5) * 360.0
  front_cols = np.abs(yaw_deg) < 30.0
  side_cols = (np.abs(yaw_deg) > 75.0) & (np.abs(yaw_deg) < 115.0)
  rear_cols = np.abs(yaw_deg) > 155.0

  for taa in (False, True):
    off, seg, _ = _run(0.0, taa)
    on, _, is_bundle = _run(1.0, taa)
    assert is_bundle == 1, f"Bundle camera must set proxies.is_bundle=1 (taa={taa})"
    diff = off - on
    box_mask = seg >= 1
    floor_mask = seg == 0
    if not taa:
      # Full-res Contact AO must never paint phantom pinhole shadow onto dynamic box faces.
      np.testing.assert_array_equal(on[box_mask], off[box_mask])
    front_dark = float(diff[:, front_cols][floor_mask[:, front_cols]].max())
    side_dark = float(diff[:, side_cols][floor_mask[:, side_cols]].max())
    rear_dark = float(diff[:, rear_cols][floor_mask[:, rear_cols]].max())
    assert front_dark >= 10.0, f"Front Contact AO missing (taa={taa}): {front_dark}"
    assert side_dark >= 10.0, f"+/-95 deg Contact AO missing (taa={taa}): {side_dark}"
    assert rear_dark >= 10.0, f"Rear 180 deg Contact AO missing (taa={taa}): {rear_dark}"

  # Sanity check: regular pinhole camera keeps `is_bundle == 0`.
  cfg_pin = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb"),
    gi=NO_GI,
    lighting=rw.settings.Lights(camera_light=False, contact_ao=1.0),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(
    scene,
    nworld=1,
    cameras=[rw.CameraSpec(fovy=60.0)],
    resolution=(32, 32),
    settings=cfg_pin,
    per_world=rw.PerWorld(pose=["box_front"]),
  ) as r_pin:
    r_pin.camera_pose.assign(pose)
    r_pin.render()
    wp.synchronize()
    assert r_pin._display.proxies is not None and r_pin._display.proxies.proxies.is_bundle == 0  # noqa: SLF001


# ---------------------------------------------------------------------------
# 3. Reflection post-fade early weight-cutoff gate at r=0.49
# ---------------------------------------------------------------------------


@wp.kernel
def _eval_post_fade_cull(
  roughs: wp.array[float],
  spec_lums: wp.array[float],
  max_r: float,
  fade_r: float,
  min_w: float,
  raw_out: wp.array[float],
  culled_out: wp.array[float],
) -> None:
  i = wp.tid()
  r = roughs[i]
  span = max_r - fade_r
  lin = wp.clamp((max_r - r) / span, 0.0, 1.0)
  w = refl_fade.smooth_reflection_weight(lin, r, max_r, fade_r, 1.0)
  raw_out[i] = w
  culled_out[i] = refl_fade.cull_low_weight(w, spec_lums[i], min_w)
