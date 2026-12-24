"""TAA: quality of a still edge, range, and the reset of one world."""

from __future__ import annotations

from typing import Literal

import numpy as np
import warp as wp
from conftest import NO_GI, required
from fixtures.poses import at, look_at_pose

import raywarp as rw
from raywarp.settings.fields import OutputKind


def _psnr(img: np.ndarray, ref: np.ndarray) -> float:
  """Peak signal-to-noise ratio [dB] for float images in [0, 1]."""
  mse = float(np.mean((img - ref) ** 2))
  if mse <= 1e-12:
    return 100.0
  return float(10.0 * np.log10(1.0 / mse))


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


def _settings(spp: int, mode: Literal["none", "taa"], *outputs: OutputKind) -> rw.RenderSettings:
  return rw.RenderSettings(
    gi=NO_GI,
    outputs=rw.Outputs.of(*outputs),
    exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
    aa=rw.settings.AntiAliasing(spp=spp, mode=mode),
  )


def _frame(host: rw.Scene, pose: np.ndarray, settings: rw.RenderSettings, size: int, frames: int = 1) -> dict[str, np.ndarray]:
  """The outputs after `frames` frames from a camera that stands still."""
  scene, camera = rw.upload(host, device="cpu"), rw.CameraSpec(fovy=45.0)
  with rw.Renderer(scene, nworld=1, cameras=[camera], resolution=(size, size), settings=settings) as r:
    r.camera_pose.assign(pose.reshape(1, 1, 7))
    for _ in range(frames):
      r.render()
    names = [n for n in ("rgb", "hdr", "motion") if getattr(r.outputs, n) is not None]
    return {n: required(getattr(r.outputs, n)).numpy()[0, 0].copy() for n in names}


def test_taa_improves_static_edge_psnr_and_has_zero_static_motion() -> None:
  """On a still slanted edge TAA is 2 dB closer to 4 samples than 1 sample is; the motion is 0."""
  host, pose = _diagonal_edge_scene(), look_at_pose((0.0, -1.8, 1.6), (0.0, 0.0, 0.1))
  taa = _frame(host, pose, _settings(1, "taa", "rgb", "motion"), 48, frames=16)
  ref, single, smooth = (
    out["rgb"][..., :3].astype(np.float32) / 255.0
    for out in (_frame(host, pose, _settings(4, "none", "rgb"), 48), _frame(host, pose, _settings(1, "none", "rgb"), 48), taa)
  )
  assert np.abs(taa["motion"]).max() == 0.0
  assert _psnr(smooth, ref) > _psnr(single, ref) + 2.0


def test_taa_preserves_high_hdr_50000_nit_without_clipping() -> None:
  """TAA keeps 50,000 nits over the frames."""
  b = rw.SceneBuilder()
  glow = {"emission_luminance": 50000.0, "emission_color": (1.0, 0.95, 0.85)}
  wall = b.add_material(rw.Material(base_color=(0.0, 0.0, 0.0), specular_roughness=1.0, **glow))
  b.add_instance("box", size=(6.0, 0.1, 6.0), xform=at((0.0, 2.0, 0.0)), material=wall)
  pose = look_at_pose((0.0, 0.0, 0.0), (0.0, 2.0, 0.0))
  hdr = _frame(b.build(), pose, _settings(1, "taa", "rgb", "hdr"), 24, frames=6)["hdr"][6:18, 6:18]
  np.testing.assert_allclose(hdr, np.broadcast_to([50000.0, 47500.0, 42500.0], hdr.shape), rtol=1e-2)


def test_reset_worlds_restarts_the_history_of_that_world_only() -> None:
  """A world reset and teleported shows no trace of its old view; the other keeps its history."""
  settings = _settings(1, "taa", "rgb", "hdr")
  red_pose = look_at_pose((0.0, 0.0, 1.2), (0.0, 2.0, 1.2))
  green_pose = look_at_pose((0.0, 0.0, 1.2), (0.0, -2.0, 1.2))
  host = _two_wall_scene()
  fresh = _frame(host, green_pose, settings, 32)["hdr"]
  scene, camera = rw.upload(host, device="cpu"), rw.CameraSpec(fovy=45.0)
  with rw.Renderer(scene, nworld=2, cameras=[camera], resolution=(32, 32), settings=settings) as r:
    r.camera_pose.assign(np.stack([red_pose, red_pose])[:, None])
    for _ in range(5):
      r.render()
    r.reset_worlds(wp.array([True, False], dtype=wp.bool, device="cpu"))
    r.camera_pose.assign(np.stack([green_pose, red_pose])[:, None])
    r.render()
    hdr = required(r.outputs.hdr).numpy()[:, 0, 8:24, 8:24]
    lengths = required(r.debug.history_length).numpy()[:, 0].tolist()
  np.testing.assert_allclose(hdr[0], fresh[8:24, 8:24], rtol=1e-4, atol=1e-4)
  assert hdr[0, ..., 1].mean() > 5.0 * hdr[0, ..., 0].mean()
  assert hdr[1, ..., 0].mean() > 5.0 * hdr[1, ..., 1].mean()
  assert lengths == [1, 6]
