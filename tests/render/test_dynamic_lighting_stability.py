"""Moving and switched lights: the probes follow at once, and TAA leaves no trail."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp
from conftest import required
from fixtures.poses import add_box, look_at_pose, rgb8

import raywarp as rw
from raywarp.core.shade.gi import kernels as gi_kernels
from raywarp.scene.model.lights import EnvironmentLight, Light


@wp.kernel
def _blend(before: wp.vec4, after: wp.vec3, new_sky: float, hysteresis: float, out: wp.array[wp.vec4]):
  out[0] = gi_kernels._adaptive_ddgi_blend(before, after, new_sky, hysteresis)


@pytest.mark.parametrize(
  ("old", "new", "hysteresis", "kept"),
  [
    (0.5, 0.54, 0.93, 0.93),  # a small change
    (0.01, 1.0, 0.93, 0.35),  # switched on
    (1.0, 0.0, 0.93, 0.35),  # switched off
    (1.0e-5, 1.0e-4, 0.93, 0.35),  # a dim light, 10 times brighter
    (1.0e-5, 2.0e-5, 0.93, 0.93 + (0.35 - 0.93) * (0.125**2 * (3.0 - 2.0 * 0.125))),  # in between
    (0.01, 1.0, 0.25, 0.25),  # a lower hysteresis is not raised
  ],
)
def test_probes_follow_a_switched_light_faster_than_a_small_change(
  old: float, new: float, hysteresis: float, kept: float
) -> None:
  """The share of the old light a probe keeps falls with the relative change; the sky's does not."""
  out = wp.zeros(1, dtype=wp.vec4, device="cpu")
  wp.launch(_blend, dim=1, inputs=[wp.vec4(old, old, old, 0.8), wp.vec3(new), 0.2, hysteresis, out], device="cpu")
  got = out.numpy()[0]
  np.testing.assert_allclose(got[:3], new * (1.0 - kept) + old * kept, rtol=1e-4, atol=1e-12)
  np.testing.assert_allclose(got[3], 0.2 * 0.02 + 0.8 * 0.98, atol=1e-5)


@pytest.mark.slow  # 30 frames of a sun sweep + Off->On switch on CPU (~14 s)
def test_sun_sweep_and_switch_of_one_world() -> None:
  """A smooth sun sweep makes no extra bake; a light switched off and on lights the room again at
  once."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.75, 0.75, 0.75), specular_roughness=0.9, specular_weight=0.1))
  add_box(b, (-1.6, -1.6, -0.1), (1.6, 1.6, 0.0), wall)
  add_box(b, (-1.6, -1.6, 2.2), (1.6, 1.6, 2.3), wall)
  add_box(b, (-1.6, 1.5, 0.0), (1.6, 1.6, 2.2), wall)
  add_box(b, (-1.6, -1.6, 0.0), (1.6, -1.5, 2.2), wall)
  add_box(b, (-1.6, -1.5, 0.0), (-1.5, 1.5, 2.2), wall)
  # Window in +X wall
  add_box(b, (1.5, -1.5, 0.0), (1.6, -0.5, 2.2), wall)
  add_box(b, (1.5, 0.5, 0.0), (1.6, 1.5, 2.2), wall)
  add_box(b, (1.5, -0.5, 0.0), (1.6, 0.5, 0.6), wall)
  add_box(b, (1.5, -0.5, 1.7), (1.6, 0.5, 2.2), wall)
  b.add_light(Light.sun((-0.8, 0.1, -0.55), illuminance=50000.0, color=(1.0, 0.96, 0.90), angle=0.53))
  b.add_environment(EnvironmentLight(intensity=800.0, color=(0.6, 0.75, 1.0)))

  scene = rw.upload(b.build())
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    gi=rw.settings.GI(enabled=True, spacing=0.5, max_probes=128, rays=64, bake_updates=4),
    exposure=rw.settings.Exposure(mode="manual", ev100=11.0),
    aa=rw.settings.AntiAliasing(spp=1, mode="none"),
  )
  pw = rw.PerWorld(light=("dir", "active"))
  r = rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(32, 24), settings=settings, per_world=pw)

  def mean_after(frames: int) -> float:
    for _ in range(frames):
      r.render()
    hdr = required(r.outputs.hdr).numpy()
    assert np.isfinite(hdr).all()
    return float(hdr.mean())

  with r:
    r.camera_pose.assign(look_at_pose((-1.2, -1.2, 1.1), (0.2, 0.6, 0.9)).reshape(1, 1, 7))
    r.render()
    bakes = len(r.debug.gi_rebakes().bakes)
    for azimuth in np.radians(np.linspace(-10.0, 10.0, 12)):
      toward = [-math.cos(0.6) * math.cos(azimuth), math.cos(0.6) * math.sin(azimuth), -math.sin(0.6)]
      r.per_world["light.dir"].assign(np.array([[toward]], np.float32))
      mean_after(1)
    assert len(r.debug.gi_rebakes().bakes) == bakes
    r.per_world["light.active"].assign(np.array([[False]]))
    off = mean_after(4)
    r.per_world["light.active"].assign(np.array([[True]]))
    third, fourth, steady = mean_after(3), mean_after(1), mean_after(10)
  assert steady > off * 1.5
  assert third - off >= 0.80 * (steady - off)
  assert fourth - off >= 0.85 * (steady - off)


def test_taa_moving_shadow_has_no_trailing_ghost() -> None:
  """When a sharp shadow sweeps rapidly across a static floor (`mv == 0`), TAA rejects stale
  lighting history so moving shadows neither vanish nor leave dark multi-frame ghost trails."""
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(0.75, 0.75, 0.75), specular_roughness=0.85))
  bar = b.add_material(rw.Material(base_color=(0.15, 0.15, 0.15), specular_roughness=0.8))
  add_box(b, (-3.0, -3.0, -0.1), (3.0, 3.0, 0.0), floor)
  # Overhead narrow blocker bar casting a crisp moving shadow band across the static floor.
  add_box(b, (-0.08, -2.5, 1.2), (0.08, 2.5, 1.35), bar)
  b.add_light(Light.sun((-0.3, 0.0, -0.95), illuminance=50000.0, color=(1.0, 1.0, 1.0), angle=0.53))
  b.add_environment(EnvironmentLight(intensity=400.0, color=(0.5, 0.6, 0.8)))

  scene = rw.upload(b.build())
  pose = look_at_pose((0.0, -2.2, 2.0), (0.0, 0.0, 0.0)).reshape(1, 1, 7)
  base_cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb"),
    gi=rw.settings.GI(enabled=False),
    exposure=rw.settings.Exposure(mode="manual", ev100=12.5),
  )

  def _run(mode: str) -> np.ndarray:
    s = base_cfg.replace({"aa.mode": mode, "aa.spp": 1})
    pw = rw.PerWorld(light=("dir",))
    with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(64, 48), settings=s, per_world=pw) as r:
      r.camera_pose.assign(pose)
      for t in range(10):
        # Fast sun sweep so shadow band moves ~3 px/frame across the static floor.
        ang = math.radians(-24.0 + 5.0 * t)
        d = np.array([math.sin(ang), 0.0, -math.cos(ang)], np.float32)
        r.per_world["light.dir"].assign(d.reshape(1, 1, 3))
        r.render()
        wp.synchronize()
      return rgb8(r.outputs.rgb)[0, 0, 14:34, 8:56]

  ref = _run("none")
  taa = _run("taa")
  # Moving shadow band must closely match the un-ghosted shadow location (MAE < 8 sRGB, whereas
  # legacy 93.75%-history TAA smears/erases the moving shadow with > 20 sRGB error).
  assert float(np.mean(np.abs(taa - ref))) < 8.0
  # The darkest shadow core must remain genuinely dark (not erased by stale sunlit history).
  assert float(np.min(taa)) < float(np.min(ref)) + 30.0
