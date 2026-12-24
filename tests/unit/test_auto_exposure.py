"""Auto exposure: what it meters, when it locks, and when it meters again."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp
from conftest import NO_GI, required
from fixtures.poses import add_box, at, look_at_pose, make_lens, rgb8

import raywarp as rw
from raywarp._base.records import record_field
from raywarp.core.kernels.abi.structs import WANT_DEPTH, WANT_RGB, Lens
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.post.exposure import auto as auto_lib
from raywarp.core.post.exposure import source as source_lib
from raywarp.settings import ColorOutput, Exposure, FloatOutput, Outputs, RenderSettings


def _cam_pose(pos: tuple[float, float, float] = (0.0, 0.0, 2.0)) -> np.ndarray:
  """Camera at `pos` looking along -Z (identity quaternion [0, 0, 0, 1] in xyzw)."""
  return np.array([[[pos[0], pos[1], pos[2], 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32)


def _colored_card_scene(*, color: tuple[float, float, float] = (0.9, 0.2, 0.1)) -> rw.Scene:
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=color, specular_roughness=0.8))
  b.add_instance("box", material=mat, size=(5.0, 5.0, 0.05), xform=at((0.0, 0.0, 0.0)))
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=20.0, xform=at((0.0, 0.0, 3.0))))
  return b.build()


def _meter_synthetic(hdr_np: np.ndarray, *, settings: rw.settings.Exposure | None = None) -> float:
  """Runs `AutoExposure` on a synthetic `(H, W, 3)` linear HDR image and returns its metered EV."""
  dev = wp.get_device("cpu")
  h, w, _ = hdr_np.shape
  hdr = wp.array(hdr_np.reshape(1, h * w, 3).astype(np.float32), dtype=wp.vec3, device=dev)
  lens = Lens()
  lens.projection = 0
  lens.sensorsize = wp.vec2(0.0, 0.0)
  lens.znear = 0.01
  lens.zfar = 100.0
  lens.exposure = 1.0
  lens.adr = 0
  lens.wants = WANT_RGB
  lens.aperture_radius = 0.0
  lens.focus_distance = 1.0
  lens.rolling_shutter = 0.0

  src = source_lib.Source()
  src.kind = source_lib.HDR
  src.hdr = hdr
  src.hdr16 = wp.zeros((1, 1), dtype=wp.vec3h, device=dev)
  src.exposure = wp.ones(1, dtype=float, device=dev)
  src.lens = wp.array([lens], dtype=Lens, device=dev)
  src.worlds = wp.zeros(0, dtype=int, device=dev)

  ae = auto_lib.AutoExposure(dev, 1, 1)
  ae.configure(settings or rw.settings.Exposure(mode="auto", adaptation="per_frame"))
  ae.run(src, [(w, h)], 1)
  return float(ae.ev.numpy()[0, 0])


def _simple_card_scene(*, light_intensity: float = 50.0, with_geo: bool = True) -> rw.Scene:
  b = rw.SceneBuilder()
  if with_geo:
    mat = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), specular_roughness=0.8))
    b.add_instance("box", material=mat, size=(5.0, 5.0, 0.05), xform=at((0.0, 0.0, 0.0)))
  if light_intensity > 0.0:
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.DISTANT,
        intensity=light_intensity,
        xform=at((0.0, 0.0, 3.0)),
      )
    )
  return b.build()


def _cam_pose_z2() -> np.ndarray:
  # Camera at (0, 0, 2) looking down -Z (identity quaternion [0, 0, 0, 1] in xyzw).
  return np.array([[[0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32)


def test_auto_exposure_skips_non_rgb_camera_and_zero_exposure() -> None:
  """`AutoExposure` skips non-RGB cameras and guards `manual >= 1e-12`."""
  with wp.ScopedDevice("cpu"):
    ae = auto_lib.AutoExposure(wp.get_device("cpu"), 1, 2)
    ae.configure(rw.settings.Exposure(mode="auto"))
    hdr = wp.full((1, 8), wp.vec3(2.0, 2.0, 2.0), dtype=wp.vec3)
    l0 = Lens()
    l0.adr = 0
    l0.wants = WANT_RGB
    l0.exposure = 1.0
    l1 = Lens()
    l1.adr = 4
    l1.wants = WANT_DEPTH  # non-RGB camera
    l1.exposure = 1.0
    src = source_lib.Source()
    src.hdr = hdr
    src.hdr16 = wp.zeros((1, 1), dtype=wp.vec3h)
    src.exposure = wp.zeros(1, dtype=float)  # degenerate 0 exposure
    src.lens = wp.array([l0, l1], dtype=Lens)
    src.worlds = wp.zeros(0, dtype=int)
    src.kind = source_lib.HDR
    ae.run(src, [(2, 2), (2, 2)], 1)
    assert np.isfinite(ae.scale.numpy()).all()
    assert int(ae.valid.numpy()[0, 0]) == 1
    assert int(ae.valid.numpy()[0, 1]) == 0
    assert float(ae.scale.numpy()[0, 1]) == 1.0


def test_live_grading_update_with_manual_hdr_and_locked_auto_exposure() -> None:
  """Live `update_settings` enabling/changing `grading.*` must affect rendered pixels under both
  `Outputs.of('rgb', 'hdr')` manual exposure (where 'hdr' is already written) and locked
  auto-exposure (the deferred display used to be left out)."""
  gpu = rw.upload(_colored_card_scene(color=(0.95, 0.15, 0.10)), device="cpu")

  # Case A: Manual exposure + explicit ("rgb", "hdr"), grading initially off.
  cfg_manual = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    exposure=rw.settings.Exposure(mode="manual", ev100=2.0),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg_manual) as r:
    r.camera_pose.assign(_cam_pose())
    rgb0 = required(r.render().rgb).numpy()[0, 0, 8, 8, :3].astype(np.int32)
    assert int(rgb0[0]) - int(rgb0[2]) > 40, f"expected red card, got {rgb0}"

    # Turn grading on & desaturate; must build `_imaging` and apply grading!
    r.update_settings(**{"grading.saturation": 0.0})
    rgb1 = required(r.render().rgb).numpy()[0, 0, 8, 8, :3].astype(np.int32)
    assert abs(int(rgb1[0]) - int(rgb1[2])) <= 2, f"expected grayscale after saturation=0, got {rgb1}"

    # Live in-place scalar edit while grading stays on (0.0 -> 1.0) must also take effect.
    r.update_settings(**{"grading.saturation": 1.0})
    rgb2 = required(r.render().rgb).numpy()[0, 0, 8, 8, :3].astype(np.int32)
    assert int(rgb2[0]) - int(rgb2[2]) > 40, f"expected red restored at saturation=1, got {rgb2}"

  # Case B: Locked auto-exposure (locks on frame 0 with skip_display=2), then live grading update.
  cfg_auto = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb"),
    exposure=rw.settings.Exposure(mode="auto", adaptation="locked"),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg_auto) as r:
    r.camera_pose.assign(_cam_pose())
    rgb0 = required(r.render().rgb).numpy()[0, 0, 8, 8, :3].astype(np.int32)
    assert int(rgb0[0]) - int(rgb0[2]) > 40

    r.update_settings(**{"grading.saturation": 0.0})
    rgb1 = required(r.render().rgb).numpy()[0, 0, 8, 8, :3].astype(np.int32)
    assert abs(int(rgb1[0]) - int(rgb1[2])) <= 2, f"locked auto-exposure dropped grading edit: {rgb1}"


def test_auto_exposure_dark_velvet_night_and_snow_stability() -> None:
  """Auto-exposure protects highlights on dark-velvet+bright-subject frames, preserves night mood
  via smooth low-light compression, and prevents bright snow from turning gloomy grey."""
  # 1. Dark velvet (75% at L=0.015) + bright watch bezel (15% at L=0.50) + speculars (10% at L=2.0).
  velvet = np.full((64, 64, 3), 0.015, dtype=np.float32)
  velvet[:10, :62] = 0.50  # ~15% bright watch metal
  velvet[10:16, :64] = 2.0  # ~9.4% bright specular highlights
  ev_velvet = _meter_synthetic(velvet)
  # Old unclamped meter boosted +2.5..3 EV (ev <= -2.5), blowing bezel to > 3.0.
  assert ev_velvet > -1.0, f"dark velvet over-boosted watch: ev={ev_velvet:.3f}"
  assert 0.50 * (2.0**-ev_velvet) < 1.2

  # Scale-invariant high-EV dark background + bright subject (physical SI units: 10 vs 300 nits).
  phys_velvet = np.full((64, 64, 3), 10.0, dtype=np.float32)
  phys_velvet[:16, :48] = 300.0  # 18.75% bright metallic subject
  ev_phys = _meter_synthetic(phys_velvet)
  # Unweighted [10%, 90%] mean is ~89% at 10 nits + 11% at 300 nits -> raw EV ~ 6.35.
  # Skew + highlight protection raises EV to ~7.19 so the 300-nit subject lands near _WHITE (2.0).
  raw_phys_ev = (0.890625 * math.log2(10.0 * 8.0) + 0.109375 * math.log2(300.0 * 8.0)) - math.log2(0.18 / 0.125)
  assert ev_phys > raw_phys_ev + 0.7, f"expected skew+highlight protection: {ev_phys:.3f} vs {raw_phys_ev:.3f}"
  assert 300.0 * (2.0**-ev_phys) < 2.2

  # 2. Night scenes: smooth low-light compression keeps dark night dark and strictly monotone.
  night_dim = np.full((32, 32, 3), 0.005, dtype=np.float32)
  night_mid = np.full((32, 32, 3), 0.025, dtype=np.float32)
  ev_dim = _meter_synthetic(night_dim)
  ev_mid = _meter_synthetic(night_mid)
  assert ev_dim > -auto_lib._DARK_FLOOR
  assert ev_mid > ev_dim, f"night compression must stay strictly monotone: {ev_dim} vs {ev_mid}"
  assert ev_mid > -1.1, f"night scene boosted too hard: ev={ev_mid:.3f}"

  # 3. Bright snow (70% at L=0.60) + dark cabin/trees (30% at L=0.04): left-skew brightens snow.
  snow = np.full((64, 64, 3), 0.60, dtype=np.float32)
  snow[:19, :] = 0.04  # ~30% dark cabin/evergreens
  ev_snow = _meter_synthetic(snow)
  # Unweighted [10%, 90%] mean: 25% at 0.04 + 75% at 0.60.
  unweighted_ev = (0.25 * math.log2(0.04 * 8.0) + 0.75 * math.log2(0.60 * 8.0)) - math.log2(0.18 / 0.125)
  assert ev_snow < unweighted_ev - 0.15, f"expected left-skew brightening on snow: {ev_snow:.3f} vs {unweighted_ev:.3f}"


def test_locked_auto_exposure_remeters_after_black_frame_0() -> None:
  """Locked auto-exposure on an all-black frame 0 (`valid == 2`) re-meters once frame 1 is lit,
  then locks (`valid == 1`) on subsequent frames."""
  dev = wp.get_device("cpu")
  ae = auto_lib.AutoExposure(dev, nworld=1, ncam=1)
  ae.configure(rw.settings.Exposure(mode="auto", adaptation="locked"))
  from raywarp.core.kernels.abi.structs import WANT_RGB, Lens

  lens = Lens()
  lens.wants = WANT_RGB
  lens_arr = wp.array([lens], dtype=Lens, device=dev)
  hdr_black = wp.zeros((1, 64), dtype=wp.vec3, device=dev)
  hdr_lit = wp.full((1, 64), wp.vec3(10.0, 10.0, 10.0), dtype=wp.vec3, device=dev)
  src = source_lib.Source()
  src.kind = source_lib.HDR
  src.hdr = hdr_black
  src.hdr16 = wp.zeros((1, 1), dtype=wp.vec3h, device=dev)
  src.exposure = wp.ones(1, dtype=float, device=dev)
  src.lens = lens_arr
  src.worlds = wp.zeros(0, dtype=int, device=dev)

  # Frame 0: all black -> valid == 2 (attempted but unlit).
  ae.run(src, [(8, 8)], 1)
  assert int(ae.valid.numpy()[0, 0]) == 2

  # Frame 1: lights turn on -> re-meters and transitions to valid == 1.
  src.hdr = hdr_lit
  ae.run(src, [(8, 8)], 1)
  assert int(ae.valid.numpy()[0, 0]) == 1
  ev_lit = float(ae.ev.numpy()[0, 0])
  assert ev_lit > 4.0

  # Frame 2: much brighter scene -> stays locked at ev_lit.
  src.hdr = wp.full((1, 64), wp.vec3(500.0, 500.0, 500.0), dtype=wp.vec3, device=dev)
  ae.run(src, [(8, 8)], 1)
  assert float(ae.ev.numpy()[0, 0]) == pytest.approx(ev_lit, abs=1e-5)


def test_locked_auto_exposure_locks_on_device_and_resets_cleanly() -> None:
  """Locked auto-exposure meters on frame 1 (`AutoExposure.valid == 1`), holds locked EV across
  subsequent frames with matching pixels, and clears `valid` cleanly on `reset_worlds()`."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.6, 0.35, 0.25), specular_roughness=0.5))
  b.add_instance("plane", material=mat, size=(10.0, 10.0, 1.0), xform=at((0.0, 0.0, 0.0)))
  b.add_instance("sphere", material=mat, size=(0.6, 0.6, 0.6), xform=at((0.0, 0.0, 0.6)))
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=6.0, xform=at((0.0, 0.0, 5.0))))
  b.add_camera("cam", rw.scene.Camera(xform=at((0.0, 0.0, 3.5))))
  sc = b.build()
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(sc)

  # Float32 HDR output ensures deterministic metering and display parity across frames.
  settings = RenderSettings(
    exposure=Exposure(mode="auto", adaptation="locked"),
    outputs=Outputs(rgb=ColorOutput(), hdr=FloatOutput()),
  )
  with rw.Renderer(gpu, nworld=1, resolution=(64, 64), settings=settings) as r:
    assert r._display.imaging is not None and r._display.imaging.auto is not None
    auto = r._display.imaging.auto

    # Frame 1: meters and locks on-device (`valid == 1`).
    rgb1 = r.render().rgb
    assert rgb1 is not None
    img1 = host_copy(rgb1).copy()
    assert int(auto.valid.numpy()[0, 0]) == 1
    ev1 = float(auto.ev.numpy()[0, 0])

    # Frame 2: locked exposure stays constant with matching pixels.
    rgb2 = r.render().rgb
    assert rgb2 is not None
    img2 = host_copy(rgb2).copy()
    assert float(auto.ev.numpy()[0, 0]) == pytest.approx(ev1)
    assert int(np.max(np.abs(img1.astype(np.int32) - img2.astype(np.int32)))) <= 1

    # `reset_worlds()` clears lock so the next render re-meters and re-locks identically.
    r.reset_worlds()
    assert int(auto.valid.numpy()[0, 0]) == 0
    rgb3 = r.render().rgb
    assert rgb3 is not None
    img3 = host_copy(rgb3).copy()
    assert int(auto.valid.numpy()[0, 0]) == 1
    assert float(auto.ev.numpy()[0, 0]) == pytest.approx(ev1)
    assert int(np.max(np.abs(img1.astype(np.int32) - img3.astype(np.int32)))) <= 1


def test_auto_exposure_inf_guard_fetch_raw_and_locked_skip() -> None:
  dev = wp.get_device("cpu")
  nworld, w, h = 1, 16, 16
  hdr = wp.full((nworld, w * h), wp.vec3(1.0, 1.0, 1.0), dtype=wp.vec3, device=dev)
  hdr_np = hdr.numpy()
  hdr_np[0, :4] = [np.inf, np.inf, np.inf]
  hdr_np[0, 4:8] = [np.nan, -np.inf, 0.0]
  hdr.assign(hdr_np)

  # Tiny manual exposure (1e-30) would underflow fetch * (1 / manual); fetch_raw reads radiance
  # directly.
  src = source_lib.Source()
  src.kind = source_lib.HDR
  src.hdr = hdr
  src.hdr16 = wp.zeros((1, 1), dtype=wp.vec3h, device=dev)
  src.exposure = wp.array([1.0e-30], dtype=float, device=dev)
  src.lens = wp.array([make_lens(0)], dtype=Lens, device=dev)
  src.worlds = wp.zeros(0, dtype=int, device=dev)

  ae = auto_lib.AutoExposure(dev, nworld, 1)
  ae.configure(rw.settings.Exposure(mode="auto", adaptation="locked"))
  ae.run(src, [(w, h)], nworld)
  ev0 = float(ae.ev.numpy()[0, 0])
  assert np.isfinite(ev0)
  # Scene luminance 1.0 -> EV100 = log2(1.0 * 100 / 12.5) = 3.0 (bin center 3.0625);
  # default key 0.18 shifts by -log2(0.18 / 0.125) = -0.526 -> expected EV ~ 2.536.
  expected_ev = 3.0 - float(np.log2(rw.settings.Exposure().key / 0.125))
  assert abs(ev0 - expected_ev) < 0.2, f"expected EV ~{expected_ev:.3f}, got {ev0}"
  assert int(ae.valid.numpy()[0, 0]) == 1

  # Now change image to 1000x brighter; locked view must skip metering and keep ev0.
  hdr.fill_(wp.vec3(1000.0, 1000.0, 1000.0))
  ae.run(src, [(w, h)], nworld)
  assert float(ae.ev.numpy()[0, 0]) == pytest.approx(ev0)
  assert int(ae.histogram.numpy().sum()) == 0


def test_locked_auto_exposure_empty_world_and_runtime_tweaks() -> None:
  """Empty/miss worlds lock on frame 1 (no permanent host_copy stall), and locked mode honors
  runtime compensation / key / min_ev / max_ev changes immediately without re-metering."""
  empty_gpu = rw.upload(_simple_card_scene(light_intensity=0.0, with_geo=False), device="cpu")
  cfg = rw.RenderSettings(
    aa=rw.settings.AntiAliasing(mode="none"),
    exposure=rw.settings.Exposure(mode="auto", adaptation="locked"),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False, background=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(empty_gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg) as r:
    r.camera_pose.assign(_cam_pose_z2())
    r.render()
    assert r._display.imaging is not None and r._display.imaging.auto is not None
    # Empty/black frame records fallback state `2` and stays unlocked so later lit frames meter.
    assert int(r._display.imaging.auto.valid.numpy()[0, 0]) == 2
    assert r._hold.left_out != "display"

  # Lit card: runtime compensation tweak applies immediately in locked mode without re-metering.
  lit_gpu = rw.upload(_simple_card_scene(light_intensity=50.0, with_geo=True), device="cpu")
  with rw.Renderer(lit_gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg) as r:
    r.camera_pose.assign(_cam_pose_z2())
    r.render()
    assert r._hold.left_out == "display"
    assert r._display.imaging is not None and r._display.imaging.auto is not None and r.outputs.rgb is not None
    ev0 = float(r._display.imaging.auto.ev.numpy()[0, 0])
    rgb0 = float(r.outputs.rgb.numpy()[0, 0, 8, 8, 0])

    r.update_settings(**{"exposure.compensation": 1.0})
    r.render()
    assert r._display.imaging is not None and r._display.imaging.auto is not None and r.outputs.rgb is not None
    ev1 = float(r._display.imaging.auto.ev.numpy()[0, 0])
    rgb1 = float(r.outputs.rgb.numpy()[0, 0, 8, 8, 0])
    assert ev1 == pytest.approx(ev0 - 1.0, abs=1e-4)
    assert rgb1 > rgb0 + 15.0
    assert r._hold.left_out == "display"


def test_locked_auto_exposure_with_motion_survives_gpu_camera_cut() -> None:
  """Locked auto-exposure + `outputs.motion` (no TAA) must not leave the display out and stay
  black/blown-out after a 180-deg GPU camera cut."""
  b = rw.SceneBuilder()
  bright = b.add_material(rw.Material(base_color=(0.9, 0.9, 0.9), emission_luminance=200.0))
  dim = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), emission_luminance=2.0))
  add_box(b, (-3.0, 2.0, -2.0), (3.0, 2.2, 2.0), bright)
  add_box(b, (-3.0, -2.2, -2.0), (3.0, -2.0, 2.0), dim)
  scene = rw.upload(b.build(), device="cpu")

  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "motion"),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False, background=False),
    exposure=rw.settings.Exposure(mode="auto", adaptation="locked"),
    performance=rw.settings.Performance(traversal="software"),
  ).replace({"lighting.camera_light": False, "lighting.fill": 0.0, "lighting.emissive_lights": False})
  p_bright = look_at_pose((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)).reshape(1, 1, 7)
  p_dim = look_at_pose((0.0, 0.0, 0.0), (0.0, -1.0, 0.0)).reshape(1, 1, 7)

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(24, 24), settings=cfg) as r:
    r.camera_pose.assign(p_bright)
    for _ in range(3):
      r.render()
    wp.synchronize()
    assert r._display.imaging is not None and r._display.imaging.auto is not None
    ev_bright = float(r._display.imaging.auto.ev.numpy()[0, 0])
    # 180-degree cut to dim wall WITHOUT calling reset_worlds():
    r.camera_pose.assign(p_dim)
    r.render()
    wp.synchronize()
    ev_dim = float(r._display.imaging.auto.ev.numpy()[0, 0])
    rgb_dim = rgb8(r.outputs.rgb)[0, 0]
    assert ev_dim < ev_bright - 3.0, f"expected re-meter after cut: ev_bright={ev_bright:.2f}, ev_dim={ev_dim:.2f}"
    assert float(rgb_dim.mean()) > 40.0, f"dim wall stayed pitch black after cut: mean={rgb_dim.mean():.2f}"


def test_auto_exposure_per_world_params_gen_and_key_remeter() -> None:
  """Updating exposure params while world 1 is inactive still applies to world 1 when it returns,
  and changing `exposure.key` invalidates stale locked highlight protection."""
  dev = wp.get_device("cpu")
  nworld, w, h = 2, 8, 8
  hdr = wp.full((nworld, w * h), wp.vec3(2.0, 2.0, 2.0), dtype=wp.vec3, device=dev)
  lens_arr = wp.zeros(1, dtype=Lens, device=dev)
  l_np = lens_arr.numpy()
  record_field(l_np, "wants")[0] = 1  # WANT_RGB
  record_field(l_np, "exposure")[0] = 1.0
  lens_arr.assign(l_np)
  exp = wp.ones(nworld, dtype=float, device=dev)
  no_skip = wp.zeros(nworld, dtype=bool, device=dev)

  src = source_lib.Source()
  src.kind = source_lib.HDR
  src.hdr = hdr
  src.hdr16 = wp.zeros((1, 1), dtype=wp.vec3h, device=dev)
  src.taa_history = wp.zeros((1, 1, 1), dtype=wp.uint32, device=dev)
  src.taa_frame = wp.zeros(1, dtype=int, device=dev)
  src.exposure = exp
  src.lens = lens_arr
  src.worlds = wp.zeros(0, dtype=int, device=dev)
  src.world_skip = no_skip

  ae = auto_lib.AutoExposure(dev, nworld, 1)
  ae.configure(rw.settings.Exposure(mode="auto", adaptation="locked", compensation=0.0))
  ae.run(src, [(w, h)], nworld)
  ev0 = ae.ev.numpy().copy()

  # Change compensation while ONLY world 0 is active.
  ae.configure(rw.settings.Exposure(mode="auto", adaptation="locked", compensation=1.5))
  src.worlds = wp.array([0], dtype=wp.int32, device=dev)
  ae.run(src, [(w, h)], 1)
  assert ae.ev.numpy()[0, 0] == pytest.approx(ev0[0, 0] - 1.5, abs=1e-4)
  assert ae.ev.numpy()[1, 0] == pytest.approx(ev0[1, 0], abs=1e-4)

  # When world 1 comes back active, per-(w, c) params_gen detects it is stale and updates it!
  src.worlds = wp.zeros(0, dtype=int, device=dev)
  ae.run(src, [(w, h)], nworld)
  assert ae.ev.numpy()[1, 0] == pytest.approx(ev0[1, 0] - 1.5, abs=1e-4)

  # Changing key invalidates valid so highlight protection re-meters with the new key.
  ae.configure(rw.settings.Exposure(mode="auto", adaptation="locked", compensation=1.5, key=0.25))
  assert int(ae.valid.numpy().max()) == 0
