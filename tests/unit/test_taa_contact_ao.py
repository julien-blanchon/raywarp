"""TAA with contact occlusion and bloom in its pass, and the packed history of its colors."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from conftest import required

import raywarp as rw
from raywarp.core.post.aa import taa as taa_lib
from raywarp.core.post.display import deferred
from raywarp.core.post.exposure.source import pack_rgb9e5_sqrt, unpack_rgb9e5_sqrt
from raywarp.core.shade.ao import contact

NO_GI = rw.settings.GI(enabled=False)


def _psnr_srgb(a: np.ndarray, b: np.ndarray) -> float:
  """PSNR [dB] between two uint8/float [0, 255] sRGB images."""
  mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
  if mse <= 1.0e-12:
    return 100.0
  return 10.0 * float(np.log10((255.0 * 255.0) / mse))


def _make_box_floor_scene(*, with_lamp: bool = False) -> tuple[rw.Scene, np.ndarray]:
  """Simple floor + dynamic box + optional bright emissive lamp + sky horizon."""
  b = rw.SceneBuilder()
  floor_m = b.add_material(rw.Material(base_color=(0.55, 0.55, 0.55), specular_weight=0.0, specular_roughness=1.0))
  box_m = b.add_material(rw.Material(base_color=(0.75, 0.25, 0.20), specular_weight=0.1, specular_roughness=0.5))
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=floor_m)
  b.add_instance("box", size=(0.14, 0.14, 0.14), xform=np.c_[np.eye(3), [0.0, 0.0, 0.14]], material=box_m, path="dyn_box")
  if with_lamp:
    lamp_m = b.add_material(rw.Material(base_color=(1.0, 0.9, 0.7), emission_luminance=25.0, emission_color=(1.0, 0.72, 0.4)))
    b.add_instance("sphere", size=(0.08, 0.08, 0.08), xform=np.c_[np.eye(3), [0.22, 0.0, 0.22]], material=lamp_m)
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.45))
  # Tilted camera showing floor, dynamic box, and upper sky band.
  pose = np.array([[[0.0, -1.15, 0.42, 0.6293204, 0.0, 0.0, 0.7771460]]], np.float32)
  return b.build(), pose


def test_fast_acos_is_accurate() -> None:
  """`_fast_acos` stays within 7.5e-5 rad of arccos."""

  @wp.kernel(module="unique", enable_backward=False)
  def _eval_acos(xs: wp.array1d[float], ys: wp.array1d[float]):
    i = wp.tid()
    ys[i] = contact._fast_acos(xs[i])

  xs_np = np.linspace(-1.0, 1.0, 2049, dtype=np.float32)
  ys_wp = wp.zeros(len(xs_np), dtype=float, device="cpu")
  wp.launch(_eval_acos, dim=len(xs_np), inputs=[wp.array(xs_np, dtype=float, device="cpu")], outputs=[ys_wp], device="cpu")
  err = float(np.max(np.abs(ys_wp.numpy() - np.arccos(xs_np))))
  assert err < 7.5e-5, f"_fast_acos max error too high: {err}"


def test_decoupled_half_res_bilateral_contact_ao_parity_and_sky_skip(monkeypatch: pytest.MonkeyPatch) -> None:
  """Contact occlusion at half resolution draws the image of the one per pixel, darkens the floor
  and leaves the sky alone."""
  scene, pose = _make_box_floor_scene()
  cfg_half = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "seg"),
    gi=NO_GI,
    aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
    lighting=rw.settings.Lights(camera_light=False, contact_ao=0.35),
    exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
    performance=rw.settings.Performance(traversal="software"),
  )
  assert deferred.can_fuse_taa(cfg_half) is True
  cfg_off = cfg_half.replace(**{"lighting.contact_ao": 0.0})

  def _run(cfg: rw.RenderSettings) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    with rw.Renderer(
      rw.upload(scene, "cpu"),
      nworld=1,
      cameras=[rw.CameraSpec(fovy=45.0)],
      resolution=(64, 64),
      settings=cfg,
      per_world=rw.PerWorld(pose=["dyn_box"]),
    ) as r:
      r.camera_pose.assign(pose)
      for _ in range(4):
        r.render()
      assert r.outputs.rgb is not None and r.outputs.seg is not None
      half = r._display.imaging._ao if r._display.imaging is not None else None
      occlusion = None if half is None else np.asarray(half.occlusion.numpy(), np.int64) // 2  # without the bit "on the box"
      return r.outputs.rgb.numpy()[0, 0, ..., :3].copy(), r.outputs.seg.numpy()[0, 0].copy(), occlusion

  rgb_half, seg, occlusion = _run(cfg_half)
  rgb_off, _, _ = _run(cfg_off)
  # Unfused TAA: every traced pixel darkened by its own occlusion, the reference.
  monkeypatch.setattr(deferred, "can_fuse_taa", lambda *_, **__: False)
  rgb_full, _, _ = _run(cfg_half)

  assert occlusion is not None and occlusion.shape == (1, 32 * 32)
  # Sky pixels (`seg == -1`) must stay completely unoccluded (`rgb_half == rgb_off`).
  sky = seg == -1
  assert sky.any()
  np.testing.assert_array_equal(rgb_half[sky], rgb_off[sky])
  # The half-resolution pass skips the sky (the top row).
  assert int(occlusion.reshape(32, 32)[0].max()) == 0 < occlusion.max()
  # Floor darkens near the box.
  assert float(rgb_half[~sky].mean()) < float(rgb_off[~sky].mean()) - 0.1
  psnr = _psnr_srgb(rgb_half, rgb_full)
  assert psnr > 46.0, f"Half-res bilateral vs full-res Contact AO PSNR too low: {psnr:.2f} dB"


def test_rgb9e5_sqrt_hdr_roundtrip() -> None:
  """Every channel comes back within half a step (1/512) of the brightest one, as square roots."""

  @wp.kernel(module="unique", enable_backward=False)
  def _rt(inp: wp.array1d[wp.vec3], packed: wp.array1d[wp.uint32], out: wp.array1d[wp.vec3]):
    i = wp.tid()
    p = pack_rgb9e5_sqrt(inp[i])
    packed[i] = p
    out[i] = unpack_rgb9e5_sqrt(p)

  rng = np.random.default_rng(99)
  # Span 10 orders of magnitude [1e-6, 1e4] + edge values (0, negative, NaN, +Inf).
  log_vals = rng.uniform(-6.0, 4.0, size=(4096, 3)).astype(np.float32)
  hdr_in = (10.0**log_vals).astype(np.float32)
  hdr_in[0] = [0.0, 0.0, 0.0]
  hdr_in[1] = [1.0e4, 5.0e3, 1.0e4]
  hdr_in[2] = [1.0e-6, 5.0e-5, 1.0e-4]

  inp_wp = wp.array(hdr_in, dtype=wp.vec3, device="cpu")
  packed_wp = wp.zeros(len(hdr_in), dtype=wp.uint32, device="cpu")
  out_wp = wp.zeros(len(hdr_in), dtype=wp.vec3, device="cpu")
  wp.launch(_rt, dim=len(hdr_in), inputs=[inp_wp], outputs=[packed_wp, out_wp], device="cpu")
  got = out_wp.numpy()
  assert np.isfinite(got).all()
  assert float(got.min()) >= 0.0
  root = np.sqrt(hdr_in)
  assert (np.abs(np.sqrt(got) - root) <= root.max(axis=1, keepdims=True) / 511.0 + 1e-7).all()

  # Bad inputs (NaN, -Inf, -5.0, +Inf) sanitize cleanly to finite non-negative outputs.
  bad = np.array([[np.nan, -1.0, -np.inf], [np.inf, 1.0e12, 0.0]], dtype=np.float32)
  bad_p = wp.zeros(2, dtype=wp.uint32, device="cpu")
  bad_o = wp.zeros(2, dtype=wp.vec3, device="cpu")
  wp.launch(_rt, dim=2, inputs=[wp.array(bad, dtype=wp.vec3, device="cpu")], outputs=[bad_p, bad_o], device="cpu")
  bad_np = bad_o.numpy()
  assert np.isfinite(bad_np).all()
  np.testing.assert_array_equal(bad_np[0], [0.0, 0.0, 0.0])
  assert float(bad_np[1, 0]) > 4.0e9

  # 4 B per pixel and slot of color, 2 B of frame count and deviation.
  taa = taa_lib.Taa(wp.get_device("cpu"), 2, [(16, 16)], [(16, 16)])
  assert taa.history.dtype == wp.uint32
  assert taa.history.capacity == 2 * 2 * 256 * 4
  assert taa.record.dtype == wp.uint16


def test_bloom_before_taa_shows_the_bloom_after_it(monkeypatch: pytest.MonkeyPatch) -> None:
  scene, pose = _make_box_floor_scene(with_lamp=True)
  bloom = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb"),
    gi=NO_GI,
    aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
    lighting=rw.settings.Lights(camera_light=False, contact_ao=0.0),
    post=rw.settings.Post(bloom_strength=0.25, bloom_threshold=1.0, bloom_knee=0.5),
    exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
    performance=rw.settings.Performance(traversal="software"),
  )
  assert deferred.can_fuse_taa(bloom)

  def third_frame(settings: rw.RenderSettings) -> np.ndarray:
    with rw.Renderer(
      rw.upload(scene, "cpu"), nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(64, 64), settings=settings
    ) as r:
      r.camera_pose.assign(pose)
      for _ in range(3):
        r.render()
      return required(r.outputs.rgb).numpy()[0, 0, ..., :3].copy()

  joined, without = third_frame(bloom), third_frame(bloom.replace(post=rw.settings.Post()))
  monkeypatch.setattr(deferred, "can_fuse_taa", lambda *_, **__: False)
  apart = third_frame(bloom)
  assert float(joined.mean()) > float(without.mean()) + 0.5  # the halo of the lamp
  assert _psnr_srgb(joined, apart) > 42.0


def test_a_light_brighter_than_half_floats_reach_keeps_its_value_in_taa() -> None:
  """100,000 nits (a half float ends at 65,504) beside a dim wall, over 16 frames."""
  b = rw.SceneBuilder()
  for x, color, nits in ((-1.0, (1.0, 0.8, 0.7), 100000.0), (1.0, (1.0, 1.0, 1.0), 0.5)):
    glow = b.add_material(
      rw.Material(base_color=(0.0,) * 3, specular_weight=0.0, emission_color=color, emission_luminance=nits)
    )
    b.add_instance("box", size=(1.0, 4.0, 0.1), xform=np.c_[np.eye(3), [x, 0.0, 0.0]], material=glow)
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    gi=NO_GI,
    aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
    lighting=rw.settings.Lights(camera_light=False),
    environment=rw.settings.Environment(enabled=False),
    reflections=rw.settings.Reflections(enabled=False),
    exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
    performance=rw.settings.Performance(traversal="software"),
  )
  scene = rw.upload(b.build(), "cpu", options=rw.SceneOptions(emissive_lights=False))
  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=settings) as r:
    r.camera_pose.assign(np.array([[[0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]]], np.float32))
    for _ in range(16):
      r.render()
    hdr = required(r.outputs.hdr).numpy()[0, 0]
  assert np.isfinite(hdr).all()
  np.testing.assert_allclose(hdr[4:12, 2:6], np.broadcast_to([100000.0, 80000.0, 70000.0], (8, 4, 3)), rtol=2e-2)
  np.testing.assert_allclose(hdr[4:12, 10:14], 0.5, atol=2e-2)
