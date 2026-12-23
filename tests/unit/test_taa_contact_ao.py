"""AR-4 regression tests: Contact AO zero-spill unrolling & decoupled half-res bilateral pass,
RGB9E5 sqrt(HDR) TAA history + 16x16 smem-tiled `deferred_taa_display`, Bloom fusion (`B1`)."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from warp._src.context import ModuleBuilder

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


def _linear_to_srgb255(x: np.ndarray) -> np.ndarray:
  """Simple Reinhard tone-map + sRGB [0, 255] for perceptual HDR PSNR checks."""
  tm = x / (1.0 + x)
  srgb = np.where(tm <= 0.0031308, tm * 12.92, 1.055 * np.power(np.maximum(tm, 0.0), 1.0 / 2.4) - 0.055)
  return np.clip(srgb * 255.0, 0.0, 255.0)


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


# ---------------------------------------------------------------------------
# 2. Contact AO zero-spill codegen, fast acos, & half-res bilateral parity
# ---------------------------------------------------------------------------


def test_contact_ao_zero_spill_codegen_and_fast_acos() -> None:
  """`box_occlusion` eliminates `_HexVerts` (`mat_t<6, 3>`) & `wp.acos`, `deferred_taa_display`
  has 0 `box_occlusion` and uses shared memory, and `_fast_acos` stays within 7.5e-5 rad."""
  mb_ao = ModuleBuilder(contact.half_res_vis_kernel.module, {**contact.half_res_vis_kernel.module.options, "block_dim": 256})
  cu_ao = mb_ao.codegen(device="cuda")
  assert "mat_t<6, 3" not in cu_ao
  assert "wp::acos(" not in cu_ao
  assert "acosf(" not in cu_ao

  mb_taa = ModuleBuilder(
    deferred.deferred_taa_display.module, {**deferred.deferred_taa_display.module.options, "block_dim": 256}
  )
  cu_taa = mb_taa.codegen(device="cuda")
  assert "box_occlusion" not in cu_taa
  assert "mat_t<6, 3" not in cu_taa
  assert "tile_shared_t" in cu_taa

  @wp.kernel(module="unique", enable_backward=False)
  def _eval_acos(xs: wp.array1d[float], ys: wp.array1d[float]):
    i = wp.tid()
    ys[i] = contact._fast_acos(xs[i])

  xs_np = np.linspace(-1.0, 1.0, 2049, dtype=np.float32)
  ys_wp = wp.zeros(len(xs_np), dtype=float, device="cpu")
  wp.launch(_eval_acos, dim=len(xs_np), inputs=[wp.array(xs_np, dtype=float, device="cpu")], outputs=[ys_wp], device="cpu")
  err = float(np.max(np.abs(ys_wp.numpy() - np.arccos(xs_np))))
  assert err < 7.5e-5, f"_fast_acos max error too high: {err}"


def test_decoupled_half_res_bilateral_contact_ao_parity_and_sky_skip() -> None:
  """Decoupled half-res bilateral Contact AO in `deferred_taa_display` achieves > 45 dB PSNR vs
  full-res Contact AO reference on a box-on-floor scene, darkens the floor, and skips sky pixels."""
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
  # Unfused TAA (requests `hdr` so `taa_resolve_ao` evaluates full-res Contact AO reference).
  cfg_full = cfg_half.replace(outputs=rw.Outputs.of("rgb", "hdr", "seg"))
  assert deferred.can_fuse_taa(cfg_full) is False
  # No-AO baseline.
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
      vis = (
        r._display.imaging._ao_vis.numpy().copy()
        if (r._display.imaging is not None and r._display.imaging._ao_vis is not None)
        else None
      )  # noqa: SLF001
      return r.outputs.rgb.numpy()[0, 0, ..., :3].copy(), r.outputs.seg.numpy()[0, 0].copy(), vis

  rgb_half, seg, ao_vis = _run(cfg_half)
  rgb_full, _, _ = _run(cfg_full)
  rgb_off, _, _ = _run(cfg_off)

  assert ao_vis is not None and ao_vis.shape == (1, 32 * 32)
  # Sky pixels (`seg == -1`) must stay completely unoccluded (`rgb_half == rgb_off`).
  sky = seg == -1
  assert sky.any()
  np.testing.assert_array_equal(rgb_half[sky], rgb_off[sky])
  # Half-res vis buffer skips sky cleanly (top row = 255).
  assert int(ao_vis.reshape(32, 32)[0].min()) == 255
  # Floor darkens near the box.
  assert float(rgb_half[~sky].mean()) < float(rgb_off[~sky].mean()) - 0.1
  # High PSNR parity vs full-res Contact AO reference!
  psnr = _psnr_srgb(rgb_half, rgb_full)
  assert psnr > 46.0, f"Half-res bilateral vs full-res Contact AO PSNR too low: {psnr:.2f} dB"


# ---------------------------------------------------------------------------
# 3. RGB9E5 sqrt(HDR) TAA history round-trip and frame record
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 4. Pre-TAA Bloom Fusion (`B1`): `can_fuse_taa() == True` & bloom parity
# ---------------------------------------------------------------------------


def test_pre_taa_bloom_keeps_can_fuse_taa_and_matches_unfused_bloom(monkeypatch: pytest.MonkeyPatch) -> None:
  """Pre-TAA Bloom keeps `can_fuse_taa() == True` (e.g. `QUALITY`), skips `deferred_display`,
  and produces crisp bloom halos matching unfused post-TAA Bloom."""
  assert deferred.can_fuse_taa(rw.RenderSettings().replace(rw.QUALITY)) is True

  scene, pose = _make_box_floor_scene(with_lamp=True)
  cfg_bloom = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb"),
    gi=NO_GI,
    aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
    lighting=rw.settings.Lights(camera_light=False, contact_ao=0.0),
    post=rw.settings.Post(bloom_strength=0.25, bloom_threshold=1.0, bloom_knee=0.5),
    exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
    performance=rw.settings.Performance(traversal="software"),
  )
  assert deferred.can_fuse_taa(cfg_bloom) is True
  cfg_nobloom = cfg_bloom.replace(post=rw.settings.Post())

  # Fused Pre-TAA Bloom: must execute `deferred_taa_display` and ZERO `deferred_display`.
  with rw.Renderer(
    rw.upload(scene, "cpu"),
    nworld=1,
    cameras=[rw.CameraSpec(fovy=45.0)],
    resolution=(64, 64),
    settings=cfg_bloom,
  ) as r_fused:
    r_fused.camera_pose.assign(pose)
    launched_tiled: list[str] = []
    launched_reg: list[str] = []
    orig_lt = wp.launch_tiled
    orig_l = wp.launch

    def _rec_lt(kernel, *args, **kwargs):
      launched_tiled.append(getattr(kernel, "key", str(kernel)))
      return orig_lt(kernel, *args, **kwargs)

    def _rec_l(kernel, *args, **kwargs):
      launched_reg.append(getattr(kernel, "key", str(kernel)))
      return orig_l(kernel, *args, **kwargs)

    monkeypatch.setattr(wp, "launch_tiled", _rec_lt)
    monkeypatch.setattr(wp, "launch", _rec_l)
    for _ in range(3):
      r_fused.render()
    monkeypatch.setattr(wp, "launch_tiled", orig_lt)
    monkeypatch.setattr(wp, "launch", orig_l)
    assert r_fused.outputs.rgb is not None
    rgb_fused = r_fused.outputs.rgb.numpy()[0, 0, ..., :3].copy()
    assert any("deferred_taa_display" in k for k in (*launched_tiled, *launched_reg))
    assert not any("deferred_display" in k for k in launched_reg)

  # Unfused post-TAA Bloom reference (request `hdr` so `can_fuse_taa` is False).
  cfg_unfused = cfg_bloom.replace(outputs=rw.Outputs.of("rgb", "hdr"))
  assert deferred.can_fuse_taa(cfg_unfused) is False
  with rw.Renderer(
    rw.upload(scene, "cpu"),
    nworld=1,
    cameras=[rw.CameraSpec(fovy=45.0)],
    resolution=(64, 64),
    settings=cfg_unfused,
  ) as r_unfused:
    r_unfused.camera_pose.assign(pose)
    for _ in range(3):
      r_unfused.render()
    assert r_unfused.outputs.rgb is not None
    rgb_unfused = r_unfused.outputs.rgb.numpy()[0, 0, ..., :3].copy()

  # No-bloom baseline to verify bloom actually added a visible halo.
  with rw.Renderer(
    rw.upload(scene, "cpu"),
    nworld=1,
    cameras=[rw.CameraSpec(fovy=45.0)],
    resolution=(64, 64),
    settings=cfg_nobloom,
  ) as r_off:
    r_off.camera_pose.assign(pose)
    for _ in range(3):
      r_off.render()
    assert r_off.outputs.rgb is not None
    rgb_off = r_off.outputs.rgb.numpy()[0, 0, ..., :3].copy()

  # Bloom noticeably brightens halo pixels around the lamp compared to bloom=0.
  assert float(rgb_fused.mean()) > float(rgb_off.mean()) + 0.5
  # Fused Pre-TAA Bloom closely matches unfused post-TAA Bloom!
  psnr = _psnr_srgb(rgb_fused, rgb_unfused)
  assert psnr > 42.0, f"Fused Pre-TAA Bloom vs unfused post-TAA Bloom PSNR too low: {psnr:.2f} dB"
