"""Regression tests for Pass-4 P0/P1 bug fixes and high-impact speed cliffs."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.kernels import layer
from raywarp.core.kernels.abi.rays import FLEX_HIT, Hit
from raywarp.core.kernels.wf_common import _wf_blend_glass
from raywarp.core.post.display import deferred
from raywarp.core.post.exposure import auto as exposure_auto
from raywarp.core.post.exposure import source as exposure_source
from raywarp.core.trace.optix import dispatch
from raywarp.core.trace.rays import camera as cam_rays

# ---------------------------------------------------------------------------
# P0-3: _wf_blend_glass guards negative instance_id (FLEX_HIT = -2)
# ---------------------------------------------------------------------------


@wp.kernel
def _k_blend_flex(optics: wp.array2d[wp.vec4], out_t: wp.array[float], out_tint: wp.array[wp.vec3]) -> None:
  hit = Hit()
  hit.instance_id = FLEX_HIT
  hit.dist = 1.0
  hit.normal = wp.vec3(0.0, 0.0, 1.0)
  cover = layer.Coverage()
  cover.opacity = 0.0
  cover.reflected = 0.04
  cover.color = wp.vec3(0.5, 0.75, 1.0)
  cover.specular_only = True
  cover.roughness = 0.0
  _s, nt, ntint, _nd, _ns, _cnt, _nm = _wf_blend_glass(
    optics,
    1.0,
    wp.vec3(1.0, 1.0, 1.0),
    cover,
    wp.vec3(0.0, 0.0, -1.0),
    hit,
    0.0,
    layer.empty_medium_stack(),
    0,
    wp.vec3(0.0, 0.0, 1.0),
  )
  out_t[0] = nt
  out_tint[0] = ntint


def test_p0_3_wf_blend_glass_guards_flex_hit() -> None:
  """`_wf_blend_glass` never OOB-reads `optics[-2]` for `FLEX_HIT` deformables."""
  optics = wp.zeros((1, 2), dtype=wp.vec4, device="cpu")
  out_t = wp.zeros(1, dtype=float, device="cpu")
  out_tint = wp.zeros(1, dtype=wp.vec3, device="cpu")
  wp.launch(_k_blend_flex, dim=1, inputs=[optics], outputs=[out_t, out_tint], device="cpu")
  assert float(out_t.numpy()[0]) == pytest.approx(0.96, abs=1e-5)
  np.testing.assert_allclose(out_tint.numpy()[0], [0.5, 0.75, 1.0], atol=1e-5)


# ---------------------------------------------------------------------------
# P0-2: SW glass transparent AlphaMode.BLEND AOV pass-through
# ---------------------------------------------------------------------------


def test_p0_2_sw_glass_blend_transparent_aov_passthrough() -> None:
  """In the software renderer, a transparent `AlphaMode.BLEND` plane (`opacity == 0`) passes depth
  and seg through to the opaque wall behind it."""
  b = rw.SceneBuilder()
  clear_mat = b.add_material(
    rw.Material(
      base_color=(1.0, 0.0, 0.0),
      geometry_opacity=0.0,
      ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND),
    )
  )
  wall_mat = b.add_material(rw.Material(base_color=(0.2, 0.6, 0.8), specular_roughness=0.8))
  b.add_instance("box", size=(2.0, 2.0, 0.01), material=clear_mat, xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b.add_instance("box", size=(4.0, 4.0, 0.05), material=wall_mat, xform=np.c_[np.eye(3), [0.0, 0.0, -1.5]])
  b.add_light(rw.Light.sun((0.0, 0.0, -1.0), illuminance=50.0))
  gpu = rw.upload(b.build(), device="cpu")
  cfg = rw.RenderSettings(
    gi=rw.settings.GI(enabled=False),
    environment=rw.settings.Environment(enabled=False, background=False),
    exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
    performance=rw.settings.Performance(traversal="software"),
    outputs=rw.Outputs.of("rgb", "depth", "seg"),
  )
  pose = np.array([[[0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32)
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg) as r:
    r.camera_pose.assign(pose)
    r.render()
    assert r.outputs.seg is not None and r.outputs.depth is not None
    seg = int(r.outputs.seg.numpy()[0, 0, 8, 8])
    dep = float(r.outputs.depth.numpy()[0, 0, 8, 8])
  assert seg == 1, f"expected opaque wall behind transparent blend plane (seg=1), got {seg}"
  assert dep == pytest.approx(3.45, abs=0.1)


# ---------------------------------------------------------------------------
# P1-1: TAA + Ray DoF mixes temporal jitter into _lens_sample_uv
# ---------------------------------------------------------------------------


@wp.kernel
def _k_dof_ray(jitter: wp.vec2, out_dir: wp.array[wp.vec3]) -> None:
  pix = cam_rays.Pixel()
  pix.px = 8
  pix.py = 8
  pix.width = 16
  pix.height = 16
  pix.jitter = jitter
  pix.lens.projection = 0
  pix.lens.aperture_radius = 0.05
  pix.lens.focus_distance = 2.0
  d, _o = cam_rays.thin_lens_ray(pix, wp.vec3(0.0, 0.0, -1.0), wp.vec3(0.0), 1, 0, 0)
  out_dir[0] = d


def test_p1_1_taa_dof_lens_sample_varies_across_jitter_frames() -> None:
  """`thin_lens_ray` produces distinct aperture rays across TAA Halton jitter offsets while
  staying deterministic when jitter is `(0, 0)`."""
  out0 = wp.zeros(1, dtype=wp.vec3, device="cpu")
  out1 = wp.zeros(1, dtype=wp.vec3, device="cpu")
  out2 = wp.zeros(1, dtype=wp.vec3, device="cpu")
  wp.launch(_k_dof_ray, dim=1, inputs=[wp.vec2(0.0, -1.0 / 6.0)], outputs=[out0], device="cpu")
  wp.launch(_k_dof_ray, dim=1, inputs=[wp.vec2(-0.25, 1.0 / 6.0)], outputs=[out1], device="cpu")
  wp.launch(_k_dof_ray, dim=1, inputs=[wp.vec2(0.0, -1.0 / 6.0)], outputs=[out2], device="cpu")
  assert not np.allclose(out0.numpy()[0], out1.numpy()[0], atol=1e-4)
  np.testing.assert_array_equal(out0.numpy()[0], out2.numpy()[0])


# ---------------------------------------------------------------------------
# P1-2 & H6: AutoExposure all-black frame 0 re-meters on next lit frame
# ---------------------------------------------------------------------------


def test_p1_2_locked_auto_exposure_remeters_after_black_frame_0() -> None:
  """Locked auto-exposure on an all-black frame 0 (`valid == 2`) re-meters once frame 1 is lit,
  then locks (`valid == 1`) on subsequent frames."""
  dev = wp.get_device("cpu")
  ae = exposure_auto.AutoExposure(dev, nworld=1, ncam=1)
  ae.configure(rw.settings.Exposure(mode="auto", adaptation="locked"))
  from raywarp.core.kernels.abi.structs import WANT_RGB, Lens

  lens = Lens()
  lens.wants = WANT_RGB
  lens_arr = wp.array([lens], dtype=Lens, device=dev)
  hdr_black = wp.zeros((1, 64), dtype=wp.vec3, device=dev)
  hdr_lit = wp.full((1, 64), wp.vec3(10.0, 10.0, 10.0), dtype=wp.vec3, device=dev)
  src = exposure_source.Source()
  src.kind = exposure_source.HDR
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


# ---------------------------------------------------------------------------
# P1-9 & H1/H5/H7/H8: abba_gate, dispatch, contact AO, resolve, deferred
# ---------------------------------------------------------------------------


def test_p1_9_abba_gate_linear_drift_empty_side() -> None:
  """`_linear_drift_slope` returns 0.0 instead of ZeroDivisionError if one side is empty."""
  abba_gate = pytest.importorskip("internal.benchmarks.abba_gate")
  only_a = [
    abba_gate.TrialSample(slot=abba_gate.TrialSlot(0, 0, "ABBA", 0, "baseline", "A"), ms=1.0),
    abba_gate.TrialSample(slot=abba_gate.TrialSlot(1, 0, "ABBA", 1, "baseline", "A"), ms=1.2),
  ]
  assert abba_gate._linear_drift_slope(only_a) == 0.0


def test_h1_h7_h8_speed_cliff_guards() -> None:
  """H1: `visible_lights=True` stays on OptiX `"rich"`; H7: `surfaces.textures=True` keeps
  `opacity_map=False` on opaque scenes; H8: `deferred.first_frame_kernels` is empty on `FAST`."""
  assert deferred.first_frame_kernels(rw.RenderSettings().replace(**rw.FAST, **{"exposure.mode": "manual"})) == []

  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.5))
  b.add_instance("box", size=(1.0, 1.0, 1.0), material=mat)
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.RECT,
      intensity=10.0,
      width=1.0,
      height=1.0,
      visible_in_primary_ray=True,
      xform=np.c_[np.eye(3), [0.0, 0.0, 2.0]],
    )
  )
  gpu = rw.upload(b.build(), device="cpu")
  # H7: explicit `surfaces.textures=True` does NOT force `opacity_map=True` on opaque scenes.
  cfg_tex = rw.RenderSettings(
    surfaces=rw.settings.Surfaces(textures=True),
    gi=rw.settings.GI(enabled=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg_tex) as r:
    assert r.context().effective.opacity_map is False
    # H1: `visible_lights=True` qualifies for OptiX `"rich"` instead of falling back to `"none"`.
    ctx = r.context()
    tier = dispatch.inline_fast_tier(ctx, out_bits=ctx.buffers.layout.bits)
    assert tier == "rich"
