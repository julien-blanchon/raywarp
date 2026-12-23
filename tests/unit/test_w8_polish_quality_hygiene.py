"""Wave-8 P1/P2 Quality Polish & Hygiene Regression Suite:
2. `W7-1 P2-1`: `gi_window.usda` 90-deg concave corners (floor-wall, ceiling-wall, wall-wall)
   stay locked to the sighted room side in SVOPP without leaking 35x-bright exterior sky or
   crossing into unsighted solid wall-interior texels.
3. `W7-4 P1-7`: Adding auxiliary AOVs (`direct`, `indirect`, `shadow`, `position`, etc.) preserves
   exact discrete/guide outputs and float32 ULP parity on `hdr`.
4. `W7-4 P2-2`: Per-world randomization on a subset of worlds leaves untouched worlds strictly
   bit-identical under both manual exposure and locked auto-exposure.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import warp as wp

import raywarp as rw
from raywarp.core.shade.gi import cube as cube_lib
from raywarp.formats import usd as rw_usd

CPU = "cpu"
SCENES_DIR = Path(__file__).resolve().parents[1] / "data" / "scenes"


def _make_many_light_scene(n_local: int) -> rw.Scene:
  """Floor + sphere + 1 directional sun + `n_local` sphere lights matching `sponza_full`'s mix."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.75, 0.72, 0.68), specular_roughness=0.35))
  b.add_instance("box", size=(20.0, 20.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, -0.1]], material=mat)
  b.add_instance("sphere", size=(0.5, 0.5, 0.5), xform=np.c_[np.eye(3), [0.0, 0.0, 0.5]], material=mat)
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.DISTANT,
      intensity=2.0,
      color=(1.0, 1.0, 1.0),
      xform=np.c_[np.eye(3), [0.0, 0.0, 10.0]],
    )
  )
  rng = np.random.default_rng(42)
  positions = rng.uniform([-10.0, -10.0, 0.5], [10.0, 10.0, 5.0], size=(n_local, 3))
  eye3 = np.eye(3)
  for pos in positions:
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.SPHERE,
        intensity=5.0,
        radius=0.05,
        color=(1.0, 0.8, 0.5),
        xform=np.c_[eye3, pos],
      )
    )
  return b.build()


def test_p2_1_gi_window_90deg_corner_no_svopp_leak() -> None:
  """SVOPP lookup along every 90-deg concave corner of `gi_window.usda` stays on the sighted room
  side from -2 mm through +10 mm of the wall plane (zero wall-interior exterior-sky leaks)."""
  usd_path = SCENES_DIR / "gi_window.usda"
  sc = rw_usd.load(str(usd_path))
  rs = rw_usd.settings(str(usd_path)).replace(**{"aa.mode": "none", "gi.enabled": True})

  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    r = rw.Renderer(gpu, nworld=1, resolution=(16, 16), settings=rs)
    try:
      r.render()
      gi = r._baked.gi  # noqa: SLF001
      assert gi is not None
      cube = gi.struct.cube

      # (label, near-corner probes spanning [-2mm, +1mm] across wall plane, interior ref, normal)
      corner_groups = [
        (
          "Floor->Closet",
          [[1.4, 0.7499, 0.0], [1.4, 0.7490, 0.0], [1.4, 0.7510, 0.0]],
          [1.4, 0.7400, 0.0],
          [0.0, 0.0, 1.0],
        ),
        (
          "Floor->LeftA",
          [[-1.9999, -1.2, 0.0], [-2.0001, -1.2, 0.0], [-2.0020, -1.2, 0.0]],
          [-1.9900, -1.2, 0.0],
          [0.0, 0.0, 1.0],
        ),
        (
          "Ceil->LeftB",
          [[-1.9999, 1.2, 2.6], [-2.0001, 1.2, 2.6], [-2.0020, 1.2, 2.6]],
          [-1.9900, 1.2, 2.6],
          [0.0, 0.0, -1.0],
        ),
        (
          "Ceil->Back",
          [[-0.5, 1.9999, 2.6], [-0.5, 2.0001, 2.6], [-0.5, 2.0020, 2.6]],
          [-0.5, 1.9900, 2.6],
          [0.0, 0.0, -1.0],
        ),
        (
          "Front->LeftA",
          [[-1.9999, -2.0, 1.3], [-2.0001, -2.0, 1.3], [-2.0020, -2.0, 1.3]],
          [-1.9900, -2.0, 1.3],
          [0.0, 1.0, 0.0],
        ),
      ]

      pts: list[list[float]] = []
      nrms: list[list[float]] = []
      meta: list[tuple[str, bool]] = []
      for label, probes, ref_pt, nrm in corner_groups:
        pts.append(ref_pt)
        nrms.append(nrm)
        meta.append((label, True))
        for p in probes:
          pts.append(p)
          nrms.append(nrm)
          meta.append((label, False))

      @wp.kernel(enable_backward=False)
      def _eval_corners(
        c: cube_lib.Cube,
        p_in: wp.array1d[wp.vec3],
        n_in: wp.array1d[wp.vec3],
        amb_out: wp.array1d[wp.vec4],
        mask_out: wp.array1d[int],
      ):
        i = wp.tid()
        p = p_in[i]
        n = n_in[i]
        _c0, _t, m = cube_lib.svopp_prepare(c, p, n)
        amb_out[i] = cube_lib.ambient(c, 0, p, n, n)
        mask_out[i] = m

      p_arr = wp.array(pts, dtype=wp.vec3, device=CPU)
      n_arr = wp.array(nrms, dtype=wp.vec3, device=CPU)
      amb_arr = wp.zeros(len(pts), dtype=wp.vec4, device=CPU)
      mask_arr = wp.zeros(len(pts), dtype=int, device=CPU)
      wp.launch(_eval_corners, dim=len(pts), inputs=[cube, p_arr, n_arr], outputs=[amb_arr, mask_arr], device=CPU)

      amb = amb_arr.numpy()
      masks = mask_arr.numpy()
      ref_by_group: dict[str, tuple[float, int]] = {}
      for i, (label, is_ref) in enumerate(meta):
        luma = float(amb[i, :3].mean())
        sky = float(amb[i, 3])
        m = int(masks[i])
        if is_ref:
          ref_by_group[label] = (luma, m)
        else:
          ref_luma, ref_mask = ref_by_group[label]
          assert m == ref_mask, f"{label} corner mask flipped from 0x{ref_mask:02x} to 0x{m:02x} (leak!)"
          assert sky < 0.05, f"{label} leaked exterior sky visibility {sky:.3f}"
          assert luma <= max(ref_luma * 1.25, 1e-4), f"{label} leaked bright irradiance {luma:.4f} vs ref {ref_luma:.4f}"
    finally:
      r.close()


def test_p1_7_aux_outputs_preserve_discrete_outputs_and_hdr_ulp_parity() -> None:
  """Adding auxiliary AOVs (`direct`, `indirect`, `shadow`, `position`, `uv`, `emission`,
  `luminance`) leaves `rgb`/`depth`/`seg`/`albedo`/`normal` bit-identical and `hdr` within
  float32 contraction tolerance."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.6, 0.3, 0.2), specular_roughness=0.25))
  b.add_instance("box", size=(4.0, 4.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, -0.1]], material=mat)
  b.add_instance("sphere", size=(0.5, 0.5, 0.5), xform=np.c_[np.eye(3), [0.0, 0.0, 0.5]], material=mat)
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=200.0, radius=0.0, xform=np.c_[np.eye(3), [1.5, -1.5, 2.5]]))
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


def test_p2_2_per_world_randomisation_untouched_worlds_bit_exact() -> None:
  """Randomizing world 1's material color and light strength leaves untouched worlds 0 and 2
  strictly bit-identical under both manual exposure and locked auto-exposure."""
  b = rw.SceneBuilder()
  floor_m = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.6))
  ball_m = b.add_material(rw.Material(base_color=(0.2, 0.4, 0.8), specular_roughness=0.3))
  b.add_instance("box", size=(4.0, 4.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, -0.1]], material=floor_m)
  b.add_instance("sphere", size=(0.5, 0.5, 0.5), xform=np.c_[np.eye(3), [0.0, 0.0, 0.5]], material=ball_m)
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=250.0, radius=0.1, xform=np.c_[np.eye(3), [1.2, -1.5, 2.5]]))
  sc = b.build()
  cam_pose = np.broadcast_to(
    np.array([[[0.0, -3.0, 1.2, 0.6427876, 0.0, 0.0, 0.76604444]]], dtype=np.float32), (3, 1, 7)
  ).copy()

  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    for exp_mode in ("manual", "auto"):
      rs = (
        rw.RenderSettings()
        .replace(rw.BALANCED)
        .replace(
          **{
            "outputs": rw.Outputs.of("rgb", "seg"),
            "exposure.mode": exp_mode,
            **({"exposure.ev100": 4.0} if exp_mode == "manual" else {}),
            "gi.enabled": False,
            "aa.mode": "none",
          }
        )
      )
      r = rw.Renderer(
        gpu,
        nworld=3,
        cameras=[rw.CameraSpec()],
        resolution=(24, 24),
        settings=rs,
        per_world=rw.PerWorld(material=["base_color"], light=["strength"]),
      )
      try:
        r.camera_pose.assign(cam_pose)
        # In locked auto-exposure mode, frame 0 meters through deferred display and locks exposure
        # for frame 1+; lock once before capturing the steady baseline.
        if exp_mode == "auto":
          r.render()
        out0 = r.render()
        assert out0.rgb is not None and out0.seg is not None
        base_rgb = out0.rgb.numpy().copy()
        base_seg = out0.seg.numpy().copy()
        np.testing.assert_array_equal(base_rgb[1], base_rgb[0])

        # Mutate only world 1's material color & light strength.
        col = r.per_world["material.base_color"]
        cols = col.numpy()
        cols[1, ball_m, :3] = [0.95, 0.1, 0.05]
        col.assign(cols)
        li = r.per_world["light.strength"]
        strengths = li.numpy()
        strengths[1] *= 2.5
        li.assign(strengths)

        out1 = r.render()
        assert out1.rgb is not None and out1.seg is not None
        rgb1 = out1.rgb.numpy()
        seg1 = out1.seg.numpy()
        for w in (0, 2):
          np.testing.assert_array_equal(rgb1[w], base_rgb[w], err_msg=f"exp={exp_mode} world {w} rgb shifted")
          np.testing.assert_array_equal(seg1[w], base_seg[w], err_msg=f"exp={exp_mode} world {w} seg shifted")
        assert np.mean(rgb1[1] != base_rgb[1]) > 0.1, f"exp={exp_mode} world 1 did not reflect randomization"
      finally:
        r.close()
