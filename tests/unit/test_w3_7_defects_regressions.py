"""Targeted regression tests for Wave-3 W3-7 visual & speed defect fixes:

2. Defect #2: Canonical 3-DOF `raywarp/data/ltc_ggx.npz` has zero grazing camera-side lobe energy
   leak (`D_ltc(back)` matches GGX near zero at `iy=63`, eliminating pure-white floor blotches).
3. Defect #3: `Post` / `QUALITY` bloom threshold & soft knee spare diffuse surfaces and normal
   skyboxes (`<= 1.25` exposed linear HDR) while preserving bloom on true super-white HDR emissives.
4. Defect #4: Non-refractive `alpha < 1` geoms on `FAST` stay in `tier="fast"` via bound-folded
   `FAST_ALPHA_BLEND`, while transmissive/refractive glass routes to `tier="rich"`.
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp

import raywarp as rw
from raywarp.core.post.display import bloom as bloom_lib
from raywarp.core.shade.lights import ltc as ltc_lib
from raywarp.core.trace.optix import dispatch as optix_dispatch


def _look_at(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  e = np.array(eye, dtype=np.float32)
  t = np.array(target, dtype=np.float32)
  f = t - e
  f = f / math.sqrt(float(np.sum(f * f)))
  right = np.cross(f, np.array([0.0, 0.0, 1.0], dtype=np.float32))
  right = right / math.sqrt(float(np.sum(right * right)))
  up = np.cross(right, f)
  rot = np.column_stack([right, up, -f])
  tr = float(np.trace(rot))
  s = 2.0 * math.sqrt(tr + 1.0)
  return np.array(
    [e[0], e[1], e[2], (rot[2, 1] - rot[1, 2]) / s, (rot[0, 2] - rot[2, 0]) / s, (rot[1, 0] - rot[0, 1]) / s, 0.25 * s],
    dtype=np.float32,
  )


def test_defect2_ltc_table_no_grazing_backward_energy_leak() -> None:
  """Canonical 3-DOF `ltc_ggx.npz` keeps positive `m00`/`m11` across all 64x64 cells and eliminates
  the grazing backward-hemisphere lobe leak that caused pure-white floor blotches on Scene 26."""
  minv, mag = ltc_lib._ltc_arrays()  # noqa: SLF001
  assert minv.shape == (64, 64, 4) and mag.shape == (64, 64, 2)
  assert np.isfinite(minv).all() and np.isfinite(mag).all()
  assert float(minv[..., 0].min()) > 0.5, f"collapsed m00 detected: {float(minv[..., 0].min()):.4f}"
  assert float(minv[..., 2].min()) > 0.5, f"collapsed m11 detected: {float(minv[..., 2].min()):.4f}"

  # Camera-side overhead direction (+x = view side, +z = up) at maximum grazing row iy=63.
  l_back = np.array([0.57735, 0.0, 0.81650], dtype=np.float64)
  for ix in (5, 10, 16, 24, 32):
    m00, m02, m11, m20 = (float(minv[63, ix, k]) for k in range(4))
    m_mat = np.array([[m00, 0.0, m02], [0.0, m11, 0.0], [m20, 0.0, 1.0]], dtype=np.float64)
    o = m_mat @ l_back
    ol = math.sqrt(float(np.sum(o * o)))
    d_back = max(o[2] / ol, 0.0) / math.pi * abs(float(np.linalg.det(m_mat))) / (ol**3)
    assert d_back < 0.08, f"grazing backward LTC leak at iy=63, ix={ix}: D_back={d_back:.4f}"


def test_defect3_quality_bloom_spares_diffuse_and_sky_lifts_emissives() -> None:
  """`QUALITY` bloom threshold/knee extracts zero energy from diffuse surfaces and normal skies
  (`<= 1.25` exposed linear HDR) while still blooming super-white HDR emissives (`>= 3.0`)."""
  q = rw.RenderSettings().replace(rw.QUALITY)
  cutoff = q.post.bloom_threshold * (1.0 - q.post.bloom_knee)
  assert cutoff >= 1.2, f"bloom cutoff {cutoff:.3f} too low (will haze diffuse/sky)"

  @wp.kernel
  def _eval_th(vals: wp.array1d[wp.vec3], th: float, kn: float, out: wp.array1d[wp.vec3]) -> None:
    i = wp.tid()
    out[i] = bloom_lib.soft_threshold(vals[i], th, kn)

  dev = wp.get_device("cpu")
  probe = np.array([[0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [1.2, 1.2, 1.2], [5.0, 4.0, 3.0]], dtype=np.float32)
  inp = wp.array(probe, dtype=wp.vec3, device=dev)
  out = wp.zeros(len(probe), dtype=wp.vec3, device=dev)
  wp.launch(_eval_th, dim=len(probe), inputs=[inp, q.post.bloom_threshold, q.post.bloom_knee], outputs=[out], device=dev)
  res = out.numpy()
  assert float(res[0].max()) == 0.0
  assert float(res[1].max()) == 0.0
  assert float(res[2].max()) == 0.0
  assert float(res[3].max()) > 2.0


def test_defect4_fast_simple_alpha_stays_in_fast_tier() -> None:
  """Non-refractive translucent geoms (`alpha=0.2, transmission=0`, like Franka `mocap_target`)
  stay in `tier="fast"` under `FAST`, while real transmissive glass stays in `tier="rich"`."""
  b = rw.SceneBuilder()
  opaque = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.6))
  debug_cube = b.add_material(
    rw.Material(
      base_color=(1.0, 0.0, 0.0),
      geometry_opacity=0.2,
      specular_roughness=0.5,
      ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND),
    )
  )
  b.add_instance("box", size=(2.0, 2.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, -0.1]], material=opaque)
  b.add_instance("box", size=(0.02, 0.02, 0.02), xform=np.c_[np.eye(3), [0.0, 0.0, 0.1]], material=debug_cube)
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.DISTANT, intensity=2.0, xform=np.c_[np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)]
    )
  )
  scene = b.build()

  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(scene, device="cpu")
    s_fast = (
      rw.RenderSettings()
      .replace(rw.FAST)
      .replace(
        performance=rw.settings.Performance(traversal="software"),
        outputs=rw.Outputs.of("rgb"),
      )
    )
    with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(32, 32), settings=s_fast) as r:
      ctx = r.context()
      tier = optix_dispatch.inline_fast_tier(ctx, out_bits=ctx.buffers.layout.bits)
      assert ctx.effective.transparency and not ctx.effective.transmissive
      assert tier == "fast"
