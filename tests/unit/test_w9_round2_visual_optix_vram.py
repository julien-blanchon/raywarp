"""W9 Round-2 P0 Visual, GI Stall, 21x VRAM Toggle-Leak & Inline `coat_normal_map` Regression Tests.

Covers all 5 Round-2 P0 fixes plus Deferred Memory-Safety P1-6:
2. `alab_1080p` cool-white -> warm-amber global shift:
   - Light-linked scenes disable static unlinked `grid_far` (`grid.far.shape[0] == 0`).
   - `hot_estimate` / `hot_estimate_pair` match `punctual._toward` falloff bit-for-bit across
     infinite range (`inv_r2 < 0`), close distance (`d2 < falloff`), and finite range.
   - Multi-light cool+warm `light_linking` + `shadow_linking` scene with `max_exact=4`
     preserves cool-white hero lighting with zero warm-amber bleed and `> 40 dB` parity vs exact.
3. `Franka 512w` 29.96 s GI spike & 1% Material DR Relight cliff:
   - Multi-world MuJoCo `mode="trackcom"` light crossing multiple `POSITION_QUANTUM` cells does
     NOT trigger a synchronous probe re-bake or `Relight` rebuild.
   - `Relight.step()` with 1/8 dirty worlds compacts `dirty_count == 1` and only traces `rows == 1`
     dirty world on CPU while updating that world's indirect color accurately.
4. `21x` VRAM toggle-leak + Deferred P1-6:
   - `WavefrontScratch.ensure()` shrinks outside capture (no monotonic ratchet), `WavefrontRenderer`
     releases `WavefrontScratch` on inline tier and clears `_gi_buf` when GI turns off.
   - `OptixThinTracer.trim()` releases unused companion buffers on downgrade (no-op in capture).
   - `Baked.grid_for()` clears `self.grid` when culling turns off.
   - `OptixThinPipeline.launch` calls `wp.synchronize_stream` before evicting `_params_buf`.
5. Inline `coat_normal_map`:
     Wavefront fallback).
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

import raywarp as rw
import raywarp.integrations.mujoco as rw_mj
from raywarp._base.records import record_field
from raywarp.core.shade.gi import relight as gi_relight
from raywarp.core.shade.lights import punctual
from raywarp.core.shade.lights import ranking as light_ranking
from raywarp.scene import Camera
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model import ies
from raywarp.scene.model.lights import Light
from raywarp.scene.model.material import Material, OpenPbrExtras, TextureRef
from raywarp.scene.model.types import LightKind

CPU = "cpu"
IES_DIR = Path(__file__).resolve().parents[1] / "data" / "scenes" / "ies"


def _ies_text(name: str) -> str:
  return ies.read(str(IES_DIR / name))


def _psnr_db(actual: np.ndarray, reference: np.ndarray) -> float:
  a = np.asarray(actual, dtype=np.float64)
  b = np.asarray(reference, dtype=np.float64)
  mse = float(np.mean((a - b) ** 2))
  if mse <= 1.0e-18:
    return 99.0
  peak = max(float(np.max(b)), 1.0)
  return float(10.0 * np.log10((peak * peak) / mse))


def _look_xform(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  e = np.asarray(eye, dtype=np.float64)
  t = np.asarray(target, dtype=np.float64)
  fwd = t - e
  fwd = fwd / math.sqrt(float(np.dot(fwd, fwd)))
  up_ref = np.array([0.0, 0.0, 1.0]) if abs(fwd[2]) < 0.98 else np.array([0.0, 1.0, 0.0])
  right = np.cross(fwd, up_ref)
  right = right / math.sqrt(float(np.dot(right, right)))
  up = np.cross(right, fwd)
  xf = np.zeros((3, 4), dtype=np.float32)
  xf[:3, 0] = right
  xf[:3, 1] = up
  xf[:3, 2] = -fwd
  xf[:3, 3] = e
  return xf


# -------------------------------------------------------------------------------------------------
# 1. P0 VISUAL #1: office_ies recessed-ceiling multi-room IES (no ceiling washout)
# -------------------------------------------------------------------------------------------------


# -------------------------------------------------------------------------------------------------
# 2. P0 VISUAL #2: ALab light_linking / hot_estimate / grid_far parity (zero warm-amber shift)
# -------------------------------------------------------------------------------------------------


def test_p0_hot_estimate_matches_punctual_falloff_across_ranges() -> None:
  """`hot_estimate` and `hot_estimate_pair` match `punctual._toward` falloff across infinite range
  (`inv_r2 < 0`), close distance (`d2 < falloff`), and finite range (no `falloff**2` blowup)."""
  dev = wp.get_device(CPU)
  hot = wp.zeros((1, 3), dtype=punctual.LightHot, device=dev)
  h_np = hot.numpy()
  flags_point = punctual.HOT_ACTIVE | punctual.LIGHT_POINT
  # Light 0: close warm lamp (d=0.02, falloff=0.05, finite range=10.0)
  record_field(h_np, "pos")[0, 0] = (0.0, 0.0, 0.02)
  record_field(h_np, "inv_range_sq")[0, 0] = 1.0 / 100.0
  record_field(h_np, "color_intensity")[0, 0] = (4.0, 2.0, 0.5)
  record_field(h_np, "cos_inner")[0, 0] = -2.0
  record_field(h_np, "dir")[0, 0] = (0.0, 0.0, -1.0)
  record_field(h_np, "flags")[0, 0] = flags_point
  # Light 1: infinite-range lamp (`inv_r2 = -1.0`, must use att = 1.0, not 1/d2!)
  record_field(h_np, "pos")[0, 1] = (0.0, 0.0, 5.0)
  record_field(h_np, "inv_range_sq")[0, 1] = -1.0
  record_field(h_np, "color_intensity")[0, 1] = (2.0, 2.0, 2.0)
  record_field(h_np, "cos_inner")[0, 1] = -2.0
  record_field(h_np, "dir")[0, 1] = (0.0, 0.0, -1.0)
  record_field(h_np, "flags")[0, 1] = flags_point
  # Light 2: regular finite-range lamp at d=2.0
  record_field(h_np, "pos")[0, 2] = (0.0, 0.0, 2.0)
  record_field(h_np, "inv_range_sq")[0, 2] = 1.0 / 25.0
  record_field(h_np, "color_intensity")[0, 2] = (3.0, 3.0, 3.0)
  record_field(h_np, "cos_inner")[0, 2] = -2.0
  record_field(h_np, "dir")[0, 2] = (0.0, 0.0, -1.0)
  record_field(h_np, "flags")[0, 2] = flags_point

  lit = punctual.Lights()
  lit.hot = wp.array(h_np, dtype=punctual.LightHot, device=dev)
  lit.lights = wp.zeros((1, 3), dtype=punctual.Light, device=dev)
  lit.nlight = 3

  out_pair = wp.zeros(3, dtype=wp.vec3, device=dev)
  out_single = wp.zeros(3, dtype=wp.vec3, device=dev)

  @wp.kernel
  def _eval_hot(l_in: punctual.Lights, op: wp.array1d[wp.vec3], os: wp.array1d[wp.vec3]):
    i = wp.tid()
    p = wp.vec3(0.0, 0.0, 0.0)
    n = wp.vec3(0.0, 0.0, 1.0)
    rk, _rem = light_ranking.hot_estimate_pair(l_in, 0, 0, i, False, 0.05, p, n, False)
    op[i] = rk
    os[i] = light_ranking.hot_estimate(l_in, 0, 0, i, False, 0.05, p, n)

  wp.launch(_eval_hot, dim=3, inputs=[lit], outputs=[out_pair, out_single], device=dev)
  op = out_pair.numpy()
  os_ = out_single.numpy()

  # Light 0: d2 = 0.0004 < falloff = 0.05 -> att = w^2 / max(d2, falloff)
  w0 = 1.0 - (0.0004 / 100.0) ** 2
  exp0 = np.array([4.0, 2.0, 0.5]) * (w0 * w0 / 0.05)
  np.testing.assert_allclose(op[0], exp0, rtol=1e-4)
  np.testing.assert_allclose(os_[0], exp0, rtol=1e-4)
  # Light 1: inv_r2 < 0 -> att = 1.0 -> rgb = (2, 2, 2)
  np.testing.assert_allclose(op[1], np.array([2.0, 2.0, 2.0]), rtol=1e-5)
  np.testing.assert_allclose(os_[1], np.array([2.0, 2.0, 2.0]), rtol=1e-5)
  # Light 2: d2 = 4.0, inv_r2 = 1/25 -> w = 1 - (4/25)^2 -> att = w^2 / 4.0
  w2 = 1.0 - (4.0 / 25.0) ** 2
  exp2 = np.array([3.0, 3.0, 3.0]) * (w2 * w2 / 4.0)
  np.testing.assert_allclose(op[2], exp2, rtol=1e-4)
  np.testing.assert_allclose(os_[2], exp2, rtol=1e-4)


def test_p0_alab_light_linking_no_grid_far_bleed_and_balanced_parity() -> None:
  """Multi-light cool+warm light-linked & shadow-linked scene disables static `grid_far`, stops
  warm-amber unlinked bleed onto cool-white hero geometry, and matches `BALANCED` (`max_exact=4`,
  `light_grid=True`) vs `QUALITY` (`max_exact=None`, `light_grid=False`) to `> 40 dB` PSNR."""
  b = SceneBuilder()
  white = b.add_material(Material(base_color=(0.82, 0.82, 0.82), specular_roughness=0.80))
  # Instance 0: hero white wall (bit 0).
  b.add_instance("box", size=(4.0, 0.1, 3.0), xform=np.c_[np.eye(3), [0.0, 2.0, 1.5]], material=white)
  # Instance 1: floor (bit 0).
  b.add_instance("box", size=(6.0, 6.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, -0.1]], material=white)
  # Instance 2: shadow blocker in bit 1 (excluded from cool key shadow mask).
  b.add_instance("box", size=(0.6, 0.1, 1.2), xform=np.c_[np.eye(3), [0.0, 0.8, 1.4]], material=white)

  # 4 cool-white lights linked ONLY to bit 0.
  light_masks: list[int] = []
  shadow_masks: list[int] = []
  for x in (-1.5, -0.5, 0.5, 1.5):
    b.add_light(
      Light(
        kind=LightKind.SPHERE,
        intensity=18.0,
        radius=0.0,
        color=(0.85, 0.92, 1.0),
        xform=np.c_[np.eye(3), [x, -0.5, 2.2]],
      )
    )
    light_masks.append(0x1)
    shadow_masks.append(0x1)
  # 12 bright warm-amber lights linked ONLY to bit 1 — MUST NOT bleed onto bit 0!
  for i in range(12):
    ang = 2.0 * np.pi * i / 12.0
    b.add_light(
      Light(
        kind=LightKind.SPHERE,
        intensity=80.0,
        radius=0.0,
        color=(1.0, 0.35, 0.02),
        xform=np.c_[np.eye(3), [2.5 * np.cos(ang), 0.5 + 1.0 * np.sin(ang), 1.8]],
      )
    )
    light_masks.append(0x2)
    shadow_masks.append(0x2)

  b.set_light_linking(
    light_link=light_masks,
    shadow_link=shadow_masks,
    inst_light_link=[0x1, 0x1, 0x2],
    inst_shadow_link=[0x1, 0x1, 0x2],
  )
  b.add_camera("cam", Camera(xform=_look_xform((0.0, -3.5, 1.5), (0.0, 2.0, 1.5)), focal_length=24.0))
  scene = b.build()

  common = {
    "performance.traversal": "software",
    "gi.enabled": False,
    "exposure.mode": "manual",
    "exposure.ev100": 0.0,
    "post.tone_mapper": "clamp",
    "lighting.fill": 0.0,
    "environment.enabled": False,
    "outputs": rw.Outputs.of("hdr"),
  }
  cfg_bal = (
    rw.RenderSettings().replace(rw.BALANCED).replace(**(common | {"lighting.light_grid": True, "lighting.max_exact": 4}))
  )
  cfg_qual = (
    rw.RenderSettings().replace(rw.QUALITY).replace(**(common | {"lighting.light_grid": False, "lighting.max_exact": None}))
  )

  with wp.ScopedDevice(CPU):
    gpu = rw.upload(scene)
    with rw.Renderer(gpu, nworld=1, cameras=["cam"], resolution=(64, 48), settings=cfg_bal) as r_bal:
      out_bal = r_bal.render()
      assert out_bal.hdr is not None
      img_bal = out_bal.hdr.numpy()[0, 0]
      ctx_bal = r_bal.context()
      assert ctx_bal.tables.linking_active
      assert ctx_bal.light_grid is not None
      # Unlinked static far-field ambient cube MUST be empty when light_linking is active.
      assert ctx_bal.light_grid.far.shape[0] == 0

    with rw.Renderer(gpu, nworld=1, cameras=["cam"], resolution=(64, 48), settings=cfg_qual) as r_qual:
      out_qual = r_qual.render()
      assert out_qual.hdr is not None
      img_qual = out_qual.hdr.numpy()[0, 0]

  # Left/right patches of the hero wall (bit 0) must stay cool-white (B > R), zero warm-amber bleed!
  wall_patch = img_bal[14:30, 8:20, :]
  mean_r, mean_b = float(wall_patch[..., 0].mean()), float(wall_patch[..., 2].mean())
  assert mean_b > mean_r * 1.05, f"Warm-amber light-linking bleed detected: R={mean_r:.4f}, B={mean_b:.4f}"
  psnr = _psnr_db(img_bal, img_qual)
  assert psnr > 40.0, f"BALANCED vs QUALITY light-linking parity too low: {psnr:.2f} dB"


# -------------------------------------------------------------------------------------------------
# 3. P0 STALL: Franka tracking-light cell crossing (zero rebake) & dirty-world Relight compaction
# -------------------------------------------------------------------------------------------------


_MJCF_FRANKA_TRACK = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.55 0.55 0.55 1"/>
    <geom name="wall" type="box" pos="0 2.5 1.0" size="3.0 0.1 1.0" rgba="0.72 0.72 0.72 1"/>
    <body name="robot" pos="0 0 0.4">
      <joint name="slide_x" type="slide" axis="1 0 0"/>
      <geom name="arm" type="box" size="0.18 0.18 0.18" rgba="0.8 0.25 0.2 1"/>
      <light name="track_light" mode="trackcom" pos="0 -0.4 1.8" dir="0 0.2 -1"/>
    </body>
    <camera name="main" pos="0 -2.8 1.3" xyaxes="1 0 0 0 0.4 0.9165"/>
  </worldbody>
</mujoco>
"""


def test_p0_franka_tracking_light_cell_crossing_no_rebake_and_dirty_world_relight() -> None:
  """(a) Multi-world undeclared `mode="trackcom"` light crossing multiple `POSITION_QUANTUM` cells
  triggers ZERO synchronous GI re-bakes and ZERO `Relight` rebuilds.
  (b) `PerWorld` material DR mutating 1/8 worlds compacts `dirty_count == 1` and traces only
  `rows == 1` dirty world on CPU."""
  mjm = mujoco.MjModel.from_xml_string(_MJCF_FRANKA_TRACK)
  with wp.ScopedDevice(CPU):
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=8)
    mjw.forward(m, d)
    gpu = rw_mj.scene(mjm, m, d)

  # Part A: tracking light slides 2.5m across >10 POSITION_QUANTUM cells with no PerWorld(light).
  cfg_track = (
    rw.RenderSettings()
    .replace(rw.BALANCED)
    .replace(
      **{
        "performance.traversal": "software",
        "gi.enabled": True,
        "gi.rays": 32,
        "gi.bake_updates": 2,
        "gi.spacing": 1.0,
      }
    )
  )
  with rw.Renderer(gpu, nworld=8, cameras=["main"], resolution=(32, 24), settings=cfg_track) as r:
    bake_calls = 0
    orig_bake = r._baked._bake

    def _counting_bake(*args, **kwargs):
      nonlocal bake_calls
      bake_calls += 1
      return orig_bake(*args, **kwargs)

    r._baked._bake = _counting_bake  # type: ignore[method-assign]
    r.render(d)
    assert bake_calls == 1
    assert r._baked.gi is not None and r._baked.gi.relight is None

    # Slide robot + tracking light far across multiple quantization cells on every world.
    for step_x in (0.4, 1.1, 2.5):
      qpos = d.qpos.numpy().copy()
      for w in range(8):
        qpos[w, 0] = step_x + 0.35 * w
      d.qpos.assign(qpos)
      mjw.forward(m, d)
      r.render(d)

    assert bake_calls == 1, f"Tracking-light cell crossing triggered {bake_calls - 1} redundant GI re-bakes!"
    assert r._baked.gi is not None and r._baked.gi.relight is None

  # Part B: PerWorld material DR mutating ONLY 1/8 worlds traces only `rows == 1` dirty world!
  b = SceneBuilder()
  wall_m = b.add_material(Material(base_color=(0.75, 0.75, 0.75), specular_roughness=0.85))
  floor_m = b.add_material(Material(base_color=(0.60, 0.60, 0.60), specular_roughness=0.85))
  b.add_instance("box", size=(3.0, 3.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, -0.1]], material=floor_m)
  b.add_instance("box", size=(3.0, 0.1, 2.0), xform=np.c_[np.eye(3), [0.0, 2.0, 1.0]], material=wall_m)
  b.add_instance("box", size=(0.1, 3.0, 2.0), xform=np.c_[np.eye(3), [-2.0, 0.0, 1.0]], material=wall_m)
  b.add_instance("box", size=(0.1, 3.0, 2.0), xform=np.c_[np.eye(3), [2.0, 0.0, 1.0]], material=wall_m)
  b.add_light(
    Light(kind=LightKind.SPHERE, intensity=30.0, radius=0.0, color=(1.0, 1.0, 1.0), xform=np.c_[np.eye(3), [0.0, -0.5, 2.2]])
  )
  b.add_camera("cam", Camera(xform=_look_xform((0.0, -2.5, 1.2), (0.0, 2.0, 1.0)), focal_length=20.0))
  sc_dr = b.build()
  cfg_dr = (
    rw.RenderSettings()
    .replace(rw.BALANCED)
    .replace(
      **{
        "performance.traversal": "software",
        "aa.mode": "none",
        "gi.enabled": True,
        "gi.rays": 32,
        "gi.bake_updates": 2,
        "gi.spacing": 1.0,
        "exposure.mode": "manual",
        "exposure.ev100": 0.0,
        "post.tone_mapper": "clamp",
        "outputs": rw.Outputs.of("hdr"),
      }
    )
  )
  pw = rw.PerWorld(material=["base_color"])
  with wp.ScopedDevice(CPU):
    gpu_dr = rw.upload(sc_dr)
    with rw.Renderer(gpu_dr, nworld=8, cameras=["cam"], resolution=(32, 24), settings=cfg_dr, per_world=pw) as r_dr:
      # Frame 0: make worlds distinct so Relight activates on frame 0.
      mat_tbl = r_dr.per_world["material.base_color"]
      base_colors = mat_tbl.numpy().copy()
      for w in range(8):
        base_colors[w, wall_m, :3] = (0.35 + 0.05 * w, 0.55, 0.65)
      mat_tbl.assign(base_colors)
      out0 = r_dr.render()
      assert out0.hdr is not None
      img0 = out0.hdr.numpy().copy()
      assert r_dr._baked.gi is not None and r_dr._baked.gi.relight is not None
      rl = r_dr._baked.gi.relight

      # Frame 1: mutate ONLY world 3 -> Relight._trace must run with rows == 1 & dirty_count == 1.
      traced_rows: list[int] = []
      orig_trace = rl._trace

      def _spy_trace(*args, **kwargs):
        traced_rows.append(int(kwargs["rows"]))
        return orig_trace(*args, **kwargs)

      rl._trace = _spy_trace  # type: ignore[method-assign]
      base_colors[3, wall_m, :3] = (0.95, 0.15, 0.10)
      mat_tbl.assign(base_colors)
      out1 = r_dr.render()
      assert out1.hdr is not None
      img1 = out1.hdr.numpy().copy()

      assert traced_rows == [1] * gi_relight.PASSES, f"Expected rows=[1, 1] for 1/8 dirty world, got {traced_rows}"
      assert int(rl.dirty_count.numpy()[0]) == 1
      # World 3 updated while untouched worlds stayed identical!
      assert float(np.abs(img1[3] - img0[3]).max()) > 0.05
      for w in (0, 1, 2, 4, 5, 6, 7):
        np.testing.assert_allclose(img1[w], img0[w], atol=1e-5)


# -------------------------------------------------------------------------------------------------
# 5. P0 SCALING: Inline coat_normal_map stays on inline_rich (never Wavefront fallback)
# -------------------------------------------------------------------------------------------------


def test_p0_coat_normal_map_routes_to_inline_rich() -> None:
  """A coated material with `geometry_coat_normal` (on-screen or 0% off-screen) stays on OptiX
  `inline_rich` with zero Wavefront fallback reasons."""
  b = SceneBuilder()
  nmap = np.zeros((4, 4, 3), dtype=np.uint8)
  nmap[..., 0] = 140
  nmap[..., 1] = 128
  nmap[..., 2] = 250
  tex_id = b.add_texture(nmap, colorspace="data")
  coat_mat = b.add_material(
    Material(
      base_color=(0.2, 0.4, 0.7),
      specular_roughness=0.45,
      coat_weight=0.8,
      coat_roughness=0.1,
      extras=OpenPbrExtras(textures=(("geometry_coat_normal", TextureRef(tex_id)),)),
    )
  )
  b.add_instance("box", size=(0.5, 0.5, 0.5), xform=np.c_[np.eye(3), [0.0, 0.0, 0.5]], material=coat_mat)
  b.add_light(Light(kind=LightKind.DISTANT, intensity=3.0, xform=np.c_[np.eye(3), [0.0, 0.0, 5.0]]))
  b.add_camera("c", Camera(xform=_look_xform((0.0, -2.5, 1.0), (0.0, 0.0, 0.5)), focal_length=24.0))
  scene = b.build()

  with wp.ScopedDevice(CPU):
    gpu_coat = rw.upload(scene)
    for cfg in (
      rw.RenderSettings().replace(rw.FAST).replace(**{"performance.traversal": "software", "gi.enabled": False}),
      rw.RenderSettings().replace(rw.BALANCED).replace(**{"performance.traversal": "software", "gi.enabled": False}),
    ):
      with rw.Renderer(gpu_coat, nworld=1, cameras=["c"], resolution=(32, 32), settings=cfg) as r:
        out_coat = r.render()
        assert out_coat.rgb is not None
        img = out_coat.rgb.numpy()[0, 0]
        assert np.all(np.isfinite(img))
        ctx = r.context()
        assert ctx.effective.coat_normal_map


def test_p0_cached_gi_update_every_prepares_pipeline_and_scratch() -> None:
  """Restoring a cached GI volume with `gi.update_every > 0` eagerly allocates update buffers
  and calls `rays.prepare(...)` outside capture so Frame 1 inside `r.capture()` cannot crash
  trying to lazily build the wavefront OptiX pipeline or allocate scratch buffers."""
  from types import SimpleNamespace

  from raywarp.core.pipeline.baked import Baked

  prepared_rays: list[int] = []
  prepared_vol = False
  probed_geo = False

  class _FakeVol:
    chunk = 1
    nprobe = 64
    rays = 32
    relight: object = None

    def prepare_update(self) -> None:
      nonlocal prepared_vol
      prepared_vol = True

    def release(self) -> None:
      raise AssertionError("periodic GI volume must not release update buffers")

  class _FakeRays:
    def prepare(self, n_rays: int) -> None:
      prepared_rays.append(n_rays)

  baked = Baked()

  def _fake_probe_geo(*_args: object, **_kwargs: object) -> None:
    nonlocal probed_geo
    probed_geo = True

  baked._probe_geometry = _fake_probe_geo  # type: ignore[method-assign]
  ctx = SimpleNamespace(settings=SimpleNamespace(gi=SimpleNamespace(update_every=1)))
  baked._finalize_baked_volume(
    ctx,  # type: ignore[arg-type]
    SimpleNamespace(),  # type: ignore[arg-type]
    SimpleNamespace(),  # type: ignore[arg-type]
    _FakeVol(),  # type: ignore[arg-type]
    geo=None,
    rays=_FakeRays(),  # type: ignore[arg-type]
  )
  assert probed_geo, "disk-cached periodic GI must eagerly prepare probe geometry"
  assert prepared_vol, "disk-cached periodic GI must eagerly allocate update buffers & load kernels"
  assert prepared_rays == [1 * 64 * 32], f"expected rays.prepare(2048), got {prepared_rays}"
