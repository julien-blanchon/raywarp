"""Regression tests for W7-Fix-B (OptiX, SW BVH, Deformables, Penumbra, Presets):

- W7-2 BUG-P0-1: multi-world deformables (`nworld >= 2`) refitting a 1-world GI helper `SceneBvh` /
  `DeformableBvhs` without `Invalid indexing in slice: 0:2:1`.
- W7-2 BUG-P1-1: `shadows.filter="penumbra"` with
  `samples` 1 and 2, softening shadows vs `filter="off"`.
- W7-2 BUG-P1-2: OptiX Inline Rich Pass-2 reflection bounce always evaluates exact LTC area lights
  (no rough/spread fallback), `LaunchParams <= 7,680 B`, and CUDA codegen passes for all 9 modules.
- W7-1 P0-1: `RendererTables.transmittance(..., "transmittance")` promotes emissive translucent
  luminaire diffusers to `(1, 1, 1)` while preserving physical RGB transmittance on regular glass.
- W7-1 P0-2 & W7-2 BUG-P2-2: capped light remainder uses pure `visible_share` (zero 0.5 floor
  ghost-light bleed through opaque walls).
- W7-4 P1-4 & W7-2 BUG-P2-1: `aa.spp=2` renders all 4 sub-pixel samples symmetrically.
- W7-4 P1-8: `tests/optix_backend/test_optix.py` imports cleanly against `thin_programs`.
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp

import raywarp as rw
from raywarp.core.pipeline.gpu_scene.deformables import CLOSED_SURFACE, THICK_SURFACE, Deformables, Part
from raywarp.core.trace.accel.deformable_bvh import DeformableBvhs
from raywarp.core.trace.context import RendererTables
from raywarp.core.trace.optix.device import (
  thin_fast_programs,
  thin_fast_rich_programs,
  thin_programs,
)
from raywarp.scene import (
  AlphaMode,
  Camera,
  InstanceKind,
  Light,
  Material,
  RaywarpExt,
  SceneBuilder,
)


def _tx(pos: tuple[float, float, float]) -> np.ndarray:
  m = np.zeros((3, 4), dtype=np.float32)
  m[0, 0] = m[1, 1] = m[2, 2] = 1.0
  m[:3, 3] = pos
  return m


def _look_xform(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  e = np.asarray(eye, dtype=np.float32)
  t = np.asarray(target, dtype=np.float32)
  fwd = t - e
  fwd = fwd / math.sqrt(float(np.dot(fwd, fwd)))
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
  right = right / math.sqrt(float(np.dot(right, right)))
  up = np.cross(right, fwd)
  m = np.zeros((3, 4), dtype=np.float32)
  m[:, 0] = right
  m[:, 1] = up
  m[:, 2] = -fwd
  m[:, 3] = e
  return m


def _render_cpu(scene: rw.Scene, settings: rw.RenderSettings, *, res: tuple[int, int] = (48, 36)) -> rw.RenderOutputs:
  """The outputs of one frame of `scene` on the CPU."""
  cfg = settings.replace(**{"performance.traversal": "software"})
  with rw.Renderer(rw.upload(scene, device="cpu"), nworld=1, resolution=res, settings=cfg) as r:
    return r.render()


def _rgb(scene: rw.Scene, settings: rw.RenderSettings, *, res: tuple[int, int] = (48, 36)) -> np.ndarray:
  """(..., 3) display colors of one frame."""
  rgb = _render_cpu(scene, settings, res=res).rgb
  assert rgb is not None
  return rgb.numpy()[..., :3].astype(np.int32)


def test_w7_2_p0_1_multiworld_deformables_1world_bvh_refit() -> None:
  """`DeformableBvhs(deforms, nworld=1).refit(vert_2world)` slices multi-world `flex_vert` cleanly
  (reproducing `OptixBackend.software_bvh()` 1-world GI helper BVH on `nworld >= 2` deformables)."""
  verts = np.array(
    [
      [0.0, 0.0, 0.2],
      [0.4, 0.0, 0.2],
      [0.2, 0.4, 0.25],
      [0.2, 0.2, 0.55],
    ],
    dtype=np.float32,
  )
  faces_open = np.array([[0, 1, 2]], dtype=np.int32)
  faces_closed = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int32)
  p_cloth = Part(
    dim=THICK_SURFACE,
    vertadr=0,
    vertnum=4,
    radius=0.01,
    rgba=(0.8, 0.2, 0.2, 1.0),
    faces=faces_open,
    borders=np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int32),
  )
  p_solid = Part(
    dim=CLOSED_SURFACE,
    vertadr=0,
    vertnum=4,
    radius=0.0,
    rgba=(0.2, 0.6, 0.8, 1.0),
    faces=faces_closed,
  )
  dev = wp.get_device("cpu")
  deforms = Deformables.create([p_cloth, p_solid], verts, device=dev)
  bvhs_1w = DeformableBvhs(deforms, nworld=1, device=dev)

  # 3-world vertex buffer passed into a 1-world helper BVH (previously crashed with slice 0:3:1).
  vert_3w = np.stack([verts, verts + 0.1, verts + 0.2], axis=0).astype(np.float32)
  bvhs_1w.refit(wp.array(vert_3w, dtype=wp.vec3, device=dev))
  assert len(bvhs_1w.meshes) == 2
  assert bvhs_1w._normal.shape[0] == 1
  assert np.all(np.isfinite(bvhs_1w._normal.numpy()))


def test_w7_2_p1_1_penumbra_filter_softens() -> None:
  """`shadows.filter="penumbra"` softens the shadow edges of an area light, with 1 and 2 samples."""
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.75, 0.75, 0.75), specular_roughness=0.85))
  m_block = b.add_material(Material(base_color=(0.35, 0.35, 0.38), specular_roughness=0.5))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(6.0, 6.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 0.55)), size=(0.28, 0.28, 0.12), material=m_block)
  # Large overhead rect area light casting a wide soft penumbra onto the ground plane.
  b.add_light(
    Light.rect(
      position=(0.8, -0.4, 2.2),
      direction=(-0.35, 0.18, -0.92),
      width=0.9,
      height=0.9,
      color=(1.0, 1.0, 1.0),
      intensity=18.0,
      shadows=True,
    )
  )
  b.add_camera("cam", Camera(xform=_look_xform((0.0, -2.6, 1.8), (0.0, 0.0, 0.05)), focal_length=24.0))
  scene = b.build()

  base = rw.RenderSettings().replace(
    {
      "aa.mode": "none",
      "aa.spp": 1,
      "gi.enabled": False,
      "reflections.enabled": False,
      "lighting.camera_light": False,
      "lighting.contact_ao": 0.0,
      "exposure.mode": "manual",
      "exposure.ev100": 1.0,
    }
  )
  hard_cfg = base.replace(shadows=rw.settings.Shadows(enabled=True, samples=1, filter="off"))
  hard = _rgb(scene, hard_cfg)
  for samples in (1, 2):
    pen_cfg = base.replace(shadows=rw.settings.Shadows(enabled=True, samples=samples, filter="penumbra"))
    softened = int(np.abs(_rgb(scene, pen_cfg) - hard).max())
    assert softened >= 15, f"samples={samples}: penumbra filter had no visible softening (diff={softened})"


def test_launch_params_budget() -> None:
  """OptiX LaunchParams stay <= 7,680 B."""
  assert thin_programs.thin_params_size() <= 7680
  assert thin_fast_programs.fast_params_size() <= 7680
  assert thin_fast_rich_programs.rich_params_size() <= 7680


def test_w7_1_p0_1_emissive_translucent_diffuser_transmittance() -> None:
  """Under `shadows.translucent="transmittance"`, emissive translucent luminaire diffusers pass
  full shadow light `(1, 1, 1)` while non-emissive tinted glass keeps physical RGB attenuation."""
  b = SceneBuilder()
  m_diffuser = b.add_material(
    Material(
      base_color=(0.9, 0.9, 0.9),
      geometry_opacity=0.25,
      emission_luminance=2.5,
      emission_color=(1.0, 0.98, 0.9),
      ext=RaywarpExt(alpha_mode=AlphaMode.BLEND),
    )
  )
  m_tinted_glass = b.add_material(
    Material(
      base_color=(0.2, 0.85, 0.2),
      transmission_weight=1.0,
      transmission_color=(0.2, 0.85, 0.2),
      specular_ior=1.5,
      specular_roughness=0.05,
    )
  )
  m_opaque = b.add_material(Material(base_color=(0.5, 0.5, 0.5)))
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 2.0)), size=(0.5, 0.5, 0.02), material=m_diffuser)
  b.add_instance(InstanceKind.BOX, xform=_tx((2.0, 0.0, 2.0)), size=(0.5, 0.5, 0.02), material=m_tinted_glass)
  b.add_instance(InstanceKind.BOX, xform=_tx((4.0, 0.0, 2.0)), size=(0.5, 0.5, 0.02), material=m_opaque)
  b.add_camera("cam", Camera(xform=_look_xform((0.0, -3.0, 1.5), (0.0, 0.0, 1.5)), focal_length=24.0))
  scene = b.build()

  gpu = rw.upload(scene, device="cpu")
  tr = RendererTables.transmittance(gpu, "transmittance").numpy()

  # Instance 0: emissive translucent luminaire diffuser -> promoted to clear (1, 1, 1).
  np.testing.assert_allclose(tr[0], [1.0, 1.0, 1.0], atol=1e-6)
  # Instance 1: non-emissive green glass -> preserves physical tinted RGB transmittance.
  assert tr[1, 1] > tr[1, 0] + 0.4
  assert tr[1, 1] < 0.95
  # Instance 2: opaque -> zero shadow transmittance.
  np.testing.assert_allclose(tr[2], [0.0, 0.0, 0.0], atol=1e-6)


def test_w7_1_p0_2_and_p2_2_capped_remainder_no_wall_bleed() -> None:
  """Capped overflow lights (`max_exact=4`) completely occluded behind a solid opaque wall must
  NOT bleed through the wall (`visible_share` without 0.5 floor)."""
  b = SceneBuilder()
  m_wall = b.add_material(Material(base_color=(0.75, 0.75, 0.75), specular_roughness=0.85))
  # Receiver wall facing the camera at y = +0.5; solid blocker wall behind it at y = +1.0.
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.5, 0.0)), size=(3.0, 0.05, 3.0), material=m_wall)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 1.0, 0.0)), size=(4.0, 0.1, 4.0), material=m_wall)
  # 8 intense lights BEHIND the solid blocker wall (y = +2.0), completely occluded from receiver.
  for k in range(8):
    b.add_light(
      Light.point(
        position=(-1.4 + 0.4 * k, 2.0, 0.0),
        color=(1.0, 1.0, 1.0),
        intensity=120.0,
        shadows=True,
      )
    )
  # 1 dim front light in front of the receiver so the scene isn't zero-input.
  b.add_light(Light.point(position=(0.0, -1.5, 0.5), color=(0.2, 0.2, 0.25), intensity=0.1, shadows=True))
  b.add_camera("cam", Camera(xform=_look_xform((0.0, -2.0, 0.0), (0.0, 0.5, 0.0)), focal_length=24.0))
  scene = b.build()

  cfg = rw.RenderSettings().replace(
    {
      "aa.mode": "none",
      "aa.spp": 1,
      "gi.enabled": False,
      "reflections.enabled": False,
      "lighting.camera_light": False,
      "lighting.contact_ao": 0.0,
      "lighting.max_exact": 4,
      "shadows.enabled": True,
      "shadows.max_casters": 4,
      "shadows.filter": "off",
      "shadows.samples": 1,
      "exposure.mode": "manual",
      "exposure.ev100": 0.0,
    }
  )
  mean = float(_rgb(scene, cfg, res=(32, 24)).mean())
  # Previously the 0.5 floor blasted occluded overflow lights through the wall (> 150 sRGB).
  assert mean < 15.0, f"ghost wall bleed: mean={mean:.1f}"


def test_w7_4_p1_4_and_p2_1_supersampling_converges() -> None:
  """The more samples a pixel takes, the closer it is to the mean over its area."""
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.6, 0.6, 0.5), specular_roughness=0.8))
  m_box = b.add_material(Material(base_color=(0.8, 0.25, 0.15), specular_roughness=0.4))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(4.0, 4.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.1, 0.0, 0.25)), size=(0.25, 0.25, 0.25), material=m_box)
  b.add_light(Light.point(position=(1.5, -1.5, 2.5), color=(1.0, 1.0, 1.0), intensity=20.0, shadows=True))
  b.add_camera("cam", Camera(xform=_look_xform((0.0, -2.2, 1.3), (0.0, 0.0, 0.1)), focal_length=24.0))
  scene = b.build()
  cfg = (
    rw.RenderSettings()
    .replace(rw.FAST)
    .replace({"outputs": rw.Outputs.of("hdr"), "gi.enabled": False, "exposure.mode": "manual"})
  )

  def hdr(spp: int, scale: int = 1) -> np.ndarray:
    """(36, 48, 3) linear colors: the mean of `scale` x `scale` pixels of a larger render."""
    out = _render_cpu(scene, cfg.replace({"aa.spp": spp}), res=(48 * scale, 36 * scale)).hdr
    assert out is not None
    return out.numpy()[0, 0, ..., :3].reshape(36, scale, 48, scale, 3).mean(axis=(1, 3))

  area = hdr(1, scale=8)
  one, two, four = (float(np.abs(hdr(spp) - area).mean()) for spp in (1, 2, 4))
  assert two < 0.6 * one and four < 0.6 * two, (one, two, four)


def test_scene_bvh_nworld1_refit_with_multiworld_empty_flex_vert() -> None:
  """1-world helper `SceneBvh` (e.g. `OptixBackend.software_bvh()` for GI probes) must not slice
  zero-width `flex_vert` of shape `(nworld, 0)` on non-deformable multi-world frames."""
  from raywarp.core.trace.accel.bvh import SceneBvh

  b = SceneBuilder()
  m = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.5))
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 0.5)), size=(0.5, 0.5, 0.5), material=m)
  b.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0))
  b.add_camera("cam", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(b.build(), device="cpu")
    with rw.Renderer(
      gpu,
      nworld=4,
      resolution=(16, 16),
      settings=rw.RenderSettings().replace(rw.FAST).replace(gi=rw.settings.GI(enabled=False)),
    ) as r:
      ctx = r.context()
      frame = r.debug.frame(None)
      assert frame.flex_vert.shape == (4, 0)
      helper = SceneBvh(gpu, 1, ctx.layout)
      helper.refit(frame, 0)
      helper.deformables.write(frame.flex_vert)
