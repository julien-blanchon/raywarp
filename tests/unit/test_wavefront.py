"""CPU renders over the features of the pixel programs, and the batch tracer of the light bake."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import warp as wp

import raywarp as rw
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
  m = np.eye(4, dtype=np.float32)
  m[:3, 3] = pos
  return m


def _look_xform(
  pos: tuple[float, float, float],
  target: tuple[float, float, float],
) -> np.ndarray:
  fwd = np.asarray(target, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
  fwd = fwd / math.sqrt(float(fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]))
  world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
  right = np.cross(fwd, world_up)
  right = right / math.sqrt(float(right[0] * right[0] + right[1] * right[1] + right[2] * right[2]))
  up = np.cross(right, fwd)
  xf = np.zeros((3, 4), dtype=np.float32)
  xf[:, :3] = np.stack([right, up, -fwd], axis=1)
  xf[:, 3] = pos
  return xf


def _rich_scene() -> rw.scene.Scene:
  """Bright multi-feature scene: opaque floor, diffuse sphere, metal mirror, clearcoat box,
  translucent BLEND glass pane, solid refractive glass sphere, sun + 2 point lights."""
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.7, 0.7, 0.65), specular_roughness=0.45))
  m_diff = b.add_material(Material(base_color=(0.85, 0.25, 0.2), specular_roughness=0.6))
  m_metal = b.add_material(Material(base_color=(0.9, 0.85, 0.7), base_metalness=1.0, specular_roughness=0.08))
  m_coat = b.add_material(
    Material(
      base_color=(0.2, 0.45, 0.85),
      specular_roughness=0.5,
      coat_weight=1.0,
      coat_roughness=0.05,
    )
  )
  m_glass = b.add_material(
    Material(
      base_color=(0.85, 0.95, 1.0),
      geometry_opacity=0.35,
      specular_roughness=0.05,
      ext=RaywarpExt(alpha_mode=AlphaMode.BLEND),
    )
  )
  m_solid = b.add_material(
    Material(
      base_color=(0.9, 0.98, 0.95),
      specular_roughness=0.05,
      transmission_weight=0.9,
      specular_ior=1.5,
    )
  )

  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(10.0, 10.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((-0.75, 0.2, 0.45)), size=(0.45, 0.45, 0.45), material=m_diff)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((0.75, 0.2, 0.45)), size=(0.45, 0.45, 0.45), material=m_metal)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.9, 0.55)), size=(0.6, 0.2, 0.55), material=m_coat)
  b.add_instance(InstanceKind.BOX, xform=_tx((-0.35, -0.8, 0.5)), size=(0.45, 0.03, 0.4), material=m_glass)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((0.45, -0.75, 0.4)), size=(0.3, 0.3, 0.3), material=m_solid)

  b.add_light(Light.sun((0.4, -0.5, -1.0), illuminance=5.0, color=(1.0, 0.95, 0.9)))
  b.add_light(Light.point((1.8, -1.5, 2.2), intensity=30.0, color=(0.8, 0.9, 1.0)))
  b.add_light(Light.point((-1.8, -1.2, 2.0), intensity=20.0, color=(1.0, 0.85, 0.7)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.2, 1.3), (0.0, 0.0, 0.4)), focal_length=20.0))
  return b.build()


def _opaque_flat_scene() -> rw.scene.Scene:
  """One lit box, no transparent layer."""
  b = SceneBuilder()
  m_box = b.add_material(Material(base_color=(0.8, 0.35, 0.2), specular_roughness=0.9))
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 0.5)), size=(0.65, 0.65, 0.5), material=m_box)
  b.add_light(Light.sun((0.0, 0.3, -1.0), illuminance=4.0, color=(1.0, 1.0, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.0), (0.0, 0.0, 0.5)), focal_length=24.0))
  return b.build()


def _render_wf(
  scene: rw.scene.Scene,
  settings: rw.RenderSettings,
  *,
  nworld: int = 1,
  resolution: tuple[int, int] = (24, 18),
  outputs: tuple[str, ...] = ("hdr", "rgb"),
) -> dict[str, np.ndarray]:
  gpu = rw.upload(scene, device="cpu")
  r = rw.Renderer(gpu, nworld=nworld, resolution=resolution, settings=settings)
  try:
    frame = r.render()
    return {k: getattr(frame, k).numpy().copy() for k in outputs}
  finally:
    r.close()


def test_supersampled_worlds_render_alike():
  """`aa.spp` 2 and 4 on an opaque and on a layered scene: two worlds in the same state render the
  same image."""
  sc = _opaque_flat_scene()

  for spp in (2, 4):
    settings = rw.RenderSettings(
      outputs=rw.Outputs.of("rgb", "hdr", "depth"),
      aa=rw.settings.AntiAliasing(spp=spp),
      shadows=rw.settings.Shadows(enabled=True),
      reflections=rw.settings.Reflections(enabled=False),
      transparency=rw.settings.Transparency(enabled=False),
      gi=rw.settings.GI(enabled=False),
    )
    wide = _render_wf(sc, settings, nworld=2, resolution=(16, 12), outputs=("hdr", "rgb", "depth"))
    assert wide["hdr"].max() > 0.1
    for k in ("hdr", "rgb", "depth"):
      np.testing.assert_array_equal(wide[k][0], wide[k][1])

  rich = _rich_scene()
  rich_spp4 = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr", "depth"),
    aa=rw.settings.AntiAliasing(spp=4),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=True),
    transparency=rw.settings.Transparency(enabled=True, max_layers=4),
    gi=rw.settings.GI(enabled=False),
  )
  rich_out = _render_wf(rich, rich_spp4, nworld=2, resolution=(16, 12), outputs=("hdr", "rgb", "depth"))
  for k in ("rgb", "depth"):
    np.testing.assert_array_equal(rich_out[k][0], rich_out[k][1])
  assert np.isfinite(rich_out["hdr"]).all() and rich_out["hdr"].max() > 0.5


def test_no_lamp_is_lost_among_many():
  """12 lamps with 2 shadow samples each give the sum of the renders of their two halves."""

  def lamps(which: range) -> np.ndarray:
    b = SceneBuilder()
    m_floor = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.8))
    m_box = b.add_material(Material(base_color=(0.8, 0.3, 0.2), specular_roughness=0.6))
    b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(10.0, 10.0, 0.1), material=m_floor)
    b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 0.4)), size=(0.4, 0.4, 0.4), material=m_box)
    for k in which:
      ang = 2.0 * math.pi * k / 12.0
      b.add_light(Light.point((2.0 * math.cos(ang), 2.0 * math.sin(ang), 1.8), intensity=6.0, color=(1.0, 0.95, 0.9)))
    b.add_camera("main", Camera(xform=_look_xform((0.0, -3.2, 1.6), (0.0, 0.0, 0.3)), focal_length=22.0))
    settings = rw.RenderSettings(
      outputs=rw.Outputs.of("hdr"),
      shadows=rw.settings.Shadows(enabled=True, max_casters=None, samples=2),
      reflections=rw.settings.Reflections(enabled=False),
      transparency=rw.settings.Transparency(enabled=False),
      gi=rw.settings.GI(enabled=False),
      exposure=rw.settings.Exposure(mode="manual"),
    ).replace({"lighting.max_exact": None, "lighting.contact_ao": 0.0})
    return _render_wf(b.build(), settings, resolution=(16, 12), outputs=("hdr",))["hdr"]

  every = lamps(range(12))
  assert every.max() > 0.2
  np.testing.assert_allclose(lamps(range(0, 12, 2)) + lamps(range(1, 12, 2)), every, rtol=2e-3, atol=1e-5)


def test_bake_batches_loop_over_more_rays_than_threads(monkeypatch: pytest.MonkeyPatch):
  """The bake's ray batches give the same light with fewer threads than rays."""
  cfg = rw.RenderSettings(outputs=rw.Outputs.of("hdr"), gi=rw.settings.GI(enabled=True, rays=32, max_probes=32))
  wide = _render_wf(_opaque_flat_scene(), cfg, outputs=("hdr",))
  monkeypatch.setattr("raywarp.core.trace.optix.thin_software._BATCH_LAUNCH_CAP", 17)
  narrow = _render_wf(_opaque_flat_scene(), cfg, outputs=("hdr",))
  np.testing.assert_allclose(narrow["hdr"], wide["hdr"], atol=1e-5)


def test_the_software_batch_tracer_compiles_once():
  """Other opaque shapes, lights, settings and outputs compile no batch tracer again."""
  from raywarp.core.trace.optix import thin_software

  gi = rw.settings.GI(enabled=True, bake_updates=1)
  _render_wf(_opaque_flat_scene(), rw.RenderSettings(outputs=rw.Outputs.of("rgb", "hdr"), gi=gi), resolution=(16, 12))
  before = thin_software.software_thin_compile_count()
  assert before > 0
  lit = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr", "depth", "normal"),
    aa=rw.settings.AntiAliasing(spp=2),
    shadows=rw.settings.Shadows(enabled=True, samples=2),
    atmosphere=rw.settings.Atmosphere(color=(0.6, 0.7, 0.8), start=1.0, end=8.0, haze=0.1),
    gi=gi,
  )
  b = SceneBuilder()
  metal = b.add_material(Material(base_color=(0.85, 0.6, 0.2), base_metalness=0.9, specular_roughness=0.1))
  for x, kind in enumerate((InstanceKind.SPHERE, InstanceKind.CAPSULE, InstanceKind.CYLINDER, InstanceKind.ELLIPSOID)):
    b.add_instance(kind, xform=_tx((0.7 * x - 1.0, 0.0, 0.5)), size=(0.2, 0.25, 0.3), material=metal)
  b.add_light(Light.point((1.5, -1.5, 2.0), intensity=25.0))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.0), (0.0, 0.0, 0.5)), focal_length=24.0))
  _render_wf(b.build(), lit, resolution=(16, 12))
  plain = rw.RenderSettings(
    outputs=rw.Outputs.of("depth", "seg"),
    shadows=rw.settings.Shadows(enabled=False),
    gi=rw.settings.GI(enabled=False),
    surfaces=rw.settings.Surfaces(backface_culling=False),
  )
  _render_wf(_opaque_flat_scene(), plain, resolution=(16, 12), outputs=("depth",))
  assert thin_software.software_thin_compile_count() == before


def test_rope_and_cloth_render_together():
  """A rope's capsules and a cloth's triangles render in one scene, each in its color."""
  from raywarp._base.types import ShapeType
  from raywarp.core.pipeline.gpu_scene.deformables import Deformables, Part
  from raywarp.scene.model.types import MaterialId

  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.5, 0.5, 0.5), specular_roughness=0.7))
  m_cloth = b.add_material(Material(base_color=(0.85, 0.25, 0.2), specular_roughness=0.5))
  m_rope = b.add_material(Material(base_color=(0.2, 0.75, 0.3), specular_roughness=0.4))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(8.0, 8.0, 0.1), material=m_floor)
  b.add_light(Light.sun((0.2, -0.4, -1.0), illuminance=4.0, color=(1.0, 0.98, 0.95)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -2.5, 1.1), (0.0, 0.0, 0.45)), focal_length=22.0))
  base_sc = b.build()

  # Dim-2 cloth square on the left + dim-1 rope capsule on the right.
  cloth_v = np.array(
    [[-0.85, 0.0, 0.2], [-0.15, 0.0, 0.2], [-0.15, 0.0, 0.85], [-0.85, 0.0, 0.85]],
    dtype=np.float32,
  )
  rope_v = np.array([[0.35, 0.0, 0.15], [0.55, 0.0, 0.85]], dtype=np.float32)
  verts = np.concatenate([cloth_v, rope_v], axis=0)
  parts = [
    Part(
      dim=2,
      vertadr=0,
      vertnum=4,
      radius=0.02,
      rgba=(0.85, 0.25, 0.2, 1.0),
      material=MaterialId(m_cloth),
      faces=np.array([[0, 1, 2], [0, 2, 3]], np.int32),
      borders=np.array([[0, 1], [1, 2], [2, 3], [3, 0]], np.int32),
    ),
    Part(
      dim=1,
      vertadr=4,
      vertnum=2,
      radius=0.12,
      rgba=(0.2, 0.75, 0.3, 1.0),
      material=MaterialId(m_rope),
      edges=np.array([[0, 1]], np.int32),
    ),
  ]

  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr", "depth", "normal"),
    shadows=rw.settings.Shadows(enabled=True),
    gi=rw.settings.GI(enabled=False),
  )

  gpu = rw.upload(base_sc, device="cpu")
  gpu = dataclasses.replace(
    gpu,
    deformables=Deformables.create(parts, verts, device=wp.get_device("cpu")),
    tables={**gpu.tables, "flex.vert": wp.array(verts[None], dtype=wp.vec3, device="cpu")},
    capabilities=dataclasses.replace(
      gpu.capabilities, shape_types=tuple(sorted({*gpu.capabilities.shape_types, int(ShapeType.FLEX)}))
    ),
  )
  r = rw.Renderer(gpu, nworld=1, resolution=(28, 20), settings=settings)
  try:
    frame = r.render()
    wide = {k: getattr(frame, k).numpy().copy() for k in ("hdr", "rgb", "depth", "normal")}
  finally:
    r.close()
  # Confirm both cloth (left half, reddish) and rope (right half, greenish) were hit and lit.
  assert wide["hdr"].max() > 0.3
  left_hdr = wide["hdr"][0, 0, :, :14, :3]
  right_hdr = wide["hdr"][0, 0, :, 14:, :3]
  assert (left_hdr[..., 0] > left_hdr[..., 1] + 0.1).any()
  assert (right_hdr[..., 1] > right_hdr[..., 0] + 0.1).any()
  for k in ("hdr", "rgb", "depth", "normal"):
    assert np.isfinite(wide[k]).all()
