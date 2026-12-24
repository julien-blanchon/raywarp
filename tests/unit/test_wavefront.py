"""CPU renders over the features of the pixel programs, and the batch tracer of the light bake."""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace
from typing import Literal

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.kernels import wf_common
from raywarp.core.kernels.abi.features import Features
from raywarp.core.trace.optix import launch
from raywarp.core.trace.optix.device import thin_programs
from raywarp.core.trace.optix.device.program_module import HIT_PROGRAMS
from raywarp.core.trace.rays import primary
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
  """Simple opaque non-layered scene with crisp silhouette edges against the background for
  exact AA multisampling parity and non-layered material table coverage."""
  b = SceneBuilder()
  m_box = b.add_material(Material(base_color=(0.8, 0.35, 0.2), specular_roughness=0.9))
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 0.5)), size=(0.65, 0.65, 0.5), material=m_box)
  b.add_light(Light.sun((0.0, 0.3, -1.0), illuminance=4.0, color=(1.0, 1.0, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.0), (0.0, 0.0, 0.5)), focal_length=24.0))
  return b.build()


def _fake_optix_ctx(
  *,
  spp: int = 1,
  camera_model: primary.CameraModel = primary.PINHOLE,
  features: Features | None = None,
  nworld: int = 1,
  nray: int = 1024,
):
  """Minimal duck-typed `FrameContext` accepted by `launch.spec_key`."""
  f = features if features is not None else wf_common.WAVEFRONT_FEATURES
  return SimpleNamespace(
    features=f,
    effective=f,
    nworld=nworld,
    nray=nray,
    camera_model=camera_model,
    per_world_fields=frozenset(),
    layout=SimpleNamespace(shared=False),
    scene=SimpleNamespace(
      cutout_instances=False,
      nflex=0,
      has_curves=False,
      binding=SimpleNamespace(slots=lambda _: ()),
      meshes=SimpleNamespace(frames=None),
    ),
    settings=SimpleNamespace(aa=SimpleNamespace(spp=spp)),
  )


def test_spec_key_invariance_across_spp_and_features():
  """`SpecKey` is invariant across `aa.spp=1,2,4`, camera models, and shading/output features."""
  field_names = {fld.name for fld in dataclasses.fields(launch.SpecKey)}
  assert "supersampling" not in field_names

  f_plain = dataclasses.replace(wf_common.WAVEFRONT_FEATURES, shadows=False, transparency=False, glossy=0, fog=False)
  f_full = dataclasses.replace(
    wf_common.WAVEFRONT_FEATURES, shadows=True, transparency=True, glossy=1, fog=True, clearcoat=True
  )
  keys = [
    launch.spec_key(_fake_optix_ctx(spp=spp, camera_model=cam, features=feat))  # pyrefly: ignore[bad-argument-type]
    for spp in (1, 2, 4)
    for cam in (primary.PINHOLE, primary.DISTORTION, primary.BUNDLE)
    for feat in (f_plain, f_full)
  ]
  assert len(set(keys)) == 1


def test_thin_launch_params_size():
  """`ThinLaunchParams` fits OptiX's constant memory."""
  size = thin_programs.thin_params_size()
  assert 0 < size <= thin_programs.THIN_PARAMS_LIMIT <= 8192


def test_thin_hit_module_holds_every_hit_program():
  """The thin hit module holds the miss, closest-hit, any-hit and intersection programs."""
  names = set(thin_programs.build_thin(HIT_PROGRAMS).kernels)
  expected = {
    "__miss__render",
    "__closesthit__triangle",
    "__closesthit__custom",
    "__anyhit__triangle",
    "__anyhit__triangle_shadow",
    "__closesthit__curve",
    "__anyhit__curve",
    "__anyhit__curve_shadow",
    "__closesthit__curve_shared",
    "__anyhit__curve_shared",
    "__anyhit__curve_shared_shadow",
  }
  assert expected.issubset(names)
  # Custom intersection programs for sphere, box, capsule, cylinder, ellipsoid (world + shared).
  is_names = [n for n in names if n.startswith("__intersection__")]
  assert len(is_names) >= 8


def _render_wf(
  scene: rw.scene.Scene,
  settings: rw.RenderSettings,
  *,
  nworld: int = 1,
  resolution: tuple[int, int] = (24, 18),
  cameras=None,
  outputs: tuple[str, ...] = ("hdr", "rgb"),
) -> dict[str, np.ndarray]:
  gpu = rw.upload(scene, device="cpu")
  r = rw.Renderer(gpu, nworld=nworld, cameras=cameras, resolution=resolution, settings=settings)
  try:
    frame = r.render()
    return {k: getattr(frame, k).numpy().copy() for k in outputs}
  finally:
    r.close()


def test_rich_scene_outputs():
  """Opaque, shadows, metallic reflections, glossy clearcoat, translucent BLEND glass, solid
  refractive glass, multi-light, and AOVs (`hdr`, `rgb`, `depth`, `normal`, `albedo`, `direct`,
  `indirect`) render cleanly."""
  sc = _rich_scene()
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr", "depth", "normal", "albedo", "direct", "indirect"),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=True),
    transparency=rw.settings.Transparency(enabled=True, max_layers=4),
    gi=rw.settings.GI(enabled=False),
  )
  keys = ("hdr", "rgb", "depth", "normal", "albedo", "direct", "indirect")
  wide = _render_wf(sc, settings, resolution=(24, 18), outputs=keys)
  assert wide["hdr"].max() > 0.5
  assert wide["rgb"][..., :3].mean() > 20.0
  for k in keys:
    assert np.isfinite(wide[k]).all()


def test_budget_shadows_reflection_sun_and_fog():
  """Shadow budget (`max_casters=1`, `samples=2`), `reflections.shadows="sun"`, `shadow` AOV, and
  distance fog produce finite, non-trivial output."""
  sc = _rich_scene()
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr", "shadow"),
    shadows=rw.settings.Shadows(enabled=True, max_casters=1, samples=2),
    reflections=rw.settings.Reflections(enabled=True, shadows="sun"),
    transparency=rw.settings.Transparency(enabled=True, max_layers=4),
    atmosphere=rw.settings.Atmosphere(color=(0.5, 0.6, 0.7), start=1.0, end=8.0, haze=0.15),
    gi=rw.settings.GI(enabled=False),
  )
  wide = _render_wf(sc, settings, resolution=(20, 16), outputs=("hdr", "rgb", "shadow"))
  assert wide["hdr"].max() > 0.5
  assert np.isfinite(wide["shadow"]).all()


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


def test_distorted_and_bundle_cameras():
  """Distorted and ray-bundle cameras render cleanly."""
  sc = _opaque_flat_scene()
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=False),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )

  gpu_ref = rw.upload(sc, device="cpu")
  base_cam = gpu_ref.cameras["main"]
  cam_dist = dataclasses.replace(
    base_cam,
    distortion=(-0.15, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
  )
  out_dist = _render_wf(sc, settings, cameras=[cam_dist], resolution=(16, 12))
  assert out_dist["hdr"].max() > 0.1 and np.isfinite(out_dist["hdr"]).all()

  h, w = 12, 16
  u = np.linspace(-0.4, 0.4, w, dtype=np.float32)
  v = np.linspace(0.3, -0.3, h, dtype=np.float32)
  uu, vv = np.meshgrid(u, v)
  dirs = np.stack([uu, vv, -np.ones_like(uu)], axis=-1)
  dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
  rays = np.zeros((h, w, 2, 3), dtype=np.float32)
  rays[:, :, 1, :] = dirs
  cam_bundle = dataclasses.replace(base_cam, rays=rays)
  out_bundle = _render_wf(sc, settings, cameras=[cam_bundle], resolution=(w, h))
  assert out_bundle["hdr"].max() > 0.1 and np.isfinite(out_bundle["hdr"]).all()


def test_spp_keeps_the_features():
  """`aa.spp` 1, 2 and 4 resolve to the same `Features`."""
  sc = _opaque_flat_scene()
  gpu = rw.upload(sc, device="cpu")
  resolved = []
  for spp in (1, 2, 4):
    r = rw.Renderer(
      gpu,
      nworld=1,
      resolution=(16, 12),
      settings=rw.RenderSettings(
        outputs=rw.Outputs.of("rgb", "hdr"),
        aa=rw.settings.AntiAliasing(spp=spp),
        gi=rw.settings.GI(enabled=False),
      ),
    )
    try:
      resolved.append((r.features, r.context().effective))
    finally:
      r.close()
  assert resolved[0] == resolved[1] == resolved[2]
  assert resolved[0][0].spp == 1


def test_outputs_motion():
  """`outputs.motion` and `flow_status` track moving geometry across frames cleanly."""
  sc = _opaque_flat_scene()
  settings = rw.RenderSettings(
    outputs=dataclasses.replace(rw.Outputs.of("rgb", "hdr"), motion=rw.settings.MotionOutput(status=True)),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=False),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )
  gpu = rw.upload(sc, device="cpu")
  r = rw.Renderer(
    gpu,
    nworld=1,
    resolution=(24, 18),
    settings=settings,
    per_world=rw.PerWorld(pose=["*"]),
  )
  try:
    r.render()
    pos = r.per_world["instance.pos"].numpy().copy()
    pos[0, 0, 0] += 0.35
    r.per_world["instance.pos"].assign(pos)
    out = r.render()
    assert out.hdr is not None and out.motion is not None and out.flow_status is not None
    motion = out.motion.numpy().copy()
    flow = out.flow_status.numpy().copy()
  finally:
    r.close()

  assert np.isfinite(motion).all()
  assert np.abs(motion).max() > 0.5, "scene must exhibit non-zero motion"
  assert (flow > 0).any()


def test_height_fog_primary_and_reflection():
  """`Atmosphere(height_falloff=..., base_height=...)` affects both primary and reflection rays
  smoothly compared to `height_falloff=0.0` uniform fog."""
  b = SceneBuilder()
  m_mirror = b.add_material(Material(base_color=(1.0, 1.0, 1.0), base_metalness=1.0, specular_roughness=0.02))
  m_wall = b.add_material(Material(base_color=(0.9, 0.2, 0.15), specular_roughness=0.7))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(30.0, 30.0, 0.1), material=m_mirror)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 4.0, 2.0)), size=(4.0, 0.2, 2.0), material=m_wall)
  b.add_light(Light.sun((0.2, -0.5, -1.0), illuminance=5.0, color=(1.0, 1.0, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.5, 1.5), (0.0, 2.0, 1.8)), focal_length=20.0))
  sc = b.build()

  uniform_cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=True),
    atmosphere=rw.settings.Atmosphere(color=(0.2, 0.4, 0.8), haze=0.35, height_falloff=0.0, base_height=0.0),
    gi=rw.settings.GI(enabled=False),
  )
  height_cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=True),
    atmosphere=rw.settings.Atmosphere(color=(0.2, 0.4, 0.8), haze=0.35, height_falloff=0.75, base_height=0.0),
    gi=rw.settings.GI(enabled=False),
  )
  u_out = _render_wf(sc, uniform_cfg, resolution=(20, 16), outputs=("hdr", "rgb"))
  h_out = _render_wf(sc, height_cfg, resolution=(20, 16), outputs=("hdr", "rgb"))
  assert np.isfinite(u_out["hdr"]).all() and np.isfinite(h_out["hdr"]).all()
  assert np.abs(h_out["hdr"] - u_out["hdr"]).max() > 0.01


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


@pytest.mark.parametrize("extra", ["shadow", "direct"])
@pytest.mark.parametrize("scene", [_rich_scene, _opaque_flat_scene])
def test_one_more_output_leaves_the_others_alone(scene, extra: Literal["shadow", "direct"]):
  """The colors and the depth are the same with a shading output next to them."""
  cfg = rw.RenderSettings(outputs=rw.Outputs.of("rgb", "hdr", "depth"), gi=rw.settings.GI(enabled=False))
  more = dataclasses.replace(cfg, outputs=rw.Outputs.of("rgb", "hdr", "depth", extra))
  got = _render_wf(scene(), cfg, resolution=(20, 16), outputs=("rgb", "hdr", "depth"))
  ref = _render_wf(scene(), more, resolution=(20, 16), outputs=("rgb", "hdr", "depth"))
  assert ref["hdr"].max() > 0.1
  np.testing.assert_allclose(got["hdr"], ref["hdr"], atol=1e-5)
  np.testing.assert_array_equal(got["rgb"], ref["rgb"])
  np.testing.assert_array_equal(got["depth"], ref["depth"])


def test_bake_batches_loop_over_more_rays_than_threads(monkeypatch: pytest.MonkeyPatch):
  """The bake's ray batches give the same light with fewer threads than rays."""
  cfg = rw.RenderSettings(outputs=rw.Outputs.of("hdr"), gi=rw.settings.GI(enabled=True, rays=32, max_probes=32))
  wide = _render_wf(_opaque_flat_scene(), cfg, outputs=("hdr",))
  monkeypatch.setattr("raywarp.core.trace.optix.thin_software._BATCH_LAUNCH_CAP", 17)
  narrow = _render_wf(_opaque_flat_scene(), cfg, outputs=("hdr",))
  np.testing.assert_allclose(narrow["hdr"], wide["hdr"], atol=1e-5)


def test_gi_brightens_the_shade():
  """The light bake (placement + probes) brightens shadowed indirect surfaces."""
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.75, 0.7, 0.65), specular_roughness=0.85))
  m_wall = b.add_material(Material(base_color=(0.85, 0.25, 0.2), specular_roughness=0.85))
  m_box = b.add_material(Material(base_color=(0.3, 0.5, 0.85), specular_roughness=0.8))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(6.0, 6.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.BOX, xform=_tx((-1.8, 0.0, 1.0)), size=(0.15, 2.5, 1.0), material=m_wall)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.2, 0.2, 0.4)), size=(0.4, 0.4, 0.4), material=m_box)
  b.add_light(Light.sun((0.5, -0.3, -1.0), illuminance=5.0, color=(1.0, 0.98, 0.92)))
  b.add_light(Light.point((1.2, -1.0, 1.8), intensity=25.0, color=(0.9, 0.95, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.2, 1.3), (0.0, 0.0, 0.5)), focal_length=22.0))
  sc = b.build()

  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=False),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=True, rays=32, max_probes=32),
  )
  no_gi = dataclasses.replace(settings, gi=rw.settings.GI(enabled=False))
  wf_gi = _render_wf(sc, settings, resolution=(20, 16), outputs=("hdr", "rgb"))
  wf_no_gi = _render_wf(sc, no_gi, resolution=(20, 16), outputs=("hdr", "rgb"))
  assert wf_gi["hdr"].max() > 0.2 and np.isfinite(wf_gi["hdr"]).all()
  assert float(wf_gi["hdr"].mean()) > float(wf_no_gi["hdr"].mean())


def test_caps_of_hard_point_lights():
  """Hard point lights take one shadow ray each, whatever `shadows.samples`, and are no sun."""
  b = SceneBuilder()
  m_metal = b.add_material(Material(base_color=(0.9, 0.85, 0.8), base_metalness=1.0, specular_roughness=0.05))
  m_wall = b.add_material(Material(base_color=(0.8, 0.25, 0.2), specular_roughness=0.7))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(10.0, 10.0, 0.1), material=m_metal)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 1.2, 0.5)), size=(0.8, 0.2, 0.5), material=m_wall)
  b.add_light(Light.point((1.5, -1.2, 2.0), intensity=25.0, color=(1.0, 0.95, 0.9)))
  b.add_light(Light.point((-1.5, -1.2, 2.0), intensity=20.0, color=(0.9, 0.95, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.5, 0.4)), focal_length=22.0))
  sc = b.build()

  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True, samples=2),
    reflections=rw.settings.Reflections(enabled=True, shadows="sun"),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )
  out = _render_wf(sc, settings, resolution=(20, 16), outputs=("hdr", "rgb"))
  assert out["hdr"].max() > 0.2 and np.isfinite(out["hdr"]).all()

  gpu = rw.upload(sc, device="cpu")
  r = rw.Renderer(gpu, nworld=1, resolution=(20, 16), settings=settings)
  try:
    r.render()
    wf = r._backend._wavefront  # pyrefly: ignore[missing-attribute]
    assert wf is not None
    caps = wf._cached_caps(r.context())
    assert caps.n_casters == 2
    assert caps.max_rays_per_caster == 1
    assert caps.n_dir_casters == 0
    assert caps.has_reflective is True
  finally:
    r.close()


def test_gi_relight_dr_and_no_legacy_compile():
  """`gi.relight` routes through `ProbeTracer.relight_tracer`, updating indirect lighting
  across dynamic per-world DR."""
  from raywarp.core.pipeline import warmup
  from raywarp.core.trace.optix_backend import OptixBackend

  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.75, 0.72, 0.68), specular_roughness=0.85))
  m_wall = b.add_material(Material(base_color=(0.85, 0.25, 0.2), specular_roughness=0.85))
  m_box = b.add_material(Material(base_color=(0.35, 0.55, 0.85), specular_roughness=0.8))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(6.0, 6.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.BOX, xform=_tx((-1.6, 0.0, 1.0)), size=(0.15, 2.5, 1.0), material=m_wall)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.2, 0.2, 0.4)), size=(0.4, 0.4, 0.4), material=m_box)
  b.add_light(Light.sun((0.5, -0.3, -1.0), illuminance=5.0, color=(1.0, 0.98, 0.92)))
  b.add_light(Light.point((1.2, -1.0, 1.8), intensity=25.0, color=(0.9, 0.95, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.2, 1.3), (0.0, 0.0, 0.5)), focal_length=22.0))
  sc = b.build()

  nworld = 6
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=False),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=True, rays=32, max_probes=24),
  )
  pw = rw.PerWorld(material=["base_color"], light=["color"])

  # Distinct per-world wall colors so `gi_groups.relit(digests)` triggers `vol.relight`.
  wall_colors_0 = np.array(
    [
      [0.85, 0.20, 0.20],
      [0.20, 0.85, 0.25],
      [0.20, 0.35, 0.90],
      [0.90, 0.80, 0.20],
      [0.80, 0.25, 0.85],
      [0.20, 0.80, 0.85],
    ],
    dtype=np.float32,
  )
  wall_colors_1 = np.roll(wall_colors_0, 2, axis=0)

  gpu = rw.upload(sc, device="cpu")
  r = rw.Renderer(gpu, nworld=nworld, resolution=(16, 12), settings=settings, per_world=pw)
  try:
    warmup.first_frame(r.context(), OptixBackend)
    mc = r.per_world["material.base_color"].numpy().copy()
    mc[:, m_wall, :3] = wall_colors_0
    r.per_world["material.base_color"].assign(mc)
    out0 = r.render()
    assert out0.hdr is not None
    assert r._baked.gi is not None and r._baked.gi.relight is not None
    hdr0 = out0.hdr.numpy().copy()

    # Dynamic DR step: mutate wall colors and re-render (triggers `Relight.step`).
    mc[:, m_wall, :3] = wall_colors_1
    r.per_world["material.base_color"].assign(mc)
    out1 = r.render()
    assert out1.hdr is not None
    hdr1 = out1.hdr.numpy().copy()
  finally:
    r.close()

  assert hdr0.max() > 0.2 and np.isfinite(hdr0).all()
  assert hdr1.max() > 0.2 and np.isfinite(hdr1).all()
  assert np.abs(hdr1 - hdr0).max() > 1e-2


def test_every_shape_renders():
  """Triangle meshes (two-sided back faces included), spheres, boxes, capsules, cylinders,
  ellipsoids and planes render cleanly."""
  # Build a scene mixing a custom triangle mesh (two-sided), sphere, capsule, cylinder,
  # ellipsoid, and ground plane.
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.7, 0.72, 0.68), specular_roughness=0.7))
  m_mesh = b.add_material(Material(base_color=(0.85, 0.3, 0.25), specular_roughness=0.25))
  m_metal = b.add_material(Material(base_color=(0.9, 0.85, 0.75), base_metalness=1.0, specular_roughness=0.1))
  m_prim = b.add_material(Material(base_color=(0.25, 0.55, 0.85), specular_roughness=0.35))

  # Two-triangle angled quad mesh (tests mesh bary16 + reconstructed face normal + two-sided).
  verts = np.array(
    [[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.3, 0.9], [-0.5, 0.3, 0.9]],
    dtype=np.float32,
  )
  faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
  mesh_id = b.add_mesh(verts, faces)

  two_sided = int(rw.scene.InstanceFlags.DEFAULT | rw.scene.InstanceFlags.DOUBLE_SIDED)
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(10.0, 10.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.MESH, xform=_tx((-0.7, 0.3, 0.05)), mesh=mesh_id, material=m_mesh, flags=two_sided)
  # Back-facing rotated copy of the same two-sided mesh.
  rot_back = np.eye(4, dtype=np.float32)
  rot_back[0, 0] = -1.0
  rot_back[1, 1] = -1.0
  rot_back[:3, 3] = (0.7, 0.3, 0.05)
  b.add_instance(InstanceKind.MESH, xform=rot_back, mesh=mesh_id, material=m_mesh, flags=two_sided)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, -0.3, 0.35)), size=(0.3, 0.3, 0.3), material=m_metal)
  b.add_instance(InstanceKind.CAPSULE, xform=_tx((-1.1, -0.5, 0.4)), size=(0.15, 0.25, 0.0), material=m_prim)
  b.add_instance(InstanceKind.CYLINDER, xform=_tx((1.1, -0.5, 0.35)), size=(0.18, 0.3, 0.0), material=m_prim)
  b.add_instance(InstanceKind.ELLIPSOID, xform=_tx((0.0, 0.8, 0.35)), size=(0.35, 0.2, 0.25), material=m_prim)

  b.add_light(Light.sun((0.35, -0.45, -1.0), illuminance=5.0, color=(1.0, 0.96, 0.9)))
  b.add_light(Light.point((-1.5, -1.5, 2.0), intensity=20.0, color=(0.85, 0.92, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.2, 1.25), (0.0, 0.1, 0.4)), focal_length=20.0))
  sc = b.build()

  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr", "normal", "depth"),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=True),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )
  keys = ("hdr", "rgb", "normal", "depth")
  wide = _render_wf(sc, settings, resolution=(28, 20), outputs=keys)
  assert wide["hdr"].max() > 0.5
  for k in keys:
    assert np.isfinite(wide[k]).all()


def test_software_batch_tracer_compiles_once(monkeypatch: pytest.MonkeyPatch):
  """Universal `SoftwareThinTracer` compiles at most once per `alpha_cutout` and
  triggers 0 recompiles when switching across scenes, lights, materials, GI, AA, outputs, and
  culling; on CUDA it performs zero D2H syncs and launches with `block_dim=64`."""
  from raywarp.core.trace.optix import thin_software

  # Warm up universal plain kernels (primary + closest + shadow) on a first scene with GI + refl.
  sc0 = _opaque_flat_scene()
  cfg_warm = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=True),
    gi=rw.settings.GI(enabled=True, bake_updates=1),
  )
  gpu0 = rw.upload(sc0, device="cpu")
  r0 = rw.Renderer(gpu0, nworld=1, resolution=(16, 12), settings=cfg_warm)
  try:
    r0.render()
  finally:
    r0.close()

  # Record compile count after warm-up; subsequent distinct scenes/settings MUST compile 0 kernels.
  before = thin_software.software_thin_compile_count()
  assert before > 0

  # Scene A: different primitives (sphere, capsule, cylinder, ellipsoid) + 2 point lights + AA + GI.
  b = SceneBuilder()
  m_a = b.add_material(Material(base_color=(0.2, 0.7, 0.4), specular_roughness=0.25))
  m_b = b.add_material(Material(base_color=(0.85, 0.6, 0.2), base_metalness=0.9, specular_roughness=0.1))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(8.0, 8.0, 0.1), material=m_a)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((-0.5, 0.0, 0.4)), size=(0.35, 0.35, 0.35), material=m_b)
  b.add_instance(InstanceKind.CAPSULE, xform=_tx((0.5, 0.1, 0.4)), size=(0.15, 0.25, 0.15), material=m_a)
  b.add_instance(InstanceKind.CYLINDER, xform=_tx((0.0, 0.7, 0.35)), size=(0.2, 0.3, 0.2), material=m_b)
  b.add_instance(InstanceKind.ELLIPSOID, xform=_tx((0.0, -0.4, 0.25)), size=(0.2, 0.15, 0.25), material=m_a)
  b.add_light(Light.point((1.5, -1.5, 2.0), intensity=25.0, color=(1.0, 0.9, 0.8)))
  b.add_light(Light.point((-1.5, -1.0, 1.8), intensity=15.0, color=(0.8, 0.9, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -2.8, 1.2), (0.0, 0.1, 0.35)), focal_length=22.0))
  sc_a = b.build()

  variants = [
    (
      sc_a,
      rw.RenderSettings(
        outputs=rw.Outputs.of("rgb", "hdr", "depth", "normal"),
        aa=rw.settings.AntiAliasing(spp=2),
        shadows=rw.settings.Shadows(enabled=True, samples=2),
        reflections=rw.settings.Reflections(enabled=True),
        atmosphere=rw.settings.Atmosphere(color=(0.6, 0.7, 0.8), start=1.0, end=8.0, haze=0.1),
        gi=rw.settings.GI(enabled=True, bake_updates=1),
      ),
    ),
    (
      sc0,
      rw.RenderSettings(
        outputs=rw.Outputs.of("depth", "seg"),
        shadows=rw.settings.Shadows(enabled=False),
        gi=rw.settings.GI(enabled=False),
        surfaces=rw.settings.Surfaces(backface_culling=False),
      ),
    ),
  ]
  for sc_v, cfg_v in variants:
    gpu_v = rw.upload(sc_v, device="cpu")
    rv = rw.Renderer(gpu_v, nworld=1, resolution=(16, 12), settings=cfg_v)
    try:
      rv.render()
    finally:
      rv.close()

  assert thin_software.software_thin_compile_count() == before

  # P0-1 regression check: on CUDA (`_is_cpu=False`), `trace_closest_batch` & `trace_shadow_batch`
  # MUST NOT call `.numpy()` (zero D2H sync, CUDA-graph-safe) and MUST pass `block_dim=64`.
  class _NoD2H:
    def numpy(self):
      raise AssertionError("D2H sync (.numpy()) is forbidden on CUDA")

  tracer = thin_software.SoftwareThinTracer(wp.get_device("cpu"))
  tracer._is_cpu = False
  launched: list[tuple[int, int | None]] = []
  monkeypatch.setattr(wp, "launch", lambda _k, *, dim, block_dim=None, **_kw: launched.append((int(dim), block_dim)))
  monkeypatch.setattr(tracer, "_sw_geo", lambda *_a, **_kw: SimpleNamespace())
  fake_ctx = SimpleNamespace(effective=SimpleNamespace())
  fake_cb = SimpleNamespace(count=_NoD2H(), capacity=1024)
  fake_sq = SimpleNamespace(count=_NoD2H(), capacity=2048)
  tracer.trace_closest_batch(fake_ctx, None, None, 0, fake_cb, max_count=256)  # pyrefly: ignore[bad-argument-type]
  tracer.trace_shadow_batch(fake_ctx, None, None, 0, fake_sq, max_count=512)  # pyrefly: ignore[bad-argument-type]
  assert launched == [(256, 64), (512, 64)]


def test_rope_and_cloth_render_together():
  """Dim-1 cable capsules (`face_id < 0`) and dim-2 cloth triangles (`face_id >= 0`) render in one
  scene."""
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
