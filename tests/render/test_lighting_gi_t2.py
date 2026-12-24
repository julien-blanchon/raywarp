"""Per-world lamps under GI, occlusion of sky light, studio skies, window portals, 1,000 lights,
light linking."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import warp as wp
from conftest import required, whole_table
from fixtures.feature_scenes import pose
from fixtures.host_worlds import host_renderer

import raywarp as rw
from raywarp.core.kernels import ambient as ambient_lib
from raywarp.core.pipeline.upload.options import SceneOptions
from raywarp.core.shade.lights import portals as portals_lib
from raywarp.scene.images import latlong as latlong_img
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.model.types import Wrap


def _set_pose(r: rw.Renderer, eye: tuple[float, float, float], target: tuple[float, float, float]) -> None:
  r.camera_pose.assign(np.tile(pose((eye, target, 0.0)), (r.nworld, 1, 1)))


def _closed_room(material: rw.Material) -> rw.SceneBuilder:
  """A closed 2 x 2 x 2 m room."""
  b = rw.SceneBuilder()
  m = b.add_material(material)
  for axis in range(3):
    for side in (-1.05, 1.05):
      size, pos = [1.1, 1.1, 1.1], np.array([0.0, 0.0, 1.0])
      size[axis] = 0.05
      pos[axis] += side
      b.add_instance("box", size=size, xform=np.c_[np.eye(3), pos], material=m)
  return b


def _lamp_room(intensity: float, color: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> rw.Scene:
  """The room in white, with one lamp."""
  b = _closed_room(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.9))
  xform = np.c_[np.eye(3), [0.0, 0.0, 1.2]]
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=intensity, radius=0.05, color=color, xform=xform))
  return b.build()


def _room_worlds(scene: rw.Scene, strength: list[float], rays: int, color: list[list[float]] | None = None) -> rw.RenderOutputs:
  """One world per lamp strength (and color), with GI."""
  settings = {
    "gi": rw.settings.GI(enabled=True, spacing=0.5, max_probes=128, rays=rays, bake_updates=3),
    "outputs": rw.Outputs.of("hdr", "indirect"),
    "reflections.enabled": False,
  }
  per_world = rw.PerWorld(light=["strength", *(["color"] if color else [])])
  r = host_renderer(scene, (0.0, 0.0, 0.0), fovy=60.0, res=16, nworld=len(strength), per_world=per_world, settings=settings)
  _set_pose(r, (0.0, -0.8, 1.0), (0.0, 1.0, 1.0))
  whole_table(r.per_world["light.strength"]).assign(np.array(strength, np.float32)[:, None])
  if color:
    whole_table(r.per_world["light.color"]).assign(np.array(color, np.float32)[:, None])
  r.render()
  assert r.features.gi
  return r.outputs


def test_gi_follows_each_worlds_light_power_and_colour() -> None:
  """A world whose light is off gets no indirect light; a red and a blue one get theirs."""
  out = _room_worlds(_lamp_room(50.0), [0.0, 60.0, 60.0], 64, [[1, 1, 1], [1, 0, 0], [0, 0, 1]])
  dark, red, blue = required(out.indirect).numpy().mean(axis=(1, 2, 3))
  assert dark.mean() < 1e-4
  assert red[0] > 0.05 and red[2] < 1e-3
  assert blue[2] > 0.05 and blue[0] < 1e-3
  assert abs(red[0] - blue[2]) / red[0] < 0.05


def test_a_lamp_authored_off_lights_the_worlds_that_switch_it_on() -> None:
  """A lamp of intensity 0, switched on per world, gives the direct light of the same lamp authored
  on and indirect light of the same hue (less of it: the bake never saw it); the other world stays
  black."""
  amber = (1.0, 0.6, 0.2)
  on = _lamp_room(2.0e6, amber)
  strength = float(rw.upload(on, device="cpu").tables["light.strength"].numpy()[0, 0])
  images = []
  for scene in (on, _lamp_room(0.0, amber)):
    out = _room_worlds(scene, [0.0, strength], 256)
    hdr, indirect = (required(a).numpy().mean(axis=(1, 2, 3)) for a in (out.hdr, out.indirect))
    images.append((hdr - indirect, indirect))
  (direct_on, indirect_on), (direct_off, indirect_off) = images
  assert max(direct_off[0].max(), indirect_off[0].max()) == 0.0
  np.testing.assert_allclose(direct_off[1], direct_on[1], rtol=1e-3)
  ratio = indirect_off[1] / indirect_on[1]
  np.testing.assert_allclose(ratio, ratio[0], rtol=0.01)
  assert 0.5 < ratio[0] <= 1.0


@wp.kernel
def _eval_multi_bounce_ao(
  ao_in: wp.array1d[float],
  albedo_in: wp.array1d[wp.vec3],
  out: wp.array1d[wp.vec3],
):
  i = wp.tid()
  out[i] = ambient_lib.multi_bounce_ao(ao_in[i], albedo_in[i])


def test_multi_bounce_ao_preserves_saturation_and_bounds() -> None:
  """0 at ao = 0, 1 at ao = 1; between, bright channels gain light over the scalar AO."""
  ao = wp.array([0.0, 0.4, 1.0], dtype=float, device="cpu")
  albedo = wp.array([wp.vec3(0.9, 0.2, 0.1)] * 3, dtype=wp.vec3, device="cpu")
  out = wp.zeros(3, dtype=wp.vec3, device="cpu")
  wp.launch(_eval_multi_bounce_ao, dim=3, inputs=[ao, albedo], outputs=[out], device="cpu")
  res = out.numpy()
  assert np.allclose(res[0], 0.0, atol=1e-6)
  assert np.allclose(res[2], 1.0, atol=1e-5)
  # At ao=0.4, red (albedo=0.9) bounces more light than blue (albedo=0.1) and beats scalar 0.4.
  assert res[1, 0] > 0.4 and res[1, 0] > res[1, 2]


def test_directional_specular_ao_toggle_darkens_enclosed_prefiltered_specular() -> None:
  """In a closed glossy room under a bright sky, `directional_specular_ao` never adds sky light."""
  b = _closed_room(rw.Material(base_color=(0.8, 0.8, 0.8), base_metalness=1.0, specular_roughness=0.25))
  sky = np.full((16, 32, 3), 10.0, dtype=np.float32)
  tid = b.add_texture(sky, colorspace=ColorSpace.LIN_REC709, wrap=(Wrap.REPEAT, Wrap.CLAMP))
  b.add_environment(rw.scene.EnvironmentLight(texture=tid, intensity=1.0))
  settings = {
    "gi": rw.settings.GI(enabled=True, spacing=0.5, max_probes=128, rays=64, bake_updates=2),
    "reflections.enabled": False,  # the prefiltered environment path
    "lighting.directional_specular_ao": False,
    "environment.enabled": True,
  }
  r = host_renderer(b.build(), (0.0, 0.0, 0.0), fovy=60.0, res=16, settings=settings)
  _set_pose(r, (0.0, -0.6, 0.6), (0.0, 1.0, 0.0))
  r.render()
  off = required(r.outputs.hdr).numpy().copy()
  r.update_settings(**{"lighting.directional_specular_ao": True})
  r.render()
  on = required(r.outputs.hdr).numpy()
  assert np.isfinite(off).all() and np.isfinite(on).all()
  assert float(on.mean()) <= float(off.mean()) + 1e-5


def test_multi_lobe_hdri_extraction_3_studio_lights() -> None:
  """Three soft boxes of a studio sky become three lights with env_lobes=3, none with 1."""
  h, w = 64, 128
  img = np.full((h, w, 3), 0.5, dtype=np.float32)
  # Place 3 distinct bright softbox lobes separated in azimuth/elevation.
  lobes_rc = [(12, 20, (500.0, 400.0, 300.0)), (16, 64, (300.0, 500.0, 300.0)), (20, 108, (300.0, 300.0, 500.0))]
  for r0, c0, col in lobes_rc:
    img[r0 - 2 : r0 + 3, c0 - 2 : c0 + 3] = col

  residual, lobes = latlong_img.extract_lobes(img, max_lobes=4)
  assert len(lobes) == 3, f"expected 3 lobes, got {len(lobes)}"
  # Residual has all 3 bright peaks cut out.
  assert float(residual.max()) < 10.0

  # Verify SceneOptions(env_lobes=3) uploads 3 sun lights!
  b = rw.SceneBuilder()
  white = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.8))
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=white)
  tid = b.add_texture(img, colorspace=ColorSpace.LIN_REC709, wrap=(Wrap.REPEAT, Wrap.CLAMP))
  b.add_environment(rw.scene.EnvironmentLight(texture=tid, intensity=1.0))
  host = b.build()
  gpu_1 = rw.upload(host, device="cpu", options=SceneOptions(env_lobes=1))
  gpu_3 = rw.upload(host, device="cpu", options=SceneOptions(env_lobes=3))
  # 1-lobe strict solar-disc mode keeps wide studio softboxes in the map; 3-lobe extracts all 3!
  assert len(gpu_1.environment.suns) == 0
  assert len(gpu_3.environment.suns) == 3


def test_window_glass_gi_barrier_separates_walls_and_radiance() -> None:
  """Window glass passes radiance rays, but is a wall for the probes' visibility."""
  from raywarp.core.pipeline.baked import _see_through_split

  b = rw.SceneBuilder()
  opaque = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8)))
  glass = b.add_material(
    rw.Material(
      base_color=(0.95, 0.98, 1.0),
      geometry_opacity=0.1,
      ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND),
    )
  )
  b.add_instance("box", size=(1.0, 1.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]], material=opaque)
  b.add_instance("box", size=(1.0, 0.02, 1.0), xform=np.c_[np.eye(3), [0.0, 1.0, 1.0]], material=glass)
  gpu = rw.upload(b.build(), device="cpu")
  r = rw.Renderer(
    gpu,
    nworld=1,
    cameras=[rw.CameraSpec(fovy=60.0)],
    resolution=(8, 8),
    settings=rw.RenderSettings(performance=rw.settings.Performance(traversal="software")),
  )
  _see_host, see_all, walls_see = _see_through_split(r.context(), r.debug.frame(None))
  all_np = see_all.numpy()
  walls_np = walls_see.numpy()
  assert all_np[0] == 0 and walls_np[0] == 0  # opaque wall: solid to both
  assert all_np[1] == 1 and walls_np[1] == 0  # window glass: transparent to radiance, SOLID GI barrier!


def test_usdlux_portal_light_import_and_mis_sampling(tmp_path: Path) -> None:
  """A UsdLux portal imports, and sampling through it is unbiased for constant radiance."""
  pxr_usd = pytest.importorskip("pxr.Usd")
  from pxr import Gf, UsdGeom, UsdLux

  usd_path = tmp_path / "portal_room.usda"
  stage = pxr_usd.Stage.CreateNew(str(usd_path))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)
  floor = UsdGeom.Cube.Define(stage, "/World/Floor")
  floor.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.5))
  portal = UsdLux.PortalLight.Define(stage, "/World/WindowPortal")
  portal.CreateWidthAttr(2.0)
  portal.CreateHeightAttr(1.5)
  portal.AddTranslateOp().Set(Gf.Vec3d(0.0, 2.0, 1.0))
  stage.GetRootLayer().Save()

  import raywarp.formats.usd as rw_usd

  gpu = rw_usd.scene(usd_path, device="cpu")
  assert len(gpu.portals) == 1
  assert np.allclose(gpu.portals.half[0], [1.0, 0.75], atol=1e-4)

  # Test MIS sampling kernel on CPU: unbiased on constant field, >= 20% samples hit the portal!
  ptable = portals_lib.upload_portals(gpu.portals, wp.get_device("cpu"))

  @wp.kernel
  def _test_portal_mis(
    table: portals_lib.PortalTable,
    u_pick: wp.array1d[float],
    u1: wp.array1d[float],
    u2: wp.array1d[float],
    base_dirs: wp.array1d[wp.vec3],
    out_w: wp.array1d[float],
    out_hit: wp.array1d[int],
  ):
    i = wp.tid()
    origin = wp.vec3(0.0, 2.0, 0.0)
    d, w = portals_lib.sample_sphere_mis(table, origin, base_dirs[i], u_pick[i], u1[i], u2[i])
    out_w[i] = w
    out_hit[i] = 1 if portals_lib.ray_hits_portal(table.portals[0], origin, d) else 0

  rng = np.random.default_rng(42)
  n = 4096
  u_p = rng.uniform(0.0, 1.0, n).astype(np.float32)
  u_1 = rng.uniform(0.0, 1.0, n).astype(np.float32)
  u_2 = rng.uniform(0.0, 1.0, n).astype(np.float32)
  z = rng.uniform(-1.0, 1.0, n)
  phi = rng.uniform(0.0, 2.0 * np.pi, n)
  r_xy = np.sqrt(np.maximum(0.0, 1.0 - z * z))
  bdirs = np.stack([r_xy * np.cos(phi), r_xy * np.sin(phi), z], axis=1).astype(np.float32)
  out_w = wp.zeros(n, dtype=float, device="cpu")
  out_hit = wp.zeros(n, dtype=int, device="cpu")
  wp.launch(
    _test_portal_mis,
    dim=n,
    inputs=[
      ptable,
      wp.array(u_p, dtype=float, device="cpu"),
      wp.array(u_1, dtype=float, device="cpu"),
      wp.array(u_2, dtype=float, device="cpu"),
      wp.array(bdirs, dtype=wp.vec3, device="cpu"),
    ],
    outputs=[out_w, out_hit],
    device="cpu",
  )
  w_np = out_w.numpy()
  hit_frac = float(out_hit.numpy().mean())
  # Unbiased MIS weights on uniform sphere average to 1.0!
  assert abs(float(w_np.mean()) - 1.0) < 0.06, f"MIS weight mean biased: {w_np.mean()}"
  # At least 25% of rays hit the portal (vs ~6% unguided).
  assert hit_frac > 0.24, f"portal hit fraction too low: {hit_frac}"


def test_a_thousand_lights_use_the_light_grid() -> None:
  """1,000 lights that all reach every cell: the grid stays under 96 MB, and the scene renders."""
  b = rw.SceneBuilder()
  white = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.8))
  b.add_instance("box", size=(15.0, 15.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=white)
  for x, y in np.random.default_rng(7).uniform(-10.0, 10.0, (1000, 2)).tolist():
    lamp = rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=15.0, radius=0.0, treat_as_point=True, shadow_enable=False)
    b.add_light(dataclasses.replace(lamp, color=(1.0, 0.9, 0.8), xform=np.c_[np.eye(3), [x, y, 2.0]]))
  settings = {"shadows.enabled": False, "lighting.max_exact": 8, "reflections.enabled": False}
  r = host_renderer(b.build(), (0.0, 0.0, 0.0), fovy=60.0, res=16, settings=settings)
  _set_pose(r, (0.0, -4.0, 3.0), (0.0, 0.0, 0.0))
  r.render()
  grid = required(r.context().light_grid)
  assert (grid.lights.shape[0] + grid.start.shape[0]) * 4 < 96 * 1024 * 1024
  hdr = required(r.outputs.hdr).numpy()
  assert np.isfinite(hdr).all() and hdr.mean() > 0.05


def test_usdlux_light_and_shadow_linking(tmp_path: Path) -> None:
  """`lightLink`: each lamp lights its own box; `shadowLink`: an excluded blocker casts no
  shadow."""
  pxr_usd = pytest.importorskip("pxr.Usd")
  from pxr import Gf, Sdf, UsdGeom, UsdLux

  usd_path = tmp_path / "linking.usda"
  stage = pxr_usd.Stage.CreateNew(str(usd_path))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)

  # Left receiver (-X), Right receiver (+X), and a floating blocker directly above Left receiver.
  left_box = UsdGeom.Cube.Define(stage, "/World/LeftBox")
  left_box.CreateSizeAttr(1.0)
  left_box.AddTranslateOp().Set(Gf.Vec3d(-1.0, 0.0, 0.0))

  right_box = UsdGeom.Cube.Define(stage, "/World/RightBox")
  right_box.CreateSizeAttr(1.0)
  right_box.AddTranslateOp().Set(Gf.Vec3d(1.0, 0.0, 0.0))

  blocker = UsdGeom.Cube.Define(stage, "/World/Blocker")
  blocker.CreateSizeAttr(0.8)
  blocker.AddTranslateOp().Set(Gf.Vec3d(-1.0, 0.0, 1.5))

  # Red light linked ONLY to LeftBox, with Blocker EXCLUDED from shadowLink!
  l_red = UsdLux.SphereLight.Define(stage, "/World/RedLight")
  l_red.CreateIntensityAttr(20000.0)
  l_red.CreateRadiusAttr(0.05)
  l_red.CreateColorAttr(Gf.Vec3f(1.0, 0.0, 0.0))
  l_red.AddTranslateOp().Set(Gf.Vec3d(-1.0, 0.0, 3.0))
  p_red = l_red.GetPrim()
  p_red.CreateAttribute("collection:lightLink:includeRoot", Sdf.ValueTypeNames.Bool).Set(False)
  p_red.CreateRelationship("collection:lightLink:includes").SetTargets([Sdf.Path("/World/LeftBox")])
  p_red.CreateAttribute("collection:shadowLink:includeRoot", Sdf.ValueTypeNames.Bool).Set(True)
  p_red.CreateRelationship("collection:shadowLink:excludes").SetTargets([Sdf.Path("/World/Blocker")])

  # Blue light linked ONLY to RightBox.
  l_blue = UsdLux.SphereLight.Define(stage, "/World/BlueLight")
  l_blue.CreateIntensityAttr(20000.0)
  l_blue.CreateRadiusAttr(0.05)
  l_blue.CreateColorAttr(Gf.Vec3f(0.0, 0.0, 1.0))
  l_blue.AddTranslateOp().Set(Gf.Vec3d(1.0, 0.0, 3.0))
  p_blue = l_blue.GetPrim()
  p_blue.CreateAttribute("collection:lightLink:includeRoot", Sdf.ValueTypeNames.Bool).Set(False)
  p_blue.CreateRelationship("collection:lightLink:includes").SetTargets([Sdf.Path("/World/RightBox")])

  stage.GetRootLayer().Save()

  import raywarp.formats.usd as rw_usd

  gpu = rw_usd.scene(usd_path, device="cpu")
  assert gpu.capabilities.has_light_linking

  settings = {"shadows.samples": 1, "reflections.enabled": False}
  r = host_renderer(gpu, (0.0, 0.0, 0.0), fovy=55.0, res=(32, 16), settings=settings)
  # Both boxes from the front; the blocker is above the line of sight.
  _set_pose(r, (0.0, -3.5, 1.2), (0.0, 0.0, 0.2))
  r.render()
  hdr = required(r.outputs.hdr).numpy()[0, 0]
  assert np.isfinite(hdr).all()
  # LeftBox is lit red and unshadowed (Blocker is excluded from shadowLink).
  left_rgb = hdr[6:13, 4:13].mean(axis=(0, 1))
  # Right side sees RightBox (lit blue, NOT lit by red light!).
  right_rgb = hdr[6:13, 19:28].mean(axis=(0, 1))
  assert left_rgb[0] > 0.1 and left_rgb[2] < 1e-3, f"LeftBox lightLink/shadowLink failed: {left_rgb}"
  assert right_rgb[2] > 0.1 and right_rgb[0] < 1e-3, f"RightBox lightLink failed: {right_rgb}"
