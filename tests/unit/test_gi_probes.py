"""Indirect light: probe updates, relighting, resets and stored volumes."""

from __future__ import annotations

import gc
import math
import weakref
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp
from conftest import NO_GI
from fixtures.poses import add_box, at, look_at, look_at_pose, rgb8

import raywarp as rw
import raywarp.integrations.mujoco as rw_mj
from raywarp.core.kernels import ambient
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.structs import EnvironmentArrays, Params
from raywarp.core.kernels.generic import concrete
from raywarp.core.pipeline import bake_keys
from raywarp.core.shade.environment import envmap
from raywarp.core.shade.gi import cube as cube_lib
from raywarp.core.shade.gi import groups as gi_groups
from raywarp.core.shade.gi import kernels as gi_kernels
from raywarp.core.shade.gi import probes as gi_probes
from raywarp.core.shade.gi import relight as gi_relight
from raywarp.core.shade.gi import slots as gi_slots
from raywarp.core.shade.lights import portals as portals_lib
from raywarp.core.shade.lights import punctual as punctual_lib
from raywarp.core.trace import frame_structs
from raywarp.core.trace.optix.device.thin_fast_common import RichEnvironmentArrays, lobe_ambient, rich_env_from
from raywarp.formats import usd as rw_usd
from raywarp.scene import Light
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.model import ies as ies_io
from raywarp.scene.model.lights import EnvironmentLight, LightKind, Shaping
from raywarp.scene.model.material import Material
from raywarp.scene.model.scene import Camera
from raywarp.scene.model.types import InstanceKind, Slot, TextureId, TextureRef
from raywarp.settings import GI, RenderSettings

CPU = wp.get_device("cpu")


@wp.kernel
def _eval_gi_bounce(
  env: EnvironmentArrays,
  normals: wp.array[wp.vec3],
  probes: wp.array[wp.vec4],
  out: wp.array[wp.vec3],
) -> None:
  i = wp.tid()
  out[i] = ambient.gi_bounce_radiance(env, 0, normals[i], probes[i])


@wp.kernel
def _eval_sh9_one(env: EnvironmentArrays, n: wp.vec3, out: wp.array[wp.vec3]) -> None:
  out[0] = envmap.eval_sh9(env.env_maps, 0, n)


def _test_scene(*, ncam: int = 1, glass: bool = False, textured: bool = True) -> rw.Scene:
  b = SceneBuilder()
  tex_id: TextureId | None = None
  if textured:
    yy, xx = np.mgrid[0:32, 0:32]
    chk = ((xx // 4) + (yy // 4)) % 2 == 0
    img = np.zeros((32, 32, 4), dtype=np.uint8)
    img[..., 0] = np.where(chk, 210, 60)
    img[..., 1] = np.where(chk, 165, 115)
    img[..., 2] = np.where(chk, 85, 200)
    img[..., 3] = 255
    tex_id = b.add_texture(img, colorspace=ColorSpace.SRGB_REC709)

  m_floor = Material(base_color=(0.55, 0.52, 0.48), specular_roughness=0.65)
  if tex_id is not None:
    m_floor = m_floor.with_texture(Slot.BASE_COLOR, TextureRef(tex_id))
  mid_floor = b.add_material(m_floor)
  mid_metal = b.add_material(Material(base_color=(0.85, 0.78, 0.58), base_metalness=0.9, specular_roughness=0.12))
  m_box = Material(base_color=(0.82, 0.28, 0.20), specular_roughness=0.35)
  if glass:
    m_box = Material(
      base_color=(0.95, 0.98, 1.0),
      specular_roughness=0.05,
      transmission_weight=1.0,
      specular_ior=1.5,
    )
    if tex_id is not None:
      m_box = m_box.with_texture(Slot.BASE_COLOR, TextureRef(tex_id))
  mid_box = b.add_material(m_box)

  b.add_instance(InstanceKind.PLANE, xform=at((0.0, 0.0, 0.0)), size=(4.0, 4.0, 0.1), material=mid_floor)
  b.add_instance(InstanceKind.SPHERE, xform=at((-0.4, 0.0, 0.35)), size=(0.35, 0.35, 0.35), material=mid_metal)
  b.add_instance(InstanceKind.BOX, xform=at((0.4, 0.1, 0.32)), size=(0.3, 0.3, 0.3), material=mid_box)
  b.add_light(
    Light.sphere(
      position=(1.6, -1.8, 2.5),
      radius=0.3,
      intensity=18.0,
      color=(1.0, 0.95, 0.9),
    )
  )
  b.add_light(
    Light.sphere(
      position=(-1.8, 1.4, 2.0),
      radius=0.25,
      intensity=8.0,
      color=(0.75, 0.85, 1.0),
    )
  )
  for c in range(ncam):
    angle = -0.35 + 0.35 * c
    eye = (2.2 * math.sin(angle), -2.4 * math.cos(angle), 1.3 + 0.15 * c)
    b.add_camera(f"cam{c}", Camera(xform=look_at(eye, (0.0, 0.0, 0.35)), focal_length=24.0))
  return b.build()


def _box_room_builder(*, nlight: int = 1, wall_color: tuple[float, float, float] = (0.7, 0.7, 0.7)) -> rw.SceneBuilder:
  b = rw.SceneBuilder()
  m = b.add_material(rw.Material(base_color=wall_color, specular_roughness=0.85, specular_weight=0.1))
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=at((0.0, 0.0, -0.05)), material=m)
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=at((0.0, 0.0, 2.05)), material=m)
  b.add_instance("box", size=(2.0, 0.05, 1.0), xform=at((0.0, 2.0, 1.0)), material=m)
  b.add_instance("box", size=(2.0, 0.05, 1.0), xform=at((0.0, -2.0, 1.0)), material=m)
  b.add_instance("box", size=(0.05, 2.0, 1.0), xform=at((2.0, 0.0, 1.0)), material=m)
  b.add_instance("box", size=(0.05, 2.0, 1.0), xform=at((-2.0, 0.0, 1.0)), material=m)
  for i in range(nlight):
    x = -0.8 + 1.6 * (i / max(nlight - 1, 1)) if nlight > 1 else 0.0
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.SPHERE,
        intensity=5000.0,
        color=(1.0, 1.0, 1.0),
        radius=0.05,
        xform=at((x, 0.0, 1.6)),
      )
    )
  return b


def _unit3(v: np.ndarray) -> np.ndarray:
  return v / math.sqrt(float(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))


_MJCF_TRACKING_LIGHT_ROBOT = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="4 4 0.1" rgba="0.55 0.55 0.55 1"/>
    <geom name="wall" type="box" pos="0 2.0 1.0" size="2.5 0.1 1.0" rgba="0.7 0.7 0.7 1"/>
    <body name="robot" pos="0 0 0.4">
      <joint name="slide_x" type="slide" axis="1 0 0"/>
      <geom name="arm" type="box" size="0.15 0.15 0.15" rgba="0.8 0.3 0.2 1"/>
      <geom name="marker" type="sphere" pos="0 0 0.25" size="0.06" rgba="0.2 0.9 0.2 0.35"/>
      <light name="track_light" mode="trackcom" pos="0 -0.5 1.8" dir="0 0.2 -1"/>
    </body>
    <camera name="main" pos="0 -2.5 1.2" xyaxes="1 0 0 0 0.4 0.9165"/>
  </worldbody>
</mujoco>
"""


SCENES_DIR = Path(__file__).resolve().parents[1] / "data" / "scenes"


REPO = Path(__file__).resolve().parents[2]


IES_DIR = REPO / "tests" / "data" / "scenes" / "ies"


def _textured_scene(
  *,
  reflective: bool = False,
  ies_n: int = 0,
  light_linking: bool = False,
  stretched: bool = False,
  emissive_panel: bool = False,
) -> rw.Scene:
  b = SceneBuilder()
  img = np.zeros((8, 8, 4), dtype=np.uint8)
  img[..., :3] = 160
  img[::2, ::2, 0] = 230
  img[..., 3] = 255
  tex = b.add_texture(img)
  mat = b.add_material(
    Material(
      base_color=(0.8, 0.8, 0.8),
      specular_roughness=0.15 if reflective else 0.75,
      textures=((Slot.BASE_COLOR, TextureRef(tex)),),
    )
  )
  pts = np.array(
    [
      [-0.5, -0.5, 0.0],
      [0.5, -0.5, 0.0],
      [0.5, 0.5, 0.0],
      [-0.5, 0.5, 0.0],
    ],
    dtype=np.float32,
  )
  tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
  uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
  mesh = b.add_mesh(pts, tris, uvs=uvs)
  b.add_instance(
    InstanceKind.MESH,
    mesh=mesh,
    material=mat,
    xform=at((0.0, 0.0, 0.0), scale=(2.0, 1.0, 1.0) if stretched else (1.0, 1.0, 1.0)),
  )
  if emissive_panel:
    m_em = b.add_material(Material(base_color=(1.0, 1.0, 1.0), emission_color=(1.0, 0.95, 0.9), emission_luminance=25.0))
    b.add_instance(InstanceKind.MESH, mesh=mesh, material=m_em, xform=at((0.0, 0.0, 2.5)))
  if ies_n > 0:
    down_txt = ies_io.read(str(IES_DIR / "downlight_1995.ies"))
    for k in range(ies_n):
      b.add_light(
        Light(
          kind=LightKind.SPHERE,
          intensity=200.0,
          radius=0.05,
          xform=at((float(k % 10) - 4.5, float(k // 10) - 2.0, 3.0)),
          shaping=Shaping(cone_angle=180.0, ies=down_txt, ies_normalize=True),
        )
      )
  else:
    b.add_light(Light.sun((0.2, -0.4, -1.0), illuminance=5.0))
  if light_linking:
    b.set_light_linking(light_link=[0x1], shadow_link=[0x1], inst_light_link=[0x1], inst_shadow_link=[0x1])
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.4))
  b.add_camera("main", Camera(xform=at((0.0, -3.0, 1.5)), focal_length=24.0))
  return b.build()


def _reflective_room() -> rw.Scene:
  """Reflective PBR room with glossy floor, chrome spheres, and 2 soft-shadow area lights."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.72), specular_roughness=0.8))
  floor = b.add_material(rw.Material(base_color=(0.35, 0.32, 0.28), specular_roughness=0.22, base_metalness=0.2))
  chrome = b.add_material(rw.Material(base_color=(0.9, 0.9, 0.92), specular_roughness=0.12, base_metalness=0.95))
  red = b.add_material(rw.Material(base_color=(0.8, 0.15, 0.12), specular_roughness=0.35))
  b.add_instance("box", size=(3.0, 3.0, 0.05), xform=at((0.0, 0.0, -0.05)), material=floor)
  b.add_instance("box", size=(3.0, 3.0, 0.05), xform=at((0.0, 0.0, 2.55)), material=wall)
  b.add_instance("box", size=(0.05, 3.0, 1.3), xform=at((-3.0, 0.0, 1.25)), material=wall)
  b.add_instance("box", size=(0.05, 3.0, 1.3), xform=at((3.0, 0.0, 1.25)), material=wall)
  b.add_instance("box", size=(3.0, 0.05, 1.3), xform=at((0.0, 3.0, 1.25)), material=wall)
  b.add_instance("box", size=(3.0, 0.05, 1.3), xform=at((0.0, -3.0, 1.25)), material=wall)
  b.add_instance("sphere", size=(0.45, 0.45, 0.45), xform=at((-0.6, 0.5, 0.45)), material=chrome)
  b.add_instance("sphere", size=(0.4, 0.4, 0.4), xform=at((0.65, 0.4, 0.4)), material=red)
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=60.0, radius=0.25, xform=at((-0.8, -0.5, 2.1))))
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=45.0, radius=0.25, xform=at((0.9, -0.3, 2.0))))
  return b.build()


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


def test_gi_lights_a_world_whose_sky_was_dark_at_the_bake() -> None:
  """With world 0's sky off (`env_intensity=0`) world 1's (`env_intensity=2`) still lights it."""
  b = rw.SceneBuilder()
  wall = b.add_material(
    rw.Material(base_color=(0.8, 0.8, 0.8), base_metalness=0.0, specular_weight=0.0, specular_roughness=1.0)
  )
  # Open-top floor + 3 walls so probes see the sky.
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=at((0.0, 0.0, -0.05)), material=wall)
  b.add_instance("box", size=(2.0, 0.05, 1.0), xform=at((0.0, 2.0, 1.0)), material=wall)
  b.add_environment(rw.scene.EnvironmentLight(intensity=5.0))
  scene_host = b.build()

  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(scene_host)
    settings = rw.RenderSettings(
      outputs=rw.Outputs.of("hdr", "indirect"),
      performance=rw.settings.Performance(traversal="software"),
      gi=rw.settings.GI(enabled=True, spacing=1.0, max_probes=32, rays=64, bake_updates=4),
      environment=rw.settings.Environment(enabled=True),
    )
    per_world = rw.PerWorld(env=["intensity"])
    with rw.Renderer(
      gpu, nworld=2, cameras=[rw.CameraSpec(fovy=90.0)], resolution=(8, 8), settings=settings, per_world=per_world
    ) as r:
      r.camera_pose.assign(np.tile(np.array([0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0], np.float32), (2, 1, 1)))
      r.per_world["env.intensity"].assign(np.array([0.0, 2.0], np.float32))
      r.render()
      assert r.outputs.indirect is not None
      ind = r.outputs.indirect.numpy()[:, 0, ..., :3].astype(np.float64)
      assert ind[0].mean() < 1e-4, f"World 0 (env=0) should have 0 sky GI, got {ind[0].mean()}"
      assert ind[1].mean() > 0.1, f"World 1 (env=2) failed to revive sky baked at env=0: got {ind[1].mean()}"


def test_relight_resolve_dim_to_bright_overflow_and_neutral_dark_floor() -> None:
  """`relight.resolve` uses an absolute floor for `dark` (catching tiny neutral references) AND
  spills `e_mine > RATIO_MAX * e_ref` overflow into `out_delta` so >16x dim->bright DR
  reconstructs `e_mine` without clipping at 16x."""
  dev = wp.get_device("cpu")
  vol_scale = 1.0
  field = gi_probes.RelightField()
  field.counts = wp.vec3i(1, 1, 1)
  field.tiles = 1
  field.rows = 2
  texels = wp.zeros((1, 6 * 2, 1, 4), dtype=wp.float16, device=dev)
  delta_texels = wp.zeros_like(texels)
  traced = wp.zeros((2, 6), dtype=wp.vec3, device=dev)
  traced_delta = wp.zeros((2, 6), dtype=wp.vec3, device=dev)
  ref_e = wp.zeros(6, dtype=wp.vec3, device=dev)
  # 2 worlds, 1 cell, 1 sample * 6 faces, vec3.
  sums = np.zeros((2, 1, 6, 3), dtype=np.float32)
  ref = np.zeros((1, 1, 6, 3), dtype=np.float32)
  # World 0: lit reference 0.01 -> mine 1.0 (100x brighter, exceeds RATIO_MAX=16).
  ref[0, 0, :, :] = 0.01
  sums[0, 0, :, :] = 1.0
  # World 1: tiny neutral dark reference 1e-8 -> mine 2.0 (previously missed `dark = 1e-4 * mean`).
  # Test with a second launch using ref = 1e-8.
  sample_w = wp.ones((1, 1), dtype=float, device=dev)
  face_w = wp.ones(6, dtype=float, device=dev)
  gate = wp.ones(1, dtype=int, device=dev)
  changed = wp.ones(2, dtype=wp.int32, device=dev)

  # Case 1: 100x dim -> bright (e_ref=0.01, e_mine=1.0)
  wp.launch(
    gi_relight.resolve,
    dim=(1, 6),
    inputs=[
      field,
      wp.array(sums[:1], dtype=wp.vec3, device=dev),
      wp.array(ref, dtype=wp.vec3, device=dev),
      sample_w,
      face_w,
      vol_scale,
      gate,
      changed,
    ],
    outputs=[texels, delta_texels, traced, traced_delta, ref_e],
    device=dev,
  )
  r0 = traced.numpy()[0, 0]
  d0 = traced_delta.numpy()[0, 0]
  recon0 = r0 * 0.01 + d0 / vol_scale
  np.testing.assert_allclose(r0, [16.0, 16.0, 16.0], rtol=1e-4)
  np.testing.assert_allclose(recon0, [1.0, 1.0, 1.0], rtol=1e-3)
  np.testing.assert_allclose(ref_e.numpy()[0], [0.01, 0.01, 0.01], rtol=1e-4)

  # Case 1b: pure linear 200x ramp in store_linear spills (200 - 16) * ref_e into delta_texels.
  ratio_200 = wp.full((1, 6), wp.vec3(200.0, 200.0, 200.0), dtype=wp.vec3, device=dev)
  lin_auth = wp.array([gi_slots.AUTHORED], dtype=wp.int32, device=dev)
  dummy_p = wp.ones((1, 2), dtype=wp.vec3, device=dev)
  wp.launch(
    gi_relight.store_linear,
    dim=(1, 6),
    inputs=[field, ratio_200, ref_e, traced_delta, dummy_p, dummy_p, dummy_p, lin_auth, gate, vol_scale],
    outputs=[texels, delta_texels],
    device=dev,
  )
  t_lin = texels.numpy()[0, 0, 0, :3].astype(np.float32) + 1.0
  d_lin = delta_texels.numpy()[0, 0, 0, :3].astype(np.float32)
  np.testing.assert_allclose(t_lin, [16.0, 16.0, 16.0], rtol=1e-3)
  np.testing.assert_allclose(t_lin * 0.01 + d_lin / vol_scale, [2.0, 2.0, 2.0], rtol=2e-3)

  # Case 2: tiny neutral dark reference (e_ref=1e-8, e_mine=2.0)
  ref_dark = np.full((1, 1, 6, 3), 1.0e-8, dtype=np.float32)
  sums_dark = np.full((1, 1, 6, 3), 2.0, dtype=np.float32)
  wp.launch(
    gi_relight.resolve,
    dim=(1, 6),
    inputs=[
      field,
      wp.array(sums_dark, dtype=wp.vec3, device=dev),
      wp.array(ref_dark, dtype=wp.vec3, device=dev),
      sample_w,
      face_w,
      vol_scale,
      gate,
      changed,
    ],
    outputs=[texels, delta_texels, traced, traced_delta, ref_e],
    device=dev,
  )
  r1 = traced.numpy()[0, 0]
  d1 = traced_delta.numpy()[0, 0]
  recon1 = r1 * 1.0e-8 + d1 / vol_scale
  np.testing.assert_allclose(recon1, [2.0, 2.0, 2.0], rtol=1e-3)


def test_relight_slots_decouple_emissive_from_env_intensity() -> None:
  """`slots.slot_power` keeps a separate constant emissive/ambient slot at 1.0 when `env_intensity`
  drops to 0.0."""
  dev = wp.get_device("cpu")
  packed = wp.zeros((2, 1), dtype=punctual_lib.Light, device=dev)
  slot_of = wp.array([0], dtype=wp.int32, device=dev)
  env_int = wp.array([0.0, 3.0], dtype=float, device=dev)
  power = wp.zeros((2, 3), dtype=wp.vec3, device=dev)  # 1 light + 1 sky + 1 const
  wp.launch(
    gi_slots.slot_power,
    dim=2,
    inputs=[packed, slot_of, env_int, wp.ones(1, dtype=int, device=dev)],
    outputs=[power],
    device=dev,
  )
  p = power.numpy()
  np.testing.assert_allclose(p[0, 1], [0.0, 0.0, 0.0], atol=1e-6)  # sky = 0
  np.testing.assert_allclose(p[0, 2], [1.0, 1.0, 1.0], atol=1e-6)  # const = 1
  np.testing.assert_allclose(p[1, 1], [3.0, 3.0, 3.0], atol=1e-6)  # sky = 3
  np.testing.assert_allclose(p[1, 2], [1.0, 1.0, 1.0], atol=1e-6)  # const = 1


def test_relight_step_zero_d2h_sync_on_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
  """Eager `Relight.step()` performs 0 `host_copy` D2H syncs on CUDA."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_weight=0.0, specular_roughness=1.0))
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=at((0.0, 0.0, -0.05)), material=wall)
  b.add_instance("box", size=(2.0, 0.05, 1.5), xform=at((0.0, 2.0, 1.5)), material=wall)
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=50.0, radius=0.05, xform=at((0.0, 0.0, 1.5))))
  scene_host = b.build()

  has_cuda = wp.get_cuda_device_count() > 0
  dev_name = "cuda:0" if has_cuda else "cpu"
  with wp.ScopedDevice(dev_name):
    gpu = rw.upload(scene_host)
    settings = rw.RenderSettings(
      outputs=rw.Outputs.of("hdr"),
      performance=rw.settings.Performance(traversal="auto" if has_cuda else "software"),
      gi=rw.settings.GI(enabled=True, spacing=1.0, max_probes=32, rays=32, bake_updates=2),
      environment=rw.settings.Environment(enabled=False),
    )
    per_world = rw.PerWorld(material=["base_color"])
    with rw.Renderer(
      gpu, nworld=2, cameras=[rw.CameraSpec(fovy=90.0)], resolution=(8, 8), settings=settings, per_world=per_world
    ) as r:
      r.camera_pose.assign(np.tile(np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], np.float32), (2, 1, 1)))
      r.per_world["material.base_color"].assign(np.array([[[0.7, 0.7, 0.7, 1.0]], [[0.9, 0.2, 0.2, 1.0]]], np.float32))
      r.render()  # initial bake (creates Relight)
      assert r.debug.gi_volume is not None and r.debug.gi_volume.relight is not None
      assert not gi_relight._host_skip_allowed(type("_FakeCuda", (), {"is_cuda": True})(), capturing=False)

      if not has_cuda:
        # Exercise the CUDA device-predicated path in Relight.step() on CPU-only runners.
        monkeypatch.setattr(gi_relight, "_host_skip_allowed", lambda _dev, *, capturing: False)

      def _forbid_host_copy(*_a: object, **_kw: object) -> object:
        raise AssertionError("Relight.step() must not perform synchronous host_copy D2H sync on CUDA")

      monkeypatch.setattr(gi_relight, "host_copy", _forbid_host_copy)
      # Steady-state and DR-changed frames must both perform 0 host_copy syncs in Relight.step().
      r.render()
      r.per_world["material.base_color"].assign(np.array([[[0.7, 0.7, 0.7, 1.0]], [[0.2, 0.2, 0.9, 1.0]]], np.float32))
      r.render()


def test_blend_irradiance_drops_light_met_by_one_ray_only() -> None:
  """`blend_irradiance` keeps a uniform light exact, cuts a 1000x spike that one ray meets (a
  candle flame) down to the rest, its hue kept, and keeps all the light of one that two rays
  meet (a window)."""
  dev = wp.get_device("cpu")
  settings = rw.settings.GI(spacing=1.0, max_probes=1, rays=32)
  vol = gi_probes.Volume()
  pv = rw.core.shade.gi.ProbeVolume(np.zeros(3), np.ones(3), spacing=1.0, cell=0.25, settings=settings, scale=1.0, device=dev)
  pv.directions()
  ray_rad, ray_sky = pv.ray_buffers()
  ray_sky.fill_(0.0)

  # 1. White furnace: all rays = (1, 1, 1) -> exact (1, 1, 1).
  furnace = np.ones((1, 32, 4), np.float32)
  ray_rad.assign(furnace)
  pv._blend_chunk(0, 1, 0.0, gate=pv.always)
  irr_furnace = pv.struct.irradiance.numpy()[0, :, :3].astype(np.float32)
  np.testing.assert_allclose(irr_furnace, 1.0, rtol=2e-3)

  # 2. Single 1000x warm candle firefly ray among 0.5 rays -> strongly suppressed (< 2.5), warm hue.
  spike = np.full((1, 32, 4), 0.5, np.float32)
  spike[:, :, 3] = 1.0
  spike[0, 0, :3] = (1000.0, 500.0, 100.0)
  ray_rad.assign(spike)
  pv._blend_chunk(0, 1, 0.0, gate=pv.always)
  irr_spike = pv.struct.irradiance.numpy()[0, :, :3].astype(np.float32)
  assert float(irr_spike.max()) < 2.5, f"Firefly spike was not clamped: max={float(irr_spike.max())}"
  # Hue preserved: R > G > B where the candle contributed.
  bright_t = int(np.asarray(np.argmin(irr_spike[:, 2])).item())
  assert irr_spike[bright_t, 0] > irr_spike[bright_t, 1] > irr_spike[bright_t, 2]

  # 3. A window two rays meet: the full cosine-weighted mean.
  window = np.zeros((1, 32, 4), np.float32)
  window[:, :, 3] = 1.0
  window[0, :2, :3] = 1000.0
  ray_rad.assign(window)
  pv._blend_chunk(0, 1, 0.0, gate=pv.always)
  lobes = pv.irradiance_lobes
  ray, weight, count = lobes.ray.numpy(), lobes.weight.numpy(), lobes.count.numpy()
  irr_window = pv.struct.irradiance.numpy()[0, :, 0].astype(np.float32)
  for t, n in enumerate(count):
    hit = weight[t, :n][ray[t, :n] < 2]
    if len(hit) == 2:
      assert irr_window[t] == pytest.approx(1000.0 * hit.sum() / weight[t, :n].sum(), rel=2e-3)
  _ = vol


def test_cache_keys_usd_digest_and_gi_key(tmp_path: Path) -> None:
  """The `.rayw` key holds the digest of the converter's code, and `gi_key` hashes portals and
  light links."""
  from raywarp.cache.code_version import code_version
  from raywarp.core.pipeline import bake_keys
  from raywarp.formats.usd import api as usd_api

  assert code_version(*usd_api.CODE) in usd_api.cache_key(tmp_path / "dummy.usda").code

  # gi_key changes when portals or light_link_mask change.
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=1.0))
  b.add_instance("box", size=(2.0, 2.0, 0.05), material=mat)
  b.add_light(rw.Light(kind=rw.scene.LightKind.RECT, intensity=50.0, width=1.0, height=1.0, xform=at((0.0, 0.0, 2.0))))
  host = b.build()

  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(host)
    settings = rw.RenderSettings(
      outputs=rw.Outputs.of("hdr"),
      performance=rw.settings.Performance(traversal="software"),
      gi=rw.settings.GI(enabled=True, spacing=1.0, max_probes=16, rays=16, bake_updates=1),
    )
    with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec()], resolution=(8, 8), settings=settings) as r:
      r.camera_pose.assign(np.array([[[0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0]]], np.float32))
      r.render()
      ctx = r.context()
      vol = r.debug.gi_volume
      assert vol is not None
      frame = r._frame()
      see = np.ones(gpu.ninstance, dtype=np.int32)
      hidden = np.zeros(gpu.ninstance, dtype=np.bool_)
      k_base = bake_keys.gi_key(ctx, frame, frame_structs.lights_struct(ctx, None), vol.groups, see_host=see, hidden=hidden)
      assert k_base is not None

      # Change portals -> gi_key must differ.
      import dataclasses

      p_one = portals_lib.HostPortals(
        center=np.array([[0.0, 1.0, 1.0]], np.float32),
        axis_x=np.array([[1.0, 0.0, 0.0]], np.float32),
        axis_y=np.array([[0.0, 0.0, 1.0]], np.float32),
        normal=np.array([[0.0, -1.0, 0.0]], np.float32),
        half=np.array([[0.5, 0.5]], np.float32),
      )
      ctx_p = dataclasses.replace(ctx, scene=dataclasses.replace(ctx.scene, portals=p_one))
      k_portal = bake_keys.gi_key(
        ctx_p, frame, frame_structs.lights_struct(ctx_p, None), vol.groups, see_host=see, hidden=hidden
      )
      assert k_portal is not None and k_portal.hexdigest() != k_base.hexdigest()

      # Change light_link_mask -> gi_key must differ.
      ctx_ll = dataclasses.replace(ctx, scene=dataclasses.replace(ctx.scene, light_link_mask=np.array([0x3], np.uint64)))
      k_ll = bake_keys.gi_key(ctx_ll, frame, frame_structs.lights_struct(ctx_ll, None), vol.groups, see_host=see, hidden=hidden)
      assert k_ll is not None and k_ll.hexdigest() != k_base.hexdigest()


def test_cached_gi_with_update_every_prepares_probe_geometry_frame1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Cache-restored GI with `gi.update_every > 0` eagerly prepares `_probe_geometry` on frame 1 so
  frame 2 never hits `host_copy` inside graph capture."""
  monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path))
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=1.0))
  b.add_instance("box", size=(2.0, 2.0, 0.05), material=mat)
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=50.0, radius=0.05, xform=at((0.0, 0.0, 2.0))))
  host = b.build()

  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
    gi=rw.settings.GI(enabled=True, spacing=1.0, max_probes=16, rays=16, bake_updates=1, update_every=2),
  )
  # First renderer populates the disk bake cache.
  with (
    wp.ScopedDevice("cpu"),
    rw.Renderer(rw.upload(host), nworld=1, cameras=[rw.CameraSpec()], resolution=(8, 8), settings=settings) as r1,
  ):
    r1.camera_pose.assign(np.array([[[0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0]]], np.float32))
    r1.render()

  # Second renderer restores GI from cache: frame 1 must still prepare software BVH & static mask!
  with (
    wp.ScopedDevice("cpu"),
    rw.Renderer(rw.upload(host), nworld=1, cameras=[rw.CameraSpec()], resolution=(8, 8), settings=settings) as r2,
  ):
    r2.camera_pose.assign(np.array([[[0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0]]], np.float32))
    r2.render()
    assert r2._baked._static_mask is not None
    assert r2.context().software.bvh is not None
    # Frame 2 (periodic GI update) runs cleanly without needing a late BVH build.
    r2.render()


def test_gi_bounce_radiance_directional_vs_uniform_furnace() -> None:
  """`ambient.gi_bounce_radiance` reduces to exact `max(probes - sky_sh * v, 0)` on uniform skies
  (exact white furnace), returns full `probes` in closed rooms (`v == 0`), and removes spurious
  unsubtracted upper-sky diffuse wash on directional upper-sky / dark-lower-hemisphere HDRIs."""
  # 1) Uniform 2.5 sky -> exact match with `max(probes - 2.5 * v, 0)` across all normals & v.
  b_u = rw.SceneBuilder()
  m = b_u.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.5))
  b_u.add_instance("plane", size=(4.0, 4.0, 0.1), material=m, xform=at((0.0, 0.0, 0.0)))
  b_u.add_environment(
    rw.scene.EnvironmentLight(
      texture=b_u.add_texture(np.full((16, 32, 3), 2.5, dtype=np.float32), colorspace="linear", wrap=("repeat", "clamp"))
    )
  )
  # 2) Directional sky: bright upper hemisphere (10.0), dark lower hemisphere (0.05).
  sky_dir = np.full((32, 64, 3), 10.0, dtype=np.float32)
  sky_dir[16:, :] = 0.05
  b_d = rw.SceneBuilder()
  m2 = b_d.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.5))
  b_d.add_instance("plane", size=(4.0, 4.0, 0.1), material=m2, xform=at((0.0, 0.0, 0.0)))
  b_d.add_environment(
    rw.scene.EnvironmentLight(texture=b_d.add_texture(sky_dir, colorspace="linear", wrap=("repeat", "clamp")))
  )

  normals = np.array([[0.0, -1.0, 0.0], [0.0, -0.8, -0.6], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float32)
  probes_u = np.array(
    [[0.4, 0.3, 0.2, 0.0], [1.6, 1.4, 1.2, 0.35], [2.4, 2.2, 2.0, 0.7], [3.0, 2.8, 2.6, 1.0]],
    dtype=np.float32,
  )

  with wp.ScopedDevice("cpu"):
    for b, is_dir in ((b_u, False), (b_d, True)):
      gpu = rw.upload(b.build())
      r = rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=35.0)], resolution=(8, 8), settings=rw.RenderSettings())
      try:
        env = frame_structs.environment(r.context(), r.debug.frame(None))
        out = wp.empty(4, dtype=wp.vec3, device=CPU)
        if not is_dir:
          wp.launch(
            _eval_gi_bounce,
            dim=4,
            inputs=[env, wp.array(normals, dtype=wp.vec3, device=CPU), wp.array(probes_u, dtype=wp.vec4, device=CPU)],
            outputs=[out],
            device=CPU,
          )
          expected = np.maximum(probes_u[:, :3] - 2.5 * probes_u[:, 3:4], 0.0)
          np.testing.assert_allclose(out.numpy(), expected, atol=1e-4, rtol=1e-4)
        else:
          # Equator normal (f_up=0.5, f_down=0.5): ground blocks dark lower hemisphere (v=0.5), so
          # probes[0..2] holds ~5.0 of unoccluded upper sky (not 2.5); bounce must be ~0, not ~2.5.
          sh_out = wp.empty(1, dtype=wp.vec3, device=CPU)
          wp.launch(_eval_sh9_one, dim=1, inputs=[env, wp.vec3(0.0, -1.0, 0.0)], outputs=[sh_out], device=CPU)
          sh_eq = float(sh_out.numpy()[0, 0])
          eq_normals = np.tile(np.array([0.0, -1.0, 0.0], dtype=np.float32), (4, 1))
          probes_d = np.array(
            [
              [sh_eq, sh_eq, sh_eq, 0.5],  # equator over dark floor: pure sky, zero bounce
              [sh_eq, sh_eq, sh_eq, 0.0],  # closed room: full bounce preserved
              [sh_eq, sh_eq, sh_eq, 1.0],  # open sky: zero bounce
              [sh_eq + 0.5, sh_eq + 0.5, sh_eq + 0.5, 0.5],  # equator with 0.5 actual bounce
            ],
            dtype=np.float32,
          )
          wp.launch(
            _eval_gi_bounce,
            dim=4,
            inputs=[env, wp.array(eq_normals, dtype=wp.vec3, device=CPU), wp.array(probes_d, dtype=wp.vec4, device=CPU)],
            outputs=[out],
            device=CPU,
          )
          got = out.numpy()[:, 0]
          assert got[0] < 0.1, f"Spurious unsubtracted upper-sky bounce at equator: {got[0]}"
          assert got[1] == pytest.approx(sh_eq, rel=1e-4)  # closed room preserves full probes
          assert got[2] < 1e-4  # open sky -> zero bounce
          assert 0.4 < got[3] < 0.65  # actual 0.5 bounce preserved cleanly
      finally:
        r.close()


def test_gi_lobe_ambient_energy_conservation() -> None:
  """`lobe_ambient` does not double-count sky irradiance inside GI probes while preserving exact
  white-furnace energy."""
  dev = wp.get_device("cpu")
  white_img = np.ones((8, 16, 3), dtype=np.float32)
  env_tex = envmap.build_environments([white_img], device=dev)

  env = EnvironmentArrays()
  env.env_radiance = env_tex.radiance
  env.env_prefiltered = env_tex.prefiltered
  env.env_maps = env_tex.table
  env.env_id = wp.zeros(1, dtype=int, device=dev)
  env.env_yaw = wp.zeros(1, dtype=float, device=dev)
  env.env_intensity = wp.ones(1, dtype=float, device=dev)
  env.ambient_radiance = wp.zeros(1, dtype=wp.vec3, device=dev)
  env.exposure = wp.ones(1, dtype=float, device=dev)
  env.view_exposure = wp.zeros(0, dtype=float, device=dev)
  env.bits = toggles.SETTING_ENV_LIT | toggles.SETTING_GI
  p = Params()
  p.rt.flags = toggles.ENV_LIT | toggles.GI
  env.params = p

  @wp.kernel
  @concrete(env_in=RichEnvironmentArrays)
  def _check_lobe(env_in: RichEnvironmentArrays, out: wp.array[wp.vec3]):
    n = wp.vec3(0.0, 0.0, 1.0)
    cavity = wp.vec4(0.5, 0.5, 0.5, 0.5)
    furnace = wp.vec4(1.0, 1.0, 1.0, 0.5)
    # 0: half-occluded black cavity under white sky -> probes = (0.5, 0.5, 0.5, sky_vis=0.5).
    cavity_bounce = ambient.gi_bounce_radiance(env_in, 0, n, cavity)
    c_cav, _ = lobe_ambient(env_in, 0, n, n, 1.0, 0.25, 0.5, wp.vec3(0.0), cavity, cavity_bounce, 1.0, 1.0, 0.0)
    # 1: white furnace -> probes = (1.0, 1.0, 1.0, sky_vis=0.5).
    furnace_bounce = ambient.gi_bounce_radiance(env_in, 0, n, furnace)
    c_fur, _ = lobe_ambient(env_in, 0, n, n, 1.0, 0.25, 0.5, wp.vec3(0.0), furnace, furnace_bounce, 1.0, 1.0, 0.0)
    out[0] = c_cav
    out[1] = c_fur

  out = wp.zeros(2, dtype=wp.vec3, device=dev)
  wp.launch(_check_lobe, dim=1, inputs=[rich_env_from(env)], outputs=[out], device=dev)
  res = out.numpy()
  # Cavity: must be ~0.5 (old formula double-counted sky to 0.75!).
  np.testing.assert_allclose(res[0], [0.5, 0.5, 0.5], atol=2e-2)
  # White furnace: must stay ~1.0.
  np.testing.assert_allclose(res[1], [1.0, 1.0, 1.0], atol=2e-2)


def test_gi_bake_updates_rebuild_gi() -> None:
  rows = {r.name: r for r in rw.RenderSettings.fields_table()}
  assert rows["gi.bake_updates"].rebuild == "gi"
  s1 = rw.RenderSettings(gi=rw.settings.GI(bake_updates=2))
  s2 = rw.RenderSettings(gi=rw.settings.GI(bake_updates=6))
  assert s1.rebuild_inputs("gi") != s2.rebuild_inputs("gi")


def test_relight_store_linear_preserves_traced_delta_when_authored_nonzero() -> None:
  """`store_linear` on a `TRACED` world scales `traced_delta` by total power ratio when all
  authored channels are non-zero instead of zeroing `traced_delta`."""
  field = gi_relight.RelightField()
  field.counts = wp.vec3i(1, 1, 1)
  field.tiles = gi_relight.FACES
  field.origin = wp.vec3(0.0)
  field.inv_cell = wp.vec3(1.0)
  n = gi_relight.FACES  # 1 cell * 6 faces
  ratio = wp.ones((1, n), dtype=wp.vec3, device="cpu")
  traced_delta = wp.full((1, n), wp.vec3(0.5, 1.0, 0.25), dtype=wp.vec3, device="cpu")
  # Authored power is non-zero in all channels; world power doubled (2x) from base_power.
  authored_power = wp.array([[[10.0, 10.0, 10.0]]], dtype=wp.vec3, device="cpu")
  base_power = wp.array([[[10.0, 10.0, 10.0]]], dtype=wp.vec3, device="cpu")
  power = wp.array([[[20.0, 20.0, 20.0]]], dtype=wp.vec3, device="cpu")
  linear = wp.array([gi_relight.TRACED], dtype=wp.int32, device="cpu")
  gate = wp.zeros(1, dtype=int, device="cpu")
  ref_e = wp.zeros(n, dtype=wp.vec3, device="cpu")
  texels = wp.zeros((n, 1, 1, 4), dtype=wp.float16, device="cpu")
  delta_texels = wp.zeros((n, 1, 1, 4), dtype=wp.float16, device="cpu")
  wp.launch(
    gi_relight.store_linear,
    dim=(1, n),
    inputs=[field, ratio, ref_e, traced_delta, power, base_power, authored_power, linear, gate, 1.0],
    outputs=[texels, delta_texels],
    device="cpu",
  )
  got = delta_texels.numpy().astype(np.float32)
  # 2x power ratio doubles traced_delta (0.5, 1.0, 0.25) -> (1.0, 2.0, 0.5).
  for f in range(gi_relight.FACES):
    np.testing.assert_allclose(got[f, 0, 0, :3], [1.0, 2.0, 0.5], rtol=1e-2)


@pytest.mark.slow  # full GI bake + relight on CPU (~4.3 s warm / >10 s cold)
def test_relight_unchanged_emits_zero_rays(monkeypatch: pytest.MonkeyPatch) -> None:
  """`gi.relight='on_change'` sets `any_active=0` and emits 0 rays on unchanged frames."""
  from raywarp.core.shade.gi import relight as gi_relight

  gpu = rw.upload(_test_scene(ncam=1, textured=False), device="cpu")
  s_gi = RenderSettings().replace(rw.FAST).replace(gi=GI(enabled=True, relight="on_change"))
  pw = rw.PerWorld(material=["base_color"])
  with rw.Renderer(gpu, nworld=2, resolution=(16, 16), settings=s_gi, per_world=pw) as r:
    colors = np.zeros((2, 3, 4), dtype=np.float32)
    colors[0, :, :3] = (0.7, 0.7, 0.7)
    colors[1, :, :3] = (0.9, 0.2, 0.2)
    colors[..., 3] = 1.0
    r.per_world["material.base_color"].assign(colors)
    # Frame 1: initial GI bake + relight state initialized.
    r.render()
    assert r.debug.gi_volume is not None and r.debug.gi_volume.relight is not None
    # Simulate CUDA device-side path (zero host syncs, device-side any_active skip).
    monkeypatch.setattr(gi_relight, "_host_skip_allowed", lambda _dev, *, capturing: False)
    orig_pg = r._baked._probe_geometry
    reused_frame_colors: list[bool] = []

    def _spy_pg(ctx, frame, backend, **kw):
      geo = orig_pg(ctx, frame, backend, **kw)
      reused_frame_colors.append(geo.instance_color is frame.instance_color)
      return geo

    monkeypatch.setattr(r._baked, "_probe_geometry", _spy_pg)
    r.render()
    rel = r.debug.gi_volume.relight
    assert int(rel._step_flags.numpy()[1]) == 0, "expected any_active=0 on unchanged frame"
    assert reused_frame_colors and all(reused_frame_colors), "static scene must reuse frame.instance_color"


def test_ddgi_adaptive_hysteresis_softened_knee_and_floor() -> None:
  """`_adaptive_ddgi_blend` stays at `h_max` (0.93) for `rel <= 0.45` and floors at `h_min = 0.35`
  for `rel >= 0.85` (eliminating bottom-wall 1-SPP GI flicker)."""

  # `rel = |new - old| / max(old, new)`: `new = 1 / (1 - target_rel)` achieves exact `target_rel`!
  @wp.kernel(enable_backward=False)
  def _eval_h(target_rels: wp.array1d[float], out: wp.array1d[float]):
    i = wp.tid()
    r = target_rels[i]
    prev = wp.vec4(1.0, 1.0, 1.0, 1.0)
    new_v = 1.0 / wp.max(1.0 - r, 1.0e-4)
    curr = wp.vec3(new_v, new_v, new_v)
    blended = gi_kernels._adaptive_ddgi_blend(prev, curr, 1.0, 0.93)
    diff = new_v - 1.0
    out[i] = wp.where(diff > 1.0e-5, 1.0 - (blended[0] - 1.0) / wp.max(diff, 1.0e-5), 0.93)

  rels_np = np.array([0.0, 0.30, 0.45, 0.65, 0.85, 0.95], dtype=np.float32)
  with wp.ScopedDevice(CPU):
    out = wp.empty(len(rels_np), dtype=float, device=CPU)
    wp.launch(_eval_h, dim=len(rels_np), inputs=[wp.array(rels_np, dtype=float, device=CPU)], outputs=[out], device=CPU)
    got = out.numpy()

  assert got[0] == pytest.approx(0.93, abs=1e-5)
  assert got[1] == pytest.approx(0.93, abs=1e-5)
  assert got[2] == pytest.approx(0.93, abs=1e-5)
  assert 0.35 < got[3] < 0.93
  assert got[4] == pytest.approx(0.35, abs=1e-5)
  assert got[5] == pytest.approx(0.35, abs=1e-5)


@pytest.mark.slow  # ~8.5s full CPU GI bake + nonlinear rebake + update_gi render
def test_gi_tracks_wall_colour_and_update_gi() -> None:
  """A wall colour written in place changes the indirect light; `update_gi()` adds one update."""
  with wp.ScopedDevice("cpu"):
    b = _box_room_builder(nlight=1, wall_color=(0.8, 0.2, 0.2))
    scene = rw.upload(b.build())
    settings = rw.RenderSettings(
      outputs=rw.Outputs.of("hdr", "indirect"),
      performance=rw.settings.Performance(traversal="software"),
      environment=rw.settings.Environment(enabled=False),
      exposure=rw.settings.Exposure(mode="manual", ev100=4.0),
      gi=rw.settings.GI(enabled=True, spacing=0.6, max_probes=64, rays=32, bake_updates=2),
    )
    pw = rw.PerWorld(material=["base_color"])
    with rw.Renderer(
      scene, nworld=1, cameras=[rw.CameraSpec(fovy=70.0)], resolution=(8, 8), settings=settings, per_world=pw
    ) as r:
      r.camera_pose.assign(np.array([[[0.0, -1.2, 1.0, 0.70710677, 0.0, 0.0, 0.70710677]]], np.float32))
      r.render()
      assert r.debug.gi_volume is not None
      assert r.debug.gi_rebakes().relights.tolist() == [0]
      assert r.outputs.indirect is not None
      ind_red = r.outputs.indirect.numpy()[0, 0].copy()
      assert ind_red[..., 0].mean() > ind_red[..., 2].mean()

      # Non-linear wall albedo change (red -> blue) re-lights the volume, without another bake.
      r.per_world["material.base_color"].assign(np.array([[[0.2, 0.2, 0.8, 1.0]]], np.float32))
      r.render()
      assert r.debug.gi_rebakes().relights.tolist() == [1]
      assert len(r.debug.gi_rebakes().bakes) == 1
      ind_blue = r.outputs.indirect.numpy()[0, 0].copy()
      assert ind_blue[..., 2].mean() > ind_blue[..., 0].mean()

      # Explicit `update_gi()` adds one update.
      updates_before = r.debug.gi_rebakes().updates
      r.update_gi(updates=1)
      r.render()
      assert r.debug.gi_rebakes().updates == updates_before + 1


def test_nworld1_reset_worlds_matches_fresh_cold_bake() -> None:
  """After a dynamic sun sweep on `nworld=1`, restoring the original sun direction and calling
  `reset_worlds()` produces bit-identical GI irradiance to a fresh cold renderer (zero stale
  probe blotches), even when `reset_worlds()` is called on a still sun frame."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.8, 0.75, 0.7), specular_roughness=0.9))
  red = b.add_material(rw.Material(base_color=(0.85, 0.15, 0.10), specular_roughness=0.9))
  add_box(b, (-1.5, -1.5, -0.1), (1.5, 1.5, 0.0), wall)
  add_box(b, (-1.5, -1.5, 2.0), (1.5, 1.5, 2.1), wall)
  add_box(b, (-1.5, 1.4, 0.0), (1.5, 1.5, 2.0), red)
  add_box(b, (-1.5, -1.5, 0.0), (-1.4, 1.5, 2.0), wall)
  b.add_light(Light.sun((-0.6, 0.4, -0.7), illuminance=50000.0, color=(1.0, 0.95, 0.85)))
  b.add_environment(EnvironmentLight(intensity=500.0, color=(0.5, 0.65, 1.0)))
  scene = rw.upload(b.build(), device="cpu")

  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "indirect"),
    gi=rw.settings.GI(enabled=True, spacing=0.75, max_probes=64, rays=64, bake_updates=3),
    exposure=rw.settings.Exposure(mode="manual", ev100=11.0),
    aa=rw.settings.AntiAliasing(spp=1, mode="none"),
    performance=rw.settings.Performance(traversal="software"),
  )
  pw = rw.PerWorld(light=["dir"])
  pose = look_at_pose((0.8, -1.2, 1.0), (-0.2, 0.8, 0.8)).reshape(1, 1, 7)

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(24, 18), settings=cfg, per_world=pw) as r:
    r.camera_pose.assign(pose)
    base_dir = r.per_world["light.dir"].numpy().copy()
    r.render(seed=1)
    # Sweep the sun direction across 6 frames.
    for k in range(1, 7):
      az = math.radians(15.0 * k)
      d = _unit3(np.array([-0.6 * math.cos(az), 0.6 * math.sin(az), -0.55], dtype=np.float32)).astype(np.float32)
      r.per_world["light.dir"].assign(d.reshape(1, 1, 3))
      r.render(seed=1)

    # Restore original sun direction and call `reset_worlds()` -> cold in-place re-bake!
    r.per_world["light.dir"].assign(base_dir)
    r.reset_worlds()
    r.render(seed=1)
    wp.synchronize()
    assert r.outputs.indirect is not None
    after_reset_ind = r.outputs.indirect.numpy().copy()
    after_reset_rgb = rgb8(r.outputs.rgb)[0, 0]

  with rw.Renderer(
    scene, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(24, 18), settings=cfg, per_world=pw
  ) as fresh:
    fresh.camera_pose.assign(pose)
    fresh.render(seed=1)
    wp.synchronize()
    assert fresh.outputs.indirect is not None
    fresh_ind = fresh.outputs.indirect.numpy().copy()
    fresh_rgb = rgb8(fresh.outputs.rgb)[0, 0]

  np.testing.assert_allclose(after_reset_ind, fresh_ind, rtol=1e-5, atol=1e-6)
  np.testing.assert_array_equal(after_reset_rgb, fresh_rgb)


def test_end_to_end_cornell_color_sweep_tracks_cool_cyan_without_orange_lag() -> None:
  """On an 18-frame warm->cool light color sweep, adaptive hysteresis converges the bounced wall
  irradiance to cool cyan (B > R) instead of lagging warm orange."""
  b = rw.SceneBuilder()
  white = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.9))
  add_box(b, (-1.2, -1.2, -0.05), (1.2, 1.2, 0.0), white)
  add_box(b, (-1.2, -1.2, 2.0), (1.2, 1.2, 2.05), white)
  add_box(b, (-1.2, 1.15, 0.0), (1.2, 1.2, 2.0), white)
  add_box(b, (-1.2, -1.2, 0.0), (-1.15, 1.2, 2.0), white)
  add_box(b, (1.15, -1.2, 0.0), (1.2, 1.2, 2.0), white)
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.SPHERE,
      intensity=4000.0,
      color=(1.0, 0.5, 0.15),
      radius=0.1,
      xform=at((0.0, 0.0, 1.75)),
    )
  )
  scene = rw.upload(b.build(), device="cpu")
  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("indirect"),
    gi=rw.settings.GI(enabled=True, spacing=0.6, max_probes=64, rays=48),
    environment=rw.settings.Environment(enabled=False),
    exposure=rw.settings.Exposure(mode="manual", ev100=6.0),
    aa=rw.settings.AntiAliasing(spp=1, mode="none"),
    performance=rw.settings.Performance(traversal="software"),
  )
  pw = rw.PerWorld(light=["color"])
  pose = look_at_pose((0.0, -0.95, 1.0), (0.0, 1.0, 1.0)).reshape(1, 1, 7)
  c0 = np.array([1.0, 0.5, 0.15], np.float32)
  c1 = np.array([0.15, 0.75, 1.0], np.float32)

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=cfg, per_world=pw) as r:
    r.camera_pose.assign(pose)
    r.render(seed=1)
    for k in range(1, 19):
      u = k / 18.0
      col = (1.0 - u) * c0 + u * c1
      r.per_world["light.color"].assign(col.reshape(1, 1, 3))
      r.render(seed=1)
    wp.synchronize()
    assert r.outputs.indirect is not None
    swept = r.outputs.indirect.numpy()[0, 0].copy()

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=cfg, per_world=pw) as ref:
    ref.camera_pose.assign(pose)
    ref.per_world["light.color"].assign(c1.reshape(1, 1, 3))
    ref.render(seed=1)
    wp.synchronize()
    assert ref.outputs.indirect is not None
    settled = ref.outputs.indirect.numpy()[0, 0].copy()

  # At frame 18, indirect wall bounce must already be cool cyan (B >> R) and close to settled ref!
  assert float(swept[..., 2].mean()) > 1.8 * float(swept[..., 0].mean()), (
    f"indirect GI lagged warm orange: mean RGB={swept.mean(axis=(0, 1))}"
  )
  rel_err = float(np.mean(np.abs(swept - settled))) / max(float(np.mean(settled)), 1e-6)
  assert rel_err < 0.20, f"swept indirect GI lagged settled cyan ref too much: rel_err={rel_err:.3f}"


def test_gi_tracking_light_step_and_post_step_static_zero_rebake_runaway() -> None:
  """Sub-probe-spacing tracking-light motion during `mjw.step()` does NOT overflow `Groups` or
  create a `Relight` volume, and a fresh `FAST` renderer on already-stepped worlds collapses
  into a single tracked group (`vol.relight is None`, 1 bake total, 0 re-bakes on static
  repeats)."""
  mjm = mujoco.MjModel.from_xml_string(_MJCF_TRACKING_LIGHT_ROBOT)
  with wp.ScopedDevice("cpu"):
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=8)
    mjw.forward(m, d)
    gpu = rw_mj.scene(mjm, m, d)

  gi_cfg = rw.settings.GI(enabled=True, spacing=0.8, max_probes=32, rays=32, bake_updates=2, update_every=0)
  bal_cfg = (
    rw.RenderSettings()
    .replace(rw.BALANCED)
    .replace(
      gi=gi_cfg,
      performance=rw.settings.Performance(traversal="software"),
    )
  )
  fast_cfg = (
    rw.RenderSettings()
    .replace(rw.FAST)
    .replace(
      gi=gi_cfg,
      performance=rw.settings.Performance(traversal="software"),
    )
  )

  # 2a. BALANCED: initial bake (K=1), then slight per-world physics divergence (`mjw.step`) within
  #     one probe spacing must NOT drop/re-bake GI or spin up `Relight`.
  with rw.Renderer(gpu, nworld=8, cameras=["main"], resolution=(24, 18), settings=bal_cfg) as r_bal:
    r_bal.render(d)
    vol0 = r_bal.debug.gi_volume
    assert vol0 is not None and vol0.relight is None and vol0.ngroup == 1
    assert len(r_bal.debug.gi_rebakes().bakes) == 1

    # Perturb worlds slightly (< POSITION_QUANTUM * spacing = 0.4 m) and step physics.
    qpos = d.qpos.numpy().copy()
    for w in range(8):
      qpos[w, 0] = 0.01 * w  # 0..7 cm spread across worlds
    d.qpos.assign(qpos)
    with wp.ScopedDevice("cpu"):
      mjw.step(m, d)
    r_bal.render(d)
    r_bal.render(d)
    assert r_bal.debug.gi_volume is vol0, "sub-quantum tracking-light step must not drop/rebake GI!"
    assert vol0.relight is None
    assert len(r_bal.debug.gi_rebakes().bakes) == 1

  # 2b. FAST on ALREADY-STEPPED diverged `d` (reproducing the exact W8 sweep sequence!):
  #     must collapse to K=1 (`vol.relight is None`) and execute 0 re-bakes on static repeats.
  with rw.Renderer(gpu, nworld=8, cameras=["main"], resolution=(24, 18), settings=fast_cfg) as r_fast:
    r_fast.render(d)
    vol_f = r_fast.debug.gi_volume
    assert vol_f is not None
    assert vol_f.relight is None, "diverged sub-quantum worlds must not trigger Relight runaway in FAST"
    assert vol_f.ngroup == 1
    for _ in range(4):
      r_fast.render(d)
    assert r_fast.debug.gi_volume is vol_f
    assert len(r_fast.debug.gi_rebakes().bakes) == 1


def test_gi_window_90deg_corner_no_svopp_leak() -> None:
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
      gi = r._baked.gi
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


def test_anisotropy_change_does_not_invalidate_gi_probe_key_or_disk_key() -> None:
  """Toggling `surfaces.anisotropy` (`1 -> 4 -> 8 -> 16`) leaves `probe_key`/`gi_key` unchanged."""
  sc = _textured_scene(reflective=True)
  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    probe_keys = []
    disk_keys = []
    for aniso in (1, 4, 8, 16):
      cfg = (
        rw.RenderSettings()
        .replace(rw.BALANCED)
        .replace({"gi.enabled": True, "surfaces.anisotropy": aniso, "performance.traversal": "software"})
      )
      r = rw.Renderer(gpu, nworld=1, resolution=(24, 16), settings=cfg)
      try:
        ctx = r.context()
        frame = r.debug.frame(None)
        probe_keys.append(bake_keys.probe_key(ctx))
        see = np.ones(gpu.ninstance, dtype=np.int32)
        hid = np.zeros(gpu.ninstance, dtype=np.bool_)
        grps = gi_groups.Groups(1, digests=None, device=wp.get_device(CPU))
        dk = bake_keys.gi_key(ctx, frame, frame_structs.lights_struct(ctx, None), grps, see_host=see, hidden=hid)
        assert dk is not None
        disk_keys.append(dk.hexdigest())
      finally:
        r.close()
    assert len(set(probe_keys)) == 1, f"probe_key changed across anisotropy: {probe_keys}"
    assert len(set(disk_keys)) == 1, f"gi_key changed across anisotropy: {disk_keys}"


def test_baked_drop_probes_releases_schedule_and_probe_volume_refs() -> None:
  """`Baked.drop_probes()` (and `update_settings(gi.enabled=False)`) clears `self.schedule` so zero
  strong references retain the dropped `ProbeVolume`."""
  sc = rw.upload(_reflective_room(), device="cpu")
  cfg = (
    rw.RenderSettings()
    .replace(rw.FAST)
    .replace(
      **{
        "performance.traversal": "software",
        "gi.enabled": True,
        "gi.spacing": 1.0,
        "gi.rays": 16,
        "gi.bake_updates": 2,
      }
    )
  )
  pose = np.array([[[0.0, -2.2, 1.0, 0.70710677, 0.0, 0.0, 0.70710677]]], dtype=np.float32)
  with rw.Renderer(sc, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(24, 24), settings=cfg) as r:
    r.camera_pose.assign(pose)
    r.render()
    assert r._baked.gi is not None
    assert r._baked.schedule is not None
    vol_ref = weakref.ref(r._baked.gi)

    # Disabling GI via `update_settings` drops probes + schedule immediately (0 retained refs).
    r.update_settings(**{"gi.enabled": False})
    assert r._baked.gi is None
    assert r._baked.schedule is None
    gc.collect()
    assert vol_ref() is None, "ProbeVolume remained strongly referenced after drop_probes()"


def test_baked_grid_released_when_culling_disabled() -> None:
  """`Baked.grid_for()` clears `self.grid` when light culling turns off."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7)))
  b.add_instance("box", size=(3.0, 3.0, 0.05), xform=at((0.0, 0.0, -0.05)), material=wall)
  for k in range(4):
    b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=20.0, xform=at((-1.2 + 0.8 * k, 0.0, 1.8))))
  sc = rw.upload(b.build(), device="cpu")
  cfg = (
    rw.RenderSettings()
    .replace(rw.FAST)
    .replace(
      gi=NO_GI,
      lighting=rw.settings.Lights(light_grid=True),
      performance=rw.settings.Performance(traversal="software"),
    )
  )
  pose = np.array([[[0.0, -2.2, 1.0, 0.70710677, 0.0, 0.0, 0.70710677]]], dtype=np.float32)
  with rw.Renderer(sc, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(16, 16), settings=cfg) as r:
    r.camera_pose.assign(pose)
    r.render()
    assert r._baked.grid is not None
    r.update_settings(**{"lighting.light_grid": False})
    r.render()
    assert r._baked.grid is None


def test_franka_tracking_light_cell_crossing_no_rebake_and_dirty_world_relight() -> None:
  """(a) Multi-world undeclared `mode="trackcom"` light crossing multiple `POSITION_QUANTUM` cells
  triggers ZERO synchronous GI re-bakes and ZERO `Relight` rebuilds. (b) `PerWorld` material DR
  mutating 1/8 worlds compacts `dirty_count == 1` and traces only `rows == 1` dirty world on
  CPU."""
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
    r.render(d)
    assert len(r.debug.gi_rebakes().bakes) == 1
    assert r._baked.gi is not None and r._baked.gi.relight is None

    # Slide robot + tracking light far across multiple quantization cells on every world.
    for step_x in (0.4, 1.1, 2.5):
      qpos = d.qpos.numpy().copy()
      for w in range(8):
        qpos[w, 0] = step_x + 0.35 * w
      d.qpos.assign(qpos)
      with wp.ScopedDevice(CPU):
        mjw.forward(m, d)
      r.render(d)

    assert len(r.debug.gi_rebakes().bakes) == 1
    assert r._baked.gi is not None and r._baked.gi.relight is None

  # Part B: PerWorld material DR mutating ONLY 1/8 worlds traces only `rows == 1` dirty world!
  b = SceneBuilder()
  wall_m = b.add_material(Material(base_color=(0.75, 0.75, 0.75), specular_roughness=0.85))
  floor_m = b.add_material(Material(base_color=(0.60, 0.60, 0.60), specular_roughness=0.85))
  b.add_instance("box", size=(3.0, 3.0, 0.1), xform=at((0.0, 0.0, -0.1)), material=floor_m)
  b.add_instance("box", size=(3.0, 0.1, 2.0), xform=at((0.0, 2.0, 1.0)), material=wall_m)
  b.add_instance("box", size=(0.1, 3.0, 2.0), xform=at((-2.0, 0.0, 1.0)), material=wall_m)
  b.add_instance("box", size=(0.1, 3.0, 2.0), xform=at((2.0, 0.0, 1.0)), material=wall_m)
  b.add_light(Light(kind=LightKind.SPHERE, intensity=30.0, radius=0.0, color=(1.0, 1.0, 1.0), xform=at((0.0, -0.5, 2.2))))
  b.add_camera("cam", Camera(xform=look_at((0.0, -2.5, 1.2), (0.0, 2.0, 1.0)), focal_length=20.0))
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
