"""Distance fog, haze and height fog (`settings.Atmosphere`)."""

import dataclasses
import math

import numpy as np
import warp as wp
from conftest import NO_GI, required
from fixtures.conformance import module_loads
from fixtures.poses import look_at_pose

import raywarp as rw
from raywarp._base.types import MAXVAL
from raywarp.core.shade.environment.fog import fog_amount, height_fog_amount, height_fog_optical_depth
from raywarp.scene.model.types import MaterialId

# A floor receding to the horizon under a sky (misses in the top rows).
XML = """
<mujoco>
  <visual><map znear="0.01" zfar="0"/></visual>
  <worldbody>
    <light pos="0 0 5" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.1" rgba="0.8 0.3 0.2 1"/>
    <geom name="ball" type="sphere" pos="0 2 0.5" size="0.5" rgba="0.2 0.6 0.9 1"/>
    <camera name="cam" pos="0 -2 1" xyaxes="1 0 0 0 0.3 1" fovy="70"/>
  </worldbody>
</mujoco>
"""
RES = (32, 24)
GREY = (0.6, 0.6, 0.6)


def test_fog_fades_to_its_color_with_distance(scene):
  """Misses show the fog color; the fogged floor moves towards it more with distance."""
  plain = scene(XML, cam_res=RES, outputs=rw.Outputs.of("rgb", "depth")).render()
  fogged = scene(
    XML,
    cam_res=RES,
    outputs=rw.Outputs.of("rgb", "depth"),
    atmosphere=rw.settings.Atmosphere(color=GREY, haze=0.3),
  ).render()
  assert fogged.r.features.fog and not plain.r.features.fog
  depth = plain.depth()[0]
  rgb, base = fogged.rgb()[0], plain.rgb()[0]
  sky = depth == 0.0
  assert sky.any()
  np.testing.assert_allclose(rgb[sky], np.broadcast_to(GREY, rgb[sky].shape), atol=1.5 / 255)
  # Fraction of the way to the fog color (red channel of the red floor), by depth.
  floor = (~sky) & (base[..., 0] > base[..., 2])
  t = (base[..., 0] - rgb[..., 0])[floor] / (base[..., 0] - GREY[0])[floor]
  near, far = depth[floor] < np.median(depth[floor]), depth[floor] >= np.median(depth[floor])
  assert 0.0 < t[near].mean() < t[far].mean() < 1.0


def test_fog_color_is_relative_to_the_lens_exposure(scene):
  """The display-relative fog color is the color shown at any camera exposure: a lens exposure of +1
  EV keeps the misses at the fog color, as the world exposure does."""
  base = scene(XML, cam_res=RES, outputs=rw.Outputs.of("rgb", "depth"))
  spec = dataclasses.replace(next(iter(base.scene.cameras.values())), exposure=1.0)
  fogged = scene(
    XML,
    cam_res=RES,
    cameras=[spec],
    outputs=rw.Outputs.of("rgb", "depth"),
    atmosphere=rw.settings.Atmosphere(color=GREY, haze=0.3),
  ).render()
  rgb, sky = fogged.rgb()[0], fogged.depth()[0] == 0.0
  assert sky.any()
  np.testing.assert_allclose(rgb[sky], np.broadcast_to(GREY, rgb[sky].shape), atol=1.5 / 255)


@wp.kernel
def _fog_amounts(
  fog: wp.vec3,
  dist: wp.array[float],
  z: wp.array[float],
  up: wp.array[float],
  uniform: wp.array[float],
  height: wp.array[float],
):
  i = wp.tid()
  uniform[i] = fog_amount(fog, dist[i])
  ray = wp.vec3(wp.sqrt(1.0 - up[i] * up[i]), 0.0, up[i])
  height[i] = height_fog_amount(fog, 0.0, 1.5, wp.vec3(0.0, 0.0, z[i]), ray, dist[i])


def _amounts(fog: tuple[float, float, float], dist: list[float]) -> np.ndarray:
  """The fog at each distance; height fog without a falloff gives the same bits."""
  z, up = [-2.0, 0.0, 3.0, 10.0, 1.0], [0.0, 1.0, -1.0, 0.8, -0.6]
  rays = [wp.array(v, dtype=float, device="cpu") for v in (dist, z, up)]
  uniform, height = (wp.zeros(5, dtype=float, device="cpu") for _ in range(2))
  wp.launch(_fog_amounts, dim=5, inputs=[wp.vec3(*fog), *rays], outputs=[uniform, height], device="cpu")
  np.testing.assert_array_equal(height.numpy(), uniform.numpy())
  return uniform.numpy()


def test_uniform_fog_amounts():
  """MuJoCo's linear fog is clear before its start and opaque after its end; haze is exponential."""
  np.testing.assert_allclose(_amounts((2.0, 6.0, 0.0), [0.0, 2.0, 4.0, 6.0, 1.0e10]), [0.0, 0.0, 0.5, 1.0, 1.0], atol=1e-6)
  assert (np.diff(_amounts((2.0, 10.0, 0.25), [0.0, 1.0, 5.0, 12.0, float(MAXVAL)])) >= 0.0).all()


def test_per_world_fog_never_recompiles(scene):
  """Per-world fog tables ("fog.color", "fog.range"): world 0 without fog renders as no fog at all,
  world 1 with haze; writing them keeps the Features."""
  fog = rw.settings.Atmosphere(color=GREY)
  decl = rw.PerWorld(env=["fog.color", "fog.range"])
  s = scene(XML, nworld=2, cam_res=RES, per_world=decl, atmosphere=fog).render()
  features = s.r.features
  with module_loads() as loads:
    s.r.per_world["fog.range"].assign(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]], np.float32))
    s.r.per_world["fog.color"].assign(np.array([[1.0, 0.0, 0.0], [0.2, 0.2, 0.2]], np.float32))
    rgb = s.render().rgb()
  assert s.r.features is features and not loads, loads
  plain = scene(XML, cam_res=RES).render().rgb()[0]
  np.testing.assert_allclose(rgb[0], plain, atol=1.0 / 255)
  assert np.abs(rgb[1] - plain).max() > 0.1


def test_height_fog_analytic_integral_properties() -> None:
  """Analytic height-fog integral: horizontal exactness, finite upward sky integral, segment
  symmetry and additivity, and finite non-NaN saturation for downward misses."""

  @wp.kernel
  def eval_tau(
    haze: float,
    falloff: float,
    base_z: float,
    oz: wp.array1d[float],
    dz: wp.array1d[float],
    dist: wp.array1d[float],
    out: wp.array1d[float],
  ) -> None:
    i = wp.tid()
    out[i] = height_fog_optical_depth(haze, falloff, base_z, oz[i], dz[i], dist[i])

  haze, k, z0 = 0.4, 0.5, 1.0
  # 0: horizontal at z0, d=5 -> haze * 5 = 2.0
  # 1: horizontal at z0 + 2, d=5 -> haze * exp(-1) * 5
  # 2: upward sky ray from z0 (dz=1, MAXVAL) -> haze / k = 0.8 (finite!)
  # 3: nearly horizontal (u = 1e-6) -> Taylor branch matches analytic
  # 4: downward miss (dz=-1, MAXVAL) -> saturates cleanly, finite
  # 5 & 6: forward (z=0 -> z=4, dz=0.8, d=5) vs reverse (z=4 -> z=0, dz=-0.8, d=5)
  # 7 & 8: split segment (z=0->2 + z=2->4)
  oz = wp.array([1.0, 3.0, 1.0, 1.0, 1.0, 0.0, 4.0, 0.0, 2.0], dtype=float, device="cpu")
  dz = wp.array([0.0, 0.0, 1.0, 1.0e-6, -1.0, 0.8, -0.8, 0.8, 0.8], dtype=float, device="cpu")
  dist = wp.array([5.0, 5.0, float(MAXVAL), 2.0, float(MAXVAL), 5.0, 5.0, 2.5, 2.5], dtype=float, device="cpu")
  out = wp.zeros(9, dtype=float, device="cpu")
  wp.launch(eval_tau, dim=9, inputs=[haze, k, z0, oz, dz, dist], outputs=[out], device="cpu")
  tau = out.numpy()
  assert np.isfinite(tau).all()
  np.testing.assert_allclose(tau[0], haze * 5.0, rtol=1e-5)
  np.testing.assert_allclose(tau[1], haze * math.exp(-k * 2.0) * 5.0, rtol=1e-5)
  np.testing.assert_allclose(tau[2], haze / k, rtol=1e-5)
  np.testing.assert_allclose(tau[3], haze * 2.0, rtol=1e-4)
  assert tau[4] >= 80.0 and math.exp(-float(tau[4])) < 1e-30
  np.testing.assert_allclose(tau[5], tau[6], rtol=1e-5)  # symmetry
  np.testing.assert_allclose(tau[7] + tau[8], tau[5], rtol=1e-5)  # additivity


_DOWN = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], np.float32)  # at z = 1, looking down


def _render(
  host: rw.Scene, pose: np.ndarray, atmosphere: rw.settings.Atmosphere, fovy: float, frames: int = 1, **changes: object
) -> rw.Renderer[None]:
  """The renderer of `host` after `frames` fogged frames seen from `pose`, without environment."""
  settings = rw.RenderSettings(
    gi=NO_GI,
    outputs=rw.Outputs.of("rgb", "depth"),
    post=rw.settings.Post(tone_mapper="clamp"),
    exposure=rw.settings.Exposure(mode="manual"),
    atmosphere=atmosphere,
    environment=rw.settings.Environment(enabled=False),
    lighting=rw.settings.Lights(emissive_lights=False, visible_lights=True),
  ).replace(**changes)
  camera = rw.CameraSpec(fovy=fovy)
  r = rw.Renderer(rw.upload(host, device="cpu"), nworld=1, cameras=[camera], resolution=(24, 16), settings=settings)
  r.camera_pose.assign(pose[None, None])
  for _ in range(frames):
    r.render()
  return r


def _rgb(r: rw.Renderer[None]) -> np.ndarray:
  return required(r.outputs.rgb).numpy()[0, 0, ..., :3].astype(np.float32) / 255.0


def _glow(b: rw.SceneBuilder) -> MaterialId:
  return b.add_material(
    rw.Material(base_color=(1.0, 0.0, 0.0), specular_roughness=1.0, emission_luminance=20000.0, emission_color=(1, 0, 0))
  )


def test_fog_tracks_auto_exposure() -> None:
  """In a dim scene under automatic exposure the fogged sky keeps the fog's color, not white."""
  b = rw.SceneBuilder()
  b.add_instance("plane", size=(10, 10, 0), material=b.add_material(rw.Material(base_color=(0.5,) * 3, specular_roughness=0.9)))
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=50.0, color=(1.0, 1.0, 1.0)))
  color = (0.4, 0.5, 0.6)
  # Slightly upward: sky in the top rows, the lit floor below. The first frame meters.
  pose = look_at_pose((0.0, -2.0, 1.0), (0.0, 1.0, 0.8))
  auto = {"exposure": rw.settings.Exposure(mode="auto", adaptation="per_frame"), "post": rw.settings.Post()}
  r = _render(b.build(), pose, rw.settings.Atmosphere(color=color, haze=0.3), 60.0, frames=2, **auto)
  sky = required(r.outputs.depth).numpy()[0, 0] == 0.0
  assert sky.any()
  np.testing.assert_allclose(_rgb(r)[sky].mean(axis=0), color, atol=0.06)


def test_fog_applies_to_reflection_hits() -> None:
  """A red wall mirrored in the floor fades towards the fog over the reflection ray's 8 m."""
  b = rw.SceneBuilder()
  mirror = b.add_material(rw.Material(base_color=(1.0, 1.0, 1.0), base_metalness=1.0, specular_roughness=0.02))
  b.add_instance("plane", size=(50, 50, 0), material=mirror)
  b.add_instance("box", size=(10.0, 10.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, 8.0]], material=_glow(b))
  host = b.build()
  clear, fogged = (
    _rgb(_render(host, _DOWN, rw.settings.Atmosphere(color=(0.0, 0.0, 0.8), haze=haze), 20.0))[8, 12] for haze in (0.0, 0.5)
  )
  assert clear[0] > 0.5 and clear[2] < 0.05
  assert fogged[2] > clear[2] + 0.35
  assert fogged[0] < clear[0] - 0.1


def test_height_fog_renders_end_to_end() -> None:
  """With a falloff, a wall at the base height is fogged and one 6 m higher, as far, is clear."""
  b = rw.SceneBuilder()
  red = _glow(b)
  for z in (0.0, 6.0):
    b.add_instance("box", size=(4.0, 0.1, 1.5), xform=np.c_[np.eye(3), [0.0, 6.0, z]], material=red)
  host = b.build()

  def wall(z: float, falloff: float) -> np.ndarray:
    fog = rw.settings.Atmosphere(color=(0.0, 0.0, 1.0), haze=0.5, height_falloff=falloff, base_height=0.0)
    return _rgb(_render(host, look_at_pose((0.0, 0.0, z), (0.0, 6.0, z)), fog, 20.0))[8, 12]

  low, high, high_uniform = wall(0.0, 0.6), wall(6.0, 0.6), wall(6.0, 0.0)
  # At 6 m the optical depth is about 0.082: linear blue 0.079, sRGB 0.31.
  assert low[2] > 0.9 and high[2] < 0.35
  assert high[0] > 0.7 and low[0] < 0.35 and high_uniform[2] > 0.9


def test_visible_area_light_fogged_at_light_distance() -> None:
  """A visible light 1 m away before an empty sky is not fogged as the sky (the fog starts at 5
  m)."""
  b = rw.SceneBuilder()
  lamp = {"width": 2.0, "height": 2.0, "intensity": 50000.0, "color": (1.0, 0.0, 0.0), "visible_in_primary_ray": True}
  facing_up = np.c_[np.diag(np.array([1.0, -1.0, -1.0])), [0.0, 0.0, 0.0]]
  b.add_light(rw.Light(kind=rw.scene.LightKind.RECT, xform=facing_up, **lamp))
  fog = rw.settings.Atmosphere(color=(0.0, 0.0, 1.0), start=5.0, end=10.0)
  center = _rgb(_render(b.build(), _DOWN, fog, 40.0))[8, 12]
  assert center[0] > 0.8 and center[2] < 0.05
