"""Irradiance probe GI (gi.enabled, core/shade/gi/)."""

from typing import Literal

import numpy as np
import pytest
import warp as wp
from conftest import required, whole_table
from fixtures.poses import add_box, look_at_pose

import raywarp as rw
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.structs import EnvironmentArrays, Params
from raywarp.core.kernels.generic import concrete
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.shade import gi
from raywarp.core.trace.optix import gi_rays
from raywarp.core.trace.optix.device.thin_fast_common import RichEnvironmentArrays, diffuse_ambient, rich_env_from


def test_distance_moments_of_a_large_volume_stay_finite():
  """Distance moments are stored in float16 in units of the volume's max distance."""
  from raywarp.core.shade.gi import kernels as gi_kernels
  from raywarp.core.shade.gi import probes

  @wp.kernel
  def read(vol: probes.Volume, d: wp.array[wp.vec3], out: wp.array[wp.vec2]):
    i = wp.tid()
    out[i] = probes._sample_distance(vol, 0, d[i])

  vol = gi.ProbeVolume(np.zeros(3), np.ones(3), spacing=1.0, cell=0.25, settings=_ONE_PROBE, scale=1.0, device=wp.get_device())
  struct = vol.struct
  struct.max_distance = 400.0
  ntexel = struct.distance.shape[1]
  sums = wp.array(np.tile(np.array([300.0, 300.0**2, 1.0], np.float32), (1, ntexel, 1)), dtype=wp.vec3)
  wp.launch(gi_kernels.resolve_static, dim=(1, ntexel), inputs=[sums], outputs=[struct])
  vol.distance_atlas.refresh(struct.distance)
  out = wp.zeros(1, dtype=wp.vec2)
  wp.launch(read, dim=1, inputs=[struct, wp.array([[0.0, 0.0, 1.0]], dtype=wp.vec3)], outputs=[out])
  np.testing.assert_allclose(out.numpy()[0], [300.0, 9.0e4], rtol=2e-3)


def _room(window: bool, glow_strength: float = 100.0, glass: int = 0, coat: float = 0.0, block: bool = False) -> rw.Scene:
  """A closed 2 x 2 x 2 m box room with an emissive ceiling panel; `window`: a hole in the +y wall,
  under a constant sky; `glass`: translucent panes in the hole."""
  b = rw.SceneBuilder()
  if block:
    white = b.add_material(
      rw.Material(base_color=(1.0, 1.0, 1.0), base_metalness=0.0, specular_weight=0.0, specular_roughness=1.0)
    )
    b.add_instance("box", size=(0.3, 0.3, 0.3), xform=np.c_[np.eye(3), [0.0, 0.0, 0.3]], material=white)
  if glass:
    pane = b.add_material(
      rw.Material(
        base_color=(1.0, 1.0, 1.0),
        specular_roughness=0.1,
        geometry_opacity=0.15,
        ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND),
      )
    )
    for i in range(glass):
      b.add_instance("box", size=(0.4, 0.02, 0.4), xform=np.c_[np.eye(3), [0.0, 1.05 + 0.1 * i, 1.2]], material=pane)
  wall = b.add_material(
    rw.Material(
      base_color=(0.7, 0.7, 0.7),
      base_metalness=0.0,
      specular_weight=0.0,
      specular_roughness=1.0,
      coat_weight=coat,
      coat_roughness=0.1,
      coat_ior=1.5,
      ext=rw.scene.RaywarpExt(flags=rw.scene.MaterialFlags.COAT_GLTF),
    )
  )
  glow = b.add_material(
    rw.Material(
      base_color=(1.0, 1.0, 1.0),
      base_metalness=0.0,
      specular_roughness=1.0,
      emission_luminance=glow_strength,
      emission_color=(1.0, 1.0, 1.0),
    )
  )
  boxes = [
    ((-1.1, -1.1, -0.1), (1.1, 1.1, 0.0)),
    ((-1.1, -1.1, 2.0), (1.1, 1.1, 2.1)),
    ((-1.1, -1.0, 0.0), (-1.0, 1.0, 2.0)),
    ((1.0, -1.0, 0.0), (1.1, 1.0, 2.0)),
    ((-1.1, -1.1, 0.0), (1.1, -1.0, 2.0)),
  ]
  if window:
    boxes += [((-1.1, 1.0, 0.0), (-0.4, 1.1, 2.0)), ((0.4, 1.0, 0.0), (1.1, 1.1, 2.0)), ((-0.4, 1.0, 0.0), (0.4, 1.1, 0.8))]
    boxes += [((-0.4, 1.0, 1.6), (0.4, 1.1, 2.0))]
    b.add_environment(rw.scene.EnvironmentLight(intensity=50.0))
  else:
    boxes += [((-1.1, 1.0, 0.0), (1.1, 1.1, 2.0))]
    b.add_instance("box", size=(0.3, 0.3, 0.01), xform=np.c_[np.eye(3), [0.0, 0.0, 1.98]], material=glow)
  for lo, hi in boxes:
    add_box(b, lo, hi, wall)
  return b.build()


def _render(
  host: rw.Scene,
  transparency: rw.settings.Transparency | None = None,
  environment: rw.settings.Environment | None = None,
  **gi_kw: object,
) -> tuple[np.ndarray, rw.Renderer[None]]:
  """HDR of the two worlds, `gi_kw`: `rw.settings.GI` fields over a small probe budget (GI off
  unless `enabled`)."""
  scene = rw.upload(host)
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
    gi=rw.settings.GI(enabled=False, spacing=0.5, max_probes=64, rays=32, bake_updates=4),
    transparency=transparency or rw.settings.Transparency(),
    environment=environment or rw.settings.Environment(),
    # The panel stays plain emissive geometry (its upload-time rect light off): GI carries it.
    lighting=rw.settings.Lights(emissive_lights=False),
  ).replace(**{f"gi.{k}": v for k, v in gi_kw.items()})
  r = rw.Renderer(scene, nworld=2, cameras=[rw.CameraSpec(fovy=90.0)], resolution=(12, 12), settings=settings)
  # Camera at the room's centre looking down at the floor (camera -z = world -z).
  r.camera_pose.assign(np.tile(np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], np.float32), (2, 1, 1)))
  r.render()
  hdr = r.outputs.hdr
  assert hdr is not None
  return hdr.numpy(), r


def test_sky_reaches_the_room_through_the_window_only():
  host = _room(window=True)
  off, _ = _render(host, environment=rw.settings.Environment())
  on, r = _render(host, enabled=True, rays=128, bake_updates=8)
  # Split-sum IBL lights the floor with the unoccluded sky (radiance 50 x albedo); the probes
  # only see the sky through the window.
  assert on.mean() < 0.5 * off.mean()
  assert on.mean() > 0.0
  vol = r.debug.gi_volume
  assert vol is not None
  # The probes inside the room (the volume's padding puts others outside, under the open sky).
  c = np.indices(vol.counts[::-1]).reshape(3, -1)[::-1].T
  pos = np.asarray(vol.struct.origin) + c * vol.spacing + vol.struct.offset.numpy()
  inside = np.all(np.abs(pos[:, :2]) < 1.0, axis=1) & (pos[:, 2] > 0.0) & (pos[:, 2] < 2.0)
  sky = vol.struct.irradiance.numpy()[inside, :, 3].astype(np.float32)
  assert inside.any() and 0.0 < sky.mean() < 0.5


@pytest.mark.parametrize("metal", [0.0, 1.0])
def test_bounces_keep_their_energy(metal: float):
  """In a closed room whose walls all glow and reflect 80 %, the light is 1 / = 5 times the glow
  everywhere, for matte and for metal walls, and stays there however many bounces."""
  b = rw.SceneBuilder()
  wall = b.add_material(
    rw.Material(
      base_color=(0.8, 0.8, 0.8),
      base_metalness=metal,
      specular_weight=metal,
      specular_roughness=0.1,
      emission_luminance=1.0,
      emission_color=(1.0, 1.0, 1.0),
    )
  )
  for axis in range(3):
    size = np.full(3, 1.1)
    size[axis] = 0.05
    for side in (-1.05, 1.05):
      b.add_instance("box", size=tuple(size), xform=np.c_[np.eye(3), np.eye(3)[axis] * side], material=wall)
  light = []
  for bounces in (1, 64):  # the first update meets the glow alone
    _hdr, r = _render(b.build(), enabled=True, bake_updates=bounces)
    assert r.debug.gi_volume is not None
    light.append(float(r.debug.gi_volume.struct.irradiance.numpy()[..., :3].max()))  # inside: outside is dark
  assert light[1] == pytest.approx(5.0 * light[0], rel=0.05)


def test_probe_hits_use_the_clearcoat_lobe():
  """The probe hits shade with the camera rays' lobes: a clearcoat over grey walls sends back its
  own reflection besides the base's share of the light, so the room gets brighter."""
  irradiance = []
  for coat in (0.0, 1.0):
    _hdr, r = _render(_room(window=False, coat=coat), enabled=True, bake_updates=8)
    assert r.features.clearcoat == (coat > 0.0)
    assert r.debug.gi_volume is not None
    irradiance.append(float(r.debug.gi_volume.struct.irradiance.numpy()[..., :3].astype(np.float32).mean()))
  assert irradiance[1] > 1.02 * irradiance[0], irradiance


def test_probe_rays_cross_a_glass_pane_once():
  """Probe rays meet both faces of a pane (no back-face culling): the far one is passed, so the sky
  still reaches the room through a window pane with a single layer per camera ray."""
  layers = rw.settings.Transparency(enabled=True, max_layers=1)
  open_, _ = _render(_room(window=True), layers, enabled=True)
  glazed, _ = _render(_room(window=True, glass=True), layers, enabled=True)
  # 0.85 of the sky through the pane, plus a little of the pane's own shading.
  assert 0.6 * open_.mean() < glazed.mean() <= 1.05 * open_.mean()


def test_a_bake_does_not_depend_on_its_batches(monkeypatch):
  """Rays through a stack of glass give the same light in one batch and in many."""
  monkeypatch.setattr(bake_cache, "load", lambda _: None)
  layers = rw.settings.Transparency(enabled=True, max_layers=2)
  room = _room(window=True, glass=6)
  _, whole = _render(room, layers, enabled=True)
  monkeypatch.setattr(gi_rays, "_BATCH_RAYS", 300)
  monkeypatch.setattr(gi_rays, "_BATCH_SHADOWS", 40)
  _, cut = _render(room, layers, enabled=True)
  a, b = (required(r.debug.gi_volume).struct.irradiance.numpy() for r in (whole, cut))
  np.testing.assert_array_equal(a, b)


def _glass_roof(translucent: Literal["off", "transmittance", "clear"], *, fast: bool = True) -> rw.Renderer[None]:
  """A GI renderer of a floor under a glass roof lit by a sun, with `shadows.translucent`, on the
  fast field set (`fast`) or the default."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_weight=0.0, specular_roughness=1.0))
  glass = b.add_material(
    rw.Material(
      base_color=(0.2, 0.4, 1.0),
      specular_roughness=0.1,
      geometry_opacity=0.1,
      ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND),
    )
  )
  b.add_instance("box", size=(1.0, 1.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=wall)
  b.add_instance("box", size=(1.0, 1.0, 0.02), xform=np.c_[np.eye(3), [0.0, 0.0, 1.5]], material=glass)
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=3.0, angle=0.0, xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]]))
  settings = (rw.RenderSettings().replace(rw.FAST) if fast else rw.RenderSettings()).replace(
    outputs=rw.Outputs.of("hdr"),
    gi=rw.settings.GI(enabled=True, spacing=0.5, max_probes=64, rays=32, bake_updates=4),
    **{"performance.traversal": "software", "shadows.translucent": translucent},
  )
  r = rw.Renderer(rw.upload(b.build()), nworld=1, cameras=[rw.CameraSpec(fovy=90.0)], resolution=(8, 8), settings=settings)
  r.camera_pose.assign(np.array([[[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]]], np.float32))
  return r


def _irradiance(r: rw.Renderer) -> np.ndarray:
  """The probe volume's irradiance maps after a render."""
  r.render()
  assert r.debug.gi_volume is not None
  return r.debug.gi_volume.struct.irradiance.numpy()


def test_compile_time_change_re_bakes_the_probes():
  """A compile-time setting the probe kernel reads (shadows.translucent: the sun through the glass
  roof) changed in place re-bakes the volume: the same maps as a renderer built with it."""
  r = _glass_roof("off")
  _irradiance(r)
  assert required(r.outputs.hdr).numpy().max() == 0.0  # the roof blocks the sun from the floor
  r.update_settings(**{"shadows.translucent": "clear"})
  after = _irradiance(r)
  assert after[..., :3].max() > 0.0
  np.testing.assert_array_equal(after, _irradiance(_glass_roof("clear")))


def test_a_camera_only_change_keeps_the_probes():
  """Settings that no probe ray reads keep the baked volume, also when they change the build."""
  r = _glass_roof("clear", fast=False)
  _irradiance(r)
  vol, build = r.debug.gi_volume, r.features
  camera_only = {"aa.spp": 3, "surfaces.backface_culling": False, "lighting.camera_light": True, "reflections.enabled": False}
  r.update_settings(**camera_only, outputs=rw.Outputs.of("hdr", "motion"))
  r.render()
  assert r.features != build and r.debug.gi_volume is vol


def test_bright_light_stays_finite():
  """The float16 maps overflowed (inf, then NaN at the next blend: black image) for a bounce of
  physical-unit light ~2x display white (the Office's lamp near the ceiling)."""
  host = _room(window=False)
  ref, _ = _render(host, enabled=True)
  bright, r = _render(_room(window=False, glow_strength=1.0e8), enabled=True)
  irr = required(r.debug.gi_volume).struct.irradiance.numpy().astype(np.float32)
  assert np.isfinite(irr).all() and np.isfinite(bright).all()
  # Linear in the light (no clamp at this level: the maps hold display-relative values).
  np.testing.assert_allclose(bright / 1.0e6, ref, rtol=0.02)


# One probe of 8 rays (the volume tests below).
_ONE_PROBE = rw.settings.GI(spacing=1.0, max_probes=1, rays=8)


def test_blend_drops_non_finite_rays():
  vol = gi.ProbeVolume(np.zeros(3), np.ones(3), spacing=1.0, cell=0.25, settings=_ONE_PROBE, scale=1.0, device=wp.get_device())
  rays = np.ones((1, 8, 4), np.float32)
  rays[0, 0] = (np.nan, 1.0, 1.0, 1.0)
  rays[0, 1] = (np.inf, 1.0, 1.0, np.inf)
  rays[0, 2, :3] = 1.0e9  # beyond float16: clamped
  ray_radiance, ray_sky = vol.ray_buffers()
  ray_radiance.assign(rays)
  ray_sky.fill_(1.0)
  ndist = gi.probes.DIST_TEXELS**2
  distance_sum = wp.zeros((1, ndist), dtype=wp.vec3)
  for h in (0.0, 0.5):
    vol.directions()
    vol._blend_chunk(0, 1, h, gate=vol.always)  # the blends alone
    wp.launch(
      gi.kernels.accumulate_static,
      dim=(1, ndist),
      inputs=[vol.struct, ray_radiance, vol.distance_lobes, 0],
      outputs=[distance_sum],
    )
    vol.count(vol.always)
  wp.launch(gi.kernels.resolve_static, dim=(1, ndist), inputs=[distance_sum], outputs=[vol.struct])
  assert np.isfinite(vol.struct.irradiance.numpy().astype(np.float32)).all()
  assert np.isfinite(vol.struct.distance.numpy().astype(np.float32)).all()
  assert vol.updates.numpy()[0] == 2


def test_distance_moments_vary_continuously_with_direction():
  """The Chebyshev visibility read the distance moments of the nearest texel, a step function of the
  direction."""
  from raywarp.core.shade.gi import probes

  @wp.kernel
  def sweep(vol: probes.Volume, d: wp.array[wp.vec3], out: wp.array[wp.vec2]):
    i = wp.tid()
    out[i] = probes._sample_distance(vol, 0, d[i])

  vol = gi.ProbeVolume(np.zeros(3), np.ones(3), spacing=1.0, cell=0.25, settings=_ONE_PROBE, scale=1.0, device=wp.get_device())
  rng = np.random.default_rng(1)
  moments = rng.uniform(0.0, 1.0, size=(*vol.struct.distance.shape, 2)).astype(np.float16)
  vol.struct.distance.assign(moments.reshape(*vol.struct.distance.shape, 2))
  n = 4096
  phi = np.linspace(0.1, 0.1 + 2.0 * np.pi, n)
  d = np.stack([np.cos(phi) * 0.8, np.sin(phi) * 0.8, np.full(n, 0.6)], axis=1).astype(np.float32)
  out = wp.zeros(n, dtype=wp.vec2)
  wp.launch(sweep, dim=n, inputs=[vol.struct, wp.array(d, dtype=wp.vec3)], outputs=[out])
  steps = np.abs(np.diff(out.numpy()[:, 0]))
  # Nearest texel: steps up to ~1 (two random texels); bilinear: a fraction of a texel per step.
  assert steps.max() < 0.05, steps.max()


def _moved_block_probes(render_first: bool) -> np.ndarray:
  """Probe irradiance after baking the room with its block, moving the block to a corner, then
  `update_gi` (after a render of the moved block when `render_first`)."""
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
    gi=rw.settings.GI(enabled=True, spacing=0.5, max_probes=64, rays=32, bake_updates=2),
    lighting=rw.settings.Lights(emissive_lights=False),
  )
  scene = rw.upload(_room(window=False, block=True))
  r = rw.Renderer(
    scene, nworld=1, cameras=[rw.CameraSpec(fovy=90.0)], resolution=(8, 8), settings=settings, per_world=rw.PerWorld(pose=[0])
  )
  r.camera_pose.assign(np.array([[[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]]], np.float32))
  r.render()  # the bake, with the block at the centre
  r.per_world.columns("instance.pos", 0).assign(np.array([[[0.6, 0.6, 0.3]]], np.float32))
  if render_first:
    r.render()  # refits the scene BVH (gi.update_every=0: no probe update)
  r.update_gi(updates=2)
  assert r.debug.gi_volume is not None
  return r.debug.gi_volume.struct.irradiance.numpy().astype(np.float32)


def test_update_gi_traces_the_current_poses():
  """`update_gi(sim)` wrote the new poses but traced the scene BVH of the last render."""
  np.testing.assert_array_equal(_moved_block_probes(False), _moved_block_probes(True))


def _periodic_renderer(device: str, every: int) -> rw.Renderer:
  """A renderer of the glowing room with periodic GI updates after the bake."""
  with wp.ScopedDevice(device):
    settings = rw.RenderSettings(
      outputs=rw.Outputs.of("hdr"),
      performance=rw.settings.Performance(traversal="software"),
      gi=rw.settings.GI(enabled=True, max_probes=64, rays=32, bake_updates=4, update_every=every),
    )
    r = rw.Renderer(
      rw.upload(_room(window=False)), nworld=1, cameras=[rw.CameraSpec(fovy=90.0)], resolution=(8, 8), settings=settings
    )
    r.camera_pose.assign(np.array([[[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]]], np.float32))
    r.render()  # the bake
  return r


def test_rebuild_gi_rebakes_on_the_next_render():
  """`rebuild_gi` drops the probe volume: the next render bakes a new one (untested before O1)."""
  r = _periodic_renderer("cpu", 0)
  vol = r.debug.gi_volume
  assert vol is not None
  version = r.debug.graph_version()
  r.rebuild_gi()
  assert r.debug.gi_volume is None and r.debug.graph_version() != version  # captured graphs are stale
  r.render()
  assert r.debug.gi_volume is not None and r.debug.gi_volume is not vol


def test_periodic_update_reads_nothing_back(monkeypatch):
  """A periodic GI update (gi.update_every) read the light table back to the host and allocated new
  arrays (the CUDA-graph capture failed, error 906)."""
  r = _periodic_renderer("cpu", 1)
  array_type = type(r.outputs.hdr)
  calls: list[str] = []
  active = [False]

  def counted(name, fn):
    def wrapper(*args, **kwargs):
      # A view of existing memory (`ptr=`: the CPU texture copy's) is neither a transfer nor an
      # allocation.
      if active[0] and not (name == "__init__" and kwargs.get("ptr") is not None):
        calls.append(name)
      return fn(*args, **kwargs)

    return wrapper

  for name in ("numpy", "assign", "__init__"):
    monkeypatch.setattr(array_type, name, counted(name, getattr(array_type, name)))
  # __init__ above counts array construction without replacing the array class used by isinstance.
  for name in ("copy", "zeros", "empty", "zeros_like", "empty_like", "clone", "full"):
    monkeypatch.setattr(wp, name, counted(name, getattr(wp, name)))
  from raywarp.core.pipeline.baked import Baked

  step = Baked.probes

  def probes(self, ctx, frame, backend, force=0):
    active[0] = True
    try:
      step(self, ctx, frame, backend, force)
    finally:
      active[0] = False

  monkeypatch.setattr(Baked, "probes", probes)
  vol = r.debug.gi_volume
  assert vol is not None
  before = int(vol.updates.numpy()[0])
  r.render()
  r.render()
  assert calls == []
  assert int(vol.updates.numpy()[0]) == before + 2


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA graph capture needs a GPU")
def test_periodic_update_replays_in_a_cuda_graph():
  """A frame with a periodic GI update captures in a CUDA graph and its replays keep the cadence
  (update_every=2: one update every second replay)."""
  r = _periodic_renderer("cuda:0", 2)
  vol = r.debug.gi_volume
  assert vol is not None
  before = int(vol.updates.numpy()[0])
  with wp.ScopedDevice("cuda:0"):
    with wp.ScopedCapture() as capture:
      r.render()
    for _ in range(4):
      wp.capture_launch(required(capture.graph))
    wp.synchronize()
  assert int(vol.updates.numpy()[0]) == before + 2
  assert np.isfinite(required(r.outputs.hdr).numpy()).all()


@wp.kernel
def _cube_lookups(
  vol: gi.Volume,
  worlds: wp.array[int],
  points: wp.array[wp.vec3],
  normals: wp.array[wp.vec3],
  out: wp.array[wp.vec4],
):
  i = wp.tid()
  out[i] = gi.irradiance(vol, worlds[i], points[i], normals[i], normals[i])


def _cube_volume(nworld: int, monkeypatch: pytest.MonkeyPatch | None = None) -> gi.ProbeVolume:
  """A 3 x 2 x 2 probe volume over [0, 3] x [0, 2] x [0, 2] with one group per world."""
  if monkeypatch is not None:
    # Few slabs per texture row: the slabs of every group wrap over several rows.
    monkeypatch.setattr(gi.cube, "MAX_SIDE", 16)
  digests = np.stack([np.arange(nworld), np.zeros(nworld)], axis=1).astype(np.uint32) + 1
  groups = gi.Groups(nworld, digests=digests, device=wp.get_device())
  settings = rw.settings.GI(spacing=1.0, max_probes=64, rays=8)
  return gi.ProbeVolume(
    np.zeros(3),
    np.array([3.0, 2.0, 2.0]),
    spacing=1.0,
    cell=0.25,
    settings=settings,
    scale=2.0,
    device=wp.get_device(),
    groups=groups,
  )


@pytest.mark.parametrize("wrapped", [False, True], ids=["one_row", "wrapped"])
def test_ambient_cube_reads_its_groups_slab_for_each_face(monkeypatch, wrapped):
  """Every slab filled with its own constant: a lookup anywhere with an axis normal returns exactly
  that slab's value, unscaled; a diagonal normal blends the three facing slabs by n²."""
  nworld = 3
  vol = _cube_volume(nworld, monkeypatch if wrapped else None)
  cube = vol.cube
  texels = np.zeros(required(cube.texels).shape, np.float16)
  _nx, ny, nz = cube.struct.counts
  tiles = cube.struct.tiles
  assert (texels.shape[1] > ny) == wrapped
  value = {}
  for g in range(vol.ngroup):
    for face in range(6):
      slab = 6 * g + face
      y, z = (slab // tiles) * ny, (slab % tiles) * nz
      value[g, face] = 1.0 + g * 10.0 + face
      texels[z : z + nz, y : y + ny, :, :3] = value[g, face] * 2.0  # map units: times the scale
      texels[z : z + nz, y : y + ny, :, 3] = face / 8.0
  cube.staging().assign(texels)
  cube.struct.texture.copy_from(cube.staging())
  axes = np.concatenate([np.eye(3), -np.eye(3)])[[0, 3, 1, 4, 2, 5]]  # face order +x, -x, +y, ...
  corners = np.array([[0.01, 0.01, 0.01], [2.99, 1.99, 1.99], [1.5, 1.0, 1.0], [-1.0, 3.0, 5.0], [3.5, -2.0, 1.0]])
  worlds, points, normals, want = [], [], [], []
  for w in range(nworld):
    g = int(vol.groups.world_group.numpy()[w])
    for p in corners:
      for face in range(6):
        worlds.append(w)
        points.append(p)
        normals.append(axes[face])
        want.append([value[g, face]] * 3 + [face / 8.0])
      n = np.array([1.0, -2.0, 2.0]) / 3.0
      worlds.append(w)
      points.append(p)
      normals.append(n)
      blend = n[0] ** 2 * value[g, 0] + n[1] ** 2 * value[g, 3] + n[2] ** 2 * value[g, 4]
      want.append([blend] * 3 + [(n[0] ** 2 * 0 + n[1] ** 2 * 3 + n[2] ** 2 * 4) / 8.0])
  out = wp.zeros(len(worlds), dtype=wp.vec4)
  wp.launch(
    _cube_lookups,
    dim=len(worlds),
    inputs=[
      vol.struct,
      wp.array(worlds, dtype=int),
      wp.array(np.asarray(points, np.float32), dtype=wp.vec3),
      wp.array(np.asarray(normals, np.float32), dtype=wp.vec3),
    ],
    outputs=[out],
  )
  np.testing.assert_allclose(out.numpy(), np.asarray(want, np.float32), rtol=2e-3)


def _two_rooms() -> rw.Scene:
  """Rooms A (x < 0) and B (x > 0), 3 x 3 x 2.5 m, a 10 cm partition at x = 0, a light in A only."""
  b = rw.SceneBuilder()
  white = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=1.0))
  t = 0.05
  for half, at in (
    ((3.1, 1.6, t), (0.0, 0.0, -t)),
    ((3.1, 1.6, t), (0.0, 0.0, 2.5 + t)),
    ((3.1, t, 1.25), (0.0, -1.5 - t, 1.25)),
    ((3.1, t, 1.25), (0.0, 1.5 + t, 1.25)),
    ((t, 1.6, 1.25), (-3.0 - t, 0.0, 1.25)),
    ((t, 1.6, 1.25), (3.0 + t, 0.0, 1.25)),
    ((0.05, 1.5, 1.25), (0.0, 0.0, 1.25)),
  ):
    b.add_instance("box", material=white, size=half, xform=np.c_[np.eye(3), at])
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=60.0, radius=0.1, xform=np.c_[np.eye(3), [-1.2, -0.5, 1.8]]))
  return b.build()


@wp.kernel
@concrete(env=RichEnvironmentArrays)
def _sample_ambient(
  # Model:
  env: RichEnvironmentArrays,
  # In:
  points: wp.array[wp.vec3],
  # Out:
  values: wp.array[wp.vec3],
):
  """The ambient light of up-facing points, as the pixel programs read it."""
  i = wp.tid()
  up = wp.vec3(0.0, 0.0, 1.0)
  _fill, diffuse, _probes, _sky, _q = diffuse_ambient(env, env.params.rt.flags, 0, points[i], up, up, 1.0, False)
  values[i] = diffuse


def test_sealed_room_stays_dark_next_to_a_lit_one():
  """A sealed unlit room has exactly zero physical bounce: the ambient cube's wall-aware lookup
  returns 0 at its partition contact; the lit side remains lit (no global darkening)."""
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
    gi=rw.settings.GI(enabled=True, spacing=1.0, rays=64, bake_updates=4),
  )
  with rw.Renderer(rw.upload(_two_rooms()), nworld=1, cameras=[rw.CameraSpec()], resolution=(4, 4), settings=settings) as r:
    r.render()
    vol = required(r.debug.gi_volume)
    y = np.linspace(-1.3, 1.3, 32)
    dark = np.c_[np.full(32, 0.051), y, np.zeros(32)]
    points = wp.array(np.concatenate([dark, dark * [-1, 1, 1]]).astype(np.float32), dtype=wp.vec3)
    env = EnvironmentArrays()
    env.gi = vol.struct
    env.params = Params()
    env.params.rt.flags = toggles.GI
    env.bits = toggles.SETTING_GI
    env.exposure = wp.ones(1, dtype=float)
    env.ambient_radiance = wp.zeros(1, dtype=wp.vec3)
    values = wp.zeros(64, dtype=wp.vec3)
    wp.launch(_sample_ambient, dim=64, inputs=[rich_env_from(env), points], outputs=[values])
    result = values.numpy()
    np.testing.assert_array_equal(result[:32], 0.0)
    assert result[32:].mean() > 0.01


def test_ground_quads_are_left_out_of_the_probe_box():
  """A flat instance reaching past every other instance bounds the probe box no more than a plane
  primitive; the walls and floor of a room still do."""
  from raywarp.core.shade.gi import volume

  lo = np.array([[-110, -110, 0], [3, -21, 0], [-4.5, -6, 0], [-4.5, -6, 3.0]], np.float32)
  hi = np.array([[110, 110, 0], [8, 23, 2.7], [4.5, 6, 3.06], [4.5, 6, 3.0]], np.float32)
  assert volume._ground_meshes(lo, hi, np.ones(4, bool)).tolist() == [True, False, False, False]
  room_lo = np.array([[-1, -1, 0], [-1, -1, 2], [-1, 1, 0], [-1, -1, 0], [1, -1, 0], [0, 0, 0]], np.float32)
  room_hi = np.array([[1, 1, 0], [1, 1, 2], [1, 1, 2], [-1, 1, 2], [1, 1, 2], [0.6, 0.6, 0.6]], np.float32)
  assert not volume._ground_meshes(room_lo, room_hi, np.ones(6, bool)).any()


def _outward_quad_room(double_sided: bool) -> rw.Scene:
  """A 2 x 2 x 2 m room of single quads whose winding faces OUT (the Bitterli stages' walls),
  flagged double-sided or not, an emissive panel under the ceiling facing down."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_weight=0.0, specular_roughness=1.0))
  glow = b.add_material(rw.Material(base_color=(0.0, 0.0, 0.0), specular_weight=0.0, emission_luminance=100.0))
  flags = int(rw.scene.InstanceFlags.DEFAULT | (rw.scene.InstanceFlags.DOUBLE_SIDED if double_sided else 0))
  quad = b.add_mesh(
    np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], np.float32), np.array([[0, 1, 2], [0, 2, 3]], np.int32)
  )
  # Each wall: the quad's +z (its winding) rotated to face away from the room centre.
  for rot, at in (
    (np.diag(np.array([1.0, -1.0, -1.0])), (0, 0, 0)),  # floor, +z -> -z (out)
    (np.eye(3), (0, 0, 2)),  # ceiling, +z (out)
    (np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float), (1, 0, 1)),  # +x wall
    (np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float), (-1, 0, 1)),  # -x wall
    (np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float), (0, 1, 1)),  # +y wall
    (np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float), (0, -1, 1)),  # -y wall
  ):
    b.add_instance("mesh", mesh=quad, material=wall, xform=np.c_[rot, at], flags=flags)
  b.add_instance("box", size=(0.3, 0.3, 0.01), xform=np.c_[np.eye(3), [0.0, 0.0, 1.95]], material=glow)
  return b.build()


def test_two_sided_walls_wound_outwards_have_no_inside():
  """Back faces of double-sided geometry are front faces for the GI: outward-wound walls keep the
  probes inside."""
  actives = {}
  for two in (True, False):
    _, r = _render(_outward_quad_room(two), enabled=True)
    with r:
      vol = required(r.debug.gi_volume)
      idx = np.stack(np.unravel_index(np.arange(vol.nprobe), vol.counts[::-1])[::-1], axis=1)
      pos = np.asarray(vol.struct.origin) + idx * np.asarray(vol.spacing)
      inside = np.all((pos > [-0.9, -0.9, 0.1]) & (pos < [0.9, 0.9, 1.9]), axis=1)
      actives[two] = float(vol.struct.active.numpy()[inside].mean())
  assert actives[True] == 1.0 and actives[False] == 0.0, actives


def test_sphere_over_thin_floor_has_no_wall_aware_gi_seam():
  """A curved sphere resting on a thin floor must not suffer a discontinuous GI drop on its lower
  hemisphere when the normal-biased lookup point crosses the thin floor's wall texel."""
  b = rw.SceneBuilder()
  floor_mat = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), base_metalness=0.0, specular_roughness=0.8))
  sphere_mat = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), base_metalness=0.0, specular_roughness=0.6))
  b.add_instance("box", size=(2.0, 2.0, 0.02), xform=np.c_[np.eye(3), [0.0, 0.0, -0.02]], material=floor_mat)
  b.add_instance("sphere", size=(0.3, 0.3, 0.3), xform=np.c_[np.eye(3), [0.0, 0.0, 0.3]], material=sphere_mat)
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=5000.0, angle=1.0, xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]]))
  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("hdr", "indirect", "seg", "normal"),
    performance=rw.settings.Performance(traversal="software"),
    environment=rw.settings.Environment(enabled=False),
    gi=rw.settings.GI(enabled=True),
  )
  r = rw.Renderer(rw.upload(b.build(), "cpu"), nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(64, 64), settings=cfg)
  try:
    r.camera_pose.assign(look_at_pose((0.0, -1.2, 0.4), (0.0, 0.0, 0.3)).reshape(1, 1, 7))
    r.render()
    ind = required(r.outputs.indirect).numpy()[0, 0, :, 32, :3].mean(-1)
    seg = required(r.outputs.seg).numpy()[0, 0, :, 32]
    nrm = required(r.outputs.normal).numpy()[0, 0, :, 32]
  finally:
    r.close()
  lower = (seg == seg[32]) & (nrm[:, 2] < -0.1)
  rows = np.where(lower)[0]
  assert len(rows) > 8
  vals = ind[rows]
  # Previously snapped through the thin floor into the dark void (< 1.0); now stays smoothly lit.
  assert vals.min() > 0.3 * vals.max(), vals
  assert float(np.abs(np.diff(vals)).max()) < 0.25 * float(vals.max()), vals


@pytest.mark.parametrize("tinted", [False, True], ids=["shared", "tinted"])
@pytest.mark.parametrize("sky", [False, True], ids=["sun", "sky"])
def test_open_ground_far_from_a_box_has_no_colour_of_it(*, sky: bool, tinted: bool):
  """The floor around a lone red box, far outside the probe box: the same light along an axis of the
  box as along the diagonal, that of a floor without the box."""
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  paint = b.add_material(rw.Material(base_color=(1.0, 1.0, 1.0)))
  b.add_instance("plane", size=(0, 0, 1), material=floor)
  b.add_instance(
    "box", size=(0.25, 0.25, 0.25), xform=np.c_[np.eye(3), [0.0, 0.0, 0.25]], material=paint, color=(0.8, 0.05, 0.05, 1.0)
  )
  c, s = np.cos(0.7), np.sin(0.7)
  b.add_light(
    rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=5000.0, xform=np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0]]))
  )
  if sky:
    b.add_environment(rw.scene.EnvironmentLight(intensity=100.0))
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("indirect"),
    performance=rw.settings.Performance(traversal="software"),
    gi=rw.settings.GI(enabled=True, spacing=0.25, rays=256),
    lighting=rw.settings.Lights(contact_ao=0.0),
  )
  per_world = rw.PerWorld(material=["color"]) if tinted else None
  # The camera 4 m above the box sees the floor to 4 m on each side: 8 pixels a metre.
  cameras = [rw.CameraSpec(fovy=90.0)]
  with rw.Renderer(
    rw.upload(b.build()), nworld=2, cameras=cameras, resolution=(64, 64), settings=settings, per_world=per_world
  ) as r:
    r.camera_pose.assign(np.tile(np.array([0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0], np.float32), (2, 1, 1)))
    if tinted:
      color = whole_table(r.per_world["instance.color"])
      rows = color.numpy().copy()
      rows[1, 1] = [0.05, 0.8, 0.05, 1.0]
      color.assign(rows)
    r.render()
    light = required(r.outputs.indirect).numpy()[:, 0, ..., :3].astype(np.float64)
    assert (required(r.debug.gi_volume).relight is not None) == tinted
  steps = np.array([(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)])
  at = 32 + 8 * np.concatenate([2 * steps, 3 * steps])
  far = light[:, at[:, 0], at[:, 1]]
  near = light[:, 32 - 5 : 32 + 5, 32 - 5 : 32 + 5].max() - far.mean()
  assert near > 10.0  # the box colours the floor beside it
  assert np.abs(far - far.mean()).max() < 0.01 * near
