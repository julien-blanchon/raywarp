"""The re-lit probe volume: lights and materials that differ from the baked ones, resets, and
cut-outs per world."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest
import warp as wp
from conftest import required, whole_table
from fixtures.poses import look_at_pose

import raywarp as rw
from raywarp._base.dims import AnyHostArray
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.shade.gi import cube as gi_cube


def _closed_box_room() -> rw.Scene:
  """A closed 2 x 2 x 2 m white room lit by one ceiling point light (no direct light on ceiling)."""
  b = rw.SceneBuilder()
  white = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.9))
  boxes = [
    ((0.0, 0.0, -0.05), (1.1, 1.1, 0.05)),  # floor
    ((0.0, 0.0, 2.05), (1.1, 1.1, 0.05)),  # ceiling
    ((-1.05, 0.0, 1.0), (0.05, 1.1, 1.1)),  # -x
    ((1.05, 0.0, 1.0), (0.05, 1.1, 1.1)),  # +x
    ((0.0, -1.05, 1.0), (1.1, 0.05, 1.1)),  # -y
    ((0.0, 1.05, 1.0), (1.1, 0.05, 1.1)),  # +y
  ]
  for pos, size in boxes:
    b.add_instance("box", size=size, xform=np.c_[np.eye(3), pos], material=white)
  # Point light near floor pointing everywhere; we inspect the indirect output on the room walls.
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.SPHERE,
      intensity=50.0,
      radius=0.05,
      color=(1.0, 1.0, 1.0),
      xform=np.c_[np.eye(3), [0.0, 0.0, 1.2]],
    )
  )
  return b.build()


def _make_room_renderer(
  nworld: int,
  per_world: rw.PerWorld,
) -> rw.Renderer:
  host = _closed_box_room()
  scene = rw.upload(host, device="cpu")
  settings = rw.RenderSettings(
    gi=rw.settings.GI(enabled=True, spacing=0.5, max_probes=128, rays=64, bake_updates=4),
    outputs=rw.Outputs.of("hdr", "indirect"),
    environment=rw.settings.Environment(enabled=False),
    reflections=rw.settings.Reflections(enabled=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  r = rw.Renderer(
    scene,
    nworld=nworld,
    cameras=[rw.CameraSpec(fovy=60.0)],
    resolution=(16, 16),
    per_world=per_world,
    settings=settings,
  )
  r.camera_pose.assign(np.tile(look_at_pose((0.0, -0.8, 1.0), (0.0, 1.0, 1.0)), (nworld, 1, 1)))
  return r


@pytest.mark.parametrize("field", ["strength", "color"])
def test_a_world_is_relit_by_light_that_world_0_does_not_have(field: Literal["strength", "color"]) -> None:
  """World 0 dark or red, world 1 lit or blue: the re-light adds to a bake of zero, where a ratio
  stays black."""
  values = {"strength": [[0.0], [50.0]], "color": [[[1.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]]]}[field]
  with wp.ScopedDevice("cpu"), _make_room_renderer(2, rw.PerWorld(light=[field])) as r:
    whole_table(r.per_world[f"light.{field}"]).assign(np.array(values, np.float32))
    r.render()
    vol = r.debug.gi_volume
    assert vol is not None and vol.relight is not None
    indirect = required(r.outputs.indirect).numpy()
  assert np.isfinite(indirect).all()
  first, second = indirect[..., :3].mean(axis=(1, 2, 3))
  if field == "strength":
    assert first.mean() < 1e-4
    assert second.mean() > 0.05
  else:
    assert first[0] > 0.05 and first[2] < 0.01
    assert second[2] > 0.05 and second[2] > 1.5 * second[0]


@pytest.mark.parametrize("field", ["env.id", "env.intensity", "material.emission_luminance"])
def test_the_first_frame_does_not_choose_the_shared_bake(field: str, monkeypatch: pytest.MonkeyPatch) -> None:
  """A renderer drawn with the scene's values first, then changed and reset, gives the image of one
  drawn with the new values from the start: both bake the scene's own values."""
  monkeypatch.setattr(bake_cache, "key", lambda *_, **__: None)
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.7, 0.6, 0.5), specular_roughness=0.5))
  red = b.add_material(rw.Material(base_color=(0.8, 0.2, 0.1), specular_roughness=0.4))
  b.add_instance("plane", size=(0, 0, 1), material=grey)
  b.add_instance("box", size=(0.3, 0.05, 0.3), xform=np.c_[np.eye(3), [0.0, 0.3, 0.3]], material=red)
  b.add_instance("box", size=(0.05, 0.3, 0.3), xform=np.c_[np.eye(3), [0.3, 0.0, 0.3]], material=grey)
  sky = np.full((8, 16, 3), 0.2, np.float32)
  sky[:4] = (0.3, 0.6, 1.0)
  lighting = rw.Lighting(envmap=[sky, sky[::-1].copy()], envmap_intensity=1.0)
  scene = rw.upload(b.build().with_lighting(lighting), device="cpu")
  settings = rw.RenderSettings(
    gi=rw.settings.GI(enabled=True, spacing=0.2, rays=64),
    outputs=rw.Outputs.of("hdr", "indirect"),
    performance=rw.settings.Performance(traversal="software"),
  )
  group, name = field.split(".")
  declared = rw.PerWorld(material=[name]) if group == "material" else rw.PerWorld(env=[name])

  def renderer() -> rw.Renderer:
    """One world whose `field` is declared."""
    cameras = [rw.CameraSpec(fovy=50.0)]
    r = rw.Renderer(scene, nworld=1, cameras=cameras, resolution=(24, 24), per_world=declared, settings=settings)
    r.camera_pose.assign(np.array([[[0.0, -1.5, 0.9, 0.5, 0.0, 0.0, 0.866]]], np.float32))
    return r

  def image(r: rw.Renderer) -> AnyHostArray:
    """The indirect light after the change."""
    whole_table(r.per_world[field]).assign(new)
    r.reset_worlds()
    r.render()
    return required(r.outputs.indirect).numpy().copy()

  used, fresh = renderer(), renderer()
  values = whole_table(used.per_world[field]).numpy()
  # The second map, or brighter than authored (a dark material then emits).
  new = np.ones_like(values) if field == "env.id" else values * 0.6 + 0.3
  used.render()
  before = required(used.outputs.indirect).numpy().copy()
  after = image(used)
  assert np.abs(after - before).mean() > 1e-3 * before.mean()  # the change shows
  np.testing.assert_allclose(after, image(fresh), rtol=1e-3, atol=1e-3 * float(after.mean()))


@pytest.mark.parametrize("field", ["material.specular_ior", "material.coat_weight"])
def test_the_first_reset_shows_the_indirect_light_of_derived_fields(field: str) -> None:
  """Equal worlds that get their own values, and a reset, show the new indirect light in that very
  frame, though the renderer computes what the probes read from those values."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.7, 0.6, 0.5), specular_roughness=0.5, coat_weight=0.1))
  red = b.add_material(rw.Material(base_color=(0.8, 0.2, 0.1), specular_roughness=0.4, coat_weight=0.1))
  b.add_instance("plane", size=(0, 0, 1), material=grey)
  b.add_instance("box", size=(0.3, 0.05, 0.3), xform=np.c_[np.eye(3), [0.0, 0.3, 0.3]], material=red)
  b.add_instance("box", size=(0.05, 0.3, 0.3), xform=np.c_[np.eye(3), [0.3, 0.0, 0.3]], material=grey)
  lamp = np.c_[np.eye(3), [-0.4, -0.5, 1.2]]
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=2000.0, radius=0.02, xform=lamp))
  scene = rw.upload(b.build(), device="cpu")
  settings = rw.RenderSettings(
    gi=rw.settings.GI(enabled=True, spacing=0.2, rays=64),
    outputs=rw.Outputs.of("indirect"),
    performance=rw.settings.Performance(traversal="software"),
  )
  pw = rw.PerWorld(material=[field.split(".")[1]])
  r = rw.Renderer(scene, nworld=3, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(24, 24), per_world=pw, settings=settings)
  pose = np.array([[0.0, -1.5, 0.9, 0.5, 0.0, 0.0, 0.866]], np.float32)
  r.camera_pose.assign(np.tile(pose, (3, 1, 1)))
  r.render()
  table = whole_table(r.per_world[field])
  new = (2.0, 2.5, 3.0) if field == "material.specular_ior" else (0.4, 0.7, 1.0)
  table.assign(np.repeat(np.array(new, np.float32)[:, None], table.shape[1], axis=1))
  r.reset_worlds()
  images = []
  for _ in range(3):  # the frames after a late change show the new light
    r.render()
    images.append(required(r.outputs.indirect).numpy().copy())
  r.close()
  np.testing.assert_allclose(images[0], images[2], rtol=1e-4, atol=1e-4 * float(images[2].mean()))


def _cutout_corner(cutoffs: tuple[float, ...]) -> rw.Renderer:
  """A room corner under a leaf whose cutoff is each world's own, rendered once."""
  b = rw.SceneBuilder()
  alpha = np.full((32, 32, 4), 200, np.uint8)
  alpha[..., 3] = np.linspace(0, 255, 32)[None]
  leaf = rw.scene.TextureRef(b.add_texture(alpha, colorspace="linear"), channel=3)
  cut = rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.MASK, alpha_cutoff=0.5)
  green = b.add_material(rw.Material(base_color=(0.2, 0.7, 0.1), textures=((rw.scene.Slot.GEOMETRY_OPACITY, leaf),), ext=cut))
  grey = b.add_material(rw.Material(base_color=(0.7, 0.6, 0.5)))
  corners = np.array([[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]], np.float32)
  uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
  quad = b.add_mesh(corners, np.array([[0, 1, 2], [0, 2, 3]], np.int32), uvs=uv)
  b.add_instance("mesh", mesh=quad, material=green)
  b.add_instance("plane", size=(0, 0, 1), material=grey)
  b.add_instance("box", size=(0.6, 0.05, 0.4), xform=np.c_[np.eye(3), [0.0, 0.6, 0.4]], material=grey)
  lamp = np.c_[np.eye(3), [0.1, -0.1, 1.2]]
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=2000.0, radius=0.02, xform=lamp))
  scene, n = rw.upload(b.build(), device="cpu"), len(cutoffs)
  settings = rw.RenderSettings(
    gi=rw.settings.GI(enabled=True, spacing=0.2, rays=64),
    outputs=rw.Outputs.of("indirect"),
    performance=rw.settings.Performance(traversal="software"),
  )
  pw = rw.PerWorld(material=["alpha_cutoff"])
  r = rw.Renderer(scene, nworld=n, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(24, 24), per_world=pw, settings=settings)
  r.camera_pose.assign(np.tile(np.array([[0.0, -1.5, 0.9, 0.5, 0.0, 0.0, 0.866]], np.float32), (n, 1, 1)))
  table = whole_table(r.per_world["material.alpha_cutoff"])
  values = table.numpy().copy()
  table.assign(np.where(values > 0.0, np.array(cutoffs, np.float32)[:, None], values).astype(np.float32))
  r.render()
  return r


def _cutout_light(cutoffs: tuple[float, ...]) -> AnyHostArray:
  """The indirect light of `_cutout_corner`."""
  with _cutout_corner(cutoffs) as r:
    return required(r.outputs.indirect).numpy().copy()


@wp.kernel
def _texels(cube: gi_cube.Cube, slab: int, out: wp.array3d[wp.vec4]) -> None:
  k, j, i = wp.tid()
  out[k, j, i] = gi_cube.fetch(cube, wp.vec3(float(i) + 0.5, float(j) + 0.5, float(k) + 0.5), slab)


def _cutout_volume(cutoffs: tuple[float, ...], world: int) -> tuple[AnyHostArray, AnyHostArray]:
  """(active probes, the six faces' light texels of `world`) of `_cutout_corner`'s light volume."""
  with _cutout_corner(cutoffs) as r:
    vol = required(r.debug.gi_volume)
    nx, ny, nz = vol.struct.cube.counts
    first = int(vol.struct.world_group.numpy()[world]) * gi_cube.FACES
    faces = []
    for face in range(gi_cube.FACES):
      out = wp.empty((nz, ny, nx), dtype=wp.vec4, device="cpu")
      wp.launch(_texels, dim=out.shape, inputs=[vol.struct.cube, first + face], outputs=[out], device="cpu")
      faces.append(out.numpy())
    return vol.struct.active.numpy().copy(), np.stack(faces)


def test_the_light_volume_does_not_depend_on_the_order_of_the_worlds() -> None:
  """Baked in groups, the probes' places and walls are shared: they do not follow the cut-outs of
  whichever world comes first, so a world's light volume is the same in any order."""
  low, high = 0.05, 0.95
  for cutoff, other in ((low, high), (high, low)):
    active_first, light_first = _cutout_volume((cutoff, cutoff, other, other), 0)
    active_last, light_last = _cutout_volume((other, other, cutoff, cutoff), 2)
    np.testing.assert_array_equal(active_first, active_last)
    light, sky = light_first[..., :3], light_first[..., 3]
    assert light.max() > 0.0
    np.testing.assert_allclose(light, light_last[..., :3], rtol=1e-3, atol=1e-3 * float(light.mean()))
    np.testing.assert_allclose(sky, light_last[..., 3], atol=1e-3)  # a share of 1


def test_each_world_lights_its_own_cutouts() -> None:
  """The indirect light of a world follows its own cut-outs, not world 0's: relit it is the light of
  that world alone; baked in groups, that of the same world in another order."""
  cutoffs = (0.05, 0.5, 0.95)
  batch = _cutout_light(cutoffs)
  tolerance = 1e-3 * float(batch.mean())
  assert np.abs(batch[0] - batch[2]).mean() > 10.0 * tolerance  # the cut-outs matter
  for world, cutoff in enumerate(cutoffs):
    np.testing.assert_allclose(batch[world], _cutout_light((cutoff,))[0], rtol=1e-3, atol=tolerance)
  low, high = 0.05, 0.95
  one, other = _cutout_light((low, low, high, high)), _cutout_light((high, high, low, low))
  for a, b in ((one[0], other[2]), (one[2], other[0])):
    assert np.abs(a - b).mean() < 0.03 * b.mean()
