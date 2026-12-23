"""The light fitted to an emissive instance follows the instance in every world."""

from __future__ import annotations

import numpy as np

import raywarp as rw
from raywarp.viewer.camera import view_camera

# A panel 1 m above the floor, emitting downwards, as wide as LAMP_WIDTH.
LAMP_WIDTH = 0.4


def _scene() -> rw.GpuScene:
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  glow = b.add_material(rw.Material(emission_luminance=1000.0))
  b.add_instance("plane", material=grey, size=(20.0, 20.0, 0.0), xform=np.c_[np.eye(3), [0, 0, 0]], path="floor")
  b.add_instance("box", material=grey, size=(0.1, 3.0, 1.0), xform=np.c_[np.eye(3), [4, 0, 1]], path="wall")
  h = 0.5 * LAMP_WIDTH
  panel = b.add_mesh(
    np.array([[-h, -h, 0], [-h, h, 0], [h, h, 0], [h, -h, 0]], np.float32), np.array([[0, 1, 2], [0, 2, 3]], np.int32)
  )
  b.add_instance("mesh", mesh=panel, material=glow, xform=np.c_[np.eye(3), [0, 0, 1]], path="lamp")
  return rw.upload(b.build(), "cpu")


def _renderer(nworld: int) -> rw.Renderer:
  camera = rw.CameraSpec(fovy=60.0)
  settings = rw.RenderSettings().replace(**{"outputs": rw.Outputs.of("hdr"), "gi.enabled": False})
  r = rw.Renderer(
    _scene(), nworld=nworld, cameras=[camera], resolution=(64, 16), settings=settings, per_world=rw.PerWorld(pose=["lamp"])
  )
  # Looks straight down from 5 m: x runs along the image's width.
  pose = np.asarray(view_camera(((0.0, 0.0, 5.0), (0.0, 0.01, 0.0), 60.0)).pose(), np.float32)
  r.camera_pose.assign(np.tile(pose, (nworld, 1, 1)))
  return r


def test_a_lamp_moved_per_world_lights_the_floor_below_it() -> None:
  r = _renderer(2)
  r.per_world.columns("instance.pos", "lamp").assign(np.array([[[-2, 0, 1]], [[2, 0, 1]]], np.float32))
  hdr = r.render().hdr
  assert hdr is not None
  image = hdr.numpy()[:, 0, ..., :3].mean((1, 3))
  light = r.debug.frame().light_pos.numpy()
  np.testing.assert_allclose(light[:, 0, 0], [-2.0, 2.0], atol=1e-5)
  assert light[0, 0, 2] < 1.0  # still just in front of the panel's emitting side
  left, right = image[:, :32].mean(1), image[:, 32:].mean(1)
  assert left[0] > 3 * right[0] and right[1] > 3 * left[1]


def test_a_turned_lamp_turns_its_light() -> None:
  r = _renderer(1)
  turned = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float32)  # emits along +y instead of -z
  before = r.scene.tables["light.dir"].numpy()[0, 0]
  r.per_world.columns("instance.rot", "lamp").assign(turned[None, None])
  r.render()
  np.testing.assert_allclose(before, [0, 0, -1], atol=1e-5)
  np.testing.assert_allclose(r.debug.frame().light_dir.numpy()[0, 0], turned @ before, atol=1e-5)


def test_a_moving_lamp_re_lights_no_probe() -> None:
  r = rw.Renderer(
    _scene(),
    nworld=2,
    cameras=[rw.CameraSpec(fovy=60.0)],
    resolution=(16, 16),
    settings=rw.RenderSettings().replace(
      **{"outputs": rw.Outputs.of("hdr"), "gi.enabled": True, "gi.spacing": 1.0, "gi.rays": 16}
    ),
    per_world=rw.PerWorld(pose=["lamp"]),
  )
  r.render()
  for x in (1.0, 2.0, 3.0):
    r.per_world.columns("instance.pos", "lamp").assign(np.array([[[x, 0, 1]], [[-x, 0, 1]]], np.float32))
    r.render()
  log = r.debug.gi_rebakes()
  assert len(log.bakes) == 1 and log.relights.sum() == 0, log
