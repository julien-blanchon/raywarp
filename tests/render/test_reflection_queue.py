"""Every reflection ray of a pixel behind reflective panes is traced: none is dropped, whatever the
room of the reflection queue."""

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp
from conftest import required

import raywarp as rw
import raywarp.integrations.mujoco
from raywarp.core.trace.optix import thin_optix
from raywarp.core.trace.optix.wavefront import WavefrontRenderer

PANES = """<mujoco>
  <visual><headlight active="1" ambient=".4 .4 .4"/></visual>
  <asset>
    <material name="pane" rgba="0.8 0.9 1 0.3" metallic="0" roughness="0.05"/>
    <material name="wall" rgba="0.6 0.5 0.4 1" metallic="0.5" roughness="0.1"/>
  </asset>
  <worldbody>
    <light pos="0 -2 3" dir="0 1 -1" directional="true"/>
    <geom type="box" pos="0 -5 0" size="4 0.05 4" rgba="1 0.2 0.1 1"/>
    <geom type="box" pos="0 1 0" size="4 0.05 4" material="wall"/>
    <geom type="box" pos="0 0 0" size="4 0.02 4" material="pane"/>
    <geom type="box" pos="0 0.3 0" size="4 0.02 4" material="pane"/>
    <geom type="box" pos="0 0.6 0" size="4 0.02 4" material="pane"/>
    <camera name="cam" pos="0 -3 0" xyaxes="1 0.2 0 0 0.2 1" fovy="30"/>
  </worldbody>
</mujoco>"""


def test_a_full_queue_is_traced_and_drops_no_ray(monkeypatch: pytest.MonkeyPatch) -> None:
  """Three panes and a wall, all reflective, over the whole view: 4 rays per pixel. With room for
  all of them or for one per pixel the image is the same, and no launch queues more than fit."""
  mjm = mujoco.MjModel.from_xml_string(PANES)
  mjd = mujoco.MjData(mjm)
  mujoco.mj_forward(mjm, mjd)
  m, d = mjw.put_model(mjm), mjw.put_data(mjm, mjd)
  settings = rw.RenderSettings().replace(rw.BALANCED)
  settings = settings.replace(
    {"outputs": rw.Outputs.of("rgb", "hdr"), "aa.mode": "none", "gi.enabled": False, "performance.traversal": "software"}
  )
  assert settings.transparency.max_layers == 4
  npix = 32 * 32
  images = []
  for room in (4 * npix, npix):
    monkeypatch.setattr(thin_optix, "REFL_QUEUE_RAYS", room)
    with rw.Renderer(
      rw.integrations.mujoco.scene(mjm, m, d), nworld=1, cameras=["cam"], resolution=(32, 32), settings=settings
    ) as r:
      images.append(required(r.render(d).hdr).numpy().copy())
      wavefront = getattr(r._backend, "_wavefront", None)
      assert isinstance(wavefront, WavefrontRenderer)
      queue = required(wavefront.pixels._refl_queue)
      rays = int(queue.count.numpy()[0])
      assert queue.capacity == room
      assert rays <= queue.capacity
      if room == 4 * npix:
        assert rays == room  # every surface of every pixel reflects
  np.testing.assert_allclose(images[0], images[1], rtol=1e-5)


def _see_through_panes(kind: str) -> rw.scene.Scene:
  """Three panes before a shiny wall, see-through by the alpha of their vertex colors ("vertex") or
  by an opacity map on black ("film")."""
  b = rw.SceneBuilder()
  corners = np.array([[-4, 0, -4], [4, 0, -4], [4, 0, 4], [-4, 0, 4]], float)
  uvs = [[0, 0], [1, 0], [1, 1], [0, 1]]
  colors = np.tile([0.8, 0.9, 1.0, 0.3], (4, 1)) if kind == "vertex" else None
  quad = b.add_mesh(corners, [[0, 1, 2], [0, 2, 3]], uvs=uvs)
  pane_quad = b.add_mesh(corners, [[0, 1, 2], [0, 2, 3]], uvs=uvs, colors=colors)
  blend = rw.scene.AlphaMode.BLEND
  if kind == "vertex":
    ext = rw.scene.RaywarpExt(alpha_mode=blend, flags=int(rw.scene.MaterialFlags.VERTEX_COLOR))
    pane = rw.Material(base_color=(1, 1, 1), specular_roughness=0.05, ext=ext)
  else:
    opacity = b.add_texture(np.full((8, 8, 3), 80, np.uint8), colorspace="lin_rec709")
    pane = rw.Material(
      base_color=(0, 0, 0),
      specular_roughness=0.05,
      textures=((rw.scene.Slot.GEOMETRY_OPACITY, rw.scene.TextureRef(opacity)),),
      ext=rw.scene.RaywarpExt(alpha_mode=blend),
    )
  panes = b.add_material(pane)
  wall = b.add_material(rw.Material(base_color=(0.6, 0.5, 0.4), base_metalness=0.5, specular_roughness=0.1))
  behind = b.add_material(rw.Material(base_color=(1, 0.2, 0.1), specular_roughness=0.9))
  for y, mesh, mat in (
    (-5, quad, behind),
    (1, quad, wall),
    (0, pane_quad, panes),
    (0.3, pane_quad, panes),
    (0.6, pane_quad, panes),
  ):
    b.add_instance("mesh", mesh=mesh, material=mat, xform=np.c_[np.eye(3), (0, y, 0)])
  b.add_light(rw.Light.sun((0, 0.7, -0.7), illuminance=3e4))
  return b.build()


@pytest.mark.parametrize("kind", ["vertex", "film"])
def test_every_kind_of_see_through_surface_has_room_in_the_queue(kind: str) -> None:
  """4 rays per pixel fit, however the panes became see-through: the queue is not sized by a guess
  from the materials (rays past its end were written into other memory)."""
  settings = rw.RenderSettings().replace(rw.BALANCED)
  settings = settings.replace(
    {"outputs": rw.Outputs.of("rgb"), "aa.mode": "none", "gi.enabled": False, "performance.traversal": "software"}
  )
  scene, cameras = rw.upload(_see_through_panes(kind)), [rw.CameraSpec(fovy=30.0)]
  with rw.Renderer(scene, nworld=1, cameras=cameras, resolution=(32, 32), settings=settings) as r:
    turn = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), float(np.pi / 2) + 0.02)
    r.camera_pose.assign(np.array([[[0, -3, 0, *turn]]], np.float32).reshape(1, 1, 7))
    r.render()
    wavefront = getattr(r._backend, "_wavefront", None)
    assert isinstance(wavefront, WavefrontRenderer)
    queue = required(wavefront.pixels._refl_queue)
    assert int(queue.count.numpy()[0]) == 4 * 32 * 32
    assert queue.capacity >= 4 * 32 * 32


def test_a_frame_in_parts_drops_no_shadow_ray(monkeypatch: pytest.MonkeyPatch) -> None:
  """Twelve lamps, all shaded: with the memory for all pixels at once or for a few, the image is
  the same, and lamps past the usual eight still cast their shadows."""
  b = rw.SceneBuilder()
  corners = np.array([[-4, -4, 0], [4, -4, 0], [4, 4, 0], [-4, 4, 0]], float)
  quad = b.add_mesh(corners, [[0, 1, 2], [0, 2, 3]])
  grey = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6), specular_roughness=0.6))
  b.add_instance("mesh", mesh=quad, material=grey, xform=np.c_[np.eye(3), (0, 0, 0)])
  b.add_instance("mesh", mesh=quad, material=grey, xform=np.c_[0.1 * np.eye(3), (0, 0, 0.5)])
  for k in range(12):
    a = 2 * np.pi * k / 12
    b.add_light(rw.Light.sun((0.6 * np.cos(a), 0.6 * np.sin(a), -0.8), illuminance=2e3))
  scene = rw.upload(b.build())
  settings = rw.RenderSettings().replace(rw.BALANCED)
  settings = settings.replace(
    {"outputs": rw.Outputs.of("rgb", "hdr"), "aa.mode": "none", "gi.enabled": False, "performance.traversal": "software"}
  )
  settings = settings.replace({"lighting.max_exact": None, "shadows.max_casters": None})
  images = {}
  few = 200 * thin_optix._shadow_point_bytes(12, surface=False, rest=False, head=False)
  for shadows, memory in ((True, 1 << 30), (True, few), (False, 1 << 30)):
    monkeypatch.setattr(thin_optix, "SHADOW_BYTES", memory)
    config = settings.replace({"shadows.enabled": shadows})
    with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=30.0)], resolution=(32, 32), settings=config) as r:
      r.camera_pose.assign(np.array([[[0, 0, 5, 0, 0, 0, 1]]], np.float32))
      images[shadows, memory] = required(r.render().hdr).numpy().copy()
      wavefront = getattr(r._backend, "_wavefront", None)
      assert isinstance(wavefront, WavefrontRenderer)
      queue = wavefront.pixels._refl_queue
      assert (queue is not None) == shadows  # a frame without shadows or reflections has no queue
      if queue is not None:
        assert queue.shadow_rays == 12
        assert queue.res_cap == (32 * 32 if memory == 1 << 30 else 200)
  whole, parts, lit = images.values()
  np.testing.assert_array_equal(whole, parts)
  assert (whole < 0.95 * lit).any()


def test_a_dim_lamp_is_still_a_lamp() -> None:
  """Lamps from 1e-6 to 1 of the brightest, more than are shaded one by one, and a board that shades
  the floor: the light is the same at any exposure. A listed lamp whose light became black let the
  lamps left out shine through."""
  b = rw.SceneBuilder()
  corners = np.array([[-4, -4, 0], [4, -4, 0], [4, 4, 0], [-4, 4, 0]], float)
  quad = b.add_mesh(corners, [[0, 1, 2], [0, 2, 3]])
  grey = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6), specular_roughness=0.6))
  b.add_instance("mesh", mesh=quad, material=grey, xform=np.c_[np.eye(3), (0, 0, 0)])
  b.add_instance("mesh", mesh=quad, material=grey, xform=np.c_[0.15 * np.eye(3), (0, -1, 1.5)])
  for k in range(14):
    b.add_light(rw.Light.point((-1.3 + 0.2 * k, -2, 3), power=1e3 * 10.0 ** (-6 * k / 13)))
  scene = rw.upload(b.build())
  settings = rw.RenderSettings().replace(rw.BALANCED)
  settings = settings.replace(
    {"outputs": rw.Outputs.of("rgb", "hdr"), "aa.mode": "none", "gi.enabled": False, "performance.traversal": "software"}
  )
  images = []
  for ev in (5.0, 35.0):
    config = settings.replace({"exposure.mode": "manual", "exposure.ev100": ev})
    with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=30.0)], resolution=(32, 32), settings=config) as r:
      r.camera_pose.assign(np.array([[[0, 0, 5, 0, 0, 0, 1]]], np.float32))
      images.append(required(r.render().hdr).numpy().copy())
  np.testing.assert_allclose(images[0], images[1], rtol=2e-3)
  assert images[0].min() < 1e-2 * images[0].max()  # the board's shadow is in view
