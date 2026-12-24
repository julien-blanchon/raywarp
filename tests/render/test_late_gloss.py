"""A material that turns smooth after the renderer was built reflects as if always smooth.

A MuJoCo scene whose materials are all too rough for a reflection ray has no reflection queue
(`dispatch._derive_scene_caps`); every way to change that has to bring the queue, or the rays."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp
from conftest import required

import raywarp as rw
import raywarp.integrations.mujoco
from raywarp.core.trace.optix import dispatch
from raywarp.scene.model.types import Slot

if TYPE_CHECKING:
  from collections.abc import Callable, Mapping

RES = (48, 32)
ROUGH, SMOOTH = 0.5, 0.95  # shininess: 1 - roughness, and the limit of a ray is roughness 0.5
XML = """<mujoco>
<asset><material name="floor" rgba="0.2 0.2 0.2 1" specular="1" shininess="{floor}"/>
<material name="spare" rgba="0.2 0.2 0.2 1" specular="1" shininess="{spare}"/>
<material name="ball" rgba="1 0.1 0.1 1" emission="1" shininess="0.5"/></asset>
<worldbody><light pos="0 0 3"/><geom name="floor" size="3 3 0.1" type="plane" material="{on}"/>
<geom name="ball" size="0.3" pos="0 0.4 0.4" material="ball"/>
<camera name="cam" pos="0 -1.6 0.6" xyaxes="1 0 0 0 0.3 0.95"/></worldbody></mujoco>"""


def _render(
  floor: float = ROUGH,
  spare: float = ROUGH,
  on: str = "floor",
  *,
  model: Callable[[mjw.Model], None] | None = None,
  change: Callable[[rw.Renderer, mjw.Model], None] | None = None,
  per_world: rw.PerWorld | None = None,
  settings: Mapping[str, object] | None = None,
  reflective: bool | None = None,
) -> np.ndarray:
  """The hdr image of world 1 after `change`, which comes behind a first frame. `model` changes the
  simulator's model before the scene is made; `reflective`: what the scene must count as then."""
  mjm = mujoco.MjModel.from_xml_string(XML.format(floor=floor, spare=spare, on=on))
  with wp.ScopedDevice("cpu"):
    m, d = mjw.put_model(mjm), mjw.make_data(mjm, nworld=2)
    if model is not None:
      model(m)
    mjw.forward(m, d)
    config = rw.RenderSettings().replace(rw.BALANCED).replace(outputs=rw.Outputs.of("hdr"))
    config = config.replace({"aa.mode": "none", **(settings or {})})
    gpu = rw.integrations.mujoco.scene(mjm, m, d)
    with rw.Renderer(gpu, nworld=2, cameras=["cam"], resolution=RES, settings=config, per_world=per_world) as r:
      first = required(r.render(d).hdr).numpy()[1].copy()
      if reflective is not None:
        ctx = r.context()
        assert dispatch._derive_scene_caps(ctx, dispatch._cached_static_scene_caps(ctx)).has_reflective is reflective
      if change is None:
        return first
      change(r, m)
      return required(r.render(d).hdr).numpy()[1].copy()


@pytest.fixture(scope="module")
def smooth() -> np.ndarray:
  """The floor smooth from the start; it shows the ball, which the rough one does not."""
  image, rough = _render(SMOOTH), _render(reflective=False)
  assert np.abs(image - rough).max() > 0.1
  return image


def test_a_geom_takes_the_smooth_material(smooth) -> None:
  """`m.geom_matid` between two frames, the smooth material used by no geom before."""

  def swap(_r: rw.Renderer, m: mjw.Model) -> None:
    ids = m.geom_matid.numpy()
    ids[..., 0] = 1
    m.geom_matid.assign(ids)

  np.testing.assert_array_equal(_render(spare=SMOOTH, change=swap, reflective=True), smooth)


def test_shininess_per_world(smooth) -> None:
  """A batched `m.mat_shininess`, smooth in world 1 only: in no table of the scene."""

  def batch(m: mjw.Model) -> None:
    rows = np.repeat(m.mat_shininess.numpy().reshape(1, -1), 2, axis=0)
    rows[1, 0] = SMOOTH
    m.mat_shininess = wp.array(rows, dtype=float)

  np.testing.assert_array_equal(_render(model=batch, reflective=True), smooth)


def test_declared_roughness_is_written_later(smooth) -> None:
  """`PerWorld(material=["specular_roughness"])`, written after the first frame."""

  def write(r: rw.Renderer, _m: mjw.Model) -> None:
    table = r.per_world["material.specular_roughness"]
    rows = table.numpy()
    rows[1, 0] = 1.0 - SMOOTH
    table.assign(rows)

  per_world = rw.PerWorld(material=["specular_roughness"])
  np.testing.assert_allclose(_render(change=write, per_world=per_world, reflective=True), smooth, rtol=1e-5, atol=1e-6)


def test_the_limit_is_raised_later(smooth) -> None:
  """`reflections.max_roughness` below every material's roughness, then raised while running."""
  low = {"reflections.max_roughness": 0.02}
  usual = {"reflections.max_roughness": rw.RenderSettings().replace(rw.BALANCED).reflections.max_roughness}

  def raise_limit(r: rw.Renderer, _m: mjw.Model) -> None:
    r.update_settings(usual)

  assert np.abs(_render(SMOOTH, settings=low, reflective=False) - smooth).max() > 0.1
  np.testing.assert_array_equal(_render(SMOOTH, settings=low, change=raise_limit), smooth)


def _host_render(
  floor: rw.Material,
  *,
  texels: np.ndarray | None = None,
  per_world: rw.PerWorld | None = None,
  change: Callable[[rw.Renderer], None] | None = None,
) -> np.ndarray:
  """The hdr image of a scene made in Python, a ball over `floor` (`texels`: its roughness map),
  after `change`, which comes behind a first frame."""
  b = rw.SceneBuilder()
  if texels is not None:
    floor = floor.with_texture(Slot.SPECULAR_ROUGHNESS, rw.scene.TextureRef(b.add_texture(texels, colorspace="linear")))
  b.add_instance("box", size=(3.0, 3.0, 0.1), material=b.add_material(floor))
  ball = b.add_material(rw.Material(base_color=(1.0, 0.1, 0.1), specular_roughness=1.0))
  b.add_instance("sphere", xform=np.c_[np.eye(3), [0.0, 0.4, 0.4]], size=(0.3, 0.0, 0.0), material=ball)
  b.add_light(rw.scene.Light.sun((0.3, 0.4, -1.0), illuminance=5.0))
  config = rw.RenderSettings().replace(rw.BALANCED).replace(outputs=rw.Outputs.of("hdr")).replace({"aa.mode": "none"})
  gpu = rw.upload(b.build(), device="cpu")
  camera = rw.CameraSpec(fovy=60.0)
  with rw.Renderer(gpu, nworld=1, cameras=[camera], resolution=RES, settings=config, per_world=per_world) as r:
    r.camera_pose.assign(np.array([[[0.0, -1.6, 0.6, 0.56, 0.0, 0.0, 0.83]]], np.float32))
    image = required(r.render(None).hdr).numpy()[0].copy()
    if change is None:
      return image
    change(r)
    return required(r.render(None).hdr).numpy()[0].copy()


FLOOR = rw.Material(base_color=(0.2, 0.2, 0.2), specular_roughness=1.0)


def test_a_coat_written_later_is_a_built_in_one() -> None:
  """A smooth coat over a rough floor, written after the first frame."""

  def write(r: rw.Renderer) -> None:
    for name, value in (("material.coat_weight", 1.0), ("material.coat_roughness", 0.0)):
      rows = r.per_world[name].numpy()
      rows[0, 0] = value
      r.per_world[name].assign(rows)

  built_in = _host_render(dataclasses.replace(FLOOR, coat_weight=1.0, coat_roughness=0.0))
  assert np.abs(built_in - _host_render(FLOOR)).max() > 0.01 * built_in.max()
  late = _host_render(FLOOR, per_world=rw.PerWorld(material=["coat_weight", "coat_roughness"]), change=write)
  np.testing.assert_allclose(late, built_in, rtol=1e-4, atol=1e-5)


def test_a_roughness_texture_brings_rays() -> None:
  """A smooth texture over a material whose own number is rough: as the smooth number."""
  smooth = _host_render(dataclasses.replace(FLOOR, specular_roughness=0.0))
  assert np.abs(smooth - _host_render(FLOOR)).max() > 0.01 * smooth.max()
  textured = _host_render(FLOOR, texels=np.zeros((4, 4, 4), np.uint8))
  np.testing.assert_allclose(textured, smooth, rtol=1e-4, atol=1e-5)
