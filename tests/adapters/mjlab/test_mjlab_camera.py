"""`RaywarpCameraSensor` in a real mjlab simulation (skipped without mjlab and CUDA)."""

from __future__ import annotations

from functools import partial

import mujoco
import pytest
import warp as wp

pytest.importorskip("mjlab")
if not wp.is_cuda_available():
  pytest.skip("mjlab's cameras are tested on CUDA", allow_module_level=True)

import torch
from mjlab.entity import EntityCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sensor import CameraSensorCfg
from mjlab.sim import Simulation, SimulationCfg

import raywarp as rw
import raywarp.integrations.mujoco
from raywarp.integrations.mjlab import RaywarpCameraSensorCfg
from raywarp.integrations.torch_streams import publish_torch

pytestmark = pytest.mark.library_defaults  # what a user gets: global illumination and TAA on

SIZE = 96
DEVICE = "cuda:0"
_ROOM = """
<mujoco><worldbody>
  <light name="lamp" pos="0 -1 3" dir="0 0.3 -1" diffuse="0.8 0.8 0.8"/>
  <geom type="plane" size="3 3 0.1" rgba="0.6 0.6 0.6 1"/>
  <camera name="front" pos="0 -1.6 0.9" xyaxes="1 0 0 0 0.4 0.92"/>
</worldbody></mujoco>"""
_BODY = """
<mujoco><worldbody><body pos="{x} 0 0.25">
  <freejoint/>
  <geom name="geom" type="{shape}" size="0.2 0.2 0.2" rgba="{rgba}"/>
</body></worldbody></mujoco>"""
_ENTITIES = {
  "room": _ROOM,
  "box": _BODY.format(x=-0.35, shape="box", rgba="0.9 0.1 0.1 1"),
  "ball": _BODY.format(x=0.35, shape="sphere", rgba="0.1 0.2 0.9 1"),
  "post": """
<mujoco><worldbody><body pos="0 0.8 0.3">
  <geom type="cylinder" size="0.1 0.3" rgba="0.9 0.8 0.1 1"/>
</body></worldbody></mujoco>""",
}


def _simulate(nworld: int, *sensors: CameraSensorCfg, fields: tuple[str, ...] = ()) -> tuple[Scene, Simulation]:
  """mjlab's scene and simulation, built in the order of its `ManagerBasedRlEnv`."""
  entities = {name: EntityCfg(spec_fn=partial(mujoco.MjSpec.from_string, xml)) for name, xml in _ENTITIES.items()}
  scene = Scene(SceneCfg(num_envs=nworld, entities=entities, sensors=sensors), DEVICE)
  sim = Simulation(nworld, SimulationCfg(), scene.compile(), DEVICE)
  scene.initialize(sim.mj_model, sim.model, sim.data)
  if scene.sensor_context is not None:
    sim.set_sensor_context(scene.sensor_context)
  sim.expand_model_fields(fields)
  sim.forward()
  return scene, sim


def _camera(name: str = "front", **options: object) -> RaywarpCameraSensorCfg:
  return RaywarpCameraSensorCfg(name=name, camera_name="room/front", width=SIZE, height=SIZE, **options)  # pyrefly: ignore[bad-argument-type, unexpected-keyword]


def _step(scene: Scene, sim: Simulation) -> None:
  sim.step()
  scene.update(sim.mj_model.opt.timestep)
  sim.forward()


def _difference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  """Each environment's largest difference, in 8-bit levels. One level is no difference:
  the Renderer drops the exposure pass from its programs while it is held, which rounds anew."""
  return (a.int() - b.int()).abs().flatten(1).amax(1)


@pytest.mark.parametrize("nworld", [4, 64])
def test_the_image_is_a_plain_renderers(nworld: int) -> None:
  """While the bodies fall, the sensor shows what a plain Renderer of the same simulation shows
  (both pose the fixed-base entities per world: `room` and `post`)."""
  scene, sim = _simulate(nworld, _camera())
  sim.data.qvel[:, 0] = torch.linspace(-1.0, 1.0, nworld, device=DEVICE)  # each world differs
  mjm = sim.mj_model
  fixed = [g for g in range(mjm.ngeom) if mjm.body_mocapid[mjm.body_rootid[mjm.geom_bodyid[g]]] >= 0]
  plain = rw.Renderer(
    rw.integrations.mujoco.scene(sim.mj_model, sim.model.struct, sim.data.struct),
    nworld=nworld,
    cameras=["room/front"],
    resolution=(SIZE, SIZE),
    per_world=rw.PerWorld(pose=fixed),
  )
  for _ in range(5):
    _step(scene, sim)
    rgb = scene["front"].data.rgb
    image = plain.render(sim.data.struct).rgb
    assert image is not None
    expected = wp.to_torch(image)[:, 0, ..., :3]
    assert rgb.shape == (nworld, SIZE, SIZE, 3) and rgb.dtype == torch.uint8 and rgb.is_cuda
    publish_torch(plain.device)
    assert _difference(rgb, expected).max() <= 1
  assert _difference(rgb[:1], rgb[-1:]).max() > 1


def test_resetting_one_environment_touches_only_that_one() -> None:
  """Environment 1 restarts its temporal history; the others render as without a reset."""
  scene, sim = _simulate(4, _camera("reset"), _camera("kept"))
  for _ in range(6):
    _step(scene, sim)
    for name in ("reset", "kept"):
      assert scene[name].data.rgb is not None
  scene["reset"].reset(torch.tensor([1], device=DEVICE))
  _step(scene, sim)
  changed = _difference(scene["reset"].data.rgb, scene["kept"].data.rgb) > 1
  assert changed.tolist() == [False, True, False, False]


def test_a_fixed_base_entity_moves_per_environment() -> None:
  """mjlab puts a fixed-base entity on a mocap body; a reset event that moves it shows."""
  scene, sim = _simulate(4, _camera())
  before = scene["front"].data.rgb.clone()
  sim.data.mocap_pos[2, :, 0] += 0.3
  scene["front"].reset()
  sim.forward()
  changed = (scene["front"].data.rgb != before).flatten(1).any(1)
  assert changed.tolist() == [False, False, True, False]


def test_randomised_colours_and_lights_reach_the_image() -> None:
  """Per-environment writes to mjlab's expanded model fields show in that environment only (manual
  exposure: the default one meters each environment and evens out its brightness)."""
  settings = rw.RenderSettings().replace(**{"exposure.mode": "manual"})
  scene, sim = _simulate(4, _camera(settings=settings), fields=("geom_rgba", "light_diffuse"))
  before = scene["front"].data.rgb.clone()
  box = mujoco.mj_name2id(sim.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "box/geom")
  sim.model.geom_rgba[1, box, :3] = torch.tensor([0.1, 0.9, 0.1], device=DEVICE)
  sim.model.light_diffuse[2] = 0.1
  scene.reset()
  after = scene["front"].data.rgb.clone()
  assert torch.equal(before[[0, 3]], after[[0, 3]])
  column = slice(SIZE // 5, 2 * SIZE // 5)  # the box, left of the centre
  red, green = (after[1, SIZE // 2, column, c].float().mean() for c in (0, 1))
  assert green > red + 30
  assert after[2].float().mean() < 0.8 * before[2].float().mean()


def test_depth_and_segmentation_are_mjlabs() -> None:
  """Depth and segmentation agree with mjlab's own camera sensor, up to silhouette pixels."""
  kinds = ("depth", "segmentation")
  theirs = CameraSensorCfg(name="mjlab", camera_name="room/front", width=SIZE, height=SIZE, data_types=kinds)
  scene, sim = _simulate(4, _camera(data_types=kinds), theirs)
  sim.sense()
  ours, ref = scene["front"].data, scene["mjlab"].data
  assert ours.rgb is None
  assert ours.depth.shape == ref.depth.shape and ours.segmentation.shape == ref.segmentation.shape
  assert ours.segmentation.dtype == ref.segmentation.dtype
  same = (ours.segmentation == ref.segmentation).all(-1)
  assert same.float().mean() > 0.98
  assert ((ours.depth - ref.depth).abs()[same] < 5e-3).float().mean() > 0.99


def test_contradicting_settings_raise() -> None:
  """`settings` and mjlab's two flags must agree."""
  with pytest.raises(ValueError, match="make them agree"):
    _camera(settings=rw.RenderSettings(), use_shadows=False).build()
