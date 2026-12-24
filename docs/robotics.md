# Robotics

Render the cameras of a simulation and train on the images. The simulator keeps its state on the GPU, raywarp reads
it there and writes the images there, so nothing passes through the CPU.

| simulator | how to connect it |
| --- | --- |
| [MuJoCo Warp](#a-loop-with-mujoco-warp) | `rw.integrations.mujoco.scene(mjm, m)`, then `render(d)` |
| [Newton](#newton) | `rw.integrations.newton.scene(model)`, then `render(state)` |
| [mjlab](#mjlab) | `RaywarpCameraSensorCfg` instead of `CameraSensorCfg` |
| [Isaac Lab](#isaac-lab) | `renderer_cfg=RaywarpRendererCfg()` in the camera's config |
| [MuJoCo on the CPU](#other-ways-to-use-mujoco), robosuite, dm_control | copy the poses into an `mjw.Data` |

## A loop with MuJoCo Warp

```python
import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

import raywarp as rw
import raywarp.integrations.mujoco

NWORLD = 4
mjm = mujoco.MjModel.from_xml_string("""
<mujoco><worldbody>
  <light pos="0.5 -0.5 2" dir="-0.2 0.2 -1"/>
  <geom name="table" type="box" size="1 1 0.02" pos="0 0 -0.02" rgba="0.6 0.4 0.2 1"/>
  <body name="ball" pos="0 0 0.1"><freejoint/><geom name="ball" type="sphere" size="0.1" rgba="0.9 0.2 0.1 1"/></body>
  <camera name="overhead" pos="0 -1.6 1.4" xyaxes="1 0 0 0 0.66 0.75" fovy="45"/>
</worldbody></mujoco>""")
m = mjw.put_model(mjm)
d = mjw.make_data(mjm, nworld=NWORLD)
mjw.forward(m, d)
scene = rw.integrations.mujoco.scene(mjm, m)
settings = rw.RenderSettings().replace(rw.FAST).replace(outputs=rw.Outputs.of("rgb", "depth"))
r = rw.Renderer(scene, nworld=NWORLD, cameras=["overhead"], resolution=(64, 64), settings=settings)
for _ in range(3):
  mjw.step(m, d)
  out = r.render(d)  # out.rgb and out.depth: (worlds, cameras, height, width), on the GPU
```

For training with thousands of worlds:

- Start from `rw.FAST` and add back what the policy has to see ([which preset](settings.md#presets)).
- Request only the outputs that the policy reads. Depth or labels without colour are much cheaper than colour.
- Use one renderer with many worlds, not several renderers.
- Keep the images on the GPU, as below. If memory runs out, see [use less memory](performance.md#use-less-memory).

To give each world its own colours or lights, see [randomisation](domain_randomisation.md#mujoco-warp).

## Observations in torch

```python
# docs: requires torch
obs = r.render(d).torch()  # the renderer's own memory, no copy
rgb = obs["rgb"][..., :3]  # (worlds, cameras, height, width, 3) uint8
depth = obs["depth"]  # (worlds, cameras, height, width) float32
```

The tensors point at the same memory every frame. Create them once, and copy an image that you want to keep.

A policy often wants the channels first, as floats. raywarp can write that directly into the policy's own tensor:

```python
# docs: requires torch
import torch

planar = rw.settings.ColorOutput(channels=3, planar=True, dtype="float16")
r2 = rw.Renderer(
  scene,
  nworld=NWORLD,
  cameras=["overhead"],
  resolution=(64, 64),
  settings=rw.RenderSettings().replace(rw.FAST).replace(outputs=rw.Outputs(rgb=planar)),
)
policy_input = torch.zeros((NWORLD, 3, 64, 64), dtype=torch.float16, device=str(r2.device))
r2.bind_outputs(rgb=wp.from_torch(policy_input.view(-1)))
r2.render(d)  # fills policy_input with values from 0 to 1
```

**JAX.** `raywarp.integrations.mujoco.mjx` copies the poses of an MJX state to the renderer (`feed`) and returns
the outputs as JAX arrays (`to_jax`), all on the device.

## Episode resets and finished worlds

```python
r.reset_worlds([0, 3])  # ids, an array of ids, or a boolean mask; no argument: every world
r.render(d, active=wp.array([0, 2], dtype=wp.int32))  # only these worlds
```

- **`reset_worlds`:** call it when an episode restarts. raywarp then forgets the earlier frames of these worlds: the
  temporal filter, motion, the measured exposure and the noise sequence. It accepts device arrays and does not wait
  for the GPU.
- **`active`:** renders only the listed worlds, and the time of the frame follows their number. It is a device array of
  world ids; entries of -1 are skipped, so its length can stay fixed.

<p align="center"><img src="figures/batch_mask.svg" alt="render with active ids draws only the listed worlds; the others keep their last image" width="100%"></p>

## Physics and rendering in one graph

`r.render` alone already runs almost without Python from the third frame on. To do the same for the whole loop,
`r.capture(step, sim)` records the simulation step and the render as CUDA graphs. `launch` replays them without
waiting for the GPU.

```python
# docs: requires cuda
graph = r.capture(lambda: mjw.step(m, d), sim=d)
for _ in range(100):
  graph.launch(d)
```

To run a policy inside the same graph, pass `after=policy_step`: a function that reads `r.outputs` and writes the
actions into the simulator's arrays. Name the arrays it uses in `arrays=lambda: {"ctrl": d.ctrl}`, so that raywarp
can check them on each launch.

| situation | what happens |
| --- | --- |
| you write new values into the state, per-world tables, camera poses, `active` ids or the seed | the next launch uses them |
| you replace an array or change most settings | `launch` raises `rw.StaleBinding`; capture again ([which settings](settings.md#change-settings-while-running)) |
| `capture` itself | runs the step once before it records. Reset the simulation afterwards if that matters. |
| your own `wp.ScopedCapture` | do not call `render` inside it: CUDA cannot record OptiX calls, so raywarp splits its graph around them |
| Newton, which swaps two states on each step | capture an even number of steps |

## Other ways to use MuJoCo

**MuJoCo Warp's own render functions.** If your code already uses them, change the import. The functions and arguments
are the same, plus `settings=`:

```python
from raywarp.integrations import mujoco as render  # was: import mujoco_warp as render

rc = render.create_render_context(mjm, nworld=NWORLD, cam_res=(64, 48), render_rgb=True, render_depth=True)
render.render(m, d, rc)
```

**MuJoCo on the CPU, robosuite, dm_control.** Copy the poses of each `MjData` into an `mjw.Data`.
[`examples/mujoco_cpu.py`](../examples/mujoco_cpu.py) is a complete script.

**The looks of a USD file.** `rw.integrations.mujoco.from_usd(mjm, m, "scene.usd", d)` moves the objects with MuJoCo and
draws them with the meshes and materials of the USD file.

## mjlab

`RaywarpCameraSensorCfg` replaces mjlab's `CameraSensorCfg`. Its `data.rgb` (uint8), `data.depth` (metres) and
`data.segmentation` have the same shapes as mjlab's. Tested with mjlab 1.6.2; the main branch of mjlab is not.

```bash
pip install "raywarp[mujoco]" "mjlab>=1.6.2"
```

Keep the `>=1.6.2`. mjlab pins MuJoCo, and without the bound pip may choose a newer MuJoCo and an old mjlab.

```python
# docs: requires mjlab cuda
from mjlab.entity import EntityCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import Simulation, SimulationCfg

from raywarp.integrations.mjlab import RaywarpCameraSensorCfg

ROOM = """
<mujoco><worldbody>
  <light pos="0 0 3" dir="0 0 -1"/>
  <geom type="plane" size="2 2 0.1"/><geom type="box" size="0.2 0.2 0.2" pos="0 0 0.2" rgba="0.9 0.1 0.1 1"/>
  <camera name="front" pos="0 -2 1" xyaxes="1 0 0 0 0.45 0.9"/>
</worldbody></mujoco>"""
front = RaywarpCameraSensorCfg(name="front", camera_name="room/front", width=64, height=64)
room = EntityCfg(spec_fn=lambda: mujoco.MjSpec.from_string(ROOM))
lab = Scene(SceneCfg(num_envs=NWORLD, entities={"room": room}, sensors=(front,)), "cuda:0")
sim = Simulation(NWORLD, SimulationCfg(), lab.compile(), "cuda:0")
lab.initialize(sim.mj_model, sim.model, sim.data)
sim.forward()
rgb = lab["front"].data.rgb  # (environments, 64, 64, 3), a torch tensor on the GPU
```

In a task, replace the cameras of its config. The observation terms stay as they are:

```python
# docs: skip (cfg is your ManagerBasedRlEnvCfg)
from mjlab.sensor import CameraSensorCfg

cfg.scene.sensors = tuple(RaywarpCameraSensorCfg(**vars(s)) if isinstance(s, CameraSensorCfg) else s for s in cfg.scene.sensors)
```

| topic | what to know |
| --- | --- |
| settings | `settings=` takes `RenderSettings`. They have to agree with mjlab's `use_shadows` (on by default here) and `use_textures`, otherwise the sensor raises. |
| lights and randomisation | `lighting=` adds lights. `per_world=` declares what varies besides mjlab's own model fields ([randomisation](domain_randomisation.md#mjlab)). |
| when it renders | Once, when `data` is first read after a step or a reset. If a reward or termination term reads the camera, mjlab 1.6.2 gives that same image to the observation, one physics substep old. |
| keeping an image | The next render overwrites the tensors. `clone_data=True` gives you copies. |
| a room that never moves | By default every entity with a fixed base is stored once per environment and gives no indirect light. Name only what moves, `per_world=rw.PerWorld(pose=["robot/*"])`: the room is then stored once and gives indirect light. |

### Several cameras on a heavy scene

Every sensor has its own renderer and its own copy of the textures and meshes. To save that memory, use one plain
renderer for all cameras. It also gives you every raywarp [output](cameras.md#outputs):

```python
# docs: requires mjlab cuda
from raywarp.integrations.torch_streams import publish_torch

model, data = sim.model.struct, sim.data.struct  # the MuJoCo Warp arrays under mjlab's tensors
lab_scene = rw.integrations.mujoco.scene(sim.mj_model, model, data)
beside = rw.Renderer(lab_scene, nworld=NWORLD, cameras=["room/front"], resolution=(64, 64))
rgb = wp.to_torch(beside.render(data).rgb)  # (environments, 1, 64, 64, 4)
publish_torch(beside.device)  # torch's next work waits for the frame
```

Create it after the environment, because mjlab replaces the arrays it randomises while it starts. Call
`beside.reset_worlds(env_ids)` when environments reset.

## Newton

```python
import newton
import newton.examples

import raywarp.integrations.newton

STAGE = newton.examples.get_asset("ant.usda")
robot = newton.ModelBuilder()
robot.add_usd(STAGE)
builder = newton.ModelBuilder()
builder.add_ground_plane()
builder.replicate(robot, 2)
model = builder.finalize()
state = model.state()

# Newton's shapes with the materials and lights of the USD file they came from:
host = rw.integrations.newton.load_usd(model, STAGE, lighting=rw.Lighting.studio())
gpu = rw.upload(host, model.device, binding=rw.integrations.newton.binding(host, model, stage=STAGE))
view = rw.Renderer(gpu, nworld=2, cameras=[rw.CameraSpec(fovy=60)], resolution=(64, 48))
eye = wp.transformf((0.0, -3.0, 1.2), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 1.35))
view.camera_pose.fill_(eye)
view.render(state)
```

If the plain colours of the shapes are enough, `rw.integrations.newton.scene(model)` is shorter
([quickstart](quickstart.md#newton)). Worlds may contain different shapes. Cloth and soft bodies are drawn from
the particles of the state.

### Replace Newton's camera or viewer

`SensorCamera` has the interface of Newton's class with the same name:

```python
from raywarp.integrations.newton.sensor import SensorCamera  # was: from newton.sensors import SensorCamera

camera = SensorCamera(model)
rays = SensorCamera.compute_camera_rays_pinhole(64, 48, camera_fov=1.0)
color = camera.allocate_image_color(2, 64, 48)
camera.update(state, wp.array([eye] * 2, dtype=wp.transformf), rays, color_image=color)
```

`raywarp.integrations.newton.headless.ViewerRaywarpHeadless` replaces Newton's viewer and draws each frame without
a window.

## Isaac Lab

raywarp can render the cameras of Isaac Lab: set `renderer_cfg` in the camera's config. This is tested with version
3.1.0, Newton physics and no Kit. PhysX and Kit are not tested.

```bash
uv pip install --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match "isaaclab==3.1.0" raywarp
```

```python
# docs: requires isaaclab
import isaaclab.sim as sim_utils
from isaaclab.sensors.camera import CameraCfg

from raywarp.integrations.isaaclab.cfg import RaywarpRendererCfg

camera = CameraCfg(
  prim_path="{ENV_REGEX_NS}/Camera",
  width=128,
  height=128,
  data_types=["rgb", "depth"],
  spawn=sim_utils.PinholeCameraCfg(),
  renderer_cfg=RaywarpRendererCfg(settings={**rw.FAST, "shadows.enabled": True}),
)
```

| topic | what works |
| --- | --- |
| data types | `rgb`, `rgba`, `rgb_hdr`, `albedo`, `depth`, `distance_to_image_plane`, `distance_to_camera`, `normals`, `instance_segmentation`, `semantic_segmentation` |
| can differ per environment | camera poses and intrinsics, assets, and the colour, roughness, metalness and OmniPBR specular level that `randomize_visual_material` events write. Roughness and metalness change only materials without textures. |
| not applied | events that change textures, lights or the sky |
| not supported | motion vectors, coloured segmentation, simple shading modes, distorted cameras, deformable bodies |
