# /// script
# requires-python = "==3.12.*"
# dependencies = ["newton[sim,optix]==1.9.0", "trimesh", "scipy", "pillow"]
# ///
"""Newton's SensorCamera on the scene's MJCF. Every frame updates the ray-tracing structures from
the state, then renders."""

import math

import mujoco
import newton
import numpy as np
import warp as wp
from newton.sensors import SensorCamera

from benchmarks import measure

LESS = (
  "less: diffuse shading, base colour textures only, one directional light, no indirect light, no reflections,"
  " no glass, no anti-aliasing"
)
MODES = {"optix": f"hard shadows, OptiX tracing; {LESS}", "warp": f"hard shadows, software tracing; {LESS}"}


def load(job: measure.Job) -> measure.Loaded:
  path = str(job.scene.file("mjcf"))
  authored = mujoco.MjModel.from_xml_path(path)
  world = newton.ModelBuilder()
  world.add_mjcf(path)
  if authored.nkey:
    world.joint_q[:] = authored.key_qpos[0].tolist()
  if world.body_count:
    builder = newton.ModelBuilder()
    builder.replicate(world, job.worlds)
    view_world = np.arange(job.worlds)
  else:  # nothing moves: every camera looks at one shared copy
    builder, view_world = world, np.zeros(job.worlds)
  model = builder.finalize()
  state = model.state()
  newton.eval_fk(model, model.joint_q, model.joint_qd, state)
  model.bvh_build_shapes(state, backend=job.mode)

  config = SensorCamera.RenderConfig(enable_shadows=True, enable_textures=True)
  sensor = SensorCamera(model, default_render_config=config, backend=job.mode)
  sun = int(np.flatnonzero(authored.light_type == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)[0])
  sensor.create_default_light(direction=wp.vec3f(*authored.light_dir[sun]), color=authored.light_diffuse[sun])
  sensor.set_ambient_light(authored.vis.headlight.ambient)
  rays = SensorCamera.compute_camera_rays_pinhole(job.width, job.height, fov=math.radians(job.scene.view.fovy))
  cameras = wp.array([wp.transformf(v.eye, v.quaternion()) for v in job.views], dtype=wp.transformf)
  worlds = wp.array(view_world, dtype=wp.int32)
  color = sensor.allocate_image_color(job.worlds, job.width, job.height)

  def render() -> None:
    model.bvh_refit_shapes(state, backend=job.mode)
    sensor.update(state, cameras, rays, color_image=color, world_indices=worlds)

  def image() -> np.ndarray:
    return color[0].numpy().view(np.uint8).reshape(job.height, job.width, 4)[..., :3].copy()

  return measure.Loaded(render, wp.synchronize, image, versions=("newton", "warp-lang", "warp-optix"))


if __name__ == "__main__":
  measure.main(MODES, load)
