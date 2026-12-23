# /// script
# requires-python = "==3.12.*"
# dependencies = ["mani-skill==3.0.1", "sapien==3.0.3", "torch==2.9.1", "mujoco"]
# ///
"""ManiSkill 3's batched camera (SAPIEN, a Vulkan rasteriser) on the scene's MJCF. Every frame
copies the poses from the GPU simulation, renders, and hands the images to CUDA."""

import math

import gymnasium
import mujoco
import torch
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs import Pose

from benchmarks import measure

MODES = {
  "minimal": "rasterised, shadow maps; less: base colour textures only, no indirect light, no reflections, no area"
  " lights, no sky light, no glass, no anti-aliasing"
}
FAR = 100.0


@register_env("RaywarpBenchmark-v1")
class Benchmark(BaseEnv):
  """The MJCF, its lights, and one camera per environment."""

  SUPPORTED_REWARD_MODES = ("none",)

  def __init__(self, *args: object, job: measure.Job, **kwargs: object) -> None:
    self.job = job
    self.path = str(job.scene.file("mjcf"))
    self.authored = mujoco.MjModel.from_xml_path(self.path)
    super().__init__(*args, robot_uids="none", **kwargs)

  @property
  def _default_sensor_configs(self) -> list[CameraConfig]:
    views = self.job.views
    pose = Pose.create(torch.stack([sapien_utils.look_at(v.eye, v.target).raw_pose[0] for v in views]))
    fov = math.radians(self.job.scene.view.fovy)
    return [CameraConfig("camera", pose, self.job.width, self.job.height, fov=fov, near=0.01, far=FAR)]

  def _load_scene(self, options: dict) -> None:
    parsed = self.scene.create_mjcf_loader().parse(self.path)
    self.robots = [builder.build() for builder in parsed["articulation_builders"]]
    for i, builder in enumerate(parsed["actor_builders"]):
      builder.build_static(name=f"static{i}")

  def _initialize_episode(self, env_idx: torch.Tensor, options: dict) -> None:
    if self.authored.nkey:
      (robot,) = self.robots
      robot.set_qpos(torch.tensor(self.authored.key_qpos[0], dtype=torch.float32).repeat(len(env_idx), 1))

  def _load_lighting(self, options: dict) -> None:
    model = self.authored
    self.scene.set_ambient_light(model.vis.headlight.ambient.tolist())
    for i in range(model.nlight):
      position, direction, color = model.light_pos[i].tolist(), model.light_dir[i].tolist(), model.light_diffuse[i].tolist()
      if model.light_type[i] == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL:
        self.scene.add_directional_light(direction, color, shadow=True, shadow_scale=10, shadow_map_size=2048)
      elif model.light_type[i] == mujoco.mjtLightType.mjLIGHT_SPOT:
        cone = 2.0 * math.radians(min(float(model.light_cutoff[i]), 80.0))
        self.scene.add_spot_light(position, direction, inner_fov=cone, outer_fov=cone, color=color, shadow=True)
      else:
        self.scene.add_point_light(position, color, shadow=True)

  def evaluate(self) -> dict:
    return {}

  # ManiSkill asks its robot for these two; here the robot is a plain part of the scene.
  def _get_obs_agent(self) -> dict:
    return {}

  def get_state_dict(self) -> dict:
    return self.scene.get_sim_state()

  def _get_obs_extra(self, info: dict) -> dict:
    return {}


def load(job: measure.Job) -> measure.Loaded:
  env = gymnasium.make(
    "RaywarpBenchmark-v1",
    job=job,
    num_envs=job.worlds,
    obs_mode="rgb",
    sim_backend="physx_cuda",
    render_backend="gpu",
    sensor_configs={"shader_pack": job.mode},
  ).unwrapped
  env.reset(seed=0)

  def render() -> torch.Tensor:
    return env._get_obs_sensor_data()["camera"]["rgb"]  # the observation without the physics step

  return measure.Loaded(
    render,
    torch.cuda.synchronize,
    image=lambda: render()[0, ..., :3].cpu().numpy(),
    versions=("mani-skill", "sapien", "torch"),
  )


if __name__ == "__main__":
  measure.main(MODES, load)
