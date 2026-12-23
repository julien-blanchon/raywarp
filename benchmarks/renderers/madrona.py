# /// script
# requires-python = "==3.12.*"
# dependencies = ["genesis-world==1.7.0", "gs-madrona==0.0.10", "torch==2.9.1"]
# ///
"""Madrona's batch renderer through Genesis, on the scene's MJCF. Every frame reads the poses from
the simulation state, then renders."""

import genesis as gs
import mujoco
import numpy as np
import torch

from benchmarks import measure

LESS = (
  "less: diffuse and specular shading, base colour textures only, no indirect light, no reflections, no area"
  " lights, no sky light, no glass, no anti-aliasing"
)
MODES = {
  "rasterizer": f"rasterised, one light with shadows (a shadow map); {LESS}",
  "raytracer": f"ray traced, hard shadows; {LESS}",
}
FAR = 100.0


def load(job: measure.Job) -> measure.Loaded:
  path = str(job.scene.file("mjcf"))
  authored = mujoco.MjModel.from_xml_path(path)
  gs.init(backend=gs.gpu, logging_level="warning")
  renderer = gs.options.renderers.BatchRenderer(use_rasterizer=job.mode == "rasterizer")
  scene = gs.Scene(renderer=renderer, show_viewer=False)
  world = scene.add_entity(gs.morphs.MJCF(file=path))
  camera = scene.add_camera(res=(job.width, job.height), fov=job.scene.view.fovy, near=0.01, far=FAR)
  brightness = authored.light_diffuse.max(axis=1)
  for i in np.argsort(-brightness):  # the rasterizer draws the shadows of the first light only
    scene.add_light(
      pos=authored.light_pos[i],
      dir=authored.light_dir[i],
      color=authored.light_diffuse[i] / brightness[i],  # stored in 8 bits: at most 1
      intensity=float(brightness[i]),
      directional=bool(authored.light_type[i] == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL),
      cutoff=min(float(authored.light_cutoff[i]), 89.0),
      attenuation=float(authored.light_attenuation[i, 2]),
    )
  scene.build(n_envs=job.worlds)
  if authored.nkey:
    world.set_qpos(torch.tensor(authored.key_qpos[0], dtype=torch.float32).repeat(job.worlds, 1))
  camera.set_pose(
    pos=np.array([v.eye for v in job.views]), lookat=np.array([v.target for v in job.views]), up=np.array([0.0, 0.0, 1.0])
  )
  batch = scene.visualizer.batch_renderer

  def render() -> torch.Tensor:
    batch.reset()  # else Genesis returns the last images until the simulation steps
    return scene.render_all_cameras()[0][0]

  return measure.Loaded(
    render,
    torch.cuda.synchronize,
    image=lambda: render()[0, ..., :3].cpu().numpy(),
    versions=("gs-madrona", "genesis-world", "torch"),
  )


if __name__ == "__main__":
  measure.main(MODES, load)
