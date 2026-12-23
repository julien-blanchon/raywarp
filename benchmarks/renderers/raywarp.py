"""raywarp, on the scene's original file: USD as a static scene, MJCF through MuJoCo Warp's state
(poses are read and the ray-tracing structures updated every frame). The "simple" mode always reads
the MJCF and draws about what MuJoCo Warp and Newton draw. Runs in the checkout's environment."""

import dataclasses
from collections.abc import Mapping

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

import raywarp as rw
import raywarp.formats.usd
import raywarp.integrations.mujoco
import raywarp.settings
from benchmarks import measure

BAKED = "indirect light from probes, computed once before the timed frames"
MODES = {
  "simple": "hard shadows of the 8 strongest lights; no indirect light, no reflections, no area lights, no anti-aliasing",
  "fast": f"direct light, 2 shadow casters, no reflections, no anti-aliasing; {BAKED}",
  "balanced": f"area lights, 8 shadow casters, reflections, temporal anti-aliasing; {BAKED}",
  "quality": f"balanced with soft shadows from 2 rays and bloom; {BAKED}",
}
SIMPLE = {**rw.FAST, "gi.enabled": False, "lighting.max_exact": 8, "shadows.max_casters": 8}
SETTINGS = {"simple": SIMPLE, **raywarp.settings.PRESETS}


@dataclasses.dataclass(frozen=True)
class Source:
  """A scene on the GPU. `model` and `sim` are the MuJoCo model and the MuJoCo Warp state its poses
  are read from (None: nothing moves). `ev100` None: automatic exposure."""

  gpu: rw.GpuScene
  model: mujoco.MjModel | None
  sim: mjw.Data | None
  ev100: float | None


def upload(job: measure.Job) -> Source:
  scene = job.scene
  if scene.original == "usd" and job.mode != "simple":
    return Source(rw.upload(raywarp.formats.usd.load(job.file("usd")), "cuda"), None, None, scene.ev100)
  model = mujoco.MjModel.from_xml_path(str(scene.file("mjcf")))
  data = mujoco.MjData(model)
  if model.nkey:
    mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  gpu = raywarp.integrations.mujoco.scene(model, mjw.put_model(model))
  sim = mjw.put_data(model, data, nworld=job.worlds)
  return Source(gpu, model, sim, raywarp.settings.Exposure().ev100)  # the default: MuJoCo lights are relative to it


def renderer(
  job: measure.Job,
  source: Source,
  changes: Mapping[str, object],
  cameras: int = 1,
  per_world: rw.PerWorld | None = None,
) -> rw.Renderer:
  """The renderer of the job's mode, with `changes` to its settings and `cameras` per world."""
  look: dict[str, object] = {"post.tone_mapper": "aces_rtx"}
  if source.ev100 is not None:
    look |= {"exposure.mode": "manual", "exposure.ev100": source.ev100}
  made = rw.Renderer(
    source.gpu,
    nworld=job.worlds,
    cameras=[rw.CameraSpec(fovy=job.scene.view.fovy)] * cameras,
    resolution=(job.width, job.height),
    settings=rw.RenderSettings().replace(SETTINGS[job.mode]).replace(look | dict(changes)),
    per_world=per_world,
  )
  poses = np.array([(*v.eye, *v.quaternion()) for v in job.scene.views(job.worlds * cameras)], np.float32)
  made.camera_pose.assign(poses.reshape(job.worlds, cameras, 7))
  return made


def loaded(made: rw.Renderer, source: Source) -> measure.Loaded:
  return measure.Loaded(
    render=lambda: made.render(source.sim),
    sync=lambda: wp.synchronize_device("cuda"),
    image=lambda: made.outputs.rgb.numpy()[0, 0, ..., :3],
    versions=("raywarp", "warp-lang", "mujoco-warp"),
  )


def load(job: measure.Job) -> measure.Loaded:
  source = upload(job)
  return loaded(renderer(job, source, {}), source)


if __name__ == "__main__":
  measure.main(MODES, load)
