# /// script
# requires-python = "==3.12.*"
# dependencies = ["mujoco-warp[optix]==4.2.0"]
# ///
"""MuJoCo Warp's batch ray tracer on the scene's MJCF. Every frame updates the ray-tracing
structures from the simulation state, then renders."""

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from benchmarks import measure

LESS = (
  "less: Phong shading, base colour textures only, no indirect light, no reflections, no area lights, no sky light,"
  " no glass, no anti-aliasing"
)
MODES = {"optix": f"hard shadows, OptiX tracing; {LESS}", "warp": f"hard shadows, software tracing; {LESS}"}


def load(job: measure.Job) -> measure.Loaded:
  spec = mujoco.MjSpec.from_file(str(job.scene.file("mjcf")))
  spec.worldbody.add_camera(name="benchmark", fovy=job.scene.view.fovy)
  model = spec.compile()
  data = mujoco.MjData(model)
  if model.nkey:
    mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  camera = model.camera("benchmark").id
  m, d = mjw.put_model(model), mjw.put_data(model, data, nworld=job.worlds)
  position, rotation = d.cam_xpos.numpy(), d.cam_xmat.numpy()
  position[:, camera] = [v.eye for v in job.views]
  rotation[:, camera] = [v.axes() for v in job.views]
  d.cam_xpos.assign(position)
  d.cam_xmat.assign(rotation)
  context = mjw.create_render_context(
    model,
    nworld=job.worlds,
    cam_res=(job.width, job.height),
    cam_active=["benchmark"],
    render_rgb=True,
    render_depth=False,
    use_shadows=True,
    backend=job.mode,
  )
  if context.backend != job.mode:
    raise RuntimeError(f"MuJoCo Warp fell back to its {context.backend} backend")

  def render() -> None:
    mjw.refit_bvh(m, d, context)
    mjw.render(m, d, context)

  def image() -> np.ndarray:
    rgb = wp.zeros((job.worlds, job.height, job.width), dtype=wp.vec3)
    mjw.get_rgb(context, 0, rgb)
    return (rgb[0].numpy() * 255.0 + 0.5).astype(np.uint8)

  return measure.Loaded(render, wp.synchronize, image, versions=("mujoco-warp", "warp-lang", "warp-optix"))


if __name__ == "__main__":
  measure.main(MODES, load)
