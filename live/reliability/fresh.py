"""`python -m reliability.fresh FILE CAMERA LOOK OUT.npy`: the first image of FILE by raywarp alone, in a new process."""

from __future__ import annotations

import json
import sys
from typing import Any

import numpy as np
import raywarp as rw

from raywarp_live.session import View
from reliability.files import view


def _scene(file: str) -> tuple[Any, Any]:
  """The scene of `file` on the device and its MuJoCo state (None: another format)."""
  if file.endswith(".xml"):
    import mujoco
    import mujoco_warp as mjw
    import raywarp.integrations.mujoco as adapter

    model = mujoco.MjModel.from_xml_path(file)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    m, sim = mjw.put_model(model), mjw.put_data(model, data)
    return adapter.scene(model, m, sim), sim
  if file.endswith((".gltf", ".glb")):
    import raywarp.formats.gltf

    return raywarp.formats.gltf.scene(file), None
  import raywarp.formats.usd

  return raywarp.formats.usd.scene(file), None


def main(file: str, camera: str, look: str, out: str) -> None:
  """Renders `file` once from `camera` (JSON: a camera's name or [eye, target, fovy]); `look`: [width, height, settings]."""
  scene, sim = _scene(file)
  shown = json.loads(camera)
  width, height, changes = json.loads(look)
  settings = rw.RenderSettings().replace(changes)
  cameras = shown if isinstance(shown, str) else rw.CameraSpec(fovy=shown[2])
  with rw.Renderer(scene, nworld=1, cameras=cameras, resolution=(width, height), settings=settings) as renderer:
    if isinstance(own := view(shown), View):  # the pose of a camera is not under test
      renderer.camera_pose.assign(own.pose()[None, None])
    rgb = renderer.render(sim).rgb
    assert rgb is not None
    np.save(out, rgb.numpy()[0, 0, ..., :3])


if __name__ == "__main__":
  main(*sys.argv[1:])
