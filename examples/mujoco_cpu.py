"""Render CPU MuJoCo states (robosuite, dm_control, plain `mujoco`): one image per `MjData`.

Raywarp renders the poses of a MuJoCo Warp `Data`; the simulator stays on the CPU and `show` copies
its poses there. The handles to pass, one state per environment:

  robosuite:   model `env.sim.model._model`, state `env.sim.data._data`
  dm_control:  model `physics.model.ptr`,    state `physics.data.ptr`

python examples/mujoco_cpu.py [--device cpu] [--worlds 4] [--size 128]
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

import raywarp as rw
import raywarp.integrations.mujoco

XML = """
<mujoco>
  <worldbody>
    <light type="directional" dir="0.3 0.2 -1" castshadow="true"/>
    <geom type="plane" size="3 3 0.1" rgba="0.7 0.7 0.7 1"/>
    <body pos="0 0 0.8"><freejoint/><geom type="box" size="0.2 0.2 0.2" rgba="0.8 0.3 0.2 1"/></body>
    <camera name="front" pos="0 -2.5 1.2" xyaxes="1 0 0 0 0.45 0.9"/>
  </worldbody>
</mujoco>
"""

# The poses a frame reads, with the shape of one element (a scene with flexes: `flexvert_xpos` too).
POSES = {
  "geom_xpos": (3,),
  "geom_xmat": (3, 3),
  "cam_xpos": (3,),
  "cam_xmat": (3, 3),
  "light_xpos": (3,),
  "light_xdir": (3,),
}


def show(d: mjw.Data, states: Sequence[mujoco.MjData]) -> None:
  """Copies the poses of one CPU state per world into `d`."""
  for name, element in POSES.items():
    poses = np.stack([getattr(state, name) for state in states])
    getattr(d, name).assign(poses.reshape(len(states), -1, *element).astype(np.float32))


def main(device: str | None, nworld: int, size: int) -> None:
  """Steps `nworld` CPU simulations and renders all of them each step."""
  mjm = mujoco.MjModel.from_xml_string(XML)
  states = [mujoco.MjData(mjm) for _ in range(nworld)]
  for i, state in enumerate(states):
    state.qvel[3:] = (i, 0.5 * i, 0.0)  # each world spins its box differently
  with wp.ScopedDevice(device):
    d = mjw.make_data(mjm, nworld=nworld)
    gpu = rw.integrations.mujoco.scene(mjm, mjw.put_model(mjm))
    with rw.Renderer(gpu, nworld=nworld, cameras=["front"], resolution=(size, size)) as r:
      for _ in range(3):
        for state in states:
          mujoco.mj_step(mjm, state, nstep=20)
          mujoco.mj_forward(mjm, state)  # the poses of the state just reached
        show(d, states)
        r.render(d)
      assert r.outputs.rgb is not None
      rgb = r.outputs.rgb.numpy()[:, 0]  # (nworld, size, size, channels) uint8
      print(f"rgb {rgb.shape} mean {rgb[..., :3].mean():.1f}, worlds differ: {bool((rgb[0] != rgb[-1]).any())}")


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--device", help="Warp device (default: Warp's, cuda:0 on a GPU machine)")
  p.add_argument("--worlds", type=int, default=4)
  p.add_argument("--size", type=int, default=128, help="image width and height [px]")
  a = p.parse_args()
  main(a.device, a.worlds, a.size)
