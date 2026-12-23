"""The lights fitted to emissive instances (`scene/lighting/emissive.py`) follow their instance.

A light standing for an instance's emission (`GpuScene.light_instance`) was fitted where `upload`
found that instance (`GpuScene.init_pose`). Its position and axes are kept in the instance's frame
here, and written every frame from the pose the instance has in each world, whoever moves it: a
simulator's body, a world's placement or `Renderer.per_world.columns("instance.pos", ...)`. The
probes keep the bounce light of the pose at the bake (`shade.gi.groups.Skips.motion_lights`), so a
moving headlight re-lights nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp.core.kernels.abi.tables import batched
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.pipeline.platform.launches import CachedLaunch

if TYPE_CHECKING:
  from raywarp.core.pipeline.gpu_scene.binding import PoseBuffers, Slots
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene
  from raywarp.core.pipeline.worlds.sharing import Layout

  # The shared instances' (nshared,) positions and rotations.
  type SharedPoses = tuple[wp.array[wp.vec3, [int]], wp.array[wp.mat33, [int]]]

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# The light tables a pose moves.
POSE_SLOTS: Final = ("light.pos", "light.dir", "light.axis")
# Poses further apart than this [m, or per rotation entry] are different placements.
_SAME_POSE: Final = 1.0e-5


@wp.kernel
def place(
  # In:
  pos: wp.array2d[wp.vec3],
  direction: wp.array2d[wp.vec3],
  axis: wp.array2d[wp.vec3],
  instance: wp.array1d[int],
  slot: wp.array1d[int],
  local_pos: wp.array1d[wp.vec3],
  local_dir: wp.array1d[wp.vec3],
  local_axis: wp.array1d[wp.vec3],
  world_pos: wp.array2d[wp.vec3],
  world_rot: wp.array2d[wp.mat33],
  shared_pos: wp.array1d[wp.vec3],
  shared_rot: wp.array1d[wp.mat33],
  # Out:
  out_pos: wp.array2d[wp.vec3],
  out_dir: wp.array2d[wp.vec3],
  out_axis: wp.array2d[wp.vec3],
):
  """Light li of row w: its instance's pose there times its pose in the instance's frame; a light
  of no instance as the scene (or its simulator) has it. `slot`: `Layout.pose_slot`."""
  w, li = wp.tid()
  if instance[li] < 0:
    out_pos[w, li] = batched(pos, w, li)
    out_dir[w, li] = batched(direction, w, li)
    out_axis[w, li] = batched(axis, w, li)
    return
  s = slot[li]
  if s >= 0:
    origin = world_pos[w, s]
    rot = world_rot[w, s]
  else:
    origin = shared_pos[-1 - s]
    rot = shared_rot[-1 - s]
  out_pos[w, li] = origin + rot * local_pos[li]
  out_dir[w, li] = wp.normalize(rot * local_dir[li])
  out_axis[w, li] = wp.normalize(rot * local_axis[li])


@final
class CarriedLights:
  """The light poses of a Renderer whose emissive instances are not all where `upload` found them.

  Attributes:
    moving: the lights whose instance has its own pose in each world, sorted.
    slots: the "light.pos", "light.dir" and "light.axis" tables `write` fills.
  """

  def __init__(self, scene: GpuScene, layout: Layout, nworld: int) -> None:
    """The lights' poses in their instances' frames and their tables, on the scene's device."""
    device = scene.device
    instance = scene.light_instance
    held = np.flatnonzero(instance >= 0)
    ids = instance[held]
    self.moving: tuple[int, ...] = tuple(held[layout.per_world[ids]].tolist())
    to_local = np.linalg.inv(scene.init_pose.rot[ids].astype(np.float64))
    slot = np.zeros(len(instance), np.int32)
    slot[held] = layout.pose_slot[ids]
    self._inputs = [wp.array(instance, dtype=int, device=device), wp.array(slot, dtype=int, device=device)]
    for name in POSE_SLOTS:
      world = host_copy(scene.tables[name])[0].astype(np.float64)
      local = np.zeros((len(instance), 3), np.float32)
      offset = world[held] - scene.init_pose.pos[ids] if name == "light.pos" else world[held]
      local[held] = np.einsum("kij,kj->ki", to_local, offset)
      self._inputs.append(wp.array(local, dtype=wp.vec3, device=device))
    # One row for all worlds unless a light has a pose per world.
    per_world = self.moving or scene.binding.moving_lights() or scene.tables["light.pos"].shape[0] > 1
    rows = nworld if per_world else 1
    self.slots: Slots = {name: wp.zeros((rows, len(instance)), dtype=wp.vec3, device=device) for name in POSE_SLOTS}
    self._launch = CachedLaunch()

  @staticmethod
  def of(scene: GpuScene, layout: Layout, nworld: int, shared: SharedPoses) -> CarriedLights | None:
    """The carried lights of a renderer, or None when every one is where `upload` fitted it."""
    ids = np.unique(scene.light_instance[scene.light_instance >= 0])
    if not len(ids):
      return None
    if layout.per_world[ids].any():
      return CarriedLights(scene, layout, nworld)
    k = -1 - layout.pose_slot[ids]
    moved = np.abs(host_copy(shared[0])[k] - scene.init_pose.pos[ids]).max()
    turned = np.abs(host_copy(shared[1])[k] - scene.init_pose.rot[ids]).max()
    return CarriedLights(scene, layout, nworld) if max(moved, turned) > _SAME_POSE else None

  def write(self, slots: Slots, poses: PoseBuffers, shared: SharedPoses) -> None:
    """Places the lights at the frame's instance poses (device work only); `slots`: the light
    tables of the scene and its binding."""
    out = [self.slots[name] for name in POSE_SLOTS]
    self._launch.launch(
      place,
      out[0].shape,
      inputs=[*(slots[name] for name in POSE_SLOTS), *self._inputs, poses.pos, poses.rot, *shared],
      outputs=out,
      device=out[0].device,
    )
