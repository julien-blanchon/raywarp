"""raywarp as an mjlab camera sensor.

mjlab's documented way to add a sensor is to subclass `Sensor` and its config. `RaywarpCameraSensor`
is mjlab's `CameraSensor` (same config, same `data`: rgb, depth and segmentation tensors) that
renders with its own raywarp `Renderer` instead of mjlab's shared MuJoCo Warp render context::

  from raywarp.integrations.mjlab import RaywarpCameraSensorCfg

  front = RaywarpCameraSensorCfg(name="front", camera_name="robot/front", width=128, height=128)
  scene_cfg = SceneCfg(num_envs=64, entities={...}, sensors=(front,))
  ...
  rgb = env.scene["front"].data.rgb  # (num_envs, 128, 128, 3) uint8, on the GPU

The image is rendered when `data` is first read after a step or a reset, from the model and data
arrays of mjlab's simulation: randomised model fields and body poses arrive without a copy.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, final

import mujoco
import numpy as np
import torch
import warp as wp
from mjlab.sensor import CameraSensor, CameraSensorCfg, CameraSensorData

import raywarp as rw
import raywarp.integrations.mujoco
from raywarp.integrations.torch_streams import consume_torch, publish_torch
from raywarp.settings import ColorOutput, DepthOutput, IdOutput

if TYPE_CHECKING:
  import mujoco_warp as mjw
  from mjlab.sim.sim_data import WarpBridge

_GEOM = int(mujoco.mjtObj.mjOBJ_GEOM)
_FLEX = int(mujoco.mjtObj.mjOBJ_FLEX)


@dataclasses.dataclass
class RaywarpCameraSensorCfg(CameraSensorCfg):
  """mjlab's `CameraSensorCfg`, rendered by raywarp.

  Unlike mjlab's own cameras, two of these may differ in `use_textures`, `use_shadows` and
  `enabled_geom_groups`.

  Attributes:
    use_shadows: True by default here (mjlab's default is False).
    settings: the Renderer's settings (None: the default with `use_shadows` / `use_textures`;
      given, they must agree with those two). `data_types` chooses the outputs.
    per_world: what differs per environment beyond mjlab's model fields (`rw.PerWorld`). None: the
      poses of the fixed-base entities, which reset events may move (mjlab puts them on mocap
      bodies). Such geometry is stored per environment and bounces no indirect light: for a room
      that never moves, name only the entities that do: `rw.PerWorld(pose=["robot/*"])`.
    lighting: added to the model's lighting (`rw.Lighting`).
  """

  use_shadows: bool = True
  settings: rw.RenderSettings | None = None
  per_world: rw.PerWorld | None = None
  lighting: rw.Lighting | None = None

  def build(self) -> RaywarpCameraSensor:
    """The sensor of this config (called by mjlab's `Scene`)."""
    return RaywarpCameraSensor(self)


@final
class RaywarpCameraSensor(CameraSensor):
  """One mjlab camera rendered by its own `Renderer`, a world per environment.

  Attributes:
    renderer: the Renderer, built when `data` is first read (None before): by then mjlab has
      allocated the model fields its events randomise.
  """

  requires_sensor_context = False  # keeps it out of mjlab's MuJoCo Warp render context

  def __init__(self, cfg: RaywarpCameraSensorCfg) -> None:
    """A sensor of `cfg`; mjlab calls `edit_spec`, then `initialize`."""
    super().__init__(cfg)
    self._cfg = cfg
    self._settings = _settings(cfg)
    self.renderer: rw.Renderer[mjw.Data] | None = None

  def initialize(self, mj_model: mujoco.MjModel, model: WarpBridge[mjw.Model], data: WarpBridge[mjw.Data], device: str) -> None:
    """Finds the camera and keeps the simulation's arrays (no copy)."""
    super().initialize(mj_model, model, data, device)
    self._mj_model, self._model, self._data = mj_model, model.struct, data.struct

  def _build(self) -> rw.Renderer[mjw.Data]:
    """The Renderer of this camera over mjlab's model and data."""
    cfg = self._cfg
    outputs = rw.Outputs(
      rgb=ColorOutput(channels=3) if "rgb" in cfg.data_types else None,
      depth=DepthOutput() if "depth" in cfg.data_types else None,
      seg=IdOutput() if "segmentation" in cfg.data_types else None,
    )
    scene = rw.integrations.mujoco.scene(
      self._mj_model,
      self._model,
      self._data,
      adapter=rw.integrations.mujoco.Options(geom_groups=cfg.enabled_geom_groups),
      lighting=cfg.lighting,
    )
    return rw.Renderer(
      scene,
      nworld=self._data.nworld,
      cameras=[self.camera_idx],
      resolution=(cfg.width, cfg.height),
      settings=self._settings.replace(outputs=outputs),
      per_world=cfg.per_world or _fixed_base_poses(self._mj_model),
    )

  def _compute_data(self) -> CameraSensorData:
    """Renders the current state; the tensors are views of the Renderer's outputs (overwritten by
    the next render) unless `clone_data`."""
    if self.renderer is None:
      self.renderer = self._build()
    consume_torch(self.renderer.device)
    out = self.renderer.render(self._data)
    publish_torch(self.renderer.device)
    data = CameraSensorData()
    if out.rgb is not None:
      data.rgb = wp.to_torch(out.rgb)[:, 0]
    if out.depth is not None:
      data.depth = wp.to_torch(out.depth)[:, 0, ..., None]
    if out.seg is not None:
      data.segmentation = _object_ids(wp.to_torch(out.seg)[:, 0], self._mj_model.ngeom)
    if self._cfg.clone_data:
      data = CameraSensorData(**{k: v if v is None else v.clone() for k, v in vars(data).items()})
    return data

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Restarts the temporal history of the environments `env_ids` (None: all)."""
    super().reset(env_ids)
    if self.renderer is None:
      return
    if isinstance(env_ids, slice):
      env_ids = torch.arange(self._data.nworld, device=str(self.renderer.device))[env_ids]
    consume_torch(self.renderer.device)
    self.renderer.reset_worlds(None if env_ids is None else wp.from_torch(env_ids.contiguous()))


def _settings(cfg: RaywarpCameraSensorCfg) -> rw.RenderSettings:
  """`cfg.settings`, or the default with mjlab's two flags.

  Raises:
    ValueError: for `settings` that contradict `use_shadows` or `use_textures`.
  """
  if cfg.settings is None:
    return rw.RenderSettings().replace(
      **{"shadows.enabled": cfg.use_shadows, "surfaces.textures": "auto" if cfg.use_textures else False}
    )
  shadows, textures = cfg.settings.shadows.enabled, cfg.settings.surfaces.textures is not False
  if (shadows, textures) != (cfg.use_shadows, cfg.use_textures):
    raise ValueError(
      f"camera {cfg.name!r}: settings (shadows {shadows}, textures {textures}) contradict"
      f" use_shadows={cfg.use_shadows}, use_textures={cfg.use_textures}: make them agree"
    )
  return cfg.settings


def _fixed_base_poses(mjm: mujoco.MjModel) -> rw.PerWorld:
  """The geoms of mjlab's fixed-base entities (the ones on mocap bodies), posed per world."""
  on_mocap = mjm.body_mocapid[mjm.body_rootid[mjm.geom_bodyid]] >= 0
  return rw.PerWorld(pose=[int(geom) for geom in np.flatnonzero(on_mocap)])


def _object_ids(seg: torch.Tensor, ngeom: int) -> torch.Tensor:
  """Raywarp's ids (geom g: g, flex f: ngeom + f, miss: -1) -> mjlab's (object id, mjtObj type)."""
  flex = seg >= ngeom
  kind = torch.where(flex, _FLEX, _GEOM).masked_fill(seg < 0, -1)
  return torch.stack((torch.where(flex, seg - ngeom, seg), kind), dim=-1).int()
