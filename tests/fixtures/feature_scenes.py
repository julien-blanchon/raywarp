"""Four of the USD test scenes (tests/data/scenes) with their cameras, loaded into a Renderer."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import warp as wp

import raywarp as rw
import raywarp.formats.usd

if TYPE_CHECKING:
  from collections.abc import Mapping, Sequence

SCENES: Final = Path(__file__).parents[1] / "data" / "scenes"

type Vec3 = tuple[float, float, float]
type View = tuple[Vec3, Vec3, float]  # eye, target, vertical field of view [degrees]


@dataclasses.dataclass(frozen=True)
class FeatureScene:
  """A scene file, its two cameras, a place to move them to, and the settings it needs."""

  file: str
  views: tuple[View, View]
  moved: View
  settings: Mapping[str, object] = dataclasses.field(default_factory=dict)


FEATURES: Final[dict[str, FeatureScene]] = {
  "glass": FeatureScene(
    "glass.usda",
    (((0, -4.0, 1.8), (0, 0.3, 0.5), 60.0), ((1.0, -2.2, 0.6), (1.0, 0, 0.5), 45.0)),
    ((0.6, -4.0, 1.8), (0, 0.3, 0.5), 60.0),
    {"transparency.enabled": True},
  ),
  "cutouts": FeatureScene(
    "cutouts.usda",
    (((0, -4.0, 1.2), (0, 1.0, 0.9), 55.0), ((3.2, -2.2, 1.4), (1.2, 1.5, 0.8), 50.0)),
    ((1.15, -3.5, 1.42), (0.5, 1.0, 0.83), 55.0),
  ),
  "environment": FeatureScene(
    "environment.usda",
    (((0, -4.0, 1.5), (0, 0.2, 0.4), 50.0), ((2.5, -2.5, 3.0), (0, 0, 0), 50.0)),
    ((1.2, -3.0, 1.5), (0, 0.2, 0.4), 50.0),
  ),
  "lights_area": FeatureScene(
    "lights_area.usda",
    (((0, -7.5, 1.0), (0, 0, 0.6), 50.0), ((2.4, -1.8, 0.45), (2.4, 0.3, 0.25), 55.0)),
    ((1.2, -4.5, 1.0), (0.4, 0, 0.6), 50.0),
  ),
}


def pose(view: View) -> np.ndarray:
  """The (7,) camera transform of a view: position, then quaternion x y z w."""
  eye, target, _ = view
  back = np.subtract(eye, target)
  back /= np.linalg.norm(back)
  right = np.cross((0.0, 0.0, 1.0), back)
  right /= np.linalg.norm(right)
  axes = np.stack([right, np.cross(back, right), back], axis=1).astype(np.float32)
  return np.array([*eye, *wp.quat_from_matrix(wp.mat33f(*axes.ravel()))], np.float32)


@dataclasses.dataclass(frozen=True)
class Rig:
  """A loaded scene and its Renderer."""

  r: rw.Renderer[None]
  gpu: rw.GpuScene[None]

  def set_views(self, views: Sequence[View]) -> None:
    """Puts the cameras of every world at `views`."""
    poses = np.stack([pose(v) for v in views])
    self.r.camera_pose.assign(np.tile(poses, (self.r.nworld, 1, 1)))

  def render(self, *, frames: int = 1, seed: int = 0) -> rw.RenderOutputs:
    """Renders `frames` frames with the seeds from `seed` on; the last one's outputs."""
    for k in range(frames):
      self.r.render(seed=seed + k)
    return self.r.outputs

  def rgb(self) -> np.ndarray:
    """(nworld, ncam, h, w, 3) uint8 of the last render."""
    assert self.r.outputs.rgb is not None
    return self.r.outputs.rgb.numpy()[..., :3]

  def hdr(self) -> np.ndarray:
    """(nworld, ncam, h, w, 3) float32 linear radiance of the last render."""
    assert self.r.outputs.hdr is not None
    return self.r.outputs.hdr.numpy()[..., :3]


def load(
  name: str,
  *,
  settings: Mapping[str, object] | None = None,
  res: tuple[int, int] = (64, 64),
  nworld: int = 1,
  views: Sequence[View] | None = None,
  per_world: rw.PerWorld | None = None,
  device: wp.DeviceLike = None,
) -> Rig:
  """A Renderer of scene `name` on `device`, with the scene's settings, then `settings`."""
  scene = FEATURES[name]
  views = views or scene.views
  with wp.ScopedDevice(device):
    gpu = rw.formats.usd.scene(str(SCENES / scene.file), cache=None)
    r = rw.Renderer(
      gpu,
      nworld=nworld,
      cameras=[rw.CameraSpec(fovy=view[2]) for view in views],
      resolution=res,
      settings=rw.RenderSettings().replace(gi=rw.settings.GI()).replace(**{**scene.settings, **(settings or {})}),
      per_world=per_world,
    )
    rig = Rig(r, gpu)
    rig.set_views(views)
  return rig
