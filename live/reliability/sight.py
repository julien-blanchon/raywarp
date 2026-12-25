"""What the camera of a scene sees: the objects, by size in the image, and where there is room in front of it."""

from __future__ import annotations

import dataclasses
from typing import final

import numpy as np
import raywarp as rw
from raywarp.viewer import camera as viewer_camera

from raywarp_live.session import View
from reliability.files import Camera, view


@final
@dataclasses.dataclass
class Sight:
  """The view of a scene.

  Attributes:
    camera: the name of a camera of the scene, or [eye, target, fovy].
    objects: (prim path or geom name, (2, 3) world bounds), those that fill 0.2 to 30 % of the image first.
    images: the scene's image files.
    eye, side, distance: the camera's place, its right, and how far away the scene is [m].
    square: (4, 3) corners of a square in front of the camera.
    root: (4, 4) from the file's coordinates to raywarp's (metres, Z up).
  """

  camera: Camera
  objects: list[tuple[str, np.ndarray]]
  images: list[str]
  eye: np.ndarray
  forward: np.ndarray
  side: np.ndarray
  distance: float
  square: np.ndarray
  root: np.ndarray

  def to_stage(self, world: np.ndarray, *, point: bool = False) -> np.ndarray:
    """A direction (or point) in the file's coordinates."""
    return (np.linalg.inv(self.root) @ np.append(world, 1.0 if point else 0.0))[:3]

  def other_view(self) -> Camera:
    """A view from a little to the side."""
    eye = self.eye + 0.1 * self.distance * self.side
    return eye.tolist(), (self.eye + self.distance * self.forward).tolist(), 50.0


def look(
  gpu: rw.GpuScene,
  sim: object,
  camera: Camera | None,
  host: rw.Scene | None,
  names: list[str],
  root: np.ndarray,
  framed: Camera,
) -> Sight:
  """What `camera` sees (None: the scene's first camera, without one `framed`). `names`: of each segment id."""
  if camera is None:
    camera = next(iter(gpu.cameras)) if gpu.cameras else framed
  spec = camera if isinstance(camera, str) else rw.CameraSpec(fovy=camera[2])
  settings = rw.RenderSettings(outputs=rw.Outputs.of("rgb", "seg", "position")).replace({"gi.enabled": False})
  with rw.Renderer(gpu, nworld=1, cameras=spec, resolution=(256, 256), settings=settings) as renderer:
    if isinstance(own := view(camera), View):
      renderer.camera_pose.assign(own.pose()[None, None])
    out = renderer.render(sim)
    assert out.seg is not None and out.position is not None
    seg, position = out.seg.numpy()[0, 0].reshape(256, 256), out.position.numpy()[0, 0].reshape(256, 256, 3)
    pose = renderer.camera_pose.numpy()[0, 0]
  eye, turn = pose[:3], _matrix(pose[3:])
  ids, counts = np.unique(seg[seg >= 0], return_counts=True)
  order = sorted(range(len(ids)), key=lambda i: (not 0.002 <= counts[i] / seg.size <= 0.3, -counts[i]))
  objects = []
  for i in order:
    if ids[i] < len(names) and names[ids[i]]:
      points = position[seg == ids[i]]
      objects.append((names[ids[i]], np.array([points.min(axis=0), points.max(axis=0)])))
  far = np.linalg.norm(position[seg >= 0] - eye, axis=1)
  distance = float(np.median(far)) if len(far) else 1.0
  near = 0.5 * float(np.quantile(far, 0.1)) if len(far) else 0.5
  right, up, forward = turn[:, 0], turn[:, 1], -turn[:, 2]
  middle, half = eye + near * forward, 0.12 * near
  square = np.array([middle + half * (x * right + y * up) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
  images = [] if host is None else host.images.paths.tolist()
  return Sight(camera, objects, images, eye, forward, right, distance, square, root)


def _matrix(q: np.ndarray) -> np.ndarray:
  """The rotation matrix of quaternion (x, y, z, w)."""
  x, y, z, w = (float(v) for v in q)
  return np.array(
    [
      [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
  )


def framed(host: rw.Scene) -> Camera:
  """A view of the whole scene."""
  return plain(viewer_camera.home_view(host))


def plain(shown: viewer_camera.View) -> Camera:
  """A view of raywarp's viewer."""
  eye, target, fovy = shown
  return [float(v) for v in eye], [float(v) for v in target], float(fovy)
