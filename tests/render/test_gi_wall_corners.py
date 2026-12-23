"""The indirect light of a dark room whose walls are built of pieces that touch and overlap."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from conftest import required

import raywarp as rw
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.shade.gi.cube import COMPACT_BIT
from raywarp.scene.model.lights import EnvironmentLight

_CUDA = pytest.param("cuda:0", marks=pytest.mark.skipif(not wp.is_cuda_available(), reason="OptiX needs CUDA"))
# The room's inner size [m], the thickness of its walls, and the height at which one wall is cut in
# two: the upper piece stands on the lower one, their faces at the same place.
_X, _Y, _Z = 7.0, 5.0, 3.0
_THICK, _CUT = 0.2, 0.9


def _box(low: tuple[float, float, float], high: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
  """The half size and the frame of a box between two corners."""
  a, b = np.array(low), np.array(high)
  frame = np.eye(4)
  frame[:3, 3] = (a + b) / 2
  return (b - a) / 2, frame


def _pose(eye: tuple[float, float, float], to: tuple[float, float, float]) -> list[float]:
  """The pose of a camera at `eye` that looks at `to`."""
  back = np.array(eye, float) - np.array(to, float)
  back = back / float(np.sqrt(back @ back))
  right = np.cross((0.0, 0.0, 1.0), back)
  right = right / float(np.sqrt(right @ right))
  turn = np.stack([right, np.cross(back, right), back], axis=1)
  return [*eye, *wp.quat_from_matrix(wp.mat33(*turn.ravel().tolist()))]


def _indirect(device: str, corners: str) -> np.ndarray:
  """The indirect light at the two corners of the cut wall, seen from inside the closed room, and
  of the cut wall from outdoors, where the sun and the sky are. `corners`: whether the pieces of
  the room run into each other or end at the next one's face."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8)))
  t, x, y, z = _THICK, _X, _Y, _Z
  # How far a piece runs into the next one.
  e = t if corners == "overlap" else 0.0
  pieces = (
    ((-t, -e, -e), (0, y + e, z + e)),
    ((x, -e, _CUT), (x + t, y + e, z + e)),
    ((-t, -t, -e), (x + t, 0, z + e)),
    ((-t, y, -e), (x + t, y + t, z + e)),
    ((-t, -t, -t), (x + t, y + t, 0)),
    ((-t, -t, z), (x + t, y + t, z + t)),
    # Last: of two faces at one place the software tracer reports the later piece's, here the back
    # of this lower piece, as OptiX may.
    ((x, -e, -e), (x + t, y + e, _CUT)),
  )
  for low, high in pieces:
    size, frame = _box(low, high)
    b.add_instance("box", material=grey, size=size.tolist(), xform=frame)
  b.add_light(rw.Light.sun(direction=(-0.6, 0.4, -0.7), illuminance=20.0))
  b.add_environment(EnvironmentLight(intensity=5.0))
  settings = rw.RenderSettings().replace(
    {
      "gi.enabled": True,
      "gi.spacing": 0.5,
      "outputs": rw.Outputs.of("indirect"),
      "performance.traversal": "software" if device == "cpu" else "optix",
    }
  )
  views = (((4, 2.5, 1), (x, 0, 1)), ((4, 2.5, 1), (x, y, 1)), ((x + 3, 2.5, 1), (x, 2.5, 1)))
  cameras = [rw.CameraSpec(fovy=70.0)] * len(views)
  with rw.Renderer(rw.upload(b.build(), device), nworld=1, cameras=cameras, resolution=(96, 96), settings=settings) as r:
    r.camera_pose.assign(np.array([[_pose(*v) for v in views]], np.float32))
    r.render()
    return required(r.outputs.indirect).numpy()[0].max(-1)


@pytest.mark.parametrize("corners", ["overlap", "touch"])
@pytest.mark.parametrize("device", ["cpu", _CUDA])
def test_no_light_from_outside_at_the_corners_of_a_dark_room(
  device: str, corners: str, monkeypatch: pytest.MonkeyPatch
) -> None:
  """No light enters the room: its walls stay dark up to their corners, where a ray from inside the
  wall meets faces of two pieces at one place and reports either. No part of a wall counts as a
  small object, whose inside may be read from the room."""
  walls: list[np.ndarray] = []

  def keep(_key: object, arrays: dict[str, np.ndarray]) -> None:
    if "walls" in arrays:
      walls.append(np.asarray(arrays["walls"])[..., 3].copy())

  monkeypatch.setattr(bake_cache, "load", lambda _: None)
  monkeypatch.setattr(bake_cache, "save", keep)
  light = _indirect(device, corners)
  outside = float(np.median(light[2]))
  assert len(walls) == 1
  assert outside > 0.5
  assert np.count_nonzero(np.right_shift(walls[0], COMPACT_BIT)) == 0
  assert light[:2].max() < 0.001 * outside
