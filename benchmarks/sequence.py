"""The short films of the temporal check, frame by frame: where the camera stands and how far the
scene's moving objects are."""

from __future__ import annotations

import dataclasses
import math

from benchmarks import scene as scenes

FRAMES, FPS = 60, 30
STOP = 45  # what moves stands still from this frame, which shows what trails behind it
RESET = 30  # the world restarts at this frame
DARK = range(20, 40)  # the lamp is off
PAN_DEGREES = 0.2  # per frame: about 2.5 pixels of a 512x512 image
ORBIT_DEGREES, ORBIT_NEARER = 0.4, 0.005  # per frame: it comes nearer, so a camera beside a wall stays in its room
CAMERA_MOVES = ("pan", "orbit")


@dataclasses.dataclass(frozen=True)
class Pose:
  """One frame: the camera, the share done of `Scene.motion`, `Scene.contact` and the lamp's move,
  and whether the lamp is on."""

  view: scenes.View
  moved: float = 0.0
  lifted: float = 0.0
  lamp_moved: float = 0.0
  lamp_on: bool = True


def turned(center: tuple[float, float, float], point: tuple[float, float, float], degrees: float) -> tuple[float, float, float]:
  """`point` turned to the left about the vertical axis through `center`."""
  angle = math.radians(degrees)
  x, y = point[0] - center[0], point[1] - center[1]
  return (
    center[0] + math.cos(angle) * x - math.sin(angle) * y,
    center[1] + math.sin(angle) * x + math.cos(angle) * y,
    point[2],
  )


def orbit(view: scenes.View, frame: int) -> scenes.View:
  """The camera turned about its target, and nearer to it, after `frame` frames."""
  near = 1.0 - ORBIT_NEARER * frame
  turned_eye = turned(view.target, view.eye, ORBIT_DEGREES * frame)
  x, y, z = (center + near * (point - center) for center, point in zip(view.target, turned_eye, strict=True))
  return dataclasses.replace(view, eye=(x, y, z))


def share(frame: int, frames: int = STOP) -> float:
  """0 to 1 over the first `frames` frames, with a soft start and stop."""
  return (1.0 - math.cos(math.pi * min(max(frame / frames, 0.0), 1.0))) / 2.0


def films(scene: scenes.Scene, view: scenes.View) -> dict[str, list[Pose]]:
  """The poses of every film `scene` has, by name: more when it says what moves. In "reset" the
  objects stand at the end of their motion, then jump back to its start; in "contact" an object
  leaves its support and returns."""
  frames = range(FRAMES)
  made = {
    "still": [Pose(view)] * FRAMES,
    "pan": [Pose(dataclasses.replace(view, target=turned(view.eye, view.target, PAN_DEGREES * i))) for i in frames],
    "orbit": [Pose(orbit(view, i)) for i in frames],
  }
  if scene.motion is not None:
    made["moving"] = [Pose(view, moved=share(i)) for i in frames]
    made["reset"] = [Pose(view, moved=1.0 if i < RESET else 0.0) for i in frames]
  if scene.contact is not None:
    made["contact"] = [Pose(view, lifted=share(i, 20) - share(i - 25, 20)) for i in frames]
  if scene.lamp is not None:
    made["lamp switched"] = [Pose(view, lamp_on=i not in DARK) for i in frames]
    if any(scene.lamp.move):
      made["lamp moved"] = [Pose(view, lamp_moved=share(i)) for i in frames]
  return made
