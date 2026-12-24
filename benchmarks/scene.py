"""A benchmark scene: a folder `benchmarks/scenes/<name>/` whose `scene.toml` says what it is, where
its files are and where the camera stands. Every renderer reads the scene through this file."""

from __future__ import annotations

import dataclasses
import math
import os
import subprocess
import tomllib
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).parent / "scenes"
# Worlds after the first look from an eye moved by this much (standard deviation, metres), so no two
# images of a batch are the same.
EYE_JITTER = 0.03


@dataclasses.dataclass(frozen=True)
class View:
  """A camera: it looks from `eye` to `target`, Z up; `fovy` is its vertical field of view in
  degrees."""

  eye: tuple[float, float, float]
  target: tuple[float, float, float]
  fovy: float

  def axes(self) -> np.ndarray:
    """(3, 3) camera-to-world rotation; the columns are right, up and backward (the camera looks
    along -Z)."""
    forward = np.subtract(self.target, self.eye)
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, (0.0, 0.0, 1.0))
    right = right / np.linalg.norm(right)
    return np.stack([right, np.cross(right, forward), -forward], axis=1)

  def quaternion(self) -> tuple[float, float, float, float]:
    """The rotation of `axes` as (x, y, z, w)."""
    m = self.axes()
    w = math.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2])) / 2.0
    x, y, z = (
      math.copysign(math.sqrt(max(0.0, 1.0 + 2.0 * m[i, i] - np.trace(m))) / 2.0, d)
      for i, d in enumerate((m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]))
    )
    return x, y, z, w


@dataclasses.dataclass(frozen=True)
class Motion:
  """What moves in the temporal check: some objects of a USD scene as one rigid body, or the joints
  of an MJCF scene's robot.

  Attributes:
    usd: name patterns of the moving objects in that file.
    pivot, turn, move: at the end they have turned by `turn` degrees about the vertical axis through
      `pivot` and moved by `move`.
    joints: how far each joint has turned at the end, in degrees.
  """

  usd: tuple[str, ...] = ()
  pivot: tuple[float, float, float] = (0.0, 0.0, 0.0)
  turn: float = 0.0
  move: tuple[float, float, float] = (0.0, 0.0, 0.0)
  joints: dict[str, float] = dataclasses.field(default_factory=dict)

  def transform(self, share: float) -> np.ndarray:
    """(4, 4) matrix from the objects' first pose to the one after `share` of the motion."""
    angle = math.radians(self.turn * share)
    matrix = np.eye(4)
    matrix[:2, :2] = [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    pivot = np.array(self.pivot)
    matrix[:3, 3] = pivot - matrix[:3, :3] @ pivot + share * np.array(self.move)
    return matrix


@dataclasses.dataclass(frozen=True)
class Lamp:
  """The light the temporal check switches off and on, and moves by `move` when that is not zero."""

  light: int
  move: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclasses.dataclass(frozen=True)
class Robot:
  """The robot in a USD scene, as a MuJoCo model that can move it (`robots`).

  Attributes:
    model: the benchmark scene whose MJCF is the robot.
    usd: the name of its objects, "{}" for the number of the model's visual mesh.
    base: where the model's origin stands in the scene, not turned.
    joints: the joint positions the scene shows it in.
  """

  model: str
  usd: str
  base: tuple[float, float, float]
  joints: tuple[float, ...]


@dataclasses.dataclass(frozen=True)
class Scene:
  """A scene.toml.

  Attributes:
    files: the scene's files by format ("usd", "mjcf", "blend"), relative to its data folder. A
    "usd_batch" file is the same scene with smaller textures, used for more than one world.
    original: the format the scene was made in; `python -m benchmarks export` writes the others from
      it.
    data: the `hf://buckets/...` folder the files come from, or a folder of this checkout.
    parts: the paths in `data` the scene needs, as patterns; none: all of it.
    ev100: camera exposure. A surface of luminance 2^ev100 shows as 1.0.
    motion: what moves in the temporal check; None: not part of it.
    contact: what that check lifts off its support and puts back.
    lamp: the light it changes.
    robot: the robot of a USD scene; an MJCF scene is its own model.
  """

  name: str
  title: str
  licence: str
  source: str
  data: str
  original: str
  files: dict[str, str]
  view: View
  ev100: float
  motion: Motion | None = None
  contact: Motion | None = None
  lamp: Lamp | None = None
  robot: Robot | None = None
  parts: tuple[str, ...] = ()

  def folder(self) -> Path:
    """The local data folder: `data` itself when it is a folder of this checkout, else
    `$RAYWARP_SCENES/<name>`, downloaded when it is missing."""
    if not self.data.startswith("hf://"):
      return FOLDER.parents[1] / self.data
    path = Path(os.environ.get("RAYWARP_SCENES", Path.home() / ".cache" / "raywarp" / "scenes")) / self.name
    if not path.exists():
      only = [f"--include={part}" for part in self.parts]
      subprocess.run(["hf", "buckets", "sync", self.data, str(path), *only], check=True)
    return path

  def file(self, kind: str) -> Path:
    """The scene in format `kind`."""
    if kind not in self.files:
      raise KeyError(f"scene {self.name} has no {kind!r} file (it has {sorted(self.files)})")
    path = self.folder() / self.files[kind]
    if not path.is_file():
      raise FileNotFoundError(f"{path} is missing: run `python -m benchmarks export --scene {self.name}`")
    return path

  def views(self, worlds: int) -> list[View]:
    """One camera per world: the scene's own, then the same with the eye moved a little."""
    moves = np.random.default_rng(0).normal(0.0, EYE_JITTER, (worlds, 3))
    moves[0] = 0.0
    x, y, z = self.view.eye
    return [dataclasses.replace(self.view, eye=(x + dx, y + dy, z + dz)) for dx, dy, dz in moves.tolist()]


def names() -> list[str]:
  """Every scene folder."""
  return sorted(p.parent.name for p in FOLDER.glob("*/scene.toml"))


def load(name: str) -> Scene:
  """Scene `name`."""
  text = tomllib.loads((FOLDER / name / "scene.toml").read_text())
  camera = text.pop("camera")
  view = View(tuple(camera["eye"]), tuple(camera["target"]), camera["fovy"])
  motion, contact, lamp, robot = (text.pop(key, None) for key in ("motion", "contact", "lamp", "robot"))
  return Scene(
    name=name,
    view=view,
    motion=Motion(**motion) if motion else None,
    contact=Motion(**contact) if contact else None,
    lamp=Lamp(**lamp) if lamp else None,
    robot=Robot(**robot) if robot else None,
    **text,
  )
