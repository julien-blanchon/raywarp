"""`Session`: one scene file kept open, rendered again after every edit."""

from __future__ import annotations

import dataclasses
import time
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Self, final

import numpy as np
import raywarp as rw
import warp as wp
from PIL import Image
from raywarp.viewer.watch import WATCH

from raywarp_live import sources

type Vec3 = tuple[float, float, float]


@final
@dataclasses.dataclass(frozen=True)
class View:
  """A camera of your own: it looks from `eye` to `target`, Z up; `fovy` in degrees, vertical."""

  eye: Vec3
  target: Vec3
  fovy: float = 45.0

  def pose(self) -> np.ndarray:
    """Position and rotation (x, y, z, w) of a camera looking along -Z."""
    back = np.subtract(self.eye, self.target)
    back = back / np.linalg.norm(back)
    side = np.cross((0.0, 1.0, 0.0) if abs(back[2]) > 0.9999 else (0.0, 0.0, 1.0), back)
    side = side / np.linalg.norm(side)
    axes = wp.mat33f(*np.stack([side, np.cross(back, side), back], axis=1).ravel().tolist())
    q = wp.quat_from_matrix(axes)  # pyrefly: ignore[no-matching-overload]  # the stub's own mat33f
    return np.array([*self.eye, *q], np.float32)


@final
@dataclasses.dataclass(frozen=True)
class Look:
  """What is rendered of the scene.

  Attributes:
    camera: a `View`, or the name of a camera of the scene (None: its first one).
    size: (width, height).
    settings: raywarp's settings that differ from the defaults ("group.field": value).
  """

  camera: View | str | None = None
  size: tuple[int, int] = (512, 512)
  settings: Mapping[str, object] = dataclasses.field(default_factory=dict)


@final
@dataclasses.dataclass(frozen=True)
class Answer:
  """What a render did.

  Attributes:
    way: "unchanged" (the last image), "look" (another camera, size or settings), "moved" (new
      places only), "textures" (these only) or "reload" (the whole file read again).
    why: the reason for a reload, else "".
    seconds: "scene" (of which "read", "build", "upload"), "image" and "total".
    compiled: the programs of raywarp compiled for it.
    warnings: what raywarp warned about.
  """

  way: str
  why: str
  seconds: dict[str, float]
  compiled: list[str]
  warnings: list[str]


@final
class Session:
  """A scene file kept open. Its image is always the one a new process renders of the files.

  with Session("scene.usda") as session:
    session.render("before.png")
    ...  # edit scene.usda
    print(session.render("after.png"))

  Attributes:
    image: (height, width, 3) uint8, the last image.
  """

  def __init__(self, path: str | Path, look: Look | None = None, *, device: str | None = None) -> None:
    """Nothing is read before the first `render`."""
    WATCH.install()
    self.path = Path(path).expanduser().resolve()
    self.look = Look() if look is None else look
    self.source = sources.source(self.path, wp.get_device(device))
    self.loaded: sources.Loaded | None = None
    self.image: np.ndarray | None = None

  def __enter__(self) -> Self:
    """The session."""
    return self

  def __exit__(self, *_: object) -> None:
    """Frees the scene."""
    self.loaded = self.image = None
    self.source = sources.source(self.path, self.source.device)

  def files(self) -> dict[str, sources.Stamp]:
    """The scene's files as they are now."""
    return sources.stamps([str(self.path)] if self.loaded is None else self.loaded.files)

  def render(self, out: str | Path | None = None, look: Look | None = None) -> Answer:
    """Renders the files as they are now, with `look` from now on (None: as before); writes the
    image to `out`. When it raises, the session keeps its last good scene, look and image."""
    start = time.perf_counter()
    look = self.look if look is None else look
    compiles = WATCH.total()
    self.source.clock.start()
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      loaded, way, why = self._scene()
      ready = time.perf_counter()
      if way == "unchanged" and (look != self.look or self.image is None):
        way = "look"
      image = self.image if way == "unchanged" else _render(loaded, look)
    assert image is not None
    if out is not None:
      Image.fromarray(image).save(out, compress_level=1)
    self.loaded, self.look, self.image = loaded, look, image
    end = time.perf_counter()
    seconds = {"scene": ready - start, **self.source.clock.seconds, "image": end - ready, "total": end - start}
    compiled = [event.name for event in WATCH.since(compiles) if event.kind != "other"]
    return Answer(way, why, {k: round(v, 4) for k, v in seconds.items()}, compiled, [str(w.message) for w in caught])

  def _scene(self) -> tuple[sources.Loaded, str, str]:
    """The scene of the files as they are now, the way it was made and the reason for a reload."""
    why = "first render"
    if self.loaded is not None:
      try:
        loaded = self.source.update(self.loaded)
      except sources.Reload as reason:
        why = str(reason)
      else:
        return loaded, loaded.way, ""
    return self.source.load(), "reload", why  # not above: the exception holds the old stage open


def _render(loaded: sources.Loaded, look: Look) -> np.ndarray:
  """The first image of a new renderer: as in a new process, nothing of an earlier frame is in it."""
  if not isinstance(look.camera, View) and not loaded.gpu.cameras:
    raise ValueError("the scene has no camera: give a View")
  camera = rw.CameraSpec(fovy=look.camera.fovy) if isinstance(look.camera, View) else (look.camera or 0)
  settings = rw.RenderSettings().replace(look.settings)
  with rw.Renderer(loaded.gpu, nworld=1, cameras=camera, resolution=look.size, settings=settings) as renderer:
    if isinstance(look.camera, View):
      renderer.camera_pose.assign(look.camera.pose()[None, None])
    rgb = renderer.render(loaded.sim).rgb
    if rgb is None:
      raise ValueError("the settings turn the rgb output off")
    return rgb.numpy()[0, 0, ..., :3].copy()
