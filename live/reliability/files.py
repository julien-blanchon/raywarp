"""The scene list, a scene folder that can be edited while the originals stay, and saved edits."""

from __future__ import annotations

import dataclasses
import json
import os
import urllib.parse
from collections.abc import Iterable
from pathlib import Path
from typing import cast, final

from raywarp_live.session import View

# A camera of the scene by its name, or (eye, target, fovy).
type Camera = str | tuple[list[float], list[float], float]


@final
@dataclasses.dataclass(frozen=True)
class Entry:
  """A line of the scene list: name, "core" or "full", file, view ([eye, target, fovy]; none: the file's first camera)."""

  name: str
  tier: str
  path: Path
  view: Camera | None


def view(camera: Camera) -> View | str:
  """The camera of a `raywarp_live` session."""
  if isinstance(camera, str):
    return camera
  (a, b, c), (d, e, f), fovy = camera
  return View((a, b, c), (d, e, f), fovy)


def entries(path: Path, names: Iterable[str] = (), tier: str | None = None) -> list[Entry]:
  """The scenes of list file `path` (tab separated), those called `names` or of `tier` only."""
  found: list[Entry] = []
  for line in path.read_text().splitlines():
    if line and not line.startswith("#"):
      name, kind, file, *view = line.split("\t")
      found.append(Entry(name, kind, Path(file), cast(Camera, json.loads(view[0])) if view and view[0] else None))
  names = set(names)
  if unknown := names - {entry.name for entry in found}:
    raise ValueError(f"not in the list: {sorted(unknown)}")
  return [entry for entry in found if (entry.name in names if names else tier in (None, entry.tier))]


@final
class Mirror:
  """A copy of the file system made of links, in which single files can be written.

  A scene names its other files relative to itself: they are found at the same places here.
  """

  def __init__(self, root: Path) -> None:
    """The copy in folder `root`."""
    self.root = root

  def of(self, original: Path) -> Path:
    """The place of `original` in the copy; its folders become real ones, all else links."""
    here, there = self.root, Path("/")
    here.mkdir(parents=True, exist_ok=True)
    for part in original.parts[1:-1]:
      here, there = here / part, there / part
      if here.is_symlink():
        here.unlink()
      if not here.exists():
        here.mkdir()
        if there.is_dir():
          for child in os.scandir(there):
            (here / child.name).symlink_to(child.path)
    return here / original.name

  def original(self, place: Path) -> Path:
    """The original of a file of the copy."""
    return Path("/") / place.relative_to(self.root)

  def save(self, original: Path, data: bytes | None, *, in_place: bool = False) -> None:
    """Saves `data` as an editor does: a new file takes the name (None: the file is deleted); `in_place`: over the old
    content, of a file that is no link: the original stays."""
    place = self.of(original)
    if in_place and data is not None and place.is_file() and not place.is_symlink():
      place.write_bytes(data)
      return
    if data is None:
      place.unlink(missing_ok=True)
      return
    new = place.with_name(place.name + ".saving")
    new.write_bytes(data)
    new.replace(place)

  def own(self, document: Path) -> None:
    """Copies the files a glTF document names: a reader refuses links that lead out of its folder."""
    parts = json.loads(document.read_text())
    for part in [*parts.get("images", []), *parts.get("buffers", [])]:
      uri = str(part.get("uri", "data:"))
      if not uri.startswith("data:"):
        path = document.parent / urllib.parse.unquote(uri)
        self.save(path, path.read_bytes())


@final
@dataclasses.dataclass(frozen=True)
class Edit:
  """One edit: the files it changes, as they are after it.

  Attributes:
    kind: "move an object", ...
    what: the prim or element it changes.
    files: original path -> the file with the new content (None: no such file).
    look: a new camera instead of a file ("--camera" of raywarp-live).
    before: files the scene has before the edit and does not come with.
    wrong: a file that cannot be read: an error is the right answer.
    quiet: it may show nothing.
    in_place: written over the old content, as some programs do.
  """

  kind: str
  what: str
  files: dict[str, str | None]
  look: Camera | None = None
  before: dict[str, str | None] = dataclasses.field(default_factory=dict)
  wrong: bool = False
  in_place: bool = False
  quiet: bool = False


@final
@dataclasses.dataclass
class Plan:
  """What is done to a scene: its root file, camera and edits (several of one kind: one of them must show)."""

  root: str
  camera: Camera
  edits: list[Edit]

  def save(self, path: Path) -> None:
    """Writes the plan as JSON."""
    path.write_text(json.dumps(dataclasses.asdict(self), indent=1))

  @staticmethod
  def load(path: Path) -> Plan:
    """The plan of `save`."""
    data = json.loads(path.read_text())
    return Plan(data["root"], data["camera"], [Edit(**edit) for edit in data["edits"]])
