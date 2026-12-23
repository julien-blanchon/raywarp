"""MDL modules by name, found without the MDL SDK: a shader's module, its search root and the
search paths of a stage read.

Search paths, in order: the module's own root (its directory, or the root of the package its
absolute imports name), the directories of the stage layers that author MDL shaders,
`MDL_USER_PATH` / `MDL_SYSTEM_PATH`, Omniverse's own library shipped in `library/` (OmniPBR,
OmniGlass, OmniSurface and its presets, SimPBR, OmniHair, OmniUe4: a stage's own copy wins), and
the bundled SDK's modules (`::nvidia::core_definitions`).
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, final

from raywarp import _native as native
from raywarp.formats.usd.options import MDL_LIBRARY, MDL_PATH_VARIABLES
from raywarp.scene.images import files

if TYPE_CHECKING:
  from raywarp.formats.usd.util import UsdValue
  from raywarp.scene.images.colorspace import ColorSpace
  from raywarp.scene.images.decode import UdimSet

# Omniverse's own MDL library shipped with raywarp (Omniverse Core Materials 2.1.4, BSD-3;
# library/NOTICE.md), and its search roots.
LIBRARY: Final = MDL_LIBRARY
LIBRARY_ROOTS: Final = (str(LIBRARY), *(str(LIBRARY / d) for d in ("Base", "Ue4", "mdl")))
# The MDL modules shipped with the bundled SDK (`::nvidia::core_definitions`).
SDK_ROOT: Final = str(native.DIR / "mdl" / "mdl")
# Top-level packages found on the SDK's own paths (standard modules, the bundled nvidia::).
_SDK_PACKAGES: Final = frozenset({"df", "state", "math", "tex", "anno", "base", "debug", "limits", "scene", "std", "nvidia"})
_IMPORT: Final = re.compile(r"\b(?:import|using)\s+::(\w+)::")
_PARENT_IMPORT: Final = re.compile(r"\b(?:import|using)\s+((?:\.\.::)+)")
# A resource climbing out of the module's directory (`texture_2d("../textures/x.png")`).
_PARENT_RESOURCE: Final = re.compile(
  r'\b(?:texture_2d|texture_3d|texture_cube|light_profile|bsdf_measurement)\s*\(\s*"(?:\./)?((?:\.\./)+)'
)
# The most directories a module's imports / resources may climb to find its root; the largest
# module file read (the SDK parses what it loads: a bound on what a stage makes it read).
_MAX_CLIMB: Final = 4
MAX_MODULE_BYTES: Final = 32 << 20
# Threads stat-ing a module's candidate files (`Modules.candidates`: one network round trip each).
_STAT_THREADS: Final = 32
_MODULE_PART: Final = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
# A resource a module body names (`texture_2d("./textures/x.png", ...)`).
_RESOURCE: Final = re.compile(r'\b(?:texture_2d|texture_3d|texture_cube|light_profile|bsdf_measurement)\s*\(\s*"([^"]+)"')


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ModuleRef:
  """A module to load: its MDL name, the search root it needs ('' when it is searched on the
  read's paths) and its file ('' when only its name is known)."""

  name: str
  root: str
  file: str


def module_of(file: str) -> ModuleRef:
  """The module of file `file`, named under the root its imports need: the root of the package
  its absolute imports name when the file sits in it (vMaterials, `::nvidia::sdk_examples`), the
  ancestor its `..::` imports or `../` resources climb to (the OmniSurface presets'
  `..::Templates`), else its own directory (`::<stem>`)."""
  path = Path(file)
  text = _source(file)
  packages = set(_IMPORT.findall(text)) - (_SDK_PACKAGES - {"nvidia"})
  for ancestor in path.parents:
    if ancestor.name in packages:
      ref = _under(path, ancestor.parent)
      if ref is not None:
        return ref
  up = max((m.count("..") for m in (*_PARENT_IMPORT.findall(text), *_PARENT_RESOURCE.findall(text))), default=0)
  if 0 < up <= _MAX_CLIMB and up < len(path.parents):
    ref = _under(path, path.parents[up])
    if ref is not None:
      return ref
  return ModuleRef(name=f"::{path.stem}", root=str(path.parent), file=file)


def _under(path: Path, root: Path) -> ModuleRef | None:
  """The module of `path` under search root `root` (None: a path segment is not a valid MDL 1.6+
  package/module segment, e.g. contains parentheses, commas, or leading dots)."""
  rel = path.relative_to(root).with_suffix("")
  if not rel.parts or not all(_MODULE_PART.fullmatch(p) for p in rel.parts):
    return None
  return ModuleRef(name="::" + "::".join(rel.parts), root=str(root), file=str(path))


def module_named(authored: str) -> ModuleRef | None:
  """The module of an unresolved authored path searched on the MDL paths (`OmniPBR.mdl`,
  `nvidia/core_definitions.mdl`; None for paths that cannot name one)."""
  if not authored or "://" in authored:
    return None
  rel = Path(authored.removeprefix("./")).with_suffix("")
  if not rel.parts or not all(_MODULE_PART.fullmatch(p) for p in rel.parts):
    return None
  return ModuleRef(name="::" + "::".join(rel.parts), root="", file="")


def resources(file: str) -> set[str]:
  """The files the relative resource literals of module `file` name next to it (a module that
  loads with missing resources depends on them)."""
  here = Path(file).parent
  return {os.path.normpath(here / r.removeprefix("./")) for r in _RESOURCE.findall(_source(file)) if not r.startswith("/")}


def _source(file: str) -> str:
  """The text of module file `file`, at most `MAX_MODULE_BYTES` ('' when it cannot be read)."""
  try:
    return files.read(file, MAX_MODULE_BYTES).decode(errors="replace")
  except OSError:
    return ""


def env_paths() -> tuple[str, ...]:
  """The directories of MDL_USER_PATH and MDL_SYSTEM_PATH."""
  return tuple(d for var in MDL_PATH_VARIABLES for d in os.environ.get(var, "").split(os.pathsep) if d)


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Input:
  """An argument of a module's material, as authored: name, value, its color space (asset inputs)
  and its tiles (a UDIM set)."""

  name: str
  value: UsdValue
  space: ColorSpace | None
  tiles: UdimSet | None = None


@final
class Modules:
  """The modules of one stage read: the stage's search roots, the modules named and the stats of
  their files."""

  def __init__(self) -> None:
    """No root, no module."""
    self.roots: list[str] = []  # stage layer directories, in discovery order
    self.refs: dict[str, ModuleRef | None] = {}  # `module_ref` by source
    self._ids: dict[str, tuple[int, int] | None] = {}  # `file_ids` by path

  def module_ref(self, resolved: str, authored: str) -> ModuleRef | None:
    """The module of a shader's source (`module_of` its resolved file, else `module_named` its
    authored path), once per read (a module file is scanned once)."""
    key = resolved or authored
    if key not in self.refs:
      self.refs[key] = module_of(resolved) if resolved else module_named(authored)
    return self.refs[key]

  def add_root(self, directory: str) -> None:
    """Adds a stage layer directory to the search roots."""
    if directory and directory not in self.roots:
      self.roots.append(directory)

  def paths(self, root: str) -> tuple[str, ...]:
    """The search paths of a module of `root`, in order."""
    return tuple(dict.fromkeys(p for p in (root, *self.roots, *env_paths(), *LIBRARY_ROOTS, SDK_ROOT) if p))

  def candidates(self, ref: ModuleRef, found: str = "") -> list[str]:
    """The files a module of `ref`'s name would be found at on its search paths, up to the one
    it was `found` at (the read depends on them: one appearing later shadows it or makes a
    failed load succeed)."""
    rel = Path(*ref.name.removeprefix("::").split("::")).with_suffix(".mdl")
    out = [str(Path(p) / rel) for p in self.paths(ref.root)]
    if not found:
      return out
    # The found file by identity (`file_id`): a `realpath` lstat-s every component of every
    # candidate, ~13 per module and 4 ms each on a network mount (NVIDIA's Residential Lobby: 19k
    # lstats, 78 s); its modules share most candidates.
    found_id, *ids = self.file_ids([found, *out])
    cut = next((i for i, c in enumerate(ids) if found_id is not None and c == found_id), len(out))
    return out[:cut]

  def file_ids(self, paths: Sequence[str]) -> list[tuple[int, int] | None]:
    """(device, inode) of the file each path names (symbolic links followed; what
    `os.path.samefile` compares), None for a missing one; stat-ed once per read, the new ones in
    parallel."""
    new = [p for p in dict.fromkeys(paths) if p not in self._ids]
    if new:
      with concurrent.futures.ThreadPoolExecutor(min(_STAT_THREADS, len(new))) as pool:
        self._ids.update(zip(new, pool.map(_file_id, new), strict=True))
    return [self._ids[p] for p in paths]


def _file_id(path: str) -> tuple[int, int] | None:
  """(device, inode) of the file `path` names (symbolic links followed), None when it does not
  exist."""
  try:
    st = os.stat(path)
  except OSError:
    return None
  return (st.st_dev, st.st_ino)
