"""How long a user waits for compilers after `raywarp warmup`, for each scene and each setting.

  raywarp warmup && python -m tools.release.compile_wait [-j 4] [--limit 20]

A case is a scene of `tests/data/scenes` with a preset, or one scene with a preset and one setting
changed; the settings and their values are read from `RenderSettings`. Each case renders a frame in
its own process and lists the OptiX modules it needed. All cases share one driver cache, empty at
the start, so each module compiles once and is timed then. A case would wait at most the sum of its
modules' times when it came first. At the end this lists the programs that were not in raywarp's
and Warp's caches: none after a warmup. It fails when there is one, or when a case fails or would
wait longer than the limit.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import enum
import hashlib
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time
import types
import typing
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Final

from raywarp.cache.paths import cache_dir

if TYPE_CHECKING:
  from _typeshed import DataclassInstance

  from raywarp.core.trace.optix.context import DeviceContext, OptixObject
  from raywarp.core.trace.optix.pipeline import ModuleRecord

SCENES: Final = Path(__file__).parents[2] / "tests" / "data" / "scenes"
# The scene whose settings are changed: textures, glass, several lights and shadows.
SETTINGS_SCENE: Final = "glass.usda"
PRESETS: Final = ("fast", "balanced")


class Row(typing.TypedDict):
  """A measured case, with one of the optional fields."""

  scene: str
  preset: str
  change: str
  modules: typing.NotRequired[dict[str, float]]  # seconds, by the hash of code and options
  refused: typing.NotRequired[str]
  failed: typing.NotRequired[str]


def values(kind: object, value: object) -> list[object]:
  """What a setting of type `kind` can be beside `value`: every value of a `bool`, `Enum` or
  `Literal`, a few of a number, the default of an optional output; none for a file name or box."""
  if isinstance(kind, typing.TypeAliasType):
    found = values(kind.__value__, value)
  elif typing.get_origin(kind) is typing.Literal:
    found = [*typing.get_args(kind)]
  elif isinstance(kind, types.UnionType) or typing.get_origin(kind) is typing.Union:
    found = [other for option in typing.get_args(kind) for other in values(option, value)]
  elif kind is bool:
    found = [False, True]
  elif isinstance(kind, type) and issubclass(kind, enum.Enum):
    found = [*kind]
  elif kind is int or kind is float:
    number = value if isinstance(value, int | float) else 1
    found = [kind(0), kind(1), kind(number / 2 or 0.05), kind(2 * number)]
  elif isinstance(value, tuple):
    found = [tuple(0.5 * v + 0.2 for v in value)]
  elif kind is types.NoneType:
    found = [None]
  elif isinstance(kind, type) and dataclasses.is_dataclass(kind) and not any(map(_required, dataclasses.fields(kind))):
    found = [kind()]
  else:
    found = []
  others = [v for v in found if v != value or type(v) is not type(value)]
  return [v for i, v in enumerate(others) if v not in others[:i]]


def _required(field: dataclasses.Field[object]) -> bool:
  return field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING


def formats(output: DataclassInstance) -> Iterator[DataclassInstance]:
  """Each other valid format of `output`."""
  kinds = typing.get_type_hints(type(output))
  fields = {field.name: getattr(output, field.name) for field in dataclasses.fields(output)}
  for choice in itertools.product(*([value, *values(kinds[name], value)] for name, value in fields.items())):
    with contextlib.suppress(ValueError):  # fields that do not fit together
      if (other := type(output)(**dict(zip(fields, choice, strict=True)))) != output:
        yield other


def changes(group: DataclassInstance, prefix: str = "") -> Iterator[tuple[str, object]]:
  """Each setting of `group` with each of its other values."""
  kinds = typing.get_type_hints(type(group))
  for field in dataclasses.fields(group):
    value = getattr(group, field.name)
    if dataclasses.is_dataclass(value) and not prefix:
      yield from changes(value, f"{field.name}.")
    elif dataclasses.is_dataclass(value):  # an output that is on
      yield from ((prefix + field.name, other) for other in formats(value))
    else:
      yield from ((prefix + field.name, other) for other in values(kinds[field.name], value))


def cases() -> list[tuple[str, str, int]]:
  """(scene, preset, index of the changed setting or -1)."""
  import raywarp as rw  # noqa: PLC0415

  scenes = sorted(path.name for path in SCENES.iterdir() if path.suffix in {".usda", ".xml"})
  flips = [
    (SETTINGS_SCENE, preset, index)
    for preset in PRESETS
    for index, _ in enumerate(changes(rw.RenderSettings().replace(rw.settings.PRESETS[preset])))
  ]
  return [*((scene, preset, -1) for scene, preset in itertools.product(scenes, PRESETS)), *flips]


def measure(scene: str, preset: str, index: int) -> Row:
  """Renders one frame of a case and times its OptiX modules (in a process of its own)."""
  import raywarp as rw  # noqa: PLC0415
  from raywarp.core.trace.optix import modules  # noqa: PLC0415
  from raywarp.viewer.camera import view_camera  # noqa: PLC0415
  from raywarp.viewer.scenes import file_entry, load  # noqa: PLC0415

  seconds: dict[str, float] = {}
  create = modules.create

  def timed(ctx: DeviceContext, code: bytes, record: ModuleRecord) -> OptixObject:
    start = time.perf_counter()
    module = create(ctx, code, record)
    seconds[hashlib.blake2b(code + repr(record).encode(), digest_size=6).hexdigest()] = time.perf_counter() - start
    return module

  modules.create = timed
  settings = rw.RenderSettings().replace(rw.settings.PRESETS[preset])
  change = "" if index < 0 else next(itertools.islice(changes(settings), index, None))
  row: Row = {"scene": scene, "preset": preset, "change": f"{change[0]}={change[1]}" if change else ""}
  loaded = load(file_entry(SCENES / scene), "cuda:0")
  try:
    settings = settings.replace(dict([change])) if change else settings
    camera = rw.CameraSpec(fovy=loaded.view[2])
    renderer = rw.Renderer(loaded.gpu, nworld=1, cameras=[camera], resolution=(256, 256), settings=settings)
    renderer.camera_pose.assign(view_camera(loaded.view).pose())
    renderer.render(loaded.sim)
  except ValueError as error:
    if not change:
      raise
    return {**row, "refused": str(error)}  # a value or a combination raywarp does not allow
  return {**row, "modules": seconds}


def run(case: tuple[str, str, int], optix: str) -> Row:
  """`measure` in a new process with the OptiX cache `optix`."""
  done = subprocess.run(
    [sys.executable, "-m", "tools.release.compile_wait", "--case", json.dumps(case)],
    env=os.environ | {"OPTIX_CACHE_PATH": optix},
    capture_output=True,
    text=True,
    check=False,
  )
  if done.returncode:
    return {"scene": case[0], "preset": case[1], "change": str(case[2]), "failed": done.stderr[-2000:]}
  return json.loads(done.stdout.splitlines()[-1])


def waits(rows: Sequence[Row]) -> list[float]:
  """The longest each case can wait for the driver: the sum of its modules' compile times. A module
  compiled in the first case that needed it, its slowest; the others read it from the cache."""
  compiled: dict[str, float] = {}
  for row in rows:
    for module, seconds in row.get("modules", {}).items():
      compiled[module] = max(seconds, compiled.get(module, 0.0))
  return [sum(compiled[module] for module in row.get("modules", {})) for row in rows]


def programs() -> set[Path]:
  """The compiled programs in raywarp's and Warp's caches."""
  import warp as wp  # noqa: PLC0415

  wp.init()
  root = cache_dir()
  assert root is not None and wp.config.kernel_cache_dir is not None, "the caches are off"
  return {*(root / "ptx").glob("*.ptx"), *Path(wp.config.kernel_cache_dir).glob("wp_*/*.cubin")}


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("-j", type=int, default=4, help="cases run at the same time")
  p.add_argument("--limit", type=float, default=20.0, help="longest wait allowed for the driver, seconds")
  p.add_argument("--case", type=json.loads, help=argparse.SUPPRESS)
  args = p.parse_args()
  if args.case:
    print(json.dumps(measure(*args.case)))
    return 0
  before = programs()
  rows: list[Row] = []
  with tempfile.TemporaryDirectory(prefix="raywarp_optix_") as optix, ThreadPoolExecutor(args.j) as pool:
    for done in as_completed([pool.submit(run, case, optix) for case in cases()]):
      rows.append(done.result())
      print(json.dumps(rows[-1]), flush=True)
  bad = 0
  for wait, row in sorted(zip(waits(rows), rows, strict=True), key=lambda pair: -pair[0]):
    late = "failed" in row or wait > args.limit
    bad += late
    print(f"{wait:6.1f} s  {row['scene']} {row['preset']} {row['change']}{'  FAILED' * ('failed' in row)}")
  compiled = sorted(path.name for path in programs() - before)
  print(f"{len(rows)} cases, {bad} failed or over {args.limit:.0f} s")
  print(f"{len(compiled)} programs compiled that a warmup should have made", *compiled, sep="\n  ")
  return bool(bad or compiled)


if __name__ == "__main__":
  sys.exit(main())
