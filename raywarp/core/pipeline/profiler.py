"""Where a frame's time and a renderer's memory go (`Renderer.profile`).

`Renderer.eager_frame` announces each stage it enters: `stage("trace")`. A normal render ignores
the call (`no_stage`); a profiled one passes a `StageTimer`, which marks the time on the GPU's
queue. The same frame code runs in both cases.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import time
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Literal, final

import warp as wp

from raywarp import _warp_private
from raywarp.core.pipeline.feature_costs import FeatureCosts
from raywarp.core.pipeline.textures.mip_texture import MipTexture2D

if TYPE_CHECKING:
  from raywarp.core.pipeline.renderer import Renderer

# The stages of `Renderer.eager_frame`, in order.
type Stage = Literal[
  "prepare", "scene", "cameras", "history", "accel", "bakes", "trace", "display", "geometry", "sensor", "checks"
]


def no_stage(stage: Stage) -> None:
  """The stage announcement of a frame that is not profiled: nothing."""


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class StageTime:
  """The mean time of one stage per frame [ms].

  Attributes:
    device: on the device (on the CPU: the same as `host`).
    host: in Python, launching the stage's kernels.
  """

  device: float
  host: float


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class Profile:
  """A renderer's stage times and memory (`str()` is a table).

  Attributes:
    device: the Warp device.
    traversal: "optix" or "software".
    nworld: worlds per frame.
    resolutions: (width, height) of each camera.
    stages: the time of every stage that ran, in order.
    memory: device bytes by owner; every buffer is counted once.
    features: what each feature costs (None: not asked for).
  """

  device: str
  traversal: str
  nworld: int
  resolutions: tuple[tuple[int, int], ...]
  stages: Mapping[str, StageTime]
  memory: Mapping[str, int]
  features: FeatureCosts | None = None

  @property
  def frame_ms(self) -> float:
    """The device time of a frame [ms]."""
    return sum(t.device for t in self.stages.values())

  def write_json(self, path: Path) -> None:
    """Writes every value to `path`."""
    path.write_text(json.dumps(dataclasses.asdict(self) | {"frame_ms": self.frame_ms}, indent=2), encoding="utf-8")

  def __str__(self) -> str:
    """The stages and owners as a table."""
    cameras = ", ".join(f"{w}x{h}" for w, h in self.resolutions)
    lines = [f"{self.nworld} worlds, cameras {cameras}, {self.traversal} on {self.device}", ""]
    lines.append(f"{'stage':<24}{'device ms':>10}{'host ms':>10}")
    lines += [f"{name:<24}{t.device:>10.3f}{t.host:>10.3f}" for name, t in self.stages.items()]
    lines.append(f"{'frame':<24}{self.frame_ms:>10.3f}{sum(t.host for t in self.stages.values()):>10.3f}")
    lines += ["", f"{'memory':<24}{'MiB':>10}"]
    lines += [f"{owner:<24}{size / 2**20:>10.1f}" for owner, size in self.memory.items()]
    lines.append(f"{'total':<24}{sum(self.memory.values()) / 2**20:>10.1f}")
    if self.features is not None:
      lines += ["", str(self.features)]
    return "\n".join(lines)


@final
class StageTimer:
  """Times stages: each lasts until the next one is announced."""

  def __init__(self, device: wp.Device) -> None:
    """A timer of work on `device`."""
    self._device = device
    self._entered: list[tuple[Stage | None, float]] = []  # each stage (None: a frame ended), host time [s]
    self._events: list[wp.Event] = []  # on CUDA, the device's time at each of them

  def __call__(self, stage: Stage | None) -> None:
    """Enters `stage` (None: the frame ended)."""
    if self._device.is_cuda:
      event = wp.Event(self._device, enable_timing=True)
      wp.get_stream(self._device).record_event(event)
      self._events.append(event)
    self._entered.append((stage, time.perf_counter()))

  def times(self, frames: int) -> dict[str, StageTime]:
    """The mean time of every stage over `frames` frames (waits for the device)."""
    host = [(b - a) * 1e3 for (_, a), (_, b) in itertools.pairwise(self._entered)]
    device = host
    if self._device.is_cuda:
      wp.synchronize_device(self._device)
      device = [wp.get_event_elapsed_time(a, b, synchronize=False) for a, b in itertools.pairwise(self._events)]
    times: dict[str, StageTime] = {}
    for (stage, _), device_ms, host_ms in zip(self._entered, device, host, strict=False):  # the last mark ends a frame
      if stage is not None:
        sofar = times.get(stage, StageTime(device=0.0, host=0.0))
        times[stage] = StageTime(device=sofar.device + device_ms / frames, host=sofar.host + host_ms / frames)
    return times


def memory[S](renderer: Renderer[S]) -> dict[str, int]:
  """The device bytes of `renderer` and its scene by owner; a buffer several owners reach counts for
  the first one."""
  r, scene, tables, display = renderer, renderer.scene, renderer._tables, renderer._display
  owners: dict[str, tuple[object, ...]] = {
    "outputs": (r._buffers, r._upscale.buffers if r._upscale is not None else None),
    "textures": (scene.textures, scene.texture_array, scene.environment, scene.ies, tables.dfg, display.lut),
    "light grid and GI": (r._baked, tables.no_gi),
    "temporal history": (r._history, display.taa, r._upscale),
    "image processing": (display.imaging, display.proxies, display.ambient, display.sensor, r._decals),
    "geometry": (scene.meshes, scene.mesh_instances, scene.deformables, scene.material_uv),
    "acceleration and queues": (r._software, r._backend),
    "per-world tables": (scene.tables, r._per_world, tables),
    "other": (vars(r), vars(scene)),
  }
  seen: set[int] = {id(r), id(scene)}
  spans: list[tuple[int, int]] = []
  sizes: dict[str, int] = {}
  for owner, roots in owners.items():
    before, textures = _covered(spans), 0
    for leaf in _device_objects(roots, r.device, seen):
      if isinstance(leaf, wp.Texture):
        textures += texture_bytes(leaf)
      elif leaf.ptr is not None:
        spans.append((leaf.ptr, leaf.ptr + leaf.capacity))
    sizes[owner] = _covered(spans) - before + textures
  return sizes


def _device_objects(roots: Iterable[object], device: wp.Device, seen: set[int]) -> Iterator[wp.array | wp.Texture]:
  """The arrays and textures on `device` reachable from `roots` through raywarp's objects,
  containers and Warp structs, except the objects in `seen` (which it extends)."""
  stack = list(roots)
  while stack:
    obj = stack.pop()
    if id(obj) in seen:
      continue
    seen.add(id(obj))
    if isinstance(obj, (wp.array, wp.Texture)):
      if obj.device == device:
        yield obj
    elif isinstance(obj, Mapping):
      stack += obj.values()
    elif isinstance(obj, (list, tuple, set, frozenset)):
      stack += obj
    elif isinstance(obj, wp.Mesh):
      stack += [obj.points, obj.indices]
    elif wp.types.is_struct(obj):
      stack += [getattr(obj, name) for name in _warp_private.struct_vars(obj)]
    elif dataclasses.is_dataclass(obj):
      stack += [getattr(obj, f.name) for f in dataclasses.fields(obj)]
    elif type(obj).__module__.startswith("raywarp."):
      stack += vars(obj).values()


def _covered(spans: list[tuple[int, int]]) -> int:
  """The bytes of the address ranges `spans`, overlaps counted once (arrays share buffers)."""
  total, reached = 0, 0
  for start, end in sorted(spans):
    total += max(0, end - max(start, reached))
    reached = max(reached, end)
  return total


def texture_bytes(texture: wp.Texture) -> int:
  """The device bytes of `texture` with its mip levels."""
  if isinstance(texture, MipTexture2D):
    return texture.device_bytes
  texel = texture.num_channels * wp.types.type_size_in_bytes(texture.dtype)
  return sum(
    max(texture.width >> level, 1) * max(texture.height >> level, 1) * max(texture.depth >> level, 1) * texel
    for level in range(texture.num_mip_levels)
  )
