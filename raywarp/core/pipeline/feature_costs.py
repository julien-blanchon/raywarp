"""What each costly feature of a scene costs (`Renderer.profile(features=True)`).

A second renderer of the same scene, state and settings renders with one feature turned off at a
time (`SWITCHES`), so the caller's renderer keeps its settings, history, baked light and images.
What is timed is `render` itself, as the caller's loop runs it. The savings overlap (without
shadows, shading fewer lights saves less), so they do not add up.
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Final, Literal, final

import numpy as np
import warp as wp

from raywarp._base.types import CameraSlot
from raywarp.core.kernels.abi.features import small_form
from raywarp.core.outputs import first_image

if TYPE_CHECKING:
  from raywarp.core.pipeline.renderer import Renderer

type Feature = Literal[
  "glass",
  "glass layers",
  "reflections",
  "shadows",
  "shadow casters",
  "glass shadows",
  "shadow samples",
  "shadow filter",
  "exact lights",
  "area lights",
  "emissive lights",
  "contact occlusion",
  "material layers",
  "texture anisotropy",
  "bloom",
  "temporal filter",
  "full resolution",
  "indirect light",
]

# Frames after a change before its image is read and frames are timed: the temporal filter settles.
_SETTLE: Final = 16
# Timed intervals (the shortest counts), and how long each lasts at least [ms].
_INTERVALS: Final = 5
_INTERVAL_MS: Final = 100.0
# A pixel looks different when one of its channels differs by more than this (0 to 1).
_VISIBLE: Final = 8 / 255


@final
@dataclasses.dataclass(frozen=True)
class Switch:
  """How to turn one feature off.

  Attributes:
    feature: its name.
    changes: the settings that turn it off, for `Renderer.update_settings`.
    runs: whether a renderer runs it (what the scene does not use costs nothing).
  """

  feature: Feature
  changes: Mapping[str, object]
  runs: Callable[[Renderer], bool]


def _exceeds(r: Renderer, cap: int, few: int) -> bool:
  """Whether a light cap of `few` leaves lights out that the cap `cap` (0: none) does not."""
  f = r.features
  return (cap or f.nlight) > few and not small_form(f.light_forms)


def _occludes(r: Renderer) -> bool:
  """Whether the contact occlusion of `r` has moving objects to work on."""
  return r._display.proxies is not None and r._display.proxies.count > 0


def _can_upscale(r: Renderer) -> bool:
  """Whether `r` traces its full resolution and could trace less."""
  if not r.settings.taa_enabled() or r.settings.upscales() or r._decals.active:
    return False
  try:
    r.settings.replace({"aa.scale": 0.67}).check(r.per_world_fields)
  except ValueError:  # an output needs the full resolution
    return False
  return True


# The changes that bake the indirect light again come last.
SWITCHES: Final = (
  Switch("reflections", {"reflections.enabled": False}, lambda r: r.features.glossy != 0),
  Switch("shadows", {"shadows.enabled": False}, lambda r: r.features.shadows),
  Switch("shadow casters", {"shadows.max_casters": 2}, lambda r: r.features.shadows and _exceeds(r, r.features.budget, 2)),
  Switch("glass shadows", {"shadows.translucent": "off"}, lambda r: r.features.translucent_shadows),
  Switch("shadow samples", {"shadows.samples": 1}, lambda r: r.features.shadow_samples > 1),
  Switch("shadow filter", {"shadows.filter": "off"}, lambda r: r.features.shadows and r.settings.soft_shadow_filter()),
  Switch("exact lights", {"lighting.max_exact": 4}, lambda r: _exceeds(r, r.features.light_cap, 4)),
  Switch("area lights", {"lighting.area_lights": "point"}, lambda r: r.features.area_lights),
  Switch(
    "emissive lights",
    {"lighting.emissive_lights": False},
    lambda r: r.features.nlight > 0 and r.scene.capabilities.light_panels and r.settings.lighting.emissive_lights,
  ),
  Switch("contact occlusion", {"lighting.contact_ao": 0.0}, _occludes),
  Switch("material layers", {"openpbr.layers": False}, lambda r: r.features.layered),
  Switch("texture anisotropy", {"surfaces.anisotropy": 1}, lambda r: r.features.anisotropy > 1),
  Switch(
    "bloom",
    {"post.bloom_strength": 0.0, "post.bloom_threshold": 1.6, "post.bloom_knee": 0.2},  # the defaults: refused without it
    lambda r: r.settings.outputs.has_color and r.settings.post.bloom_strength > 0.0,
  ),
  Switch("temporal filter", {"aa.mode": "none", "aa.scale": 1.0}, lambda r: r.settings.taa_enabled()),
  Switch("full resolution", {"aa.scale": 0.67}, _can_upscale),
  Switch("glass layers", {"transparency.max_layers": 1}, lambda r: r.features.transparency),
  Switch("glass", {"transparency.enabled": False}, lambda r: r.features.transparency),
  Switch("indirect light", {"gi.enabled": False}, lambda r: r.features.gi),
)


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class FeatureCost:
  """One feature of `FeatureCosts`.

  Attributes:
    feature: its name.
    changes: the settings that turn it off: `r.update_settings(cost.changes)`.
    saved_ms: how much shorter a frame is without it [ms] (below 0: longer).
    share: `saved_ms` as a share of the frame.
    pixels_changed: the share of pixels that look different without it, over the first
      `first_image.MAX_WORLDS` worlds (None without an rgb output).
    mean_change: how much a channel changes on average, as a share of full scale (None as above).
  """

  feature: Feature
  changes: Mapping[str, object]
  saved_ms: float
  share: float
  pixels_changed: float | None
  mean_change: float | None


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class FeatureCosts:
  """What each feature that runs costs, the largest saving first (`str()` is a table).

  Attributes:
    frame_ms: a frame with the renderer's settings [ms].
    repeat_ms: the same frame timed again at the end: savings below the difference mean nothing.
    lights: the lights of the scene.
    lights_per_cell: how many of them a cell of the light grid lists on average (None: no grid).
    rows: the features.
  """

  frame_ms: float
  repeat_ms: float
  lights: int
  lights_per_cell: float | None
  rows: tuple[FeatureCost, ...]

  def __str__(self) -> str:
    """The features as a table."""
    per_cell = "" if self.lights_per_cell is None else f", {self.lights_per_cell:.1f} per grid cell"
    settings = [", ".join(f"{name}={value!r}" for name, value in row.changes.items()) for row in self.rows]
    width = max(map(len, ("setting", *settings))) + 2
    lines = [f"frame {self.frame_ms:.3f} ms, again {self.repeat_ms:.3f} ms; {self.lights} lights{per_cell}", ""]
    lines.append(f"{'feature':<20}{'setting':<{width}}{'saves ms':>9}{'share':>8}{'pixels changed':>16}{'mean change':>13}")
    for row, setting in zip(self.rows, settings, strict=True):
      image = (row.pixels_changed, row.mean_change)
      changed, mean = ("" if value is None else f"{value:.1%}" for value in image)
      lines.append(f"{row.feature:<20}{setting:<{width}}{row.saved_ms:>9.3f}{row.share:>8.1%}{changed:>16}{mean:>13}")
    return "\n".join(lines)


def measure[S](renderer: Renderer[S], sim: S | None) -> FeatureCosts:
  """Times `renderer`'s frame of `sim` without each of its features (`renderer` renders nothing).

  Raises:
    MemoryError: when the device has no room for the second renderer.
  """
  try:
    return _measure(renderer, sim)
  except RuntimeError as error:
    if "Failed to allocate" not in str(error):  # Warp has no exception of its own for it
      raise
    raise MemoryError(
      f"profile(features=True) needs a second renderer of the same size, and {renderer.device} has no memory left for "
      "it: measure with fewer worlds or smaller images"
    ) from error


def _measure[S](renderer: Renderer[S], sim: S | None) -> FeatureCosts:
  """`measure`, with Warp's own error when memory runs out."""
  with _twin(renderer) as r:
    settings = r.settings
    base = _pixels(r, sim)
    frames = math.ceil(_INTERVAL_MS / _frame_ms(r, sim, frames=3))
    frame_ms = _frame_ms(r, sim, frames=frames)
    grid = r._baked.grid
    rows = []
    for switch in [s for s in SWITCHES if s.runs(r)]:
      without = settings.replace(switch.changes)
      r.update_settings(settings.diff(without))
      pixels_changed, mean_change = _difference(base, _pixels(r, sim))
      saved = frame_ms - _frame_ms(r, sim, frames=frames)
      rows.append(
        FeatureCost(
          feature=switch.feature,
          changes=settings.diff(without),
          saved_ms=saved,
          share=saved / frame_ms,
          pixels_changed=pixels_changed,
          mean_change=mean_change,
        )
      )
      r.update_settings(without.diff(settings))
    _pixels(r, sim)
    return FeatureCosts(
      frame_ms=frame_ms,
      repeat_ms=_frame_ms(r, sim, frames=frames),
      lights=r.scene.nlight,
      lights_per_cell=grid.lights.size / math.prod(grid.dims) if grid is not None else None,
      rows=tuple(sorted(rows, key=lambda row: -row.saved_ms)),
    )


def _twin[S](r: Renderer[S]) -> Renderer[S]:
  """A new renderer that draws what `r` draws: its arguments and what the caller changed since."""
  twin = type(r)(
    r.scene,
    nworld=r.nworld,
    cameras=r.cameras,
    resolution=(r.width, r.height),
    settings=r.settings,
    per_world=r._per_world_decl,
  )
  twin._first_image_checked = True  # `r` gives that warning
  mine, its = r._per_world, twin._per_world
  copied = [(its.overrides[name], table) for name, table in mine.overrides.items()]
  copied.append((twin._rig.free_pose, r._rig.free_pose))
  if mine.visible is not None and its.visible is not None:
    copied.append((its.visible, mine.visible))
  if mine.poses is not None and its.poses is not None:
    copied += [(its.poses.pos, mine.poses.pos), (its.poses.rot, mine.poses.rot)]
  if r._rig.rays is not None:
    if r._rig.ray_world_stride:
      twin.enable_batched_camera_rays()
    if twin._rig.rays is not None:
      copied += zip(twin._rig.rays, r._rig.rays, strict=True)
  for to, source in copied:
    wp.copy(to, source)
  for camera, (znear, zfar) in enumerate(r.clips):
    twin.set_clip(znear=znear, zfar=zfar, camera=CameraSlot(camera))
  twin.set_decals(r._decals.table)
  twin._display.lut = r._display.lut  # only read by a frame; `set_lut` may have changed it
  twin._configure()
  return twin


def _pixels[S](r: Renderer[S], sim: S | None) -> list[first_image.Pixels]:
  """Each camera's settled image, from a restart: every setting's frames see the same samples."""
  r.reset_worlds()
  for _ in range(_SETTLE):
    r.render(sim)
  views = [r.outputs.rgb] if r.outputs.rgb is not None else [view.rgb for view in r.outputs.cameras]
  return [pixels for rgb in views if rgb is not None for pixels in first_image.camera_pixels(rgb, r.nworld)]


def _difference(base: list[first_image.Pixels], pixels: list[first_image.Pixels]) -> tuple[float | None, float | None]:
  """The share of pixels that look different and the mean change of a channel (None: no image)."""
  if not base:
    return None, None
  change = np.concatenate([np.abs(a - b).reshape(-1, 3) for a, b in zip(base, pixels, strict=True)])
  return float((change.max(axis=-1) > _VISIBLE).mean()), float(change.mean())


def _frame_ms[S](r: Renderer[S], sim: S | None, *, frames: int) -> float:
  """The time of one `render(sim)` [ms]: the best of a few intervals of `frames` frames (other work
  on the machine only makes one longer)."""
  intervals = []
  for _ in range(_INTERVALS):
    wp.synchronize_device(r.device)
    start = time.perf_counter()
    for _ in range(frames):
      r.render(sim)
    wp.synchronize_device(r.device)
    intervals.append((time.perf_counter() - start) * 1e3 / frames)
  return min(intervals)
