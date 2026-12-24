"""Light and shadow linking (USD `collection:lightLink` / `shadowLink`): which instances a light
illuminates, and which cast its shadows, as 64-bit masks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np
import warp as wp

if TYPE_CHECKING:
  from collections.abc import Iterable

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Every bit set: linked to everything.
DEFAULT_LINK_MASK: Final = int(0xFFFFFFFFFFFFFFFF)


def leaving_out(lights: Iterable[int] | None, instances: Iterable[int] | None) -> list[int]:
  """The lights whose mask (`lights`) shares no bit with one of the `instances` masks (None: all
  linked to everything)."""
  if lights is None or instances is None:
    return []
  a, b = np.asarray(lights, np.uint64), np.unique(np.asarray(instances, np.uint64))
  return np.flatnonzero((a[:, None] & b[None] == 0).any(axis=1)).tolist()


@wp.struct
class LightLinks:
  """A light reaches an instance when their masks share a bit (`active` 0: every light reaches every
  instance). Behind a one-element array (`Lights.links`): the launch parameters have a size limit.

  Fields:
    light, shadow: (nlight,) the lights' masks.
    instance_light, instance_shadow: (ninstance,) the instances' masks."""

  light: wp.array1d[wp.uint64]
  shadow: wp.array1d[wp.uint64]
  instance_light: wp.array1d[wp.uint64]
  instance_shadow: wp.array1d[wp.uint64]
  active: wp.int32


@wp.func(inline=True)
def light_linked(
  # Model:
  links: LightLinks,
  # In:
  li: int,
  instance_id: int,
) -> bool:
  """Whether light `li` illuminates `instance_id`."""
  if links.active == 0 or instance_id < 0:
    return True
  if li < 0 or li >= links.light.shape[0] or instance_id >= links.instance_light.shape[0]:
    return True
  return (links.light[li] & links.instance_light[instance_id]) != wp.uint64(0)


@wp.func(inline=True)
def shadow_linked(
  # Model:
  links: LightLinks,
  # In:
  li: int,
  occluder_id: int,
) -> bool:
  """Whether `occluder_id` casts shadows for light `li`."""
  if links.active == 0 or occluder_id < 0:
    return True
  if li < 0 or li >= links.shadow.shape[0] or occluder_id >= links.instance_shadow.shape[0]:
    return True
  return (links.shadow[li] & links.instance_shadow[occluder_id]) != wp.uint64(0)
