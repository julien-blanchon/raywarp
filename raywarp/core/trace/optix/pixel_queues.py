"""What a launch of the pixel programs leaves to the launches after it: reflection rays, surfaces
seen through others, and points with their shadow rays."""

from __future__ import annotations

import dataclasses
from typing import Final, final

import warp as wp

from raywarp.core.trace.optix.device.thin_fast_rich_programs import (
  RQ_CAPACITY,
  RQ_COAT_DIR,
  RQ_COAT_OPEN,
  RQ_COAT_WEIGHT,
  RQ_COUNT,
  RQ_COUNTS,
  RQ_GLASS_PIXEL,
  RQ_LAYER_CAP,
  RQ_LAYER_DIR,
  RQ_LAYER_ORIGIN,
  RQ_LAYER_PIXEL,
  RQ_LAYER_SHARE,
  RQ_NORMALS_HEAD,
  RQ_NOTHING,
  RQ_OPEN_SPR,
  RQ_ORIGIN_CONE,
  RQ_PIX_ID,
  RQ_PTRS_LEN,
  RQ_RAY_DIR,
  RQ_SHADOW_HEAD,
  RQ_SHADOW_LIT,
  RQ_SHADOW_MARK,
  RQ_SHADOW_ORIGIN,
  RQ_SHADOW_PIXEL,
  RQ_SHADOW_RAY,
  RQ_SHADOW_RAYS,
  RQ_SHADOW_REST,
  RQ_SHADOW_SEEN,
  RQ_SHADOW_SHARE,
  RQ_SHADOW_SURFACE,
  RQ_SUM,
  RQ_SUM_CAP,
  RQ_SUM_PIXEL,
  RQ_UNSCALE,
  RQ_WT_CSPR,
  ShadowRest,
  ShadowSurface,
)


def shadow_point_bytes(rays: int, *, seen: bool, surface: bool, rest: bool, head: bool) -> int:
  """Memory of a point with `rays` shadow rays: mark, origin, three lights, 8 bytes a ray, and what
  `QueueSize` adds."""
  size = wp.types.type_size_in_bytes
  return 4 + 12 + 3 * 8 + 8 * rays * (1 + seen) + surface * size(ShadowSurface) + rest * size(ShadowRest) + head * 12


@final
@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class QueueSize:
  """What the queues have room for.

  Attributes:
    rays: reflection rays.
    pixels: pixels, and points with shadow rays.
    coated: the rays have a coat's part.
    split: the bounce program writes the indirect output.
    sums: several launches add light to a pixel.
    layers: surfaces seen through others (0: no see-through surface).
    shadow_rays: rays a point (0: no shadows).
    shadow_seen: a ray can find its lamp blocked in part.
    shadow_surface: each point has a `ShadowSurface`.
    shadow_rest: each point has a `ShadowRest`.
    shadow_head: each point has the headlight's light.
  """

  rays: int
  pixels: int
  coated: bool
  split: bool
  sums: bool
  layers: int
  shadow_rays: int
  shadow_seen: bool
  shadow_surface: bool
  shadow_rest: bool
  shadow_head: bool

  def holds(self, need: QueueSize) -> bool:
    """Whether queues of this size have room for `need`."""
    return all(getattr(self, f.name) >= getattr(need, f.name) for f in dataclasses.fields(self))

  def wastes(self, need: QueueSize) -> bool:
    """Whether queues of this size are much too large for `need`: twice the room, or an array of
    its own for nothing."""
    counts = ("rays", "pixels", "layers", "shadow_rays")
    parts = ("coated", "shadow_seen", "shadow_surface", "shadow_rest", "shadow_head")
    return any(getattr(need, n) < getattr(self, n) // 2 for n in counts) or any(
      getattr(self, n) and not getattr(need, n) for n in parts
    )


# The places of the arrays of `PixelQueues` in the table of addresses.
_PLACES: Final = {
  RQ_COUNT: "count",
  RQ_PIX_ID: "pix_id",
  RQ_UNSCALE: "unscale",
  RQ_ORIGIN_CONE: "origin_cone",
  RQ_RAY_DIR: "ray_dir",
  RQ_OPEN_SPR: "open_spr",
  RQ_WT_CSPR: "wt_cspr",
  RQ_NORMALS_HEAD: "normals_head",
  RQ_COAT_DIR: "coat_dir",
  RQ_COAT_OPEN: "coat_open",
  RQ_COAT_WEIGHT: "coat_weight",
  RQ_SUM: "pixel_sum",
  RQ_SUM_PIXEL: "sum_pixel",
  RQ_LAYER_ORIGIN: "layer_origin",
  RQ_LAYER_DIR: "layer_dir",
  RQ_LAYER_SHARE: "layer_share",
  RQ_LAYER_PIXEL: "layer_pixel",
  RQ_GLASS_PIXEL: "glass_pixel",
  RQ_SHADOW_MARK: "shadow_mark",
  RQ_SHADOW_ORIGIN: "shadow_origin",
  RQ_SHADOW_LIT: "shadow_lit",
  RQ_SHADOW_SHARE: "shadow_share",
  RQ_SHADOW_PIXEL: "shadow_pixel",
  RQ_SHADOW_SURFACE: "shadow_surface",
  RQ_SHADOW_REST: "shadow_rest",
  RQ_SHADOW_HEAD: "shadow_head",
  RQ_SHADOW_RAY: "shadow_ray",
  RQ_SHADOW_SEEN: "shadow_seen",
}


@final
class PixelQueues:
  """The arrays of the queues, and the table of their addresses that the programs read
  (`RQ_COUNT` ...).

  Reflection rays, one array per field: 52 bytes each, 16 more with a coat. `pixel_sum`: where the
  light of a pixel of several launches is summed, for the pixel in `sum_pixel`."""

  def __init__(self, size: QueueSize, device: wp.Device) -> None:
    """Queues of `size` on `device`. An array that `size` leaves out has one entry."""
    self.size = size
    rays, pixels = size.rays, size.pixels
    coats = rays if size.coated else 1
    sums = pixels if size.sums else 1
    layers = max(size.layers, 1)
    points = pixels if size.shadow_rays else 1

    def empty(n: int, dtype: type) -> wp.array:
      return wp.empty(n, dtype=dtype, device=device)

    self.count = wp.zeros(RQ_COUNTS, dtype=int, device=device)
    self.ray_count = self.count[:1]
    self.pix_id = empty(rays, wp.vec2ui)
    self.unscale = empty(rays if size.split else 1, wp.float32)
    self.origin_cone = empty(rays, wp.vec4)
    self.ray_dir = empty(rays, wp.uint32)
    self.open_spr = empty(rays, wp.vec4h)
    self.wt_cspr = empty(rays, wp.vec4h)
    self.normals_head = empty(rays, wp.vec2ui)
    self.coat_dir = empty(coats, wp.uint32)
    self.coat_open = empty(coats, wp.vec4h)
    self.coat_weight = wp.zeros(coats, dtype=wp.uint32, device=device)
    self.pixel_sum = empty(sums, wp.vec4)
    self.sum_pixel = wp.full(sums, wp.vec2ui(RQ_NOTHING, 0), dtype=wp.vec2ui, device=device)
    self.layer_origin = empty(layers, wp.vec4)
    self.layer_dir = empty(layers, wp.uint32)
    self.layer_share = empty(layers, wp.vec4h)
    self.layer_pixel = empty(layers, wp.vec2i)
    self.glass_pixel = empty(pixels if size.layers else 1, wp.vec2i)
    self.shadow_mark = empty(points, int)
    self.shadow_origin = empty(points, wp.vec3)
    self.shadow_pixel = empty(points, wp.vec2ui)
    self.shadow_lit = empty(points, wp.vec2ui)
    self.shadow_share = empty(points, wp.vec2ui)
    self.shadow_ray = empty(points * max(size.shadow_rays, 1), wp.vec2ui)
    self.shadow_seen = empty(self.shadow_ray.size, wp.vec4h) if size.shadow_seen else None
    self.shadow_surface = empty(points, ShadowSurface) if size.shadow_surface else None
    self.shadow_rest = empty(points, ShadowRest) if size.shadow_rest else None
    self.shadow_head = empty(points, wp.vec3) if size.shadow_head else None

    table = dict.fromkeys(range(RQ_PTRS_LEN), 0)
    for place, name in _PLACES.items():
      array = getattr(self, name)
      table[place] = int(array.ptr or 0) if array is not None else 0
    table |= {RQ_CAPACITY: rays, RQ_SUM_CAP: pixels, RQ_LAYER_CAP: layers, RQ_SHADOW_RAYS: size.shadow_rays}
    self.table = wp.array(list(table.values()), dtype=wp.uint64, device=device)
