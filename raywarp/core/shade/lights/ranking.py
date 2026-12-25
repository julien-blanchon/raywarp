"""Shared light-grid cell lookup and scalar-register top-K light ranking (`@wp.func(inline=True)`).

Used by the pixel programs of both tracers (`thin_fast_rich_programs.py`):
- Pre-hoists `hot_row`, `spotted`, `falloff`, and cell bounds before the cell loop,
- Early-culls inactive, back-facing, and out-of-range lights BEFORE `sqrt`/`div` and color loads,
- Keeps the strongest lights in one sorted list (`TopLights`) read at constant indices, so it
  stays in registers,
- Returns the strongest light left out (`LightList.next_light`), which the caller fades in.
"""

from __future__ import annotations

from typing import Final

import warp as wp

from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.generic import device_generic
from raywarp.core.post.grading import color as grading_color
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import ies as ies_lib
from raywarp.core.shade.lights import linking, punctual, sources
from raywarp.core.shade.lights.punctual import RichLightFields
from raywarp.core.shade.materials import brdf, material
from raywarp.core.shade.materials.material import Lobes
from raywarp.core.shade.shadows import budget as shadow_budget

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# The most lights a hit ranks and shades in full (`lighting.max_exact`, `reflections.max_exact`).
LIGHT_CAP_MAX: Final = 8
TopLightIds = wp.types.vector(length=LIGHT_CAP_MAX, dtype=int)
TopLightStrengths = wp.types.vector(length=LIGHT_CAP_MAX, dtype=float)

# The mirror lobe that ranks a shiny point's lights (`rank`), one for every surface, so that a
# reflection ray finds the rank its lamp had: half-vector slope, and specular over diffuse albedo
# (high: a dim lamp seen in the floor goes before the brighter ones beside it).
_LOBE_SLOPE: Final = 0.03
_LOBE_STRENGTH: Final = 1.0
# Lights farther than this from the mirror direction [slopes of the lobe] show no highlight.
_LOBE_END: Final = 6.0
# Below this GGX alpha a surface shows the shape of a lamp: only there do highlights count.
GLOSS_ALPHA: Final = 0.1


@wp.struct
class LightList:
  """The lights to shade at a point: entries `[start, end)` of the strongest ones (`ranked`: `top`),
  or of grid cell `cell` (-1: all the scene's).

  Fields:
    far: irradiance of the lights left out.
    next_light, next_y, weakest_y: the strongest light left out, its strength, and that of the
      weakest one kept."""

  start: int
  end: int
  cell: int
  ranked: wp.bool
  top: TopLightIds
  far: wp.vec3
  next_light: int
  next_y: float
  weakest_y: float


@wp.func(inline=True)
@device_generic
def cell_range[L: RichLightFields](
  lit: L,
  worldid: int,
  point: wp.vec3,
  normal: wp.vec3,
) -> tuple[int, int, int, wp.vec3]:
  """Inline light-grid cell lookup matching `sources.make_cell` (0 non-OptiX calls)."""
  zero = wp.vec3(0.0)
  rows = lit.grid_valid.shape[0] // 2
  if rows == 0 or lit.grid_valid[worldid % rows] == 0:
    return -1, 0, lit.nlight, zero
  q = (point - lit.grid_origin) * lit.grid_inv_cell
  if (
    q[0] < 0.0
    or q[1] < 0.0
    or q[2] < 0.0
    or q[0] >= float(lit.grid_dims[0])
    or q[1] >= float(lit.grid_dims[1])
    or q[2] >= float(lit.grid_dims[2])
  ):
    return -1, 0, lit.nlight, zero
  c = punctual.cell_of(lit.grid_origin, lit.grid_inv_cell, lit.grid_dims, point, normal)
  far = sources.far_field(lit, worldid, c, normal)
  ncell = lit.grid_dims[0] * lit.grid_dims[1] * lit.grid_dims[2]
  ndynamic = lit.grid_start[ncell + 1] - lit.grid_start[ncell]
  if ndynamic == 0:
    return -2, lit.grid_start[c], lit.grid_start[c + 1], far
  count = lit.grid_start[c + 1] - lit.grid_start[c]
  return c, 0, count + ndynamic, far


@wp.func(inline=True)
@device_generic
def cell_light[L: RichLightFields](lit: L, cell: int, j: int) -> int:
  """Light id of grid slot `j` matching `sources.make_cell`."""
  if cell == wp.static(sources.STATIC_CELL):
    return lit.grid_lights[j]
  if cell >= 0:
    start = lit.grid_start[cell]
    count = lit.grid_start[cell + 1] - start
    if j >= count:
      ncell = lit.grid_dims[0] * lit.grid_dims[1] * lit.grid_dims[2]
      return lit.grid_lights[lit.grid_start[ncell] + j - count]
    return lit.grid_lights[start + j]
  return j


@wp.func(inline=True)
def far_remainder(rest: wp.vec3, lobes: Lobes) -> wp.vec3:
  """Irradiance remainder (light-grid far field + capped-out lights) matching
  `sources.lobe_remainder`."""
  albedo = lobes.diffuse_color + wp.cw_mul(lobes.spec_albedo, lobes.energy_comp)
  if (lobes.bits & wp.static(toggles.CLASS_COAT)) != 0 and lobes.coat > 0.0:
    albedo = wp.cw_mul(albedo, material.coat_base_scale(lobes, lobes.coat_nov)) + wp.vec3(lobes.coat_albedo)
  if (lobes.bits2 & wp.static(toggles.LAYER_FUZZ)) != 0 and lobes.fuzz_weight > 0.0:
    albedo = albedo * lobes.under_fuzz + lobes.fuzz_color * (lobes.fuzz_weight * lobes.fuzz_albedo)
  return wp.cw_mul(wp.max(rest, wp.vec3(0.0)), albedo) * brdf.diffuse_lambert()


@wp.func
@device_generic
def light_reaches[L: RichLightFields](
  lit: L,
  light: punctual.Light,
  point: wp.vec3,
  normal: wp.vec3,
) -> bool:
  """Whether `light` shines on the surface at `point` when nothing blocks it."""
  if not light.active:
    return False
  profiled = (lit.bits & wp.static(toggles.CLASS_IES)) != 0 and light.ies != 0
  if (lit.bits & wp.static(toggles.CLASS_AREA)) != 0 and light.shape != wp.static(area_lights.SHAPE_NONE):
    area = area_lights.area_of(light)
    if area_lights.range_window(area, point, normal) <= 0.0 or wp.length_sq(area.radiance) == 0.0:
      return False
    return not profiled or ies_lib.factor(lit.ies, light, wp.normalize(area.center - point)) > 0.0
  spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
  l_dir, _dist, scale = punctual.eval_light(light, spotted, point, lit.falloff_floor)
  if wp.dot(normal, l_dir) <= 0.0 or wp.length_sq(scale) == 0.0:
    return False
  return not profiled or ies_lib.factor(lit.ies, light, l_dir) > 0.0


@wp.func(inline=True)
@device_generic
def hot_estimate_pair[L: RichLightFields](
  lit: L,
  hot_row: int,
  worldid: int,
  li: int,
  spotted: bool,
  falloff: float,
  point: wp.vec3,
  normal: wp.vec3,
  use_ies: bool,
) -> tuple[wp.vec3, wp.vec3]:
  """`(ranking_irradiance, remainder_irradiance)` from `LightHot` with early range/horizon culling
  and bound-folded IES coarse `(bound, azimuthal_mean)` weighting (`use_ies=False` folds IES)."""
  c = punctual._hot_quad(lit.hot, hot_row, li, 2)
  flags = punctual._bits(c[3])
  if (flags & wp.static(punctual.HOT_ACTIVE)) == 0:
    return wp.vec3(0.0), wp.vec3(0.0)
  ltype = flags & wp.static(punctual.HOT_TYPE_MASK)
  if ltype == wp.static(punctual.LIGHT_DIRECTIONAL):
    nol = wp.dot(normal, wp.vec3(-c[0], -c[1], -c[2]))
    if nol <= 0.0:
      return wp.vec3(0.0), wp.vec3(0.0)
    b = punctual._hot_quad(lit.hot, hot_row, li, 1)
    e = wp.vec3(b[0], b[1], b[2]) * nol
    return e, e
  a = punctual._hot_quad(lit.hot, hot_row, li, 0)
  d = wp.vec3(a[0], a[1], a[2]) - point
  nd = wp.dot(normal, d)
  if nd <= 0.0:
    return wp.vec3(0.0), wp.vec3(0.0)
  d2 = wp.length_sq(d)
  inv_r2 = a[3]
  if inv_r2 > 0.0 and d2 * inv_r2 >= 1.0:
    return wp.vec3(0.0), wp.vec3(0.0)
  inv_d = 1.0 / wp.sqrt(wp.max(d2, 1.0e-12))
  nol = nd * inv_d
  att = float(1.0)
  if inv_r2 >= 0.0:
    x = d2 * inv_r2
    w = wp.clamp(1.0 - x * x, 0.0, 1.0)
    att = (w * w) / wp.max(d2, falloff)
  if (flags & wp.static(punctual.HOT_CLASSIC)) != 0:
    att = punctual._classic(att, punctual.fetch(lit, worldid, li).attenuation, d2 * inv_d)
  b = punctual._hot_quad(lit.hot, hot_row, li, 1)
  cos_theta = float(0.0)
  have_cos = bool(False)
  if spotted:
    cos_theta = -wp.dot(d, wp.vec3(c[0], c[1], c[2])) * inv_d
    have_cos = True
    att = punctual._lobe(att, ltype, cos_theta)
    if (flags & wp.static(punctual.HOT_CONED)) != 0 and cos_theta <= b[3]:
      att = att * punctual.cone_factor(punctual.fetch(lit, worldid, li), cos_theta)
  e = wp.vec3(b[0], b[1], b[2]) * (att * nol)
  if use_ies:
    inst = flags >> wp.static(punctual.HOT_IES_SHIFT)
    if inst != 0 and ltype != wp.static(punctual.LIGHT_TUBE):
      if not have_cos:
        cos_theta = -wp.dot(d, wp.vec3(c[0], c[1], c[2])) * inv_d
      iw = ies_lib.coarse(lit.ies, inst, cos_theta)
      return e * iw[0], e * iw[1]
  return e, e


@wp.func(inline=True)
@device_generic
def hot_estimate[L: RichLightFields](
  lit: L,
  hot_row: int,
  worldid: int,
  li: int,
  spotted: bool,
  falloff: float,
  point: wp.vec3,
  normal: wp.vec3,
) -> wp.vec3:
  """Hot-record irradiance estimate with pre-hoisted `hot_row`/`spotted`/`falloff` (non-IES,
  zero `ies_lib` codegen)."""
  c = punctual._hot_quad(lit.hot, hot_row, li, 2)
  flags = punctual._bits(c[3])
  if (flags & wp.static(punctual.HOT_ACTIVE)) == 0:
    return wp.vec3(0.0)
  ltype = flags & wp.static(punctual.HOT_TYPE_MASK)
  if ltype == wp.static(punctual.LIGHT_DIRECTIONAL):
    nol = wp.dot(normal, wp.vec3(-c[0], -c[1], -c[2]))
    if nol <= 0.0:
      return wp.vec3(0.0)
    b = punctual._hot_quad(lit.hot, hot_row, li, 1)
    return wp.vec3(b[0], b[1], b[2]) * nol
  a = punctual._hot_quad(lit.hot, hot_row, li, 0)
  d = wp.vec3(a[0], a[1], a[2]) - point
  nd = wp.dot(normal, d)
  if nd <= 0.0:
    return wp.vec3(0.0)
  d2 = wp.length_sq(d)
  inv_r2 = a[3]
  if inv_r2 > 0.0 and d2 * inv_r2 >= 1.0:
    return wp.vec3(0.0)
  inv_d = 1.0 / wp.sqrt(wp.max(d2, 1.0e-12))
  nol = nd * inv_d
  att = float(1.0)
  if inv_r2 >= 0.0:
    x = d2 * inv_r2
    w = wp.clamp(1.0 - x * x, 0.0, 1.0)
    att = (w * w) / wp.max(d2, falloff)
  if (flags & wp.static(punctual.HOT_CLASSIC)) != 0:
    att = punctual._classic(att, punctual.fetch(lit, worldid, li).attenuation, d2 * inv_d)
  b = punctual._hot_quad(lit.hot, hot_row, li, 1)
  if spotted:
    cos_theta = -wp.dot(d, wp.vec3(c[0], c[1], c[2])) * inv_d
    att = punctual._lobe(att, ltype, cos_theta)
    if (flags & wp.static(punctual.HOT_CONED)) != 0 and cos_theta <= b[3]:
      att = att * punctual.cone_factor(punctual.fetch(lit, worldid, li), cos_theta)
  return wp.vec3(b[0], b[1], b[2]) * (att * nol)


@wp.func(inline=True)
@device_generic
def rank[L: RichLightFields](
  lit: L, hot_row: int, worldid: int, li: int, point: wp.vec3, normal: wp.vec3, mirror: wp.vec3, irradiance: wp.vec3
) -> float:
  """The rank of light `li`: the luminance of its `irradiance` at `point` and, on a glossy surface
  (`mirror`: the view mirrored at the normal; 0 on others), of its highlight: GGX at the point of
  the light nearest to `mirror`, spread over the light."""
  y = grading_color.luminance(irradiance)
  nov = wp.dot(normal, mirror)
  if y <= 0.0 or nov <= 0.0:
    return y
  a = punctual._hot_quad(lit.hot, hot_row, li, 0)
  c = punctual._hot_quad(lit.hot, hot_row, li, 2)
  to = wp.vec3(a[0], a[1], a[2]) - point
  if (punctual._bits(c[3]) & wp.static(punctual.HOT_TYPE_MASK)) == wp.static(punctual.LIGHT_DIRECTIONAL):
    to = wp.vec3(-c[0], -c[1], -c[2])
  along = wp.dot(mirror, to)
  if along <= 0.0 or along * along <= 0.6 * wp.length_sq(to):
    return y
  dist = wp.length(to)
  light = punctual.fetch(lit, worldid, li)
  size = wp.max(wp.max(light.half[0], light.half[1]), light.radius)
  gap = mirror * along - to  # from the light's centre to the mirror ray
  away = wp.length(gap)
  if away > size + wp.static(2.0 * _LOBE_END * _LOBE_SLOPE) * dist:
    return y
  l_dir = wp.normalize(to + gap * wp.min(1.0, size / wp.max(away, 1.0e-6)))
  noh = wp.dot(normal, wp.normalize(l_dir - mirror + normal * (2.0 * nov)))
  a2 = wp.static(_LOBE_SLOPE * _LOBE_SLOPE)
  q = 1.0 + (1.0 / wp.max(noh * noh, 1.0e-4) - 1.0) / a2
  spread = 0.5 * size / dist
  peak = wp.static(0.25 * _LOBE_STRENGTH) / ((a2 + spread * spread) * nov * wp.max(wp.dot(normal, l_dir), 0.02))
  return y * (1.0 + peak / (q * q))


@wp.func(inline=True)
@device_generic
def light_estimate_rem[L: RichLightFields](
  lit: L,
  worldid: int,
  li: int,
  point: wp.vec3,
  normal: wp.vec3,
  use_ies: bool,
) -> wp.vec3:
  """Remainder irradiance estimate for single light `li` (IES azimuthal-mean weighted when on)."""
  hot_row = punctual.table_row(worldid, lit.hot.shape[0])
  spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
  _rank, rem = hot_estimate_pair(lit, hot_row, worldid, li, spotted, lit.falloff_floor, point, normal, use_ies)
  return rem


@wp.func(inline=True)
def top_light(top: TopLightIds, idx: int) -> int:
  """Constant-indexed read of `top[idx]` (`0 B .local` even with `MAX_UNROLL=6`)."""
  if idx == 0:
    return top[0]
  if idx == 1:
    return top[1]
  if idx == 2:
    return top[2]
  if idx == 3:
    return top[3]
  if idx == 4:
    return top[4]
  if idx == 5:
    return top[5]
  if idx == 6:
    return top[6]
  return top[7]


@wp.struct
class TopLights:
  """The strongest lights offered so far, the strongest first (id, -1: none; luminance), and the
  strongest one left out (`next_*`). A list of `cap` lights uses the last `cap` slots; the slots
  before them never take a light."""

  light: TopLightIds
  y: TopLightStrengths
  next_light: int
  next_y: float


@wp.func(inline=True)
def no_lights(cap: int) -> TopLights:
  """An empty list for `cap` lights."""
  top = TopLights()
  for k in range(wp.static(LIGHT_CAP_MAX)):
    top.light[k] = -1
    top.y[k] = wp.where(k < wp.static(LIGHT_CAP_MAX) - cap, 3.4e38, 0.0)
  top.next_light = -1
  return top


@wp.func(inline=True)
def offer(top: wp.ref[TopLights], light: int, y: float) -> None:
  """Puts `light` of luminance `y` in its place; each weaker light moves down a slot."""
  moved = light + 0
  moved_y = y + 0.0
  for k in range(wp.static(LIGHT_CAP_MAX)):
    if moved_y > top.y[k]:
      kept = top.light[k]
      kept_y = top.y[k]
      top.light[k] = moved
      top.y[k] = moved_y
      moved = kept
      moved_y = kept_y
  if moved_y > top.next_y:
    top.next_light = moved
    top.next_y = moved_y


@wp.func(inline=True)
@device_generic
def _light_list[L: RichLightFields](
  lit: L,
  worldid: int,
  top: TopLights,
  cap: int,
  total: wp.vec3,
  point: wp.vec3,
  normal: wp.vec3,
  use_ies: bool,
) -> LightList:
  """The lights of `top`; the rest of the irradiance `total` is left to `far`."""
  lights = LightList()
  lights.cell = -1
  lights.ranked = True
  lights.top = top.light
  lights.start = wp.static(LIGHT_CAP_MAX) - cap
  lights.end = lights.start
  while lights.end < wp.static(LIGHT_CAP_MAX) and top_light(top.light, lights.end) >= 0:
    lights.end += 1
  far = total + wp.vec3(0.0)
  for k in range(lights.start, lights.end):
    far = far - light_estimate_rem(lit, worldid, top_light(top.light, k), point, normal, use_ies)
  lights.far = wp.max(far, wp.vec3(0.0))
  lights.next_light = top.next_light
  lights.next_y = top.next_y
  lights.weakest_y = top.y[wp.static(LIGHT_CAP_MAX - 1)]
  return lights


@wp.func(inline=True)
@device_generic
def rank_top[L: RichLightFields](
  lit: L,
  worldid: int,
  cell: int,
  first: int,
  last: int,
  cap: int,
  far: wp.vec3,
  point: wp.vec3,
  normal: wp.vec3,
  use_ies: bool,
  use_link: bool,
  inst_id: int,
  mirror: wp.vec3,
) -> LightList:
  """The `cap` strongest at `point` (`rank`) of the lights `[first, last)` of grid cell `cell`."""
  hot_row = punctual.table_row(worldid, lit.hot.shape[0])
  spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
  top = no_lights(cap)
  total = far + wp.vec3(0.0)
  for j in range(first, last):
    li = cell_light(lit, cell, j)
    e, mean = hot_estimate_pair(lit, hot_row, worldid, li, spotted, lit.falloff_floor, point, normal, use_ies)
    y = rank(lit, hot_row, worldid, li, point, normal, mirror, e)
    # No `continue`: with one, the compiler loses the address space of the parameters.
    if y > 0.0 and (not use_link or linking.light_linked(lit.links[0], li, inst_id)):
      total = total + mean
      offer(top, li, y)
  return _light_list(lit, worldid, top, cap, total, point, normal, use_ies)


@wp.func(inline=True)
@device_generic
def exact_share[L: RichLightFields](
  lit: L,
  worldid: int,
  li: int,
  point: wp.vec3,
  normal: wp.vec3,
  k_cap: int,
  use_grid: bool,
  fades: bool,
  mirror: wp.vec3,
) -> float:
  """How much of light `li` the direct light at a point shades exactly: 1 for the `k_cap` strongest,
  0 for the rest. `fades`: the next one in rank fades in."""
  cell = int(-1)
  first = int(0)
  last = lit.nlight
  if use_grid:
    cell, first, last, _far = cell_range(lit, worldid, point, normal)
  cap = wp.min(k_cap, wp.static(LIGHT_CAP_MAX))
  ranked = cap > 0 and (last - first) > cap
  hot_row = punctual.table_row(worldid, lit.hot.shape[0])
  spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
  falloff = lit.falloff_floor
  y = float(0.0)
  if ranked:
    e = hot_estimate(lit, hot_row, worldid, li, spotted, falloff, point, normal)
    y = rank(lit, hot_row, worldid, li, point, normal, mirror, e)
  found = bool(False)
  above = int(0)
  weakest = y
  for j in range(first, last):
    other = cell_light(lit, cell, j)
    if other == li:
      found = True
    elif ranked and above <= cap:
      e = hot_estimate(lit, hot_row, worldid, other, spotted, falloff, point, normal)
      other_y = rank(lit, hot_row, worldid, other, point, normal, mirror, e)
      if other_y > y or (other_y == y and not found):
        weakest = wp.where(above == 0, other_y, wp.min(weakest, other_y))
        above += 1
  if not found or (ranked and (y <= 0.0 or above > cap)):
    return 0.0
  if not ranked or above < cap:
    return 1.0
  return wp.where(fades, 1.0 - shadow_budget.fade_margin(weakest, y), 0.0)
