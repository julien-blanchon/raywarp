"""The shadow budget (`shadows.max_casters`): the strongest casters of a point (`CasterSlots`), the
estimate of the light behind the others (`ratio_estimate`)."""

from __future__ import annotations

from typing import Final

import warp as wp

from raywarp.core.post.grading import color

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# "ratio": the untraced casters' visibility is FLOOR + (1 - FLOOR) x the traced ones' (luminance
# weighted). The traced casters are the strongest, usually the nearest and highest: when an object
# blocks them all (a desk, a rack) the far, low untraced ones mostly still reach the point, and
# the plain ratio (FLOOR 0) turned those points pitch black with the shadow edges of K lights.
BUDGET_REMAINDER_FLOOR: Final = 0.5

# Shadow rays a budget can hold (`shadows.max_casters`).
SLOTS: Final = 8


SlotLights = wp.types.vector(length=SLOTS, dtype=wp.int32)
SlotLuminances = wp.types.vector(length=SLOTS, dtype=wp.float32)
SlotColors = wp.types.matrix(shape=(SLOTS, 3), dtype=wp.float32)


@wp.struct
class CasterSlots:
  """The strongest casters of a point (light id, -1: none; luminance; unshadowed light), the weakest
  of them, and the strongest caster left out (`next_*`). Only the first `count` slots are used:
  OptiX knows the count when it compiles, and drops the others."""

  count: int
  light: SlotLights
  y: SlotLuminances
  c: SlotColors
  weakest: int
  weakest_y: float
  next_light: int
  next_y: float
  next_c: wp.vec3


@wp.func(inline=True)
def no_casters(budget: int) -> CasterSlots:
  """Empty slots for `budget` casters."""
  slots = CasterSlots()
  slots.count = budget
  for k in range(wp.static(SLOTS)):
    slots.light[k] = -1
  slots.next_light = -1
  return slots


@wp.func(inline=True)
def offer(slots: wp.ref[CasterSlots], light: int, c: wp.vec3) -> None:
  """Keeps caster `light` when it is stronger than the weakest slot's, which makes room for it."""
  out_light = light
  out_y = color.luminance(c)
  out_c = c
  if out_y > slots.weakest_y:
    for k in range(wp.static(SLOTS)):
      if k < slots.count and k == slots.weakest:
        y = out_y
        out_light = slots.light[k]
        out_y = slots.y[k]
        out_c = wp.vec3(slots.c[k, 0], slots.c[k, 1], slots.c[k, 2])
        slots.light[k] = light
        slots.y[k] = y
        slots.c[k] = c
    slots.weakest = 0
    slots.weakest_y = slots.y[0]
    for k in range(1, wp.static(SLOTS)):
      if k < slots.count and slots.y[k] < slots.weakest_y:
        slots.weakest = k
        slots.weakest_y = slots.y[k]
  if out_light >= 0 and out_y > slots.next_y:
    slots.next_light = out_light
    slots.next_y = out_y
    slots.next_c = out_c


@wp.func(inline=True)
def slot(slots: wp.ref[CasterSlots], k: int) -> tuple[int, wp.vec3]:
  """Light and unshadowed light of slot `k`, or of the caster left out (k = `count`)."""
  light = slots.next_light
  c = slots.next_c
  for i in range(wp.static(SLOTS)):
    if i < slots.count and i == k:
      light = slots.light[i]
      c = wp.vec3(slots.c[i, 0], slots.c[i, 1], slots.c[i, 2])
  return light, c


@wp.func(inline=True)
def fade_margin(weakest_y: float, next_y: float) -> float:
  """How far the next light in rank is from entering (1: far, 0: as strong as the weakest)."""
  return wp.clamp((weakest_y - next_y) / wp.max(weakest_y, 1.0e-30), 0.0, 1.0)


@wp.func(inline=True)
def ratio_estimate(
  # In:
  total: wp.vec3,
  casters: wp.vec3,
  traced: wp.vec3,
  lit_traced: wp.vec3,
) -> wp.vec3:
  """The remainder: the untraced casters take BUDGET_REMAINDER_FLOOR + (1 - FLOOR) x the
  traced ones' luminance-weighted visibility (never darker than FLOOR x their unshadowed light)."""
  weight = color.luminance(traced)
  ratio = wp.where(weight > 0.0, color.luminance(lit_traced) / wp.max(weight, 1.0e-30), 1.0)
  visible = wp.static(BUDGET_REMAINDER_FLOOR) + wp.static(1.0 - BUDGET_REMAINDER_FLOOR) * ratio
  return total - casters + lit_traced + (casters - traced) * visible


@wp.func(inline=True)
def held(slots: wp.ref[CasterSlots]) -> wp.vec3:
  """Unshadowed light of the casters in the slots."""
  total = wp.vec3(0.0)
  for k in range(wp.static(SLOTS)):
    if k < slots.count and slots.light[k] >= 0:
      total = total + wp.vec3(slots.c[k, 0], slots.c[k, 1], slots.c[k, 2])
  return total


@wp.func(inline=True)
def stands_for(c: wp.vec3, casters: wp.vec3, traced: wp.vec3) -> wp.vec3:
  """All the light that the visibility of a traced caster of light `c` scales in `ratio_estimate`:
  its own, and its share of the untraced casters'."""
  share = color.luminance(c) / wp.max(color.luminance(traced), 1.0e-30)
  return c + (casters - traced) * (wp.static(1.0 - BUDGET_REMAINDER_FLOOR) * share)


@wp.func(inline=True)
def keep_untraced(
  # In:
  li: int,
  y: float,
  c: wp.vec3,
  next_li: int,
  next_y: float,
  next_c: wp.vec3,
) -> tuple[int, float, wp.vec3]:
  """The strongest untraced caster `(next_li, next_y, next_c)` with caster `li` (luminance `y`,
  radiance `c`) offered."""
  if y > next_y:
    next_li = li
    next_y = y
    next_c = c
  return next_li, next_y, next_c


@wp.func
def visible_share(
  # In:
  shaded: wp.vec3,
  unshadowed: wp.vec3,
) -> float:
  """Luminance share of the evaluated lights' light that reaches the point (1 without any): the
  visibility an uncapped loop's light-grid far field takes, as the ratio estimator's untraced
  casters do."""
  y = color.luminance(unshadowed)
  return wp.where(y > 0.0, wp.clamp(color.luminance(shaded) / wp.max(y, 1.0e-30), 0.0, 1.0), 1.0)
