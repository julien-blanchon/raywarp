"""Shadow-budget estimator helpers used by the Wavefront shading kernels (`wf_common`,
`wf_secondary`): tracks the strongest untraced caster (`keep_untraced`), blends the traced/untraced
ratio estimate (`ratio_estimate`), and computes the luminance visibility share (`visible_share`) for
the light-grid far field; the inline rich tier's display-exposure shadow-ray culling
(`imperceptible`).
"""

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

# Displayed luminance below which a light's shadow ray is skipped (its light folded in unshadowed):
# about 0.33/255 of display white.
CULL_DISPLAY_LUMINANCE: Final = 1.0e-4


# Shadow rays a budget can hold.
SLOTS: Final = 4


SlotColors = wp.types.matrix(shape=(SLOTS, 3), dtype=wp.float32)


@wp.struct
class CasterSlots:
  """The strongest casters of a point (light id, -1: none; luminance; unshadowed light), the weakest
  of them, and the strongest caster left out (`next_*`)."""

  light: wp.vec4i
  y: wp.vec4
  c: SlotColors
  weakest: int
  weakest_y: float
  next_light: int
  next_y: float
  next_c: wp.vec3


@wp.func(inline=True)
def no_casters(budget: int) -> CasterSlots:
  """Empty slots for `budget` casters: the others are never the weakest."""
  slots = CasterSlots()
  for k in range(wp.static(SLOTS)):
    slots.light[k] = -1
    slots.y[k] = wp.where(k < budget, 0.0, 3.4e38)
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
      if k == slots.weakest:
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
      if slots.y[k] < slots.weakest_y:
        slots.weakest = k
        slots.weakest_y = slots.y[k]
  if out_light >= 0 and out_y > slots.next_y:
    slots.next_light = out_light
    slots.next_y = out_y
    slots.next_c = out_c


@wp.func(inline=True)
def slot(slots: wp.ref[CasterSlots], k: int) -> tuple[int, wp.vec3]:
  """Light and unshadowed light of slot `k`, or of the caster left out (k = SLOTS)."""
  light = slots.next_light
  c = slots.next_c
  for i in range(wp.static(SLOTS)):
    if i == k:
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
    if slots.light[k] >= 0:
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


@wp.func(inline=True)
def imperceptible(
  # In:
  c: wp.vec3,
  shown: float,
) -> bool:
  """Whether unshadowed light `c` shows below `CULL_DISPLAY_LUMINANCE` at the exposure the frame is
  displayed at, `shown` (`ambient.display_exposure`: under automatic exposure the metered one, not
  the world's reference exposure, which culled the sun's shadows of a scene in physical units;
  0 before the world's first metering: nothing is culled)."""
  return shown > 0.0 and color.luminance(c) * shown < wp.static(CULL_DISPLAY_LUMINANCE)
