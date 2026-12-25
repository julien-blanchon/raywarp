"""Chooses which versions of the pixel programs raywarp compiles (`trace/optix/pixel_sets.py`).

  python -m tools.release.pixel_versions

Reads `pixel_mixes.txt`: the mixes of features that training scenes use, each with its weight. Every
mix counts with each preset, and each of those twice, as it is and with moving objects: a robot may
grab any object of any scene. The model of a frame's time below says what a version costs a scene
that uses only a part of it. The script keeps the versions with the smallest sum of costs over the
mixes, over random joins of two of them, and for the glass program over the opaque mixes with glass
added. The shadow program reads few features (`SHADOW_COST`), so its mixes are what is left of the
training mixes, and those with each feature added that no training scene uses. Run it after a change
of the features (`pixel_versions.FEATURES`) or of the mixes. The same input gives the same lists.
"""

from __future__ import annotations

import itertools
import random
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import numpy as np

import raywarp
from raywarp.core.trace.optix.pixel_versions import LARGE

MIXES: Final = Path(__file__).with_name("pixel_mixes.txt")
SETS: Final = Path(raywarp.__file__).parent / "core/trace/optix/pixel_sets.py"
# How many versions each program has, beside the one that holds everything.
OPAQUE_COUNT: Final = 44
GLASS_COUNT: Final = 52
SHADOW_COUNT: Final = 40

# What the code of a feature adds to the frame time of a scene that does not use it, in %: measured
# one feature at a time on three small scenes (RTX PRO 6000), the finer ones estimated.
COST: Final[dict[str, float]] = {
  "ies": 0.5,
  "area": 11.1,
  "headlight": 1.9,
  "grid": 1.1,
  "panels": 0.3,
  "visible": 1.5,
  "ranking": 1.0,
  "cap": 2.5,
  "linking": 0.8,
  "spot": 1.5,
  "coat": 5.0,
  "layers": 5.0,
  "materials": 3.7,
  "horizon": 0.6,
  "flex": 1.0,
  "custom": 0.7,
  "uv": 0.3,
  "planes": 4.2,
  "lens": 5.0,
  "fog": 1.3,
  "soft": 0.3,
  "budget": 0.2,
  "cutout": 0.3,
  "glass": 4.0,
  "hidden": 0.3,
  "unlit": 0.4,
  "boxes": 1.6,
  "rounds": 1.1,
  "reflect": 2.5,
  "twosided": 0.3,
  "own": 0.8,
  "shared": 0.4,
  "tex": 5.0,
  "maps": 2.0,
  "compact": 1.5,
  "envlit": 6.0,
  "sky": 0.5,
  "anisotropy": 2.0,
  "fuzz": 4.0,
  "normal": 1.5,
  "orm": 1.0,
  "emissive": 1.0,
  "opacity": 0.7,
  "o_light": 1.5,
  "o_surface": 2.0,
  "o_hits": 0.9,
  "o_seg": 0.9,
  "o_display": 1.2,
  "o_other": 0.9,
}
# The same for each feature that the shadow program reads, measured in a flat and in a workshop with
# 8 lamps (`atelier`). Soft shadows and the shadow budget cost most: they keep much across a ray.
# Glass and light linking need the kind of ray that carries a colour.
SHADOW_COST: Final[dict[str, float]] = {
  "area": 12.0,
  "grid": 0.5,
  "ranking": 0.3,
  "cap": 0.5,
  "linking": 5.0,
  "planes": 4.0,
  "soft": 40.0,
  "budget": 20.0,
  "cutout": 0.5,
  "glass": 5.0,
  "hidden": 0.3,
  "own": 4.0,
  "shared": 0.3,
  "fuzz": 0.3,
  "o_light": 0.3,
  "o_display": 0.3,
}
# Together, features cost more than the sum, and more in a program that is large already.
JOINT: Final = 1.6
SIZE: Final = (1.5, 28.0)
# What more registers cost a scene that needs few, in %: a version with a `LARGE` feature has 128.
# Franka in a version with the light grid as its only extra feature: 17 %.
REGISTERS: Final = 14.0
# A cost counts more than in proportion, so that no scene is far behind.
POWER: Final = 1.7
# The weight of the random joins, and of a mix with a feature added, beside the mixes themselves.
JOINS: Final = 0.2
JOIN_COUNT: Final = 600
ADDED: Final = 0.1
# How much a scene with these presets counts beside the same scene with the default settings.
FAST: Final = 0.5
QUALITY: Final = 0.2
# Features that cost less than this are also tried in every candidate.
CHEAP: Final = 0.8
# Candidates that hold everything except some of these groups: for scenes unlike the mixes.
GROUPS: Final = (
  "area panels ies visible",
  "coat layers anisotropy fuzz materials",
  "own planes headlight flex custom hidden unlit",
  "lens fog soft budget",
  "tex maps horizon cutout uv normal orm emissive opacity",
  "grid ranking cap linking",
  "o_light o_surface o_hits o_seg o_display o_other",
  "envlit",
)
_NEVER: Final = 1e4

type Mix = frozenset[str]


def under_presets(mix: Mix) -> dict[Mix, float]:
  """What a scene that uses `mix` with the default settings uses with each preset, and how much the
  preset counts."""
  fast = mix - {"area", "panels", "visible", "reflect"}
  if "ranking" in mix:  # more lights than FAST keeps
    fast |= {"budget", "cap"}
  return {mix: 1.0, mix | {"soft"}: QUALITY} | {fast: FAST}


def mixes() -> dict[Mix, float]:
  """The training mixes with each preset, still and with moving objects (`own`); their weights."""
  lines = [line.split() for line in MIXES.read_text().splitlines() if not line.startswith("#")]
  known: dict[Mix, float] = {}
  for weight, *names in lines:
    for mix, share in under_presets(frozenset(names)).items():
      for moving in {mix, mix | {"own"}}:
        known[moving] = known.get(moving, 0.0) + share * float(weight)
  return known


def costs(versions: Sequence[Mix], scenes: Sequence[Mix], cost: Mapping[str, float]) -> np.ndarray:
  """What each version costs each scene beside a version made for it, in %; `_NEVER` where it lacks
  something. `cost`: the features the program reads, and what each one costs."""
  held, used = (np.array([[name in mix for name in cost] for mix in mixes], float) for mixes in (versions, scenes))
  each = np.array(list(cost.values()))
  extra = np.maximum((held @ each)[:, None] - (held * each) @ used.T, 0.0)
  least, size = SIZE
  large, needs = (np.array([not LARGE.isdisjoint(mix) for mix in mixes]) for mixes in (versions, scenes))
  slower = extra * JOINT * (least + used @ each / size) + REGISTERS * (large[:, None] & ~needs)
  return np.where((1 - held) @ used.T > 0, _NEVER, slower)


def choose(scenes: Mapping[Mix, float], count: int, cost: Mapping[str, float]) -> list[Mix]:
  """The `count` versions with the least cost over `scenes` (mix to weight), smallest first, beside
  the one that holds everything in `cost`."""
  rng = random.Random(7)
  known = sorted(scenes, key=sorted)
  joins = [frozenset().union(*rng.sample(known, 2)) for _ in range(JOIN_COUNT)]
  weights = dict(scenes)
  for join in joins:
    weights[join] = weights.get(join, 0.0) + JOINS * len(known) / JOIN_COUNT
  cheap = frozenset(name for name, each in cost.items() if each <= CHEAP and name != "glass")
  everything = frozenset(cost)
  tried = {a | b for a, b in itertools.combinations_with_replacement(known, 2)} | set(joins)
  tried |= {mix | cheap for mix in tried}
  tried |= {
    everything.difference(*(group.split() for group in left_out))
    for n in range(1, len(GROUPS) + 1)
    for left_out in itertools.combinations(GROUPS, n)
  }
  tried -= {everything}
  candidates = sorted(tried, key=lambda mix: (sum(sorted(cost[name] for name in mix)), sorted(mix)))
  table = costs(candidates, list(weights), cost) ** POWER
  weight = np.array(list(weights.values()))
  last = costs([everything], list(weights), cost)[0] ** POWER  # every scene can run this one

  def best(others: np.ndarray) -> int:
    return int(np.argmin((np.minimum(others, table) @ weight).round(3)))

  picked: list[int] = []
  for _ in range(count):
    picked.append(best(np.vstack([last, table[picked]]).min(axis=0)))
  for _ in range(2):  # each one again, now that the others are known
    for k in range(count):
      others = picked[:k] + picked[k + 1 :]
      picked[k] = best(np.vstack([last, table[others]]).min(axis=0))
  return [candidates[k] for k in sorted(set(picked))]


def text() -> str:
  """The source of `pixel_sets.py`."""
  known = mixes()
  opaque = {mix: weight for mix, weight in known.items() if "glass" not in mix}
  glass = {mix | {"glass"}: ADDED for mix in opaque} | {mix: weight for mix, weight in known.items() if "glass" in mix}
  shadow: dict[Mix, float] = {}
  for mix, weight in known.items():
    read = mix & frozenset(SHADOW_COST)
    shadow[read] = shadow.get(read, 0.0) + weight
  for name in sorted(SHADOW_COST.keys() - frozenset().union(*known)):
    shadow |= {mix | {name}: ADDED for mix in shadow}
  lists = {
    "OPAQUE": choose(opaque, OPAQUE_COUNT, {name: cost for name, cost in COST.items() if name != "glass"}),
    "GLASS": choose(glass, GLASS_COUNT, COST),
    "SHADOW": choose(shadow, SHADOW_COUNT, SHADOW_COST),
  }
  lines = [
    '"""The features each version of a pixel program holds (`pixel_versions.VERSIONS`), smallest first.',
    "",
    "Written by `python -m tools.release.pixel_versions`: change its input, not this file.",
    '"""',
    "",
    "# ruff: noqa: E501",
    "from typing import Final",
    "",
    "# The features the shadow program reads: `SHADOW` tells its versions apart by these alone.",
    f'SHADOW_READS: Final = "{" ".join(name for name in COST if name in SHADOW_COST)}"',
  ]
  for name, versions in lists.items():
    lines += ["", f"{name}: Final = ("]
    lines += [f'  "{" ".join(feature for feature in COST if feature in version)}",' for version in versions]
    lines += [")"]
  return "\n".join(lines) + "\n"


def main() -> int:
  SETS.write_text(text())
  print(f"wrote {SETS}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
