"""Settings recipes by name, for the tooling and the tests: the presets (`raywarp.settings.PRESETS`)
and the looks of docs/settings.md "Recipes", each a dict of "group.field" values over the defaults.

  from tools.recipes import RECIPES
  s = RenderSettings().replace(RECIPES["reference"])
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from raywarp.settings import PRESETS

RECIPES: Final[dict[str, Mapping[str, object]]] = {
  **PRESETS,
  "unlit": {"aa.mode": "none", "surfaces.shading": "unlit", "surfaces.anisotropy": 1},
  "reference": {
    "aa.mode": "none",
    "aa.spp": 2,
    "shadows.samples": 8,
    "shadows.max_casters": None,
    "lighting.max_exact": None,
    "reflections.max_exact": None,
    "reflections.shadows": "sun",
    "transparency.max_layers": 8,
  },
  # The base of a stage authored for RTX (`raywarp/formats/usd/render_settings.py`).
  "rtx_look": {
    "gi.normal_bias": 0.3,
    "lighting.max_exact": None,
    "lighting.light_grid_cell": 0.5,
    "reflections.max_exact": None,
    "reflections.shadows": "sun",
    "shadows.max_casters": 8,
    "shadows.translucent": "clear",
    "post.tone_mapper": "aces_rtx",
  },
}
