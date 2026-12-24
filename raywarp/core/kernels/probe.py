"""GI probe constants and `probe_features`, shared by the probes' ray kernels and the GI bake-cache
keys (`bake_keys.py`)."""

from __future__ import annotations

import dataclasses
from typing import Final

from raywarp.core.kernels.abi.features import Features

# Hits a probe ray follows per camera-ray layer (it also meets the back faces camera rays cull).
_PROBE_LAYERS: Final = 3
# Opacity from which a hit is the probe ray's first solid surface (its returned distance).
_SOLID: Final = 0.5
# Features fields the probe rays never read (camera-ray sampling, culling, headlight, glossy
# reflections, outputs, launch options): `probe_features` resets them, so that changing one
# never re-bakes the probes (`bake_keys.probe_key`).
CAMERA_ONLY: Final = frozenset(
  {
    "anisotropy",
    "any_rgb",
    "backface_culling",
    "budget",
    "env_background",
    "fog",
    "glossy",
    "headlight",
    "hit_light_cap",
    "light_cap",
    "motion",
    "out_word",
    "reflection_shadows",
    "spp",
    "traversal",
    "two_sided",
    "unlit",
  }
)


def probe_features(f: Features) -> Features:
  """`f` with its `CAMERA_ONLY` fields reset (False / 0 / "")."""
  values = vars(f)
  return dataclasses.replace(f, **{name: type(values[name])() for name in CAMERA_ONLY})
