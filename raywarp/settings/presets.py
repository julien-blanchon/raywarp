"""The presets: named sets of `RenderSettings` fields.

A preset is a plain dict of "group.field" values. Nothing else in the library knows about it: apply
it with `RenderSettings().replace(rw.FAST)` or, on a live renderer, `r.update_settings(rw.FAST)`,
then change any field you like. Your own dict works the same way.

Every preset sets the same fields, so applying one over another switches completely.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

# Maximum training throughput: point lights, shadows of the 2 strongest lights, no reflection rays.
FAST: Final[Mapping[str, object]] = {
  "aa.mode": "none",
  "aa.scale": 1.0,
  "aa.spp": 1,
  "lighting.area_lights": "point",
  "lighting.contact_ao": 0.0,
  "lighting.max_exact": 4,
  "lighting.visible_lights": False,
  "post.bloom_strength": 0.0,
  "post.tone_mapper": "pbr_neutral",
  "reflections.enabled": False,
  "reflections.max_exact": None,
  "reflections.shadows": "sun",
  "shadows.filter": "off",
  "shadows.max_casters": 2,
  "shadows.samples": 1,
  "shadows.translucent": "off",
  "surfaces.anisotropy": 1,
  "transparency.max_layers": 3,
}

# Full lighting, reflections and temporal anti-aliasing. These are the field defaults:
# `RenderSettings()` is this preset.
BALANCED: Final[Mapping[str, object]] = {
  "aa.mode": "taa",
  "aa.scale": 1.0,
  "aa.spp": 1,
  "lighting.area_lights": "ltc",
  "lighting.contact_ao": 0.35,
  "lighting.max_exact": 8,
  "lighting.visible_lights": True,
  "post.bloom_strength": 0.0,
  "post.tone_mapper": "pbr_neutral",
  "reflections.enabled": True,
  "reflections.max_exact": 2,
  "reflections.shadows": "sun",
  "shadows.filter": "off",
  "shadows.max_casters": 8,
  "shadows.samples": 1,
  "shadows.translucent": "transmittance",
  "surfaces.anisotropy": 4,
  "transparency.max_layers": 4,
}

# Look development and synthetic datasets: soft shadows, a filmic tone mapper, slight bloom.
QUALITY: Final[Mapping[str, object]] = {
  "aa.mode": "taa",
  "aa.scale": 1.0,
  "aa.spp": 1,
  "lighting.area_lights": "ltc",
  "lighting.contact_ao": 0.5,
  "lighting.max_exact": 8,
  "lighting.visible_lights": True,
  "post.bloom_strength": 0.03,
  "post.tone_mapper": "agx",
  "reflections.enabled": True,
  "reflections.max_exact": 2,
  "reflections.shadows": "sun",
  "shadows.filter": "penumbra",
  "shadows.max_casters": 8,
  "shadows.samples": 2,
  "shadows.translucent": "transmittance",
  "surfaces.anisotropy": 4,
  "transparency.max_layers": 4,
}

# The presets by name, for command lines and user interfaces.
PRESETS: Final[Mapping[str, Mapping[str, object]]] = {"fast": FAST, "balanced": BALANCED, "quality": QUALITY}
