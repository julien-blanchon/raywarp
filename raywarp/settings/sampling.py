"""The `aa` settings group: how many samples a pixel takes (anti-aliasing)."""

from __future__ import annotations

import dataclasses
from typing import final

from raywarp.settings.fields import AAMode, runtime_field, validate


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class AntiAliasing:
  """Sampling of the pixel.

  Attributes:
    spp: stratified sub-pixel samples per axis, spp x spp per pixel (R).
    mode: "taa" (temporal: each frame takes one jittered sample per pixel, blended with the
      reprojected previous frames; needs `spp=1`; off without a color output) or "none" (each
      frame on its own) (R).
    scale: size of the traced image over the output's, from 2/3 to 1: below 1 TAA also builds the
      full-size image, from the samples of several frames (2/3 traces under half of the pixels);
      needs `mode="taa"` (R).

  Specular anti-aliasing (roughness widened by the normal variance across the pixel footprint)
  is always on.
  """

  spp: int = runtime_field(1, ge=1)
  mode: AAMode = runtime_field("taa")  # noqa: RUF009  # a dataclasses.field
  # 0.66: 2/3, rounded down. Below it a moving image has too few samples to be sharp and calm.
  scale: float = runtime_field(1.0, ge=0.66, le=1.0)

  def __post_init__(self) -> None:
    """Validates the group (ValueError for an invalid value)."""
    validate(self, "aa")

  def taa_enabled(self) -> bool:
    """Whether 1-spp temporal anti-aliasing (TAA) runs."""
    return self.mode == "taa"
