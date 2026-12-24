"""The settings groups of the look: `surfaces` (textures, normals, culling, lit or unlit shading)
and `post` (the display transform; the exposure: `settings.Exposure`)."""

from __future__ import annotations

import dataclasses
import math
from typing import Final, Literal, final

from raywarp._base.arguments import as_int
from raywarp.settings.fields import ToneMapperName, Tri, memory_field, runtime_field, setting, validate

# How 8-bit sRGB color is stored: "float16" linear RGBA (exact), or "srgb8" 8-bit sRGB RGBA.
type ColorStorage = Literal["float16", "srgb8"]
_COLOR: Final = ("float16", "srgb8")
# Block-compression mode on CUDA GPUs ("auto": quality-first BC7/BC5/BC4 on CUDA and uncompressed
# on CPU; "bc7": explicit GPU compression, rejected on CPU; "none": uncompressed).
type CompressionMode = Literal["auto", "bc7", "none"]
_COMPRESSION: Final = ("auto", "bc7", "none")
# Largest texture side [texels] of every adapter by default.
MAX_TEXTURE_SIZE: Final = 1024


@final
@dataclasses.dataclass(frozen=True)
class TextureStorage:
  """How the material textures of `upload` are stored (`DEFAULT_STORAGE`; every texel exact:
  `EXACT_STORAGE`).

  Data textures (ORM, opacity, roughness...) and normal maps are stored exact (8-bit texels as
  uint8, float textures as float16), and so is HDR color (texels outside [0, 1]). A device
  without the texture unit's sRGB decode (the CPU) stores 8-bit color as float16
  (`TextureStorage.on`).

  Attributes:
    color: 8-bit sRGB color (base color, emissive): `ColorStorage`.
    max_size: largest stored side [texels]; larger textures are halved (area box, linear values)
      until they fit, as if their finest mip levels were dropped (default `MAX_TEXTURE_SIZE`, the
      adapters' load-time cap too; 0: no cap; any size >= 1, a power of two not required: halving
      stops at the first size within it).
    compression: GPU block compression mode (`"auto" | "bc7" | "none"`). `"auto"` (the
      default) uses quality-first hardware BC7/BC5/BC4 on CUDA GPUs for eligible textures (`uint8`,
      power-of-two `>= 128x128`, non-`BORDER`, excluding 1-ch greyscale sRGB, 3-ch uncorrelated
      linear ORM, and packed RGBA with varying alpha) and stores textures uncompressed on CPU
      devices. A normal map is BC5 when the roughness map it is used with can carry the spread of
      its averaged normals, else uncompressed. Explicit `"bc7"` requires a CUDA device
      (`ValueError` on CPU).
  """

  color: ColorStorage = "srgb8"
  max_size: int = MAX_TEXTURE_SIZE
  compression: CompressionMode = "auto"

  def __post_init__(self) -> None:
    """Rejects an unknown color format, compression mode, or negative/non-integer size cap."""
    if self.color not in _COLOR:
      raise ValueError(f"TextureStorage.color must be one of {_COLOR}, got {self.color!r}")
    if self.compression not in _COMPRESSION:
      raise ValueError(f"TextureStorage.compression must be one of {_COMPRESSION}, got {self.compression!r}")
    size = as_int(self.max_size)
    if size is None or size < 0:
      raise ValueError(f"TextureStorage.max_size must be 0 (no cap) or a size >= 1, got {self.max_size!r}")
    if type(self.max_size) is not int:
      object.__setattr__(self, "max_size", size)

  def on(self, *, srgb8: bool) -> TextureStorage:
    """The storage used on a device with (`srgb8`) or without the texture unit's sRGB decode:
    float16 uncompressed color without it (`max_size` kept). `"auto"` compression adapts to
    `"none"` on CPU; explicit `"bc7"` raises `ValueError`."""
    if srgb8:
      return self
    if self.compression not in ("auto", "none"):
      raise ValueError(f"TextureStorage.compression={self.compression!r} requires a CUDA device; use 'auto' or 'none' on CPU")
    return dataclasses.replace(self, color="float16", compression="none")


DEFAULT_STORAGE: Final = TextureStorage()
EXACT_STORAGE: Final = TextureStorage(color="float16", compression="none")


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class Surfaces:
  """Surface detail.

  Attributes:
    textures: sample material textures; "auto" = on when the scene binds any (C).
    backface_culling: drop hits whose normal faces away from the ray (C).
    anisotropy: texture taps along the footprint's major axis at grazing angles, at most (1:
      one isotropic tap sized by the footprint's geometric mean; N: up to N taps, each sized by
      the minor axis, against moiré towards the horizon; 4 by default) (C).
    shading: "pbr" (lights, shadows, environment, reflections, GI) or "unlit": the base color
      (material x instance x vertex colors x base-color texture) shown as is, display-relative
      (through the tone mapper), plus the emission (lamps stay visible), no light, shadow,
      environment or reflection term: the fastest shading (1.5-13x), for policies that need
      shape and color only (C).
    foliage_mip_coverage: distance-scaled mip-coverage preservation factor for 1-SPP alpha-cutout
      foliage (`0.0`: exact LOD-0 alpha test / OMM parity; `> 0.0`, e.g. `0.5`–`1.0`: selects
      distance-scaled mip LOD with Castaño coverage boost to prevent distant foliage dropout) (R).

  Meshes with vertex normals are always shaded with them interpolated.
  """

  textures: Tri = "auto"
  backface_culling: bool = True
  anisotropy: int = setting(4, ge=1, le=16)
  shading: Literal["pbr", "unlit"] = "pbr"
  foliage_mip_coverage: float = runtime_field(0.0, ge=0.0, le=4.0)

  def __post_init__(self) -> None:
    """Validates the group (ValueError for an invalid value)."""
    validate(self, "surfaces")


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class Post:
  """The display transform (the exposure before it: `settings.Exposure`).

  Attributes:
    tone_mapper: "pbr_neutral" (Khronos PBR Neutral: keeps base colors; the default),
      "agx" (Blender 4.0+ AgX: clean highlight desaturation without blue-to-purple skew),
      "aces_rtx" (Omniverse RTX's ACES approximation: `omniverse`'s, close to RTX renders),
      "aces" or "clamp" (R: a uniform branch per pixel; changing it never recompiles).
    bloom_strength: strength of the glow around bright spots, added before tone mapping (0: off,
      zero cost) (R).
    bloom_threshold: brightness from which a spot glows, in linear light after exposure (R).
    bloom_knee: how gradually the glow sets in, as a fraction of `bloom_threshold`, in [0, 1] (R).
    dof_aperture: thin-lens aperture radius [m] of the ray-traced depth of field (0: a pinhole,
      zero cost) (R).
    dof_focus_distance: focal plane distance [m] of the depth of field (R).
  """

  tone_mapper: ToneMapperName = runtime_field("pbr_neutral")  # noqa: RUF009  # a dataclasses.field
  bloom_strength: float = runtime_field(0.0, ge=0, le=4)
  bloom_threshold: float = runtime_field(1.6, ge=0, lt=math.inf)
  bloom_knee: float = runtime_field(0.2, ge=0, le=1)
  dof_aperture: float = memory_field(0.0, ge=0, lt=math.inf)
  dof_focus_distance: float = memory_field(2.0, gt=0, lt=math.inf)

  def __post_init__(self) -> None:
    """Validates the group (ValueError for an invalid value)."""
    validate(self, "post")
