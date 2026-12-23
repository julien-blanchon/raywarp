"""MDL materials and MaterialX surfaces the direct readers do not cover, through the NVIDIA MDL SDK
(bundled: `raywarp._native.mdl`): `SdkBaker`, the default `context.MaterialBaker`.

A stage read uses `baker` (per-shader conversions, made or replayed), `shading` (what a shader
says), `modules` (search paths) and `memo` (the disk cache of conversions). The conversions it does
not find are made by `converter`: `sdk` (the bindings, typed; the process's SDK instance), `load`
(modules, authored arguments, compile and distill to `transmissive_pbr`), `dag` and `ops`
(distilled expressions as `values.py` expressions), `detail` (a base + detail normal split back into
two maps), `keys` (what a bake depends on), `bake` (the SDK's CPU baker, disk cache), `writer` and
`surface` (distilled lobes -> the canonical material).
`library/`: the Omniverse OmniPBR / OmniGlass / OmniSurface sources (BSD-3, library/NOTICE.md),
searched after the stage's own.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
  from raywarp.formats.usd.materials.mdl.baker import SdkBaker as SdkBaker


def __getattr__(name: str) -> object:
  """Lazily imports `SdkBaker` (which imports `pxr`) so warm `.rayw` cache key checks importing
  `raywarp.formats.usd.materials.mdl.sdk` never trigger `import pxr`."""
  if name == "SdkBaker":
    from raywarp.formats.usd.materials.mdl.baker import SdkBaker  # noqa: PLC0415

    globals()["SdkBaker"] = SdkBaker
    return SdkBaker
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
