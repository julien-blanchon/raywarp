"""Render kernels and shared shading device-func factories.

  abi            the kernel ABI: `Features`, the output word, the kernel input structs, tables,
                 toggles
  generic        the general-kernel specialisation; `native`: the native builtins (BVH node reads,
                 OptiX intrinsics)
  lighting       direct lighting: one light's BRDF, the light loops (shadow rays:
                 `shade.shadows.visibility`)
  ambient        the light from everything but the lights (environment, fill, GI probes)
  reflections    traced glossy reflections
  surface        a hit's shading: ambient, glossy reflection, lights, emission
  layer          one camera-ray layer shaded, its mirror reflection blended in
  first_hit      the first-hit outputs beyond depth / seg (hit and surface outputs)
  display        the display color's writes (packed RGBA, channels-first layouts)
  wf_common      the ray batches of the bake, the light grid and the ray queries: structs,
                 packed hits, shadow rays
  wf_gi          kernels around the rays of the indirect light's bake

Modules are imported by path, like the other core packages.
"""

from __future__ import annotations
