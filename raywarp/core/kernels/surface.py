"""How a surface a camera ray hits is colored: the light it reflects from the environment (split-
sum IBL, GI probes, the traced glossy reflection) and the lights (direct lights,
headlight), plus its own emission.

  env_radiance                  the environment seen by a ray (backgrounds, probe rays)
  make_indirect                 the occluded split-sum ambient radiance with the traced glossy
                                reflection, under the coat and fuzz (`kernels/ambient.py`)
  make_shade_surface            the outgoing radiance of a shaded hit (`shade_surface`)
  shade_unlit                   the same for `surfaces.shading="unlit"`
"""

from __future__ import annotations

from typing import Final

import warp as wp

from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi.structs import EnvFields, ParamsFields
from raywarp.core.kernels.generic import device_generic
from raywarp.core.shade.environment import envmap
from raywarp.core.shade.materials import material
from raywarp.core.shade.materials.material import Lobes

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Floor of the environment background's mip level argument (log2 of a texel count).
_MIN_TEXELS: Final = 1.0e-8


@wp.func(inline=True)
def env_lod(
  # Model:
  radiance: wp.Texture2D,
  # In:
  spread: float,
) -> float:
  """Mip level of environment radiance map `radiance` whose texels match a ray cone of angular
  `spread` (uses this map's width rather than the max width across a per-world bank)."""
  return wp.log2(wp.max(spread * float(radiance.width) * wp.static(1.0 / (2.0 * wp.pi)), wp.static(_MIN_TEXELS)))


@wp.func
@device_generic
def env_radiance[E: EnvFields, P: ParamsFields](
  # Model:
  env: E,
  _p: P,
  # In:
  worldid: int,
  direction: wp.vec3,
  spread: float,
) -> wp.vec3:
  """Environment radiance seen along `direction` by a ray cone of angular `spread` (the mip
  level whose texels match the cone): the background of camera and probe rays."""
  e, yaw, scale = kernel_structs.env_lookup(env, worldid)
  rad = env.env_radiance[e]
  return envmap.sample_radiance(rad, direction, yaw, env_lod(rad, spread)) * scale


@wp.func
def coat_emission(
  # In:
  lobes: Lobes,
  emissive: wp.vec3,
) -> wp.vec3:
  """Emission under an OpenPBR coat: lerp(1, T_coat, C) E (OpenPBR 1.1; T along the view twice:
  the emitted light crosses the coat once, T^(1 / mu_o') with T² = coat_color)."""
  if lobes.coat > 0.0 and lobes.coat_openpbr:
    t2 = material.coat_transmittance(lobes.coat_color, lobes.coat_ior, lobes.coat_nov, lobes.coat_nov)
    single = wp.vec3(wp.sqrt(t2[0]), wp.sqrt(t2[1]), wp.sqrt(t2[2]))  # T^(1 / mu_o')
    return wp.cw_mul(emissive, wp.vec3(1.0 - lobes.coat) + single * lobes.coat)
  return emissive
