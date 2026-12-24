"""The light a surface receives from everything but the lights: the environment (split-sum IBL),
the ambient fill and the GI probes, occluded, through the lobes of the material. One formula for
camera hits (`kernels/surface.py`, where a traced glossy reflection can replace the base
specular's environment term) and glossy-reflection hits (`kernels/reflections.py`).

  diffuse_ambient  (fill, occluded diffuse irradiance, GI probe lookup, sky fraction seen)
  lobe_ambient     (occluded, unoccluded) prefiltered radiance of one GGX-like lobe: the base
                   specular, the coat, the fuzz
  base_ambient     the base lobes' ambient radiance from those terms
  layered_ambient  the base's ambient under the coat and fuzz layers plus theirs
                   (`material.make_layers`: the law of every light)
  hit_ambient      all of it at a reflection hit (no traced term)

Occlusion (Lagarde & de Rousiers 2014): the environment, the ambient fill (seen everywhere) and
the GI probes (a radiance, not a visibility) are occluded by the material's ambient occlusion
`ao`; specular terms by its specular occlusion (`specular_occlusion`). The user's ambient
(`lighting.fill`) is added to the diffuse irradiance in every configuration, occluded by `ao`
only: a display fill, not light (no specular, not seen by the GI probes).
"""

from __future__ import annotations

import warp as wp

from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi.structs import EnvFields
from raywarp.core.kernels.abi.tables import exposure_at
from raywarp.core.kernels.generic import device_generic
from raywarp.core.shade import gi
from raywarp.core.shade.environment import envmap
from raywarp.core.shade.gi import cube as gi_cube
from raywarp.core.shade.materials import brdf
from raywarp.core.shade.materials.material import Lobes

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


@wp.func
def specular_occlusion(
  # In:
  nov: float,
  ao: float,
  alpha: float,
) -> float:
  """Specular occlusion of an ambient occlusion `ao` at roughness `alpha` (Lagarde & de Rousiers
  2014)."""
  if ao >= 0.9999:
    return 1.0
  e = wp.exp((-16.0 * alpha - 1.0) * wp.static(0.6931471805599453))
  return wp.clamp(wp.exp(e * wp.log(wp.max(nov + ao, 1.0e-6))) - 1.0 + ao, 0.0, 1.0)


@wp.func
def multi_bounce_ao(
  # In:
  ao: float,
  albedo: wp.vec3,
) -> wp.vec3:
  """Jimenez et al. (2016) / Filament multi-bounce diffuse ambient occlusion: restores chromatic
  inter-reflection inside crevices from single-bounce `ao` and surface `albedo`."""
  a = albedo * 2.0404 - wp.vec3(0.3324)
  b = albedo * (-4.7951) + wp.vec3(0.6417)
  c = albedo * 2.7552 + wp.vec3(0.6903)
  mb = wp.cw_mul(wp.cw_mul(a * ao + b, wp.vec3(ao)) + c, wp.vec3(ao))
  return wp.vec3(
    wp.clamp(wp.max(ao, mb[0]), 0.0, 1.0),
    wp.clamp(wp.max(ao, mb[1]), 0.0, 1.0),
    wp.clamp(wp.max(ao, mb[2]), 0.0, 1.0),
  )


@wp.func(inline=True)
@device_generic
def macro_specular_ao_tex[E: EnvFields](
  # Model:
  env: E,
  # In:
  q: wp.vec3,
  normal: wp.vec3,
  view: wp.vec3,
) -> float:
  """Fast 2-fetch HW-3D directional macro occlusion (0-1) at precomputed cube texel coordinates
  `q` along `R = reflect(-view, normal)` (zero `svopp`/`walls` loads, zero uint8 fallback)."""
  if (env.params.lighting_flags & wp.static(kernel_structs.FLAG_DIR_SPEC_AO)) == 0:
    return 1.0
  if env.gi.cube.has_ao_tex == 0:
    return 1.0
  r = normal * (2.0 * wp.dot(view, normal)) - view
  return gi_cube.directional_ao_tex(env.gi.cube, q, r)


@wp.func(inline=True)
@device_generic
def prefiltered_at[E: EnvFields](
  # Model:
  env: E,
  # In:
  e: int,
  yaw: float,
  view: wp.vec3,
  normal: wp.vec3,
  alpha: float,
  perceptual_roughness: float,
  spread: float,
) -> wp.vec3:
  """Prefiltered radiance of environment map `e` (rotated by `yaw`, unscaled) along the GGX
  lobe's dominant direction."""
  dominant = brdf.dominant_direction(view, normal, alpha)
  return envmap.sample_specular(env.env_radiance[e], env.env_prefiltered[e], dominant, yaw, perceptual_roughness, spread)


@wp.func
def horizon_fade(
  # In:
  view: wp.vec3,
  normal: wp.vec3,
  outward: wp.vec3,
) -> float:
  """Filament's specular horizon occlusion (listing 39): min(1 + r . n_g, 1)², r the reflection
  of the view about the (mapped) `normal`, n_g the geometric normal `outward`: a mapped normal's
  reflection below the surface fades instead of fetching the environment under it."""
  r = normal * (2.0 * wp.dot(view, normal)) - view
  h = wp.clamp(1.0 + wp.dot(r, outward), 0.0, 1.0)
  return h * h


@wp.func
@device_generic
def display_exposure[E: EnvFields](
  # Model:
  env: E,
  # In:
  worldid: int,
) -> float:
  """The exposure that the display-relative fill (`lighting.fill`) is relative to: under
  automatic exposure camera 0's metered exposure (`EnvironmentArrays.view_exposure`), 0 before the
  world's first metering (no fill on that frame: relative to the reference exposure, a scene in
  physical units got a fill hundreds of times too bright, which the meter then exposed for); else
  the world's manual exposure."""
  n = env.view_exposure.shape[0]
  if n > 0:
    return env.view_exposure[worldid % n]
  return exposure_at(env.exposure, worldid)


@wp.func
@device_generic
def open_sky[E: EnvFields](
  # Model:
  env: E,
  # In:
  worldid: int,
  point: wp.vec3,
  normal: wp.vec3,
  probes: wp.vec4,
) -> wp.vec4:
  """The GI lookup `probes` (E / pi, sky visibility) at `point`, faded beyond the probe box to the
  environment's unoccluded irradiance (what a probe ray's miss returns; `gi.beyond`), for receivers
  facing up (+z, the environment's up) by the normal's z: a ground plane past the scene's objects
  hardly sees them, but the lookup clamps to the box's boundary texels, which hold their bounce
  light and shade. A receiver facing down or sideways keeps the lookup: below the horizon a probe
  ray meets the ground, not the environment's lower half (the moving parts of a robot are outside
  the box of the static geometry, their undersides lit by the floor)."""
  fade = gi.beyond(env.gi, point, env.gi.inv_fade) * wp.max(normal[2], 0.0)
  if fade <= 0.0:
    return probes
  e, yaw, scale = kernel_structs.env_lookup(env, worldid)
  sky = envmap.eval_sh9(env.env_maps, e, envmap.rotate_yaw(normal, -yaw)) * scale
  return probes + (wp.vec4(sky[0], sky[1], sky[2], 1.0) - probes) * fade


@wp.func(inline=True)
@device_generic
def open_ground[E: EnvFields](
  # Model:
  env: E,
  # In:
  point: wp.vec3,
  normal: wp.vec3,
  probes: wp.vec4,
  fill: wp.vec3,
) -> wp.vec4:
  """`open_sky` without an environment: the lookup's light faded to the ambient `fill`, past a box
  derived from the scene only (`Volume.open_fade`): a given one may end inside a room."""
  fade = gi.beyond(env.gi, point, env.gi.open_fade) * wp.max(normal[2], 0.0)
  return wp.vec4(
    probes[0] + (fill[0] - probes[0]) * fade,
    probes[1] + (fill[1] - probes[1]) * fade,
    probes[2] + (fill[2] - probes[2]) * fade,
    probes[3],
  )


@wp.func(inline=True)
@device_generic
def gi_bounce_radiance[E: EnvFields](
  # In:
  env: E,
  worldid: int,
  normal: wp.vec3,
  probes: wp.vec4,
) -> wp.vec3:
  """Indirect GI bounce radiance extracted from `probes[0..2]` by subtracting the unoccluded sky
  irradiance already integrated inside the probe lookup.

  Accounts for upper/lower hemisphere sky asymmetry (`sky_down` vs `sky_sh`) when ground geometry
  occludes the dark lower hemisphere while the bright upper sky remains unoccluded: reduces
  identically to `sky_sh * probes[3]` on uniform skies (exact white furnace) and `0` in closed
  rooms (`probes[3] == 0`), eliminating spurious diffuse sky wash on rough/brushed metals."""
  raw = wp.vec3(probes[0], probes[1], probes[2])
  v_sky = probes[3]
  if v_sky <= 0.0:
    return raw
  e, yaw, scale = kernel_structs.env_lookup(env, worldid)
  sky_sh = envmap.eval_sh9(env.env_maps, e, envmap.rotate_yaw(normal, -yaw)) * scale
  sky_down = envmap.eval_sh9(env.env_maps, e, wp.vec3(0.0, 0.0, -1.0)) * scale
  f_up = 0.5 * (1.0 + wp.clamp(normal[2], -1.0, 1.0))
  f_down = 1.0 - f_up
  low_sky = wp.min(sky_sh, sky_down)
  if v_sky <= f_up:
    sky_in = (sky_sh - low_sky * f_down) * (v_sky / wp.max(f_up, 1.0e-4))
  else:
    sky_in = sky_sh - low_sky * (1.0 - v_sky)
  sky_in = wp.max(sky_in, sky_sh * v_sky)
  return wp.max(raw - sky_in, wp.vec3(0.0))


@wp.func
def base_ambient(
  # In:
  lobes: Lobes,
  irradiance: wp.vec3,
  specular: wp.vec3,
) -> wp.vec3:
  """The base lobes' ambient radiance: the diffuse albedo times the irradiance plus the specular
  albedo times the specular radiance (both already occluded). A wrapped cloth's is Lambert's: its
  direct wrap is energy-normalised under uniform light, which the irradiance already is."""
  return wp.cw_mul(irradiance, lobes.diffuse_color) + wp.cw_mul(specular, wp.cw_mul(lobes.spec_albedo, lobes.energy_comp))
