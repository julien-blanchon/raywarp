"""The hot light record (`punctual.LightHot`) evaluates every light form bit for bit like
`Light`."""

from __future__ import annotations

import numpy as np
import warp as wp

from raywarp.core.shade.lights import grid, pack, punctual
from raywarp.core.shade.lights.punctual import Light, Lights

_TYPES = (punctual.LIGHT_SPOT, punctual.LIGHT_DIRECTIONAL, punctual.LIGHT_POINT, punctual.LIGHT_COSINE, punctual.LIGHT_TUBE)


def _records(n: int, rng: np.random.Generator) -> list[Light]:
  """`n` packed lights of every type: classic polynomials or none, cones or none, some off."""
  out = []
  for i in range(n):
    light = Light()
    light.type = _TYPES[i % len(_TYPES)]
    light.active = rng.random() > 0.2
    light.cast_shadow = rng.random() > 0.5
    light.pos = wp.vec3(*rng.uniform(-3.0, 3.0, 3))
    light.dir = wp.normalize(wp.vec3(*rng.normal(size=3)))
    light.color = wp.vec3(*rng.uniform(0.1, 1.0, 3))
    light.intensity = float(rng.uniform(1.0, 500.0))
    light.color_intensity = light.color * light.intensity
    light.range = float(rng.choice([0.0, rng.uniform(1.0, 8.0)]))
    light.inv_range_sq = 1.0 / (light.range * light.range) if light.range > 0.0 else -1.0
    light.attenuation = wp.vec3(1.0, 0.0, 0.0) if rng.random() < 0.5 else wp.vec3(*rng.uniform(0.0, 0.5, 3))
    coned = rng.random() < 0.5
    light.cos_outer = float(np.cos(rng.uniform(0.3, 1.4))) if coned else punctual.NO_CONE
    light.cone_start = float(rng.uniform(0.0, 0.3))
    light.cos_inner = float(np.cos(light.cone_start)) if coned else 1.0
    light.cone_scale = float(rng.uniform(1.0, 10.0))
    out.append(light)
  return out


@wp.kernel
def _both(
  lit: Lights,
  points: wp.array[wp.vec3],
  full: wp.array2d[wp.vec3],
  hot: wp.array2d[wp.vec3],
):
  """(scale x NoL-free direction sum) of every light at every point, both records, spot on."""
  p, li = wp.tid()
  point = points[p]
  l, dist, scale = punctual.eval_light(punctual.fetch(lit, 0, li), True, point, lit.falloff_floor)
  full[p, li] = scale + l * dist
  h = punctual.fetch_hot(lit, 0, li)
  l2, dist2, scale2 = punctual.eval_hot(lit, 0, li, h, True, point)
  hot[p, li] = scale2 + l2 * dist2


def _lights_struct(records: list[Light]) -> Lights:
  """A one-row light struct over `records` with its hot records."""
  lit = Lights()
  lit.lights = wp.array(records, dtype=Light, device="cpu").reshape((1, len(records)))
  lit.hot = pack.hot_records(lit.lights)
  lit.nlight = len(records)
  lit.falloff_floor = punctual.falloff_floor(1.0)
  return lit


def test_eval_hot_matches_eval_light_bitwise() -> None:
  """Every type, classic polynomial, cone, range and off light: identical bits."""
  rng = np.random.default_rng(7)
  lit = _lights_struct(_records(60, rng))
  points = wp.array(rng.uniform(-4.0, 4.0, (200, 3)).astype(np.float32), dtype=wp.vec3, device="cpu")
  full = wp.zeros((200, 60), dtype=wp.vec3, device="cpu")
  hot = wp.zeros((200, 60), dtype=wp.vec3, device="cpu")
  wp.launch(_both, dim=(200, 60), inputs=[lit, points], outputs=[full, hot], device="cpu")
  np.testing.assert_array_equal(full.numpy().view(np.uint32), hot.numpy().view(np.uint32))


def test_grid_cells_list_strongest_first() -> None:
  """Each cell's lights: suns first, then by luminance over squared distance from its centre,
  ties in light order; the cell grouping and membership are unchanged."""
  records = []
  for pos, intensity, ltype in (
    ((0.5, 0.5, 0.5), 1.0, punctual.LIGHT_POINT),  # weak, in cell 0
    ((3.5, 0.5, 0.5), 50.0, punctual.LIGHT_POINT),  # strong, in cell 3
    ((0.0, 0.0, 9.0), 2.0, punctual.LIGHT_DIRECTIONAL),
    ((3.5, 0.5, 0.5), 50.0, punctual.LIGHT_POINT),  # a tie with light 1
  ):
    light = Light()
    light.type, light.pos, light.intensity, light.color = ltype, wp.vec3(*pos), intensity, wp.vec3(1.0)
    records.append(light)
  lit = _lights_struct(records)
  mask = np.array(
    [[True, True, True, True], [False, False, False, False], [False, True, False, False], [True, True, False, True]]
  )
  pairs = grid._pairs(mask, lit, lo=np.zeros(3), cell=1.0, dims=[4, 1, 1])
  ids = grid._strongest_first(pairs, np.ones(len(pairs.ids), bool))
  # Cell 0: the sun, then 50 / 3^2 (lights 1, 3: a tie, light order) before 1 / 1 (light 0).
  np.testing.assert_array_equal(ids, [2, 1, 3, 0, 1, 1, 3, 0])
