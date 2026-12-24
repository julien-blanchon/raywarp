"""Area lights below the horizon of a surface give it no light."""

from typing import Literal

import numpy as np
import pytest
import warp as wp

from raywarp.core.shade.environment.ibl import dfg_texture
from raywarp.core.shade.lights import area, ltc, punctual
from raywarp.core.shade.lights.area import AreaLight, local_shape, shape_integral
from raywarp.core.shade.lights.ltc import Frame
from raywarp.core.shade.materials import material

_frame = ltc.make_frame_func(clearcoat=True)
_lobes = material.make_shading_lobes(clearcoat=True, specular_layers=False)
_coated = area.make_eval_area_light(clearcoat=True)
_plain = area.make_eval_area_light(clearcoat=False)


@wp.func
def form_factor(
  # Model:
  light: AreaLight,
  # In:
  point: wp.vec3,
  m: wp.mat33,
  fr: Frame,
) -> float:
  """Clamped-cosine integral of the light through the LTC M^-1 `m` (local frame `fr`)."""
  return shape_integral(local_shape(light, point, fr), m)


@wp.kernel
def _support(
  # Model:
  emitters: wp.array[area.AreaLight],
  # Out:
  visible: wp.array[int],
):
  i = wp.tid()
  visible[i] = int(area.above_horizon(emitters[i], wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0)))


@wp.kernel
def _evaluate(
  # Model:
  lit: punctual.Lights,
  dfg: wp.Texture2D,
  emitters: wp.array[area.AreaLight],
  # In:
  roughness: float,
  nov: float,
  # Out:
  out: wp.array2d[float],
):
  i = wp.tid()
  a = emitters[i]
  s = material.Surface()
  s.base_color = wp.vec3(0.6)
  s.alpha = 1.0
  s.perceptual_roughness = roughness
  s.reflectance = 0.5
  s.occlusion = 1.0
  s.f90 = wp.vec3(1.0)
  s.clearcoat = 0.5
  s.clearcoat_roughness = roughness
  lobes = _lobes(dfg, s, nov)
  n = wp.vec3(0.0, 0.0, 1.0)
  view = wp.vec3(wp.sqrt(1.0 - nov * nov), 0.0, nov)
  fr = _frame(lit, lobes, n, view, nov)
  p = wp.vec3(0.0)
  diffuse = form_factor(a, p, wp.identity(3, dtype=float), fr)
  out[i, 0] = _plain(a, fr, lobes, p)[0]
  out[i, 1] = _coated(a, fr, lobes, p)[0]
  out[i, 2] = diffuse


def _emitter(shape: int, z: float, vertical: bool = True) -> area.AreaLight:
  a = area.AreaLight()
  a.shape = shape
  a.center = wp.vec3(-1.0, 0.0, z)
  a.normal = wp.vec3(1.0, 0.0, 0.0) if vertical else wp.vec3(0.0, 0.0, 1.0)
  a.axis_x = wp.vec3(0.0, 0.0, 1.0) if vertical else wp.vec3(1.0, 0.0, 0.0)
  a.axis_y = wp.vec3(0.0, -1.0, 0.0) if vertical else wp.vec3(0.0, 1.0, 0.0)
  a.half = wp.vec2(0.5, 0.3)
  a.radius = 0.25
  a.radiance = wp.vec3(1.0)
  a.range = 1000.0
  return a


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request: pytest.FixtureRequest) -> wp.Device:
  name = str(request.param)
  if name != "cpu" and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  return wp.get_device(name)


def test_shape_support_below_tangent_crossing(device: wp.Device) -> None:
  # Analytic support of unit-normal horizontal/vertical primitives. Tangency has zero measure.
  shapes = (area.SHAPE_RECT, area.SHAPE_DISK, area.SHAPE_SPHERE, area.SHAPE_TUBE)
  emitters: list[area.AreaLight] = []
  expected: list[int] = []
  for vertical, extents in ((True, (0.5, 0.25, 0.25, 0.5)), (False, (0.0, 0.0, 0.25, 0.25))):
    for shape, extent in zip(shapes, extents, strict=True):
      for offset in (-0.125, 0.0, 0.125):
        emitters.append(_emitter(shape, -extent + offset, vertical))
        expected.append(int(offset > 0))
  # Oblique axes exercise projected disk/cylinder radii, not just axis-aligned extents.
  # The emitter's x axis has z=.8, so radial cylinder support is .25*.6.
  for shape, extent in zip(shapes, (0.4, 0.2, 0.25, 0.55), strict=True):
    for offset in (-0.125, 0.125):
      a = _emitter(shape, -extent + offset)
      a.axis_x = wp.vec3(0.6, 0.0, 0.8)
      a.axis_y = wp.vec3(0.0, -1.0, 0.0)
      a.normal = wp.vec3(0.8, 0.0, -0.6)
      emitters.append(a)
      expected.append(int(offset > 0))
  result = wp.zeros(len(emitters), dtype=int, device=device)
  wp.launch(_support, len(emitters), inputs=[wp.array(emitters, dtype=area.AreaLight, device=device), result], device=device)
  np.testing.assert_array_equal(result.numpy(), expected)


def _values(emitters: list[area.AreaLight], device: wp.Device) -> np.ndarray[tuple[int, Literal[3]], np.dtype[np.float32]]:
  lit = punctual.Lights()
  lit.ltc_minv, lit.ltc_mag = ltc.ltc_textures(device)
  result: wp.array[wp.float32, [int, 3]] = wp.zeros((len(emitters), 3), dtype=wp.float32, device=device)
  wp.launch(
    _evaluate,
    len(emitters),
    inputs=[lit, dfg_texture(device), wp.array(emitters, dtype=area.AreaLight, device=device), 0.25, 1.0 / 17.0, result],
    device=device,
  )
  return np.asarray(result.numpy(), dtype=np.float32).reshape((-1, 3))


def test_a_light_below_the_horizon_gives_nothing(device: wp.Device) -> None:
  """The fitted lobes reach below the horizon: without the test of the shape, a glossy or coated
  surface shows the light. The same lights above it do light the surface."""
  below = [_emitter(area.SHAPE_RECT, -0.1, False), _emitter(area.SHAPE_DISK, -0.1, False)]
  below += [_emitter(shape, -0.625) for shape in (area.SHAPE_SPHERE, area.SHAPE_TUBE)]
  above = [_emitter(shape, 1.0) for shape in (area.SHAPE_RECT, area.SHAPE_DISK, area.SHAPE_SPHERE, area.SHAPE_TUBE)]
  values = _values(below + above, device)
  np.testing.assert_array_equal(values[: len(below), :2], 0.0)
  np.testing.assert_array_equal(values[:2, 2], 0.0)
  assert (values[len(below) :] > 0.0).all()
