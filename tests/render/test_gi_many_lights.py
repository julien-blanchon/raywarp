"""The indirect light of a scene with more lamps than a probe ray's hit can trace."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from fixtures.poses import at

import raywarp as rw
from raywarp.core.kernels import wf_gi
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.trace.optix.gi_rays import ProbeTracer
from raywarp.scene import LightKind

_CUDA = pytest.param("cuda:0", marks=pytest.mark.skipif(not wp.is_cuda_available(), reason="OptiX needs CUDA"))
_SIDE = 15


def _irradiance(device: str, *, last: str) -> tuple[np.ndarray, int]:
  """The light of the probes in a room of _SIDE^2 lamps behind and before a wall, and the most
  shadow rays a hit queues. `last`: a far stronger light after all the others, without the light
  grid: a "lamp", or a "sun" that the ceiling hides."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.7, 0.6, 0.5)))
  for pos, size in (
    ((0, 0, -0.1), (4, 4, 0.1)),
    ((0, 0, 3.1), (4, 4, 0.1)),
    ((4.1, 0, 1.5), (0.1, 4, 1.7)),
    ((-4.1, 0, 1.5), (0.1, 4, 1.7)),
    ((0, 4.1, 1.5), (4.2, 0.1, 1.7)),
    ((0, -4.1, 1.5), (4.2, 0.1, 1.7)),
    ((0.5, 0, 1.0), (0.1, 3, 1.0)),
  ):
    b.add_instance("box", material=grey, size=size, xform=at(pos))
  places: list[float] = np.linspace(-3.6, 3.6, _SIDE).tolist()
  for i in range(_SIDE * _SIDE):
    b.add_light(
      rw.Light(
        kind=LightKind.SPHERE,
        radius=0.02,
        xform=at((places[i % _SIDE], places[i // _SIDE], 1.5 + 0.4 * (i % 3))),
        intensity=1000.0 * (1 + i % 7),
      )
    )
  if last == "sun":
    b.add_light(rw.Light(kind=LightKind.DISTANT, intensity=1.0e5))
  elif last == "lamp":
    b.add_light(rw.Light(kind=LightKind.SPHERE, radius=0.02, xform=at((2.2, 1.1, 2.4)), intensity=6.0e5))
  most: list[int] = []
  probe = ProbeTracer.probe

  def watched(self: ProbeTracer, *args: object, **kwargs: object) -> None:
    most.append(self._per_hit)
    probe(self, *args, **kwargs)  # pyrefly: ignore[bad-argument-type]

  settings = rw.RenderSettings().replace(
    {
      "gi.enabled": True,
      "gi.spacing": 1.0,
      "gi.rays": 64,
      "lighting.light_grid": not last,
      "performance.traversal": "software" if device == "cpu" else "optix",
    }
  )
  with (
    pytest.MonkeyPatch.context() as patch,
    rw.Renderer(
      rw.upload(b.build(), device), nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(8, 8), settings=settings
    ) as r,
  ):
    patch.setattr(ProbeTracer, "probe", watched)
    patch.setattr(bake_cache, "load", lambda _: None)
    r.render()
    gi = r._baked.gi
    assert gi is not None
    cell = np.indices(gi.counts[::-1]).reshape(3, -1)[::-1].T
    x, y, z = (np.asarray(gi.struct.origin) + cell * gi.spacing + gi.struct.offset.numpy()).T
    inside = (np.abs(x) < 4) & (np.abs(y) < 4) & (z > 0) & (z < 3)
    light = gi.struct.irradiance.numpy()[inside, :, :3].astype(np.float64)
  return light, max(most)


@pytest.mark.parametrize("last", ["", "lamp", "sun"])
@pytest.mark.parametrize("device", ["cpu", _CUDA])
def test_a_long_light_list_is_drawn_from_without_changing_the_light(
  device: str, monkeypatch: pytest.MonkeyPatch, *, last: str
) -> None:
  """With hundreds of lamps in reach a hit traces a bounded number of shadow rays, and the probes
  hold the same light as with a ray for every lamp. A sun is always traced: drawn in place of
  lamps, one that the ceiling hides would take their light."""
  drawn, most = _irradiance(device, last=last)
  assert most == wf_gi.EXACT_LIGHTS < _SIDE * _SIDE
  made = (wf_gi.make_shade_layer, wf_gi._make_light_hit)
  monkeypatch.setattr(wf_gi, "EXACT_LIGHTS", _SIDE * _SIDE + 1)
  for f in made:
    f.cache_clear()
  try:
    exact, _ = _irradiance(device, last=last)
  finally:
    for f in made:
      f.cache_clear()
  assert drawn.mean() == pytest.approx(exact.mean(), rel=0.01)
  error = np.abs(drawn - exact)
  assert error.mean() < (0.006 if last else 0.03) * exact.mean()
  assert error.max() < 0.5 * exact.mean()
