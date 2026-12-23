"""The indirect light of a scene with more lamps than a probe ray's hit can trace."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.kernels import wf_gi
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.trace.optix.gi_rays import ProbeTracer
from raywarp.scene import LightKind

_CUDA = pytest.param("cuda:0", marks=pytest.mark.skipif(not wp.is_cuda_available(), reason="OptiX needs CUDA"))
_SIDE = 15


def _at(x: float, y: float, z: float) -> np.ndarray:
  """The frame of a thing at (x, y, z)."""
  return np.array([[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z]], np.float64)


def _irradiance(device: str, *, unsorted: bool) -> tuple[np.ndarray, int]:
  """The probes' light in a room of _SIDE^2 lamps behind and before a wall, and the most shadow
  rays a hit queues. `unsorted`: without the light grid, and a far
  stronger lamp after all the others."""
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
    b.add_instance("box", material=grey, size=size, xform=_at(*pos))
  at: list[float] = np.linspace(-3.6, 3.6, _SIDE).tolist()
  for i in range(_SIDE * _SIDE):
    b.add_light(
      rw.Light(
        kind=LightKind.SPHERE,
        radius=0.02,
        xform=_at(at[i % _SIDE], at[i // _SIDE], 1.5 + 0.4 * (i % 3)),
        intensity=1000.0 * (1 + i % 7),
      )
    )
  if unsorted:
    b.add_light(rw.Light(kind=LightKind.SPHERE, radius=0.02, xform=_at(2.2, 1.1, 2.4), intensity=6.0e5))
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
      "lighting.light_grid": not unsorted,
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
    light = gi.struct.irradiance.numpy()[..., :3].astype(np.float64)
  return light, max(most)


@pytest.mark.parametrize("unsorted", [False, True])
@pytest.mark.parametrize("device", ["cpu", _CUDA])
def test_a_long_light_list_is_drawn_from_without_changing_the_light(
  device: str, monkeypatch: pytest.MonkeyPatch, *, unsorted: bool
) -> None:
  """With hundreds of lamps in reach a hit traces a bounded number of shadow rays, and the probes
  hold the same light as with a ray for every lamp."""
  drawn, most = _irradiance(device, unsorted=unsorted)
  assert most == wf_gi.EXACT_LIGHTS < _SIDE * _SIDE
  made = (wf_gi.make_shade_layer, wf_gi._make_light_hit)
  monkeypatch.setattr(wf_gi, "EXACT_LIGHTS", _SIDE * _SIDE + 1)
  for f in made:
    f.cache_clear()
  try:
    exact, _ = _irradiance(device, unsorted=unsorted)
  finally:
    for f in made:
      f.cache_clear()
  assert drawn.mean() == pytest.approx(exact.mean(), rel=0.01)
  error = np.abs(drawn - exact)
  assert error.mean() < 0.03 * exact.mean()
  assert error.max() < 0.5 * exact.mean()
