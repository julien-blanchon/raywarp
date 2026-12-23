"""Caches keyed by an object hold it: the next object, at the address of a freed one, is another."""

from __future__ import annotations

import warp as wp

from raywarp._base.identity import Same
from raywarp.core.kernels.wf_common import WavefrontGeo
from raywarp.core.trace.optix.gi_rays import ProbeTracer
from raywarp.core.trace.optix.thin_optix import OptixThinTracer


class _Object:
  """An object whose memory Python gives to the next one at once."""


def test_same_is_equal_to_its_own_object_only() -> None:
  a = _Object()
  assert Same(a) == Same(a) and hash(Same(a)) == hash(Same(a))
  assert Same(a) != Same(_Object()) and Same([]) != Same([])


def test_launch_geometry_follows_each_new_geometry() -> None:
  """A geometry made after the last one was freed gets its own launch parameters."""
  tracer = object.__new__(OptixThinTracer)
  tracer._thin_geo_cache = None
  for k in range(50):
    geo = WavefrontGeo()
    geo.instance_color = wp.full((1, 1), wp.vec4(float(k)), dtype=wp.vec4, device="cpu")
    thin = tracer._thin_geo(geo)
    assert thin.instance_color.numpy()[0, 0, 0] == k
    assert tracer._thin_geo(geo) is thin
    del geo, thin


def test_probe_rays_build_the_structures_of_each_new_frame() -> None:
  """A frame made after the last one was freed is written into the structures the rays hit."""
  built: list[int] = []
  rays = object.__new__(ProbeTracer)
  rays._prepare_structures = lambda _frame, _colors: built.append(1)
  rays._last_prepared = None
  colors = wp.zeros((1, 1), dtype=wp.vec4, device="cpu")
  for _ in range(50):
    frame = _Object()
    rays._ensure_structures(frame, colors)  # pyrefly: ignore[bad-argument-type]  # any object
    rays._ensure_structures(frame, colors)  # pyrefly: ignore[bad-argument-type]
    del frame
  assert len(built) == 50
