"""Shared inline device helpers for post-processing kernels (`display`, `aa`)."""

from __future__ import annotations

import warp as wp

from raywarp.core.kernels.abi.output_layout import OUT_HDR, OUT_HDR_SQRT, OUT_HDR_WIDE
from raywarp.core.kernels.abi.structs import OutputArrays, vec3h_steps, vec3hs, vec3s
from raywarp.core.kernels.abi.toggles import out_half, out_on

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


@wp.func(inline=True)
def unit_world(
  # In:
  worlds: wp.array1d[int],
  unit: int,
) -> int:
  """The world of launch unit `unit` (-1: a hole in the active list; empty: `unit`)."""
  if worlds.shape[0] == 0:
    return unit
  return worlds[unit]


@wp.func(inline=True)
def read_hdr(
  # In:
  out: OutputArrays,
  w: int,
  adr: int,
) -> wp.vec3:
  """Reads linear HDR radiance from `out` (float32, float16, or sqrt16)."""
  if out_on(out.bits, wp.static(OUT_HDR_SQRT)):
    step = 1 + int(out_on(out.bits, wp.static(OUT_HDR_WIDE)))
    s = wp.vec3(vec3h_steps(out, out.table.hdr, step)[w, adr * step])
    return wp.cw_mul(s, s)
  if out_half(out.half, wp.static(OUT_HDR)):
    return wp.vec3(vec3hs(out, out.table.hdr)[w, adr])
  return vec3s(out, out.table.hdr)[w, adr]
