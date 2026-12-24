"""Helpers that the post-processing passes share: a launch's cameras and worlds, the HDR image."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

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


class CameraLaunch(NamedTuple):
  """One launch over whole images: the kernels' `cam` (`unit_camera`), the first camera it covers,
  and its rows per launch unit."""

  cam: int
  first: int
  rows: int


def camera_launches(sizes: Sequence[tuple[int, int]]) -> list[CameraLaunch]:
  """The launches that cover the images of cameras of `sizes`: one for all if they are of one size,
  else one each."""
  ncam = len(sizes)
  if ncam >= 2 and len(set(sizes)) == 1:
    return [CameraLaunch(-ncam, 0, ncam)]
  return [CameraLaunch(cam, cam, 1) for cam in range(ncam)]


@wp.func(inline=True)
def unit_camera(
  # In:
  row: int,
  cam: int,
) -> tuple[int, int]:
  """(launch unit, camera) of launch row `row` (`camera_launches`): `cam` >= 0: that camera, a row
  per unit; `cam` = -ncam: all cameras, `ncam` rows per unit."""
  if cam >= 0:
    return row, cam
  unit = row // -cam
  return unit, row + unit * cam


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
