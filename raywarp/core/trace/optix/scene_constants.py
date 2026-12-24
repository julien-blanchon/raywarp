"""The launch parameters that `performance.scene_compile` compiles into the pixel programs."""

from __future__ import annotations

import ctypes
import functools
import sys
from collections.abc import Generator
from typing import Final

from raywarp._base.warp_structs import struct_mirror
from raywarp.core.pipeline.platform.launches import struct_bytes

# The scene, and the switches of its settings.
_COMPILED: Final = (
  *("geo.", "lit.", "env.bits", "env.params.max_layers", "env.params.skip_display", "env.params.lighting_flags"),
  *("env.params.rt.", "out.bits", "out.half", "trace_flags", "cam_model", "spp", "soft_filter"),
)
# Of these, what changes live: numbers of the settings, the lamps in view, the lamp grid.
_READ: Final = (
  *("geo.rt.shadow_samples", "geo.rt.sun_disc", "geo.rt.anisotropy", "geo.cut.texture_taps", "geo.cut.mip_coverage"),
  *("lit.nvisible", "lit.grid_"),
)


def scene_constants(params: object) -> tuple[tuple[int, str], ...]:
  """(byte offset, hex bytes) of the parts of the launch parameters `params` that are constants for
  this scene and its settings: its features, and the sizes of its tables. No address is one."""
  raw = struct_bytes(params)
  return _announced(tuple((start, raw[start:end].hex()) for start, end in _parts(type(struct_mirror(params)))))


@functools.cache
def _announced(constants: tuple[tuple[int, str], ...]) -> tuple[tuple[int, str], ...]:
  """`constants`; says on stderr, the first time, that the programs with them compile."""
  print(
    "raywarp: performance.scene_compile compiles the pixel programs for this scene: "
    "the frame waits some seconds, unless the driver kept them...",
    file=sys.stderr,
    flush=True,
  )
  return constants


@functools.cache
def _parts(struct: type[ctypes.Structure]) -> tuple[tuple[int, int], ...]:
  """The (start, end) bytes of the constants, neighbours joined."""
  parts: list[tuple[int, int]] = []
  for name, start, end in _values(struct, 0, ""):
    if name.startswith(_COMPILED) and not name.startswith(_READ):
      if parts and parts[-1][1] == start:
        start = parts.pop()[0]
      parts.append((start, end))
  return tuple(parts)


def _values(struct: type[ctypes.Structure], base: int, path: str) -> Generator[tuple[str, int, int]]:
  """(name, start, end) of each value in `struct` that is no address."""
  for name, kind, *_ in struct._fields_:
    start = base + getattr(struct, name).offset
    if issubclass(kind, ctypes.Structure):
      yield from _values(kind, start, f"{path}{name}.")
    elif kind is not ctypes.c_uint64:  # the type of Warp's array pointers, texture handles and BVH ids
      yield path + name, start, start + ctypes.sizeof(kind)
