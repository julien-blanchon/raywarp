"""The versions of the pixel programs: which one a scene runs.

A pixel program is compiled several times, each time without the code of some features. The lists
here are all there is, and `raywarp warmup` compiles them all. A scene runs the first version of the
list, smallest first, that holds every feature it uses. The last one holds everything.
"""

from __future__ import annotations

import ctypes
import dataclasses
import functools
import itertools
from collections.abc import Mapping
from typing import Final, final

from raywarp._base.warp_structs import struct_mirror
from raywarp.core.kernels.abi import output_layout as out
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.wf_common import (
  THIN_ALPHA_CUTOUT,
  THIN_BOX,
  THIN_LEAVE_GLASS,
  THIN_PLANES,
  THIN_REFLECT,
  THIN_SHARED,
  THIN_SHARED_VISIBLE,
  THIN_TINTED_SHADOWS,
  THIN_TRANSLUCENT_SHADOWS,
  THIN_TWO_SIDED,
  THIN_WORLD,
  THIN_WORLD_UV,
)
from raywarp.core.pipeline.platform.device import optix_rich_max_registers
from raywarp.core.trace.optix.device import thin_fast_rich_programs as rich
from raywarp.core.trace.optix.device.thin_fast_common import FAST_FLEX, bound_layout_of
from raywarp.core.trace.optix.device.thin_fast_rich_programs import Kinds
from raywarp.core.trace.optix.pixel_sets import GLASS, OPAQUE, SHADOW, SHADOW_READS

# What a scene or a setting may use, and its bits in the launch parameters. Every version handles
# the bits that are in no feature.
FEATURES: Final[Mapping[str, Kinds]] = {
  # Lights.
  "ies": Kinds(build=toggles.CLASS_IES),
  "area": Kinds(build=toggles.CLASS_AREA),
  "spot": Kinds(build=toggles.SCENE_SPOT),
  "headlight": Kinds(build=toggles.CLASS_HEADLIGHT, switches=toggles.HEADLIGHT),
  "grid": Kinds(build=toggles.CLASS_CULLING, trace=rich.RICH_LIGHT_GRID),
  "panels": Kinds(trace=rich.RICH_LIGHT_PANELS, switches=toggles.LIGHT_PANELS),
  "visible": Kinds(build=toggles.SCENE_VISIBLE_LIGHTS, trace=rich.RICH_VISIBLE_LIGHTS),
  "ranking": Kinds(ranked=-1),
  "cap": Kinds(trace=rich.RICH_LIGHT_CAP),
  "linking": Kinds(trace=rich.RICH_LIGHT_LINKING),
  "budget": Kinds(casters=-1),
  "soft": Kinds(trace=rich.RICH_SOFT_SHADOWS, filtered=-1),
  "envlit": Kinds(build=toggles.SETTING_ENV_LIT, switches=toggles.ENV_LIT),
  "sky": Kinds(switches=toggles.ENV_BACKGROUND),
  "fog": Kinds(build2=toggles.FOG, switches=toggles.FOG),
  # Materials.
  "coat": Kinds(build=toggles.CLASS_COAT, trace=rich.RICH_COATED),
  "layers": Kinds(build=toggles.CLASS_LAYERS | toggles.CLASS_LAYER_MAPS),
  "anisotropy": Kinds(build2=toggles.LAYER_ANISOTROPY),
  "fuzz": Kinds(build2=toggles.LAYER_FUZZ),
  "materials": Kinds(
    build=toggles.CLASS_MATERIALS,
    build2=toggles.MAT_DIFFUSE_ROUGHNESS
    | toggles.MAT_SPECULAR_WEIGHT
    | toggles.MAT_VERTEX_COLORS
    | toggles.MAP_DIFFUSE_ROUGHNESS
    | toggles.SURF_EXT,
  ),
  "unlit": Kinds(build2=toggles.MAT_UNLIT, switches=toggles.UNLIT),
  "reflect": Kinds(trace=THIN_REFLECT),
  "glass": Kinds(
    build=toggles.CLASS_GLASS,
    build2=toggles.TRANSPARENCY | toggles.GLASS_SHAPES | toggles.SURF_TRANSMISSIVE,
    trace=THIN_TRANSLUCENT_SHADOWS | THIN_LEAVE_GLASS | THIN_TINTED_SHADOWS,
    switches=toggles.TRANSLUCENT_SHADOWS | toggles.THIN_TINTED_SHADOWS | toggles.TRANSPARENCY,
  ),
  # Textures.
  "tex": Kinds(build=toggles.CLASS_BASE_MAP, trace=rich.RICH_TEXTURED),
  "maps": Kinds(build=toggles.CLASS_MAPS),
  "normal": Kinds(build2=toggles.MAP_NORMAL),
  "orm": Kinds(build2=toggles.MAP_ORM),
  "emissive": Kinds(build2=toggles.MAP_EMISSIVE),
  "opacity": Kinds(build2=toggles.MAP_OPACITY),
  "horizon": Kinds(build=toggles.SCENE_HORIZON_FADE),
  "cutout": Kinds(trace=THIN_ALPHA_CUTOUT),
  "uv": Kinds(build2=toggles.MAP_UV_SETS | toggles.MAP_WORLD_UV | toggles.MAP_LIVE_UV, trace=THIN_WORLD_UV),
  # Shapes.
  "boxes": Kinds(build=toggles.SHAPE_BOX, trace=THIN_BOX),
  "rounds": Kinds(build=toggles.SHAPE_SPHERE | toggles.SHAPE_CAPSULE),
  "custom": Kinds(build=toggles.SHAPE_CUSTOM),
  "planes": Kinds(build=toggles.GEO_PLANES, trace=THIN_PLANES),
  "flex": Kinds(build=toggles.FLEX | toggles.FLEX_MATERIALS, trace=FAST_FLEX),
  "own": Kinds(build=toggles.GEO_WORLD, trace=THIN_WORLD),
  "shared": Kinds(build=toggles.GEO_SHARED, trace=THIN_SHARED),
  "hidden": Kinds(build=toggles.GEO_VISIBLE | toggles.GEO_SHARED_VISIBLE, trace=THIN_SHARED_VISIBLE),
  "compact": Kinds(build=toggles.GEO_COMPACT),
  "twosided": Kinds(build=toggles.SCENE_TWO_SIDED, trace=THIN_TWO_SIDED),
  # The camera and the outputs beside color, depth and instance ids.
  "lens": Kinds(trace=rich.RICH_RAY_DOF | rich.RICH_ROLLING_SHUTTER, camera=-1),
  "o_light": Kinds(outputs=out.OUT_DIRECT | out.OUT_INDIRECT | out.OUT_SHADOW),
  "o_surface": Kinds(outputs=out.OUT_ALBEDO | out.OUT_NORMAL | out.OUT_ROUGHNESS | out.OUT_METALLIC | out.OUT_EMISSION),
  "o_hits": Kinds(outputs=out.OUT_HITS),
  "o_seg": Kinds(outputs=out.OUT_SEG_SEMANTIC),
  "o_display": Kinds(outputs=out.OUT_DISPLAY | out.OUT_ALPHA),
  "o_other": Kinds(outputs=out.OUT_FLOW_STATUS | out.OUT_DEPTH_RADIAL | out.OUT_MISS_INF | out.OUT_MISS_FAR),
}
_ALL: Final = frozenset(FEATURES)


# The features with much code of their own: a pixel program that holds one needs many registers.
LARGE: Final = frozenset({"area", "grid", "coat", "layers", "glass"})


def _with_and_without(*groups: str) -> tuple[frozenset[str], ...]:
  """Every feature, except those of any choice of `groups`; the most left out first."""
  return tuple(
    _ALL.difference(*(group.split() for group in left_out))
    for n in range(len(groups), -1, -1)
    for left_out in itertools.combinations(groups, n)
  )


def _listed(lines: tuple[str, ...], reads: frozenset[str] = _ALL) -> tuple[frozenset[str], ...]:
  """The features on each line and every one the program does not read; then every feature."""
  return (*(frozenset(line.split()) | (_ALL - reads) for line in lines), _ALL)


# The features each version of a program holds, smallest first.
VERSIONS: Final[Mapping[str, tuple[frozenset[str], ...]]] = {
  rich.RICH_REFL: _listed(OPAQUE),
  rich.RICH_GLASS: _listed(GLASS),
  rich.RICH_SHADOW: _listed(SHADOW, frozenset(SHADOW_READS.split())),
  rich.RICH_BOUNCE: _listed(OPAQUE),
  rich.RICH_GLASS_BOUNCE: _listed(GLASS),
  rich.RICH_GLASS_WALK: _listed(GLASS),
}


@final
@dataclasses.dataclass(frozen=True, slots=True)
class RichVersion:
  """A pixel program as a scene runs it: what it handles, the registers it may use, and the
  constants of the one scene it is for (`scene_constants`; none: any scene)."""

  program: str
  handled: Kinds
  max_registers: int
  constants: tuple[tuple[int, str], ...] = ()


def used_kinds(p: rich.RichLaunchParams) -> Kinds:
  """What the scene and the settings in the launch parameters `p` use."""
  return Kinds(
    build=p.geo.bits | p.geo.cut.bits | p.lit.bits | p.env.bits,
    build2=p.geo.bits2,
    trace=p.trace_flags,
    switches=p.geo.rt.flags | p.env.params.rt.flags,
    outputs=p.out.bits,
    camera=p.cam_model,
    casters=p.geo.rt.budget,
    ranked=p.geo.rt.light_cap | p.geo.rt.hit_light_cap,
    filtered=p.soft_filter,
  )


def used_features(used: Kinds) -> frozenset[str]:
  """The features with a bit in `used`."""
  return frozenset(name for name, bits in FEATURES.items() if any(a & b for a, b in zip(bits, used, strict=True)))


@functools.lru_cache(maxsize=1024)
def rich_version(program: str, used: Kinds, *, arch: int) -> RichVersion:
  """The smallest version of `program` that holds everything in `used`, for a GPU of `arch`."""
  features = used_features(used)
  return _version(program, next(held for held in VERSIONS[program] if features <= held), arch)


def all_versions(arch: int) -> list[RichVersion]:
  """Every version of every pixel program."""
  return [_version(program, held, arch) for program, versions in VERSIONS.items() for held in versions]


def _version(program: str, held: frozenset[str], arch: int) -> RichVersion:
  handled = functools.reduce(Kinds.without, (FEATURES[name] for name in FEATURES if name not in held), rich.EVERYTHING)
  registers = optix_rich_max_registers(arch, program=program, large=not held.isdisjoint(LARGE), textured="tex" in held)
  return RichVersion(program, handled, registers)


def rich_bound_entries(handled: Kinds) -> tuple[tuple[int, str], ...]:
  """The launch parameters OptiX compiles into a program that handles `handled`."""
  p = rich.RichLaunchParams()
  p.handled = handled_struct(handled)
  ((offset, size),) = bound_layout_of(p, (("handled",),))
  return ((offset, bytes(struct_mirror(p))[offset : offset + size].hex()),)


@functools.cache
def handled_struct(handled: Kinds) -> rich.Handled:
  """`handled` as the launch parameters hold it."""
  h = rich.Handled()
  for name, bits in zip(Kinds._fields, handled, strict=True):
    setattr(h, name, ctypes.c_int32(bits).value)
  return h
