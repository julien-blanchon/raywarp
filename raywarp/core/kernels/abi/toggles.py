"""The settings a render kernel reads at run time (`Toggles`, in `Params` and `GeometryFields`) and
the bits of the build word.

One compiled program serves every scene and setting. Two sets of bits turn its effects on or off:

- `Toggles.flags`: the switches (`Features.switches`).
- The build word (`Features.bound`; its value: `core/build/variants/build_word.word`): the feature
  classes (`CLASS_*`), geometry layout (`GEO_*`) and settings (`SETTING_*`) of the frame. With
  `performance.scene_compile` it is a constant of the program, and OptiX deletes the branches of
  the bits off (`trace/optix/scene_constants.py`).

Kernel code follows one pattern:

    on = toggles.on(f)                                  # in the factory
    if wp.static(f.shadows):                            # compiled in
      if on(geo.rt.flags, wp.static(toggles.SHADOWS)):  # the run-time switch
        ...

`on` is a constant True for the bits a build does not switch (the compiler folds it). The word's
gate is `bound_on(f.bound)`: `if gate(lit.bits, CLASS_IES):`."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Final, Protocol

import warp as wp

from raywarp._base.types import ShapeType

if TYPE_CHECKING:
  from raywarp.core.kernels.abi.features import Features

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


@wp.struct
class Toggles:
  """The run-time settings of a build (each the specialised `Features` field it reads at run
  time, as an int; the switches as the bits of `flags`, to keep the launch parameters, which
  hold two copies, small).

  Attributes:
    flags: the switches (`FLAGS`: bit name -> the `Features` field): shadow rays, panel emission
      skipped at reflection hits (LTC area lights), GI, environment lighting, the environment
      seen by rays leaving the scene, the camera headlight, unlit surfaces, shadow rays through
      translucent casters, directional shadows at reflection hits, the fog, back-face culling,
      translucent layers.
    shadow_samples: area / sun-disc shadow rays per light (`Features.shadow_samples`).
    sun_disc: soft sun shadows (`Features.sun_disc`).
    budget: traced casters K (0: every caster; `Features.budget`).
    light_cap: lights shaded exactly (0: all; `Features.light_cap`).
    hit_light_cap: at glossy-reflection hits (`Features.hit_light_cap`).
    reflection_shadows: shadow rays at reflection hits (`Features.reflection_shadows`).
    glossy: the glossy reflection mode, 0 off (`Features.glossy`).
    anisotropy: texture taps along the footprint's major axis (`Features.anisotropy`).
  """

  flags: int
  shadow_samples: int
  sun_disc: int
  budget: int
  light_cap: int
  hit_light_cap: int
  reflection_shadows: int
  glossy: int
  anisotropy: int


# The switch bits of `Toggles.flags`, each the `Features` field it replaces.
LIGHT_PANELS: Final = 1 << 3
GI: Final = 1 << 5
ENV_LIT: Final = 1 << 7
ENV_BACKGROUND: Final = 1 << 8
HEADLIGHT: Final = 1 << 9
UNLIT: Final = 1 << 10
TRANSLUCENT_SHADOWS: Final = 1 << 11
# Reserved: bit 13 is used by `wf_common.THIN_TINTED_SHADOWS` in thin-trace runtime flags.
THIN_TINTED_SHADOWS: Final = 1 << 13
# The settings with one bit value in both namespaces, `Toggles.flags` and the word's second half
# (`build_word.SETTING_FIELDS`; `setting` reads both).
SHADOWS: Final = 1 << 23
SOFT_SHADOWS: Final = 1 << 24
# Shadow rays of the directional lights at glossy-reflection hits (`Features.reflection_shadows`,
# reflections.shadows="sun"; second half bit 14).
REFLECTION_SHADOWS: Final = 1 << 14
FOG: Final = 1 << 25
ANISOTROPY: Final = 1 << 26
BACKFACE_CULLING: Final = 1 << 27
# Translucent layers (`Features.transparency`, and the transmissive compositing and solid glass it
# carries: `Features.transmissive`, `refraction`); off: every surface opaque, one per camera ray.
TRANSPARENCY: Final = 1 << 15
FLAGS: Final = {
  "shadows": SHADOWS,
  "reflection_shadows": REFLECTION_SHADOWS,
  "light_panels": LIGHT_PANELS,
  "gi": GI,
  "env_lit": ENV_LIT,
  "env_background": ENV_BACKGROUND,
  "headlight": HEADLIGHT,
  "unlit": UNLIT,
  "translucent_shadows": TRANSLUCENT_SHADOWS,
  "fog": FOG,
  "backface_culling": BACKFACE_CULLING,
  "transparency": TRANSPARENCY,
}
ALL: Final = sum(FLAGS.values())

# The bits of the build word (`build_word.word`). One namespace, held in several launch-parameter
# copies, each read where its struct is at hand: `GeometryFields.bits` (the trace, hit and pose
# code), `Lights.bits` (the light code), the material carrier's `bits`
# (`shade/materials/material.py`, carried on `Surface` / `Lobes`) and `Environment.bits` (the
# ambient code). The feature classes: light classes from bit 0, deformables 4-5, material classes
# from bit 9.
CLASS_IES: Final = 1 << 0
CLASS_AREA: Final = 1 << 1
CLASS_HEADLIGHT: Final = 1 << 2
CLASS_CULLING: Final = 1 << 3
# Deformables: the flex hits' branches (`ShapeType.FLEX` in `Features.shape_types`) and their
# materials (`Features.flex_materials`).
FLEX: Final = 1 << 4
FLEX_MATERIALS: Final = 1 << 5
CLASS_COAT: Final = 1 << 9
CLASS_LAYERS: Final = 1 << 10
CLASS_LAYER_MAPS: Final = 1 << 11
CLASS_BASE_MAP: Final = 1 << 12
CLASS_MAPS: Final = 1 << 13
CLASS_MATERIALS: Final = 1 << 14
CLASS_GLASS: Final = 1 << 15
CLASS_BITS: Final = {
  "ies": CLASS_IES,
  "area": CLASS_AREA,
  "headlight": CLASS_HEADLIGHT,
  "culling": CLASS_CULLING,
  "coat": CLASS_COAT,
  "layers": CLASS_LAYERS,
  "layer_maps": CLASS_LAYER_MAPS,
  "base_map": CLASS_BASE_MAP,
  "maps": CLASS_MAPS,
  "materials": CLASS_MATERIALS,
  "glass": CLASS_GLASS,
}
CLASS_ALL: Final = sum(CLASS_BITS.values())
# The geometry bits (`build_word.geometry_bits`; read from `geo.bits`).
GEO_PLANES: Final = 1 << 16  # the analytic plane loop (`Features.planes`)
GEO_WORLD: Final = 1 << 17  # the per-world IAS is traced (`SceneFlags.has_instances`)
GEO_SHARED: Final = 1 << 18  # the shared IAS is traced (`SceneFlags.has_shared`)
GEO_COMPACT: Final = 1 << 19  # compact pose indexing (`Features.compact_poses`)
GEO_VISIBLE: Final = 1 << 20  # the per-world visibility table (`Features.visibility`)
GEO_SHARED_VISIBLE: Final = 1 << 21  # shared instances' per-world visibility (`SceneFlags.shared_visible`)
GEO_ALL: Final = GEO_PLANES | GEO_WORLD | GEO_SHARED | GEO_COMPACT | GEO_VISIBLE | GEO_SHARED_VISIBLE
# The analytic shape types, one bit each (the trace code reads `geo.bits`, the primitives' texture
# coordinates the shading's copy): the box hit's normal and distance, each type's UV mapping. A
# scene of one kind folds the others' code (together +4.1 % SASS and 48 B of stack in a MuJoCo
# scene's fast raygen).
SHAPE_SPHERE: Final = 1 << 22
SHAPE_CAPSULE: Final = 1 << 23
# Ellipsoids and cylinders share one (the custom-primitive programs; bit 26 is the first half's
# only free bit): a scene of one of them keeps the other's texture mapping.
SHAPE_CUSTOM: Final = 1 << 27
SHAPE_BOX: Final = 1 << 29
# `ShapeType` value -> its bit.
SHAPE_BITS: Final = {
  int(ShapeType.SPHERE): SHAPE_SPHERE,
  int(ShapeType.CAPSULE): SHAPE_CAPSULE,
  int(ShapeType.ELLIPSOID): SHAPE_CUSTOM,
  int(ShapeType.CYLINDER): SHAPE_CUSTOM,
  int(ShapeType.BOX): SHAPE_BOX,
}
SHAPE_ALL: Final = SHAPE_SPHERE | SHAPE_CAPSULE | SHAPE_CUSTOM | SHAPE_BOX
# Scene properties, each measured above 0.2 % of a fast raygen's SASS where compiled in unused (a
# 2-light MuJoCo scene): the camera rays' visible area lights (`Features.visible_lights`, +5.3 %),
# the spot and lobed lights' cone (`Features.has_spot`, +1.5 %), the two-sided instances' culling
# exception (`Features.two_sided`, +1.2 %), the normal maps' horizon fade
# (`Features.horizon_fade`, +0.5 %).
SCENE_VISIBLE_LIGHTS: Final = 1 << 6
SCENE_TWO_SIDED: Final = 1 << 7
SCENE_SPOT: Final = 1 << 28
SCENE_HORIZON_FADE: Final = 1 << 30
SCENE_ALL: Final = SCENE_VISIBLE_LIGHTS | SCENE_TWO_SIDED | SCENE_SPOT | SCENE_HORIZON_FADE
# The settings bits (read from `env.bits`): GI probes in the ambient terms (`Features.gi`) and the
# environment's lighting (`Features.env_lit`; as a run-time switch its code stayed in the raygen of
# a scene without one: +15.6 % SASS, as a word bit +0.26 %).
SETTING_GI: Final = 1 << 24
SETTING_ENV_LIT: Final = 1 << 25
SETTING_ALL: Final = SETTING_GI | SETTING_ENV_LIT
# The word's second half (`bits2` beside `bits` in every copy; `Features.bound` and the word hold it
# at bit `HIGH` and up, `high`): its constants are declared in-half (gates read `bits2` with
# `bound_on(bound, high=True)`). Bits 0-22 and 30 the fields inside the classes
# (`build_word.FIELD_BITS`; 14: `REFLECTION_SHADOWS`, 15: `TRANSPARENCY`), 23-27 the settings.
HIGH: Final = 32
HALF: Final = (1 << 31) - 1  # a half's bits (bit 31: the sign of the int32 copies)
# The materials class's fields: EON diffuse roughness,
# specular weight, vertex colours. (Bit 0 is free.)
MAT_DIFFUSE_ROUGHNESS: Final = 1 << 1
MAT_SPECULAR_WEIGHT: Final = 1 << 2
MAT_VERTEX_COLORS: Final = 1 << 3
# Unlit materials (`Features.unlit_emission`), bit 17.
MAT_UNLIT: Final = 1 << 17
# The maps class's slots and mappings: normal, ORM, emission, opacity, EON roughness, UV sets,
# world UV; the live material UV mappings (`Features.live_material_uv`: the UV set and transform
# of the material each instance shows, MuJoCo's per-world material swaps; off: the instance's own
# UVs).
MAP_NORMAL: Final = 1 << 4
MAP_ORM: Final = 1 << 5
MAP_EMISSIVE: Final = 1 << 6
MAP_OPACITY: Final = 1 << 7
MAP_DIFFUSE_ROUGHNESS: Final = 1 << 8
MAP_UV_SETS: Final = 1 << 10
MAP_WORLD_UV: Final = 1 << 11
MAP_LIVE_UV: Final = 1 << 16
# The layers class's lobes: specular anisotropy and fuzz, whose inputs' neutral values are the
# lobes off (the coat's are not: the coat layer stays per material). Free in-half bits: 9 and
# 19-22. New ones are taken from bit 19 upward for settings and fields read at run time (zero
# compiles), from bit 30 downward for bits that fold unused code (speed).
LAYER_ANISOTROPY: Final = 1 << 12
LAYER_FUZZ: Final = 1 << 13
# The light caps and the anisotropic texture taps below a build's compiled ones: read from `Toggles`
# where on (`light_sources.Counts.run`, `uv_maps.make_taps`), the compiled values where off. In both
# namespaces, as `SHADOWS`.
RUN_COUNTS: Final = 1 << 18
# A material has a specular colour or a glass priority (`SurfaceExt`).
SURF_EXT: Final = 1 << 22
# The surface class's transmissive layers (glass that reflects and transmits,
# `Features.transmissive`): a scene with translucent layers but no transmissive material folds the
# transmission terms.
# The second half's free bits are allocated from 15 upward and from 30 downward (two allocators
# never meet on one bit).
SURF_TRANSMISSIVE: Final = 1 << 30
# The glass class's solid glass primitives (`Features.glass_shapes`): an OptiX camera ray that
# continues inside a sphere, capsule or box leaves it through its analytic exit face
# (`trace/optix/device/trace.make_leave`), past the layer budget it sees the ambient light ahead; a
# glass scene without them (glass meshes) folds both and their state across the layer loop's traces
# (bound on the whole glass class: a feature-dense room's fast +14 %, default +8 % on RTX).
GLASS_SHAPES: Final = 1 << 29
HIGH_ALL: Final = (
  MAT_DIFFUSE_ROUGHNESS
  | MAT_SPECULAR_WEIGHT
  | MAT_VERTEX_COLORS
  | MAT_UNLIT
  | MAP_NORMAL
  | MAP_ORM
  | MAP_EMISSIVE
  | MAP_OPACITY
  | MAP_DIFFUSE_ROUGHNESS
  | MAP_LIVE_UV
  | MAP_UV_SETS
  | MAP_WORLD_UV
  | LAYER_ANISOTROPY
  | LAYER_FUZZ
  | RUN_COUNTS
  | SURF_EXT
  | SURF_TRANSMISSIVE
  | GLASS_SHAPES
  | SHADOWS
  | REFLECTION_SHADOWS
  | SOFT_SHADOWS
  | FOG
  | ANISOTROPY
  | BACKFACE_CULLING
  | TRANSPARENCY
)


def high(bit: int) -> int:
  """The `Features.bound` / `word` bit of second-half bit `bit`."""
  return bit << HIGH


# Every bit a word can hold (`bound_on`), both halves.
BOUND_ALL: Final = CLASS_ALL | FLEX | FLEX_MATERIALS | GEO_ALL | SHAPE_ALL | SCENE_ALL | SETTING_ALL | high(HIGH_ALL)


class Word(Protocol):
  """A struct holding a copy of the build word (both halves)."""

  bits: int
  bits2: int


def store(copy: Word, word: int) -> None:
  """Sets the copy `copy` (a struct's `bits` / `bits2`) to build word `word` (both halves)."""
  copy.bits, copy.bits2 = word & HALF, (word >> HIGH) & HALF


# The most anisotropic taps a build reading them at run time compiles (`toggles.ANISOTROPY`: the
# largest `surfaces.anisotropy`).
TAPS_CAPACITY: Final = 16


def of(f: Features) -> Toggles:
  """The toggles of the specialised Features `f` (the values a build reads at run time)."""
  t = Toggles()
  for name in getattr(Toggles, "vars"):  # noqa: B009  # Warp's Struct (pyrefly sees the class)
    if name != "flags":
      setattr(t, name, int(getattr(f, name)))
  t.flags = sum(bit for name, bit in FLAGS.items() if getattr(f, name))
  return t


@wp.func
def _always(
  # In:
  _flags: int,
  _bit: int,
) -> bool:
  """A specialised build's switch: compiled in means on."""
  return True


def on(f: Features):
  """The switch of `f`: the run-time bit of its switches (`Features.switches`), the others constant
  True."""
  return switch(f.switches)


def switch(switches: int):
  """The switch of a build whose run-time switches are `switches` (`Features.switches`)."""
  return _switched(switches) if switches else _always


def reads(f: Features, bit: int) -> bool:
  """Whether build `f` reads the setting of `bit` at run time (`setting`)."""
  return bool(f.switches & bit) or bool(f.bound & high(bit))


def setting_on(f: Features):
  """`setting` of build `f`."""
  return setting(f.switches, f.bound)


@functools.cache
def setting(switches: int, bound: int):
  """on(flags, bits2, bit) of a setting (`SHADOWS` ... `TRANSPARENCY`): its `Toggles.flags` bit
  where `switches` has it and its word bit (`bits2`) where `bound` has it; on otherwise."""
  on, gate = switch(switches), bound_on(bound, high=True)

  @wp.func
  def setting_on(
    # In:
    flags: int,
    bits2: int,
    bit: int,
  ) -> bool:
    """Whether the setting of `bit` is on (see `setting`)."""
    return on(flags, bit) and gate(bits2, bit)

  return setting_on


def bound_on(bound: int, *, high: bool = False):
  """The gate of a build that reads the bits `bound` of the build word (`Features.bound`):
  gate(bits, bit) for the word's first half, or with `high` its second (`bits2`, in-half bits). The
  bits a build does not read are on (`_always` without any)."""
  half = (bound >> HIGH if high else bound) & HALF
  every = (BOUND_ALL >> HIGH if high else BOUND_ALL) & HALF
  return _switched(half, every) if half else _always


@wp.func
def out_on(
  # In:
  bits: int,
  bit: int,
) -> bool:
  """Whether the output word (`kernels/abi/output_layout.py`) has any of `bit`
  (`OutputArrays.bits`)."""
  return (bits & bit) != 0


@wp.func
def out_half(
  # In:
  half: int,
  bit: int,
) -> bool:
  """Whether the output word stores buffer `bit` as float16 (`OutputArrays.half`)."""
  return (half & bit) != 0


@functools.cache
def _switched(switches: int, every: int = ALL):
  """The run-time bit of the `switches` bits; the others of `every` are on (the compiler folds both:
  `bit` is a constant at every call)."""
  fixed = every & ~switches

  @wp.func
  def switched(
    # In:
    flags: int,
    bit: int,
  ) -> bool:
    """Whether switch `bit` is on: always when not among the build's run-time switches."""
    return (bit & wp.static(fixed)) != 0 or (flags & bit) != 0

  return switched
