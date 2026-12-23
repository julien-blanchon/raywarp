"""`Frame`: every array one render call reads, and the table of all per-world fields (`FIELDS`).

One row per field, written once: the attribute of `Frame` is the name the kernels' structs use,
and its `row(...)` says the element type, what its columns are, the valid values, what is read when
a scene leaves it out, and what a change of its values affects. Everything else is derived from the
rows: the field's public name (the attribute with its first "_" as ".": "material_fuzz_color" is
"material.fuzz_color"), the per-world API and its checks (`worlds/tables.py`), the placeholders,
and which baked data a change makes stale (`fields_changing`).

To add a per-world material field: one row here, one member of the same name in the material struct
(`shade/materials/material.py`, filled by `trace/frame_structs.fill`), and the shader that reads it.

The array of a field is, by priority: the renderer's per-world table, the binding's array of the
call, the scene's table, the renderer's default (settings, cameras), the placeholder
(`PerWorldTables.frame`). Tables have 1 row (every world's) or nworld rows. A captured graph and the
filled structs stay valid while every field holds the same array object (`Frame.same`).
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Final, Literal, final

import warp as wp

from raywarp._base.types import SPOT_INNER_FRACTION
from raywarp._base.warp_types import lens_coefficients, tex_affine, uv_xform

if TYPE_CHECKING:
  from shape_extensions import IntVar

  from raywarp._base.dims import AnyDeviceArray, Table
  from raywarp.core.pipeline.worlds.sharing import Layout

# What the columns of a table are. "shared": the shared instances' poses; "mount": the scene's own
# cameras; "flex": deformable vertices (poses all three: never declared per world). "camera": the
# renderer's cameras; "world": one value per world.
type Columns = Literal["instance", "material", "light", "camera", "world", "shared", "mount", "flex"]

# What a change of a field's values affects:
#   shape: where rays hit (the acceleration structures)
#   opacity: the alpha of a color (the acceleration structures, when translucency is compiled in)
#   lights: the packed light table
#   light_reach: which points a light can reach (the light grid cannot cull it when it varies)
#   light_power: whether a light is lit (the light grid keeps dark lights that may be lit later)
#   gi: the light the GI probes gather
#   gloss: whether a rough surface becomes a mirror
type Effect = Literal["shape", "opacity", "lights", "light_reach", "light_power", "gi", "gloss"]

# Valid values, (low, high) inclusive. A NaN or a value outside raises at the next render.
_MAX: Final = 3.4028235e38  # the largest float32
FINITE: Final = (-_MAX, _MAX)
NON_NEGATIVE: Final = (0.0, _MAX)
POSITIVE: Final = (1.17549435e-38, _MAX)  # the smallest normal float32
UNIT: Final = (0.0, 1.0)
LUMINANCE: Final = (0.0, 1.0e30)  # [nits]: times a peak color it stays a finite float32

_SPEC: Final = "spec"  # the metadata key of a `Frame` attribute's `FieldSpec`


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class FieldSpec:
  """One field of the table (see the module docstring).

  Attributes:
    dtype: the element type.
    columns: what the columns are.
    affects: what a change of the values affects.
    limits: (low, high) every component must be within (None: ids and flags, checked elsewhere).
    neutral: the value read when the scene leaves the field out (None: every scene has it).
    empty: a scene without the field gets a table without columns (its readers test the width).
  """

  dtype: type
  columns: Columns
  affects: frozenset[Effect] = frozenset()
  limits: tuple[float, float] | None = None
  neutral: float | tuple[float, ...] | None = None
  empty: bool = False

  @property
  def declarable(self) -> bool:
    """Whether `PerWorld` can declare the field (the poses of the shared instances, the scene's
    cameras and the deformables follow the simulator)."""
    return self.columns not in ("shared", "mount", "flex")

  @property
  def from_settings(self) -> bool:
    """Whether the renderer (its settings and cameras) gives the default, not the scene."""
    return self.columns in ("camera", "world")


def row(
  dtype: type,
  columns: Columns,
  *affects: Effect,
  limits: tuple[float, float] | None = None,
  neutral: float | tuple[float, ...] | None = None,
  empty: bool = False,
) -> AnyDeviceArray:
  """A `Frame` attribute with its `FieldSpec`."""
  spec = FieldSpec(dtype=dtype, columns=columns, affects=frozenset(affects), limits=limits, neutral=neutral, empty=empty)
  return dataclasses.field(metadata={_SPEC: spec})


# Not slots: `same` reads the instance `__dict__` every call. eq=False: compared by identity.
@final
@dataclasses.dataclass(frozen=True, eq=False, kw_only=True)
class Frame[NWorld: IntVar, NColumn: IntVar]:
  """The arrays of one render call (see the module docstring)."""

  # Instances: mesh or height field id, material id (-1: none), half sizes / radii, color (alpha 0:
  # hidden), `ShadingFlag` bits, pose (a mesh's rotation may carry a uniform scale), 0 hides.
  instance_mesh: Table[int, int, int] = row(int, "instance", "shape")
  instance_material: Table[int, int, int] = row(int, "instance", "shape", "gi", "gloss")
  instance_size: Table[wp.vec3, int, int] = row(wp.vec3, "instance", "shape", limits=NON_NEGATIVE)
  instance_color: Table[wp.vec4, int, int] = row(wp.vec4, "instance", "opacity", "gi", limits=NON_NEGATIVE)
  instance_shading: Table[int, int, int] = row(int, "instance", "gi", neutral=0)
  instance_pos: wp.array[wp.vec3, [NWorld, NColumn]] = row(wp.vec3, "instance", "shape")
  instance_rot: wp.array[wp.mat33, [NWorld, NColumn]] = row(wp.mat33, "instance", "shape")
  instance_visible: Table[int, int, int] = row(int, "instance", "shape", neutral=1)
  shared_pos: wp.array[wp.vec3, [int]] = row(wp.vec3, "shared", neutral=0.0)
  shared_rot: wp.array[wp.mat33, [int]] = row(wp.mat33, "shared", neutral=0.0)

  # Materials. The texture tables have a third axis: the texture role (`TexRole`).
  material_base_color: Table[wp.vec4, int, int] = row(wp.vec4, "material", "opacity", "gi", limits=NON_NEGATIVE)
  material_emission: Table[float, int, int] = row(float, "material", "gi", limits=NON_NEGATIVE)
  material_texture: wp.array[int, [int, int, int]] = row(int, "material", "gi")  # texture id, -1: none
  material_tex_affine: wp.array[tex_affine, [int, int, int]] = row(tex_affine, "material", "gi", limits=FINITE)
  # UV offset (u, v), UV rotation, hue rotation.
  material_tex_variation: Table[wp.vec4, int, int] = row(wp.vec4, "material", "gi", limits=FINITE)
  material_tex_repeat: Table[wp.vec2, int, int] = row(wp.vec2, "material", "gi", limits=FINITE)
  material_tex_uniform: Table[bool, int, int] = row(bool, "material", "gi")
  # World-projected UV map (zeros: the mesh's UVs).
  material_uv_world: Table[uv_xform, int, int] = row(uv_xform, "material", "gi", limits=FINITE, neutral=0.0)
  # Alpha test on the opacity map (0: none).
  material_alpha_cutoff: Table[float, int, int] = row(float, "material", "shape", "gi", limits=NON_NEGATIVE, neutral=0.0)
  material_base_diffuse_roughness: Table[float, int, int] = row(float, "material", "gi", limits=UNIT, empty=True)
  material_base_metalness: Table[float, int, int] = row(float, "material", "gi", limits=UNIT)
  material_specular_roughness: Table[float, int, int] = row(float, "material", "gi", "gloss", limits=UNIT)
  material_specular_weight: Table[float, int, int] = row(float, "material", "gi", limits=NON_NEGATIVE, empty=True)
  # Dielectric reflectance r: F0 = 0.16 r^2.
  material_reflectance: Table[float, int, int] = row(float, "material", "gi", limits=NON_NEGATIVE)
  # Anisotropy, rotation [rad].
  material_specular_anisotropy: Table[wp.vec2, int, int] = row(wp.vec2, "material", "gi", limits=FINITE, neutral=0.0)
  # Fuzz weight, roughness.
  material_fuzz: Table[wp.vec2, int, int] = row(wp.vec2, "material", "gi", limits=UNIT, neutral=0.0)
  material_fuzz_color: Table[wp.vec3, int, int] = row(wp.vec3, "material", "gi", limits=NON_NEGATIVE, neutral=1.0)
  material_coat_color: Table[wp.vec3, int, int] = row(wp.vec3, "material", "gi", limits=NON_NEGATIVE, neutral=1.0)
  # The coat's index of refraction, derived from the "material.coat_ior" users write.
  material_coat_eta: Table[float, int, int] = row(float, "material", "gi", limits=POSITIVE, neutral=1.5)

  # Lights. Angles of `cutoff` in degrees (the spot's outer cone); `cone_inner` its inner fraction;
  # `strength` lux (directional) or candela; `range` the falloff window [m] (inf or 0: none).
  light_type: Table[int, int, int] = row(int, "light", "lights", "light_reach", "gi")
  light_cast_shadow: Table[bool, int, int] = row(bool, "light", "lights", "gi")
  light_active: Table[bool, int, int] = row(bool, "light", "lights", "light_power", "gi")
  light_color: Table[wp.vec3, int, int] = row(wp.vec3, "light", "lights", "light_power", "gi", limits=NON_NEGATIVE)
  light_cutoff: Table[float, int, int] = row(float, "light", "lights", "light_reach", "gi", limits=(0.0, 180.0))
  light_cone_inner: Table[float, int, int] = row(
    float, "light", "lights", "light_reach", "gi", limits=UNIT, neutral=SPOT_INNER_FRACTION
  )
  light_strength: Table[float, int, int] = row(float, "light", "lights", "light_power", "gi", limits=NON_NEGATIVE)
  light_range: Table[float, int, int] = row(float, "light", "lights", "light_reach", "gi", limits=(0.0, math.inf))
  # Classic falloff: constant, linear, quadratic.
  light_attenuation: Table[wp.vec3, int, int] = row(
    wp.vec3, "light", "lights", "gi", limits=NON_NEGATIVE, neutral=(1.0, 0.0, 0.0)
  )
  # Emitter radius (soft shadows) [m]; a directional light's angular radius [rad].
  light_radius: Table[float, int, int] = row(float, "light", "lights", "gi", limits=NON_NEGATIVE)
  light_pos: Table[wp.vec3, int, int] = row(wp.vec3, "light", "lights", "light_reach", "gi", limits=FINITE)
  # The direction the light travels; an area light's normal.
  light_dir: Table[wp.vec3, int, int] = row(wp.vec3, "light", "lights", "light_reach", "gi", limits=FINITE)
  # Area lights: `LightShape`, the width / tube axis, half extents [m].
  light_shape: Table[int, int, int] = row(int, "light", "lights", "light_reach", "gi", neutral=0)
  light_axis: Table[wp.vec3, int, int] = row(
    wp.vec3, "light", "lights", "light_reach", "gi", limits=FINITE, neutral=(1.0, 0.0, 0.0)
  )
  light_size: Table[wp.vec2, int, int] = row(wp.vec2, "light", "lights", "light_reach", "gi", limits=NON_NEGATIVE, neutral=0.0)

  # The scene's cameras and the deformables' vertices.
  camera_pos: Table[wp.vec3, int, int] = row(wp.vec3, "mount", neutral=0.0)
  camera_rot: Table[wp.mat33, int, int] = row(wp.mat33, "mount", neutral=0.0)
  flex_vert: Table[wp.vec3, int, int] = row(wp.vec3, "flex", neutral=0.0)

  # The renderer's cameras. `fovy` in degrees (orthographic: the extent [m]).
  camera_fovy: Table[float, int, int] = row(float, "camera", limits=POSITIVE)
  camera_intrinsics: Table[wp.vec4, int, int] = row(wp.vec4, "camera", limits=FINITE)
  camera_distortion: Table[lens_coefficients, int, int] = row(lens_coefficients, "camera", limits=FINITE)

  # One value per world. The exposure has its own check (`Word.EXPOSURE`).
  exposure: wp.array[float, [int]] = row(float, "world")
  ambient: wp.array[wp.vec3, [int]] = row(wp.vec3, "world", "gi", limits=NON_NEGATIVE)
  env_id: wp.array[int, [int]] = row(int, "world", "lights", "light_power", "gi")
  env_intensity: wp.array[float, [int]] = row(float, "world", "lights", "gi", limits=NON_NEGATIVE)
  env_yaw: wp.array[float, [int]] = row(float, "world", "lights", "gi", limits=FINITE)
  fog_color: wp.array[wp.vec3, [int]] = row(wp.vec3, "world", limits=NON_NEGATIVE)
  fog_range: wp.array[wp.vec3, [int]] = row(wp.vec3, "world", limits=NON_NEGATIVE)  # start, end, haze
  grading_white_balance: wp.array[wp.vec2, [int]] = row(wp.vec2, "world", limits=FINITE)  # kelvin, tint
  grading_saturation: wp.array[float, [int]] = row(float, "world", limits=FINITE)
  grading_lift: wp.array[wp.vec3, [int]] = row(wp.vec3, "world", limits=FINITE)
  grading_gamma: wp.array[wp.vec3, [int]] = row(wp.vec3, "world", limits=FINITE)
  grading_gain: wp.array[wp.vec3, [int]] = row(wp.vec3, "world", limits=FINITE)
  sensor_aberration: wp.array[float, [int]] = row(float, "world", limits=FINITE)
  sensor_noise: wp.array[wp.vec2, [int]] = row(wp.vec2, "world", limits=FINITE)  # full well, read noise
  sensor_vignette: wp.array[wp.vec3, [int]] = row(wp.vec3, "world", limits=FINITE)
  sensor_response: wp.array[wp.vec4, [int]] = row(wp.vec4, "world", limits=FINITE)

  def shared_poses(self, layout: Layout) -> tuple[wp.array[wp.vec3, [int]], wp.array[wp.mat33, [int]]]:
    """The poses of the shared instances, by their pose slot: the shared pose table (compact
    layout), else world 0's row of the per-world poses (shared instances are the same in every
    world). Without shared instances, the table (a placeholder)."""
    if layout.compact or not layout.nshared:
      return self.shared_pos, self.shared_rot
    return self.instance_pos[0], self.instance_rot[0]

  def same[OtherWorld: IntVar, OtherColumn: IntVar](self, other: Frame[OtherWorld, OtherColumn] | None) -> bool:
    """Whether `other` holds the same array objects in every field (the struct-cache key)."""
    if other is None:
      return False
    mine, theirs = self.__dict__, other.__dict__
    return all(mine[name] is theirs[name] for name in ATTRIBUTES.values())


def public_name(attribute: str) -> str:
  """The public name of a `Frame` attribute ("material_fuzz_color" -> "material.fuzz_color")."""
  return attribute.replace("_", ".", 1)


# The OpenPBR inputs users write that no kernel reads: the renderer derives the `Frame` fields above
# from them (`derive/fields.py`).
def _input(*affects: Effect, limits: tuple[float, float]) -> FieldSpec:
  """The spec of an OpenPBR input: one float per material."""
  return FieldSpec(dtype=float, columns="material", affects=frozenset(affects), limits=limits)


_INPUTS: Final[dict[str, FieldSpec]] = {
  "material.specular_ior": _input("gi", limits=POSITIVE),
  "material.coat_weight": _input("gi", "gloss", limits=UNIT),
  "material.coat_ior": _input("gi", limits=POSITIVE),
  "material.coat_roughness": _input("gi", "gloss", limits=UNIT),
  "material.emission_luminance": _input("gi", limits=LUMINANCE),
}

# Public name -> attribute, for every `Frame` field, in order.
ATTRIBUTES: Final = {public_name(f.name): f.name for f in dataclasses.fields(Frame)}
# Public name -> spec: every per-world field.
FIELDS: Final[dict[str, FieldSpec]] = {public_name(f.name): f.metadata[_SPEC] for f in dataclasses.fields(Frame)} | _INPUTS


def fields_changing(effect: Effect) -> frozenset[str]:
  """The public names of the fields whose values affect `effect`."""
  return frozenset(name for name, spec in FIELDS.items() if effect in spec.affects)
