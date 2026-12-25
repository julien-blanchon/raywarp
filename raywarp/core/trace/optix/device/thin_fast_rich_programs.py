"""OptiX programs for frames with reflections, glass, extra outputs or several samples per pixel.

Each module holds one program and compiles the first time a frame needs it:
- `fast_refl`: a pixel of an opaque scene. It lights the first surface and queues its reflection.
- `fast_glass`: the same for a scene with see-through surfaces. It queues the see-through pixels,
  and further launches of it (`layers_from`) light the surfaces the walk left.
- `fast_glass_walk`: follows each queued camera ray through the glass and leaves the surfaces to
  light in a second queue. It lights nothing, so it stays small.
- `fast_refl_bounce`, `fast_glass_bounce`: light what the queued reflection rays hit.
With n x n samples per pixel (`aa.spp`) a frame runs the same programs once per sample; the last
one writes the mean.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Final, NamedTuple, Protocol, final

import warp as wp

from raywarp._base.types import (
  COAT_ROUGHNESS_SHIFT,
  COAT_WEIGHT_SHIFT,
  DEFAULT_MATERIAL_PARAMS,
  MEDIUM_IOR,
  ROW_MEDIUM,
  TWO_SIDED,
  LayerFlag,
  MaterialUvMapping,
  MeshAdr,
  ProjectionType,
  ShadingFlag,
  ShapeType,
  TexRole,
  tex_affine,
  uv_xform,
)
from raywarp._base.types import MAXVAL as MJ_MAXVAL
from raywarp.core.kernels import ambient, atomics, display, first_hit, layer, lighting, native, reflections, surface
from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import PLANES_SOME
from raywarp.core.kernels.abi.output_layout import (
  OUT_ALBEDO,
  OUT_DEPTH,
  OUT_DIRECT,
  OUT_EMISSION,
  OUT_FIRST,
  OUT_INDIRECT,
  OUT_METALLIC,
  OUT_NORMAL,
  OUT_ROUGHNESS,
  OUT_SEG,
  OUT_SHADOW,
  get3,
  put1,
  put3,
)
from raywarp.core.kernels.abi.rays import (
  EVERY_GROUP,
  FLEX_HIT,
  UNBOUNDED_SHADOW_DIST,
  GeometryFields,
  Hit,
  OptixFields,
  SoftwareFields,
  _geometry_struct,
  casts_shadow,
  frame_scale,
  no_hit,
  offset_floor,
  optix_geometry_type,
  ray_offset,
)
from raywarp.core.kernels.abi.tables import (
  batched,
  batched1d,
  emission_radiance,
  exposure_at,
  material_rgba,
  material_value,
  table_row,
)
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.generic import concrete, device_generic
from raywarp.core.kernels.wf_common import (
  AOV_TRANSPARENT_EPS,
  CAM_DISTORTION,
  CAM_PINHOLE,
  THIN_ALPHA_CUTOUT,
  THIN_CENTRED_FIRST,
  THIN_CULL,
  THIN_LEAVE_GLASS,
  THIN_PLANES,
  THIN_REFLECT,
  THIN_SHARED,
  THIN_SHARED_VISIBLE,
  THIN_SINGLE_CAM,
  THIN_TRANSLUCENT_SHADOWS,
  THIN_TWO_SIDED,
  THIN_WORLD,
  WAVEFRONT_FAST_FEATURES,
  WavefrontGeo,
  _wf_blend_smooth,
  _wf_smooth_exit_normal,
)
from raywarp.core.post.grading import color as grading_color
from raywarp.core.post.grading.transform import make_display
from raywarp.core.post.temporal.left import make_mark_image, make_mark_mirrored
from raywarp.core.shade.environment import fog
from raywarp.core.shade.environment.background import make_background
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import evaluators as light_evaluators
from raywarp.core.shade.lights import ies as ies_lib
from raywarp.core.shade.lights import linking, ltc, punctual
from raywarp.core.shade.lights import ranking as light_ranking
from raywarp.core.shade.lights import visible as visible_lights
from raywarp.core.shade.materials import brdf, evaluate, maps, material, texture
from raywarp.core.shade.materials import flex as flex_lib
from raywarp.core.shade.materials.layers import make_layer_frame, make_layer_inputs, make_shape_tangent
from raywarp.core.shade.materials.material import LayerConstants, LayeredMaterials, Lobes, MaterialModel, Surface, SurfaceExt
from raywarp.core.shade.materials.octahedral import pack_unit, unpack_unit
from raywarp.core.shade.materials.shape_normal import face_viewer, make_shape_normal
from raywarp.core.shade.materials.uv_frame import make_uv_frame
from raywarp.core.shade.materials.uv_maps import make_taps, make_uv_maps
from raywarp.core.shade.reflections import fade as refl_fade
from raywarp.core.shade.shadows import budget as shadow_budget
from raywarp.core.shade.shadows import penumbra as shadow_penumbra
from raywarp.core.trace.accel import query
from raywarp.core.trace.accel.primitives import (
  RAY_TOL_REL,
  ray_capsule,
  ray_sphere,
)
from raywarp.core.trace.optix.device import hits, intrinsics
from raywarp.core.trace.optix.device import thin_fast_common as _common
from raywarp.core.trace.optix.device import trace as rt_trace
from raywarp.core.trace.optix.device.closest import cell_start, make_closest_ray, make_plane_hit
from raywarp.core.trace.optix.device.intrinsics import SHARED_RAY
from raywarp.core.trace.optix.device.program_module import ProgramModule
from raywarp.core.trace.optix.device.thin_fast_common import (
  FAST_FLEX,
  InlineCameras,
  RichEnvironmentArrays,
  RichLights,
  RichOutputArrays,
)
from raywarp.core.trace.optix.device.thin_fast_common import (
  fast_div as _fast_div,
)
from raywarp.core.trace.optix.device.thin_fast_programs import (
  FAST_UNIFORM_MULTICAM,
  OUT_ANY_COLOR,
)
from raywarp.core.trace.rays import camera, primary
from raywarp.core.trace.rays import seeds as ray_seeds

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

RICH_REFL: Final = "__raygen__fast_refl"
RICH_GLASS: Final = "__raygen__fast_glass"
RICH_GLASS_WALK: Final = "__raygen__fast_glass_walk"
RICH_BOUNCE: Final = "__raygen__fast_refl_bounce"
RICH_GLASS_BOUNCE: Final = "__raygen__fast_glass_bounce"
RICH_SHADOW: Final = "__raygen__fast_shadow"
# Threads of a software kernel's block.
SOFTWARE_BLOCK: Final = 256
# Registers of a thread. With more, fewer threads fit on the GPU while the others wait for memory.
SOFTWARE_REGISTERS: Final = 128
RICH_RAYGENS: Final = (
  RICH_REFL,
  RICH_GLASS,
  RICH_GLASS_WALK,
  RICH_BOUNCE,
  RICH_GLASS_BOUNCE,
  RICH_SHADOW,
)

# Places in the reflection queue's table of addresses (`PixelQueues.table`).
RQ_COUNT: Final = 0
RQ_CAPACITY: Final = 1
RQ_PIX_ID: Final = 2
RQ_UNSCALE: Final = 3
RQ_ORIGIN_CONE: Final = 4
RQ_RAY_DIR: Final = 5
RQ_OPEN_SPR: Final = 6
RQ_WT_CSPR: Final = 7
RQ_NORMALS_HEAD: Final = 8
RQ_COAT_DIR: Final = 9
RQ_COAT_OPEN: Final = 10
RQ_COAT_WEIGHT: Final = 11
RQ_SUM: Final = 12
RQ_SUM_PIXEL: Final = 13
RQ_SUM_CAP: Final = 14
# Surfaces seen through others, left by the pixel program for its second launch: the ray to each
# (origin and width, direction), its share of the pixel's light and its spread, (thread, slot).
RQ_LAYER_ORIGIN: Final = 15
RQ_LAYER_DIR: Final = 16
RQ_LAYER_SHARE: Final = 17
RQ_LAYER_PIXEL: Final = 18
RQ_LAYER_CAP: Final = 19
# Pixels whose first surface is see-through: (twice the launch thread, plus 1 where that surface is
# lit and written already; slot).
RQ_GLASS_PIXEL: Final = 20
# Points with shadow rays, one place a launch thread in every array. The number of rays with
# `SHADOW_*` flags (0: nothing waits); where the rays start; light of the lamps without a shadow;
# the point's share of its pixel; the pixel's other light, where the shadow program ends it; in
# scenes that need them (`_keeps_surface`, `_keeps_rest`) a `ShadowSurface` and a `ShadowRest`; for
# the direct output, which is stored once, the headlight's light. The rays, a lamp and its light
# before the shadow (`pack_lamp_light`): the first one of each point, then the second ones ..., at
# most `RQ_SHADOW_RAYS` a point. In the same places, where a shadow is not all or nothing
# (`_keeps_seen`): the share of the light that something blocks, and that share times the
# blocker's distance.
RQ_SHADOW_MARK: Final = 21
RQ_SHADOW_ORIGIN: Final = 22
RQ_SHADOW_LIT: Final = 23
RQ_SHADOW_SHARE: Final = 24
RQ_SHADOW_PIXEL: Final = 25
RQ_SHADOW_SURFACE: Final = 26
RQ_SHADOW_REST: Final = 27
RQ_SHADOW_RAY: Final = 28
RQ_SHADOW_RAYS: Final = 29
RQ_SHADOW_HEAD: Final = 30
RQ_SHADOW_SEEN: Final = 31
RQ_PTRS_LEN: Final = 32
# In a slot's pixel: its thread wrote the pixel itself, or had none.
RQ_NOTHING: Final = 0xFFFFFFFF
# Entries of the counter array: queued reflection rays, layers, see-through pixels.
RQ_COUNTS: Final = 3
RQ_COUNT_RAY: Final = 0
RQ_COUNT_LAYER: Final = 1
RQ_COUNT_GLASS: Final = 2
# Set in a layer's slot: its light also goes to the direct, indirect and shadow outputs.
LAYER_SHOWN: Final = 1 << 30

# Flat `uint64` aux pointer/metadata table indices packed behind `RichLaunchParams.aux_ptrs`
# (reclaims ~280 B from `__constant__` `RichLaunchParams`, keeping it `<= 6,200 B < 6,400 B`).
AUX_FACE_NORMAL_PTR: Final = 0
AUX_FACE_NORMAL_LEN: Final = 1
AUX_SPP_ACCUM_PTR: Final = 2
AUX_JITTER_PTR: Final = 3
AUX_VIS_INST_PTR: Final = 4
AUX_VIS_T_PTR: Final = 5
AUX_SEED_PTR: Final = 6
AUX_TEMPORAL_FRAME_PTR: Final = 7
AUX_RS_POS_PTR: Final = 8
AUX_RS_ROT_PTR: Final = 9
AUX_RS_STRIDE: Final = 10
AUX_RS_NCAM: Final = 11
AUX_SOFT_BUF_PTR: Final = 12
AUX_UNSH_BUF_PTR: Final = 13
AUX_SOFT_META_PTR: Final = 14
AUX_REFL_QUEUE_PTR: Final = 15
AUX_CURVE_INST_PTR: Final = 16
AUX_CURVE_INST_LEN: Final = 17
AUX_SHARED_CURVE_PTR: Final = 18
AUX_SHARED_CURVE_LEN: Final = 19
# The ray bundle (`kernel_structs.RayBundle`): its arrays, and how many rays they hold.
AUX_BUNDLE_ORIGIN_PTR: Final = 20
AUX_BUNDLE_DIRECTION_PTR: Final = 21
AUX_BUNDLE_CONE_PTR: Final = 22
AUX_BUNDLE_ADR_PTR: Final = 23
AUX_BUNDLE_RES_PTR: Final = 24
AUX_BUNDLE_STRIDE: Final = 25
AUX_BUNDLE_LEN: Final = 26
AUX_PTRS_LEN: Final = 27

# Cosine threshold for Base + Clearcoat Single-Ray Merge (`dot(base_dir, coat_dir) > 0.999`,
# < 2.56 deg; exact sky-miss radiance preserved, < 0.002 sRGB parity on coated hits).
COAT_MERGE_COS: Final = 0.999

# Bound-folded single-projection `cam_model` constants (disjoint from PINHOLE=0 / DISTORTION=1).
# Binding the active projection lets OptiX LLVM fold away the other 3 distortion models completely.
RICH_CAM_OPENCV: Final = 2
RICH_CAM_FISHEYE: Final = 3
RICH_CAM_FTHETA: Final = 4
RICH_CAM_DOUBLE_SPHERE: Final = 5
RICH_CAM_BUNDLE: Final = 6

# Rich-only bound trace flags (disjoint from `wf_common.THIN_*` and `FAST_*`; `RICH_CENTRED_FIRST`
# aliases `THIN_CENTRED_FIRST` = bit 11, `RICH_RAY_DOF` reuses unused `THIN_BAKE_MASK` = bit 15,
# `RICH_VISIBLE_LIGHTS` reuses unused bit 16).
RICH_RAY_DOF: Final = 1 << 15
RICH_VISIBLE_LIGHTS: Final = 1 << 16
RICH_TEXTURED: Final = 1 << 20
RICH_COATED: Final = 1 << 21
RICH_TAA_MOTION: Final = 1 << 22
RICH_CENTRED_FIRST: Final = THIN_CENTRED_FIRST
RICH_SOFT_SHADOWS: Final = 1 << 23
RICH_LIGHT_GRID: Final = 1 << 24
RICH_LIGHT_PANELS: Final = 1 << 25
RICH_LIGHT_LINKING: Final = 1 << 26
# Bits 27 and 28 are reserved by `FAST_UNIFORM_MULTICAM` and `FAST_FLEX` (`thin_fast_common.py`).
RICH_LIGHT_CAP: Final = 1 << 29
RICH_ROLLING_SHUTTER: Final = 1 << 30

# Maximum top-K exact lights ranked inline in `thin_fast_rich` (BALANCED=4, QUALITY=8, refl=2).
RICH_LIGHT_CAP_MAX: Final = light_ranking.LIGHT_CAP_MAX
# The headlight's id among a point's lights.
HEADLIGHT: Final = -1

_MESH: Final = int(ShapeType.MESH)
_SDF: Final = int(ShapeType.SDF)
_COAT_BASE_NORMAL: Final = int(LayerFlag.COAT_BASE_NORMAL)
_TRANSMISSIVE: Final = int(ShadingFlag.TRANSMISSIVE)
_NO_METALLIC: Final = DEFAULT_MATERIAL_PARAMS[0]
_NO_ROUGHNESS: Final = DEFAULT_MATERIAL_PARAMS[1]
_NO_REFLECTANCE: Final = DEFAULT_MATERIAL_PARAMS[2]

_RICH_SURFACE_AOVS: Final = OUT_ALBEDO | OUT_NORMAL | OUT_ROUGHNESS | OUT_METALLIC | OUT_EMISSION
_RICH_LIGHT_AOVS: Final = OUT_DIRECT | OUT_INDIRECT | OUT_SHADOW
_RICH_HIT_AOVS: Final = OUT_FIRST & ~(_RICH_SURFACE_AOVS | _RICH_LIGHT_AOVS)
_RICH_SHADED: Final = OUT_ANY_COLOR | _RICH_LIGHT_AOVS

# Switch & bound masks for the rich companion module (isotropic 1-tap textures, clearcoat,
# reflections, glass/transmissive layers, and first-hit AOVs — zero 16-tap anisotropy bloat).
_RICH_SWITCHES: Final = (
  toggles.GI
  | toggles.ENV_LIT
  | toggles.ENV_BACKGROUND
  | toggles.SHADOWS
  | toggles.HEADLIGHT
  | toggles.BACKFACE_CULLING
  | toggles.TRANSPARENCY
)
_RICH_BOUND: Final = (
  toggles.SETTING_GI
  | toggles.SETTING_ENV_LIT
  | toggles.GEO_ALL
  | toggles.SHAPE_ALL
  | toggles.FLEX
  | toggles.FLEX_MATERIALS
  | toggles.SCENE_SPOT
  | toggles.SCENE_TWO_SIDED
  | toggles.SCENE_HORIZON_FADE
  | toggles.CLASS_AREA
  | toggles.CLASS_CULLING
  | toggles.CLASS_HEADLIGHT
  | toggles.CLASS_COAT
  | toggles.CLASS_LAYERS
  | toggles.CLASS_GLASS
  | toggles.CLASS_BASE_MAP
  | toggles.CLASS_MAPS
  | toggles.CLASS_LAYER_MAPS
  | toggles.CLASS_MATERIALS
  | toggles.high(
    toggles.MAT_DIFFUSE_ROUGHNESS
    | toggles.MAT_SPECULAR_WEIGHT
    | toggles.MAT_VERTEX_COLORS
    | toggles.LAYER_ANISOTROPY
    | toggles.LAYER_FUZZ
    | toggles.MAT_UNLIT
    | toggles.MAP_NORMAL
    | toggles.MAP_ORM
    | toggles.MAP_EMISSIVE
    | toggles.MAP_OPACITY
    | toggles.MAP_DIFFUSE_ROUGHNESS
    | toggles.SURF_EXT
    | toggles.MAP_UV_SETS
    | toggles.MAP_WORLD_UV
    | toggles.MAP_LIVE_UV
    | toggles.SURF_TRANSMISSIVE
    | toggles.GLASS_SHAPES
    | toggles.TRANSPARENCY
  )
)

_RICH_FEATURES: Final = dataclasses.replace(
  WAVEFRONT_FAST_FEATURES,
  shape_types=tuple(int(t) for t in ShapeType),
  light_forms=0,
  area_lights=True,
  culling=True,
  light_panels=True,
  flex_materials=True,
  specular_weight=True,
  diffuse_roughness=True,
  textures=True,
  anisotropy=1,
  base_color_map=True,
  normal_map=True,
  orm_map=True,
  emissive_map=True,
  opacity_map=True,
  scaled_normal_map=True,
  uv_maps=True,
  live_material_uv=True,
  world_uv=True,
  vertex_colors=True,
  clearcoat=True,
  coat_layer=True,
  coat_normal=True,
  coat_normal_map=True,
  layered_maps=True,
  unlit_emission=True,
  diffuse_roughness_map=True,
  specular_anisotropy=True,
  fuzz=True,
  ies=True,
  light_linking=True,
  glossy=1,
  reflection_shadows=1,
  transparency=True,
  transmissive=True,
  refraction=True,
  glass_shapes=True,
  translucent_shadows=True,
  tinted_shadows=True,
  alpha_cutout=True,
  shadow_samples=1,
  sun_disc=False,
  horizon_fade=True,
  switches=_RICH_SWITCHES,
  bound=_RICH_BOUND,
)

_RICH_FEATURES_ANISO: Final = dataclasses.replace(
  _RICH_FEATURES,
  anisotropy=toggles.TAPS_CAPACITY,
  bound=_RICH_BOUND | toggles.high(toggles.ANISOTROPY | toggles.RUN_COUNTS),
)

# Opaque subset for `refl` (no glass/transmissive/refraction/translucent-shadow codegen).
_RICH_FEATURES_OPAQUE: Final = dataclasses.replace(
  _RICH_FEATURES,
  transparency=False,
  transmissive=False,
  refraction=False,
  glass_shapes=False,
  translucent_shadows=False,
  tinted_shadows=False,
)
_RICH_FEATURES_OPAQUE_ANISO: Final = dataclasses.replace(
  _RICH_FEATURES_OPAQUE,
  anisotropy=toggles.TAPS_CAPACITY,
  bound=_RICH_BOUND | toggles.high(toggles.ANISOTROPY | toggles.RUN_COUNTS),
)
# Lean 1-bounce reflection surface subset (1-tap isotropic, opaque, no opacity_map; keeps
# base/normal/ORM/emissive/scaled_normal/world_uv/live_uv/vertex_colors for exact parity).
_RICH_FEATURES_REFL: Final = dataclasses.replace(
  _RICH_FEATURES_OPAQUE,
  anisotropy=1,
  opacity_map=False,
)


@wp.struct
class RichMaterials:
  """Material carrier for the lazy rich companion OptiX module (embedded once as
  `RichOptixGeometry.cut` directly in `__constant__` `RichLaunchParams`).

  Extends `FastCoatMaterials` with `instance_optics` (glass IOR + Beer-Lambert extinction).
  """

  mesh_adr: wp.array1d[MeshAdr]
  mesh_vert: wp.array1d[wp.vec3]
  mesh_normal: wp.array1d[wp.uint32]
  mesh_face: wp.array1d[wp.vec3i]
  material_texture: wp.array3d[wp.int32]
  material_tex_affine: wp.array3d[tex_affine]
  material_tex_variation: wp.array2d[wp.vec4]
  material_tex_uniform: wp.array2d[bool]
  texture_taps: int
  bits: wp.int32
  material_tex_repeat: wp.array2d[wp.vec2]
  material_uv_world: wp.array2d[uv_xform]
  material_emission: wp.array2d[wp.float32]
  mesh_facetexcoord: wp.array1d[wp.vec3i]
  mesh_facenormal: wp.array1d[wp.vec3i]
  mesh_texcoord: wp.array1d[wp.vec2s]
  material_base_metalness: wp.array2d[wp.float32]
  material_specular_roughness: wp.array2d[wp.float32]
  material_reflectance: wp.array2d[wp.float32]
  instance_shading: wp.array2d[wp.int32]
  textures: wp.array1d[wp.Texture2D]
  tex_size: wp.array1d[wp.vec2]
  tex_layout: wp.array1d[wp.int32]
  mesh_facecolor: wp.array1d[wp.vec3i]
  mesh_color: wp.array1d[wp.vec4]
  material_uv_mapping: wp.array1d[MaterialUvMapping]
  mesh_uv_second: wp.array1d[wp.vec2i]
  # OpenPBR clearcoat layer tables:
  material_layer: wp.array1d[LayerConstants]
  material_coat_color: wp.array2d[wp.vec3]
  material_coat_ior: wp.array2d[wp.float32]
  # Brushed surfaces: (anisotropy, rotation), and the meshes' tangents.
  material_specular_anisotropy: wp.array2d[wp.vec2]
  mesh_tangent: wp.array1d[wp.uint32]
  # Cloth: (fuzz weight, roughness), its colour, and the albedo of its lobe.
  material_fuzz: wp.array2d[wp.vec2]
  material_fuzz_color: wp.array2d[wp.vec3]
  cloth_lut: wp.Texture2D
  # Specular colour, and which glass wins where two overlap.
  surface_ext: wp.array2d[SurfaceExt]
  # Glass / solid dielectric optics (IOR + Beer-Lambert extinction):
  instance_optics: wp.array2d[wp.vec4]
  # The materials' shading models, specular weights and diffuse roughness:
  material_model: wp.array1d[MaterialModel]
  material_specular_weight: wp.array2d[wp.float32]
  material_diffuse_roughness: wp.array2d[wp.float32]
  # Alpha-cutout & emissive area-light panel tables (bound-gated in rich):
  material_alpha_cutoff: wp.array2d[wp.float32]
  mip_coverage: wp.float32
  instance_emitter_light: wp.array1d[wp.int32]


# Concrete OptiX geometry carrying `RichMaterials` once as `geo.cut` (zero duplicated tables,
# slim: omits unread `enabled_instance_ids`, -56 B).
if TYPE_CHECKING:

  class _ShadedGeometry(GeometryFields, Protocol):
    cut: RichMaterials  # pyrefly: ignore[bad-override-mutable-attribute]

  class RichOptixGeometry(OptixFields):
    """The OptiX geometry with the pixel programs' materials."""

    cut: RichMaterials  # pyrefly: ignore[bad-override-mutable-attribute]

else:
  RichOptixGeometry = optix_geometry_type(live_uv=True, carrier=RichMaterials, slim=True)


def rich_materials_from(mats: LayeredMaterials) -> RichMaterials:
  """Copies the material, clearcoat, and glass optics tables of `mats` into `RichMaterials`."""
  rm = RichMaterials()
  _common.copy_fields(rm, mats, _common.COMMON_MATS_FIELDS)
  rm.instance_optics = mats.instance_optics
  rm.material_model = mats.material_model
  rm.material_specular_weight = mats.material_specular_weight
  rm.material_specular_anisotropy = mats.material_specular_anisotropy
  rm.mesh_tangent = mats.mesh_tangent
  rm.material_fuzz = mats.material_fuzz
  rm.material_fuzz_color = mats.material_fuzz_color
  rm.cloth_lut = mats.cloth_lut
  rm.surface_ext = mats.surface_ext
  rm.material_diffuse_roughness = mats.material_diffuse_roughness
  rm.material_alpha_cutoff = mats.material_alpha_cutoff
  rm.mip_coverage = mats.mip_coverage
  rm.instance_emitter_light = mats.instance_emitter_light
  return rm


def rich_geo_from(geo: WavefrontGeo, mats: LayeredMaterials) -> RichOptixGeometry:
  """Packs `geo` (`WavefrontGeo`) and `mats` (`LayeredMaterials`) into one `RichOptixGeometry`."""
  rg = RichOptixGeometry()
  _common.copy_fields(rg, geo, _common.COMMON_GEO_FIELDS)
  rg.cut = rich_materials_from(mats)
  return rg


class Kinds(NamedTuple):
  """Bits of the launch parameters' feature words: kinds of things a scene or a setting uses."""

  build: int = 0  # `geo.bits` and its copies
  build2: int = 0  # `geo.bits2`
  trace: int = 0  # `trace_flags`
  switches: int = 0  # `geo.rt.flags` and its copy
  outputs: int = 0  # `out.bits`
  camera: int = 0  # `cam_model`
  casters: int = 0  # `geo.rt.budget`, the most lamps with a shadow ray (0: all)
  ranked: int = 0  # `geo.rt.light_cap` and `hit_light_cap`, the most lamps a point adds (0: all)
  filtered: int = 0  # `soft_filter`

  def without(self, other: Kinds) -> Kinds:
    """These bits, except those of `other`."""
    return Kinds(*(a & ~b for a, b in zip(self, other, strict=True)))

  def __bool__(self) -> bool:
    """Whether any bit is set."""
    return any(self)


@wp.struct
class Handled:
  """The bits of `Kinds` a program handles: constants for OptiX, which leaves out the code of the
  others (`bound_entries`)."""

  build: int
  build2: int
  trace: int
  switches: int
  outputs: int
  camera: int
  casters: int
  ranked: int
  filtered: int


@wp.struct
class RichLaunchParams:
  """Direct `__constant__` launch parameters (`<= 6,400 B`, well below `7,680 B` and OptiX's
  `8,192 B` cliff) for the lazy rich companion OptiX module. Infrequent aux pointers and curve/
  custom-primitive descriptors live behind the single `aux_ptrs` device table."""

  geo: RichOptixGeometry
  lit: RichLights
  cams: InlineCameras
  env: RichEnvironmentArrays
  out: RichOutputArrays
  aux_ptrs: wp.uint64
  offset: wp.int64
  nunit: int
  unit_offset: int
  nray: int
  trace_flags: int
  # Whether glass colours its shadows. Read, not compiled in: without the constant the warehouse
  # renders in 9 % less time, the classroom in 8 % (OptiX 9, the images are the same).
  tinted_shadows: int
  cam_model: int
  # n for n x n samples per pixel, and which of them this launch traces.
  spp: int
  sample: int
  soft_filter: int
  single_cam_w: int
  single_cam_h: int
  tiles_x: int
  tiles_per_world: int
  tile_ncam: int
  total_threads: int
  barrett_m_tiles: wp.uint32
  barrett_m_ncam: wp.uint32
  barrett_m_tx: wp.uint32
  barrett_m_nray: wp.uint32
  barrett_s_tile: wp.uint32
  # 0: the launch lights pixels; k: the surfaces the glass walk left, from number k - 1 on.
  layers_from: int
  handled: Handled


@wp.struct
class CameraRay:
  """A camera ray on its way through see-through surfaces.

  Fields:
    travelled, spread, width: distance to `origin`, and the pixel's width, growing by `spread`.
    through, tint: share and colour of the light from behind that reaches the camera.
    inside: the solid shape the ray is in (-1: none).
    inst0, inst1: the glasses and liquids it is in."""

  origin: wp.vec3
  direction: wp.vec3
  travelled: float
  spread: float
  width: float
  through: float
  tint: wp.vec3
  inside: int
  inst0: int
  inst1: int


@wp.struct
class ShadePoint:
  """A surface point to light: its frame, its viewer, and what its shadow rays start from.

  Fields:
    nov: cosine between the normal and the view.
    shadow_origin: where rays leave the surface.
    outward, ambient_normal: the geometric normal, and the one ambient light is read with.
    occlusion: the ambient light the material's own map leaves.
    head_dir: the headlight's direction.
    exposure: the world's exposure.
    cone, dist: the pixel's width at the point, and the point's distance.
    translucent: shadow rays pass translucent casters.
    seed, stream: random numbers of the soft shadows' rays.
    px, py, frame: pixel and frame, for the noise of filtered soft shadows.
    thread, mark: the launch thread that shades it, its place among the points with shadow rays;
      and their number with `SHADOW_*` flags."""

  position: wp.vec3
  normal: wp.vec3
  view: wp.vec3
  nov: float
  shadow_origin: wp.vec3
  outward: wp.vec3
  ambient_normal: wp.vec3
  occlusion: float
  instance: int
  head_dir: wp.vec3
  exposure: float
  cone: float
  dist: float
  translucent: wp.bool
  seed: int
  stream: int
  px: int
  py: int
  frame: int
  thread: int
  mark: int


# A point's mark (`RQ_SHADOW_MARK`): the number of its rays, and what else the shadow program does.
SHADOW_COUNT: Final = (1 << 24) - 1
SHADOW_FILTERED: Final = 1 << 24  # its soft shadows go to the filter: the pixel shows one opaque surface
SHADOW_DIRECT: Final = 1 << 25  # its light also goes to the direct output
SHADOW_OUTPUT: Final = 1 << 26  # one more ray, for the shadow output
SHADOW_LIT: Final = 1 << 27  # it has light of lamps without a shadow
SHADOW_SHARED: Final = 1 << 28  # its share of the pixel is not 1
SHADOW_ENDS: Final = 1 << 29  # no other launch adds light to the pixel: the shadow program writes it
SHADOW_FADES: Final = 1 << 30  # its last ray is the next lamp's in rank, which fades in
# Lamps a shadow ray can name (`pack_lamp_light`), and the bit for one that something blocks.
SHADOW_LAMPS: Final = 1 << 16
LAMP_BLOCKED: Final = 1 << 29


@wp.struct
class SampleRay:
  """One of a point's shadow rays to a light.

  Fields:
    weight: its share of the light (0: it goes below the surface).
    traced: False when it is too short to meet anything.
    light_dist, light_radius, is_dir, cone: how far and how large the light is, whether it is a sun,
      and the pixel's width at the point: what the penumbra's width follows from."""

  origin: wp.vec3
  direction: wp.vec3
  length: float
  weight: float
  traced: wp.bool
  light_dist: float
  light_radius: float
  is_dir: wp.bool
  cone: float


@wp.struct
class ShadowSurface:
  """What soft shadows, area lights and cloth need of a point: its normal, its distance, its pixel's
  width there, and the way to it from where its rays start."""

  normal: wp.uint32
  dist: float
  cone: float
  offset: wp.vec3h


@wp.struct
class ShadowRest:
  """Lamps a point leaves out: their light (`pack_light`), that of those also behind the next in
  rank, and how far the next one is from entering (`shadow_budget.fade_margin`)."""

  far: wp.vec2ui
  next_far: wp.vec2ui
  margin: float


@wp.struct
class Wants:
  """What a pixel writes: colour, depth, ids, anything of the first hit, its surface, its light in
  parts, its ambient light for the contact AO; and the depth range along the ray with the factor
  to the camera's axis."""

  rgb: wp.bool
  depth: wp.bool
  seg: wp.bool
  hit: wp.bool
  surface: wp.bool
  light: wp.bool
  ambient: wp.bool
  near: float
  far: float
  depth_scale: float


@wp.struct
class LobeRay:
  """The reflection ray of one specular lobe.

  Fields:
    share: the part of the lobe the ray shows (0: no ray); the rest is prefiltered light.
    spread: the cone's opening.
    open: the light of a ray that hits nothing.
    weight: what the lobe reflects of the ray's light."""

  share: float
  direction: wp.vec3
  spread: float
  open: wp.vec3
  weight: wp.vec3


@wp.struct
class HitLight:
  """Light that the surface a reflection ray meets sends back.

  Fields:
    light: all of it but its suns' that wait for a shadow ray.
    sun: the light of one of those, `lamp`, when nothing is in its way.
    origin, direction: that shadow ray.
    more: another sun is left."""

  light: wp.vec3
  sun: wp.vec3
  lamp: int
  origin: wp.vec3
  direction: wp.vec3
  more: wp.bool


@wp.struct
class Indirect:
  """Light a surface point reflects from its surroundings, the rays that complete it, and the sky's
  share and the probes' light there."""

  light: wp.vec3
  base: LobeRay
  coat: LobeRay
  sky: float
  probes: wp.vec3


@wp.func(inline=True)
def _rich_aux(aux_ptrs: wp.uint64, slot: int) -> wp.uint64:
  """Reads entry `slot` from the device aux table (`0` if unbound)."""
  if aux_ptrs == wp.uint64(0):
    return wp.uint64(0)
  return wp.array(ptr=aux_ptrs, dtype=wp.uint64, shape=(wp.static(AUX_PTRS_LEN),))[slot]


@wp.func(inline=True)
def _aux_face_normal(p: RichLaunchParams, k: int) -> wp.uint32:
  n = int(_rich_aux(p.aux_ptrs, wp.static(AUX_FACE_NORMAL_LEN)))
  return wp.array(ptr=_rich_aux(p.aux_ptrs, wp.static(AUX_FACE_NORMAL_PTR)), dtype=wp.uint32, shape=(n,))[k]


@wp.func(inline=True)
def _aux_curves(p: RichLaunchParams, shared: bool) -> wp.array1d[int]:
  ptr = wp.where(shared, wp.static(AUX_SHARED_CURVE_PTR), wp.static(AUX_CURVE_INST_PTR))
  n = wp.where(shared, wp.static(AUX_SHARED_CURVE_LEN), wp.static(AUX_CURVE_INST_LEN))
  return wp.array(ptr=_rich_aux(p.aux_ptrs, ptr), dtype=int, shape=(int(_rich_aux(p.aux_ptrs, n)),))


# The hit programs' tables, behind `RichLaunchParams.aux_ptrs`.
_AUX_TABLES: Final = hits.HitTables(_aux_face_normal, _aux_curves)


@wp.func(inline=True)
def pack_rq_vec4h(v: wp.vec3, w: float) -> wp.vec4h:
  """Packs `(v.x, v.y, v.z, w)` into coalesced 8 B `wp.vec4h` clamped to finite FP16 range."""
  return wp.vec4h(
    wp.float16(wp.clamp(v[0], -65504.0, 65504.0)),
    wp.float16(wp.clamp(v[1], -65504.0, 65504.0)),
    wp.float16(wp.clamp(v[2], -65504.0, 65504.0)),
    wp.float16(wp.clamp(w, -65504.0, 65504.0)),
  )


@wp.func(inline=True)
def pack_light(v: wp.vec3) -> wp.vec2ui:
  """`v` (not negative) as three 18-bit parts of one power of two: at most 1 in 131,072 of its
  largest channel darker at any brightness, never brighter. No light above 1e-33 becomes black."""
  most = wp.max(v[0], wp.max(v[1], v[2]))
  power = wp.clamp(int(wp.cast(most, wp.uint32) >> wp.uint32(23)), 18, 254)
  scale = wp.cast(wp.uint32((271 - power) << 23), wp.float32)
  r = wp.uint32(wp.clamp(int(v[0] * scale), 0, 262143))
  g = wp.uint32(wp.clamp(int(v[1] * scale), 0, 262143))
  b = wp.uint32(wp.clamp(int(v[2] * scale), 0, 262143))
  return wp.vec2ui(r | (g << wp.uint32(18)), (g >> wp.uint32(14)) | (b << wp.uint32(4)) | (wp.uint32(power) << wp.uint32(22)))


@wp.func(inline=True)
def unpack_light(v: wp.vec2ui) -> wp.vec3:
  """The light `pack_light` stored."""
  part = wp.uint32(262143)
  scale = wp.cast(((v[1] >> wp.uint32(22)) - wp.uint32(17)) << wp.uint32(23), wp.float32)
  g = (v[0] >> wp.uint32(18)) | ((v[1] & wp.uint32(15)) << wp.uint32(14))
  return wp.vec3(float(v[0] & part), float(g), float((v[1] >> wp.uint32(4)) & part)) * scale


@wp.func(inline=True)
def pack_lamp_light(v: wp.vec3, lamp: int) -> wp.vec2ui:
  """`v` as `pack_light`, at most 1 in 4,096 of its largest channel darker, with a lamp's index."""
  most = wp.max(v[0], wp.max(v[1], v[2]))
  power = wp.clamp(int(wp.cast(most, wp.uint32) >> wp.uint32(23)), 18, 254)
  scale = wp.cast(wp.uint32((266 - power) << 23), wp.float32)
  r = wp.uint32(wp.clamp(int(v[0] * scale), 0, 8191))
  g = wp.uint32(wp.clamp(int(v[1] * scale), 0, 8191))
  b = wp.uint32(wp.clamp(int(v[2] * scale), 0, 8191))
  high = wp.uint32(power)
  return wp.vec2ui(
    r | (g << wp.uint32(13)) | (high << wp.uint32(26)),
    b | (wp.uint32(lamp) << wp.uint32(13)) | ((high >> wp.uint32(6)) << wp.uint32(30)),
  )


@wp.func(inline=True)
def unpack_lamp_light(v: wp.vec2ui) -> tuple[wp.vec3, int]:
  """The light and the lamp `pack_lamp_light` stored, without `LAMP_BLOCKED`."""
  part = wp.uint32(8191)
  power = (v[0] >> wp.uint32(26)) | ((v[1] >> wp.uint32(30)) << wp.uint32(6))
  scale = wp.cast((power - wp.uint32(12)) << wp.uint32(23), wp.float32)
  light = wp.vec3(float(v[0] & part), float((v[0] >> wp.uint32(13)) & part), float(v[1] & part)) * scale
  return light, int((v[1] >> wp.uint32(13)) & wp.uint32(65535))


@wp.func(inline=True)
def unpack_rq_vec3(h: wp.vec4h) -> wp.vec3:
  """Unpacks `xyz` from a `wp.vec4h` compact reflection-queue entry."""
  return wp.vec3(float(h[0]), float(h[1]), float(h[2]))


@wp.func(inline=True)
def pack_rq_rgb10a2(v: wp.vec3) -> wp.uint32:
  """Packs bounded `[0, 1]^3` clearcoat weight into 32-bit `RGB10A2` (`max abs <= 4.9e-4`)."""
  r = wp.uint32(wp.clamp(int(v[0] * 1023.0 + 0.5), 0, 1023))
  g = wp.uint32(wp.clamp(int(v[1] * 1023.0 + 0.5), 0, 1023))
  b = wp.uint32(wp.clamp(int(v[2] * 1023.0 + 0.5), 0, 1023))
  return r | (g << wp.uint32(10)) | (b << wp.uint32(20))


@wp.func(inline=True)
def unpack_rq_rgb10a2(u: wp.uint32) -> wp.vec3:
  """Unpacks 32-bit `RGB10A2` clearcoat weight back to `[0, 1]^3`."""
  return wp.vec3(
    float(u & wp.uint32(1023)) * wp.static(1.0 / 1023.0),
    float((u >> wp.uint32(10)) & wp.uint32(1023)) * wp.static(1.0 / 1023.0),
    float((u >> wp.uint32(20)) & wp.uint32(1023)) * wp.static(1.0 / 1023.0),
  )


@wp.func(inline=True)
def pack_rq_world_cam(worldid: int, camid: int) -> wp.uint32:
  """Packs `(worldid < 4M, camid < 1024)` into one `uint32`."""
  return (wp.uint32(camid) << wp.uint32(22)) | (wp.uint32(worldid) & wp.uint32(0x3FFFFF))


def rich_params_size() -> int:
  """Byte size of `RichLaunchParams` (under OptiX's 8,192 B)."""
  return wp.types.type_size_in_bytes(RichLaunchParams)


EVERYTHING: Final = Kinds(*(-1 for _ in Kinds._fields))


@wp.func(inline=True)
def _only_handled(p: RichLaunchParams) -> RichLaunchParams:
  """`p` with the bits cleared that the program does not handle."""
  p.geo.bits = p.geo.bits & p.handled.build
  p.geo.cut.bits = p.geo.cut.bits & p.handled.build
  p.lit.bits = p.lit.bits & p.handled.build
  p.env.bits = p.env.bits & p.handled.build
  p.geo.bits2 = p.geo.bits2 & p.handled.build2
  p.trace_flags = p.trace_flags & p.handled.trace
  p.geo.rt.flags = p.geo.rt.flags & p.handled.switches
  p.env.params.rt.flags = p.env.params.rt.flags & p.handled.switches
  p.out.bits = p.out.bits & p.handled.outputs
  p.cam_model = p.cam_model & p.handled.camera
  p.geo.rt.budget = p.geo.rt.budget & p.handled.casters
  p.geo.rt.light_cap = p.geo.rt.light_cap & p.handled.ranked
  p.geo.rt.hit_light_cap = p.geo.rt.hit_light_cap & p.handled.ranked
  p.soft_filter = p.soft_filter & p.handled.filtered
  return p


if TYPE_CHECKING:

  class SoftwareGeometry(SoftwareFields):
    """The software geometry with the pixel programs' materials."""

    cut: RichMaterials  # pyrefly: ignore[bad-override-mutable-attribute]

  class SoftwareLaunchParams(RichLaunchParams):
    """`RichLaunchParams` over the software traversal's geometry."""

    geo: SoftwareGeometry  # pyrefly: ignore[bad-override-mutable-attribute]

else:
  SoftwareGeometry = _geometry_struct(
    "SoftwarePixelGeometry", SoftwareFields, doc="The software geometry with the pixel programs' materials.", cut=RichMaterials
  )
  _fields = {name: var.type for name, var in RichLaunchParams.vars.items()}
  SoftwareLaunchParams = wp.struct(
    type(
      "SoftwareLaunchParams",
      (),
      {
        "__annotations__": {**_fields, "geo": SoftwareGeometry},
        "__module__": __name__,
        "__qualname__": "SoftwareLaunchParams",
        "__doc__": "`RichLaunchParams` over the software traversal's geometry.",
      },
    )
  )
type PixelParams = RichLaunchParams | SoftwareLaunchParams
# The software programs hand their parameters on by reference: a processor copies all 7 KB at each
# call otherwise, most of the time of a depth image. (OptiX reads them from constant memory.)
SOFTWARE_PARAMS: Final = wp.ref[SoftwareLaunchParams]


@wp.func(inline=True)
@device_generic
def _rich_medium_priority[G: GeometryFields](geo: G, worldid: int, instance: int) -> int:
  """Which of two overlapping glasses or liquids wins: the higher one."""
  if (geo.bits2 & wp.static(toggles.SURF_EXT)) == 0 or instance < 0:
    return 0
  return material.medium_priority(geo.cut, worldid, batched(geo.instance_material, worldid, instance))


@wp.func(inline=True)
@device_generic
def _rich_unpack_medium[G: _ShadedGeometry](geo: G, worldid: int, inst0: int, inst1: int) -> layer.MediumStack:
  """The solids the ray is in. Only their ids live across a ray, not the whole stack."""
  m = layer.empty_medium_stack()
  if inst0 >= 0:
    row0 = geo.cut.instance_optics[inst0, wp.static(ROW_MEDIUM)]
    m.inst0 = inst0
    m.ior0 = row0[wp.static(MEDIUM_IOR)]
    m.sigma0 = wp.vec3(row0[0], row0[1], row0[2])
    m.prio0 = _rich_medium_priority(geo, worldid, inst0)
    if inst1 >= 0:
      row1 = geo.cut.instance_optics[inst1, wp.static(ROW_MEDIUM)]
      m.inst1 = inst1
      m.ior1 = row1[wp.static(MEDIUM_IOR)]
      m.sigma1 = wp.vec3(row1[0], row1[1], row1[2])
      m.prio1 = _rich_medium_priority(geo, worldid, inst1)
  return m


@wp.func(inline=True)
@device_generic
def _rich_track_inside[G: GeometryFields](
  geo: G,
  inside: int,
  hit: Hit,
  direction: wp.vec3,
  medium: layer.MediumStack,
) -> int:
  """Tracks the solid-glass primitive instance the ray continues inside."""
  if (geo.bits2 & wp.static(toggles.GLASS_SHAPES)) != 0:
    if hit.instance_id >= 0 and wp.dot(hit.normal, direction) < 0.0:
      return hit.instance_id
    _ior, _sigma, _prio, active_inst = layer.active_medium(medium)
    if active_inst < 0:
      return -1
    return active_inst
  return inside


@wp.func(inline=True)
def _caster_budget(flags: int, bits2: int, budget: int) -> int:
  """How many lights get a shadow ray at a point (0: all of them)."""
  shadows = wp.static(toggles.SHADOWS)
  if (flags & shadows) == 0 or (bits2 & shadows) == 0:
    return 0
  return wp.min(budget, wp.static(shadow_budget.SLOTS))


@wp.func(inline=True)
def _rich_write_surface_aovs(
  out: RichOutputArrays,
  worldid: int,
  adr: int,
  albedo: wp.vec3,
  normal: wp.vec3,
  roughness: float,
  metallic: float,
  emitted: wp.vec3,
):
  """Writes primary surface AOVs (all branches bound-folded away when `out.bits` lacks them)."""
  bits, half = out.bits, out.half
  if out_on(bits, wp.static(OUT_ALBEDO)):
    put3(out, out_half(half, wp.static(OUT_ALBEDO)), out.table.albedo, worldid, adr, albedo)
  if out_on(bits, wp.static(OUT_NORMAL)):
    put3(out, out_half(half, wp.static(OUT_NORMAL)), out.table.normal, worldid, adr, normal)
  if out_on(bits, wp.static(OUT_ROUGHNESS)):
    put1(out, out_half(half, wp.static(OUT_ROUGHNESS)), out.table.roughness, worldid, adr, roughness)
  if out_on(bits, wp.static(OUT_METALLIC)):
    put1(out, out_half(half, wp.static(OUT_METALLIC)), out.table.metallic, worldid, adr, metallic)
  if out_on(bits, wp.static(OUT_EMISSION)):
    put3(out, out_half(half, wp.static(OUT_EMISSION)), out.table.emission, worldid, adr, emitted)


def make_optix_rays(*, see_through: bool, bound: int):  # noqa: C901, PLR0915 (one trace site per ray kind)
  """(closest, visibility) rays of the OptiX programs. `see_through`: shadows of see-through
  casters are tinted."""
  plane_hit = make_plane_hit(cutouts=True, bound=bound)
  closest = make_closest_ray(cutouts=True, bound=bound)

  @wp.func(inline=True)
  @device_generic
  def _rich_planes_vis[P: PixelParams](
    p: P,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
    use_translucent: bool,
    light_idx: int,
  ) -> wp.vec3:
    """Unified plane shadow visibility (bound-folded opaque early-out, translucent tint, and
    64-bit `shadowLink` masking)."""
    t = wp.vec3(1.0)
    link_on = (p.trace_flags & wp.static(RICH_LIGHT_LINKING)) != 0 and light_idx >= 0
    for k in range(p.geo.plane_ids.shape[0]):
      gi = p.geo.plane_ids[k]
      if link_on and not linking.shadow_linked(p.lit.links[0], light_idx, gi):
        continue
      d, _n = plane_hit(p.geo, p.trace_flags, worldid, gi, origin, direction, True, True)
      if d >= 0.0 and d < max_dist and casts_shadow(p.geo, gi):
        if wp.static(see_through) and use_translucent:
          pt = p.geo.instance_shadow_transmit[gi]
          if wp.max(pt[0], wp.max(pt[1], pt[2])) <= 0.0:
            return wp.vec3(0.0)
          t = wp.cw_mul(t, pt)
        else:
          return wp.vec3(0.0)
    return t

  @wp.func
  @device_generic
  def trace_closest[P: RichLaunchParams](
    p: P,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
  ) -> Hit:
    """The closest hit before `max_dist` (instance -1: none)."""
    return closest(p.geo, p.trace_flags, worldid, origin, direction, max_dist, True, 255)

  @wp.func(inline=True)
  @device_generic
  def _rich_vis_ray[P: RichLaunchParams](
    p: P,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
    use_translucent: bool,
    light_idx: int,
  ) -> tuple[wp.vec3, float]:
    """Light that passes along a shadow ray, and the distance of the opaque blocker (-1: none, or a
    plane)."""
    trace_flags = p.trace_flags
    use_translucent = wp.static(see_through) and use_translucent
    cull = (trace_flags & wp.static(THIN_CULL)) != 0
    mask = wp.uint32(wp.where(cull, 255, 255 & ~wp.static(rt_trace.RAY_MASK_CULL)) & ~wp.static(rt_trace.NO_SHADOW_BITS))
    # One kind of ray call for each structure, chosen by what the version holds (a constant): beside
    # a choice made at run time, OptiX saves much more at each ray.
    held = p.handled.trace
    tints = (wp.static(see_through) and (held & wp.static(THIN_TRANSLUCENT_SHADOWS)) != 0) or (
      held & wp.static(RICH_LIGHT_LINKING)
    ) != 0
    link = wp.where((trace_flags & wp.static(RICH_LIGHT_LINKING)) != 0, light_idx, -1)
    grey = use_translucent and p.tinted_shadows == 0

    t = wp.vec3(1.0)
    if (trace_flags & wp.static(THIN_PLANES)) != 0:
      t = _rich_planes_vis(p, worldid, origin, direction, max_dist, use_translucent, light_idx)
      if wp.max(t[0], wp.max(t[1], t[2])) <= 0.0:
        return wp.vec3(0.0), -1.0
    blocker = float(-1.0)
    for stage in range(2):
      own = stage == 1
      part = wp.where(own, wp.static(THIN_WORLD), wp.static(THIN_SHARED))
      if (held & part) != 0:
        handle = wp.uint64(0)  # nothing to meet
        start = origin
        ray_world = worldid
        span = wp.vec2(1.0, 0.0)
        offset = float(0.0)
        scale = float(1.0)
        alpha = (trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0
        if (trace_flags & part) != 0:
          if own:
            handle = p.geo.rt_handle
            span = rt_trace.clip_to_shadow_cell(p.geo.rt_cell, worldid, origin, direction, max_dist)
            offset = cell_start(span[0], trace_flags, p.geo.cut.mip_coverage)
            scale = rt_trace.world_scale(p.geo.rt_cell, worldid)
            start = rt_trace.to_cell(p.geo.rt_cell, worldid, origin + offset * direction)
          else:
            handle = p.geo.rt_shared
            span = rt_trace.shared_shadow_clip(p.geo.rt_cell, origin, direction, max_dist)
            ray_world = worldid + wp.static(SHARED_RAY)
            alpha = alpha or (trace_flags & wp.static(THIN_SHARED_VISIBLE)) != 0
        # A ray with nothing left to meet is traced too, with an empty mask (`make_closest_ray`).
        meets = span[0] <= span[1] and wp.max(t[0], wp.max(t[1], t[2])) > 0.0
        t_min = wp.where(meets, (span[0] - offset) * scale, 0.0)
        t_max = wp.where(meets, (span[1] - offset) * scale, 0.0)
        seen = wp.where(meets, mask, wp.uint32(0))
        t_blocker = float(-1.0)
        if tints:
          r = intrinsics.optix_trace_shadow_t(handle, start, direction, t_min, t_max, seen, ray_world, t, link, use_translucent)
          t = wp.vec3(r[0], r[1], r[2])
          t_blocker = r[3]
        else:
          t_blocker = native.optix_trace_any_t(handle, start, direction, t_min, t_max, seen, ray_world, alpha)
        if t_blocker >= 0.0:
          t = wp.vec3(0.0)
          blocker = offset + t_blocker / scale
    return wp.where(grey, wp.vec3(t[0]), t), blocker

  return trace_closest, _rich_vis_ray


def make_software_rays(*, cutouts: bool, see_through: bool, bound: int):
  """(closest, visibility) rays of the software kernels (`make_optix_rays`); `cutouts`: they test
  the opacity of what they hit.

  Functions of the launch parameters are inlined: for one that is called, the compiler copies them
  to the stack, and no longer knows that their arrays are in global memory."""
  build = {
    "types": tuple(int(k) for k in ShapeType),
    "trees": (True, True, True, True, PLANES_SOME),
    "cull_backfaces": True,
    "two_sided": True,
    "alpha": cutouts,
    "switches": toggles.BACKFACE_CULLING,
    "bound": bound,
  }
  closest, _any = query.make_trace(**build, ordered=True)
  light_ray = query.make_light_ray(**build)

  @wp.func(inline=True)
  @concrete(p=SOFTWARE_PARAMS)
  def trace_closest(p: PixelParams, worldid: int, origin: wp.vec3, direction: wp.vec3, max_dist: float) -> Hit:
    """The closest hit before `max_dist` (instance -1: none)."""
    return closest(p.geo, worldid, origin, direction, max_dist)

  @wp.func
  @concrete(p=SOFTWARE_PARAMS)
  def visibility(
    p: PixelParams,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
    use_translucent: bool,
    light_idx: int,
  ) -> tuple[wp.vec3, float]:
    """Light that passes along a shadow ray, and the distance of the opaque blocker (-1: none)."""
    links = EVERY_GROUP
    if (p.trace_flags & wp.static(RICH_LIGHT_LINKING)) != 0 and light_idx >= 0:
      links = p.lit.links[0].shadow[light_idx]
    return light_ray(p.geo, worldid, origin, direction, max_dist, links, wp.static(see_through) and use_translucent)

  return trace_closest, visibility


class Programs(Protocol):
  """A Warp module that keeps the selected programs (`ProgramModule`)."""

  module: wp.Module

  def program(self, name: str) -> Callable[[Callable[[RichLaunchParams], None]], None]:
    """Decorator adding a function of the launch parameters as program `name`."""
    ...


def _optix_raygen(programs: Programs, name: str) -> Callable[[Callable[..., None]], None]:
  """Registers `body(p, index)` as the ray generation program `name`."""

  def decorator(body: Callable[..., None]) -> None:
    """The program calling `body` with its launch index."""

    @programs.program(name)
    def entry(p: RichLaunchParams):
      body(_only_handled(p), native.optix_launch_index())

  return decorator


@final
class SoftwareModule:
  """The Warp module of one pixel program's kernel."""

  def __init__(self, cutouts: bool, program: str) -> None:
    """An empty module for `program`."""
    build = "_cutouts" if cutouts else ""
    self.module = wp.get_module(f"raywarp_software_{program.removeprefix('__raygen__')}{build}")
    wp.set_module_options(
      {
        "enable_backward": False,
        "block_dim": SOFTWARE_BLOCK,
        "fast_math": True,
        "max_unroll": kernel_structs.MAX_UNROLL,
        **query.module_options((True, True, True, True, PLANES_SOME)),
      },
      self.module,
    )

  def program(self, name: str) -> Callable[[Callable[[RichLaunchParams], None]], None]:
    """Hit programs belong to OptiX: the software traversal finds hits itself."""
    raise NotImplementedError(name)


def _pixel_kernel(module: wp.Module, name: str, body: Callable[..., None]) -> wp.Kernel:
  """The kernel calling `body` with its thread's index, counted from `first` (a launch may run in
  bands)."""

  @wp.kernel(
    module=module,
    name=name,
    enable_backward=False,
    cuda_max_registers=SOFTWARE_REGISTERS,
    grid_stride=False,
  )
  @concrete(p=SoftwareLaunchParams)
  def entry(p: RichLaunchParams, first: int):
    body(p, first + wp.tid())

  return entry


def _software_raygen(programs: Programs, name: str) -> Callable[[Callable[..., None]], None]:
  """Registers `body(p, index)` as the kernel `name`."""

  def decorator(body: Callable[..., None]) -> None:
    """Adds the kernel to the module."""
    _pixel_kernel(programs.module, name.replace("__raygen__", "software_"), body)

  return decorator


@dataclasses.dataclass(frozen=True, kw_only=True)
class PixelTracer:
  """What differs between the pixel programs of the two tracers: the launch parameters' struct,
  how rays are traced, and how a program is registered."""

  software: bool
  params: object  # a struct type, or a `wp.ref` to one
  geometry: type
  rays: Callable[..., tuple[Callable[..., Hit], Callable[..., tuple[wp.vec3, float]]]]
  programs: Callable[[str], Programs]
  raygen: Callable[[Programs, str], Callable[[Callable[..., None]], None]]


OPTIX: Final = PixelTracer(
  software=False,
  params=RichLaunchParams,
  geometry=RichOptixGeometry,
  rays=make_optix_rays,
  programs=functools.partial(ProgramModule, RichLaunchParams),
  raygen=_optix_raygen,
)


def software_tracer(*, cutouts: bool) -> PixelTracer:
  """The software traversal, with cut-out materials or without.

  A build of its own for them: the test inside the traversal needs registers, and franka with FAST
  at 512 worlds of 128 x 128 takes 26.5 ms with it and 22.0 without, which no scene without a
  cut-out should pay."""
  return PixelTracer(
    software=True,
    params=SOFTWARE_PARAMS,
    geometry=SoftwareGeometry,
    rays=functools.partial(make_software_rays, cutouts=cutouts),
    programs=functools.partial(SoftwareModule, cutouts),
    raygen=_software_raygen,
  )


def build_rich(program: str, tracer: PixelTracer = OPTIX) -> wp.Module:  # noqa: C901, PLR0915  # every program of `RichLaunchParams`
  """The Warp module of `program`: one of `RICH_RAYGENS`, or `HIT_PROGRAMS`. Each handles every
  scene: what a frame does not use (anisotropic taps, IES profiles, light linking) is
  off in its bound launch parameters, and OptiX removes that code."""
  is_refl = program == RICH_REFL
  is_glass = program == RICH_GLASS
  is_walk = program == RICH_GLASS_WALK
  is_glass_bounce = program == RICH_GLASS_BOUNCE
  is_any_bounce = program == RICH_BOUNCE or is_glass_bounce
  is_shadow = program == RICH_SHADOW
  is_pixel = is_refl or is_glass
  is_any_glass = is_glass or is_walk or is_glass_bounce or is_shadow
  programs = tracer.programs(program)
  geo_bound = _RICH_BOUND
  params = tracer.params

  feat = _RICH_FEATURES if is_any_glass else _RICH_FEATURES_OPAQUE
  primary_feat = _RICH_FEATURES_ANISO if is_any_glass else _RICH_FEATURES_OPAQUE_ANISO
  _rich_trace_closest, _rich_vis_ray = tracer.rays(see_through=is_any_glass, bound=geo_bound)
  show_pixel = display.make_show_pixel(make_display(graded=False))
  bg_fn = make_background(feat)
  layers = material.layers_of(feat)
  shape_normal_fn = make_shape_normal(feat, has_mesh=True, has_primitive=True)
  uv_frame_primary = make_uv_frame(primary_feat, has_mesh=True, has_primitive=True)
  uv_maps_primary = make_uv_maps(primary_feat)
  taps_primary = make_taps(primary_feat)
  roles_primary = maps.make_bound_roles(primary_feat)
  uv_frame_refl = make_uv_frame(_RICH_FEATURES_REFL, has_mesh=True, has_primitive=True)
  uv_maps_refl = make_uv_maps(_RICH_FEATURES_REFL)
  taps_refl = make_taps(_RICH_FEATURES_REFL)
  roles_refl = maps.make_bound_roles(_RICH_FEATURES_REFL)
  layer_inputs = make_layer_inputs(feat)
  shape_tangent = make_shape_tangent(feat, has_mesh=True, has_primitive=True)
  layer_frame = make_layer_frame(feat)
  lobes_fn = material.lobes_of(feat)
  bsdf_fn = lighting.make_bsdf_eval(feat)
  diffuse_fn = material.diffuse_parameters(enabled=True)
  weight_of = material.specular_weight_parameter(enabled=True)
  cover_fn = layer.make_coverage(_RICH_FEATURES, fold=True) if (is_glass or is_walk) else None
  write_hit_fn = first_hit.make_write_hit(feat)
  mark_image = make_mark_image(_common.optix_pose, _common.optix_pose_column)
  mark_mirrored = make_mark_mirrored(_common.optix_pose, _common.optix_pose_column)
  relative_emission = material.make_relative_emission(feat)

  @wp.func(inline=True)
  def _rich_ltc_base(
    lit: RichLights,
    lobes: Lobes,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
  ) -> tuple[wp.vec3, wp.vec4, wp.vec3]:
    """Compact 10-float LTC base `(t1, minv4, spec)` held across light loops instead of 208 B
    `ltc.Frame` (`t2 = cross(normal, t1)` and optional coat LTC are reconstructed only on area
    lights, saving ~8-14 live registers across every shadow `optixTrace` call)."""
    t1, _t2 = ltc.view_axes(normal, view)
    scale = wp.static(float(ltc.LTC_SIZE - 1) / float(ltc.LTC_SIZE))
    bias = wp.static(0.5 / float(ltc.LTC_SIZE))
    uv = wp.vec2(lobes.perceptual_roughness * scale + bias, wp.sqrt(wp.max(1.0 - nov, 0.0)) * scale + bias)
    m = texture.tex2d_f4(lit.ltc_minv, uv[0], uv[1])
    mag = texture.tex2d_f2(lit.ltc_mag, uv[0], uv[1])
    f0 = lobes.f0
    f90 = lobes.f90
    spec_f = f0 * mag[0] + (f90 - f0) * mag[1]
    if lobes.has_f82_tint:
      spec_f = wp.max(spec_f - brdf.f82_dip(f0, f90, lobes.f82_tint, nov) * mag[0], wp.vec3(0.0))
    return t1, m, wp.cw_mul(spec_f, lobes.energy_comp)

  @wp.func(inline=True)
  def _rich_coat_ltc(
    lit: RichLights,
    lobes: Lobes,
    nov: float,
  ) -> tuple[wp.mat33, float]:
    """On-demand clearcoat LTC `(coat_minv, coat_spec)` for coated area-light pixels."""
    scale = wp.static(float(ltc.LTC_SIZE - 1) / float(ltc.LTC_SIZE))
    bias = wp.static(0.5 / float(ltc.LTC_SIZE))
    layered = (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0
    f0c = wp.where(layered, lobes.coat_f0, wp.static(material.COAT_F0))
    nov_c = wp.where(layered, lobes.coat_nov, nov)
    uvc = wp.vec2(lobes.coat_roughness * scale + bias, wp.sqrt(wp.max(1.0 - nov_c, 0.0)) * scale + bias)
    mc = texture.tex2d_f4(lit.ltc_minv, uvc[0], uvc[1])
    magc = texture.tex2d_f2(lit.ltc_mag, uvc[0], uvc[1])
    return wp.mat33(mc[0], 0.0, mc[1], 0.0, mc[2], 0.0, mc[3], 0.0, 1.0), lobes.coat * (f0c * magc[0] + (1.0 - f0c) * magc[1])

  @wp.func(inline=True)
  def _rich_eval_area_light(
    lit: RichLights,
    light: area_lights.AreaLight,
    ltc_t1: wp.vec3,
    ltc_m: wp.vec4,
    ltc_spec: wp.vec3,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
    lobes: Lobes,
    point: wp.vec3,
    coated: bool,
  ) -> wp.vec3:
    """Inline LTC area-light evaluation from compact 10-float `(ltc_t1, ltc_m, ltc_spec)` with
    separate geometric `coat_normal` LTC frame when `CLASS_LAYERS` is active."""
    window = area_lights.range_window(light, point, normal)
    if window <= 0.0:
      return wp.vec3(0.0)
    fr = ltc.Frame()
    fr.t1 = ltc_t1
    fr.t2 = wp.cross(normal, ltc_t1)
    fr.n = normal
    has_fuzz = (lobes.bits2 & wp.static(toggles.LAYER_FUZZ)) != 0 and lobes.fuzz_weight > 0.0
    has_diff = has_fuzz or wp.length_sq(lobes.diffuse_color) > 0.0
    has_coat = coated and (lobes.bits & wp.static(toggles.CLASS_COAT)) != 0 and lobes.coat > 0.0
    base_minv = wp.mat33(ltc_m[0], 0.0, ltc_m[1], 0.0, ltc_m[2], 0.0, ltc_m[3], 0.0, 1.0)
    anisotropic = (lobes.bits2 & wp.static(toggles.LAYER_ANISOTROPY)) != 0 and lobes.anisotropy > 0.0
    coat_spec = float(0.0)
    spec_ff = float(0.0)
    diff_ff = float(0.0)
    coat_ff = float(0.0)
    # One lobe after the other, each with the light seen from its own axes, so that the registers
    # hold one view of the light at a time.
    shape = area_lights.local_shape(light, point, fr)
    if has_diff:
      diff_ff = area_lights.shape_integral(shape, wp.identity(3, dtype=float))
    if has_coat:
      coat_minv, coat_spec = _rich_coat_ltc(lit, lobes, nov)
      coat_shape = shape
      if (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0:
        t1, t2 = ltc.view_axes(lobes.coat_normal, view)
        coat_shape = area_lights.local_shape(light, point, ltc.with_axes(fr, t1, t2, lobes.coat_normal))
      coat_ff = area_lights.shape_integral(coat_shape, coat_minv)
    if anisotropic:
      bent = material.bent_normal(lobes, normal, view)
      t1, t2 = ltc.view_axes(bent, view)
      shape = area_lights.local_shape(light, point, ltc.with_axes(fr, t1, t2, bent))
    spec_ff = area_lights.shape_integral(shape, base_minv)
    radiance = light.radiance * window
    base = wp.cw_mul(lobes.diffuse_color * diff_ff + ltc_spec * spec_ff, radiance)
    coat = wp.vec3(0.0)
    if has_coat:
      coat = radiance * (coat_spec * coat_ff)
    sheen = wp.vec3(0.0)
    if has_fuzz:
      fr.view = view
      toward = wp.normalize(light.center - point)
      sheen = wp.cw_mul(area_lights.fuzz_toward(lobes, fr, toward), radiance) * (wp.pi * diff_ff)
    return layers(lobes, base, coat, lobes.coat_nov, sheen)

  @wp.func(inline=True)
  @concrete(p=params)
  def _lens_model(p: PixelParams, pix: camera.Pixel) -> int:
    """The camera's lens model: one for all cameras (bound), or each camera's own."""
    if p.cam_model != wp.static(CAM_DISTORTION):
      return p.cam_model
    projection = pix.lens.projection
    if projection == wp.static(int(ProjectionType.FISHEYE)):
      return wp.static(RICH_CAM_FISHEYE)
    if projection == wp.static(int(ProjectionType.DOUBLE_SPHERE)):
      return wp.static(RICH_CAM_DOUBLE_SPHERE)
    if projection == wp.static(int(ProjectionType.FTHETA)):
      return wp.static(RICH_CAM_FTHETA)
    return wp.static(RICH_CAM_OPENCV)

  @wp.func(inline=True)
  @concrete(p=params)
  def _ray_bundle(p: PixelParams) -> kernel_structs.RayBundle:
    """The cameras' own rays (`RICH_CAM_BUNDLE`)."""
    b = kernel_structs.RayBundle()
    n = int(_rich_aux(p.aux_ptrs, wp.static(AUX_BUNDLE_LEN)))
    b.ray_origin = wp.array(ptr=_rich_aux(p.aux_ptrs, wp.static(AUX_BUNDLE_ORIGIN_PTR)), dtype=wp.vec3, shape=(n,))
    b.ray_direction = wp.array(ptr=_rich_aux(p.aux_ptrs, wp.static(AUX_BUNDLE_DIRECTION_PTR)), dtype=wp.vec3, shape=(n,))
    b.ray_cone = wp.array(ptr=_rich_aux(p.aux_ptrs, wp.static(AUX_BUNDLE_CONE_PTR)), dtype=wp.vec2, shape=(n,))
    b.ray_adr = wp.array(ptr=_rich_aux(p.aux_ptrs, wp.static(AUX_BUNDLE_ADR_PTR)), dtype=wp.int32, shape=(p.cams.nrender,))
    b.ray_res = wp.array(ptr=_rich_aux(p.aux_ptrs, wp.static(AUX_BUNDLE_RES_PTR)), dtype=wp.vec2i, shape=(p.cams.nrender,))
    b.ray_world_stride = int(_rich_aux(p.aux_ptrs, wp.static(AUX_BUNDLE_STRIDE)))
    return b

  @wp.func(inline=True)
  def _lens_ray(model: int, pix: camera.Pixel, subdiv: int, sx: int, sy: int) -> tuple[wp.vec3, wp.vec3, bool]:
    """Camera-frame (direction, origin, valid) of the lens's ray through a sub-pixel."""
    if model == wp.static(CAM_PINHOLE) or model == wp.static(RICH_CAM_OPENCV):
      direction, offset = camera.camera_frame_ray(pix, subdiv, sx, sy)
      if model == wp.static(CAM_PINHOLE):
        return direction, offset, True
      bent, bent_offset, valid = camera.opencv_ray(pix, direction, offset)
      return bent, bent_offset, valid
    direction = wp.vec3(0.0)
    valid = bool(False)
    if model == wp.static(RICH_CAM_FISHEYE):
      direction, valid = camera.fisheye_frame_ray(pix, subdiv, sx, sy)
    elif model == wp.static(RICH_CAM_DOUBLE_SPHERE):
      direction, valid = camera.double_sphere_frame_ray(pix, subdiv, sx, sy)
    else:
      direction, valid = camera.ftheta_frame_ray(pix, subdiv, sx, sy)
    return direction, wp.vec3(0.0), valid

  @wp.func(inline=True)  # a call would hide the arrays' memory space (`make_software_rays`)
  @concrete(p=params)
  def _rich_camera_ray_and_cone(
    p: PixelParams, pix: camera.Pixel, subdiv: int, sx: int, sy: int
  ) -> tuple[wp.vec3, wp.vec3, float, wp.vec3, float, float]:
    """World (origin, direction, length), depth axis, and pixel cone (spread, width) of the camera
    ray through sub-pixel (sx, sy) of subdiv x subdiv."""
    spread = float(0.0)
    width = float(0.0)
    model = _lens_model(p, pix)
    along = wp.vec3(0.0, 0.0, -1.0)
    direction = along
    offset = wp.vec3(0.0)
    valid = bool(False)
    if model == wp.static(RICH_CAM_BUNDLE):
      rays = _ray_bundle(p)
      spread, width = primary.bundle_cone(rays, pix)
      d, o = primary.bundle_ray(rays, pix, subdiv, sx, sy)
      if wp.length_sq(d) != 0.0:
        direction = d
        offset = o
        valid = True
    else:
      # Not in the loop: an image without colour has no loop, and would round the ray otherwise.
      direction, offset, valid = _lens_ray(model, pix, subdiv, sx, sy)
      centre = direction
      centre_offset = offset
      # For the cone, the pixel centre's ray and its right or left neighbour's.
      for k in range(3):
        if not valid or (k == 0 and subdiv <= 1):
          continue
        d, o, ok = _lens_ray(model, pix, 1, wp.where(k == 0, 0, wp.where(k == 1, 1, -1)), 0)
        if k == 0:
          if not ok:
            break
          centre = d
          centre_offset = o
        elif ok:
          spread = wp.length(d - centre) * pix.lens.footprint
          width = wp.length(o - centre_offset) * pix.lens.footprint
          break
    if (p.trace_flags & wp.static(RICH_RAY_DOF)) != 0 and valid and pix.lens.aperture_radius > 0.0:
      direction, offset = camera.thin_lens_ray(pix, direction, offset, subdiv, sx, sy)
    # Wide lenses and ray bundles measure depth along the ray, the others along the camera's axis.
    planar = model == wp.static(CAM_PINHOLE) or model == wp.static(RICH_CAM_OPENCV)
    axis = wp.where(planar, direction, along)
    near = camera.near_ray_dist(axis, pix.lens.znear)
    length = wp.where(valid, wp.max(camera.max_ray_dist(axis, pix.lens.zfar) - near, 0.0), 0.0)
    direction = pix.rot @ direction
    return pix.pos + pix.rot @ offset + direction * near, direction, length, axis, spread, width

  @wp.func(inline=True)
  @concrete(p=params)
  def _sample_ray(p: PixelParams, pix: camera.Pixel) -> tuple[wp.vec3, wp.vec3, float, wp.vec3, float, float]:
    """The camera ray of the launch's sample of the pixel (`_rich_camera_ray_and_cone`)."""
    subdiv = p.spp
    if p.sample == 0 and (p.trace_flags & wp.static(RICH_CENTRED_FIRST)) != 0:
      subdiv = 1
    row = p.sample // p.spp
    origin, direction, length, axis, spread, width = _rich_camera_ray_and_cone(p, pix, subdiv, p.sample - row * p.spp, row)
    if p.sample > 0:
      spread = spread / float(p.spp)
      width = width / float(p.spp)
    return origin, direction, length, axis, spread, width

  if is_walk:

    @wp.func(inline=True)
    @concrete(p=params)
    def _rich_leave_hit(
      p: PixelParams,
      worldid: int,
      gi: int,
      origin: wp.vec3,
      direction: wp.vec3,
      hit: Hit,
    ) -> Hit:
      """Analytic solid-glass exit face query for sphere/box/capsule."""
      gtype = p.geo.instance_type[gi]
      if gtype != int(ShapeType.SPHERE) and gtype != int(ShapeType.BOX) and gtype != int(ShapeType.CAPSULE):
        return hit
      if (p.trace_flags & wp.static(THIN_CULL)) != 0:
        if (p.trace_flags & wp.static(THIN_TWO_SIDED)) != 0:
          if (p.geo.instance_twosided[gi] & wp.static(TWO_SIDED)) == 0:
            return hit
        else:
          return hit
      pos, rot = _common.optix_pose(p.geo, worldid, gi)
      size = batched(p.geo.instance_size, worldid, gi)
      d = float(-1.0)
      n = wp.vec3(0.0)
      if gtype == int(ShapeType.SPHERE):
        d, n = ray_sphere(pos, size[0] * size[0], origin, direction)
      elif gtype == int(ShapeType.BOX):
        d, n = rt_trace._box_exit(pos, rot, size, origin, direction)
      else:
        d, n = ray_capsule(pos, rot, size, origin, direction)
      if hit.instance_id < 0:
        accept = d >= 0.0 and d < hit.dist
      else:
        tol = wp.static(RAY_TOL_REL) * wp.max(hit.dist, 1.0)
        tie = wp.abs(d - hit.dist) <= tol and gi > hit.instance_id
        accept = d >= 0.0 and (d < hit.dist - tol or tie)
      if accept:
        hit.instance_id = gi
        hit.dist = d
        hit.normal = n
        hit.bary_u = 0.0
        hit.bary_v = 0.0
        hit.face_id = -1
        hit.mesh_id = -1
      return hit

  @wp.func(inline=True)
  @concrete(p=params)
  def _rich_write_geometry(
    p: PixelParams,
    worldid: int,
    adr: int,
    wants: wp.ref[Wants],
    hit: Hit,
    origin: wp.vec3,
    direction: wp.vec3,
  ):
    """Writes depth, seg, and bound-folded first-hit AOVs (`semantic`, `position`, `uv`,
    `material`, `geometric`)."""
    out = p.out
    _common.write_geometry_core(
      out,
      p.trace_flags,
      worldid,
      adr,
      wants.depth,
      wants.seg,
      wants.near,
      wants.far,
      wants.depth_scale,
      hit,
    )
    if out_on(out.bits, wp.static(_RICH_HIT_AOVS)):
      write_hit_fn(p.geo, out, worldid, adr, hit, origin, direction)

  @wp.func(inline=True)
  @concrete(p=params)
  def _add_indirect(p: PixelParams, worldid: int, adr: int, light: wp.vec3, scale: float):
    """Adds the light of a pixel's reflection rays, times `scale`, to its indirect output."""
    if scale <= 0.0 or not out_on(p.out.bits, wp.static(OUT_INDIRECT)):
      return
    table = p.out.table
    half = out_half(p.out.half, wp.static(OUT_INDIRECT))
    total = get3(p.out, half, table.indirect, worldid, adr) + light * scale
    put3(p.out, half, table.indirect, worldid, adr, total)

  @wp.func(inline=True)
  @concrete(p=params)
  def _rich_write_pixel(
    p: PixelParams,
    worldid: int,
    camid: int,
    adr: int,
    rad: wp.vec3,
    covered: float,
  ):
    """Writes a pixel's light to its outputs; with several samples, the mean after the last one."""
    if p.spp > 1:
      slots = p.cams.camera_pos.shape[0] * p.nray
      sums = wp.array(ptr=_rich_aux(p.aux_ptrs, wp.static(AUX_SPP_ACCUM_PTR)), dtype=wp.vec4, shape=(slots,))
      mean = display.add_sample(sums, worldid * p.nray + adr, p.sample, p.spp * p.spp, rad, covered)
      if p.sample + 1 < p.spp * p.spp:
        return
      rad = wp.vec3(mean[0], mean[1], mean[2])
      covered = mean[3]
    cam = int(0)
    cam_adr = int(0)
    npix = p.single_cam_w * p.single_cam_h
    if (p.trace_flags & wp.static(THIN_SINGLE_CAM)) == 0 or (p.trace_flags & wp.static(FAST_UNIFORM_MULTICAM)) != 0:
      res = p.cams.camera_res[camid]
      cam = camid
      cam_adr = p.cams.lens[camid].adr
      npix = res[0] * res[1]
    show_pixel(p.cams, p.env, p.out, worldid, cam, adr, cam_adr, npix, rad, covered)

  @wp.func(inline=True)
  @concrete(p=params)
  def _rich_apply_rolling_shutter(p: PixelParams, worldid: int, pix: camera.Pixel) -> camera.Pixel:
    """Applies precomputed per-scanline rolling-shutter pose when `RICH_ROLLING_SHUTTER` is on."""
    rs_pos_ptr = _rich_aux(p.aux_ptrs, wp.static(AUX_RS_POS_PTR))
    if (p.trace_flags & wp.static(RICH_ROLLING_SHUTTER)) != 0 and rs_pos_ptr != wp.uint64(0):
      rs_ncam = int(_rich_aux(p.aux_ptrs, wp.static(AUX_RS_NCAM)))
      rs_stride = int(_rich_aux(p.aux_ptrs, wp.static(AUX_RS_STRIDE)))
      rs_rot_ptr = _rich_aux(p.aux_ptrs, wp.static(AUX_RS_ROT_PTR))
      n_rs = p.cams.camera_pos.shape[0] * rs_ncam * rs_stride
      slot = (worldid * rs_ncam + pix.camid) * rs_stride + pix.py
      pix.pos = wp.array(ptr=rs_pos_ptr, dtype=wp.vec3, shape=(n_rs,))[slot]
      pix.rot = wp.array(ptr=rs_rot_ptr, dtype=wp.mat33, shape=(n_rs,))[slot]
    return pix

  @wp.func(inline=True)
  @concrete(p=params)
  def _rich_shadow_seed_stream(
    p: PixelParams,
    worldid: int,
    cam_adr: int,
    px: int,
    py: int,
    width: int,
    sub_idx: int,
  ) -> tuple[int, int]:
    """The seed and stream of a pixel's shadow samples (`RICH_SOFT_SHADOWS`)."""
    if (p.trace_flags & wp.static(RICH_SOFT_SHADOWS)) == 0:
      return 0, 0
    seed_val = int(0)
    seed_ptr = _rich_aux(p.aux_ptrs, wp.static(AUX_SEED_PTR))
    if seed_ptr != wp.uint64(0):
      seed_val = wp.array(ptr=seed_ptr, dtype=wp.int32, shape=(1,))[0]
    sh_seed = ray_seeds.shading_seed(seed_val, worldid, cam_adr, px, py, width)
    tf_ptr = _rich_aux(p.aux_ptrs, wp.static(AUX_TEMPORAL_FRAME_PTR))
    if tf_ptr != wp.uint64(0):
      tframe = wp.array(ptr=tf_ptr, dtype=wp.int32, shape=(p.cams.camera_pos.shape[0],))[worldid]
      return sh_seed, ray_seeds.temporal_pixel_stream(2 * sub_idx, tframe)
    return sh_seed, ray_seeds.pixel_stream(2 * sub_idx)

  @wp.func(inline=True)
  @concrete(p=params)
  def _rich_apply_taa_jitter(p: PixelParams, worldid: int, pix: camera.Pixel) -> camera.Pixel:
    """Applies per-world Halton TAA sub-pixel jitter when `RICH_TAA_MOTION` is bound on."""
    jitter_ptr = _rich_aux(p.aux_ptrs, wp.static(AUX_JITTER_PTR))
    if (p.trace_flags & wp.static(RICH_TAA_MOTION)) != 0 and jitter_ptr != wp.uint64(0):
      if (pix.lens.wants & wp.static(kernel_structs.WANT_RGB)) != 0:
        pix.jitter = wp.array(ptr=jitter_ptr, dtype=wp.vec2, shape=(p.cams.camera_pos.shape[0],))[worldid]
    return pix

  @wp.func(inline=True)
  @concrete(p=params)
  def _rich_store_primary_vis(p: PixelParams, local_unit: int, adr: int, hit: Hit):
    """Stores chunk-local primary `instance_id` (and optional `dist` only when `OUT_DEPTH` is
    absent) for `make_write_rich_motion`."""
    vis_inst_ptr = _rich_aux(p.aux_ptrs, wp.static(AUX_VIS_INST_PTR))
    if (p.trace_flags & wp.static(RICH_TAA_MOTION)) != 0 and vis_inst_ptr != wp.uint64(0):
      n_slots = p.nunit * p.nray
      slot = local_unit * p.nray + adr
      wp.array(ptr=vis_inst_ptr, dtype=wp.int32, shape=(n_slots,))[slot] = hit.instance_id
      vis_t_ptr = _rich_aux(p.aux_ptrs, wp.static(AUX_VIS_T_PTR))
      if vis_t_ptr != wp.uint64(0):
        wp.array(ptr=vis_t_ptr, dtype=wp.float32, shape=(n_slots,))[slot] = hit.dist

  @wp.func(inline=True)
  @concrete(p=params)
  def _rich_clear_soft_buf(p: PixelParams, local_unit: int, adr: int):
    """Marks pixel as having no filtered soft shadow (`state = 0`) in chunk-local `soft_meta`."""
    soft_meta_ptr = _rich_aux(p.aux_ptrs, wp.static(AUX_SOFT_META_PTR))
    if p.soft_filter != 0 and soft_meta_ptr != wp.uint64(0):
      n_slots = p.nunit * p.nray
      wp.array(ptr=soft_meta_ptr, dtype=wp.uint32, shape=(n_slots,))[local_unit * p.nray + adr] = wp.uint32(0)

  @wp.func(inline=True)
  @concrete(p=params)
  def _rich_soft_tframe(p: PixelParams, worldid: int) -> int:
    """Temporal frame counter for 1-ray blue-noise jitter (`0` when temporal state absent)."""
    if p.soft_filter == 0:
      return 0
    tf = int(0)
    tf_ptr = _rich_aux(p.aux_ptrs, wp.static(AUX_TEMPORAL_FRAME_PTR))
    if tf_ptr != wp.uint64(0):
      tf = wp.array(ptr=tf_ptr, dtype=wp.int32, shape=(p.cams.camera_pos.shape[0],))[worldid]
    seed_ptr = _rich_aux(p.aux_ptrs, wp.static(AUX_SEED_PTR))
    if seed_ptr != wp.uint64(0):
      tf = tf + wp.array(ptr=seed_ptr, dtype=wp.int32, shape=(1,))[0]
    return tf & 1023

  @wp.func(inline=True)
  @concrete(p=params)
  def _rich_store_soft_buf(
    p: PixelParams,
    local_unit: int,
    adr: int,
    soft_sum: wp.vec3,
    unsh_sum: wp.vec3,
    pen_px: float,
    hit_dist: float,
    normal: wp.vec3,
    soft_state: int,
  ):
    """Writes chunk-local 12 B/px (`3 x uint32`, L2-resident) soft-shadow filter buffers:
    - `soft_meta`: `oct12_n[0..11] | logz10[12..21] | pen8[22..29] | state2[30..31]`
    - `unsh_buf`: RGB9E5 HDR unshadowed direct light (read once at center pixel on edges)
    - `soft_buf`: RGB8 visibility ratio `soft_sum / unsh_sum` (only written on `state == 3`)."""
    soft_meta_ptr = _rich_aux(p.aux_ptrs, wp.static(AUX_SOFT_META_PTR))
    if p.soft_filter != 0 and soft_meta_ptr != wp.uint64(0):
      n_slots = p.nunit * p.nray
      slot = local_unit * p.nray + adr
      if soft_state == 0:
        wp.array(ptr=soft_meta_ptr, dtype=wp.uint32, shape=(n_slots,))[slot] = wp.uint32(0)
        return
      geom_meta = shadow_penumbra.pack_geom_meta(normal, hit_dist)
      meta = shadow_penumbra.pack_soft_meta(geom_meta, pen_px, soft_state)
      if soft_state == 3:
        vr = wp.where(unsh_sum[0] > 1.0e-12, wp.clamp(soft_sum[0] / wp.max(unsh_sum[0], 1.0e-12), 0.0, 1.0), 1.0)
        vg = wp.where(unsh_sum[1] > 1.0e-12, wp.clamp(soft_sum[1] / wp.max(unsh_sum[1], 1.0e-12), 0.0, 1.0), 1.0)
        vb = wp.where(unsh_sum[2] > 1.0e-12, wp.clamp(soft_sum[2] / wp.max(unsh_sum[2], 1.0e-12), 0.0, 1.0), 1.0)
        soft_buf_ptr = _rich_aux(p.aux_ptrs, wp.static(AUX_SOFT_BUF_PTR))
        wp.array(ptr=soft_buf_ptr, dtype=wp.uint32, shape=(n_slots,))[slot] = shadow_penumbra.pack_vis_rgb8(wp.vec3(vr, vg, vb))
      unsh_buf_ptr = _rich_aux(p.aux_ptrs, wp.static(AUX_UNSH_BUF_PTR))
      wp.array(ptr=unsh_buf_ptr, dtype=wp.uint32, shape=(n_slots,))[slot] = shadow_penumbra.pack_rgb9e5(unsh_sum)
      wp.array(ptr=soft_meta_ptr, dtype=wp.uint32, shape=(n_slots,))[slot] = meta

  @wp.func(inline=True)
  @concrete(p=params)
  def _writes_pixel(p: PixelParams, pix: camera.Pixel) -> bool:
    """Whether the launch writes anything for a pixel of this camera."""
    shown = pix.want_rgb or pix.want_depth or pix.want_seg or out_on(p.out.bits, wp.static(OUT_FIRST))
    return shown or _rich_aux(p.aux_ptrs, wp.static(AUX_VIS_INST_PTR)) != wp.uint64(0)  # motion alone

  @wp.func(inline=True)
  @concrete(p=params)
  def _rich_decode_pixel(p: PixelParams, tid: int, has_color: bool) -> tuple[int, int, camera.Pixel]:
    """Maps 1D thread index to `(worldid, unit, Pixel)` via 8x4 tiles (single cam or uniform-res
    multi-cam) or Barrett dispatch (heterogeneous multi-cam)."""
    none = camera.Pixel()
    none.camid = -1
    unit = int(0)
    camid = int(0)
    px = int(0)
    py = int(0)
    tiled = (p.trace_flags & wp.static(THIN_SINGLE_CAM)) != 0
    if tiled:
      lane = tid & 31
      tile_global = tid >> 5
      uc = _fast_div(tile_global, p.barrett_m_tiles, p.barrett_s_tile & wp.uint32(0xFF))
      tile_local = tile_global - uc * p.tiles_per_world
      unit = uc
      if (p.trace_flags & wp.static(FAST_UNIFORM_MULTICAM)) != 0:
        unit = _fast_div(uc, p.barrett_m_ncam, (p.barrett_s_tile >> wp.uint32(8)) & wp.uint32(0xFF))
        camid = uc - unit * p.tile_ncam
      ty = _fast_div(tile_local, p.barrett_m_tx, (p.barrett_s_tile >> wp.uint32(16)) & wp.uint32(0xFF))
      tx = tile_local - ty * p.tiles_x
      px = (tx << 3) + (lane & 7)
      py = (ty << 2) + (lane >> 3)
      if px >= p.single_cam_w or py >= p.single_cam_h:
        return -1, -1, none
    else:
      unit = _fast_div(tid, p.barrett_m_nray, (p.barrett_s_tile >> wp.uint32(24)) & wp.uint32(0xFF))
    worldid = camera.launch_world(p.cams, unit)
    if worldid < 0:
      return -1, -1, none
    if not tiled:
      at = camera.locate_ray(p.cams, tid - unit * p.nray)
      if at[0] == -1:
        return worldid, unit, none
      camid = at[0]
      px = at[1]
      py = at[2]
    pix = camera.pixel_at(p.cams, p.out, has_color, worldid, camid, px, py)
    if not _writes_pixel(p, pix):
      pix.camid = -1
    return worldid, unit, pix

  def _make_eval_surface(*, aniso_maps: bool, allow_transmissive_static: bool):  # noqa: C901, PLR0915 (primary vs refl)
    uv_frame_fn = uv_frame_primary if aniso_maps else uv_frame_refl
    uv_maps_fn = uv_maps_primary if aniso_maps else uv_maps_refl
    taps_fn = taps_primary if aniso_maps else taps_refl
    roles_fn = roles_primary if aniso_maps else roles_refl

    @wp.func
    @concrete(geo=tracer.geometry, mats=RichMaterials)
    def _eval_surface(  # noqa: C901, PLR0915 (bound-folded surface evaluation; flex & geom share 1 uv_maps)
      geo: GeometryFields,
      mats: LayeredMaterials,
      trace_flags: int,
      worldid: int,
      hit: Hit,
      point: wp.vec3,
      direction: wp.vec3,
      footprint: float,
      allow_transmissive: bool,
    ) -> tuple[Surface, wp.vec3]:
      """Rich PBR surface evaluation directly from `__constant__` `geo` / `geo.cut` (flex and
      regular geoms share a single `uv_maps` call site; texture, coat, anisotropy, flex,
      alpha-cutout, and transmissive branches are bound-folded by OptiX LLVM)."""
      gi = hit.instance_id
      coated = (trace_flags & wp.static(RICH_COATED)) != 0
      is_flex = (trace_flags & wp.static(FAST_FLEX)) != 0 and gi == wp.static(FLEX_HIT)

      surf = Surface()
      mat_id = int(-1)
      emission = float(0.0)
      coat_active = bool(False)
      gtype = int(-1)
      is_mesh = bool(False)
      gpos = wp.vec3(0.0)
      scale = float(1.0)
      gmat = wp.identity(3, dtype=float)
      gmat_t = gmat
      local_dir = direction
      local_normal = hit.normal
      side = float(1.0)
      shading = hit.normal
      unmapped = hit.normal
      lift = wp.vec3(0.0)
      curvature = float(0.0)
      can_map = bool(False)
      flex_uvadr = int(-1)
      local = wp.vec3(0.0)

      if is_flex:
        surf.bits = mats.bits
        surf.bits2 = geo.bits2
        surf.instance_id = -1
        surf.occlusion = 1.0
        surf.emissive = wp.vec3(0.0)
        surf.f90 = wp.vec3(1.0)
        if (surf.bits & wp.static(toggles.CLASS_MATERIALS)) != 0:
          surf.specular_weight = 1.0
        part = geo.flex_part[hit.mesh_id]
        frgba = part.rgba
        if wp.dot(local_normal, direction) > 0.0:
          local_normal = -local_normal
          side = -1.0
        if wp.static(aniso_maps):
          shading, lift = flex_lib.flex_smooth_normal(geo, hit, local_normal)
          shading = face_viewer(shading, -direction)
        else:
          shading = local_normal
        unmapped = local_normal
        if (surf.bits & wp.static(toggles.FLEX_MATERIALS)) != 0:
          mat_id = part.material
          if wp.static(aniso_maps):
            fmodel = wp.int32(0)
            if mat_id >= 0 and mat_id < mats.material_model.shape[0]:
              fmodel = mats.material_model[mat_id].flags
            if (surf.bits & wp.static(toggles.CLASS_MATERIALS)) != 0:
              if (surf.bits2 & wp.static(toggles.MAT_SPECULAR_WEIGHT)) != 0:
                fw, _fm = weight_of(mats, worldid, mat_id)
                surf.specular_weight = fw
                surf.preserve_specular_coefficients = (fmodel & wp.static(int(ShadingFlag.DIELECTRIC_SPECULAR_LEVEL))) != 0
              if (surf.bits2 & wp.static(toggles.MAT_DIFFUSE_ROUGHNESS)) != 0:
                fdv = diffuse_fn(mats, worldid, mat_id)
                surf.diffuse_roughness = fdv[0]
                surf.diffuse_base_weight = fdv[1]
            if coated:
              if (surf.bits & wp.static(toggles.CLASS_COAT)) != 0:
                surf.clearcoat = wp.float32((fmodel >> wp.static(COAT_WEIGHT_SHIFT)) & 255) * wp.static(1.0 / 255.0)
                surf.clearcoat_roughness = wp.float32((fmodel >> wp.static(COAT_ROUGHNESS_SHIFT)) & 255) * wp.static(
                  1.0 / 255.0
                )
            if (surf.bits & wp.static(toggles.CLASS_LAYERS)) != 0:
              surf = layer_inputs(mats, worldid, mat_id, surf)
          frgba = material_rgba(geo.color_rule, geo.material_base_color, worldid, mat_id, frgba)
          surf.metallic = material_value(mats.material_base_metalness, worldid, mat_id, wp.static(_NO_METALLIC))
          surf.perceptual_roughness = material_value(
            mats.material_specular_roughness, worldid, mat_id, wp.static(_NO_ROUGHNESS)
          )
          surf.reflectance = material_value(mats.material_reflectance, worldid, mat_id, wp.static(_NO_REFLECTANCE))
          surf.base_color = wp.vec3(frgba[0], frgba[1], frgba[2])
          surf.alpha = frgba[3]
          emission = material_value(mats.material_emission, worldid, mat_id, 0.0)
          if wp.static(aniso_maps):
            flex_uvadr = part.uvadr
            can_map = mat_id >= 0 and flex_uvadr >= 0 and hit.face_id >= 0
        else:
          surf.base_color = wp.vec3(frgba[0], frgba[1], frgba[2])
          surf.alpha = frgba[3]
          surf.metallic = wp.static(_NO_METALLIC)
          surf.perceptual_roughness = wp.static(_NO_ROUGHNESS)
          surf.reflectance = wp.static(_NO_REFLECTANCE)
      else:
        surf, mat_id, emission = evaluate.instance_surface(geo, mats, worldid, gi)
        if (surf.bits & wp.static(toggles.CLASS_MATERIALS)) != 0:
          if (surf.bits2 & wp.static(toggles.MAT_SPECULAR_WEIGHT)) != 0:
            weight, model = weight_of(mats, worldid, mat_id)
            surf.specular_weight = weight
            surf.preserve_specular_coefficients = (model & wp.static(int(ShadingFlag.DIELECTRIC_SPECULAR_LEVEL))) != 0
          if (surf.bits2 & wp.static(toggles.MAT_DIFFUSE_ROUGHNESS)) != 0:
            diffuse_values = diffuse_fn(mats, worldid, mat_id)
            surf.diffuse_roughness = diffuse_values[0]
            surf.diffuse_base_weight = diffuse_values[1]
        if coated:
          if (surf.bits & wp.static(toggles.CLASS_COAT)) != 0:
            coat_active = True
            coat_bits = batched(mats.instance_shading, worldid, gi)
            surf.clearcoat = wp.float32((coat_bits >> wp.static(COAT_WEIGHT_SHIFT)) & 255) * wp.static(1.0 / 255.0)
            surf.clearcoat_roughness = wp.float32((coat_bits >> wp.static(COAT_ROUGHNESS_SHIFT)) & 255) * wp.static(1.0 / 255.0)
        if (surf.bits & wp.static(toggles.CLASS_LAYERS)) != 0:
          surf = layer_inputs(mats, worldid, mat_id, surf)

        gtype = geo.instance_type[gi]
        gpos, frame = _common.optix_pose(geo, worldid, gi)
        scale = frame_scale(frame)
        gmat = frame * (1.0 / scale)
        gmat_t = wp.transpose(gmat)
        local_dir, local_normal, side = evaluate.facing(gmat_t, direction, hit.normal)
        is_mesh = gtype == wp.static(_MESH) or gtype == wp.static(_SDF)
        surf, shading, side, lift, curvature = shape_normal_fn(
          geo, mats, worldid, hit, gtype, is_mesh, scale, local_normal, side, surf
        )
        unmapped = shading
        can_map = mat_id >= 0
        local = gmat_t @ (point - gpos)

      cone = texture.surface_cone(footprint, local_normal, local_dir)
      if (trace_flags & wp.static(RICH_TEXTURED)) != 0:
        any_map = wp.static(toggles.CLASS_BASE_MAP | toggles.CLASS_MAPS | toggles.CLASS_LAYER_MAPS)
        if (surf.bits & any_map) != 0 and can_map:
          roles = roles_fn(mats, surf.bits2, worldid, mat_id)
          if roles != 0:
            repeat = batched(mats.material_tex_repeat, worldid, mat_id)
            has_uv = bool(False)
            uv = wp.vec2(0.0)
            tangent = wp.vec3(0.0)
            bitangent = wp.vec3(0.0)
            uv_per_length = float(0.0)
            if wp.static(aniso_maps) and is_flex:
              has_uv = True
              uv, tangent, bitangent, uv_per_length = flex_lib.flex_uv_frame(geo, hit, flex_uvadr, repeat)
            else:
              uniform = batched(mats.material_tex_uniform, worldid, mat_id)
              has_uv, uv, tangent, bitangent, uv_per_length = uv_frame_fn(
                geo, mats, worldid, hit, gtype, is_mesh, mat_id, point, gmat_t, scale, local, local_normal, repeat, uniform
              )
            surf, shading, emission = uv_maps_fn(
              mats,
              roles,
              worldid,
              mat_id,
              has_uv,
              uv,
              tangent,
              bitangent,
              uv_per_length,
              cone,
              footprint,
              local_dir,
              local_normal,
              side,
              shading,
              True,
              taps_fn(geo, mats),
              surf,
              emission,
            )
          elif not is_flex and mats.material_tex_variation.shape[0] > 0:
            hue = batched(mats.material_tex_variation, worldid, mat_id)[3]
            if hue != 0.0:
              affine_world = table_row(worldid, mats.material_tex_affine.shape[0])
              if mats.material_tex_affine[affine_world, mat_id, wp.static(int(TexRole.RGB))][1][3] != 0.0:
                surf.base_color = maps.rotate_hue(surf.base_color, hue)

      shading = face_viewer(shading, -local_dir)
      normal = wp.where(is_flex, shading, wp.normalize(gmat @ shading))
      if (surf.bits2 & wp.static(toggles.SURF_EXT)) != 0:
        surf = material.tint_specular(mats, worldid, mat_id, surf)
      if (trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0 and mat_id >= 0:
        if batched(geo.cut.material_alpha_cutoff, worldid, mat_id) > 0.0:
          surf.alpha = 1.0
      if emission > 0.0:
        surf.emissive = material.scalar_emission(mats, worldid, mat_id, surf.base_color, emission)
      if not is_flex:
        surf = evaluate._specular_aa(surf, cone * curvature, coat_active)
        if wp.static(allow_transmissive_static) and allow_transmissive:
          if (
            (surf.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0
            and surf.alpha < wp.static(material.OPAQUE)
            and (geo.rt.flags & wp.static(toggles.TRANSPARENCY)) != 0
            and (geo.bits2 & wp.static(toggles.TRANSPARENCY)) != 0
          ):
            sh_bits = batched(mats.instance_shading, worldid, gi)
            surf.specular_only = (sh_bits & wp.static(_TRANSMISSIVE)) != 0
      if (surf.bits & wp.static(toggles.CLASS_MATERIALS)) != 0 and (surf.bits2 & wp.static(toggles.MAT_UNLIT)) != 0:
        if not is_flex:
          surf = material.unlit_surface(surf, batched(mats.instance_shading, worldid, gi))
        elif mat_id >= 0:
          surf = material.unlit_surface(surf, mats.material_model[mat_id].flags)
      if not is_flex:
        surf.emissive = evaluate.front_emission(geo, gi, side, surf.emissive)
      surf.outward = wp.where(is_flex, local_normal, wp.normalize(gmat @ local_normal))
      ray_eps = ray_offset(point, offset_floor(geo, wp.where(is_flex, -1, gi)))
      surf.origin = point + wp.where(is_flex, lift, gmat @ lift) + surf.outward * ray_eps
      geom_n = wp.where(is_flex, surf.outward, wp.normalize(gmat @ face_viewer(unmapped, -local_dir)))
      surf.ambient_normal = material.ambient_normal(geom_n, normal)
      if coated:
        coat_n = normal
        if not is_flex:
          coat_local = surf.coat_normal_local
          if wp.length_sq(coat_local) > 0.0:
            coat_n = wp.normalize(gmat @ face_viewer(coat_local, -local_dir))
          elif (surf.bits & wp.static(toggles.CLASS_LAYERS)) != 0 and mat_id >= 0:
            if (mats.material_layer[mat_id].flags & wp.static(_COAT_BASE_NORMAL)) == 0:
              coat_n = geom_n
        surf.coat_normal = coat_n
        surf.coat_nov = wp.max(wp.dot(coat_n, -direction), 1.0e-4)
      if (surf.bits2 & wp.static(toggles.LAYER_ANISOTROPY | toggles.LAYER_FUZZ)) != 0:
        brushed = wp.vec3(0.0)
        if (surf.bits2 & wp.static(toggles.LAYER_ANISOTROPY)) != 0 and surf.anisotropy != 0.0:
          if not is_flex:
            brushed = shape_tangent(geo, mats, worldid, hit, gtype, is_mesh, local, local_normal)
          elif flex_uvadr >= 0:
            repeat_f = batched(mats.material_tex_repeat, worldid, mat_id)
            _uv, brushed, _b, _density = flex_lib.flex_uv_frame(geo, hit, flex_uvadr, repeat_f)
        surf = layer_frame(mats, brushed, local_normal, gmat, normal, wp.max(wp.dot(normal, -direction), 1.0e-4), surf)
      return surf, normal

    return _eval_surface

  _rich_eval_surface = (
    _make_eval_surface(aniso_maps=True, allow_transmissive_static=is_any_glass) if not is_any_bounce else None
  )
  _rich_eval_surface_refl = (
    _make_eval_surface(aniso_maps=False, allow_transmissive_static=is_any_glass) if is_any_bounce else None
  )

  @wp.func(inline=True)
  @concrete(p=params)
  def _fog(
    p: PixelParams, worldid: int, origin: wp.vec3, direction: wp.vec3, dist: float, exposure: float
  ) -> tuple[float, wp.vec3]:
    """(share of light that comes through the fog, the fog's light) along a ray."""
    on = wp.static(toggles.FOG)
    if (p.env.bits2 & on) == 0 or (p.env.params.rt.flags & on) == 0:
      return 1.0, wp.vec3(0.0)
    return fog.fog_ahead(p.env, worldid, origin, direction, dist, exposure)

  @wp.func(inline=True)
  @concrete(p=params)
  def _emission(p: PixelParams, surf: wp.ref[Surface], exposure: float) -> wp.vec3:
    """Light the surface itself sends out."""
    return emission_radiance(surf.emissive, exposure, relative_emission(p.env.params.relative_emission, surf))

  @wp.func
  def _shade_point(
    surf: wp.ref[Surface], normal: wp.vec3, point: wp.vec3, view: wp.vec3, instance: int, cone: float, dist: float
  ) -> ShadePoint:
    """The point to light on a surface."""
    s = ShadePoint()
    s.position = point
    s.normal = normal
    s.view = view
    s.nov = wp.max(wp.dot(normal, view), 1.0e-4)
    s.shadow_origin = surf.origin
    s.outward = surf.outward
    s.ambient_normal = surf.ambient_normal
    s.occlusion = surf.occlusion
    s.instance = instance
    s.cone = cone
    s.dist = dist
    return s

  @wp.func
  @concrete(p=params)
  def _rich_indirect(  # noqa: C901, PLR0915 (one path for the base and the coat, at a pixel and in a reflection)
    p: PixelParams,
    worldid: int,
    lobes: wp.ref[Lobes],
    s: wp.ref[ShadePoint],
    spread: float,
    reflected: bool,
  ) -> Indirect:
    """Ambient light, and the rays of sharp lobes. A point seen `reflected` sends no ray and reads
    the probes with fewer fetches."""
    env = p.env
    ep = env.params
    gi_on = (env.bits & wp.static(toggles.SETTING_GI)) != 0 and (ep.rt.flags & wp.static(toggles.GI)) != 0
    env_on = (env.bits & wp.static(toggles.SETTING_ENV_LIT)) != 0 and (ep.rt.flags & wp.static(toggles.ENV_LIT)) != 0
    rays_on = not reflected and (p.trace_flags & wp.static(THIN_REFLECT)) != 0
    horizon_on = (lobes.bits & wp.static(toggles.SCENE_HORIZON_FADE)) != 0
    has_fuzz = (lobes.bits2 & wp.static(toggles.LAYER_FUZZ)) != 0 and lobes.fuzz_weight > 0.0
    has_layers = (lobes.bits & wp.static(toggles.CLASS_COAT | toggles.CLASS_LAYERS)) != 0
    has_coat = has_layers and (lobes.bits & wp.static(toggles.CLASS_COAT)) != 0 and lobes.coat > 0.0
    zero = wp.vec3(0.0)
    result = Indirect()
    result.sky = 1.0
    base = LobeRay()
    base.spread = spread
    coat = LobeRay()
    coat.spread = spread
    spec_normal = s.normal
    if (lobes.bits2 & wp.static(toggles.LAYER_ANISOTROPY)) != 0:
      spec_normal = material.bent_normal(lobes, s.normal, s.view)
    fade = float(1.0)
    if horizon_on:
      fade = ambient.horizon_fade(s.view, s.normal, s.outward)
    if rays_on:
      share = reflections.shown_weight(ep, lobes, reflections.core_share(lobes.alpha))
      direction = brdf.dominant_direction(s.view, spec_normal, lobes.alpha)
      rise = wp.dot(direction, s.outward)
      if share > 0.0 and wp.dot(direction, s.normal) > wp.static(1.0e-4) and rise > 0.0:
        base.share = refl_fade.smooth_reflection_weight(
          share, lobes.perceptual_roughness, ep.reflection_max_roughness, ep.reflection_fade_roughness, rise
        )
        if base.share > 0.0:
          base.direction = direction
          base.spread = spread + 2.0 * lobes.alpha
          shown = ambient.specular_occlusion(s.nov, s.occlusion, lobes.alpha) * base.share * fade
          base.weight = wp.cw_mul(lobes.spec_albedo, lobes.energy_comp) * shown

    # A mirror or clear glass: the ray shows everything, only the sky it may reach is read.
    diffuse = lobes.diffuse_color[0] + lobes.diffuse_color[1] + lobes.diffuse_color[2]
    if rays_on and env_on and diffuse <= 0.0 and base.share >= 0.9999 and not has_coat and not has_fuzz:
      e, yaw, scale = kernel_structs.env_lookup(env, worldid)
      base.open = scale * ambient.prefiltered_at(
        env, e, yaw, s.view, spec_normal, lobes.alpha, lobes.perceptual_roughness, spread
      )
      if not gi_on:
        base.open = base.open + batched1d(env.ambient_radiance, worldid)
      result.base = base
      result.coat = coat
      return result

    tinted_ao = (ep.lighting_flags & wp.static(kernel_structs.FLAG_MULTI_BOUNCE_AO)) != 0 and s.occlusion < 0.9999
    fill, irradiance, probes, sky, q_gi = _common.diffuse_ambient(
      env, ep.rt.flags, worldid, s.position, s.ambient_normal, s.outward, wp.where(tinted_ao, 1.0, s.occlusion), reflected
    )
    if tinted_ao:
      irradiance = wp.cw_mul(irradiance, ambient.multi_bounce_ao(s.occlusion, lobes.diffuse_color))
    ao = float(1.0)
    bounce = wp.vec3(probes[0], probes[1], probes[2])
    result.sky = sky
    result.probes = bounce
    if gi_on:
      ao = ambient.macro_specular_ao_tex(env, q_gi, s.normal, s.view)
      if env_on:
        bounce = ambient.gi_bounce_radiance(env, worldid, s.normal, probes)
    specular, base_open = _common.lobe_ambient(
      env,
      worldid,
      spec_normal,
      s.view,
      s.nov,
      lobes.alpha,
      lobes.perceptual_roughness,
      fill,
      probes,
      bounce,
      s.occlusion,
      ao,
      spread,
    )
    base.open = base_open
    light = ambient.base_ambient(lobes, irradiance, specular * ((1.0 - base.share) * fade))

    if has_layers:
      sheen = zero
      if has_fuzz:
        f_light, _open = _common.lobe_ambient(
          env,
          worldid,
          s.normal,
          s.view,
          s.nov,
          lobes.fuzz_alpha,
          wp.sqrt(lobes.fuzz_alpha),
          fill,
          probes,
          bounce,
          s.occlusion,
          ao,
          spread,
        )
        sheen = wp.cw_mul(f_light, lobes.fuzz_color) * (lobes.fuzz_weight * lobes.fuzz_albedo)
      coat_light = zero
      if has_coat:
        cn = s.normal
        if (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0:
          cn = lobes.coat_normal
          if gi_on and env_on:
            bounce = ambient.gi_bounce_radiance(env, worldid, cn, probes)
        c_light, c_open = _common.lobe_ambient(
          env,
          worldid,
          cn,
          s.view,
          lobes.coat_nov,
          lobes.coat_alpha,
          lobes.coat_roughness,
          fill,
          probes,
          bounce,
          s.occlusion,
          ao,
          spread,
        )
        coat.open = c_open
        gain = lobes.coat_albedo
        if horizon_on:
          gain = gain * ambient.horizon_fade(s.view, cn, s.outward)
        if rays_on:
          share, direction, c_spread = reflections.prepare_coat_ray(ep, lobes, s.outward, cn, s.view, spread)
          rise = wp.dot(direction, s.outward)
          if share > 0.0:
            coat.share = refl_fade.smooth_reflection_weight(
              share, lobes.coat_roughness, ep.reflection_max_roughness, ep.reflection_fade_roughness, rise
            )
            coat.direction = direction
            coat.spread = c_spread
            coat.weight = wp.vec3(gain * coat.share * ambient.specular_occlusion(lobes.coat_nov, s.occlusion, lobes.coat_alpha))
        coat_light = c_light * ((1.0 - coat.share) * gain)
      light = layers(lobes, light, coat_light, lobes.coat_nov, sheen)
      if rays_on:
        base.weight = layers(lobes, base.weight, zero, lobes.coat_nov, zero)
        coat.weight = layers(lobes, zero, coat.weight, lobes.coat_nov, zero)
    result.light = light
    result.base = base
    result.coat = coat
    return result

  @wp.func(inline=True)
  @concrete(p=params)
  def _light_list(
    p: PixelParams,
    worldid: int,
    point: wp.vec3,
    normal: wp.vec3,
    instance: int,
    cap: int,
    mirror: wp.vec3,
  ) -> light_ranking.LightList:
    """The lights to shade at `point`: at most `cap` of them (0: all), the strongest there, with
    their highlights around `mirror` (`light_ranking.rank`); the rest is `far`."""
    lights = light_ranking.LightList()
    lights.cell = -1
    lights.end = p.lit.nlight
    lights.next_light = -1
    ies_on = (p.lit.bits & wp.static(toggles.CLASS_IES)) != 0
    link_on = (p.trace_flags & wp.static(RICH_LIGHT_LINKING)) != 0
    if (p.trace_flags & wp.static(RICH_LIGHT_GRID)) != 0:
      cell, start, end, far = light_ranking.cell_range(p.lit, worldid, point, normal)
      lights.cell = cell
      lights.start = start
      lights.end = end
      lights.far = far
    if cap > 0 and lights.end - lights.start > cap:
      return light_ranking.rank_top(
        p.lit, worldid, lights.cell, lights.start, lights.end, cap, lights.far, point, normal, ies_on, link_on, instance, mirror
      )
    return lights

  @wp.func(inline=True)
  @concrete(p=params)
  def _listed_light(p: PixelParams, lights: wp.ref[light_ranking.LightList], k: int) -> int:
    """Light id of entry `k` of `lights`."""
    if lights.ranked:
      return light_ranking.top_light(lights.top, k)
    return light_ranking.cell_light(p.lit, lights.cell, k)

  @wp.func(inline=True)
  @concrete(p=params)
  def _light_radiance(
    p: PixelParams,
    worldid: int,
    j: int,
    lobes: wp.ref[Lobes],
    s: wp.ref[ShadePoint],
    ltc_t1: wp.vec3,
    ltc_m: wp.vec4,
    ltc_spec: wp.vec3,
    reflected: bool,
  ) -> tuple[wp.vec3, punctual.Light]:
    """Light `j`'s light reflected to the viewer before shadows, and the light (`HEADLIGHT`: the
    camera's). Seen `reflected` on a rough surface, an IES profile is read without its azimuth."""
    light = punctual.Light()
    l_dir = -s.head_dir
    scale = p.env.params.headlight_color * (p.env.params.headlight_intensity / s.exposure)
    widen = float(0.0)
    if j != wp.static(HEADLIGHT):
      if (p.trace_flags & wp.static(RICH_LIGHT_LINKING)) != 0 and not linking.light_linked(p.lit.links[0], j, s.instance):
        return wp.vec3(0.0), light
      light = punctual.fetch(p.lit, worldid, j)
      if not light.active:
        return wp.vec3(0.0), light
      profiled = (p.lit.bits & wp.static(toggles.CLASS_IES)) != 0 and light.ies != 0
      if (p.lit.bits & wp.static(toggles.CLASS_AREA)) != 0 and light.shape != wp.static(area_lights.SHAPE_NONE):
        coated = (p.trace_flags & wp.static(RICH_COATED)) != 0
        c = _rich_eval_area_light(
          p.lit, area_lights.area_of(light), ltc_t1, ltc_m, ltc_spec, s.normal, s.view, s.nov, lobes, s.position, coated
        )
        if profiled and wp.length_sq(c) > 0.0:
          to = light.pos - s.position
          if light.shape == wp.static(area_lights.SHAPE_TUBE):
            to = to + light.axis_x * wp.clamp(-wp.dot(to, light.axis_x), -light.half[0], light.half[0])
          c = c * ies_lib.factor(p.lit.ies, light, to / wp.max(wp.length(to), 1.0e-9))
        return c, light
      spotted = (p.lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
      l_dir, dist, scale = punctual.eval_light(light, spotted, s.position, p.lit.falloff_floor)
      if profiled and wp.length_sq(scale) > 0.0:
        if reflected and lobes.perceptual_roughness > 0.35 and light.type != wp.static(punctual.LIGHT_TUBE):
          scale = scale * ies_lib.coarse(p.lit.ies, light.ies, wp.dot(-l_dir, light.dir))[1]
        else:
          scale = scale * ies_lib.factor(p.lit.ies, light, l_dir)
      widen = light_evaluators.source_widening(light, dist)
    nol = wp.dot(s.normal, l_dir)
    lit_from = float(0.0)
    if (lobes.bits2 & wp.static(toggles.LAYER_FUZZ)) != 0:
      lit_from = -lobes.wrap  # light wraps around a cloth's edge
    if nol <= lit_from or wp.length_sq(scale) <= 0.0:
      return wp.vec3(0.0), light
    return bsdf_fn(lobes, s.normal, s.view, s.nov, l_dir, nol, scale, widen), light

  @wp.func(inline=True)
  @concrete(p=params)
  def _has_extent(p: PixelParams, light: wp.ref[punctual.Light]) -> bool:
    """Whether `light` casts soft shadows."""
    if (p.lit.bits & wp.static(toggles.CLASS_AREA)) != 0 and light.shape != wp.static(area_lights.SHAPE_NONE):
      return True
    return light.radius > 0.0 and (light.type != wp.static(punctual.LIGHT_DIRECTIONAL) or p.geo.rt.sun_disc != 0)

  @wp.func(inline=True)
  @concrete(p=params)
  def _lit_side(
    p: PixelParams, s: wp.ref[ShadePoint], light: wp.ref[punctual.Light], is_area: bool, is_dir: bool
  ) -> tuple[wp.vec3, wp.vec3]:
    """Where a shadow ray starts, and the normal there: a cloth lit past its edge, at its back."""
    if (p.geo.bits2 & wp.static(toggles.LAYER_FUZZ)) != 0 and not is_area:
      if wp.dot(s.normal, wp.where(is_dir, -light.dir, light.pos - s.position)) < 0.0:
        return 2.0 * s.position - s.shadow_origin, -s.normal
    return s.shadow_origin, s.normal

  @wp.func(inline=True)
  @concrete(p=params)
  def _queue_table(p: PixelParams) -> wp.array1d[wp.uint64]:
    """The addresses of the queues between the launches (`RQ_COUNT` ...)."""
    return wp.array(ptr=_rich_aux(p.aux_ptrs, wp.static(AUX_REFL_QUEUE_PTR)), dtype=wp.uint64, shape=(wp.static(RQ_PTRS_LEN),))

  @wp.func(inline=True)
  @concrete(p=params)
  def _keeps_surface(p: PixelParams) -> bool:
    """Whether the shadow rays need the points' `ShadowSurface`."""
    soft = p.soft_filter != 0 or (p.trace_flags & wp.static(RICH_SOFT_SHADOWS)) != 0
    area = (p.lit.bits & wp.static(toggles.CLASS_AREA)) != 0
    return soft or area or (p.geo.bits2 & wp.static(toggles.LAYER_FUZZ)) != 0

  @wp.func(inline=True)
  @concrete(p=params)
  def _keeps_rest(p: PixelParams) -> bool:
    """Whether points leave lamps out (`ShadowRest`)."""
    return (p.trace_flags & wp.static(RICH_LIGHT_GRID | RICH_LIGHT_CAP)) != 0

  if is_pixel:

    @wp.func(inline=True)
    @concrete(p=params)
    def _leave_shadow_ray(p: PixelParams, s: wp.ref[ShadePoint], lamp: int, light: wp.vec3) -> None:
      """Leaves a ray to `lamp` and the `light` it decides on, after those counted in `s.mark`."""
      queue = _queue_table(p)
      at = (s.mark & wp.static(SHADOW_COUNT)) * int(queue[wp.static(RQ_SUM_CAP)]) + s.thread
      wp.array(ptr=queue[wp.static(RQ_SHADOW_RAY)], dtype=wp.vec2ui, shape=(at + 1,))[at] = pack_lamp_light(light, lamp)

    @wp.func(inline=True)
    @concrete(p=params)
    def _leave_other_lamps(
      p: PixelParams, s: wp.ref[ShadePoint], lit: wp.vec3, far: wp.vec3, next_far: wp.vec3, margin: float
    ) -> None:
      """Leaves the light of a point's lamps without a ray: `lit` of those without a shadow, and a
      `ShadowRest`."""
      queue = _queue_table(p)
      at = s.thread
      if wp.length_sq(lit) > 0.0:
        s.mark = s.mark | wp.static(SHADOW_LIT)
        wp.array(ptr=queue[wp.static(RQ_SHADOW_LIT)], dtype=wp.vec2ui, shape=(at + 1,))[at] = pack_light(lit)
      if _keeps_rest(p):
        rest = ShadowRest()
        rest.far = pack_light(far)
        rest.next_far = pack_light(next_far)
        rest.margin = margin
        wp.array(ptr=queue[wp.static(RQ_SHADOW_REST)], dtype=ShadowRest, shape=(at + 1,))[at] = rest

    @wp.func
    @concrete(p=params)
    def _rich_direct_lights(p: PixelParams, worldid: int, lobes: wp.ref[Lobes], s: wp.ref[ShadePoint]) -> wp.vec3:
      """Light the headlight and the scene's lights reflect at a point.

      The light of a lamp that casts shadows waits for its ray: the shadow program (`RICH_SHADOW`)
      then adds what all the lamps bring, and only the headlight's is returned. The next lamp in
      rank fades in, so none pops."""
      shadows = wp.static(toggles.SHADOWS)
      shadows_on = (p.geo.rt.flags & shadows) != 0 and (p.geo.bits2 & shadows) != 0
      budget = _caster_budget(p.geo.rt.flags, p.geo.bits2, p.geo.rt.budget)
      ltc_t1 = wp.vec3(0.0)
      ltc_m = wp.vec4(0.0)
      ltc_spec = wp.vec3(0.0)
      if (p.lit.bits & wp.static(toggles.CLASS_AREA)) != 0:
        ltc_t1, ltc_m, ltc_spec = _rich_ltc_base(p.lit, lobes, s.normal, s.view, s.nov)
      cap = wp.where(
        (p.trace_flags & wp.static(RICH_LIGHT_CAP)) != 0, wp.min(p.geo.rt.light_cap, wp.static(RICH_LIGHT_CAP_MAX)), 0
      )
      shiny = wp.min(lobes.alpha, wp.where(lobes.coat > 0.0, lobes.coat_alpha, 1.0)) < wp.static(light_ranking.GLOSS_ALPHA)
      mirror = (s.normal * (2.0 * s.nov) - s.view) * wp.where(shiny, 1.0, 0.0)
      lights = _light_list(p, worldid, s.position, s.normal, s.instance, cap, mirror)

      lit = wp.vec3(0.0)
      head = wp.vec3(0.0)
      next_lit = wp.vec3(0.0)
      # With a budget the fading lamp is the next one without a ray: the shadow program finds it.
      fades = budget == 0 and lights.next_light >= 0 and lights.next_y > 0.0
      margin = float(1.0)
      if fades:
        margin = shadow_budget.fade_margin(lights.weakest_y, lights.next_y)
      last = lights.end + wp.where(fades, 1, 0)
      headlight = (p.geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0 and (
        p.lit.bits & wp.static(toggles.CLASS_HEADLIGHT)
      ) != 0
      for k in range(lights.start, last + wp.where(headlight, 1, 0)):
        j = wp.static(HEADLIGHT)
        if k < lights.end:
          j = _listed_light(p, lights, k)
        elif k < last:
          j = lights.next_light
        c, light = _light_radiance(p, worldid, j, lobes, s, ltc_t1, ltc_m, ltc_spec, False)
        if wp.length_sq(c) <= 0.0:
          continue
        if k == last:
          head = c
          continue
        casts = shadows_on and light.cast_shadow
        if casts or (k == lights.end and (s.mark & wp.static(SHADOW_COUNT)) != 0):
          _leave_shadow_ray(p, s, j, c)
          s.mark = s.mark + 1
          if k == lights.end:
            s.mark = s.mark | wp.static(SHADOW_FADES)
        elif k == lights.end:
          next_lit = c
        else:
          lit = lit + c

      far = wp.vec3(0.0)
      next_far = wp.vec3(0.0)
      if _keeps_rest(p):
        far = light_ranking.far_remainder(lights.far, lobes)
        next_far = far
        if fades:
          ies_on = (p.lit.bits & wp.static(toggles.CLASS_IES)) != 0
          rest = lights.far - light_ranking.light_estimate_rem(p.lit, worldid, lights.next_light, s.position, s.normal, ies_on)
          next_far = light_ranking.far_remainder(rest, lobes)
      if (s.mark & wp.static(SHADOW_COUNT)) != 0:
        _leave_other_lamps(p, s, lit, far, next_far, margin)
        return head
      few = lit + far
      if margin < 1.0:
        more = lit + next_lit + next_far
        few = more + (few - more) * margin
      return few + head

  if is_any_bounce:

    @wp.func
    @concrete(p=params)
    def _panel_seen(p: PixelParams, worldid: int, instance: int, source: wp.ref[ShadePoint], ray: wp.ref[LobeRay]) -> float:
      """How much of the emission of `instance`, hit by `ray`, its point `source` already has as the
      highlight of its panel light (0: not a panel, or its light was not shaded exactly)."""
      origin = source.shadow_origin
      if (p.trace_flags & wp.static(RICH_LIGHT_PANELS)) == 0 or (p.lit.bits & wp.static(toggles.CLASS_AREA)) == 0:
        return 0.0
      if (p.geo.rt.flags & wp.static(toggles.LIGHT_PANELS)) == 0 or instance < 0:
        return 0.0
      j = p.geo.cut.instance_emitter_light[instance]
      if j < 0:
        return 0.0
      panel = punctual.fetch(p.lit, worldid, j)
      planar = panel.shape == wp.static(area_lights.SHAPE_RECT) or panel.shape == wp.static(area_lights.SHAPE_DISK)
      if not (panel.active and (not planar or wp.dot(origin - panel.pos, panel.dir) > 0.0)):
        # A two-sided panel's other face is the light before.
        if not planar or j == 0:
          return 0.0
        back = punctual.fetch(p.lit, worldid, j - 1)
        j = j - 1
        if not back.active or back.shape != panel.shape:
          return 0.0
        if wp.dot(back.dir, panel.dir) >= -0.99 or wp.dot(origin - back.pos, back.dir) <= 0.0:
          return 0.0
      use_grid = (p.trace_flags & wp.static(RICH_LIGHT_GRID)) != 0
      use_cap = (p.trace_flags & wp.static(RICH_LIGHT_CAP)) != 0
      if not use_grid and not use_cap:
        return 1.0
      k_cap = wp.where(use_cap, p.geo.rt.light_cap, 0)
      fades = _caster_budget(p.geo.rt.flags, p.geo.bits2, p.geo.rt.budget) == 0
      shiny = ray.spread < wp.static(2.0 * light_ranking.GLOSS_ALPHA)
      mirror = ray.direction * wp.where(shiny, 1.0, 0.0)
      return light_ranking.exact_share(p.lit, worldid, j, origin, source.normal, k_cap, use_grid, fades, mirror)

    @wp.func(inline=True)  # as `_rich_camera_ray_and_cone`
    @concrete(p=params)
    def _light_at_hit(
      p: PixelParams,
      worldid: int,
      camid: int,
      adr: int,
      source: wp.ref[ShadePoint],
      ray: wp.ref[LobeRay],
      hit: Hit,
      nth: int,
    ) -> HitLight:
      """Light the surface at `hit` sends back along the reflection `ray` to the point `source`.

      The `nth` of its suns is apart: its shadow ray comes last, when all of this is one colour."""
      coated = (p.trace_flags & wp.static(RICH_COATED)) != 0
      rt_flags = p.geo.rt.flags
      shadows_on = (rt_flags & wp.static(toggles.SHADOWS)) != 0 and (p.geo.bits2 & wp.static(toggles.SHADOWS)) != 0
      headlight = (rt_flags & wp.static(toggles.HEADLIGHT)) != 0 and (p.lit.bits & wp.static(toggles.CLASS_HEADLIGHT)) != 0
      origin = source.shadow_origin
      point = origin + ray.direction * hit.dist
      mark_mirrored(
        p.geo, p.cams, p.out, worldid, camid, adr, hit.instance_id, point, origin, ray.direction, source.cone, hit.dist
      )
      cone = source.cone + ray.spread * hit.dist
      surf, normal = _rich_eval_surface_refl(  # pyrefly: ignore[not-callable]
        p.geo,
        p.geo.cut,  # pyrefly: ignore[bad-argument-type]
        p.trace_flags,
        worldid,
        hit,
        point,
        ray.direction,
        cone,
        wp.static(is_any_glass),
      )
      s = _shade_point(surf, normal, point, -ray.direction, hit.instance_id, cone, hit.dist)
      s.head_dir = source.head_dir
      s.exposure = source.exposure
      s.translucent = source.translucent
      lobes = lobes_fn(p.env.dfg_lut, surf, s.nov)
      around = _rich_indirect(p, worldid, lobes, s, ray.spread, True)
      light_sum = around.light
      if surf.emissive[0] + surf.emissive[1] + surf.emissive[2] > 0.0:
        unseen = 1.0 - _panel_seen(p, worldid, hit.instance_id, source, ray)
        if unseen > 0.0:
          emitted = _emission(p, surf, s.exposure) * unseen
          if coated:
            emitted = surface.coat_emission(lobes, emitted)
          light_sum = light_sum + emitted

      cap = wp.min(p.geo.rt.hit_light_cap, wp.static(RICH_LIGHT_CAP_MAX))
      lights = _light_list(p, worldid, point, normal, hit.instance_id, cap, wp.vec3(0.0))
      light_sum = light_sum + light_ranking.far_remainder(lights.far, lobes)
      ltc_t1 = wp.vec3(0.0)
      ltc_m = wp.vec4(0.0)
      ltc_spec = wp.vec3(0.0)
      if (p.lit.bits & wp.static(toggles.CLASS_AREA)) != 0:
        ltc_t1, ltc_m, ltc_spec = _rich_ltc_base(p.lit, lobes, normal, s.view, s.nov)
      back = HitLight()
      suns = int(0)
      for k in range(lights.start, lights.end + wp.where(headlight, 1, 0)):
        j = wp.static(HEADLIGHT)
        if k < lights.end:
          j = _listed_light(p, lights, k)
        c, light = _light_radiance(p, worldid, j, lobes, s, ltc_t1, ltc_m, ltc_spec, True)
        if wp.length_sq(c) <= 0.0:
          continue
        # Only the sun casts shadows in reflections: by a ray, or the sky's share in the probes.
        if shadows_on and light.cast_shadow and light.type == wp.static(punctual.LIGHT_DIRECTIONAL):
          if p.geo.rt.reflection_shadows != 0:
            if suns == nth:
              back.sun = c
              back.lamp = j
              back.origin = s.shadow_origin
              back.direction = -light.dir
            back.more = suns > nth
            suns = suns + 1
            continue
          c = c * reflections.sun_visibility(around.sky)
        light_sum = light_sum + c
      if wp.static(is_any_glass):
        if (rt_flags & wp.static(toggles.TRANSPARENCY)) != 0 and (p.geo.bits2 & wp.static(toggles.TRANSPARENCY)) != 0:
          light_sum = reflections._blend_translucent_hit(
            light_sum, ray.open, around.probes, around.sky, lobes, surf.alpha, surf.base_color, surf.specular_only
          )
          if not surf.specular_only:
            back.sun = back.sun * wp.clamp(surf.alpha, 0.0, 1.0)
      through, haze = _fog(p, worldid, source.shadow_origin, ray.direction, hit.dist, s.exposure)
      back.light = light_sum * through + haze
      back.sun = back.sun * through
      return back

  if is_pixel:

    @wp.func(inline=True)
    def _merge_lobes(base: wp.ref[LobeRay], coat: wp.ref[LobeRay]) -> None:
      """Moves a lone coat ray to `base`, and joins two rays that go the same way."""
      if base.share > 0.0 and coat.share > 0.0:
        if wp.dot(base.direction, coat.direction) <= wp.static(COAT_MERGE_COS):
          return
        b = base.weight[0] + base.weight[1] + base.weight[2]
        c = coat.weight[0] + coat.weight[1] + coat.weight[2]
        weight = base.weight + coat.weight
        open_sum = wp.cw_mul(base.open, base.weight) + wp.cw_mul(coat.open, coat.weight)
        base.direction = wp.normalize(base.direction * b + coat.direction * c)
        base.spread = (base.spread * b + coat.spread * c) / wp.max(b + c, 1.0e-12)
        base.open = wp.cw_div(open_sum, wp.max(weight, wp.vec3(1.0e-12)))
        base.weight = weight
        coat.share = 0.0
      elif coat.share > 0.0:
        base.share = coat.share
        base.direction = coat.direction
        base.spread = coat.spread
        base.open = coat.open
        base.weight = coat.weight
        coat.share = 0.0

    @wp.func(inline=True)
    @concrete(p=params)
    def _take_slot(p: PixelParams, launch: int, pixel: wp.vec2ui) -> int:
      """The slot where the light of a pixel of several rays is summed: its launch thread's."""
      ptrs = _queue_table(p)
      wp.array(ptr=ptrs[wp.static(RQ_SUM_PIXEL)], dtype=wp.vec2ui, shape=(launch + 1,))[launch] = pixel
      return launch

    @wp.func(inline=True)
    @concrete(p=params)
    def _rich_enqueue_refl(
      p: PixelParams,
      worldid: int,
      adr: int,
      camid: int,
      s: wp.ref[ShadePoint],
      scale: wp.vec3,
      base: wp.ref[LobeRay],
      coat: wp.ref[LobeRay],
      launch: int,
      pixel_slot: int,
      split: bool,
    ) -> int:
      """Queues a point's reflection rays, their light times `scale`, for the bounce program.

      Returns the pixel's slot, where the bounce program adds their light. The queue has room for
      one entry per thread (`launch_surfaces`). `split`: the rays' light also goes to the indirect
      output, as if nothing lay before the surface."""
      coated = (p.trace_flags & wp.static(RICH_COATED)) != 0
      base.weight = wp.cw_mul(base.weight, scale)
      coat.weight = wp.cw_mul(coat.weight, scale)
      if wp.length_sq(base.weight) <= 0.0:
        base.share = 0.0
      if not coated or wp.length_sq(coat.weight) <= 0.0:
        coat.share = 0.0
      if coated:
        _merge_lobes(base, coat)
      if base.share <= 0.0:
        return pixel_slot
      unscale = float(0.0)
      if split and out_on(p.out.bits, wp.static(OUT_INDIRECT)):
        unscale = 1.0 / wp.max(scale[0], 1.0e-4)
      ptrs = _queue_table(p)
      cnt = wp.array(ptr=ptrs[wp.static(RQ_COUNT)], dtype=int, shape=(wp.static(RQ_COUNTS),))
      cap = int(ptrs[wp.static(RQ_CAPACITY)])
      entry = atomics.count_up(cnt, wp.static(RQ_COUNT_RAY))
      ids = wp.array(ptr=ptrs[wp.static(RQ_PIX_ID)], dtype=wp.vec2ui, shape=(cap,))
      slot = pixel_slot
      if slot < 0:
        slot = _take_slot(p, launch, wp.vec2ui(pack_rq_world_cam(worldid, camid), wp.uint32(adr)))
      ids[entry] = wp.vec2ui(wp.uint32(worldid), wp.uint32(slot))
      if out_on(p.out.bits, wp.static(OUT_INDIRECT)):
        wp.array(ptr=ptrs[wp.static(RQ_UNSCALE)], dtype=wp.float32, shape=(cap,))[entry] = unscale

      o = s.shadow_origin
      c_spread = wp.where(coat.share > 0.0, coat.spread, 0.0)
      wp.array(ptr=ptrs[wp.static(RQ_ORIGIN_CONE)], dtype=wp.vec4, shape=(cap,))[entry] = wp.vec4(o[0], o[1], o[2], s.cone)
      wp.array(ptr=ptrs[wp.static(RQ_RAY_DIR)], dtype=wp.uint32, shape=(cap,))[entry] = pack_unit(base.direction)
      wp.array(ptr=ptrs[wp.static(RQ_OPEN_SPR)], dtype=wp.vec4h, shape=(cap,))[entry] = pack_rq_vec4h(base.open, base.spread)
      wp.array(ptr=ptrs[wp.static(RQ_WT_CSPR)], dtype=wp.vec4h, shape=(cap,))[entry] = pack_rq_vec4h(base.weight, c_spread)
      wp.array(ptr=ptrs[wp.static(RQ_NORMALS_HEAD)], dtype=wp.vec2ui, shape=(cap,))[entry] = wp.vec2ui(
        pack_unit(s.normal), pack_unit(s.head_dir)
      )
      if coated:
        weight = wp.uint32(0)
        if coat.share > 0.0:
          weight = pack_rq_rgb10a2(coat.weight)
        wp.array(ptr=ptrs[wp.static(RQ_COAT_WEIGHT)], dtype=wp.uint32, shape=(cap,))[entry] = weight
        if weight != wp.uint32(0):
          wp.array(ptr=ptrs[wp.static(RQ_COAT_DIR)], dtype=wp.uint32, shape=(cap,))[entry] = pack_unit(coat.direction)
          wp.array(ptr=ptrs[wp.static(RQ_COAT_OPEN)], dtype=wp.vec4h, shape=(cap,))[entry] = pack_rq_vec4h(coat.open, 0.0)
      return slot

  if not is_any_bounce:

    @wp.func(inline=True)
    @concrete(p=params)
    def _add_to_pixel(p: PixelParams, slot: int, light: wp.vec3, covered: float):
      """Adds light to a pixel's slot, that its thread has started (`_start_pixel`)."""
      ptrs = _queue_table(p)
      slots = int(ptrs[wp.static(RQ_SUM_CAP)])
      stored = wp.array(ptr=ptrs[wp.static(RQ_SUM)], dtype=wp.float32, shape=(slots * 4,))
      for k in range(3):
        atomics.add(stored, slot * 4 + k, light[k])
      atomics.add(stored, slot * 4 + 3, covered)

    @wp.func(inline=True)
    @concrete(p=params)
    def _start_pixel(p: PixelParams, slot: int, light: wp.vec3, covered: float):
      """Stores a pixel's first light in its slot."""
      ptrs = _queue_table(p)
      wp.array(ptr=ptrs[wp.static(RQ_SUM)], dtype=wp.vec4, shape=(slot + 1,))[slot] = wp.vec4(
        light[0], light[1], light[2], covered
      )

    @wp.func(inline=True)
    @concrete(p=params)
    def _camera_wants(p: PixelParams, pix: camera.Pixel, axis: wp.vec3) -> Wants:
      """The outputs the pixel's camera writes, `axis` its depth axis; after sample 0 only color."""
      wants = Wants()
      wants.rgb = pix.want_rgb and out_on(p.out.bits, wp.static(_RICH_SHADED))
      if p.sample > 0:
        return wants
      wants.depth = pix.want_depth and out_on(p.out.bits, wp.static(OUT_DEPTH))
      wants.seg = pix.want_seg and out_on(p.out.bits, wp.static(OUT_SEG))
      wants.hit = wants.depth or wants.seg or out_on(p.out.bits, wp.static(_RICH_HIT_AOVS))
      wants.surface = out_on(p.out.bits, wp.static(_RICH_SURFACE_AOVS))
      wants.light = wants.rgb and out_on(p.out.bits, wp.static(_RICH_LIGHT_AOVS))
      wants.ambient = wants.rgb
      if wants.depth:
        wants.near = camera.near_ray_dist(axis, pix.lens.znear)
        wants.far = pix.lens.zfar
        wants.depth_scale = -axis[2]
      return wants

    @wp.func(inline=True)
    @concrete(p=params)
    def _headlight_dir(p: PixelParams, pix: camera.Pixel) -> wp.vec3:
      """Direction the camera's headlight shines in (0: off)."""
      if (p.geo.rt.flags & wp.static(toggles.HEADLIGHT)) == 0 or (p.lit.bits & wp.static(toggles.CLASS_HEADLIGHT)) == 0:
        return wp.vec3(0.0)
      return camera.headlight_dir(pix)

    @wp.func(inline=True)
    @concrete(p=params)
    def _visible_light(
      p: PixelParams, worldid: int, origin: wp.vec3, direction: wp.vec3, limit: float
    ) -> tuple[float, wp.vec3]:
      """How far the ray meets a light the camera sees before `limit` (0: none), and its light."""
      if (p.trace_flags & wp.static(RICH_VISIBLE_LIGHTS)) == 0 or p.lit.nvisible <= 0:
        return 0.0, wp.vec3(0.0)
      seen = visible_lights.closest(p.lit.lights, p.lit.visible, p.lit.nvisible, worldid, origin, direction, limit)
      return seen[3], wp.vec3(seen[0], seen[1], seen[2])

    @wp.func
    @concrete(p=params)
    def _shade(
      p: PixelParams,
      worldid: int,
      lobes: wp.ref[Lobes],
      s: wp.ref[ShadePoint],
      spread: float,
    ) -> tuple[wp.vec3, Indirect]:
      """Light the point reflects: of the lights without shadow rays, and of all else but its
      reflection rays'."""
      direct = _rich_direct_lights(p, worldid, lobes, s)
      around = _rich_indirect(p, worldid, lobes, s, spread, False)
      return direct, around

    @wp.func(inline=True)
    @concrete(p=params)
    def _write_light_parts(p: PixelParams, worldid: int, adr: int, direct: wp.vec3, indirect: wp.vec3, seen: float):
      """Writes the direct and indirect light and the shadow output of a pixel."""
      out = p.out
      bits, half = out.bits, out.half
      if out_on(bits, wp.static(OUT_DIRECT)):
        put3(out, out_half(half, wp.static(OUT_DIRECT)), out.table.direct, worldid, adr, direct)
      if out_on(bits, wp.static(OUT_INDIRECT)):
        put3(out, out_half(half, wp.static(OUT_INDIRECT)), out.table.indirect, worldid, adr, indirect)
      if out_on(bits, wp.static(OUT_SHADOW)):
        put1(out, out_half(half, wp.static(OUT_SHADOW)), out.table.shadow, worldid, adr, seen)

    @wp.func(inline=True)
    @concrete(p=params)
    def _shadow_output(p: PixelParams, worldid: int, s: wp.ref[ShadePoint]) -> tuple[float, bool]:
      """Share of the shadow output's light that reaches the point, and whether a ray decides it."""
      if not out_on(p.out.bits, wp.static(OUT_SHADOW)):
        return 1.0, False
      j = p.out.table.shadow_light
      light = punctual.fetch(p.lit, worldid, j)
      if not light_ranking.light_reaches(p.lit, light, s.position, s.normal):
        return 0.0, False
      on = wp.static(toggles.SHADOWS)
      if not light.cast_shadow or (p.geo.rt.flags & on) == 0 or (p.geo.bits2 & on) == 0:
        return 1.0, False
      return 1.0, True

  # =========================================================================
  # Pixels: `__raygen__fast_refl`, and `__raygen__fast_glass` in scenes with see-through surfaces
  # =========================================================================
  if is_glass or is_walk:
    assert _rich_eval_surface is not None
    assert cover_fn is not None

    @wp.func(inline=True)
    @concrete(p=params)
    def _cross(
      p: PixelParams,
      worldid: int,
      ray: wp.ref[CameraRay],
      hit: Hit,
      point: wp.vec3,
      cover: layer.Coverage,
      normal: wp.vec3,
      freed: bool,
    ) -> tuple[wp.vec3, bool]:
      """Takes the ray past the surface at `point`; a `freed` one is not reflected back inside.

      Returns the surface's share of the pixel's light, and whether anything behind it shows."""
      medium = _rich_unpack_medium(p.geo, worldid, ray.inst0, ray.inst1)
      share, through, tint, direction, spread, _counted, after = _wf_blend_smooth(
        p.geo.cut.instance_optics,
        p.geo.cut.bits,
        p.env.params.rt.flags,
        p.geo.bits2,
        ray.through,
        ray.tint,
        cover,
        ray.direction,
        hit,
        ray.spread,
        medium,
        _rich_medium_priority(p.geo, worldid, hit.instance_id),
        normal,
      )
      if freed and wp.dot(hit.normal, ray.direction) >= 0.0 and wp.dot(hit.normal, direction) < 0.0:
        direction = ray.direction
        after, _found = layer.remove_medium(medium, hit.instance_id)
      side = wp.where(wp.dot(direction, hit.normal) >= 0.0, 1.0, -1.0)
      ray.origin = point + hit.normal * (side * ray_offset(point, offset_floor(p.geo, hit.instance_id)))
      ray.direction = direction
      ray.travelled = ray.travelled + hit.dist
      ray.spread = spread
      ray.through = through
      ray.tint = tint
      ray.inside = _rich_track_inside(p.geo, ray.inside, hit, direction, after)
      ray.inst0 = after.inst0
      ray.inst1 = after.inst1
      return share, not layer.throughput_below_min(through, tint)

    @wp.func(inline=True)
    @concrete(p=params)
    def _leaves_glass(p: PixelParams, hit: Hit, direction: wp.vec3) -> bool:
      """Whether the ray leaves a solid glass or liquid: a face that reflects no light to see."""
      if (p.geo.cut.bits & wp.static(toggles.CLASS_GLASS)) == 0 or hit.instance_id == wp.static(FLEX_HIT):
        return False
      if (p.geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) == 0:
        return False
      return layer.leaves_solid(p.geo.cut.instance_optics, hit.instance_id, hit.normal, direction)

  if is_walk:
    assert _rich_eval_surface is not None
    assert cover_fn is not None

    @wp.func(inline=True)
    @concrete(p=params)
    def _leave_layer(p: PixelParams, ray: wp.ref[CameraRay], share: wp.vec3, launch: int, slot: int):
      """Leaves the surface the ray meets next to the second launch, which lights it."""
      ptrs = _queue_table(p)
      cap = int(ptrs[wp.static(RQ_LAYER_CAP)])
      entry = atomics.count_up(
        wp.array(ptr=ptrs[wp.static(RQ_COUNT)], dtype=int, shape=(wp.static(RQ_COUNTS),)), wp.static(RQ_COUNT_LAYER)
      )
      o = ray.origin
      width = ray.width + ray.spread * ray.travelled
      wp.array(ptr=ptrs[wp.static(RQ_LAYER_ORIGIN)], dtype=wp.vec4, shape=(cap,))[entry] = wp.vec4(o[0], o[1], o[2], width)
      wp.array(ptr=ptrs[wp.static(RQ_LAYER_DIR)], dtype=wp.uint32, shape=(cap,))[entry] = pack_unit(ray.direction)
      wp.array(ptr=ptrs[wp.static(RQ_LAYER_SHARE)], dtype=wp.vec4h, shape=(cap,))[entry] = pack_rq_vec4h(share, ray.spread)
      wp.array(ptr=ptrs[wp.static(RQ_LAYER_PIXEL)], dtype=wp.vec2i, shape=(cap,))[entry] = wp.vec2i(launch, slot)

    @tracer.raygen(programs, RICH_GLASS_WALK)
    @wp.func(inline=True)
    @concrete(p=params)
    def raygen_fast_glass_walk(p: PixelParams, index: int):  # noqa: C901, PLR0915 (one face after another: trace, blend, outputs)
      """Follows a camera ray through see-through surfaces to what lies behind them.

      It adds the light of the sky and of visible lights to the pixel's slot. The pixel program's
      second launch lights the surfaces: the first ones, and always the one the ray ends on.
      The pixel's first surface is lit already, unless it is invisible or the camera is in glass."""
      ptrs = _queue_table(p)
      if index >= wp.array(ptr=ptrs[wp.static(RQ_COUNT)], dtype=int, shape=(wp.static(RQ_COUNTS),))[wp.static(RQ_COUNT_GLASS)]:
        return
      queued = wp.array(ptr=ptrs[wp.static(RQ_GLASS_PIXEL)], dtype=wp.vec2i, shape=(index + 1,))[index]
      launch = queued[0] >> 1
      slot = queued[1]
      seen = (queued[0] & 1) != 0
      first_done = seen
      tid = int(p.offset + wp.int64(launch))
      worldid, _unit, pix = _rich_decode_pixel(p, tid, out_on(p.out.bits, wp.static(_RICH_SHADED)))
      pix = _rich_apply_rolling_shutter(p, worldid, pix)
      pix = _rich_apply_taa_jitter(p, worldid, pix)
      adr = camera.buffer_index(pix)
      origin, direction, max_dist, axis, spread, width = _sample_ray(p, pix)
      wants = _camera_wants(p, pix, axis)
      ray = CameraRay()
      ray.origin = origin
      ray.direction = direction
      ray.spread = spread
      ray.width = width
      ray.through = 1.0
      ray.tint = wp.vec3(1.0)
      ray.inside = -1
      ray.inst0 = -1
      ray.inst1 = -1
      exposure = exposure_at(p.env.exposure, worldid)
      eye = ray.origin - ray.direction * ray.travelled
      light = wp.vec3(0.0)
      covered = float(0.0)
      nlayer = int(1)
      open_end = bool(True)
      for face in range(wp.static(layer.MAX_FACES)):
        freed = face >= wp.static(layer.FREE_FROM_FACE)
        limit = wp.max(max_dist - ray.travelled, 0.0)
        hit = _rich_trace_closest(p, worldid, ray.origin, ray.direction, limit)
        if ray.inside >= 0 and (p.trace_flags & wp.static(THIN_LEAVE_GLASS)) != 0:
          hit = _rich_leave_hit(p, worldid, ray.inside, ray.origin, ray.direction, hit)
        light_dist, emitted = _visible_light(
          p, worldid, ray.origin, ray.direction, wp.where(hit.instance_id == -1, limit, hit.dist)
        )
        if light_dist > 0.0 or hit.instance_id == -1:
          if light_dist > 0.0:
            light = light + wp.cw_mul(emitted, ray.tint) * ray.through
            covered = 1.0
            open_end = False
          if not seen:
            seen = True
            if wants.hit:
              _rich_write_geometry(p, worldid, adr, wants, no_hit(0.0), eye, ray.direction)
            if wants.surface:
              _rich_write_surface_aovs(p.out, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 0.0, 0.0, emitted)
            if wants.light:
              _write_light_parts(p, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 1.0)
          break

        if face == 0:
          through, _haze = _fog(p, worldid, origin, direction, hit.dist, exposure * pix.lens.exposure)
          ray.through = through
        point = ray.origin + ray.direction * hit.dist
        towards = ray
        travelled = ray.travelled + hit.dist
        if face > 0:
          pixel_width = width + spread * travelled
          mark_image(p.geo, p.cams, p.out, worldid, pix.camid, adr, hit.instance_id, point, wp.vec3(0.0), pixel_width)
        if _leaves_glass(p, hit, ray.direction):
          _pos, frame = _common.optix_pose(p.geo, worldid, hit.instance_id)
          normal = _wf_smooth_exit_normal(p.geo.cut, hit, frame)
          out_normal = -normal
          if wp.dot(out_normal, hit.normal) <= 0.0 or wp.dot(out_normal, ray.direction) <= 0.0:
            out_normal = hit.normal
          cover = layer.exit_solid_coverage(
            p.geo,
            p.geo.cut.material_specular_roughness,
            p.geo.cut.instance_optics,
            worldid,
            hit.instance_id,
            hit.instance_id,
            out_normal,
            ray.direction,
          )
          _share, goes_on = _cross(p, worldid, ray, hit, point, cover, normal, freed)
          if not goes_on:
            open_end = False
            break
          continue

        surf, normal = _rich_eval_surface(
          p.geo,
          p.geo.cut,  # pyrefly: ignore[bad-argument-type]
          p.trace_flags,
          worldid,
          hit,
          point,
          ray.direction,
          ray.width + ray.spread * travelled,
          True,
        )
        cover = cover_fn(p.geo, p.env, surf, normal, ray.direction, hit)
        share, goes_on = _cross(p, worldid, ray, hit, point, cover, normal, freed)
        shows = cover.specular_only or cover.opacity > wp.static(AOV_TRANSPARENT_EPS)
        shown_here = shows and not seen
        if shown_here:
          seen = True
          covered = 1.0
          observed = hit
          observed.dist = travelled
          if wants.hit:
            _rich_write_geometry(p, worldid, adr, wants, observed, eye, towards.direction)
          if wants.ambient:  # until its layer is lit
            display.store_ambient(p.out, worldid, adr, wp.vec3(0.0))
          if wants.surface:
            _rich_write_surface_aovs(
              p.out,
              worldid,
              adr,
              surf.base_color,
              normal,
              surf.perceptual_roughness,
              surf.metallic,
              _emission(p, surf, exposure),
            )
        if not wants.rgb:
          if seen:
            return
          continue
        to_light = wp.length_sq(share) > 0.0 and not (first_done and face == 0)
        if to_light and (not goes_on or nlayer < p.env.params.max_layers - 1):
          nlayer = nlayer + 1
          _leave_layer(p, towards, share, launch, slot | wp.where(shown_here and wants.ambient, wp.static(LAYER_SHOWN), 0))
        if not goes_on:
          open_end = False
          break
      if not wants.rgb:
        return
      if open_end:
        sky = bg_fn(p.env, p.env.params, worldid, ray.direction, ray.spread, True)
        light = light + wp.cw_mul(sky, ray.tint) * ray.through
      _add_to_pixel(p, slot, light, covered)

  if is_refl or is_glass:
    assert _rich_eval_surface is not None

    @wp.func(inline=True)
    @concrete(p=params)
    def _queue_glass(p: PixelParams, launch: int, slot: int, seen: bool):
      """Leaves what lies behind a pixel's first surface to the walk program."""
      ptrs = _queue_table(p)
      entry = atomics.count_up(
        wp.array(ptr=ptrs[wp.static(RQ_COUNT)], dtype=int, shape=(wp.static(RQ_COUNTS),)), wp.static(RQ_COUNT_GLASS)
      )
      wp.array(ptr=ptrs[wp.static(RQ_GLASS_PIXEL)], dtype=wp.vec2i, shape=(entry + 1,))[entry] = wp.vec2i(
        2 * launch + wp.where(seen, 1, 0), slot
      )

    @wp.func(inline=True)
    @concrete(p=params)
    def _leave_shadow_point(p: PixelParams, s: wp.ref[ShadePoint], share: wp.vec3) -> None:
      """Leaves what the shadow program needs of a point besides its lamps; `share`: of the
      pixel."""
      queue = _queue_table(p)
      at = s.thread
      o = s.shadow_origin
      wp.array(ptr=queue[wp.static(RQ_SHADOW_ORIGIN)], dtype=wp.vec3, shape=(at + 1,))[at] = o
      if share[0] != 1.0 or share[1] != 1.0 or share[2] != 1.0:
        s.mark = s.mark | wp.static(SHADOW_SHARED)
        wp.array(ptr=queue[wp.static(RQ_SHADOW_SHARE)], dtype=wp.vec2ui, shape=(at + 1,))[at] = pack_light(share)
      if _keeps_surface(p):
        surf = ShadowSurface()
        surf.normal = pack_unit(s.normal)
        surf.dist = s.dist
        surf.cone = s.cone
        surf.offset = wp.vec3h(s.position - o)
        wp.array(ptr=queue[wp.static(RQ_SHADOW_SURFACE)], dtype=ShadowSurface, shape=(at + 1,))[at] = surf

    @wp.func(inline=True)
    @concrete(p=params)
    def _shade_pixel(p: PixelParams, thread: int, index: int, is_layer: bool) -> int:  # noqa: C901, PLR0915 (one pixel, start to end)
      """One sample of a pixel; its reflection rays go to the bounce program.

      Where the first surface is see-through, the walk program follows the ray, and a second launch
      lights the surfaces it left (`is_layer`: `index` is one of them, else the launch's `thread`).

      Returns the point's mark: its shadow rays (`RQ_SHADOW_MARK`)."""
      launch = index
      slot = int(-1)
      if wp.static(is_glass):
        if is_layer:
          ptrs = _queue_table(p)
          left = wp.array(ptr=ptrs[wp.static(RQ_LAYER_PIXEL)], dtype=wp.vec2i, shape=(index + 1,))[index]
          launch = left[0]
          slot = left[1]
      tid = int(p.offset + wp.int64(launch))
      if tid >= p.total_threads:
        return 0
      worldid, unit, pix = _rich_decode_pixel(p, tid, out_on(p.out.bits, wp.static(_RICH_SHADED)))
      if worldid < 0 or pix.camid == -1:
        return 0
      local_unit = unit - p.unit_offset
      pix = _rich_apply_rolling_shutter(p, worldid, pix)
      pix = _rich_apply_taa_jitter(p, worldid, pix)
      camid = pix.camid
      adr = camera.buffer_index(pix)
      origin, direction, max_dist, axis, spread, width = _sample_ray(p, pix)
      wants = _camera_wants(p, pix, axis)
      head_dir = _headlight_dir(p, pix)
      share = wp.vec3(1.0)
      if wp.static(is_glass):
        if is_layer:
          ptrs = _queue_table(p)
          at = wp.array(ptr=ptrs[wp.static(RQ_LAYER_ORIGIN)], dtype=wp.vec4, shape=(index + 1,))[index]
          part = wp.array(ptr=ptrs[wp.static(RQ_LAYER_SHARE)], dtype=wp.vec4h, shape=(index + 1,))[index]
          origin = wp.vec3(at[0], at[1], at[2])
          width = at[3]
          direction = unpack_unit(wp.array(ptr=ptrs[wp.static(RQ_LAYER_DIR)], dtype=wp.uint32, shape=(index + 1,))[index])
          share = unpack_rq_vec3(part)
          spread = float(part[3])
          wants.hit = False
          wants.surface = False
          shown = (slot & wp.static(LAYER_SHOWN)) != 0
          wants.light = wants.light and shown
          wants.ambient = wants.ambient and shown
          slot = slot & wp.static(LAYER_SHOWN - 1)

      hit = _rich_trace_closest(p, worldid, origin, direction, max_dist)
      light_dist = float(0.0)
      light = wp.vec3(0.0)
      if not is_layer:
        if p.sample == 0:
          _rich_store_primary_vis(p, local_unit, adr, hit)
        light_dist, light = _visible_light(p, worldid, origin, direction, wp.where(hit.instance_id == -1, max_dist, hit.dist))
      at_light = light_dist > 0.0
      if at_light:  # its outputs show no surface
        hit = no_hit(0.0)
      found = hit.instance_id != -1
      transparent = wp.static(is_glass) and not is_layer and (p.geo.rt.flags & wp.static(toggles.TRANSPARENCY)) != 0
      transparent = found and transparent and (p.geo.bits2 & wp.static(toggles.TRANSPARENCY)) != 0
      point = origin + direction * hit.dist
      cone = width + spread * hit.dist
      exposure = exposure_at(p.env.exposure, worldid)
      haze = wp.vec3(0.0)
      surf = Surface()
      normal = wp.vec3(0.0)
      if found and (transparent or wants.rgb or wants.surface):
        if not is_layer:
          through, fog = _fog(p, worldid, origin, direction, hit.dist, exposure * pix.lens.exposure)
          share = wp.vec3(through)
          haze = fog
        from_inside = bool(False)
        if wp.static(is_glass):
          from_inside = transparent and _leaves_glass(p, hit, direction)
        if not from_inside:
          surf, normal = _rich_eval_surface(
            p.geo,
            p.geo.cut,  # pyrefly: ignore[bad-argument-type]
            p.trace_flags,
            worldid,
            hit,
            point,
            direction,
            cone,
            wp.static(is_glass),
          )
        if wp.static(is_glass):
          if transparent:
            shows = bool(False)
            goes_on = bool(True)
            if not from_inside:
              cover = cover_fn(p.geo, p.env, surf, normal, direction, hit)  # pyrefly: ignore[not-callable]
              shows = cover.specular_only or cover.opacity > wp.static(AOV_TRANSPARENT_EPS)
              goes_on = cover.specular_only or cover.opacity < 0.99999
              if goes_on:
                ray = CameraRay()
                ray.direction = direction
                ray.through = share[0]
                ray.tint = wp.vec3(1.0)
                ray.inst0 = -1
                ray.inst1 = -1
                share, goes_on = _cross(p, worldid, ray, hit, point, cover, normal, False)
            if goes_on and (wants.rgb or not shows):
              if wants.rgb:
                slot = _take_slot(p, launch, wp.vec2ui(pack_rq_world_cam(worldid, camid), wp.uint32(adr)))
                _rich_clear_soft_buf(p, local_unit, adr)
              _queue_glass(p, launch, slot, shows)
              if not shows:
                if wants.rgb:
                  _start_pixel(p, slot, haze, 0.0)
                return 0

      if wants.hit:
        _rich_write_geometry(p, worldid, adr, wants, hit, origin, direction)
      if not wants.rgb and not wants.surface:
        if not found:
          _rich_clear_soft_buf(p, local_unit, adr)
        return 0

      unlit = (p.geo.rt.flags & wp.static(toggles.UNLIT)) != 0
      s = ShadePoint()
      lobes = Lobes()
      if found:
        light = _emission(p, surf, exposure)
        s = _shade_point(surf, normal, point, -direction, hit.instance_id, cone, hit.dist)
        lobes = lobes_fn(p.env.dfg_lut, surf, s.nov)
        if not unlit and (p.trace_flags & wp.static(RICH_COATED)) != 0:
          light = surface.coat_emission(lobes, light)
      else:
        _rich_clear_soft_buf(p, local_unit, adr)
      if wants.surface:
        _rich_write_surface_aovs(p.out, worldid, adr, surf.base_color, normal, surf.perceptual_roughness, surf.metallic, light)
      if not wants.rgb:
        return 0

      covered = float(1.0)
      if not found:
        if wants.light:
          _write_light_parts(p, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 1.0)
        if not at_light:
          light = bg_fn(p.env, p.env.params, worldid, direction, spread, True)
          light_dist = wp.static(float(MJ_MAXVAL))
        if wp.static(is_glass):
          if is_layer:  # the stored direction, rounded, passes the surface's edge
            _add_to_pixel(p, slot, wp.cw_mul(light, share), 0.0)
            return 0
        through, fog = _fog(p, worldid, origin, direction, light_dist, exposure * pix.lens.exposure)
        light = light * through + fog
        covered = wp.where(at_light, 1.0, 0.0)
      else:
        mark = int(0)
        if unlit:
          if not is_layer:
            _rich_clear_soft_buf(p, local_unit, adr)
          light = wp.cw_mul(light + surf.base_color / exposure, share) + haze
          if wants.light:
            _write_light_parts(p, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 1.0)
        else:
          s.head_dir = head_dir
          s.exposure = exposure
          s.translucent = wp.static(is_glass) and (p.trace_flags & wp.static(THIN_TRANSLUCENT_SHADOWS)) != 0
          s.thread = thread
          if p.soft_filter != 0 and slot < 0:  # the pixel shows one opaque surface
            s.mark = wp.static(SHADOW_FILTERED)
          direct, around = _shade(p, worldid, lobes, s, spread)
          if wants.ambient:
            display.store_ambient(p.out, worldid, adr, wp.cw_mul(around.light, share))
          if wants.light:
            seen, by_ray = _shadow_output(p, worldid, s)
            s.mark = s.mark | wp.static(SHADOW_DIRECT)
            if by_ray:
              _leave_shadow_ray(p, s, p.out.table.shadow_light, wp.vec3(0.0))
              s.mark = s.mark | wp.static(SHADOW_OUTPUT)
            _write_light_parts(p, worldid, adr, direct, around.light, seen)
          light = wp.cw_mul(light + direct + around.light, share) + haze
          waits = (s.mark & wp.static(SHADOW_COUNT | SHADOW_OUTPUT)) != 0
          if waits:
            _leave_shadow_point(p, s, share)
            if wants.light and out_on(p.out.bits, wp.static(OUT_DIRECT)):
              wp.array(ptr=_queue_table(p)[wp.static(RQ_SHADOW_HEAD)], dtype=wp.vec3, shape=(thread + 1,))[thread] = direct
          elif not is_layer:
            _rich_clear_soft_buf(p, local_unit, adr)
          if (p.trace_flags & wp.static(THIN_REFLECT)) != 0:
            slot = _rich_enqueue_refl(p, worldid, adr, camid, s, share, around.base, around.coat, launch, slot, wants.light)
          if waits:
            mark = s.mark
            if slot < 0:
              pixels = wp.array(ptr=_queue_table(p)[wp.static(RQ_SHADOW_PIXEL)], dtype=wp.vec2ui, shape=(thread + 1,))
              pixels[thread] = pack_light(light)
              return mark | wp.static(SHADOW_ENDS)
        if slot >= 0:
          if is_layer:
            _add_to_pixel(p, slot, light, 0.0)
          else:
            _start_pixel(p, slot, light, 1.0)
          return mark
      _rich_write_pixel(p, worldid, camid, adr, light, covered)
      return 0

    @tracer.raygen(programs, RICH_GLASS if is_glass else RICH_REFL)
    @wp.func(inline=True)
    @concrete(p=params)
    def raygen_fast_refl(p: PixelParams, index: int):
      """One pixel, or with `layers_from` one of the surfaces the walk left: number
      `layers_from` - 1 + `index`."""
      queues = _rich_aux(p.aux_ptrs, wp.static(AUX_REFL_QUEUE_PTR)) != wp.uint64(0)
      layers = wp.static(is_glass) and p.layers_from > 0
      item = index
      exists = bool(True)
      if layers:
        item = index + p.layers_from - 1
        left = wp.array(ptr=_queue_table(p)[wp.static(RQ_COUNT)], dtype=int, shape=(wp.static(RQ_COUNTS),))
        exists = item < left[wp.static(RQ_COUNT_LAYER)]
      elif queues and (wp.static(is_glass) or (p.trace_flags & wp.static(THIN_REFLECT)) != 0):  # until it takes its slot
        pixels = wp.array(ptr=_queue_table(p)[wp.static(RQ_SUM_PIXEL)], dtype=wp.vec2ui, shape=(index + 1,))
        pixels[index] = wp.vec2ui(wp.static(RQ_NOTHING), wp.uint32(0))
      mark = int(0)
      if exists:
        mark = _shade_pixel(p, index, item, layers)  # one call: a second one doubles the compile time
      if queues and _queue_table(p)[wp.static(RQ_SHADOW_RAYS)] != wp.uint64(0):
        wp.array(ptr=_queue_table(p)[wp.static(RQ_SHADOW_MARK)], dtype=int, shape=(index + 1,))[index] = mark

  # =========================================================================
  # Raygen 2B / 2C: Compacted 2-Pass Reflection Bounce (`bounce` / `glass_bounce`)
  # =========================================================================
  if is_any_bounce:

    @wp.func(inline=True)
    @concrete(p=params)
    def _queued_ray(p: PixelParams, idx: int, worldid: int, lobe: int) -> tuple[ShadePoint, LobeRay]:
      """Entry `idx` of the queue: the point, and the reflection ray of its base (0) or coat (1)."""
      ptrs = _queue_table(p)
      cap = int(ptrs[wp.static(RQ_CAPACITY)])
      oc = wp.array(ptr=ptrs[wp.static(RQ_ORIGIN_CONE)], dtype=wp.vec4, shape=(cap,))[idx]
      nh = wp.array(ptr=ptrs[wp.static(RQ_NORMALS_HEAD)], dtype=wp.vec2ui, shape=(cap,))[idx]
      source = ShadePoint()
      source.shadow_origin = wp.vec3(oc[0], oc[1], oc[2])
      source.cone = oc[3]
      source.normal = unpack_unit(nh[0])
      source.head_dir = unpack_unit(nh[1])
      source.exposure = exposure_at(p.env.exposure, worldid)
      source.translucent = wp.static(is_glass_bounce) and (p.trace_flags & wp.static(THIN_TRANSLUCENT_SHADOWS)) != 0
      weighted = wp.array(ptr=ptrs[wp.static(RQ_WT_CSPR)], dtype=wp.vec4h, shape=(cap,))[idx]
      ray = LobeRay()
      if lobe == 0:
        opened = wp.array(ptr=ptrs[wp.static(RQ_OPEN_SPR)], dtype=wp.vec4h, shape=(cap,))[idx]
        ray.direction = unpack_unit(wp.array(ptr=ptrs[wp.static(RQ_RAY_DIR)], dtype=wp.uint32, shape=(cap,))[idx])
        ray.spread = float(opened[3])
        ray.open = unpack_rq_vec3(opened)
        ray.weight = unpack_rq_vec3(weighted)
      else:
        weight = wp.array(ptr=ptrs[wp.static(RQ_COAT_WEIGHT)], dtype=wp.uint32, shape=(cap,))[idx]
        if weight != wp.uint32(0):
          ray.direction = unpack_unit(wp.array(ptr=ptrs[wp.static(RQ_COAT_DIR)], dtype=wp.uint32, shape=(cap,))[idx])
          ray.spread = float(weighted[3])
          ray.open = unpack_rq_vec3(wp.array(ptr=ptrs[wp.static(RQ_COAT_OPEN)], dtype=wp.vec4h, shape=(cap,))[idx])
          ray.weight = unpack_rq_rgb10a2(weight)
      return source, ray

    @tracer.raygen(programs, RICH_GLASS_BOUNCE if is_glass_bounce else RICH_BOUNCE)
    @wp.func(inline=True)
    @concrete(p=params)
    def raygen_fast_bounce(p: PixelParams, idx: int):
      """Traces the reflection rays of one entry of the queue and adds their light to its pixel.

      The entry is read again after a ray, not kept across it (`raygen_fast_shadow`)."""
      ptrs = _queue_table(p)
      if (p.trace_flags & wp.static(THIN_REFLECT)) == 0:
        return
      cap = int(ptrs[wp.static(RQ_CAPACITY)])
      if idx >= wp.array(ptr=ptrs[wp.static(RQ_COUNT)], dtype=int, shape=(wp.static(RQ_COUNTS),))[wp.static(RQ_COUNT_RAY)]:
        return
      pid = wp.array(ptr=ptrs[wp.static(RQ_PIX_ID)], dtype=wp.vec2ui, shape=(cap,))[idx]
      if pid[0] == wp.uint32(0xFFFFFFFF):
        return
      worldid = int(pid[0])
      slot = int(pid[1])
      total = wp.vec3(0.0)
      for lobe in range(wp.where((p.trace_flags & wp.static(RICH_COATED)) != 0, 2, 1)):
        # Once, and once more for each further sun at the hit.
        # No `continue`: with one after the trace, OptiX builds a program that reads wild addresses.
        nth = int(0)
        while nth >= 0:
          source, ray = _queued_ray(p, idx, worldid, lobe)
          again = bool(False)
          if wp.length_sq(ray.weight) > 0.0:
            hit = _rich_trace_closest(p, worldid, source.shadow_origin, ray.direction, wp.static(float(MJ_MAXVAL)))
            source, ray = _queued_ray(p, idx, worldid, lobe)
            back = HitLight()
            back.light = ray.open
            if hit.instance_id != -1:
              pixel = wp.array(ptr=ptrs[wp.static(RQ_SUM_PIXEL)], dtype=wp.vec2ui, shape=(slot + 1,))[slot]
              back = _light_at_hit(p, worldid, int(pixel[0] >> wp.uint32(22)), int(pixel[1]), source, ray, hit, nth)
            if nth == 0:
              total = total + wp.cw_mul(back.light, ray.weight)
            again = back.more
            sun = wp.cw_mul(back.sun, ray.weight)
            if wp.length_sq(sun) > 0.0:
              seen, _t = _rich_vis_ray(
                p, worldid, back.origin, back.direction, wp.static(UNBOUNDED_SHADOW_DIST), source.translucent, back.lamp
              )
              total = total + wp.cw_mul(sun, seen)
          nth = wp.where(again, nth + 1, -1)
      if out_on(p.out.bits, wp.static(OUT_INDIRECT)):
        unscale = wp.array(ptr=ptrs[wp.static(RQ_UNSCALE)], dtype=wp.float32, shape=(cap,))[idx]
        pixel = wp.array(ptr=ptrs[wp.static(RQ_SUM_PIXEL)], dtype=wp.vec2ui, shape=(slot + 1,))[slot]
        _add_indirect(p, worldid, int(pixel[1]), total, unscale)
      stored = wp.array(ptr=ptrs[wp.static(RQ_SUM)], dtype=wp.float32, shape=(int(ptrs[wp.static(RQ_SUM_CAP)]) * 4,))
      for k in range(3):
        atomics.add(stored, slot * 4 + k, total[k])

  # =========================================================================
  # Shadow rays (`shadow`)
  # =========================================================================
  if is_shadow:

    @wp.func(inline=True)
    @concrete(p=params)
    def _shadow_point(p: PixelParams, index: int, worldid: int, pix: camera.Pixel) -> ShadePoint:
      """What the shadow rays of the point that thread `index` left need."""
      queue = _queue_table(p)
      s = ShadePoint()
      s.shadow_origin = wp.array(ptr=queue[wp.static(RQ_SHADOW_ORIGIN)], dtype=wp.vec3, shape=(index + 1,))[index]
      if _keeps_surface(p):
        surf = wp.array(ptr=queue[wp.static(RQ_SHADOW_SURFACE)], dtype=ShadowSurface, shape=(index + 1,))[index]
        s.normal = unpack_unit(surf.normal)
        s.dist = surf.dist
        s.cone = surf.cone
        s.position = s.shadow_origin + wp.vec3(surf.offset)
      s.translucent = (p.trace_flags & wp.static(THIN_TRANSLUCENT_SHADOWS)) != 0
      # The random numbers of the pixel.
      s.px = pix.px
      s.py = pix.py
      seed, stream = _rich_shadow_seed_stream(p, worldid, pix.lens.adr, s.px, s.py, pix.width, p.sample)
      s.seed = seed
      s.stream = stream
      s.frame = _rich_soft_tframe(p, worldid)
      return s

    @wp.func(inline=True)
    @concrete(p=params)
    def _ray_to_light(p: PixelParams, worldid: int, j: int, s: ShadePoint, k: int, nsample: int, filtered: bool) -> SampleRay:
      """Ray `k` of the point `s` to light `j`: to one of `nsample` points of the light, then one to
      its centre, or to its highest point when the surface hides the centre."""
      light = punctual.fetch(p.lit, worldid, j)
      is_area = (p.lit.bits & wp.static(toggles.CLASS_AREA)) != 0 and light.shape != wp.static(area_lights.SHAPE_NONE)
      is_dir = not is_area and light.type == wp.static(punctual.LIGHT_DIRECTIONAL)
      area = area_lights.area_of(light)
      origin, facing = _lit_side(p, s, light, is_area, is_dir)
      centre = light.pos - origin
      ray = SampleRay()
      ray.origin = origin
      ray.direction = wp.where(is_dir, -light.dir, centre / wp.max(wp.length(centre), 1.0e-12))
      ray.length = wp.static(UNBOUNDED_SHADOW_DIST)
      ray.weight = 1.0
      ray.traced = True
      ray.light_dist = 1.0
      ray.is_dir = is_dir
      ray.cone = s.cone
      if k < nsample:
        u = wp.vec2(0.0)
        if filtered:
          u0, u1 = shadow_penumbra.ign_blue_noise_uv(s.px, s.py, j, s.frame)
          half = 0.5 * float(k)
          u = wp.vec2(u0 + half - wp.floor(u0 + half), u1 + half - wp.floor(u1 + half))
        else:
          u = area_lights.pattern_point(area_lights.pattern_of(s.seed, s.stream, p.lit.nlight, j, nsample), k)
        traced, direction, length, light_dist, radius, weight = shadow_penumbra.soft_sample_ray(
          is_area, is_area, is_dir, light, area, origin, facing, ray.direction, u[0], u[1]
        )
        ray.traced = traced
        ray.direction = direction
        ray.length = length
        ray.light_dist = light_dist
        ray.light_radius = radius
        ray.weight = weight
      elif not is_dir:
        to = area_lights.punctual_ray(light, origin, wp.vec3(0.0))
        if is_area and wp.dot(to, facing) <= 0.0:
          to = area_lights.horizon_ray(area, origin, facing)
          ray.traced = wp.dot(to, facing) > 0.0
        d = wp.length(to)
        ray.traced = ray.traced and d > 1.0e-6
        ray.direction = to / wp.max(d, 1.0e-12)
        ray.length = d * wp.static(area_lights.SHADOW_END)
      return ray

    @wp.func(inline=True)
    @concrete(p=params)
    def _shadow_pixel(p: PixelParams, index: int) -> tuple[int, int, int, camera.Pixel]:
      """The thread that started the pixel of thread `index`'s point; its world, unit and pixel."""
      launch = index
      if p.layers_from > 0:
        item = index + p.layers_from - 1
        launch = wp.array(ptr=_queue_table(p)[wp.static(RQ_LAYER_PIXEL)], dtype=wp.vec2i, shape=(item + 1,))[item][0]
      worldid, unit, pix = _rich_decode_pixel(p, int(p.offset + wp.int64(launch)), out_on(p.out.bits, wp.static(_RICH_SHADED)))
      return launch, worldid, unit, pix

    @wp.func(inline=True)
    @concrete(p=params)
    def _shadow_ray(p: PixelParams, index: int, k: int) -> wp.vec2ui:
      """Ray `k` of the point that thread `index` left (`pack_lamp_light`)."""
      queue = _queue_table(p)
      at = k * int(queue[wp.static(RQ_SUM_CAP)]) + index
      return wp.array(ptr=queue[wp.static(RQ_SHADOW_RAY)], dtype=wp.vec2ui, shape=(at + 1,))[at]

    @wp.func(inline=True)
    @concrete(p=params)
    def _keeps_seen(p: PixelParams) -> bool:
      """Whether a lamp can be seen in part (`RQ_SHADOW_SEEN`)."""
      return p.soft_filter != 0 or (p.trace_flags & wp.static(RICH_SOFT_SHADOWS | THIN_TRANSLUCENT_SHADOWS)) != 0

    @wp.func(inline=True)
    @concrete(p=params)
    def _blocked(p: PixelParams, index: int, k: int, ray: wp.vec2ui) -> tuple[wp.vec3, float]:
      """What `_add_blocked` left for ray `k`, whose lamp and light are `ray`."""
      if (ray[1] & wp.uint32(wp.static(LAMP_BLOCKED))) == wp.uint32(0):
        return wp.vec3(0.0), 0.0
      if not _keeps_seen(p):
        return wp.vec3(1.0), 0.0
      queue = _queue_table(p)
      at = k * int(queue[wp.static(RQ_SUM_CAP)]) + index
      stored = wp.array(ptr=queue[wp.static(RQ_SHADOW_SEEN)], dtype=wp.vec4h, shape=(at + 1,))[at]
      return unpack_rq_vec3(stored), float(stored[3])

    @wp.func(inline=True)
    @concrete(p=params)
    def _add_blocked(p: PixelParams, index: int, k: int, share: wp.vec3, dist: float) -> None:
      """Adds a `share` to what is blocked of ray `k`'s light, by something at `dist`."""
      queue = _queue_table(p)
      at = k * int(queue[wp.static(RQ_SUM_CAP)]) + index
      rays = wp.array(ptr=queue[wp.static(RQ_SHADOW_RAY)], dtype=wp.vec2ui, shape=(at + 1,))
      ray = rays[at]
      rays[at] = wp.vec2ui(ray[0], ray[1] | wp.uint32(wp.static(LAMP_BLOCKED)))
      if _keeps_seen(p):
        stored = wp.array(ptr=queue[wp.static(RQ_SHADOW_SEEN)], dtype=wp.vec4h, shape=(at + 1,))
        before, far = _blocked(p, index, k, ray)
        stored[at] = pack_rq_vec4h(before + share, far + dist * wp.min(share[0], wp.min(share[1], share[2])))

    @wp.func(inline=True)
    @concrete(p=params)
    def _divide_blocked(p: PixelParams, index: int, k: int, weight: float) -> None:
      """Divides what `_add_blocked` left for ray `k` by the `weight` of all its samples."""
      if _keeps_seen(p):
        queue = _queue_table(p)
        at = k * int(queue[wp.static(RQ_SUM_CAP)]) + index
        stored = wp.array(ptr=queue[wp.static(RQ_SHADOW_SEEN)], dtype=wp.vec4h, shape=(at + 1,))
        stored[at] = pack_rq_vec4h(unpack_rq_vec3(stored[at]) / weight, float(stored[at][3]) / weight)

    @wp.func(inline=True)
    @concrete(p=params)
    def _strongest_casters(p: PixelParams, index: int, queued: int, budget: int) -> tuple[shadow_budget.CasterSlots, wp.vec3]:
      """The `budget` strongest of a point's `queued` rays, by their number; the light of all."""
      slots = shadow_budget.no_casters(budget)
      casters = wp.vec3(0.0)
      for k in range(queued):
        c, _lamp = unpack_lamp_light(_shadow_ray(p, index, k))
        casters = casters + c
        shadow_budget.offer(slots, k, c)
      return slots, casters

    @wp.func(inline=True)
    @concrete(p=params)
    def _light_samples(p: PixelParams, light: wp.ref[punctual.Light], filtered: bool) -> int:
      """How many points of `light` a point's shadow rays go to (0: its centre alone)."""
      if filtered:
        return p.soft_filter
      if (p.trace_flags & wp.static(RICH_SOFT_SHADOWS)) != 0 and p.geo.rt.shadow_samples > 1 and _has_extent(p, light):
        return p.geo.rt.shadow_samples
      return 0

    @wp.func(inline=True)
    @concrete(p=params)
    def _trace_shadow_rays(p: PixelParams, index: int, mark: int) -> None:
      """Traces the shadow rays of the point that thread `index` left, and adds up what they find
      blocked (`_add_blocked`)."""
      _launch, worldid, _unit, pix = _shadow_pixel(p, index)
      count = mark & wp.static(SHADOW_COUNT)
      budget = _caster_budget(p.geo.rt.flags, p.geo.bits2, p.geo.rt.budget)
      slots = shadow_budget.no_casters(budget)
      if budget > 0:
        slots, _casters = _strongest_casters(p, index, count, budget)
        count = budget + 1
      for k in range(count + wp.where((mark & wp.static(SHADOW_OUTPUT)) != 0, 1, 0)):
        output = k == count
        ray = k
        if output:
          ray = mark & wp.static(SHADOW_COUNT)
        elif budget > 0:
          ray, _c = shadow_budget.slot(slots, k)
        if ray < 0:
          continue
        _c, lamp = unpack_lamp_light(_shadow_ray(p, index, ray))
        light = punctual.fetch(p.lit, worldid, lamp)
        if not light.cast_shadow:  # the fading lamp may cast none
          continue
        filtered = not output and (mark & wp.static(SHADOW_FILTERED)) != 0 and _has_extent(p, light)
        samples = _light_samples(p, light, filtered)
        weight = float(0.0)
        for n in range(samples + 1):
          if n == samples and weight > 0.0:
            break
          s = _shadow_point(p, index, worldid, pix)
          way = _ray_to_light(p, worldid, lamp, s, n, samples, filtered)
          if way.weight <= 0.0:
            continue
          weight = weight + way.weight
          if way.traced:
            seen, t_blocker = _rich_vis_ray(p, worldid, way.origin, way.direction, way.length, s.translucent, lamp)
            if wp.min(seen[0], wp.min(seen[1], seen[2])) < 1.0:
              _add_blocked(p, index, ray, (wp.vec3(1.0) - seen) * way.weight, t_blocker)
        if weight > 0.0 and weight != 1.0:
          _divide_blocked(p, index, ray, weight)

    @tracer.raygen(programs, RICH_SHADOW)
    @wp.func(inline=True)
    @concrete(p=params)
    def raygen_fast_shadow(p: PixelParams, index: int):  # noqa: C901, PLR0915 (one point: its lamps, their sum, the outputs)
      """Traces the shadow rays of one waiting point, then adds its lamps' light to its pixel.

      Every lamp gets a ray, or with a shadow budget only the strongest ones: their visible share
      stands for the others'. The next lamp in rank fades in.

      The rays add up what they find in the queue, and the sums start after the last one: OptiX
      saves in memory, at every ray, what lives across it."""
      queue = _queue_table(p)
      mark = wp.array(ptr=queue[wp.static(RQ_SHADOW_MARK)], dtype=int, shape=(index + 1,))[index]
      if mark == 0:
        return
      _trace_shadow_rays(p, index, mark)

      queue = _queue_table(p)
      mark = wp.array(ptr=queue[wp.static(RQ_SHADOW_MARK)], dtype=int, shape=(index + 1,))[index]
      launch, worldid, unit, pix = _shadow_pixel(p, index)
      adr = camera.buffer_index(pix)
      count = mark & wp.static(SHADOW_COUNT)
      margin = float(1.0)
      has_rest = _keeps_rest(p) and count > 0  # not with the shadow output's ray alone
      if has_rest:
        margin = wp.array(ptr=queue[wp.static(RQ_SHADOW_REST)], dtype=ShadowRest, shape=(index + 1,))[index].margin
      budget = _caster_budget(p.geo.rt.flags, p.geo.bits2, p.geo.rt.budget)
      slots = shadow_budget.no_casters(budget)
      casters = wp.vec3(0.0)
      traced = wp.vec3(0.0)
      if budget > 0:
        slots, casters = _strongest_casters(p, index, count, budget)
        traced = shadow_budget.held(slots)
        margin = shadow_budget.fade_margin(slots.weakest_y, slots.next_y)
        count = budget + 1

      pen = shadow_penumbra.Penumbra()
      pen.shown = ambient.display_exposure(p.env, worldid)
      lit = wp.vec3(0.0)  # of the lamps with a ray, and without their shadows
      unlit = wp.vec3(0.0)
      next_lit = wp.vec3(0.0)
      next_unlit = wp.vec3(0.0)
      for k in range(count):
        ray = k
        fading = k == count - 1 and (budget > 0 or (mark & wp.static(SHADOW_FADES)) != 0)
        if budget > 0:
          ray, _c = shadow_budget.slot(slots, k)
        if ray < 0:
          continue
        stored = _shadow_ray(p, index, ray)
        c, lamp = unpack_lamp_light(stored)
        blocked, far = _blocked(p, index, ray, stored)
        seen = wp.vec3(1.0) - blocked
        shadowed = wp.cw_mul(c, seen)
        if fading:
          next_lit = shadowed
          next_unlit = c
        else:
          lit = lit + shadowed
          unlit = unlit + c
        if (mark & wp.static(SHADOW_FILTERED)) != 0:
          light = punctual.fetch(p.lit, worldid, lamp)
          y = wp.max(grading_color.luminance(c), 1.0e-6)
          if light.cast_shadow and _has_extent(p, light) and not shadow_penumbra.too_dim(y, pen.shown):
            # The filter gets all the light that this lamp's visibility scales. A light too dim to
            # show keeps its noise.
            stands_for = c * wp.where(fading, 1.0 - margin, 1.0)
            if budget > 0:
              stands_for = shadow_budget.stands_for(c, casters, traced + slots.next_c) * (1.0 - margin)
              if not fading:
                stands_for = stands_for + shadow_budget.stands_for(c, casters, traced) * margin
            most = wp.max(seen[0], wp.max(seen[1], seen[2]))
            if most < 1.0:
              s = _shadow_point(p, index, worldid, pix)
              way = _ray_to_light(p, worldid, lamp, s, 0, p.soft_filter, True)
              width, part = shadow_penumbra.penumbra_px(
                seen, far / (1.0 - most), way.is_dir, way.light_dist, way.light_radius, way.cone
              )
              pen.width = pen.width + width * part * y
              pen.weight = pen.weight + part * y
            pen.lit = pen.lit + wp.cw_mul(stands_for, seen)
            pen.unlit = pen.unlit + stands_for
            pen.any_lit = pen.any_lit or most > 0.001
            pen.any_dark = pen.any_dark or most < 0.999

      free = wp.vec3(0.0)  # light of the lamps without a shadow
      if (mark & wp.static(SHADOW_LIT)) != 0:
        free = unpack_light(wp.array(ptr=queue[wp.static(RQ_SHADOW_LIT)], dtype=wp.vec2ui, shape=(index + 1,))[index])
      if budget > 0:
        unlit = free + casters
        next_lit = shadow_budget.ratio_estimate(unlit, casters, traced + slots.next_c, lit + next_lit)
        lit = shadow_budget.ratio_estimate(unlit, casters, traced, lit)
        next_unlit = unlit
      else:
        lit = free + lit
        unlit = free + unlit
        next_lit = lit + next_lit
        next_unlit = unlit + next_unlit
      direct = lit
      more = next_lit
      if has_rest:  # the lamps left out are shadowed like the listed ones
        rest = wp.array(ptr=queue[wp.static(RQ_SHADOW_REST)], dtype=ShadowRest, shape=(index + 1,))[index]
        direct = lit + unpack_light(rest.far) * shadow_budget.visible_share(lit, unlit)
        more = next_lit + unpack_light(rest.next_far) * shadow_budget.visible_share(next_lit, next_unlit)
      if (budget > 0 or has_rest) and margin < 1.0:
        direct = more + (direct - more) * margin

      if (mark & wp.static(SHADOW_OUTPUT)) != 0:
        place = mark & wp.static(SHADOW_COUNT)
        blocked, _far = _blocked(p, index, place, _shadow_ray(p, index, place))
        half = out_half(p.out.half, wp.static(OUT_SHADOW))
        put1(p.out, half, p.out.table.shadow, worldid, adr, 1.0 - (blocked[0] + blocked[1] + blocked[2]) / 3.0)
      if (mark & wp.static(SHADOW_FILTERED)) != 0:
        state = wp.where(pen.any_lit, 1, 0) | wp.where(pen.any_dark, 2, 0)
        width = pen.width / wp.max(pen.weight, 1.0e-9)
        s = _shadow_point(p, index, worldid, pix)
        _rich_store_soft_buf(p, unit - p.unit_offset, adr, pen.lit, pen.unlit, width, s.dist, s.normal, state)
      if (mark & wp.static(SHADOW_DIRECT)) != 0 and out_on(p.out.bits, wp.static(OUT_DIRECT)):
        half = out_half(p.out.half, wp.static(OUT_DIRECT))
        head = wp.array(ptr=queue[wp.static(RQ_SHADOW_HEAD)], dtype=wp.vec3, shape=(index + 1,))[index]
        put3(p.out, half, p.out.table.direct, worldid, adr, head + direct)
      added = direct
      if (mark & wp.static(SHADOW_SHARED)) != 0:
        share = wp.array(ptr=queue[wp.static(RQ_SHADOW_SHARE)], dtype=wp.vec2ui, shape=(index + 1,))[index]
        added = wp.cw_mul(direct, unpack_light(share))
      if (mark & wp.static(SHADOW_ENDS)) != 0:
        other = unpack_light(wp.array(ptr=queue[wp.static(RQ_SHADOW_PIXEL)], dtype=wp.vec2ui, shape=(index + 1,))[index])
        _rich_write_pixel(p, worldid, pix.camid, adr, other + added, 1.0)
      else:
        _add_to_pixel(p, launch, added, 0.0)

  if not isinstance(programs, ProgramModule):  # the software traversal has no hit programs
    return programs.module

  @wp.func(inline=True)
  def _passes_shadow(p: RichLaunchParams, gi: int) -> bool:
    """Whether a shadow ray passes instance `gi`: its light is not linked to it, or it is
    see-through."""
    if (p.trace_flags & wp.static(RICH_LIGHT_LINKING)) != 0:
      light = intrinsics.optix_payload_shadow_light()
      if light >= 0 and not linking.shadow_linked(p.lit.links[0], light, gi):
        return True
    return (p.trace_flags & wp.static(THIN_TRANSLUCENT_SHADOWS)) != 0 and hits.attenuate_shadow(p.geo, gi)

  hits.define_hit_programs(programs, _AUX_TABLES, bound=geo_bound, passes_shadow=_passes_shadow)
  return programs.module


@final
@dataclasses.dataclass(frozen=True, slots=True)
class RichPrograms:
  """The `ProgramSource` of `build_rich`'s modules."""

  program: str

  def define(self) -> wp.Module:
    """The Warp module of `program`."""
    return build_rich(self.program)
