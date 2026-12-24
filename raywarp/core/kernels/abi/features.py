"""The list of compile-time choices one render kernel is built for (which effects, outputs and
scene contents it handles): the key under which compiled kernels are cached.

`Features`: the kernels are built from a few constant ones (`wf_common.WAVEFRONT_FEATURES` and the
pixel programs' own). `core/build/variants/resolve.py` `resolve_features` resolves those of a
renderer's settings, which the host code reads.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Final, TypedDict

if TYPE_CHECKING:
  from raywarp.core.kernels.abi.rays import Trees

# Features.nlight of a kernel that serves any light count: the light table's (`Lights.nlight`).
RUNTIME_LIGHTS: Final = -1
# `Features.light_forms` values: 1..SMALL_LIGHTS_MAX the camera rays' light loop over a small table
# (every light exact and traced, that many straight-line entries, whatever the budget and the cap:
# ranking a table this small costs more than it saves), LIGHT_FORM_GENERAL the loop over the light
# source (grid, cap, budget).
SMALL_LIGHTS_MAX: Final = 4
LIGHT_FORM_GENERAL: Final = SMALL_LIGHTS_MAX + 1


# `Features.planes` values (`trace/accel/query.make_plane_queries`; the plane ids are run-time data,
# `GeometryFields.plane_ids`): no plane code (the scene's queries intersect no analytic plane), or
# a loop over the table. Compiled in unused, the plane code at every trace site cost the bundle
# two large plane-free interiors 15-24 % (RTX, fast). One form for every count: a
# few-plane form beside it would add a third of the bundle's builds.
PLANES_NONE: Final = 0
PLANES_SOME: Final = 1


def plane_form(nplane: int) -> int:
  """The `Features.planes` value of a scene whose queries intersect `nplane` analytic planes."""
  return PLANES_SOME if nplane > 0 else PLANES_NONE


def small_form(light_forms: int) -> int:
  """The entry count of light-loop form `light_forms` (`Features.light_forms`): 0 unless the small
  form."""
  return light_forms if 0 < light_forms <= SMALL_LIGHTS_MAX else 0


# Not slots: `_base/named.py` reads fields through `vars()` (`canonical.canonical`).
@dataclasses.dataclass(frozen=True, kw_only=True)
class Features:
  """Everything a render kernel is specialised on, resolved from the compile-time settings against
  the scene's capabilities, the cameras, the per-world declaration and the device."""

  shape_types: tuple[int, ...]
  traversal: str
  backface_culling: bool
  # Samples per pixel side (aa.spp).
  spp: int
  # A shaded output (`Outputs.shaded`): the shaded body, else the geometry-only one. Which outputs
  # and in which precision is run-time data, the output word (`kernels/abi/output_layout.py`).
  any_rgb: bool
  # surfaces.shading="unlit": the base color as is (kernels/surface.py shade_unlit).
  unlit: bool
  # Distance fog and haze of the camera rays (settings.Atmosphere; shade/environment/fog.py).
  fog: bool
  # The scene's light count (a constant loop bound), or RUNTIME_LIGHTS.
  nlight: int
  has_spot: bool
  # IES photometric profiles (shade/lights/ies.py): some light has one (profiled area lights are
  # shaded in their point form).
  ies: bool
  # UsdLux 64-bit lightLink / shadowLink masks (`LightLinks.linking_active`).
  light_linking: bool = False
  shadows: bool
  shadow_samples: int
  budget: int
  culling: bool
  # Lights shaded exactly per point, the rest diffusely (lighting.max_exact; 0: all); at glossy
  # reflection hits (reflections.max_exact).
  light_cap: int
  hit_light_cap: int
  # The camera rays' light-loop form (0: no shadowed loop): the small form's entry count when the
  # scene's table fits it (no grid), else LIGHT_FORM_GENERAL.
  light_forms: int = 0
  area_lights: bool
  headlight: bool
  env_lit: bool
  env_background: bool
  textures: bool
  # Texture taps along the footprint's major axis at grazing angles (1: isotropic;
  # surfaces.anisotropy).
  anisotropy: int
  base_color_map: bool
  normal_map: bool
  orm_map: bool
  emissive_map: bool
  opacity_map: bool
  diffuse_roughness_map: bool
  # A normal map has a per-axis strength / offset (`pipeline.upload.materials.scaled_normal_maps`):
  # Toksvig on the fetched texel, the texel map unclamped (`shade/materials/uv_maps.py`).
  scaled_normal_map: bool
  # Specular anti-aliasing and the meshes' interpolated vertex normals: always on (no setting),
  # off only where a build does not read them (`canonical`: unlit and geometry-only builds).
  specular_aa: bool
  vertex_normals: bool
  transparency: bool
  mesh_frames: bool
  # Per-instance UV transforms and UV sets (GeometryFields.mesh_instance).
  uv_maps: bool
  live_material_uv: bool
  # A material projects its UVs from the world position (`Materials.material_uv_world`,
  # `uv_frame.world_uv_frame`).
  world_uv: bool
  # The motion output's history (core/post/temporal/state.py); off: no temporal state (`history`).
  motion: bool
  # Irradiance probe GI (core/shade/gi/).
  gi: bool
  # Traced glossy reflections (core/kernels/reflections.py); 0: off (render kernels without them).
  glossy: int
  # Shadow rays at reflection hits: 0 none, 1 directional lights (settings.REFLECTION_SHADOWS).
  reflection_shadows: int
  # Shadow rays of directional lights pass translucent instances (instance_shadow_transmit); tinted:
  # their transmittance is colored (RGB visibilities).
  translucent_shadows: bool
  tinted_shadows: bool
  # Directional lights with an angular radius (`light.radius`): shadow rays sample their disc
  # (the area shadows' fixed pattern).
  sun_disc: bool
  # The EON rough diffuse lobe (OpenPBR base_diffuse_roughness).
  diffuse_roughness: bool
  # Clearcoat layer (instance.shading coat bits): a second GGX lobe over the base.
  clearcoat: bool
  # Alpha test of cut-out materials in every ray query (core/trace/accel/cutout.py).
  alpha_cutout: bool
  # Back-face culling skips the instances of `GpuScene.instance_twosided`
  # (GeometryFields.instance_twosided).
  two_sided: bool
  # The material carrier holds the OpenPBR specular weight and the specular models
  # (`material.material_type`), for materials whose reflectance derives from them (`resolve.py`).
  specular_weight: bool
  light_panels: bool
  # Camera rays see the scene's area lights without geometry (`shade/lights/visible.py`;
  # compiled in only for scenes that have one: `Capabilities.visible_lights`).
  visible_lights: bool
  # Per-vertex colors multiply the base color (Materials.mesh_color; host scenes).
  vertex_colors: bool
  # Unlit materials (`ShadingFlag.UNLIT`): no light, base color plus emission display-relative
  # (`Surface.unlit`); display-relative emission on lit materials (`ShadingFlag.DISPLAY_EMISSION`,
  # glTF). The emission sites read `Surface.display_emission` beside `Params.relative_emission`.
  unlit_emission: bool
  # A deformable has a material (`Deformables.material`, `core/shade/materials/flex.py`): flex hits
  # read its color, metallic / roughness / specular / emission and (with UVs) its texture maps.
  flex_materials: bool
  # Shared scenery (core/pipeline/worlds/sharing.py): some rendered instances are shared by every
  # world, in their own BVH / IAS traced by every world; world_tree: the per-world BVH / IAS holds
  # some. compact_poses: the per-world pose arrays hold only the per-world instances (column
  # `GeometryFields.pose_slot[i]`; a shared instance reads the shared pose table at -1 - slot); off,
  # instance i is column i (MuJoCo's aliased d.geom_xpos) and a shared one reads world 0's row.
  # visibility: the per-world "instance.visible" table is read (shared and per-world instances,
  # `GeometryFields.visible_slot`).
  # planes: whether the analytic planes' code is compiled in (`plane_form`):
  # the planes the backend intersects beside its structures (`TraceBackend.analytic_planes`: OptiX
  # every rendered plane; software the per-world planes with shared scenery, else they are in the
  # worlds' BVH).
  shared: bool
  world_tree: bool
  compact_poses: bool
  visibility: bool
  planes: int
  # Transmissive materials' translucent layers are shaded specular-only (ShadingFlag.TRANSMISSIVE).
  transmissive: bool
  # Solid glass: solid transmissive materials (an optics row: refraction index or Beer-Lambert
  # extinction, `pipeline/upload/optics.py`) bend and absorb camera rays in the layer loop
  # (`layer.nested_dielectric_step_tir`, `layer.medium_absorb`). Its own class: compiled into the
  # shared layer loop, this code cost a feature-dense room without solid glass 28 %.
  refraction: bool
  # Solid glass on analytic primitives (spheres, boxes, capsules, ellipsoids, cylinders; the word
  # bit `toggles.GLASS_SHAPES`): an OptiX camera ray inside a
  # sphere, capsule or box leaves it through its analytic exit face (OptiX's
  # curves report no hit from inside, and one trace orders a box's exit face flush with another
  # surface arbitrarily), and past the layer budget inside one sees the ambient light ahead
  # (`pixel._make_through_ambient`), not the background (both backends; the software traversal
  # reports the exit crossings itself).
  glass_shapes: bool
  # The layered lobes (`LayeredMaterials`, `shade/materials/layers.py`): anisotropic GGX, the fuzz
  # (Charlie) layer with the cloth wrap, the OpenPBR coat (own IOR, color, darkening, albedo-scaled
  # base), the coat's own normal (map, unmapped or the base's) and its map, and the layered texture
  # roles (anisotropy strength, fuzz color / roughness).
  specular_anisotropy: bool
  fuzz: bool
  coat_layer: bool
  coat_normal: bool
  coat_normal_map: bool
  layered_maps: bool
  # Normal-mapped specular fades below the geometric horizon (Filament listing 39).
  horizon_fade: bool
  # The `Toggles.flags` bits of the compiled effects that each launch switches (`toggles.on`); 0:
  # every compiled effect is on.
  switches: int
  # The bits of the build word that the programs read (`toggles.bound_on`); 0: none.
  bound: int = 0
  # The output word (`output_layout.OutputLayout.word`; 0 on OptiX). No kernel reads it here: a
  # change of it starts the warm-up of the new outputs' kernels.
  out_word: int = 0

  @property
  def trees(self) -> Trees:
    """(world_tree, shared, compact_poses, visibility, planes): what ray queries are built for
    (the plane ids are run-time data, `GeometryFields.plane_ids`; `planes` their loop form)."""
    return (self.world_tree, self.shared, self.compact_poses, self.visibility, self.planes)

  @property
  def layered(self) -> bool:
    """Whether the material carrier is `LayeredMaterials` (a layered lobe is compiled in)."""
    return self.specular_anisotropy or self.fuzz or self.coat_layer or self.coat_normal

  @property
  def history(self) -> bool:
    """Whether the frame needs the temporal inputs (frame index, history, previous poses)."""
    return self.motion


class LightFeatures(TypedDict):
  """`Features` fields of the light loop and the environment (`_lights`)."""

  nlight: int
  has_spot: bool
  ies: bool
  light_linking: bool
  culling: bool
  light_cap: int
  hit_light_cap: int
  area_lights: bool
  headlight: bool
  env_lit: bool
  env_background: bool


class ShadowFeatures(TypedDict):
  """`Features` fields of the shadow rays (`_shadows`)."""

  shadows: bool
  shadow_samples: int
  budget: int
  reflection_shadows: int
  translucent_shadows: bool
  tinted_shadows: bool
  sun_disc: bool


class SurfaceFeatures(TypedDict):
  """`Features` fields of culling, normals, textures, translucency and cut-outs (`_surfaces`)."""

  backface_culling: bool
  two_sided: bool
  vertex_normals: bool
  textures: bool
  anisotropy: int
  base_color_map: bool
  normal_map: bool
  orm_map: bool
  emissive_map: bool
  opacity_map: bool
  diffuse_roughness_map: bool
  transparency: bool
  alpha_cutout: bool


class LayerFeatures(TypedDict):
  """`Features` fields of the layered lobes (`_layers`)."""

  specular_anisotropy: bool
  fuzz: bool
  coat_layer: bool
  coat_normal: bool
  coat_normal_map: bool
  layered_maps: bool
  horizon_fade: bool


class MaterialFeatures(TypedDict):
  """`Features` fields of the material capabilities (`resolve._materials`)."""

  uv_maps: bool
  live_material_uv: bool
  world_uv: bool
  scaled_normal_map: bool
  diffuse_roughness: bool
  clearcoat: bool
  specular_weight: bool
  transmissive: bool
  refraction: bool
  glass_shapes: bool
  light_panels: bool
  vertex_colors: bool
  unlit_emission: bool
  flex_materials: bool
