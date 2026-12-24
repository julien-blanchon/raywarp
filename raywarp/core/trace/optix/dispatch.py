"""Which programs a frame uses (`inline_fast_tier`, `pixel_raygens`), what its scene needs of them,
and the structs that programs and ray batches read (`build_wavefront_structs`)."""

from __future__ import annotations

import functools
import weakref
from typing import TYPE_CHECKING, Final, Literal, NamedTuple

import numpy as np
import warp as wp

from raywarp.core.build.variants import tiers
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.output_layout import (
  OUT_FIRST,
  OUT_FLOW_STATUS,
)
from raywarp.core.kernels.abi.rays import FlexPart
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays
from raywarp.core.kernels.wf_common import (
  CAM_DISTORTION,
  CAM_PINHOLE,
  THIN_ALPHA_CUTOUT,
  THIN_BAKE_MASK,
  THIN_BOX,
  THIN_CENTRED_FIRST,
  THIN_CULL,
  THIN_LEAVE_GLASS,
  THIN_MESH,
  THIN_PLANES,
  THIN_SHARED,
  THIN_SHARED_VISIBLE,
  THIN_TINTED_SHADOWS,
  THIN_TRANSLUCENT_SHADOWS,
  THIN_TWO_SIDED,
  THIN_WORLD,
  THIN_WORLD_UV,
  WAVEFRONT_FEATURES,
  ClosestBatch,
  VisBuffer,
  WavefrontGeo,
)
from raywarp.core.pipeline.derive.fields import reads_shininess
from raywarp.core.pipeline.frame import fields_changing
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.shade.lights import punctual
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials.material import LayeredMaterials, Materials
from raywarp.core.trace import frame_structs
from raywarp.core.trace.optix.device import thin_fast_programs, thin_fast_rich_programs, thin_programs
from raywarp.core.trace.rays import primary

if TYPE_CHECKING:
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.trace.context import FrameContext
  from raywarp.core.trace.optix import accel
  from raywarp.core.trace.optix.device.thin_programs import SceneFlags

# Outputs the smallest programs do not write.
_RICH_EXTRA_AOV_BITS: Final = OUT_FIRST | OUT_FLOW_STATUS


def inline_fast_tier(
  ctx: FrameContext,
  *,
  out_bits: int,
  has_reflective: bool = False,
  max_rays_per_caster: int = 1,
) -> Literal["fast", "rich"]:
  """The programs that render `ctx`: `"rich"` (`thin_fast_rich_programs`) handles every frame,
  `"fast"` (`thin_fast_programs`, OptiX only) is quicker and handles the plain ones: one sample per
  pixel, a pinhole camera, no reflection, glass, motion or output beyond its own."""
  eff = ctx.effective
  s = ctx.settings
  has_ray_rs = s.sensor.ray_rolling_shutter and s.sensor.rolling_shutter > 0.0
  has_dof_ray = s.post.dof_aperture > 0.0

  not_pinhole = ctx.camera_model != primary.PINHOLE
  has_extra_aovs = (out_bits & _RICH_EXTRA_AOV_BITS) != 0
  has_motion = ctx.history is not None or eff.motion
  has_cutout = eff.alpha_cutout or eff.opacity_map

  # Geometry-only renders (e.g. Outputs.of("depth") / Outputs.of("depth", "seg")):
  if not eff.any_rgb:
    if has_motion or not_pinhole or has_extra_aovs or has_cutout or has_ray_rs or has_dof_ray:
      return "rich"
    return "fast"

  has_light_grid = not eff.unlit and eff.culling
  has_light_linking = not eff.unlit and (eff.light_linking or ctx.tables.linking_active)
  has_full_glass = eff.transmissive or eff.refraction or eff.glass_shapes

  soft_casters = _derive_scene_caps(ctx, _cached_static_scene_caps(ctx)).has_soft_casters
  has_soft_shadows = (
    not eff.unlit
    and eff.shadows
    and soft_casters
    and (eff.shadow_samples > 1 or max_rays_per_caster > 1 or s.soft_shadow_filter())
  )
  need_refl = not eff.unlit and eff.glossy > 0 and has_reflective
  need_rich_lighting = (
    (
      not eff.unlit
      and (
        eff.area_lights
        or (eff.visible_lights and s.lighting.visible_lights)
        or eff.specular_weight
        or eff.specular_anisotropy
        or eff.fuzz
        or eff.diffuse_roughness
        or ctx.tables.surface_ext is not None
        or eff.ies
        or has_light_grid
        or has_light_linking
        or (0 < eff.light_cap < ctx.scene.nlight)
        or (eff.shadows and eff.budget > thin_fast_programs.FAST_SHADOW_BUDGET_MAX)
        or eff.light_panels
        or has_soft_shadows
        or (eff.shadows and (eff.translucent_shadows or eff.tinted_shadows))
      )
    )
    or (eff.textures and eff.anisotropy > 1)
    or eff.coat_normal_map
    or eff.flex_materials
    or eff.fog
    or eff.unlit_emission
    or has_cutout
  )
  # Simple non-refractive alpha-blended geoms (`eff.transparency` without refraction/transmission/
  # opacity_map/translucent shadows) stay in `"fast"` via bound-folded `FAST_ALPHA_BLEND` so a
  # single translucent debug marker (e.g. Franka `mocap_target`) never kicks 100% of opaque pixels
  # into `__raygen__fast_glass`.
  if (
    s.aa.spp > 1
    or has_full_glass
    or need_refl
    or need_rich_lighting
    or not_pinhole
    or has_extra_aovs
    or has_motion
    or has_dof_ray
    or has_ray_rs
  ):
    return "rich"
  return "fast"


def _rich_cam_model_id(ctx: FrameContext) -> int:
  """Bound-folded single-projection camera model id for `thin_fast_rich` so OptiX LLVM compiles
  ONLY the active lens model (`OPENCV`, `FISHEYE`, `FTHETA`, `DOUBLE_SPHERE` or `BUNDLE`)."""
  if ctx.camera_model == primary.BUNDLE:
    return thin_fast_rich_programs.RICH_CAM_BUNDLE
  if ctx.camera_model == primary.PINHOLE:
    return CAM_PINHOLE
  projs = {s.projection for s in ctx.cameras.specs}
  if projs == {"fisheye"}:
    return thin_fast_rich_programs.RICH_CAM_FISHEYE
  if projs == {"ftheta"}:
    return thin_fast_rich_programs.RICH_CAM_FTHETA
  if projs == {"double_sphere"}:
    return thin_fast_rich_programs.RICH_CAM_DOUBLE_SPHERE
  if projs <= {"perspective", "orthographic"}:
    return thin_fast_rich_programs.RICH_CAM_OPENCV
  return CAM_DISTORTION


def _alloc_vis(n: int, device: wp.Device) -> VisBuffer:
  """Allocates a packed 16 B/slot (`vec4ui`, 128-bit coalesced) `VisBuffer` of `n` slots."""
  v = VisBuffer()
  v.data = wp.zeros(n, dtype=wp.vec4ui, device=device)
  return v


def _alloc_closest_batch(cap: int, device: wp.Device, *, count: wp.array1d[wp.int32] | None = None) -> ClosestBatch:
  """Allocates a fixed-capacity `ClosestBatch` and its paired output `VisBuffer`."""
  cb = ClosestBatch()
  cb.ray0 = wp.zeros(cap, dtype=wp.vec4, device=device)
  cb.direction = wp.zeros(cap, dtype=wp.vec3, device=device)
  cb.meta = wp.zeros(cap, dtype=wp.int32, device=device)
  cb.count = count if count is not None else wp.zeros(1, dtype=wp.int32, device=device)
  cb.capacity = cap
  cb.vis = _alloc_vis(cap, device)
  return cb


@functools.cache
def _dummy_flex_part(device_str: str) -> wp.array1d[FlexPart]:
  """Cached 1-element dummy `FlexPart` array for scenes without deformables."""
  return wp.zeros(1, dtype=FlexPart, device=wp.get_device(device_str))


@functools.cache
def _dummy_flex_normal(device_str: str) -> wp.array1d[wp.uint32]:
  """Cached 1-element dummy packed normal array for scenes without deformables."""
  return wp.zeros(1, dtype=wp.uint32, device=wp.get_device(device_str))


@functools.cache
def _dummy_vec3(device_str: str) -> wp.array1d[wp.vec3]:
  return wp.zeros(1, dtype=wp.vec3, device=wp.get_device(device_str))


@functools.cache
def _dummy_int(device_str: str) -> wp.array1d[int]:
  return wp.empty(0, dtype=int, device=wp.get_device(device_str))


@functools.cache
def _dummy_int2d(device_str: str) -> wp.array2d[int]:
  return wp.empty((0, 0), dtype=int, device=wp.get_device(device_str))


def _wavefront_word(ctx: FrameContext, scene_flags: SceneFlags | None) -> int:
  """Full runtime build word for `WAVEFRONT_FEATURES` matching `ctx.effective` and `scene_flags`."""
  eff = ctx.effective
  if scene_flags is not None:
    word = thin_programs.build_word(WAVEFRONT_FEATURES, eff, scene_flags)
  else:
    geo = (
      (toggles.GEO_PLANES if eff.planes != 0 else 0)
      | (toggles.GEO_WORLD if eff.world_tree else 0)
      | (toggles.GEO_SHARED if eff.shared else 0)
      | (toggles.GEO_COMPACT if eff.compact_poses else 0)
      | (toggles.GEO_VISIBLE if eff.visibility else 0)
      | (toggles.GEO_SHARED_VISIBLE if eff.visibility and eff.shared else 0)
    )
    word = tiers.word(WAVEFRONT_FEATURES, eff) | (geo & WAVEFRONT_FEATURES.bound)
  word |= toggles.high(toggles.SOFT_SHADOWS | toggles.ANISOTROPY)
  if ctx.tables.surface_ext is not None:
    word |= toggles.high(toggles.SURF_EXT)
  return word


def _wavefront_trace_flags(  # noqa: C901 (packs runtime THIN_* bitmask from ctx and scene flags)
  ctx: FrameContext,
  scene_flags: SceneFlags | None,
  *,
  centred: bool,
  bake: bool = False,
) -> int:
  """The `THIN_*` flags of a launch (`bake`: of the rays of a bake)."""
  eff = ctx.effective
  flags = 0
  if scene_flags is not None:
    if scene_flags.has_instances:
      flags |= THIN_WORLD
    if scene_flags.has_shared:
      flags |= THIN_SHARED
    if scene_flags.has_mesh:
      flags |= THIN_MESH
    if scene_flags.has_box:
      flags |= THIN_BOX
    if eff.visibility and scene_flags.shared_visible:
      flags |= THIN_SHARED_VISIBLE
  else:
    if eff.world_tree:
      flags |= THIN_WORLD
    if eff.shared:
      flags |= THIN_SHARED
    flags |= THIN_MESH | THIN_BOX
  if eff.planes != 0:
    flags |= THIN_PLANES
  if not bake and eff.backface_culling:
    flags |= THIN_CULL
  if eff.two_sided:
    flags |= THIN_TWO_SIDED
  if eff.alpha_cutout:
    flags |= THIN_ALPHA_CUTOUT
  if eff.world_uv:
    flags |= THIN_WORLD_UV
  if centred:
    flags |= THIN_CENTRED_FIRST
  if eff.translucent_shadows:
    flags |= THIN_TRANSLUCENT_SHADOWS
  if eff.tinted_shadows:
    flags |= THIN_TINTED_SHADOWS
  if not bake and eff.glass_shapes:
    flags |= THIN_LEAVE_GLASS
  if bake:
    flags |= THIN_BAKE_MASK
  return flags


class _SceneCaps(NamedTuple):
  """Host-cached per-generation light & material caps for Wavefront launch sizing/gating."""

  n_casters: int
  has_reflective: bool
  max_rays_per_caster: int
  n_dir_casters: int
  has_soft_casters: bool = True


class _StaticSceneCaps(NamedTuple):
  """One-time host summary of immutable `GpuScene` tables (zero D2H syncs on later frames)."""

  n_casters: int
  n_dir_casters: int
  has_light_radius: bool
  has_non_dir_light_radius: bool
  min_roughness: float
  has_default_mat: bool


_STATIC_CAPS_CACHE: Final[dict[int, dict[tuple[int, frozenset[str], frozenset[str]], _StaticSceneCaps]]] = {}


def _cached_static_scene_caps(ctx: FrameContext) -> _StaticSceneCaps:
  """Host-cached `_StaticSceneCaps` for `ctx.scene` (zero repeated D2H `host_copy` syncs)."""
  binding_slots = frozenset(ctx.scene.binding.slots(None))
  scene = ctx.scene
  scene_id = id(scene)
  key = (scene.nlight, frozenset(ctx.per_world_fields), binding_slots)
  per_scene = _STATIC_CAPS_CACHE.get(scene_id)
  if per_scene is None:
    per_scene = {}
    _STATIC_CAPS_CACHE[scene_id] = per_scene
    weakref.finalize(scene, _STATIC_CAPS_CACHE.pop, scene_id, None)
  cached = per_scene.get(key)
  if cached is None:
    cached = _static_scene_caps(ctx)
    per_scene[key] = cached
  return cached


def _static_scene_caps(ctx: FrameContext) -> _StaticSceneCaps:
  """Reads immutable `ctx.scene.tables` once per `(scene, nlight, per_world, binding)`."""
  n_casters = _count_casters_raw(ctx)
  n_dir = _count_dir_casters(ctx, n_casters)
  live = ctx.per_world_fields | set(ctx.scene.binding.slots(None))
  if "light.radius" in live or "light.shape" in live:
    has_light_radius = True
    has_non_dir_light_radius = True
  else:
    rad_tbl = ctx.scene.tables.get("light.radius")
    if rad_tbl is not None and rad_tbl.size > 0:
      rads = np.asarray(host_copy(rad_tbl), dtype=np.float32)
      has_light_radius = bool(np.any(rads > 0.0))
      if not has_light_radius:
        has_non_dir_light_radius = False
      elif "light.type" in live or "light.cast_shadow" in live:
        has_non_dir_light_radius = True
      else:
        type_tbl = ctx.scene.tables.get("light.type")
        if type_tbl is None:
          has_non_dir_light_radius = True
        else:
          ltypes = np.asarray(host_copy(type_tbl), dtype=np.int32)
          rad_2d = rads.reshape(-1, rads.shape[-1])
          non_dir_2d = (ltypes != punctual.LIGHT_DIRECTIONAL).reshape(-1, ltypes.shape[-1])
          n_l = min(rad_2d.shape[1], non_dir_2d.shape[1])
          has_rad_col = np.any(rad_2d[:, :n_l] > 0.0, axis=0)
          is_non_dir_col = np.any(non_dir_2d[:, :n_l], axis=0)
          cast_tbl = ctx.scene.tables.get("light.cast_shadow")
          if cast_tbl is not None:
            casts_col = np.any(np.asarray(host_copy(cast_tbl), dtype=bool).reshape(-1, cast_tbl.shape[-1])[:, :n_l], axis=0)
          else:
            casts_col = np.ones(n_l, dtype=bool)
          has_non_dir_light_radius = bool(np.any(has_rad_col & is_non_dir_col & casts_col))
    else:
      has_light_radius = False
      has_non_dir_light_radius = False
  # The suns cut out of the environment maps are directional lights in no table.
  has_light_radius = has_light_radius or bool(np.any(ctx.scene.environment.suns.angle > 0.0))

  min_rough = float("inf")
  rough_tbl = ctx.scene.tables.get("material.specular_roughness")
  if rough_tbl is not None and rough_tbl.size > 0:
    min_rough = float(np.min(np.asarray(host_copy(rough_tbl), dtype=np.float32)))
  has_default_mat = True
  mat_tbl = ctx.scene.tables.get("instance.material")
  if mat_tbl is not None and mat_tbl.size > 0:
    has_default_mat = bool(np.any(np.asarray(host_copy(mat_tbl), dtype=np.int32) < 0))
  return _StaticSceneCaps(
    n_casters,
    n_dir,
    has_light_radius,
    has_non_dir_light_radius,
    min_rough,
    has_default_mat,
  )


def _derive_scene_caps(ctx: FrameContext, static: _StaticSceneCaps) -> _SceneCaps:
  """Derives frame `_SceneCaps` from cached `_StaticSceneCaps` and `ctx` with zero D2H reads."""
  eff = ctx.effective
  n_casters = static.n_casters
  sh_samples = max(eff.shadow_samples, 1)
  if sh_samples <= 1 or ctx.scene.nlight <= 0:
    max_rays = 1
  elif eff.area_lights or static.has_light_radius:
    max_rays = sh_samples
  else:
    max_rays = 1

  max_r = ctx.params.reflection_max_roughness
  live = ctx.per_world_fields | set(ctx.scene.binding.slots(None))
  # An instance that changes its material takes another of the table, whose lowest roughness counts
  # already, or none.
  gloss = live & fields_changing("gloss") - {"instance.material"}
  no_material = static.has_default_mat or "instance.material" in live
  if not (eff.any_rgb and not eff.unlit and eff.glossy > 0):
    has_refl = False
  elif eff.clearcoat or eff.orm_map:
    has_refl = True
  elif gloss or reads_shininess(ctx.scene, ctx.per_world_fields):
    has_refl = True
  else:
    has_refl = static.min_roughness < max_r or (0.5 < max_r and no_material)

  has_soft_casters = (
    eff.shadows
    and n_casters > 0
    and (eff.area_lights or static.has_non_dir_light_radius or (eff.sun_disc and static.has_light_radius))
  )
  return _SceneCaps(n_casters, has_refl, max_rays, static.n_dir_casters, has_soft_casters)


def _count_casters_raw(ctx: FrameContext) -> int:
  """Reads `light.cast_shadow` once to count potential shadow-casting lights for `ctx`."""
  nlight = ctx.scene.nlight
  if nlight <= 0:
    return 0
  if "light.cast_shadow" in ctx.per_world_fields or "light.cast_shadow" in ctx.scene.binding.slots(None):
    return nlight
  table = ctx.scene.tables.get("light.cast_shadow")
  if table is None:
    return nlight
  if not isinstance(table, wp.array):
    table = table.values
  arr = np.asarray(host_copy(table), bool)
  rows = arr.reshape(-1, arr.shape[-1]) if arr.size else np.zeros((1, 0), bool)
  base_casters = int(rows.any(axis=0).sum())
  extra = max(0, nlight - int(rows.shape[1]))
  return min(nlight, base_casters + extra)


def _max_rays_per_caster(ctx: FrameContext) -> int:
  """Exact upper bound on shadow rays emitted per casting light for `ctx` (1 for hard lights)."""
  return _derive_scene_caps(ctx, _cached_static_scene_caps(ctx)).max_rays_per_caster


def _count_dir_casters(ctx: FrameContext, n_casters: int) -> int:
  """Number of shadow-casting directional lights in `ctx`."""
  if n_casters <= 0 or ctx.scene.nlight <= 0:
    return 0
  live = ctx.per_world_fields | set(ctx.scene.binding.slots(None))
  if "light.type" in live or "light.cast_shadow" in live:
    return n_casters
  type_tbl = ctx.scene.tables.get("light.type")
  if type_tbl is None:
    return n_casters
  types = np.asarray(host_copy(type_tbl), dtype=np.int32)
  is_dir = np.any(types == punctual.LIGHT_DIRECTIONAL, axis=0)
  extra = max(0, ctx.scene.nlight - int(is_dir.shape[0]))
  cast_tbl = ctx.scene.tables.get("light.cast_shadow")
  if cast_tbl is None:
    return min(n_casters, int(is_dir.sum()) + extra)
  casts = np.any(np.asarray(host_copy(cast_tbl), dtype=bool), axis=0)
  n = min(len(is_dir), len(casts))
  return min(n_casters, int(np.sum(is_dir[:n] & casts[:n])) + extra)


def _copy_struct[S](s: S) -> S:
  """Shallow copy of a Warp struct instance."""
  out = type(s)()
  for name, value in bake_cache.fields(s).items():
    setattr(out, name, value)
  return out


def _materials_from_layered(mats: LayeredMaterials) -> Materials:
  """Extracts the lean `Materials` view (leading 26 fields) from `LayeredMaterials`."""
  fast = Materials()
  for name in bake_cache.fields(fast):
    setattr(fast, name, getattr(mats, name))
  return fast


def _has_reflective(ctx: FrameContext) -> bool:
  """Whether any surface in `ctx` can emit a glossy, mirror, or clearcoat reflection ray."""
  return _derive_scene_caps(ctx, _cached_static_scene_caps(ctx)).has_reflective


def build_wavefront_structs(
  ctx: FrameContext,
  frame: Frame,
  scene_obj: accel.OptixScene | None,
) -> tuple[WavefrontGeo, LayeredMaterials, Lights, Cameras, EnvironmentArrays, OutputArrays]:
  """Builds the fixed-layout structs (`WavefrontGeo`, `LayeredMaterials`, ...) for any scene."""
  dev_str = str(wp.get_device(ctx.scene.device))
  word = _wavefront_word(ctx, scene_obj)
  rt = toggles.of(ctx.effective)
  rt.flags |= toggles.SOFT_SHADOWS | toggles.ANISOTROPY
  if ctx.effective.tinted_shadows:
    rt.flags |= THIN_TINTED_SHADOWS
  rt.glossy = ctx.params.rt.glossy

  geo = frame_structs._common(WavefrontGeo(), ctx, frame, live_uv=True)
  toggles.store(geo, word)
  geo.rt = rt
  if scene_obj is not None:
    geo.rt_handle = wp.uint64(scene_obj.worlds.handle if scene_obj.worlds is not None else 0)
    geo.rt_cell = scene_obj.tables.cell
    geo.rt_shared = wp.uint64(scene_obj.shared.handle if scene_obj.shared is not None else 0)
    geo.plane_ids = scene_obj.plane_table
    geo.flex_part = scene_obj.flex_part
    geo.flex_normal = scene_obj.flex_normal
  else:
    geo.rt_handle = wp.uint64(0)
    geo.rt_cell = _dummy_vec3(dev_str)
    geo.rt_shared = wp.uint64(0)
    geo.plane_ids = ctx.tables.planes
    geo.flex_part = ctx.software.bvh.deformables.parts if ctx.software.bvh is not None else _dummy_flex_part(dev_str)
    geo.flex_normal = ctx.software.bvh.deformables.normals if ctx.software.bvh is not None else _dummy_flex_normal(dev_str)

  meshes = ctx.scene.meshes
  tables = ctx.tables
  mats = LayeredMaterials()
  mats.bits = word & toggles.HALF
  mats.mesh_adr = meshes.adr
  mats.mesh_vert = meshes.vert
  mats.mesh_normal = meshes.normal
  mats.mesh_face = meshes.face
  frame_structs.fill(mats, frame)
  mats.texture_taps = ctx.effective.anisotropy
  mats.mesh_facetexcoord = meshes.facetexcoord
  mats.mesh_facenormal = meshes.facenormal
  mats.mesh_texcoord = meshes.texcoord
  mats.instance_emitter_light = tables.emitter_light
  mats.textures = ctx.scene.texture_array
  mats.tex_size = ctx.scene.tex_size
  mats.tex_layout = ctx.scene.tex_layout
  mats.mesh_facecolor = meshes.facecolor
  mats.mesh_color = meshes.color
  mats.material_alpha_cutoff = frame_structs.alpha_cutoffs(ctx, frame)
  mats.material_uv_mapping, mats.mesh_uv_second = frame_structs._uv_mappings(ctx)
  mats.mip_coverage = float(ctx.settings.surfaces.foliage_mip_coverage)
  mats.instance_optics = tables.optics
  mats.material_coat_ior = frame.material_coat_eta
  mats.material_layer, mats.mesh_tangent, mats.cloth_lut = (
    tables.layers if tables.layers is not None else frame_structs.empty_layers(dev_str)
  )
  mats.material_diffuse_roughness = frame.material_base_diffuse_roughness
  mats.material_model = tables.material_model
  mats.surface_ext = tables.surface_ext if tables.surface_ext is not None else tables.no_surface_ext

  lit = frame_structs.lights_struct(ctx, ctx.light_grid)
  toggles.store(lit, word & ~toggles.GEO_ALL)

  env = frame_structs.environment(ctx, frame)
  toggles.store(env, word & ~toggles.GEO_ALL)
  env.params.rt = rt

  cams = ctx.camera_struct(frame)
  out = ctx.buffers.struct(ctx.output_tables())
  return geo, mats, lit, cams, env, out


def casts_shadows(ctx: FrameContext) -> bool:
  """Whether the frames of `ctx` trace shadow rays to lights."""
  eff = ctx.effective
  return eff.any_rgb and not eff.unlit and eff.shadows and ctx.scene.nlight > 0


def pixel_raygens(ctx: FrameContext) -> list[str]:
  """The pixel programs (`RICH_RAYGENS`) the frames of `ctx` can launch: the reflections' too
  where no surface sends such a ray yet, since `reflections.max_roughness` changes live."""
  eff = ctx.effective
  seen_glass = eff.any_rgb and (eff.transparency or eff.transmissive or eff.refraction or eff.glass_shapes)
  glass = seen_glass or (eff.any_rgb and eff.shadows and (eff.translucent_shadows or eff.tinted_shadows))
  raygens = [thin_fast_rich_programs.RICH_GLASS if glass else thin_fast_rich_programs.RICH_REFL]
  if casts_shadows(ctx):
    raygens.append(thin_fast_rich_programs.RICH_SHADOW)
  if seen_glass:
    raygens.append(thin_fast_rich_programs.RICH_GLASS_WALK)
  if eff.any_rgb and not eff.unlit and eff.glossy > 0:
    raygens.append(thin_fast_rich_programs.RICH_GLASS_BOUNCE if glass else thin_fast_rich_programs.RICH_BOUNCE)
  return raygens
