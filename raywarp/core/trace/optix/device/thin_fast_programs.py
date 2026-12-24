"""The one-launch OptiX renderer's programs for opaque scenes: trace, shade and store a pixel in
one raygen.

- `__raygen__fast_pbr_notex`, `__raygen__fast_pbr_tex`: one sample per pixel, without and with
  textures (isotropic filtering).
- `__raygen__fast_pbr_coat_notex`, `__raygen__fast_pbr_coat_tex`: the same with clearcoat.
- `__raygen__fast_alpha_tail`: finishes the pixels whose ray met many alpha-tested surfaces.

Reflections, glass, several samples per pixel, other cameras and more outputs are in
`thin_fast_rich_programs.py`. Settings are bound values: OptiX folds them when it compiles the
module. `FastLaunchParams` stays under OptiX's 8,192 B, so tables are read from constant memory.
"""

from __future__ import annotations

import dataclasses
from typing import Final, cast, final

import warp as wp

from raywarp._base.types import (
  CLOSED_PANE,
  COAT_ROUGHNESS_SHIFT,
  COAT_WEIGHT_SHIFT,
  DEFAULT_MATERIAL_PARAMS,
  LayerFlag,
  MaterialUvMapping,
  MeshAdr,
  ShapeType,
  tex_affine,
  uv_xform,
)
from raywarp.core.kernels import ambient, layer, lighting, native, surface
from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.output_layout import (
  OUT_ALPHA,
  OUT_CHW8,
  OUT_CHW16,
  OUT_DEPTH,
  OUT_HDR,
  OUT_LUMINANCE,
  OUT_RGB8,
  OUT_RGBA,
  OUT_SEG,
)
from raywarp.core.kernels.abi.rays import (
  FLEX_HIT,
  UNBOUNDED_SHADOW_DIST,
  Hit,
  OptixFields,
  casts_shadow,
  frame_scale,
  no_hit,
  offset_floor,
  optix_geometry_type,
  ray_offset,
)
from raywarp.core.kernels.abi.structs import u32s
from raywarp.core.kernels.abi.tables import (
  batched,
  emission_radiance,
  exposure_at,
)
from raywarp.core.kernels.abi.toggles import out_on
from raywarp.core.kernels.display import coverage as display_coverage
from raywarp.core.kernels.display import inline_exposure, store_ambient, store_hdr, write_display
from raywarp.core.kernels.generic import concrete
from raywarp.core.kernels.wf_common import (
  AOV_TRANSPARENT_EPS,
  THIN_CULL,
  THIN_PLANES,
  THIN_SHARED,
  THIN_SHARED_VISIBLE,
  THIN_SINGLE_CAM,
  THIN_WORLD,
  WAVEFRONT_FAST_FEATURES,
  WavefrontGeo,
)
from raywarp.core.post.grading import color as grading_color
from raywarp.core.post.grading.transform import make_display
from raywarp.core.shade.environment.background import make_background
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import evaluators as light_evaluators
from raywarp.core.shade.lights import punctual
from raywarp.core.shade.materials import evaluate, material, texture
from raywarp.core.shade.materials import flex as flex_lib
from raywarp.core.shade.materials.material import LayerConstants, LayeredMaterials, Lobes, Surface
from raywarp.core.shade.materials.shape_normal import face_viewer, make_shape_normal
from raywarp.core.shade.materials.uv_frame import make_apply_maps
from raywarp.core.shade.shadows import budget as shadow_budget
from raywarp.core.trace.optix.device import hits
from raywarp.core.trace.optix.device import thin_fast_common as _common
from raywarp.core.trace.optix.device import trace as rt_trace
from raywarp.core.trace.optix.device.closest import make_closest_ray, make_plane_hit
from raywarp.core.trace.optix.device.intrinsics import SHARED_RAY
from raywarp.core.trace.optix.device.program_module import ProgramModule
from raywarp.core.trace.optix.device.thin_fast_common import (
  FAST_FLEX,
  FastEnvironmentArrays,
  FastLights,
  FastOutputArrays,
  InlineCameras,
)
from raywarp.core.trace.optix.device.thin_fast_common import (
  coat_row as _fast_coat_row,
)
from raywarp.core.trace.optix.device.thin_fast_common import (
  fast_div as _fast_div,
)
from raywarp.core.trace.rays import camera, primary

# The ray-generation programs: textured or not, clearcoated or not, and the second pass that blends
# transparent surfaces.
FAST_PBR_NOTEX: Final = "__raygen__fast_pbr_notex"
FAST_PBR_COAT_NOTEX: Final = "__raygen__fast_pbr_coat_notex"
FAST_PBR_TEX: Final = "__raygen__fast_pbr_tex"
FAST_PBR_COAT_TEX: Final = "__raygen__fast_pbr_coat_tex"
FAST_ALPHA_TAIL: Final = "__raygen__fast_alpha_tail"
FAST_ALPHA_TAIL_REGISTERS: Final = 112
FAST_RAYGENS: Final = (
  FAST_PBR_NOTEX,
  FAST_PBR_COAT_NOTEX,
  FAST_PBR_TEX,
  FAST_PBR_COAT_TEX,
  FAST_ALPHA_TAIL,
)
# Maximum shadow caster budget supported inline in scalar registers (0 B .local).
FAST_SHADOW_BUDGET_MAX: Final = 4

# Output bits that indicate at least one color/radiance output is active (0 => geometry-only).
OUT_ANY_COLOR: Final = OUT_RGBA | OUT_RGB8 | OUT_CHW8 | OUT_CHW16 | OUT_HDR | OUT_LUMINANCE
# Bound `trace_flags` bits (`FAST_UNIFORM_MULTICAM` shared with `rich`;
# `FAST_ALPHA_BLEND` is fast-only, never passed to `RichLaunchParams`, disjoint from `THIN_*`).
FAST_ALPHA_BLEND: Final = 1 << 20
FAST_UNIFORM_MULTICAM: Final = 1 << 27

_MESH: Final = int(ShapeType.MESH)
_SDF: Final = int(ShapeType.SDF)
_COAT_OPENPBR: Final = int(LayerFlag.COAT_OPENPBR)
_COAT_BASE_NORMAL: Final = int(LayerFlag.COAT_BASE_NORMAL)
_NO_METALLIC: Final = DEFAULT_MATERIAL_PARAMS[0]
_NO_ROUGHNESS: Final = DEFAULT_MATERIAL_PARAMS[1]
_NO_REFLECTANCE: Final = DEFAULT_MATERIAL_PARAMS[2]

# Lean runtime switch & bound masks restricted strictly to features supported by core `thin_fast`.
# Crucially omits `high(toggles.ANISOTROPY)` so textured variants
# compile 1-tap isotropic filtering (zero 16-tap `ellipse_axes` bloat).
_FAST_SWITCHES: Final = (
  toggles.GI | toggles.ENV_LIT | toggles.ENV_BACKGROUND | toggles.SHADOWS | toggles.HEADLIGHT | toggles.BACKFACE_CULLING
)
_FAST_NOTEX_BOUND: Final = (
  toggles.SETTING_GI
  | toggles.SETTING_ENV_LIT
  | toggles.GEO_ALL
  | toggles.SHAPE_ALL
  | toggles.SCENE_SPOT
  | toggles.SCENE_TWO_SIDED
  | toggles.CLASS_HEADLIGHT
)
_FAST_COAT_BOUND: Final = _FAST_NOTEX_BOUND | toggles.CLASS_COAT | toggles.CLASS_LAYERS
_FAST_TEX_BOUND: Final = (
  _FAST_NOTEX_BOUND
  | toggles.CLASS_BASE_MAP
  | toggles.CLASS_MAPS
  | toggles.CLASS_MATERIALS
  | toggles.SCENE_HORIZON_FADE
  | toggles.high(
    toggles.MAT_VERTEX_COLORS
    | toggles.MAP_NORMAL
    | toggles.MAP_ORM
    | toggles.MAP_EMISSIVE
    | toggles.MAP_UV_SETS
    | toggles.MAP_WORLD_UV
    | toggles.MAP_LIVE_UV
  )
)

# Minimal deduplicated Feature specs (helpers share 1 copy instead of 4 across raygens).
_FAST_NOTEX_FEATURES: Final = dataclasses.replace(
  WAVEFRONT_FAST_FEATURES,
  light_forms=0,
  textures=False,
  anisotropy=1,
  base_color_map=False,
  normal_map=False,
  orm_map=False,
  emissive_map=False,
  opacity_map=False,
  scaled_normal_map=False,
  uv_maps=False,
  live_material_uv=False,
  world_uv=False,
  vertex_colors=False,
  glossy=0,
  reflection_shadows=0,
  translucent_shadows=False,
  tinted_shadows=False,
  alpha_cutout=False,
  shadow_samples=1,
  sun_disc=False,
  horizon_fade=False,
  switches=_FAST_SWITCHES,
  bound=_FAST_NOTEX_BOUND,
)
_FAST_COAT_NOTEX_FEATURES: Final = dataclasses.replace(
  _FAST_NOTEX_FEATURES,
  clearcoat=True,
  coat_layer=True,
  coat_normal=True,
  bound=_FAST_COAT_BOUND,
)
_FAST_TEX_FEATURES: Final = dataclasses.replace(
  _FAST_NOTEX_FEATURES,
  textures=True,
  anisotropy=1,
  base_color_map=True,
  normal_map=True,
  orm_map=True,
  emissive_map=True,
  scaled_normal_map=True,
  uv_maps=True,
  live_material_uv=True,
  world_uv=True,
  vertex_colors=True,
  horizon_fade=True,
  bound=_FAST_TEX_BOUND,
)


@wp.struct
class FastCoatMaterials:
  """Compact material carrier for the core 1-SPP inline fast-path OptiX module (embedded once as
  `FastOptixGeometry.cut` directly in `__constant__` `FastLaunchParams`)."""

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
  # OpenPBR clearcoat layer tables (subset of `LayeredMaterials`):
  material_layer: wp.array1d[LayerConstants]
  material_coat_color: wp.array2d[wp.vec3]
  material_coat_ior: wp.array2d[wp.float32]


# Concrete OptiX geometry carrying `FastCoatMaterials` once as `geo.cut` (zero duplicated tables,
# slim: omits unread `enabled_instance_ids`, -56 B).
FastOptixGeometry = optix_geometry_type(live_uv=True, carrier=FastCoatMaterials, slim=True)


def fast_geo_from(geo: WavefrontGeo, mats: LayeredMaterials) -> OptixFields:
  """`geo` as a `FastOptixGeometry`, with the tables of `mats` it needs as its `cut`."""
  cut = FastCoatMaterials()
  _common.copy_fields(cut, mats, _common.COMMON_MATS_FIELDS)
  fg = FastOptixGeometry()
  _common.copy_fields(fg, geo, _common.COMMON_GEO_FIELDS)
  fg.cut = cast(material.MaterialTables, cut)
  return fg


@wp.struct
class FastLaunchParams:
  """Direct `__constant__` launch parameters (`<= 5,500 B`, strictly below OptiX's `8,192 B` cliff).

  Embeds slim `FastOptixGeometry` (holding `FastCoatMaterials` once as `geo.cut`), `FastLights`,
  `InlineCameras`, `FastEnvironmentArrays`, `FastOutputArrays`, curve/custom-IS descriptors, and
  8x4 tile / Barrett indexing scalars directly in hardware broadcast `__constant__` memory.
  """

  geo: FastOptixGeometry
  lit: FastLights
  cams: InlineCameras
  env: FastEnvironmentArrays
  out: FastOutputArrays
  curve_instance: wp.array1d[int]
  prim_code: wp.array2d[int]
  shared_curve_instance: wp.array1d[int]
  shared_prim_code: wp.array2d[int]
  face_normal: wp.array1d[wp.uint32]
  offset: wp.int64
  nunit: int
  nray: int
  trace_flags: int
  # Single-camera / uniform multi-camera 8x4 warp-coherent tile dispatch & Barrett zero-idiv pairs.
  single_cam_w: int
  single_cam_h: int
  tiles_x: int
  tiles_per_world: int
  tile_ncam: int
  total_threads: int
  barrett_m_tiles: wp.uint32
  barrett_s_tiles: wp.uint32
  barrett_m_ncam: wp.uint32
  barrett_s_ncam: wp.uint32
  barrett_m_tx: wp.uint32
  barrett_s_tx: wp.uint32
  barrett_m_nray: wp.uint32
  barrett_s_nray: wp.uint32
  # 1-byte-per-32-thread-tile marker written by opaque-first Launch 1 when `FAST_ALPHA_BLEND` hits
  # `surf.alpha < 1.0`, consumed by Launch 2 (`FAST_ALPHA_TAIL`) so 99.9% opaque pixels stay 80-reg.
  alpha_tile_ptr: wp.uint64
  alpha_tile_len: int


@wp.struct
class FastPixel:
  """The pixel of a thread: where its outputs go, which its camera wants, and its camera ray."""

  worldid: int
  camid: int
  adr: int  # its place in the per-pixel outputs
  camera_adr: int  # its camera's first pixel there
  camera_pixels: int
  lens_exposure: float
  want_rgb: bool
  want_depth: bool
  want_seg: bool
  origin: wp.vec3
  direction: wp.vec3
  max_dist: float
  near: float  # along the ray
  far: float
  depth_scale: float  # depth of a point of the ray per distance
  spread: float  # the pixel's cone: its angle, and its width at the origin
  width: float
  head_dir: wp.vec3  # the camera's headlight shines so


def fast_params_size() -> int:
  """Byte size of `FastLaunchParams` (under OptiX's 8,192 B)."""
  return wp.types.type_size_in_bytes(FastLaunchParams)


def fast_raygen_name(*, textured: bool, coated: bool) -> str:
  """Selects the fixed core 1-SPP inline fast-path raygen entrypoint for `(textured, coated)`."""
  if textured:
    return FAST_PBR_COAT_TEX if coated else FAST_PBR_TEX
  return FAST_PBR_COAT_NOTEX if coated else FAST_PBR_NOTEX


def fast_max_registers(*, coated: bool, arch: int = 0) -> int:
  """Architecture-tuned register cap for the bound core 1-SPP inline fast-path OptiX module."""
  from raywarp.core.pipeline.platform.device import optix_fast_max_registers  # noqa: PLC0415

  return optix_fast_max_registers(arch, coated=coated)


def build_fast(program: str) -> wp.Module:  # noqa: C901, PLR0915  # every program of `FastLaunchParams`
  """The Warp module of `program`: one of `FAST_RAYGENS`, or `HIT_PROGRAMS`."""
  programs = ProgramModule(FastLaunchParams, program)
  geo_bound = _FAST_NOTEX_BOUND

  # Shared shading & traversal helpers (inlined cleanly into the 4 raygens with 0 non-OptiX calls).
  plane_hit = make_plane_hit(cutouts=False, bound=geo_bound)
  closest = make_closest_ray(cutouts=False, bound=geo_bound)
  pinhole_ray, pinhole_cone = primary.make_camera_rays(primary.PINHOLE, ray_dof=False)
  display_fn = make_display(graded=False)
  bg_fn = make_background(_FAST_NOTEX_FEATURES)
  coat_layers = material.layers_of(_FAST_COAT_NOTEX_FEATURES)
  shape_normal_notex = make_shape_normal(_FAST_NOTEX_FEATURES, has_mesh=True, has_primitive=True)
  shape_normal_tex = make_shape_normal(_FAST_TEX_FEATURES, has_mesh=True, has_primitive=True)
  apply_maps_tex = make_apply_maps(_FAST_TEX_FEATURES, has_mesh=True, has_primitive=True)
  lobes_uncoated = material.lobes_of(_FAST_NOTEX_FEATURES)
  lobes_coated = material.lobes_of(_FAST_COAT_NOTEX_FEATURES)
  bsdf_uncoated = lighting.make_bsdf_eval(_FAST_NOTEX_FEATURES)
  bsdf_coated = lighting.make_bsdf_eval(_FAST_COAT_NOTEX_FEATURES)

  @wp.func(inline=True)
  def _fast_planes_any(
    p: FastLaunchParams,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
  ) -> bool:
    for k in range(p.geo.plane_ids.shape[0]):
      gi = p.geo.plane_ids[k]
      d, _n = plane_hit(p.geo, p.trace_flags, worldid, gi, origin, direction, True, False)
      if d >= 0.0 and d < max_dist and casts_shadow(p.geo, gi):
        return True
    return False

  @wp.func(inline=True)
  def _fast_trace_any(
    p: FastLaunchParams,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
  ) -> bool:
    """Inline hard shadow occlusion query using hardware `RAY_FLAG_DISABLE_ANYHIT` whenever
    per-world shared visibility is inactive (bound-folded by OptiX LLVM)."""
    cull = (p.trace_flags & wp.static(THIN_CULL)) != 0
    base_mask = wp.where(cull, 255, 255 & ~wp.static(rt_trace.RAY_MASK_CULL))
    mask = wp.uint32(base_mask & ~wp.static(rt_trace.NO_SHADOW_BITS))

    if (p.trace_flags & wp.static(THIN_PLANES)) != 0:
      if _fast_planes_any(p, worldid, origin, direction, max_dist):
        return True

    has_shared = (p.trace_flags & wp.static(THIN_SHARED)) != 0
    has_world = (p.trace_flags & wp.static(THIN_WORLD)) != 0
    if rt_trace.above_shadow_ceiling(p.geo.rt_cell, worldid, origin, direction, has_world, has_shared):
      return False

    stage = wp.where(has_shared, 0, 1)
    end_stage = wp.where(has_world, 2, 1)
    while stage < end_stage:
      do_trace = bool(False)
      handle = wp.uint64(0)
      t_org = origin
      t_min = float(0.0)
      t_max = max_dist
      t_world = worldid
      if stage == 0:
        sspan = rt_trace.shared_shadow_clip(p.geo.rt_cell, origin, direction, max_dist)
        if sspan[0] <= sspan[1]:
          do_trace = True
          handle = p.geo.rt_shared
          t_min = sspan[0]
          t_max = sspan[1]
          t_world = worldid + wp.static(SHARED_RAY)
      else:
        span = rt_trace.clip_to_shadow_cell(p.geo.rt_cell, worldid, origin, direction, max_dist)
        if span[0] <= span[1]:
          scale = rt_trace.world_scale(p.geo.rt_cell, worldid)
          do_trace = True
          handle = p.geo.rt_handle
          t_org = rt_trace.to_cell(p.geo.rt_cell, worldid, origin + span[0] * direction)
          t_max = (span[1] - span[0]) * scale
      if do_trace:
        if (p.trace_flags & wp.static(THIN_SHARED_VISIBLE)) != 0 and stage == 0:
          if native.optix_trace_any_world(handle, t_org, direction, t_min, t_max, mask, t_world):
            return True
        else:
          if native.optix_trace_any(handle, t_org, direction, t_min, t_max, mask):
            return True
      stage += 1
    return False

  @wp.func(inline=True)
  def _fast_write_geometry(p: FastLaunchParams, px: FastPixel, hit: Hit):
    """Writes the depth and segmentation of `hit`, those the camera wants."""
    _common.write_geometry_core(
      p.out,
      p.trace_flags,
      px.worldid,
      px.adr,
      px.want_depth,
      px.want_seg,
      px.near,
      px.far,
      px.depth_scale,
      hit,
    )

  @wp.func(inline=True)
  def _fast_write_pixel(p: FastLaunchParams, px: FastPixel, light: wp.vec3, covered: float):
    """Writes the HDR and the displayed color of a pixel."""
    out = p.out
    env = p.env
    ep = env.params
    if out_on(out.bits, wp.static(OUT_HDR)):
      store_hdr(out, px.worldid, px.adr, light)
    if ep.skip_display != 1:
      exposure = inline_exposure(
        ep.skip_display,
        env.view_exposure,
        p.cams.lens.shape[0],
        px.worldid,
        px.camid,
        px.lens_exposure,
        exposure_at(env.exposure, px.worldid) * px.lens_exposure,
      )
      shown = display_fn(env, px.worldid, light * exposure)
      write_display(out, px.worldid, px.adr, px.camera_adr, px.camera_pixels, shown, display_coverage(out, covered, 1.0))
    elif out_on(out.bits, wp.static(OUT_ALPHA)):
      alpha = display_coverage(out, covered, 1.0)
      u32s(out, out.table.rgb)[px.worldid, px.adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)

  @wp.func(inline=True)
  def _fast_decode_pixel(p: FastLaunchParams, tid: int, has_color: bool) -> tuple[int, camera.Pixel]:
    """Maps 1D launch thread index to `(worldid, Pixel)` via 8x4 warp-coherent tiles (single cam
    or uniform-res multi-cam) or Barrett zero-`idiv` dispatch (heterogeneous multi-cam)."""
    pix = camera.Pixel()
    pix.camid = -1
    if (p.trace_flags & wp.static(THIN_SINGLE_CAM)) != 0:
      lane = tid & 31
      tile_global = tid >> 5
      uc = _fast_div(tile_global, p.barrett_m_tiles, p.barrett_s_tiles)
      tile_local = tile_global - uc * p.tiles_per_world
      unit = uc
      camid = int(0)
      if (p.trace_flags & wp.static(FAST_UNIFORM_MULTICAM)) != 0:
        unit = _fast_div(uc, p.barrett_m_ncam, p.barrett_s_ncam)
        camid = uc - unit * p.tile_ncam
      ty = _fast_div(tile_local, p.barrett_m_tx, p.barrett_s_tx)
      tx = tile_local - ty * p.tiles_x
      px = (tx << 3) + (lane & 7)
      py = (ty << 2) + (lane >> 3)
      if px >= p.single_cam_w or py >= p.single_cam_h:
        return -1, pix
      worldid = camera.launch_world(p.cams, unit)
      if worldid < 0:
        return -1, pix
      pix = camera.pixel_at(p.cams, p.out, has_color, worldid, camid, px, py)
      if not pix.want_rgb and not pix.want_depth and not pix.want_seg:
        pix.camid = -1
      return worldid, pix
    unit = _fast_div(tid, p.barrett_m_nray, p.barrett_s_nray)
    rayid = tid - unit * p.nray
    worldid = camera.launch_world(p.cams, unit)
    if worldid < 0:
      return -1, pix
    pix = camera.setup_pixel(p.cams, p.out, has_color, worldid, rayid)
    return worldid, pix

  @wp.func(inline=True)
  def _fast_start_pixel(p: FastLaunchParams, tid: int) -> FastPixel:
    """Thread `tid`'s pixel and camera ray (`worldid` -1: none)."""
    px = FastPixel()
    has_color = out_on(p.out.bits, wp.static(OUT_ANY_COLOR))
    worldid, pix = _fast_decode_pixel(p, tid, has_color)
    px.worldid = worldid
    if worldid < 0 or pix.camid == -1:
      px.worldid = -1
      return px
    px.camid = pix.camid
    px.adr = camera.buffer_index(pix)
    px.camera_adr = pix.lens.adr
    px.camera_pixels = pix.width * pix.height
    px.lens_exposure = pix.lens.exposure
    px.want_rgb = has_color and pix.want_rgb
    px.want_depth = pix.want_depth and out_on(p.out.bits, wp.static(OUT_DEPTH))
    px.want_seg = pix.want_seg and out_on(p.out.bits, wp.static(OUT_SEG))

    origin, direction, max_dist, depth_axis = pinhole_ray(p.cams, pix, 1, 0, 0)
    px.origin = origin
    px.direction = direction
    px.max_dist = max_dist
    px.depth_scale = 1.0
    if px.want_depth:
      px.near = camera.near_ray_dist(depth_axis, pix.lens.znear)
      px.far = pix.lens.zfar
      px.depth_scale = -depth_axis[2]
    if px.want_rgb:
      spread, width = pinhole_cone(p.cams, pix)
      px.spread = spread
      px.width = width
      if (p.geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0 and (p.lit.bits & wp.static(toggles.CLASS_HEADLIGHT)) != 0:
        px.head_dir = camera.headlight_dir(pix)
    return px

  def _make_fast_eval_surface(*, textured: bool, coated: bool):  # noqa: PLR0915 (inline surface factory)
    shape_normal_fn = shape_normal_tex if textured else shape_normal_notex

    @wp.func(inline=True)
    @concrete(geo=FastOptixGeometry, mats=FastCoatMaterials)
    def _fast_eval_surface(  # noqa: PLR0915 (bound-folded surface evaluation)
      geo: OptixFields,
      mats: LayeredMaterials,
      trace_flags: int,
      worldid: int,
      hit: Hit,
      point: wp.vec3,
      direction: wp.vec3,
      footprint: float,
    ) -> tuple[Surface, wp.vec3]:
      """Lean opaque PBR surface evaluation directly from `__constant__` `geo` / `geo.cut`."""
      gi = hit.instance_id
      if (trace_flags & wp.static(FAST_FLEX)) != 0 and gi == wp.static(FLEX_HIT):
        fsurf = Surface()
        fsurf.bits = mats.bits
        fsurf.bits2 = geo.bits2
        fsurf.instance_id = -1
        fsurf.occlusion = 1.0
        fsurf.emissive = wp.vec3(0.0)
        fsurf.f90 = wp.vec3(1.0)
        part = geo.flex_part[hit.mesh_id]
        frgba = part.rgba
        fsurf.base_color = wp.vec3(frgba[0], frgba[1], frgba[2])
        fsurf.alpha = frgba[3]
        fsurf.metallic = wp.static(_NO_METALLIC)
        fsurf.perceptual_roughness = wp.static(_NO_ROUGHNESS)
        fsurf.reflectance = wp.static(_NO_REFLECTANCE)
        fn = hit.normal
        if wp.dot(fn, direction) > 0.0:
          fn = -fn
        fshading, flift = flex_lib.flex_smooth_normal(geo, hit, fn)
        fshading = face_viewer(fshading, -direction)
        fray_eps = ray_offset(point, offset_floor(geo, -1))
        fsurf.origin = point + flift + fn * fray_eps
        fsurf.outward = fn
        fsurf.ambient_normal = material.ambient_normal(fn, fshading)
        if wp.static(coated):
          fsurf.coat_normal = fshading
          fsurf.coat_nov = wp.max(wp.dot(fshading, -direction), 1.0e-4)
        return fsurf, fshading
      surf, mat_id, emission = evaluate.instance_surface(geo, mats, worldid, gi)
      coat_active = False
      if wp.static(coated):
        if (surf.bits & wp.static(toggles.CLASS_COAT)) != 0:
          coat_active = True
          coat_bits = batched(mats.instance_shading, worldid, gi)
          surf.clearcoat = wp.float32((coat_bits >> wp.static(COAT_WEIGHT_SHIFT)) & 255) * wp.static(1.0 / 255.0)
          surf.clearcoat_roughness = wp.float32((coat_bits >> wp.static(COAT_ROUGHNESS_SHIFT)) & 255) * wp.static(1.0 / 255.0)
        if (surf.bits & wp.static(toggles.CLASS_LAYERS)) != 0 and mat_id >= 0:
          constants = mats.material_layer[mat_id]
          surf.coat_openpbr = (constants.flags & wp.static(_COAT_OPENPBR)) != 0
          surf.coat_darkening = constants.coat_darkening
          coat_row = _fast_coat_row(mats.material_coat_color.shape[1], mat_id)
          surf.coat_color = batched(mats.material_coat_color, worldid, coat_row)
          surf.coat_ior = batched(mats.material_coat_ior, worldid, _fast_coat_row(mats.material_coat_ior.shape[1], mat_id))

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

      cone = texture.surface_cone(footprint, local_normal, local_dir)
      unmapped = shading
      if wp.static(textured):
        any_map = wp.static(toggles.CLASS_BASE_MAP | toggles.CLASS_MAPS)
        if (surf.bits & any_map) != 0 and mat_id >= 0:
          local = gmat_t @ (point - gpos)
          surf, shading, emission = apply_maps_tex(
            geo,
            mats,
            worldid,
            hit,
            gtype,
            is_mesh,
            mat_id,
            point,
            gmat_t,
            scale,
            local,
            local_dir,
            local_normal,
            cone,
            footprint,
            side,
            shading,
            surf,
            emission,
          )

      shading = face_viewer(shading, -local_dir)
      normal = wp.normalize(gmat @ shading)
      if emission > 0.0:
        surf.emissive = material.scalar_emission(mats, worldid, mat_id, surf.base_color, emission)
      surf = evaluate._specular_aa(surf, cone * curvature, coat_active)
      surf.emissive = evaluate.front_emission(geo, gi, side, surf.emissive)
      surf.outward = wp.normalize(gmat @ local_normal)
      ray_eps = ray_offset(point, offset_floor(geo, gi))
      surf.origin = point + gmat @ lift + surf.outward * ray_eps
      geom_n = wp.normalize(gmat @ face_viewer(unmapped, -local_dir))
      surf.ambient_normal = material.ambient_normal(geom_n, normal)
      if wp.static(coated):
        coat_n = normal
        if (surf.bits & wp.static(toggles.CLASS_LAYERS)) != 0 and mat_id >= 0:
          if (mats.material_layer[mat_id].flags & wp.static(_COAT_BASE_NORMAL)) == 0:
            coat_n = geom_n
        surf.coat_normal = coat_n
        surf.coat_nov = wp.max(wp.dot(coat_n, -direction), 1.0e-4)
      return surf, normal

    return _fast_eval_surface

  def _make_fast_indirect(*, coated: bool):
    @wp.func(inline=True)
    def _fast_indirect(
      env: FastEnvironmentArrays,
      worldid: int,
      lobes: Lobes,
      surf: Surface,
      point: wp.vec3,
      normal: wp.vec3,
      view: wp.vec3,
      nov: float,
      spread: float,
    ) -> wp.vec3:
      """Lean indirect lighting: Ambient Cube GI + IBL + fill + MBAO + optional coat lobe."""
      ao_micro = surf.occlusion
      mbao = (env.params.lighting_flags & wp.static(kernel_structs.FLAG_MULTI_BOUNCE_AO)) != 0 and ao_micro < 0.9999
      ao_in = wp.where(mbao, 1.0, ao_micro)
      fill, irradiance, probes, _sky_seen, q_gi = _common.diffuse_ambient(
        env, env.params.rt.flags, worldid, point, surf.ambient_normal, surf.outward, ao_in, False
      )
      if mbao:
        irradiance = wp.cw_mul(irradiance, ambient.multi_bounce_ao(ao_micro, lobes.diffuse_color))
      rt = env.params.rt
      gi_active = (env.bits & wp.static(toggles.SETTING_GI)) != 0 and (rt.flags & wp.static(toggles.GI)) != 0
      ao_macro = float(1.0)
      gi_bounce = wp.vec3(probes[0], probes[1], probes[2])
      if gi_active:
        ao_macro = ambient.macro_specular_ao_tex(env, q_gi, normal, view)
        if (env.bits & wp.static(toggles.SETTING_ENV_LIT)) != 0 and (rt.flags & wp.static(toggles.ENV_LIT)) != 0:
          gi_bounce = ambient.gi_bounce_radiance(env, worldid, normal, probes)
      specular, _open = _common.lobe_ambient(
        env,
        worldid,
        normal,
        view,
        nov,
        lobes.alpha,
        lobes.perceptual_roughness,
        fill,
        probes,
        gi_bounce,
        ao_micro,
        ao_macro,
        spread,
      )
      if (lobes.bits & wp.static(toggles.SCENE_HORIZON_FADE)) != 0:
        specular = specular * ambient.horizon_fade(view, normal, surf.outward)
      base = ambient.base_ambient(lobes, irradiance, specular)
      if wp.static(coated):
        if (lobes.bits & wp.static(toggles.CLASS_COAT | toggles.CLASS_LAYERS)) != 0:
          coat = wp.vec3(0.0)
          if (lobes.bits & wp.static(toggles.CLASS_COAT)) != 0 and lobes.coat > 0.0:
            cn = lobes.coat_normal if (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0 else normal
            c_gi_bounce = gi_bounce
            if (
              gi_active
              and (env.bits & wp.static(toggles.SETTING_ENV_LIT)) != 0
              and (rt.flags & wp.static(toggles.ENV_LIT)) != 0
            ):
              c_gi_bounce = ambient.gi_bounce_radiance(env, worldid, cn, probes)
            c_light, _open = _common.lobe_ambient(
              env,
              worldid,
              cn,
              view,
              lobes.coat_nov,
              lobes.coat_alpha,
              lobes.coat_roughness,
              fill,
              probes,
              c_gi_bounce,
              ao_micro,
              ao_macro,
              spread,
            )
            if (lobes.bits & wp.static(toggles.SCENE_HORIZON_FADE)) != 0:
              c_light = c_light * ambient.horizon_fade(view, cn, surf.outward)
            coat = c_light * lobes.coat_albedo
          return coat_layers(lobes, base, coat, lobes.coat_nov, wp.vec3(0.0))
      return base

    return _fast_indirect

  def _make_fast_direct_budgeted(*, coated: bool):  # noqa: C901, PLR0915 (scalar top-4 budget)
    bsdf_b = bsdf_coated if coated else bsdf_uncoated

    @wp.func(inline=True)
    def _fast_direct_budgeted(  # noqa: C901, PLR0915 (scalar-register top-4 shadow budget, 0 B .local)
      p: FastLaunchParams,
      worldid: int,
      lobes: Lobes,
      point: wp.vec3,
      normal: wp.vec3,
      sh_origin: wp.vec3,
      view: wp.vec3,
      nov: float,
    ) -> wp.vec3:
      """Scalar-register top-K (`<= 4`, `0 B .local`) shadow-budgeted direct lighting
      (`shadow_budget.ratio_estimate` + C0 margin blend)."""
      k_bud = wp.min(p.geo.rt.budget, wp.static(FAST_SHADOW_BUDGET_MAX))
      b_i0 = int(-1)
      b_i1 = int(-1)
      b_i2 = int(-1)
      b_i3 = int(-1)
      b_y0 = float(0.0)
      b_y1 = wp.where(1 >= k_bud, 3.4e38, 0.0)
      b_y2 = wp.where(2 >= k_bud, 3.4e38, 0.0)
      b_y3 = wp.where(3 >= k_bud, 3.4e38, 0.0)
      b_c0 = wp.vec3(0.0)
      b_c1 = wp.vec3(0.0)
      b_c2 = wp.vec3(0.0)
      b_c3 = wp.vec3(0.0)
      weakest = int(0)
      weak_y = float(0.0)
      next_li = int(-1)
      next_y = float(0.0)
      next_c = wp.vec3(0.0)
      total = wp.vec3(0.0)
      casters = wp.vec3(0.0)

      spotted = (p.lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
      for j in range(p.lit.nlight):
        light = punctual.fetch(p.lit, worldid, j)
        if not light.active:
          continue
        cast_sh = light.cast_shadow
        l_dir, l_dist, l_scale = punctual.eval_light(light, spotted, point, p.lit.falloff_floor)
        widen = light_evaluators.source_widening(light, l_dist)
        nol = wp.dot(normal, l_dir)
        if nol <= 0.0 or wp.length_sq(l_scale) <= 0.0:
          continue
        c = bsdf_b(lobes, normal, view, nov, l_dir, nol, l_scale, widen)
        if wp.length_sq(c) <= 0.0:
          continue
        total = total + c
        if cast_sh:
          casters = casters + c
          y = grading_color.luminance(c)
          if y > weak_y:
            ev_li = b_i0
            ev_c = b_c0
            if weakest == 0:
              ev_li, ev_c = b_i0, b_c0
              b_y0, b_i0, b_c0 = y, j, c
            elif weakest == 1:
              ev_li, ev_c = b_i1, b_c1
              b_y1, b_i1, b_c1 = y, j, c
            elif weakest == 2:
              ev_li, ev_c = b_i2, b_c2
              b_y2, b_i2, b_c2 = y, j, c
            else:
              ev_li, ev_c = b_i3, b_c3
              b_y3, b_i3, b_c3 = y, j, c
            if ev_li >= 0:
              next_li, next_y, next_c = shadow_budget.keep_untraced(ev_li, weak_y, ev_c, next_li, next_y, next_c)
            weakest, weak_y = 0, b_y0
            if b_y1 < weak_y:
              weakest, weak_y = 1, b_y1
            if b_y2 < weak_y:
              weakest, weak_y = 2, b_y2
            if b_y3 < weak_y:
              weakest, weak_y = 3, b_y3
          else:
            next_li, next_y, next_c = shadow_budget.keep_untraced(j, y, c, next_li, next_y, next_c)

      traced = wp.vec3(0.0)
      lit_traced = wp.vec3(0.0)
      lit_next = wp.vec3(0.0)
      for bk in range(5):
        bi = b_i0
        bc = b_c0
        if bk == 1:
          bi, bc = b_i1, b_c1
        elif bk == 2:
          bi, bc = b_i2, b_c2
        elif bk == 3:
          bi, bc = b_i3, b_c3
        elif bk == 4:
          bi, bc = next_li, next_c
        if bi < 0:
          continue
        if bk < 4:
          traced = traced + bc
        bl = punctual.fetch(p.lit, worldid, bi)
        sh_dir = -bl.dir
        max_d = wp.static(UNBOUNDED_SHADOW_DIST)
        if bl.type != wp.static(punctual.LIGHT_DIRECTIONAL):
          to_t = area_lights.punctual_ray(bl, sh_origin, wp.vec3(0.0))
          d = wp.length(to_t)
          if d > 1.0e-6:
            sh_dir = to_t / wp.max(d, 1.0e-12)
            max_d = d * wp.static(area_lights.SHADOW_END)
          else:
            max_d = 0.0
        if max_d <= 0.0 or not _fast_trace_any(p, worldid, sh_origin, sh_dir, max_d):
          if bk < 4:
            lit_traced = lit_traced + bc
          else:
            lit_next = bc

      shaded = shadow_budget.ratio_estimate(total, casters, traced, lit_traced)
      if next_li >= 0 and next_y > 0.0:
        margin = wp.clamp((weak_y - next_y) / wp.max(weak_y, 1.0e-30), 0.0, 1.0)
        shaded_more = shadow_budget.ratio_estimate(total, casters, traced + next_c, lit_traced + lit_next)
        shaded = shaded_more + (shaded - shaded_more) * margin
      return shaded

    return _fast_direct_budgeted

  def _make_fast_direct(*, coated: bool):
    bsdf_fn = bsdf_coated if coated else bsdf_uncoated
    direct_budget_fn = _make_fast_direct_budgeted(coated=coated)

    @wp.func(inline=True)
    def _fast_direct(
      p: FastLaunchParams,
      px: FastPixel,
      lobes: Lobes,
      point: wp.vec3,
      normal: wp.vec3,
      sh_origin: wp.vec3,
      view: wp.vec3,
      nov: float,
      world_exp: float,
      light_so_far: wp.vec3,
    ) -> wp.vec3:
      """`light_so_far` plus the light of the headlight and of the scene's lights."""
      rad = light_so_far
      rt_flags = p.geo.rt.flags
      ep = p.env.params
      if (rt_flags & wp.static(toggles.HEADLIGHT)) != 0 and (p.lit.bits & wp.static(toggles.CLASS_HEADLIGHT)) != 0:
        head = ep.headlight_color * (ep.headlight_intensity / world_exp)
        if wp.length_sq(head) > 0.0:
          h_dir = -px.head_dir
          h_nol = wp.dot(normal, h_dir)
          if h_nol > 0.0:
            rad = rad + bsdf_fn(lobes, normal, view, nov, h_dir, h_nol, head, 0.0)

      shadowed = (rt_flags & wp.static(toggles.SHADOWS)) != 0 and (p.geo.bits2 & wp.static(toggles.SHADOWS)) != 0
      if shadowed and p.geo.rt.budget > 0:
        return rad + direct_budget_fn(p, px.worldid, lobes, point, normal, sh_origin, view, nov)
      for j in range(p.lit.nlight):
        light = punctual.fetch(p.lit, px.worldid, j)
        if not light.active:
          continue
        # `light` is large: what the shadow ray needs of it is computed before the BSDF, so that it
        # does not stay live across them.
        cast_sh = light.cast_shadow
        is_dir = light.type == wp.static(punctual.LIGHT_DIRECTIONAL)
        to_light = area_lights.punctual_ray(light, sh_origin, wp.vec3(0.0))
        l_dir, l_dist, l_scale = punctual.eval_light(
          light, (p.lit.bits & wp.static(toggles.SCENE_SPOT)) != 0, point, p.lit.falloff_floor
        )
        widen = light_evaluators.source_widening(light, l_dist)
        nol = wp.dot(normal, l_dir)
        if nol > 0.0 and wp.length_sq(l_scale) > 0.0:
          c = bsdf_fn(lobes, normal, view, nov, l_dir, nol, l_scale, widen)
          if shadowed and cast_sh and wp.length_sq(c) > 0.0:
            sh_dir = l_dir
            max_d = wp.static(UNBOUNDED_SHADOW_DIST)
            if not is_dir:
              d = wp.length(to_light)
              if d > 1.0e-6:
                sh_dir = to_light / wp.max(d, 1.0e-12)
                max_d = d * wp.static(area_lights.SHADOW_END)
              else:
                max_d = 0.0
            if max_d <= 0.0 or not _fast_trace_any(p, px.worldid, sh_origin, sh_dir, max_d):
              rad = rad + c
          else:
            rad = rad + c
      return rad

    return _fast_direct

  # --- The ray generation programs ---
  def _define_fast_raygen(name: str, *, textured: bool, coated: bool) -> None:
    lobes_fn = lobes_coated if coated else lobes_uncoated
    eval_surface_fn = _make_fast_eval_surface(textured=textured, coated=coated)
    indirect_fn = _make_fast_indirect(coated=coated)
    direct_fn = _make_fast_direct(coated=coated)

    @programs.program(name)
    def raygen_fast(p: FastLaunchParams):
      """One pixel: a camera ray, and hard shadow rays from what it hits. Without a color output
      the bound launch parameters leave only the camera ray."""
      tid = int(p.offset + wp.int64(native.optix_launch_index()))
      if tid >= p.total_threads:
        return
      px = _fast_start_pixel(p, tid)
      if px.worldid < 0:
        return
      worldid = px.worldid
      direction = px.direction
      hit = closest(p.geo, p.trace_flags, worldid, px.origin, direction, px.max_dist, True, 255)

      alpha_on = (p.trace_flags & wp.static(FAST_ALPHA_BLEND)) != 0
      if not alpha_on:
        _fast_write_geometry(p, px, hit)
        if not px.want_rgb:
          return

      if hit.instance_id == -1:
        if alpha_on:
          _fast_write_geometry(p, px, hit)
        if px.want_rgb:
          _fast_write_pixel(p, px, bg_fn(p.env, p.env.params, worldid, direction, px.spread, True), 0.0)
        return

      point = px.origin + direction * hit.dist
      surf, normal = eval_surface_fn(
        p.geo,
        p.geo.cut,  # pyrefly: ignore[bad-argument-type]
        p.trace_flags,
        worldid,
        hit,
        point,
        direction,
        px.width + px.spread * hit.dist,
      )
      if alpha_on:
        if surf.alpha < 1.0:
          wp.array(ptr=p.alpha_tile_ptr, dtype=wp.uint8, shape=(p.alpha_tile_len,))[tid >> 5] = wp.uint8(1)
          return
        _fast_write_geometry(p, px, hit)
        if not px.want_rgb:
          return

      ep = p.env.params
      world_exp = exposure_at(p.env.exposure, worldid)
      if (p.geo.rt.flags & wp.static(toggles.UNLIT)) != 0:
        unlit = surf.base_color / world_exp + emission_radiance(surf.emissive, world_exp, ep.relative_emission)
        _fast_write_pixel(p, px, unlit, 1.0)
        return

      view = -direction
      nov = wp.max(wp.dot(normal, view), 1.0e-4)
      lobes = lobes_fn(p.env.dfg_lut, surf, nov)
      emitted = emission_radiance(surf.emissive, world_exp, ep.relative_emission)
      if wp.static(coated):
        emitted = surface.coat_emission(lobes, emitted)
      around = indirect_fn(p.env, worldid, lobes, surf, point, normal, view, nov, px.spread)
      store_ambient(p.out, worldid, px.adr, around)  # before any shadow ray: not kept across them
      rad = direct_fn(p, px, lobes, point, normal, surf.origin, view, nov, world_exp, emitted + around)
      _fast_write_pixel(p, px, rad, 1.0)

  def _define_fast_alpha_tail() -> None:  # noqa: C901, PLR0915
    """The pixels of see-through surfaces: a second launch over the tiles that the first marked
    (`alpha_tile_ptr`), so that the opaque ones do not pay for the walk through layers."""
    eval_surface_fn = _make_fast_eval_surface(textured=True, coated=True)
    indirect_fn = _make_fast_indirect(coated=True)
    direct_fn = _make_fast_direct(coated=True)

    @programs.program(FAST_ALPHA_TAIL)
    def raygen_fast_alpha_tail(p: FastLaunchParams):  # noqa: C901, PLR0915
      tid = int(p.offset + wp.int64(native.optix_launch_index()))
      if tid >= p.total_threads:
        return
      if wp.array(ptr=p.alpha_tile_ptr, dtype=wp.uint8, shape=(p.alpha_tile_len,))[tid >> 5] == wp.uint8(0):
        return
      px = _fast_start_pixel(p, tid)
      if px.worldid < 0:
        return
      worldid = px.worldid
      direction = px.direction
      ep = p.env.params
      rt_flags = p.geo.rt.flags
      cull_on = (rt_flags & wp.static(toggles.BACKFACE_CULLING)) != 0 and (
        p.geo.bits2 & wp.static(toggles.BACKFACE_CULLING)
      ) != 0

      cur_origin = px.origin
      rem_dist = px.max_dist
      travelled = float(0.0)
      acc_rad = wp.vec3(0.0)
      throughput = float(1.0)
      covered = float(0.0)
      aov_written = bool(False)
      need_bg = bool(px.want_rgb)  # pyrefly: ignore[unnecessary-type-conversion] (a copy: until the ray ends on a surface)
      nlayer = int(1)

      # As in the rich programs, the first `max_layers` - 1 surfaces and the one the ray ends on are
      # lit.
      for face in range(wp.static(layer.MAX_FACES)):
        hit = closest(p.geo, p.trace_flags, worldid, cur_origin, direction, rem_dist, True, 255)
        if hit.instance_id == -1:
          break

        point = cur_origin + direction * hit.dist
        hit_dist_total = travelled + hit.dist
        surf, normal = eval_surface_fn(
          p.geo,
          p.geo.cut,  # pyrefly: ignore[bad-argument-type]
          p.trace_flags,
          worldid,
          hit,
          point,
          direction,
          px.width + px.spread * hit_dist_total,
        )

        a = surf.alpha
        if a < 1.0 and hit.instance_id >= 0 and cull_on:
          if (p.geo.instance_twosided[hit.instance_id] & wp.static(CLOSED_PANE)) != 0:
            ac = wp.clamp(a, 0.0, 1.0)
            a = ac * (2.0 - ac)
        opacity = wp.clamp(a, 0.0, 1.0)

        invisible_blend = opacity <= wp.static(AOV_TRANSPARENT_EPS)
        first = not aov_written and not invisible_blend
        if first:
          seen = hit
          seen.dist = hit_dist_total
          _fast_write_geometry(p, px, seen)
          aov_written = True
          covered = 1.0
          if not px.want_rgb:
            return
          store_ambient(p.out, worldid, px.adr, wp.vec3(0.0))  # until the surface is lit

        layer_w = throughput * opacity
        next_t = throughput * (1.0 - opacity)
        stop_after = next_t < 1.0e-3
        if not stop_after:
          offset_sign = wp.where(wp.dot(direction, hit.normal) >= 0.0, 1.0, -1.0)
          cur_origin = point + hit.normal * (offset_sign * ray_offset(point, offset_floor(p.geo, hit.instance_id)))
          travelled = hit_dist_total
          rem_dist = wp.max(px.max_dist - travelled, 0.0)
          throughput = next_t

        lit = face == 0 or stop_after or nlayer < ep.max_layers - 1
        if px.want_rgb and layer_w > 0.0 and lit:
          if face > 0:
            nlayer = nlayer + 1
          world_exp = exposure_at(p.env.exposure, worldid)
          if (rt_flags & wp.static(toggles.UNLIT)) != 0:
            l_rad = surf.base_color / world_exp + emission_radiance(surf.emissive, world_exp, ep.relative_emission)
            acc_rad = acc_rad + l_rad * layer_w
          else:
            view = -direction
            nov = wp.max(wp.dot(normal, view), 1.0e-4)
            lobes = lobes_coated(p.env.dfg_lut, surf, nov)
            emitted = surface.coat_emission(lobes, emission_radiance(surf.emissive, world_exp, ep.relative_emission))
            around = indirect_fn(p.env, worldid, lobes, surf, point, normal, view, nov, px.spread)
            if first:
              store_ambient(p.out, worldid, px.adr, around * layer_w)
            l_rad = direct_fn(p, px, lobes, point, normal, surf.origin, view, nov, world_exp, emitted + around)
            acc_rad = acc_rad + l_rad * layer_w

        if stop_after:
          need_bg = False
          break

      if not aov_written:
        _fast_write_geometry(p, px, no_hit(0.0))
        if not px.want_rgb:
          return

      if need_bg:
        acc_rad = acc_rad + bg_fn(p.env, ep, worldid, direction, px.spread, True) * throughput

      _fast_write_pixel(p, px, acc_rad, covered)

  _define_fast_raygen(FAST_PBR_NOTEX, textured=False, coated=False)
  _define_fast_raygen(FAST_PBR_COAT_NOTEX, textured=False, coated=True)
  _define_fast_raygen(FAST_PBR_TEX, textured=True, coated=False)
  _define_fast_raygen(FAST_PBR_COAT_TEX, textured=True, coated=True)
  _define_fast_alpha_tail()

  hits.define_hit_programs(programs, hits.PARAM_TABLES, bound=geo_bound, cutouts=False)
  return programs.module


@final
@dataclasses.dataclass(frozen=True, slots=True)
class FastPrograms:
  """The `ProgramSource` of `build_fast`'s modules."""

  program: str

  def define(self) -> wp.Module:
    """The Warp module of `program`."""
    return build_fast(self.program)
