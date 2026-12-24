"""What the ray batches share (the bake of the indirect light, the light grid, the ray queries): the
batches' structs, the packed hits (`VisBuffer`), the flags of a launch, and the shadow rays of a
light."""

from __future__ import annotations

import dataclasses
import functools
from typing import Final, cast

import warp as wp

from raywarp._base.types import MEDIUM_IOR, ROW_MEDIUM, ShapeType
from raywarp.core.kernels import first_hit, layer, lighting
from raywarp.core.kernels.abi import structs, toggles
from raywarp.core.kernels.abi.features import LIGHT_FORM_GENERAL, PLANES_SOME, RUNTIME_LIGHTS, Features
from raywarp.core.kernels.abi.output_layout import (
  OUT_EMISSION,
  OUT_SPLIT,
)
from raywarp.core.kernels.abi.rays import (
  FLEX_HIT,
  UNBOUNDED_SHADOW_DIST,
  GeometryFields,
  Hit,
  OptixFields,
  instance_pose,
  no_hit,
  optix_geometry_type,
)
from raywarp.core.kernels.abi.tables import batched, in_table
from raywarp.core.kernels.generic import device_generic
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import evaluators as light_evaluators
from raywarp.core.shade.lights import punctual, sources
from raywarp.core.shade.lights.punctual import Light, Lights
from raywarp.core.shade.materials import brdf, shape_normal, texture
from raywarp.core.shade.materials.material import MaterialTables
from raywarp.core.shade.materials.octahedral import pack_unit, unpack_unit
from raywarp.core.trace.optix.device import trace as rt_trace

# Shared Warp module options for every Wavefront module (`fast_math=True`, `max_unroll=MAX_UNROLL`).
WF_MODULE_OPTIONS: Final[structs.ModuleOptions] = {
  "enable_backward": False,
  "default_grid_stride": False,
  "fast_math": True,
  "max_unroll": structs.MAX_UNROLL,
}


def wf_kernel_options(*, max_registers: int | None = 96) -> structs.KernelOptions:
  """Standard `@wp.kernel` options for independent Wavefront CUDA modules:
  `fast_math=True`, `max_unroll=MAX_UNROLL`, `enable_backward=False`, `grid_stride=False`, and an
  optional `cuda_max_registers` cap (`None` omits the cap to avoid local-memory stack spills;
  capped kernels enable CUDA SMEM spilling so excess spills use on-chip SMEM when available)."""
  opts: structs.KernelOptions = {
    "module": "unique",
    "enable_backward": False,
    "grid_stride": False,
    "module_options": dict(WF_MODULE_OPTIONS),
  }
  if max_registers is not None:
    opts["cuda_max_registers"] = max_registers
    opts["enable_cuda_smem_spilling"] = True
  return opts


wp.set_module_options(dict(WF_MODULE_OPTIONS))

# Flags in the upper 8 bits of `ShadowBatch.meta[i][0]` (the lower 24: the world).
WORLD_MASK: Final = 0x00FFFFFF
FLAG_SHIFT: Final = 24
SH_FLAG_DIRECT: Final = 1 << 0  # the light is also added to `accum_direct`
SH_FLAG_SHADOW_AOV: Final = 1 << 3  # the light is only added to `shadow_aov`
SH_FLAG_TRANSLUCENT: Final = 1 << 4  # trace translucent shadow casters (`trace_shadow`)
SH_FLAG_TINTED: Final = 1 << 5  # preserve RGB shadow transmittance (else grayscale channel 0)

# Flag in the upper 8 bits of `ClosestBatch.meta`.
CL_FLAG_UNCULLED: Final = 1 << 0
AOV_TRANSPARENT_EPS: Final = 1.0e-3

# Runtime trace flags for `ThinLaunchParams.trace_flags`.
THIN_WORLD: Final = 1 << 0
THIN_SHARED: Final = 1 << 1
THIN_PLANES: Final = 1 << 2
THIN_MESH: Final = 1 << 3
THIN_BOX: Final = 1 << 4
THIN_CULL: Final = 1 << 5
THIN_TWO_SIDED: Final = 1 << 6
THIN_ALPHA_CUTOUT: Final = 1 << 8
THIN_SHARED_VISIBLE: Final = 1 << 9
THIN_WORLD_UV: Final = 1 << 10
THIN_CENTRED_FIRST: Final = 1 << 11
THIN_TRANSLUCENT_SHADOWS: Final = 1 << 12
THIN_TINTED_SHADOWS: Final = 1 << 13
THIN_LEAVE_GLASS: Final = 1 << 14
THIN_BAKE_MASK: Final = 1 << 15
THIN_SINGLE_CAM: Final = 1 << 17
THIN_REFLECT: Final = 1 << 19

# Camera models of the pixel programs.
CAM_PINHOLE: Final = 0
CAM_DISTORTION: Final = 1


# Maximum top-K shadow budget slots supported at runtime (8 halves local register footprint vs 16).
_BUDGET_CAP: Final = 8


def shading_outputs(f: Features) -> int:
  """The outputs (`OUT_*` bits) whose pixel-centre value only full shading gives: direct /
  indirect and coated emission (`first_hit.split_lighting`); 0 in a build without the split."""
  if not first_hit.split_lighting(f):
    return 0
  return OUT_SPLIT | (OUT_EMISSION if f.coat_layer else 0)


# The Features of the structs that every frame shares (`dispatch.build_wavefront_structs`).
WAVEFRONT_FEATURES: Final = Features(
  shape_types=tuple(int(t) for t in ShapeType),
  traversal="optix",
  backface_culling=True,
  spp=1,
  any_rgb=True,
  unlit=False,
  fog=True,
  nlight=RUNTIME_LIGHTS,
  has_spot=True,
  ies=True,
  light_linking=True,
  shadows=True,
  shadow_samples=2,
  budget=_BUDGET_CAP,
  culling=True,
  light_cap=_BUDGET_CAP,
  hit_light_cap=_BUDGET_CAP,
  light_forms=LIGHT_FORM_GENERAL,
  area_lights=True,
  headlight=True,
  env_lit=True,
  env_background=True,
  textures=True,
  anisotropy=16,
  base_color_map=True,
  normal_map=True,
  orm_map=True,
  emissive_map=True,
  opacity_map=True,
  diffuse_roughness_map=True,
  scaled_normal_map=True,
  specular_aa=True,
  vertex_normals=True,
  transparency=True,
  mesh_frames=False,
  uv_maps=True,
  live_material_uv=True,
  world_uv=True,
  motion=False,
  gi=True,
  glossy=1,
  reflection_shadows=1,
  translucent_shadows=True,
  tinted_shadows=True,
  sun_disc=True,
  diffuse_roughness=True,
  clearcoat=True,
  alpha_cutout=True,
  two_sided=True,
  specular_weight=True,
  light_panels=True,
  visible_lights=True,
  vertex_colors=True,
  unlit_emission=True,
  flex_materials=True,
  shared=True,
  world_tree=True,
  compact_poses=True,
  visibility=True,
  planes=PLANES_SOME,
  transmissive=True,
  refraction=True,
  glass_shapes=True,
  specular_anisotropy=True,
  fuzz=True,
  coat_layer=True,
  coat_normal=True,
  coat_normal_map=True,
  layered_maps=True,
  horizon_fade=True,
  run_sampling=True,
  run_counts=True,
  switches=toggles.ALL,
  bound=toggles.BOUND_ALL,
  word=0,
  out_word=0,
  scene_free=True,
)

# Lean static subset for standard opaque PBR + clearcoat / OpenPBR coat scenes (no coat_normal/
# fuzz/aniso/glass/layers/budget/area/IES/culling/flex/visible-lights/unlit); uses
# `LayeredMaterials` so coated robotics/OpenUSD scenes (`Material(coat_weight > 0)`) stay fast.
WAVEFRONT_FAST_FEATURES: Final = dataclasses.replace(
  WAVEFRONT_FEATURES,
  shape_types=tuple(int(t) for t in ShapeType if t != ShapeType.FLEX),
  fog=False,
  ies=False,
  light_linking=False,
  budget=0,
  culling=False,
  light_cap=0,
  hit_light_cap=0,
  area_lights=False,
  diffuse_roughness=False,
  diffuse_roughness_map=False,
  clearcoat=True,
  specular_weight=False,
  light_panels=False,
  visible_lights=False,
  unlit_emission=False,
  flex_materials=False,
  transparency=False,
  transmissive=False,
  refraction=False,
  glass_shapes=False,
  specular_anisotropy=False,
  fuzz=False,
  coat_layer=True,
  coat_normal=False,
  coat_normal_map=False,
  layered_maps=False,
)

# Lean static subset for Wavefront GI probe, relight, and local-probe shading:
# preserves textured diffuse bounce, clearcoat attenuation, transparency, area/IES/textured lights,
# and light linking while dropping fuzz, anisotropy, refraction, specular AA, diffuse roughness,
# and layered material codegen.
WAVEFRONT_GI_FEATURES: Final = dataclasses.replace(
  WAVEFRONT_FEATURES,
  anisotropy=1,
  specular_aa=False,
  diffuse_roughness=False,
  diffuse_roughness_map=False,
  clearcoat=True,
  refraction=False,
  glass_shapes=False,
  specular_anisotropy=False,
  fuzz=False,
  coat_layer=False,
  coat_normal=False,
  coat_normal_map=False,
  layered_maps=False,
  horizon_fade=False,
)

# Concrete geometry struct for all Wavefront shading kernels (`OptixFields` with live UV tables).
WavefrontGeo = optix_geometry_type(live_uv=True)


# Runtime pose helper for WavefrontGeo (`GEO_COMPACT` / `GEO_SHARED` aware).
_wf_pose = instance_pose(compact=True, bound=toggles.BOUND_ALL)


@wp.struct
class VisBuffer:
  """16 B/sample AoS packed visibility buffer (`vec4ui`: 1 x 128-bit `LDG.E.128`/`STG.E.128`).

  Lane 0: `instance_id` (`int32` bits; `0xFFFFFFFF` = `-1` miss).
  Lane 1: `t` (`float32` bits).
  Lane 2: `prim` (`int32` bits; `0xFFFFFFFF` = `-1` analytic/height-field).
  Lane 3: `packed` (`uint32`: `pack_bary16(u, v)` if `prim >= 0` else `pack_unit(normal)`).
  """

  data: wp.array1d[wp.vec4ui]


@wp.struct
class ClosestBatch:
  """A batch of rays that look for their closest hit: `ray0` is (origin, longest distance), `meta`
  the world and the flags (`_pack_wf`), `vis` the hits."""

  ray0: wp.array1d[wp.vec4]
  direction: wp.array1d[wp.vec3]
  meta: wp.array1d[wp.int32]
  count: wp.array1d[wp.int32]
  capacity: wp.int32
  vis: VisBuffer


@wp.struct
class ShadowBatch:
  """A batch of shadow rays, 40 B each, and the rows they add their light to: `ray0` is (origin,
  longest distance), `weight` the light that arrives when nothing is in the way, `meta` (world and
  flags, row, packed direction)."""

  ray0: wp.array1d[wp.vec4]
  weight: wp.array1d[wp.vec3]
  meta: wp.array1d[wp.vec3i]
  count: wp.array1d[wp.int32]
  capacity: wp.int32
  accum_hdr: wp.array1d[wp.vec3]
  accum_direct: wp.array1d[wp.vec3]
  shadow_aov: wp.array1d[wp.float32]


@wp.func_native(
  """
  #if defined(__CUDA_ARCH__)
  unsigned int mask = __activemask();
  #if __CUDA_ARCH__ >= 700
  mask = __match_any_sync(mask, reinterpret_cast<unsigned long long>(counter.data));
  #endif
  unsigned int lanemask_lt;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lanemask_lt));
  unsigned int leader = __ffs(mask) - 1u;
  unsigned int count = __popc(mask);
  unsigned int rank = __popc(mask & lanemask_lt);
  int base = 0;
  if (rank == 0u) {
      base = atomicAdd(counter.data, (int)count);
  }
  base = __shfl_sync(mask, base, leader);
  return base + (int)rank;
  #elif defined(_MSC_VER)
  return (int)_InterlockedExchangeAdd(reinterpret_cast<volatile long*>(counter.data), 1);
  #else
  return __atomic_fetch_add(counter.data, 1, __ATOMIC_RELAXED);
  #endif
  """
)
def warp_atomic_alloc(counter: wp.array1d[wp.int32]) -> wp.int32:
  """Warp-aggregated atomic queue allocation using hardware `__match_any_sync` (sm_70+) +
  `%lanemask_lt` + single leader `atomicAdd` + `__shfl_sync` broadcast on CUDA; lock-free atomic
  fetch-add on multi-threaded CPU band launches."""
  ...


@wp.func_native(
  """
  #if defined(__CUDA_ARCH__)
  atomicAdd(&arr.data[idx], val);
  #elif defined(_MSC_VER)
  volatile long* ptr = reinterpret_cast<volatile long*>(&arr.data[idx]);
  union { float f; long i; } old_v, new_v;
  long cur = _InterlockedOr(ptr, 0);
  do {
      old_v.i = cur;
      new_v.f = old_v.f + val;
      cur = _InterlockedCompareExchange(ptr, new_v.i, old_v.i);
  } while (cur != old_v.i);
  #else
  unsigned int* ptr = reinterpret_cast<unsigned int*>(&arr.data[idx]);
  union { float f; unsigned int u; } old_v, new_v;
  old_v.u = __atomic_load_n(ptr, __ATOMIC_RELAXED);
  do {
      new_v.f = old_v.f + val;
  } while (!__atomic_compare_exchange_n(ptr, &old_v.u, new_v.u, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
  #endif
  """
)
def wf_atomic_add_f32(arr: wp.array1d[wp.float32], idx: int, val: float):
  """Thread-safe float32 atomic add on both CUDA and multi-threaded CPU band launches."""
  ...


@wp.func_native(
  """
  #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  unsigned int active = __activemask();
  unsigned int peers = __match_any_sync(active, reinterpret_cast<unsigned long long>(&arr.data[slot]));
  unsigned int leader = __ffs(peers) - 1u;
  unsigned int lanemask_lt;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lanemask_lt));
  unsigned int rank = __popc(peers & lanemask_lt);
  float sx = val[0], sy = val[1], sz = val[2];
  if (__popc(peers) > 1u) {
      unsigned int rem = peers & ~(1u << leader);
      while (rem != 0u) {
          unsigned int src = __ffs(rem) - 1u;
          float ox = __shfl_sync(peers, sx, src);
          float oy = __shfl_sync(peers, sy, src);
          float oz = __shfl_sync(peers, sz, src);
          if (rank == 0u) {
              sx += ox;
              sy += oy;
              sz += oz;
          }
          rem &= rem - 1u;
      }
  }
  if (rank == 0u) {
      float* dst = reinterpret_cast<float*>(&arr.data[slot]);
      atomicAdd(dst + 0, sx);
      atomicAdd(dst + 1, sy);
      atomicAdd(dst + 2, sz);
  }
  #elif defined(__CUDA_ARCH__)
  float* dst = reinterpret_cast<float*>(&arr.data[slot]);
  atomicAdd(dst + 0, val[0]);
  atomicAdd(dst + 1, val[1]);
  atomicAdd(dst + 2, val[2]);
  #elif defined(_MSC_VER)
  for (int c = 0; c < 3; ++c) {
      volatile long* ptr = reinterpret_cast<volatile long*>(&arr.data[slot][c]);
      union { float f; long i; } old_v, new_v;
      long cur = _InterlockedOr(ptr, 0);
      do {
          old_v.i = cur;
          new_v.f = old_v.f + val[c];
          cur = _InterlockedCompareExchange(ptr, new_v.i, old_v.i);
      } while (cur != old_v.i);
  }
  #else
  for (int c = 0; c < 3; ++c) {
      unsigned int* ptr = reinterpret_cast<unsigned int*>(&arr.data[slot][c]);
      union { float f; unsigned int u; } old_v, new_v;
      old_v.u = __atomic_load_n(ptr, __ATOMIC_RELAXED);
      do {
          new_v.f = old_v.f + val[c];
      } while (!__atomic_compare_exchange_n(ptr, &old_v.u, new_v.u, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
  }
  #endif
  """
)
def warp_atomic_add_vec3(arr: wp.array1d[wp.vec3], slot: wp.int32, val: wp.vec3) -> None:
  """Per-slot warp-aggregated `vec3` atomic add via `__match_any_sync` on CUDA sm_70+, atomicAdd
  on pre-Volta CUDA, and lock-free CAS on multi-threaded CPU band launches."""
  ...


@wp.func(inline=True)
def pack_bary16(u: float, v: float) -> wp.uint32:
  """Packs normalized barycentrics `(u, v)` into two unorm16 integers in one uint32."""
  iu = wp.uint32(wp.int32(wp.clamp(u, 0.0, 1.0) * 65535.0 + 0.5)) & wp.uint32(0xFFFF)
  iv = wp.uint32(wp.int32(wp.clamp(v, 0.0, 1.0) * 65535.0 + 0.5)) & wp.uint32(0xFFFF)
  return iu | (iv << wp.uint32(16))


@wp.func(inline=True)
def unpack_bary16(packed: wp.uint32) -> tuple[float, float]:
  """Unpacks two unorm16 barycentrics `(u, v)` from `pack_bary16`."""
  u = wp.float32(packed & wp.uint32(0xFFFF)) * wp.static(1.0 / 65535.0)
  v = wp.float32(packed >> wp.uint32(16)) * wp.static(1.0 / 65535.0)
  return u, v


@wp.func_native(
  """
  #if defined(__CUDA_ARCH__)
  uint4 v = reinterpret_cast<const uint4*>(arr.data)[idx];
  return wp::vec4ui(v.x, v.y, v.z, v.w);
  #else
  return arr.data[idx];
  #endif
  """
)
def load_vec4ui(arr: wp.array1d[wp.vec4ui], idx: int) -> wp.vec4ui:
  """128-bit coalesced global load (`LDG.E.128`) on CUDA; plain element load on CPU."""
  ...


@wp.func_native(
  """
  #if defined(__CUDA_ARCH__)
  reinterpret_cast<uint4*>(arr.data)[idx] = make_uint4(v[0], v[1], v[2], v[3]);
  #else
  arr.data[idx] = v;
  #endif
  """
)
def store_vec4ui(arr: wp.array1d[wp.vec4ui], idx: int, v: wp.vec4ui):
  """128-bit coalesced global store (`STG.E.128`) on CUDA; plain element store on CPU."""
  ...


@wp.func(inline=True)
def load_vis_raw(vis: VisBuffer, slot: int) -> wp.vec4ui:
  """Loads one packed 16 B `VisBuffer` slot via a single 128-bit vector load."""
  return load_vec4ui(vis.data, slot)


@wp.func(inline=True)
def vis_gi(v: wp.vec4ui) -> int:
  """Unpacks `instance_id` (`int32`, `-1` on miss) from packed `VisBuffer` lane 0."""
  return wp.cast(v[0], wp.int32)


@wp.func(inline=True)
def vis_t(v: wp.vec4ui) -> float:
  """Unpacks hit distance `t` (`float32`) from packed `VisBuffer` lane 1."""
  return wp.cast(v[1], wp.float32)


@wp.func(inline=True)
def vis_prim(v: wp.vec4ui) -> int:
  """Unpacks primitive/face index (`int32`, `-1` for analytic/hfield) from lane 2."""
  return wp.cast(v[2], wp.int32)


@wp.func(inline=True)
def encode_vis_hit(
  # Out:
  vis: VisBuffer,
  # In:
  slot: int,
  hit: Hit,
):
  """Stores a `Hit` into 16 B packed `VisBuffer` slot `slot` via one 128-bit `STG.E.128`."""
  if hit.instance_id == -1:
    store_vec4ui(vis.data, slot, wp.vec4ui(wp.uint32(0xFFFFFFFF), wp.uint32(0), wp.uint32(0xFFFFFFFF), wp.uint32(0)))
    return
  t_bits = wp.cast(hit.dist, wp.uint32)
  if hit.instance_id == wp.static(FLEX_HIT):
    gi = wp.static(rt_trace.FLEX_INSTANCE) + hit.mesh_id
    pk = pack_bary16(hit.bary_u, hit.bary_v) if hit.face_id >= 0 else pack_unit(hit.normal)
    store_vec4ui(vis.data, slot, wp.vec4ui(wp.cast(gi, wp.uint32), t_bits, wp.cast(hit.face_id, wp.uint32), pk))
    return
  if hit.face_id >= 0 and hit.mesh_id >= 0:
    pk = pack_bary16(hit.bary_u, hit.bary_v)
    store_vec4ui(vis.data, slot, wp.vec4ui(wp.cast(hit.instance_id, wp.uint32), t_bits, wp.cast(hit.face_id, wp.uint32), pk))
  else:
    pk = pack_unit(hit.normal)
    store_vec4ui(vis.data, slot, wp.vec4ui(wp.cast(hit.instance_id, wp.uint32), t_bits, wp.uint32(0xFFFFFFFF), pk))


@wp.func(inline=True)
@device_generic
def _triangle_face_normal[G: OptixFields, M: MaterialTables](
  # Model:
  geo: G,
  mats: M,
  # In:
  worldid: int,
  gi: int,
  prim: int,
) -> wp.vec3:
  """Reconstructs exact fp32 world geometric face normal for mesh/SDF or flex triangle `prim`."""
  if gi >= wp.static(rt_trace.FLEX_INSTANCE):
    mesh = geo.flex_part[gi - wp.static(rt_trace.FLEX_INSTANCE)].mesh
    p0 = wp.mesh_get_point(mesh, wp.mesh_get_index(mesh, prim * 3 + 0))
    p1 = wp.mesh_get_point(mesh, wp.mesh_get_index(mesh, prim * 3 + 1))
    p2 = wp.mesh_get_point(mesh, wp.mesh_get_index(mesh, prim * 3 + 2))
    n = wp.cross(p1 - p0, p2 - p0)
    if wp.abs(n[0]) + wp.abs(n[1]) + wp.abs(n[2]) == 0.0:
      return wp.vec3(0.0, 0.0, 1.0)
    return wp.normalize(n)
  mesh_id = batched(geo.instance_mesh, worldid, gi)
  if mats.mesh_adr.shape[0] <= 0 or mesh_id < 0:
    return wp.vec3(0.0, 0.0, 1.0)
  mesh_id = in_table(mesh_id, mats.mesh_adr.shape[0])
  m = mats.mesh_adr[mesh_id]
  f = mats.mesh_face[m.face + prim]
  v0 = mats.mesh_vert[m.vert + f[0]]
  v1 = mats.mesh_vert[m.vert + f[1]]
  v2 = mats.mesh_vert[m.vert + f[2]]
  n_obj = wp.cross(v1 - v0, v2 - v0)
  if wp.abs(n_obj[0]) + wp.abs(n_obj[1]) + wp.abs(n_obj[2]) == 0.0:
    n_obj = wp.vec3(0.0, 0.0, 1.0)
  _pos, rot = _wf_pose(geo, worldid, gi)
  return wp.normalize(rot @ n_obj)


@wp.func(inline=True)
def _safe_normalize(
  # In:
  v: wp.vec3,
) -> wp.vec3:
  """Unit vector of `v`, falling back to `(0, 0, 1)` on zero-length or non-finite input."""
  l2 = wp.length_sq(v)
  if l2 > 1.0e-24 and wp.isfinite(l2):
    return v * (1.0 / wp.sqrt(l2))
  return wp.vec3(0.0, 0.0, 1.0)


@wp.func
def _analytic_normal_core(
  # In:
  gtype: int,
  pos: wp.vec3,
  rot: wp.mat33,
  size: wp.vec3,
  origin: wp.vec3,
  direction: wp.vec3,
  dist: float,
  packed: wp.uint32,
) -> wp.vec3:
  """Exact fp32 analytic primitive normal using shifted `(origin - pos) + d*t`."""
  if gtype == int(ShapeType.PLANE):
    return _safe_normalize(wp.vec3(rot[0, 2], rot[1, 2], rot[2, 2]))
  rel = (origin - pos) + direction * dist
  if gtype == int(ShapeType.SPHERE):
    return _safe_normalize(rel)
  if gtype == int(ShapeType.BOX):
    ln = wp.transpose(rot) @ unpack_unit(packed)
    ax = wp.abs(ln[0])
    ay = wp.abs(ln[1])
    az = wp.abs(ln[2])
    axis_n = wp.vec3(0.0, 0.0, wp.where(ln[2] >= 0.0, 1.0, -1.0))
    if ax >= ay and ax >= az:
      axis_n = wp.vec3(wp.where(ln[0] >= 0.0, 1.0, -1.0), 0.0, 0.0)
    elif ay >= az:
      axis_n = wp.vec3(0.0, wp.where(ln[1] >= 0.0, 1.0, -1.0), 0.0)
    return _safe_normalize(rot @ axis_n)
  local = wp.transpose(rot) @ rel
  if gtype == int(ShapeType.CAPSULE):
    cz = wp.clamp(local[2], -size[1], size[1])
    return _safe_normalize(rot @ _safe_normalize(wp.vec3(local[0], local[1], local[2] - cz)))
  if gtype == int(ShapeType.ELLIPSOID):
    inv_x2 = 1.0 / wp.max(size[0] * size[0], 1.0e-20)
    inv_y2 = 1.0 / wp.max(size[1] * size[1], 1.0e-20)
    inv_z2 = 1.0 / wp.max(size[2] * size[2], 1.0e-20)
    return _safe_normalize(rot @ _safe_normalize(wp.vec3(local[0] * inv_x2, local[1] * inv_y2, local[2] * inv_z2)))
  if gtype == int(ShapeType.CYLINDER):
    ln = wp.transpose(rot) @ unpack_unit(packed)
    if wp.abs(ln[2]) > 0.5:
      return _safe_normalize(rot @ wp.vec3(0.0, 0.0, wp.where(ln[2] >= 0.0, 1.0, -1.0)))
    return _safe_normalize(rot @ _safe_normalize(wp.vec3(local[0], local[1], 0.0)))
  return _safe_normalize(unpack_unit(packed))


@wp.func(inline=True)
@device_generic
def _analytic_normal[G: OptixFields](
  # Model:
  geo: G,
  # In:
  worldid: int,
  gi: int,
  origin: wp.vec3,
  direction: wp.vec3,
  dist: float,
  packed: wp.uint32,
) -> wp.vec3:
  """Reconstructs the exact fp32 geometric normal for analytic primitives from `(geo, ray, dist)`
  and falls back to `unpack_unit(packed)` for height fields."""
  gtype = geo.instance_type[gi]
  if gtype == int(ShapeType.HFIELD):
    return _safe_normalize(unpack_unit(packed))
  pos, rot = _wf_pose(geo, worldid, gi)
  size = batched(geo.instance_size, worldid, gi)
  return _analytic_normal_core(gtype, pos, rot, size, origin, direction, dist, packed)


@wp.func(inline=True)
@device_generic
def decode_vis_hit_raw[G: OptixFields, M: MaterialTables](
  # Model:
  geo: G,
  mats: M,
  # In:
  v: wp.vec4ui,
  worldid: int,
  origin: wp.vec3,
  direction: wp.vec3,
) -> Hit:
  """Reconstructs a `Hit` from an already-loaded 16 B `VisBuffer` word `v`."""
  gi = vis_gi(v)
  if gi == -1:
    return no_hit(0.0)
  hit = Hit()
  hit.dist = vis_t(v)
  prim = vis_prim(v)
  pk = v[3]
  if gi >= wp.static(rt_trace.FLEX_INSTANCE):
    hit.instance_id = wp.static(FLEX_HIT)
    hit.mesh_id = gi - wp.static(rt_trace.FLEX_INSTANCE)
    hit.face_id = prim
    if prim >= 0:
      bu, bv = unpack_bary16(pk)
      hit.bary_u = bu
      hit.bary_v = bv
      hit.normal = _triangle_face_normal(geo, mats, worldid, gi, prim)
    else:
      hit.bary_u = 0.0
      hit.bary_v = 0.0
      hit.normal = wp.normalize(unpack_unit(pk))
    return hit
  hit.instance_id = gi
  if prim >= 0:
    hit.face_id = prim
    bu, bv = unpack_bary16(pk)
    hit.bary_u = bu
    hit.bary_v = bv
    raw_mesh = batched(geo.instance_mesh, worldid, gi)
    hit.mesh_id = in_table(raw_mesh, mats.mesh_adr.shape[0]) if (mats.mesh_adr.shape[0] > 0 and raw_mesh >= 0) else -1
    hit.normal = _triangle_face_normal(geo, mats, worldid, gi, prim)
    return hit
  hit.face_id = -1
  hit.mesh_id = -1
  hit.bary_u = 0.0
  hit.bary_v = 0.0
  hit.normal = _analytic_normal(geo, worldid, gi, origin, direction, hit.dist, pk)
  return hit


@wp.func(inline=True)
@device_generic
def decode_vis_hit[G: OptixFields, M: MaterialTables](
  # Model:
  geo: G,
  mats: M,
  vis: VisBuffer,
  # In:
  worldid: int,
  slot: int,
  origin: wp.vec3,
  direction: wp.vec3,
) -> Hit:
  """Reconstructs a `Hit` from 16 B packed `VisBuffer` slot `slot` (1 x 128-bit load)."""
  return decode_vis_hit_raw(geo, mats, load_vis_raw(vis, slot), worldid, origin, direction)


@wp.func(inline=True)
def _pack_wf(worldid: int, flags: int) -> int:
  """Packs world index (low 24 bits) and flags (high 8 bits) into one int32."""
  return (worldid & wp.static(WORLD_MASK)) | (flags << wp.static(FLAG_SHIFT))


@wp.func(inline=True)
def _store_shadow_slot(
  # Out:
  sq: ShadowBatch,
  # In:
  idx: int,
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
  weight: wp.vec3,
  worldid: int,
  flags: int,
  dst_slot: int,
):
  """Writes one aligned 40 B shadow ray record at index `idx` of `ShadowBatch`."""
  sq.ray0[idx] = wp.vec4(origin[0], origin[1], origin[2], max_dist)
  sq.weight[idx] = weight
  sq.meta[idx] = wp.vec3i(_pack_wf(worldid, flags), dst_slot, wp.cast(pack_unit(direction), wp.int32))


@wp.func(inline=True)
def _push_shadow_ray(
  # Out:
  sq: ShadowBatch,
  # In:
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
  weight: wp.vec3,
  worldid: int,
  flags: int,
  dst_slot: int,
):
  """Appends one shadow ray to `ShadowBatch` using warp-aggregated atomic allocation."""
  idx = warp_atomic_alloc(sq.count)
  if idx < sq.capacity:
    _store_shadow_slot(sq, idx, origin, direction, max_dist, weight, worldid, flags, dst_slot)


@wp.func(inline=True)
def _push_closest_ray(
  # Out:
  cb: ClosestBatch,
  # In:
  idx: int,
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
  world_flags: int,
):
  """Stores one ray at index `idx` of `ClosestBatch`."""
  cb.ray0[idx] = wp.vec4(origin[0], origin[1], origin[2], max_dist)
  cb.direction[idx] = direction
  cb.meta[idx] = world_flags


@wp.func(inline=True)
def _add_direct_radiance(
  # Out:
  sq: ShadowBatch,
  # In:
  dst_slot: int,
  val: wp.vec3,
  flags: int,
):
  """Adds light that needs no shadow ray to row `dst_slot`."""
  warp_atomic_add_vec3(sq.accum_hdr, dst_slot, val)
  if (flags & wp.static(SH_FLAG_DIRECT)) != 0:
    warp_atomic_add_vec3(sq.accum_direct, dst_slot, val)


@wp.func(inline=True)
def _finite_shadow_ray(
  # In:
  light: Light,
  origin: wp.vec3,
  l_dir: wp.vec3,
) -> tuple[wp.vec3, float]:
  """Ends at the light, from the lifted `origin`: a shadow ray never overshoots into its fixture."""
  if light.type == wp.static(punctual.LIGHT_DIRECTIONAL):
    return l_dir, wp.static(UNBOUNDED_SHADOW_DIST)
  to_t = area_lights.punctual_ray(light, origin, wp.vec3(0.0))
  d = wp.length(to_t)
  if d > 1.0e-6:
    return to_t / d, d * wp.static(area_lights.SHADOW_END)
  return l_dir, 0.0


@wp.func
@device_generic
def _emit_light_shadows[G: OptixFields](  # noqa: C901, PLR0915  # every kind of light
  # Model:
  geo: G,
  lit: Lights,
  # Out:
  sq: ShadowBatch,
  # In:
  worldid: int,
  light: Light,
  li: int,
  point: wp.vec3,
  normal: wp.vec3,
  origin: wp.vec3,
  seed: int,
  stream: int,
  weight: wp.vec3,
  dst_slot: int,
  base_flags: int,
):
  """Queues the shadow rays from `point` (from `origin`, lifted off the surface) to light `li`,
  which together carry `weight`."""
  sh_flags = base_flags
  if (geo.rt.flags & wp.static(toggles.TRANSLUCENT_SHADOWS)) != 0:
    sh_flags = sh_flags | wp.static(SH_FLAG_TRANSLUCENT)
    if (geo.rt.flags & wp.static(THIN_TINTED_SHADOWS)) != 0:
      sh_flags = sh_flags | wp.static(SH_FLAG_TINTED)
  is_area = (lit.bits & wp.static(toggles.CLASS_AREA)) != 0 and light.shape != wp.static(area_lights.SHAPE_NONE)
  if is_area:
    al = area_lights.area_of(light)
    count = wp.max(geo.rt.shadow_samples, 1)
    centre = count == 1
    is_rect = al.shape == wp.static(area_lights.SHAPE_RECT)
    base_v = al.center - origin
    r_ax = al.axis_x * al.half[0]
    r_ay = al.axis_y * al.half[1]
    d2_ref = wp.max(wp.dot(base_v, base_v), 1.0e-8)
    pattern = wp.vec3i(0)
    if not centre:
      pattern = area_lights.pattern_of(seed, stream, lit.nlight, li, count)
    if centre:
      to_target = area_lights.centre_ray(al, origin)
      d = wp.length(to_target)
      if d > 0.0 and wp.dot(to_target, normal) <= 0.0:
        to_target = area_lights.horizon_ray(al, origin, normal)
        d = wp.length(to_target)
      if d <= 0.0 or wp.dot(to_target, normal) <= 0.0:
        _add_direct_radiance(sq, dst_slot, weight, base_flags)
      else:
        _push_shadow_ray(
          sq,
          origin,
          to_target / d,
          d * wp.static(area_lights.SHADOW_END),
          weight,
          worldid,
          sh_flags,
          dst_slot,
        )
      return
    wsum = float(0.0)
    for k in range(count):
      u = area_lights.pattern_point(pattern, k)
      to_target = (
        base_v + r_ax * (2.0 * u[0] - 1.0) + r_ay * (2.0 * u[1] - 1.0)
        if is_rect
        else area_lights.sample_curved(al, origin, u) - origin
      )
      d2 = wp.dot(to_target, to_target)
      if d2 <= 0.0:
        wsum += 1.0
      else:
        d = wp.sqrt(d2)
        w_cos = wp.dot(to_target / d, normal)
        if w_cos > 0.0:
          if is_rect:
            s_d = d2_ref / wp.max(d2, 1.0e-12)
            wsum += w_cos * s_d * wp.sqrt(s_d)
          else:
            wsum += area_lights.curved_weight(al, w_cos, to_target / d, d2, d2_ref)
    if wsum <= 0.0:
      to_fb = area_lights.horizon_ray(al, origin, normal)
      d_fb = wp.length(to_fb)
      if d_fb > 0.0 and wp.dot(to_fb, normal) > 0.0:
        _push_shadow_ray(
          sq,
          origin,
          to_fb / d_fb,
          d_fb * wp.static(area_lights.SHADOW_END),
          weight,
          worldid,
          sh_flags,
          dst_slot,
        )
      else:
        _add_direct_radiance(sq, dst_slot, weight, base_flags)
      return
    inv_w = 1.0 / wsum
    for k in range(count):
      u = area_lights.pattern_point(pattern, k)
      to_target = (
        base_v + r_ax * (2.0 * u[0] - 1.0) + r_ay * (2.0 * u[1] - 1.0)
        if is_rect
        else area_lights.sample_curved(al, origin, u) - origin
      )
      d2 = wp.dot(to_target, to_target)
      if d2 <= 0.0:
        _add_direct_radiance(sq, dst_slot, weight * inv_w, base_flags)
      else:
        d = wp.sqrt(d2)
        ray_d = to_target / d
        w_cos = wp.dot(ray_d, normal)
        if w_cos > 0.0:
          ray_w = w_cos
          if is_rect:
            s_d = d2_ref / wp.max(d2, 1.0e-12)
            ray_w = w_cos * s_d * wp.sqrt(s_d)
          else:
            ray_w = area_lights.curved_weight(al, w_cos, ray_d, d2, d2_ref)
          _push_shadow_ray(
            sq,
            origin,
            ray_d,
            d * wp.static(area_lights.SHADOW_END),
            weight * (ray_w * inv_w),
            worldid,
            sh_flags,
            dst_slot,
          )
    return

  spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
  l_dir, _dist, _scale = punctual.eval_light(light, spotted, point, lit.falloff_floor)
  if light.type == wp.static(punctual.LIGHT_DIRECTIONAL):
    hard = geo.rt.sun_disc == 0 or light.radius <= 0.0
    nsample = int(1)
    if not hard:
      nsample = wp.max(geo.rt.shadow_samples, 1)
    if hard:
      _push_shadow_ray(sq, origin, l_dir, wp.static(UNBOUNDED_SHADOW_DIST), weight, worldid, sh_flags, dst_slot)
      return
    one_minus_cos = 1.0 - wp.cos(light.radius)
    t1, t2 = texture.orthonormal_basis(l_dir)
    pattern = area_lights.pattern_of(seed, stream, lit.nlight, li, nsample)
    w_s = weight * (1.0 / float(nsample))
    for k in range(nsample):
      u = area_lights.pattern_point(pattern, k)
      if nsample == 1:
        u = wp.vec2(0.0)
      cos_t = 1.0 - u[0] * one_minus_cos
      sin_t = wp.sqrt(wp.max(1.0 - cos_t * cos_t, 0.0))
      phi = wp.static(2.0 * wp.pi) * u[1]
      d_ray = l_dir * cos_t + (t1 * wp.cos(phi) + t2 * wp.sin(phi)) * sin_t
      if wp.dot(d_ray, normal) > 0.0:
        _push_shadow_ray(sq, origin, d_ray, wp.static(UNBOUNDED_SHADOW_DIST), w_s, worldid, sh_flags, dst_slot)
    return

  # Point / spot / cosine punctual light.
  hard = geo.rt.shadow_samples <= 1 or light.radius <= 0.0
  if hard:
    sh_dir, max_d = _finite_shadow_ray(light, origin, l_dir)
    if max_d <= 0.0:
      _add_direct_radiance(sq, dst_slot, weight, base_flags)
      return
    _push_shadow_ray(sq, origin, sh_dir, max_d, weight, worldid, sh_flags, dst_slot)
    return
  nsample = wp.max(geo.rt.shadow_samples, 1)
  axis = wp.where(light.type == wp.static(punctual.LIGHT_COSINE), light.dir, l_dir)
  t1, t2 = texture.orthonormal_basis(axis)
  pattern = area_lights.pattern_of(seed, stream, lit.nlight, li, nsample)
  valid_n = int(0)
  for k in range(nsample):
    u = area_lights.pattern_point(pattern, k)
    r = light.radius * wp.sqrt(u[0])
    phi = wp.static(2.0 * wp.pi) * u[1]
    to_target = area_lights.punctual_ray(light, origin, (t1 * wp.cos(phi) + t2 * wp.sin(phi)) * r)
    d = wp.length(to_target)
    if d <= 0.0 or wp.dot(to_target, normal) > 0.0:
      valid_n += 1
  if valid_n <= 0:
    sh_dir, max_d = _finite_shadow_ray(light, origin, l_dir)
    if max_d <= 0.0 or wp.dot(sh_dir, normal) <= 0.0:
      _add_direct_radiance(sq, dst_slot, weight, base_flags)
    else:
      _push_shadow_ray(sq, origin, sh_dir, max_d, weight, worldid, sh_flags, dst_slot)
    return
  w_s = weight * (1.0 / float(valid_n))
  for k in range(nsample):
    u = area_lights.pattern_point(pattern, k)
    r = light.radius * wp.sqrt(u[0])
    phi = wp.static(2.0 * wp.pi) * u[1]
    to_target = area_lights.punctual_ray(light, origin, (t1 * wp.cos(phi) + t2 * wp.sin(phi)) * r)
    d = wp.length(to_target)
    if d <= 0.0:
      _add_direct_radiance(sq, dst_slot, w_s, base_flags)
    elif wp.dot(to_target, normal) > 0.0:
      _push_shadow_ray(sq, origin, to_target / d, d * wp.static(area_lights.SHADOW_END), w_s, worldid, sh_flags, dst_slot)


@wp.func
@device_generic
def _noop_visibility[G: GeometryFields](
  # Model:
  _geo: G,
  # In:
  _worldid: int,
  _light: Light,
  _origin: wp.vec3,
  _normal: wp.vec3,
  _l: wp.vec3,
  _dist: float,
  _seed: int,
  _stream: int,
  _nlight: int,
  _li: int,
) -> wp.vec3:
  """Unused visibility placeholder for `make_area_evaluators` (Wavefront queues shadow rays)."""
  return wp.vec3(1.0)


@wp.func
@device_generic
def _noop_shadow_pass[G: GeometryFields](
  # Model:
  _geo: G,
  # In:
  _worldid: int,
  _origin: wp.vec3,
  _l: wp.vec3,
  _max_dist: float,
) -> wp.vec3:
  """Unused shadow-pass placeholder for `make_area_evaluators`."""
  return wp.vec3(1.0)


@wp.func(inline=True)
@device_generic
def _wf_smooth_exit_normal[M: MaterialTables](
  # Model:
  mats: M,
  # In:
  hit: Hit,
  gmat: wp.mat33,
) -> wp.vec3:
  """Viewer-oriented smooth shading normal on a solid dielectric exit hit (`hit.normal` points
  outward along `direction`, so `-hit.normal` faces the viewer)."""
  fallback = -hit.normal
  if hit.mesh_id < 0 or hit.mesh_id >= mats.mesh_adr.shape[0]:
    return fallback
  nadr = mats.mesh_adr[hit.mesh_id].normal
  if nadr < 0:
    return fallback
  if wp.abs(wp.determinant(gmat)) <= 1.0e-12:
    return fallback
  gmat_t = wp.transpose(gmat)
  ln = gmat_t @ fallback
  if wp.length_sq(ln) <= 1.0e-12:
    return fallback
  local_normal = wp.normalize(ln)
  face_adr = mats.mesh_adr[hit.mesh_id].face + hit.face_id
  b0 = hit.bary_u
  b1 = hit.bary_v
  b2 = 1.0 - b0 - b1
  n0, n1, n2, _side = shape_normal._corner_normals(mats, nadr, face_adr, b0, b1, b2, local_normal)
  sh_sum = n0 * b0 + n1 * b1 + n2 * b2
  if wp.length_sq(sh_sum) <= 1.0e-12:
    return fallback
  shading = wp.normalize(sh_sum)
  inv_t = wp.transpose(wp.inverse(gmat))
  world_n = inv_t @ shading
  if wp.length_sq(world_n) <= 1.0e-12:
    return fallback
  return wp.normalize(world_n)


@wp.func
def _wf_blend_glass(
  # Model:
  optics: wp.array2d[wp.vec4],
  # In:
  throughput: float,
  tint: wp.vec3,
  cover: layer.Coverage,
  direction: wp.vec3,
  opt_hit: Hit,
  spread: float,
  medium: layer.MediumStack,
  priority: int,
  shading_normal: wp.vec3,
) -> tuple[wp.vec3, float, wp.vec3, wp.vec3, float, int, layer.MediumStack]:
  """Out-of-line solid glass refraction + nested dielectric step using smooth `shading_normal`
  (guarded by the geometric hemisphere of `opt_hit.normal`)."""
  if opt_hit.instance_id < 0:
    scale = tint * throughput
    next_t = throughput * (1.0 - cover.opacity) * (1.0 - cover.reflected)
    next_tint = wp.cw_mul(tint, cover.color)
    return scale, next_t, next_tint, direction, spread, 1, medium
  row = optics[opt_hit.instance_id, wp.static(ROW_MEDIUM)]
  ior_hit = row[wp.static(MEDIUM_IOR)]
  sigma_hit = wp.vec3(row[0], row[1], row[2])
  exiting = layer.leaves_solid(optics, opt_hit.instance_id, opt_hit.normal, direction)
  counted = wp.where(exiting, 0, 1)
  if exiting:
    if medium.inst0 != opt_hit.instance_id and medium.inst1 != opt_hit.instance_id:
      dist = opt_hit.dist
      tint = wp.cw_mul(tint, wp.vec3(wp.exp(-row[0] * dist), wp.exp(-row[1] * dist), wp.exp(-row[2] * dist)))
  n_in, _s_in, _p_in, _i_in = layer.active_medium(medium)
  # Orient viewer-facing `shading_normal` outward to match `opt_hit.normal`, preserving entering/
  # exiting classification and falling back to geometric `opt_hit.normal` if smooth flips side.
  n_smooth = wp.where(exiting, -shading_normal, shading_normal)
  geo_dot = wp.dot(opt_hit.normal, direction)
  sm_dot = wp.dot(n_smooth, direction)
  use_smooth = wp.dot(n_smooth, opt_hit.normal) > 0.0 and (geo_dot * sm_dot > 0.0)
  n_opt = wp.where(use_smooth, n_smooth, opt_hit.normal)
  next_medium, next_dir, next_spread, is_real, is_tir = layer.nested_dielectric_step_tir(
    medium, opt_hit.instance_id, ior_hit, sigma_hit, priority, n_opt, cover.roughness, direction, spread
  )
  if is_real and use_smooth and (wp.dot(n_opt, next_dir) * wp.dot(opt_hit.normal, next_dir)) <= 0.0:
    n_opt = opt_hit.normal
    next_medium, next_dir, next_spread, is_real, is_tir = layer.nested_dielectric_step_tir(
      medium, opt_hit.instance_id, ior_hit, sigma_hit, priority, opt_hit.normal, cover.roughness, direction, spread
    )
  if not is_real:
    return wp.vec3(0.0), throughput, tint, next_dir, next_spread, 0, next_medium
  if is_tir:
    return wp.vec3(0.0), throughput, tint, next_dir, next_spread, counted, next_medium
  n_out, _s_out, _p_out, next_inst = layer.active_medium(next_medium)
  # Mean single-transit Beer-Lambert transmittance inside the exiting solid (1.0 for clear glass):
  # feeds `brdf.solid_exit_transmittance` so multi-bounce internal reflection conserves energy
  # without spawning a secondary internal ray tree.
  a_avg = wp.float32(1.0)
  if exiting:
    dist_m = wp.max(opt_hit.dist, 0.0)
    a_avg = (wp.exp(-sigma_hit[0] * dist_m) + wp.exp(-sigma_hit[1] * dist_m) + wp.exp(-sigma_hit[2] * dist_m)) * wp.static(
      1.0 / 3.0
    )
  if exiting and next_inst >= 0:
    if wp.dot(opt_hit.normal, next_dir) < 0.0:
      return wp.vec3(0.0), throughput, tint, next_dir, next_spread, counted, next_medium
    r0 = (n_in - n_out) / wp.max(n_in + n_out, 1.0e-4)
    r0 = r0 * r0
    cosi = wp.clamp(wp.dot(n_opt, direction), 0.0, 1.0)
    eta_rel = n_in / wp.max(n_out, 1.0e-4)
    cos_f = cosi
    if eta_rel > 1.0:
      cos_f = wp.sqrt(wp.max(1.0 - eta_rel * eta_rel * (1.0 - cosi * cosi), 0.0))
    om = 1.0 - cos_f
    f_rel = r0 + (1.0 - r0) * (om * om * om * om * om)
    next_t = throughput * brdf.solid_exit_transmittance(f_rel, a_avg)
    return wp.vec3(0.0), next_t, tint, next_dir, next_spread, counted, next_medium
  scale = wp.where(exiting, wp.vec3(0.0), tint * throughput)
  exit_t = wp.where(exiting, brdf.solid_exit_transmittance(cover.reflected, a_avg), 1.0 - cover.reflected)
  next_t = throughput * wp.where(exiting, 1.0, 1.0 - cover.opacity) * exit_t
  next_tint = wp.where(exiting, tint, wp.cw_mul(tint, cover.color))
  return scale, next_t, next_tint, next_dir, next_spread, counted, next_medium


@wp.func
def _wf_blend_smooth(
  # Model:
  optics: wp.array2d[wp.vec4],
  # In:
  bits: int,
  switches: int,
  bits2: int,
  throughput: float,
  tint: wp.vec3,
  cover: layer.Coverage,
  direction: wp.vec3,
  opt_hit: Hit,
  spread: float,
  medium: layer.MediumStack,
  priority: int,
  shading_normal: wp.vec3,
) -> tuple[wp.vec3, float, wp.vec3, wp.vec3, float, int, layer.MediumStack]:
  """Computes `(layer_scale, next_throughput, next_tint, next_dir, next_spread, counted,
  next_medium)` matching `pixel._make_blend` with 2-slot priority nested dielectrics and smooth
  normal refraction."""
  if (switches & wp.static(toggles.TRANSPARENCY)) != 0 and (bits2 & wp.static(toggles.TRANSPARENCY)) != 0:
    if (bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0:
      solid = (bits & wp.static(toggles.CLASS_GLASS)) != 0
      if solid:
        tint = layer.medium_absorb(medium, opt_hit.dist, tint)
        if cover.specular_only and opt_hit.instance_id >= 0:
          return _wf_blend_glass(optics, throughput, tint, cover, direction, opt_hit, spread, medium, priority, shading_normal)
      if not cover.specular_only:
        scale = tint * (throughput * cover.opacity)
        next_t = throughput * (1.0 - cover.opacity)
        return scale, next_t, tint, direction, spread, 1, medium
      scale = tint * throughput
      next_t = throughput * (1.0 - cover.opacity) * (1.0 - cover.reflected)
      next_tint = wp.cw_mul(tint, cover.color)
      return scale, next_t, next_tint, direction, spread, 1, medium
    scale = wp.vec3(throughput * cover.opacity)
    return scale, throughput * (1.0 - cover.opacity), tint, direction, spread, 1, medium
  return wp.vec3(1.0), 0.0, tint, direction, spread, 1, medium


@wp.kernel(enable_backward=False)
def reset_counter_kernel(
  # Out:
  count: wp.array1d[wp.int32],
):
  """Zeroes a single 1-element queue counter on the device."""
  count[0] = 0


@functools.cache
def make_gi_light_evaluators():
  """Returns cached `(area_eval, cam_source)` for `WAVEFRONT_GI_FEATURES` (preserves clearcoat,
  drops anisotropy, fuzz, coat_normal, and coat_layer LTC/BSDF codegen for GI probe kernels)."""
  f = WAVEFRONT_GI_FEATURES
  punctual_eval = light_evaluators.make_punctual(
    has_spot=True,
    bsdf_eval=lighting.make_bsdf_eval(f),
    light_visibility=_noop_visibility,
    wrapped=False,
    ies=True,
    light_linking=True,
    bound=f.bound,
  )
  area_eval = light_evaluators.make_area_evaluators(
    punctual=punctual_eval,
    ies=True,
    bound=f.bound,
    shadow_samples=2,
    shadow_pass=_noop_shadow_pass,
    specular_weight=True,
    tinted=True,
    clearcoat=f.clearcoat,
    layers=(False, False, False, False),
    light_linking=True,
    switches=toggles.switches_of(f),
  )
  cam_source = cast(
    sources.Source[int],
    sources.make_source(
      nlight=RUNTIME_LIGHTS,
      culling=True,
      cap=0,
      has_spot=True,
      ies=True,
      bound=f.bound,
      counts=sources.STATIC,
    ),
  )
  return area_eval, cam_source
