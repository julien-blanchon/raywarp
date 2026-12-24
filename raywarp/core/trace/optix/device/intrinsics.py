"""OptiX device intrinsics exposed to Warp kernels.

`optixTrace` is variadic and takes its payload registers by reference, so it is wrapped in fixed
payload layouts, together with the launch-index, ray and hit accessors the programs need. The glue
is a CUDA preamble that includes `<optix_device.h>`; `build_options` adds the OptiX SDK include
directory. `core/kernels/native.py` registers its functions as builtins (and mirrors
`TraceResult`); programs call them as `native.optix_<name>`.

Payload layout of a closest-hit trace (9 registers). It starts with the best hit so far (of the
planes, of the other structure), which only a better hit replaces: a hit that the program kept
itself, OptiX would save in memory during the trace.
  p0: hit distance along the scene's ray (float bits), p1: the ray's world, plus `trace.SHARED_RAY`
  for the shared IAS, read by the hit programs, p2: the hit's instance (0xffffffff: none),
  p3..p4: triangle barycentrics (b1, b2) and p5 a mesh triangle's packed world face normal
  (`core/shade/materials/octahedral.py`); or p3..p5 the world-space normal of a curve or custom
  primitive, p6: primitive index, with bit 31 for a hit in the world's own IAS, p7..p8: where the
  trace starts along the scene's ray, and the scale of its distances.
An occlusion trace uses only p1, for the alpha test (`trace_any_world`).
A shadow trace through translucent casters (`trace_shadow`: its own payload type, 1, and ray type,
1) sets p0 to 1, p1 the ray's world, p2 the last attenuating instance (-1), p3..p5 the RGB
transmittance so far: the shadow any-hit and intersection programs of translucent instances
multiply it once per instance and ignore the candidate (`shadow_attenuate`); an opaque candidate
is accepted and ends the trace (p0 stays set), the miss program clears p0 (unoccluded: p3..p5 the
transmittance). Every trace calls `optixTrace` with an SBT stride of `RAY_TYPES`.

The registers' OptiX payload semantics (`payload_semantics`: which program reads or writes each)
let OptiX keep only what each stage needs live. One payload type serves the closest-hit and
occlusion traces: OptiX resolves each program group to a single type, and the triangle hit group
serves both (types per trace would need a record per ray type in the shader binding table).

The layer shading call (`layer_call`, payload type 2) is no ray: a trace of the null traversable
runs the miss program `__miss__layer` (`programs.layer_program`), its arguments and result in the
payload registers. The light visibility call (`visibility_call`, the payload type after it,
`visibility_slot`) runs `__miss__light_visibility` (`programs.light_visibility_program`) so.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

import warp as wp

from raywarp._native import OPTIX_INCLUDE_DIR
from raywarp.core.trace.accel.primitives import RAY_TOL_REL
from raywarp.core.trace.optix import api

# Attribute registers of a custom-primitive hit (`report_intersection`: world normal xyz, instance).
NUM_ATTRIBUTE: Final = 4


@wp.func_native("""
#if defined(__CUDACC__) && defined(RAYWARP_OPTIX_DEVICE)
return mjpbr_optix::trace_shadow_t(handle, o, d, tmin, tmax, mask, world, t);
#else
return wp::vec4(t[0], t[1], t[2], -1.0f);
#endif
""")
def optix_trace_shadow_t(
  handle: wp.uint64,
  o: wp.vec3,
  d: wp.vec3,
  tmin: float,
  tmax: float,
  mask: wp.uint32,
  world: int,
  t: wp.vec3,
) -> wp.vec4:
  """Shadow trace through translucent casters returning `(t.r, t.g, t.b, t_blocker)` where
  `t_blocker >= 0` on opaque blocker hit (with `t = 0`), or `< 0` when unoccluded/translucent."""
  ...


@wp.func_native("""
#if defined(__CUDACC__) && defined(RAYWARP_OPTIX_DEVICE)
return mjpbr_optix::trace_shadow_linked_t(handle, o, d, tmin, tmax, mask, world, t, light_idx, allow_translucent);
#else
return wp::vec4(t[0], t[1], t[2], -1.0f);
#endif
""")
def optix_trace_shadow_linked_t(
  handle: wp.uint64,
  o: wp.vec3,
  d: wp.vec3,
  tmin: float,
  tmax: float,
  mask: wp.uint32,
  world: int,
  t: wp.vec3,
  light_idx: int,
  allow_translucent: bool,
) -> wp.vec4:
  """Hardware any-hit shadow-linked traverse returning `(t.r, t.g, t.b, t_blocker)`: `light_idx`
  travels in the upper 16 bits of shadow payload `p0` with `OPTIX_RAY_FLAG_ENFORCE_ANYHIT`."""
  ...


@wp.func_native("""
#if defined(__CUDACC__) && defined(RAYWARP_OPTIX_DEVICE)
return mjpbr_optix::payload_shadow_light();
#else
return -1;
#endif
""")
def optix_payload_shadow_light() -> int:
  """Light index unpacked from shadow payload `p0 >> 16` (`-1` when ray is unlinked)."""
  ...


@wp.func_native("""
#if defined(__CUDACC__) && defined(RAYWARP_OPTIX_DEVICE)
return mjpbr_optix::payload_shadow_translucent();
#else
return false;
#endif
""")
def optix_payload_shadow_translucent() -> bool:
  """Whether the current shadow ray allows translucent caster attenuation (bit 1 of `p0`)."""
  ...


# Added to the payload's world by traces of the shared IAS (worlds stay below it).
SHARED_RAY: Final = 1 << 30
# OptiX instance id of deformable part k's identity instance (`dynamic.DeformableGases`):
# FLEX_INSTANCE + k. The instances' own ids (the instances themselves) stay below it, within
# OptiX's 28 bits of instance id (OPTIX_DEVICE_PROPERTY_LIMIT_MAX_INSTANCE_ID).
FLEX_INSTANCE: Final = 1 << 27
# OptixPayloadSemantics bits (optix_types.h): (read, write) of the trace caller and the closest-hit,
# miss, any-hit and intersection programs.
_CALLER_R: Final = 1 << 0
_CALLER_W: Final = 2 << 0
_CH_R: Final = 1 << 2
_CH_W: Final = 2 << 2
_MS_W: Final = 2 << 4
_AH_R: Final = 1 << 6
_AH_W: Final = 2 << 6
_IS_R: Final = 1 << 8
_IS_W: Final = 2 << 8
_CALLER_RW: Final = _CALLER_R | _CALLER_W


# The ray types, each with its payload type (`OptixPayloadTypeID`): the camera / occlusion traces'
# and the shadow traces' through translucent casters (`trace_shadow`), each with its own SBT records
# (ray type 0 / 1 of a hit group: `RAY_TYPES` records per hit group, the traces' SBT stride,
# `pipeline.Pipeline`): the camera rays keep their narrow payload whatever the shadow rays carry.
RAY_TYPES: Final = 2


def payload_semantics() -> tuple[int, ...]:
  """Per-register OptiX payload semantics of the camera / occlusion traces' payload type (type 0,
  the layout above)."""
  best = _CALLER_RW | _CH_R | _CH_W  # the hit program compares its hit with it
  kept = _CALLER_RW | _CH_W
  given = _CALLER_W | _CH_R
  return (best, given | _AH_R | _IS_R, best, kept, kept, kept, kept, given, given)


def shadow_payload_semantics() -> tuple[int, ...]:
  """Payload semantics of the shadow traces' type (type 1, `trace_shadow` / `trace_shadow_t`):
  OptiX 9.0 `optixTraverse` reads blocker `t` inline via `optixHitObjectGetRayTmax()` with zero
  closest-hit or miss shader dispatch (no CH read/write on any register)."""
  attenuated = _CALLER_RW | _AH_R | _AH_W | _IS_R | _IS_W  # the transmittance so far
  return (
    _CALLER_RW | _MS_W | _AH_R | _IS_R,  # p0: bit0=linked, bit1=translucent, bits16..31=light_idx
    _CALLER_W | _AH_R | _IS_R,  # p1: the ray's world
    _CALLER_W | _AH_R | _AH_W | _IS_R | _IS_W,  # p2: the last attenuating instance
    attenuated,  # p3: transmittance.r
    attenuated,
    attenuated,
  )


PREAMBLE: Final = (
  f"#define RAYWARP_RAY_TOL_REL {RAY_TOL_REL}f\n"
  f"#define RAYWARP_FLEX_INSTANCE {FLEX_INSTANCE}\n"
  f"#define RAYWARP_SHARED_RAY {SHARED_RAY}\n"
  r"""
// Warp's NVRTC compile has no CUDA toolkit include path: include only the device API (optix.h
// pulls optix_host.h -> <cuda.h>) and skip cooperative vectors (they include <cuda_fp16.h>).
#define RAYWARP_OPTIX_DEVICE 1
#define OPTIX_INCLUDE_COOPERATIVE_VECTOR 0
#include <optix_device.h>

namespace mjpbr_optix {

// a, b: barycentrics (triangles) or a, b, c: world normal (curves, custom primitives); normal:
// p5 itself, a triangle's packed world face normal (`octahedral.unpack_unit`).
struct TraceResult {
  float t;
  int instance;
  int primitive;
  float a;
  float b;
  float c;
  unsigned int normal;
  int own;  // in the world's own structure
};

__device__ inline TraceResult hit_so_far(float t, int instance, wp::vec3 n) {
  return TraceResult{t, instance, 0, n[0], n[1], n[2], __float_as_uint(n[2]), 0};
}

__device__ inline int launch_index() { return int(optixGetLaunchIndex().x); }

// The better of `best` and the ray's closest hit. `mask`: the instances whose visibility mask shares
// a bit with it (trace.*_BITS). `world`: the ray's world (p1). The ray starts at the distance `first`
// of the scene's ray, and its distances are `scale` times the scene's.
__device__ inline TraceResult trace_closest(wp::uint64 handle, wp::vec3 o, wp::vec3 d, float tmin, float tmax,
                                            wp::uint32 ray_flags, wp::uint32 mask, int world, float first, float scale,
                                            TraceResult best) {
  unsigned int p0 = __float_as_uint(best.t), p1 = (unsigned int)world, p2 = (unsigned int)best.instance;
  unsigned int p3 = __float_as_uint(best.a), p4 = __float_as_uint(best.b), p5 = best.normal;
  unsigned int p6 = (unsigned int)best.primitive | ((unsigned int)best.own << 31);
  unsigned int p7 = __float_as_uint(first), p8 = __float_as_uint(scale);
  optixTrace(OPTIX_PAYLOAD_TYPE_ID_0, OptixTraversableHandle(handle), make_float3(o[0], o[1], o[2]),
             make_float3(d[0], d[1], d[2]), tmin, tmax, 0.0f, OptixVisibilityMask(mask), ray_flags, 0u, 2u, 0u,
             p0, p1, p2, p3, p4, p5, p6, p7, p8);
  return TraceResult{__uint_as_float(p0), int(p2), int(p6 & 0x7fffffffu), __uint_as_float(p3), __uint_as_float(p4),
                     __uint_as_float(p5), p5, int(p6 >> 31)};
}

// Whether the current hit is better than the payload's; if so its distance and instance replace them.
// The rule of the software traversal (`accel.instances.closer`).
__device__ inline bool take_hit(float ray_t, int instance, int primitive) {
  const float t = __uint_as_float(optixGetPayload_7()) + ray_t / __uint_as_float(optixGetPayload_8());
  const int best = int(optixGetPayload_2());
  if (best != -1) {
    const float best_t = __uint_as_float(optixGetPayload_0());
    const float tol = RAYWARP_RAY_TOL_REL * (best_t > 1.0f ? best_t : 1.0f);
    const float ahead = best_t - t;
    const bool wins_tie = instance < RAYWARP_FLEX_INSTANCE && (instance > best || best >= RAYWARP_FLEX_INSTANCE);
    if (!(ahead > tol || (ahead >= -tol && wins_tie))) return false;
  }
  optixSetPayload_0(__float_as_uint(t));
  optixSetPayload_2((unsigned int)instance);
  optixSetPayload_6((unsigned int)primitive | (int(optixGetPayload_1()) < RAYWARP_SHARED_RAY ? 0x80000000u : 0u));
  return true;
}

__device__ inline bool trace_any(wp::uint64 handle, wp::vec3 o, wp::vec3 d, float tmin, float tmax,
                                 wp::uint32 mask) {
  // OptiX 9.0 `optixTraverse` runs fixed-function RT-core occlusion with zero CH/MS dispatch.
  unsigned int p1 = 0u, unused = 0u;
  optixTraverse(OPTIX_PAYLOAD_TYPE_ID_0, OptixTraversableHandle(handle), make_float3(o[0], o[1], o[2]),
                make_float3(d[0], d[1], d[2]), tmin, tmax, 0.0f, OptixVisibilityMask(mask),
                OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT | OPTIX_RAY_FLAG_DISABLE_ANYHIT,
                0u, 2u, 0u, unused, p1, unused, unused, unused, unused, unused, unused, unused);
  return optixHitObjectIsHit();
}

// An occlusion query whose candidate hits on cut-out instances run the alpha test's any-hit
// program (p1: the ray's world), returning hit status inline with zero CH/MS dispatch.
__device__ inline bool trace_any_world(wp::uint64 handle, wp::vec3 o, wp::vec3 d, float tmin, float tmax,
                                       wp::uint32 mask, int world) {
  unsigned int p1 = (unsigned int)world, unused = 0u;
  optixTraverse(OPTIX_PAYLOAD_TYPE_ID_0, OptixTraversableHandle(handle), make_float3(o[0], o[1], o[2]),
                make_float3(d[0], d[1], d[2]), tmin, tmax, 0.0f, OptixVisibilityMask(mask),
                OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0u, 2u, 0u,
                unused, p1, unused, unused, unused, unused, unused, unused, unused);
  return optixHitObjectIsHit();
}

// First-hit terminating occlusion traverse returning blocker distance (`< 0.0f` on miss) inline
// via OptiX 9.0 `optixHitObjectGetRayTmax()` — zero CH dispatch, zero MS dispatch, zero SBT fetch.
__device__ inline float trace_any_t(wp::uint64 handle, wp::vec3 o, wp::vec3 d, float tmin, float tmax,
                                    wp::uint32 mask, int world) {
  unsigned int p1 = (unsigned int)world, unused = 0u;
  optixTraverse(OPTIX_PAYLOAD_TYPE_ID_0, OptixTraversableHandle(handle), make_float3(o[0], o[1], o[2]),
                make_float3(d[0], d[1], d[2]), tmin, tmax, 0.0f, OptixVisibilityMask(mask),
                OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT | OPTIX_RAY_FLAG_DISABLE_ANYHIT,
                0u, 2u, 0u, unused, p1, unused, unused, unused, unused, unused, unused, unused);
  return optixHitObjectIsHit() ? optixHitObjectGetRayTmax() : -1.0f;
}

__device__ inline float trace_any_world_t(wp::uint64 handle, wp::vec3 o, wp::vec3 d, float tmin, float tmax,
                                          wp::uint32 mask, int world) {
  unsigned int p1 = (unsigned int)world, unused = 0u;
  optixTraverse(OPTIX_PAYLOAD_TYPE_ID_0, OptixTraversableHandle(handle), make_float3(o[0], o[1], o[2]),
                make_float3(d[0], d[1], d[2]), tmin, tmax, 0.0f, OptixVisibilityMask(mask),
                OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0u, 2u, 0u,
                unused, p1, unused, unused, unused, unused, unused, unused, unused);
  return optixHitObjectIsHit() ? optixHitObjectGetRayTmax() : -1.0f;
}

// A shadow ray through translucent casters (module doc): the transmittance `t` after them, 0 when an
// opaque candidate ends it. OptiX 9.0 `optixTraverse` avoids CH and MS shader dispatch completely.
__device__ inline wp::vec3 trace_shadow(wp::uint64 handle, wp::vec3 o, wp::vec3 d, float tmin, float tmax,
                                        wp::uint32 mask, int world, wp::vec3 t) {
  unsigned int p0 = 2u, p1 = (unsigned int)world, p2 = 0xffffffffu;
  unsigned int p3 = __float_as_uint(t[0]), p4 = __float_as_uint(t[1]), p5 = __float_as_uint(t[2]);
  optixTraverse(OPTIX_PAYLOAD_TYPE_ID_1, OptixTraversableHandle(handle), make_float3(o[0], o[1], o[2]),
                make_float3(d[0], d[1], d[2]), tmin, tmax, 0.0f, OptixVisibilityMask(mask),
                OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 1u, 2u, 1u,
                p0, p1, p2, p3, p4, p5);
  if (optixHitObjectIsHit()) return wp::vec3(0.0f);
  return wp::vec3(__uint_as_float(p3), __uint_as_float(p4), __uint_as_float(p5));
}

// Translucent-aware shadow traverse returning `(t.r, t.g, t.b, t_blocker)` where `t_blocker >= 0`
// on opaque hit (inline via `optixHitObjectGetRayTmax()`, zero CH/MS dispatch) and `< 0` on miss.
__device__ inline wp::vec4 trace_shadow_t(wp::uint64 handle, wp::vec3 o, wp::vec3 d, float tmin, float tmax,
                                          wp::uint32 mask, int world, wp::vec3 t) {
  unsigned int p0 = 2u, p1 = (unsigned int)world, p2 = 0xffffffffu;
  unsigned int p3 = __float_as_uint(t[0]), p4 = __float_as_uint(t[1]), p5 = __float_as_uint(t[2]);
  optixTraverse(OPTIX_PAYLOAD_TYPE_ID_1, OptixTraversableHandle(handle), make_float3(o[0], o[1], o[2]),
                make_float3(d[0], d[1], d[2]), tmin, tmax, 0.0f, OptixVisibilityMask(mask),
                OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 1u, 2u, 1u,
                p0, p1, p2, p3, p4, p5);
  if (optixHitObjectIsHit()) return wp::vec4(0.0f, 0.0f, 0.0f, optixHitObjectGetRayTmax());
  return wp::vec4(__uint_as_float(p3), __uint_as_float(p4), __uint_as_float(p5), -1.0f);
}

// Hardware any-hit shadow-linked traverse (`OPTIX_RAY_FLAG_ENFORCE_ANYHIT`): carries `light_idx`
// in upper 16 bits of `p0` (bit 0 = linked, bit 1 = allow_translucent) so `__anyhit__*_shadow`
// filters `shadowLink` masks in one single RT-core pass (zero 8-pass `ClosestBatch` walks).
__device__ inline wp::vec4 trace_shadow_linked_t(wp::uint64 handle, wp::vec3 o, wp::vec3 d, float tmin, float tmax,
                                                 wp::uint32 mask, int world, wp::vec3 t,
                                                 int light_idx, bool allow_translucent) {
  unsigned int p0 = (light_idx >= 0 ? (1u | ((((unsigned int)light_idx) & 0xFFFFu) << 16u)) : 0u) |
                    (allow_translucent ? 2u : 0u);
  unsigned int p1 = (unsigned int)world, p2 = 0xffffffffu;
  unsigned int p3 = __float_as_uint(t[0]), p4 = __float_as_uint(t[1]), p5 = __float_as_uint(t[2]);
  optixTraverse(OPTIX_PAYLOAD_TYPE_ID_1, OptixTraversableHandle(handle), make_float3(o[0], o[1], o[2]),
                make_float3(d[0], d[1], d[2]), tmin, tmax, 0.0f, OptixVisibilityMask(mask),
                OPTIX_RAY_FLAG_ENFORCE_ANYHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT |
                  OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
                1u, 2u, 1u, p0, p1, p2, p3, p4, p5);
  if (optixHitObjectIsHit()) return wp::vec4(0.0f, 0.0f, 0.0f, optixHitObjectGetRayTmax());
  return wp::vec4(__uint_as_float(p3), __uint_as_float(p4), __uint_as_float(p5), -1.0f);
}

__device__ inline int payload_shadow_light() {
  const unsigned int p0 = optixGetPayload_0();
  return (p0 & 1u) != 0u ? int(p0 >> 16u) : -1;
}

__device__ inline bool payload_shadow_translucent() {
  return (optixGetPayload_0() & 2u) != 0u;
}

// A translucent candidate of `instance` (transmittance `t`) on a shadow trace: its transmittance
// multiplies the payload's once per instance. Tracks a 2-slot recent-instance history in `p2`
// (two 15-bit slots when `instance < 0x7FFF`, else tagged 31-bit fallback) so closed solids and
// 2-deep interleaved/nested translucent shells (A -> B -> B -> A) never double-attenuate.
__device__ inline void shadow_attenuate(int instance, wp::vec3 t) {
  const unsigned int cur = (unsigned int)instance;
  const unsigned int p2 = optixGetPayload_2();
  if (p2 == 0xffffffffu) {
    optixSetPayload_2(cur < 0x7FFFu ? ((0x7FFFu << 15) | cur) : (0x80000000u | cur));
  } else if ((p2 & 0x80000000u) == 0u) {
    const unsigned int s0 = p2 & 0x7FFFu;
    const unsigned int s1 = (p2 >> 15) & 0x7FFFu;
    if (cur < 0x7FFFu) {
      if (cur == s0 || cur == s1) return;
      optixSetPayload_2((s0 << 15) | cur);
    } else {
      optixSetPayload_2(0x80000000u | cur);
    }
  } else {
    if (cur >= 0x7FFFu && (p2 & 0x7FFFFFFFu) == cur) return;
    optixSetPayload_2(cur < 0x7FFFu ? ((0x7FFFu << 15) | cur) : (0x80000000u | cur));
  }
  optixSetPayload_3(__float_as_uint(__uint_as_float(optixGetPayload_3()) * t[0]));
  optixSetPayload_4(__float_as_uint(__uint_as_float(optixGetPayload_4()) * t[1]));
  optixSetPayload_5(__float_as_uint(__uint_as_float(optixGetPayload_5()) * t[2]));
}

// The payload types a hit or miss program serves (`optixSetPayloadTypes`, first in the program):
// OptiX compiles it for those only (`RAY_TYPES`: 0 camera / occlusion, 1 shadow).
__device__ inline void payload_type_camera() { optixSetPayloadTypes(OPTIX_PAYLOAD_TYPE_ID_0); }
__device__ inline void payload_type_shadow() { optixSetPayloadTypes(OPTIX_PAYLOAD_TYPE_ID_1); }
__device__ inline void payload_type_both() { optixSetPayloadTypes(OPTIX_PAYLOAD_TYPE_ID_0 | OPTIX_PAYLOAD_TYPE_ID_1); }

// Any-hit program state: a candidate triangle hit.
__device__ inline int payload_world() { return int(optixGetPayload_1()); }

__device__ inline int instance_id() { return int(optixGetInstanceId()); }

__device__ inline wp::vec2 triangle_barycentrics() {
  const float2 b = optixGetTriangleBarycentrics();
  return wp::vec2(b.x, b.y);
}

__device__ inline wp::vec3 object_ray_origin() {
  const float3 v = optixGetObjectRayOrigin();
  return wp::vec3(v.x, v.y, v.z);
}

__device__ inline wp::vec3 object_ray_direction() {
  const float3 v = optixGetObjectRayDirection();
  return wp::vec3(v.x, v.y, v.z);
}

__device__ inline void ignore_intersection() { optixIgnoreIntersection(); }

// Triangle hit: distance, instance (decoded by the program), primitive, barycentrics and the
// packed world face normal (a mesh's; 0 for a box).
__device__ inline void closesthit_triangle(wp::uint32 normal, int instance) {
  if (!take_hit(optixGetRayTmax(), instance, optixGetPrimitiveIndex())) return;
  const float2 b = optixGetTriangleBarycentrics();
  optixSetPayload_3(__float_as_uint(b.x));
  optixSetPayload_4(__float_as_uint(b.y));
  optixSetPayload_5(normal);
}

// An object-space normal of the hit instance in world space.
__device__ inline wp::vec3 object_to_world_normal(wp::vec3 n) {
  const float3 w = optixTransformNormalFromObjectToWorldSpace(make_float3(n[0], n[1], n[2]));
  return wp::vec3(w.x, w.y, w.z);
}

// The current triangle hit's object-space normal cross(b - a, c - a) from its GAS's vertices
// (the software traversal's, `trace/accel/nodes.py`), +z when degenerate.
__device__ inline wp::vec3 triangle_face_normal() {
  float3 v[3];
  optixGetTriangleVertexData(v);
  const wp::vec3 a(v[0].x, v[0].y, v[0].z);
  const wp::vec3 n = wp::cross(wp::vec3(v[1].x, v[1].y, v[1].z) - a, wp::vec3(v[2].x, v[2].y, v[2].z) - a);
  if (n[0] == 0.0f && n[1] == 0.0f && n[2] == 0.0f) return wp::vec3(0.0f, 0.0f, 1.0f);
  return n;
}

__device__ inline void closesthit_custom() {
  if (!take_hit(optixGetRayTmax(), int(optixGetAttribute_3()), optixGetPrimitiveIndex())) return;
  optixSetPayload_3(optixGetAttribute_0());
  optixSetPayload_4(optixGetAttribute_1());
  optixSetPayload_5(optixGetAttribute_2());
}

__device__ inline float ray_tmax() { return optixGetRayTmax(); }

// The visibility mask the ray was traced with (`trace.RAY_MASK_CULL`: a culling query).
__device__ inline wp::uint32 ray_mask() { return optixGetRayVisibilityMask(); }

// Whether the current ray ends at its first accepted hit (an occlusion or shadow trace).
__device__ inline bool first_hit_ray() { return (optixGetRayFlags() & OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT) != 0u; }

__device__ inline int primitive_index() { return int(optixGetPrimitiveIndex()); }

__device__ inline wp::vec3 world_ray_origin() {
  const float3 v = optixGetWorldRayOrigin();
  return wp::vec3(v.x, v.y, v.z);
}

__device__ inline wp::vec3 world_ray_direction() {
  const float3 v = optixGetWorldRayDirection();
  return wp::vec3(v.x, v.y, v.z);
}

// Closest-hit payload of a curve hit: distance, instance, primitive, world normal.
__device__ inline void set_hit(float t, int instance, int primitive, wp::vec3 n) {
  if (!take_hit(t, instance, primitive)) return;
  optixSetPayload_3(__float_as_uint(n[0]));
  optixSetPayload_4(__float_as_uint(n[1]));
  optixSetPayload_5(__float_as_uint(n[2]));
}

// Custom-primitive hit (hit kind 0): world-space normal and instance as attributes.
__device__ inline bool report_intersection(float t, wp::vec3 n, int instance) {
  return optixReportIntersection(t, 0u, __float_as_uint(n[0]), __float_as_uint(n[1]), __float_as_uint(n[2]),
                                 (unsigned int)instance);
}

}  // namespace mjpbr_optix
"""
)


# The OptiX SDK headers bundled with raywarp at install (the build hook fetches NVIDIA/optix-dev at
# the release of `api.VERSION`).
INCLUDE_DIR: Final = OPTIX_INCLUDE_DIR


def include_dir() -> Path | None:
  """The bundled OptiX SDK include directory (holding optix_device.h), None when absent (an install
  without the build hook's output)."""
  return INCLUDE_DIR if (INCLUDE_DIR / "optix_device.h").exists() else None


_HEADER_VERSION: Final = re.compile(rb"^#define OPTIX_VERSION (\d+)", re.MULTILINE)


def header_version(inc: Path) -> tuple[int, int, int] | None:
  """(major, minor, micro) of the OptiX SDK headers in `inc` (`OPTIX_VERSION` of its optix.h), None
  when it has none."""
  try:
    found = _HEADER_VERSION.search((inc / "optix.h").read_bytes())
  except OSError:
    return None
  if found is None:
    return None
  n = int(found.group(1))
  return n // 10000, n % 10000 // 100, n % 100


def headers_reason(inc: Path) -> str | None:
  """None when the OptiX headers in `inc` are the release the binding mirrors (`api.VERSION`),
  else why not: the programs' device code would call another release's intrinsics (worded to
  follow "OptiX cannot run: ")."""
  found = header_version(inc)
  want = ".".join(map(str, api.VERSION))
  if found is None:
    return f"{inc}/optix.h declares no OPTIX_VERSION (the programs need the OptiX {want} SDK headers)"
  if found != api.VERSION:
    return f"the OptiX headers in {inc} are OptiX {'.'.join(map(str, found))}, the binding is OptiX {want}"
  return None


def build_options() -> wp.ModuleBuildOptions:
  """Module build options of a module holding OptiX programs.

  Raises:
    RuntimeError: when the bundled OptiX SDK headers are missing (`include_dir`).
  """
  inc = include_dir()
  if inc is None:
    raise RuntimeError(f"the OptiX SDK headers are not installed at {INCLUDE_DIR} (reinstall raywarp: its build fetches them)")
  return wp.ModuleBuildOptions(
    extra_cuda_include_dirs=[str(inc)],
    extra_cuda_preamble=PREAMBLE,
  )
