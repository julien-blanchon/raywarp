"""Zero-recompile universal software BVH `ThinTracer` (`SoftwareThinTracer`) for non-RTX GPUs
(A100, H100, H200, Blackwell datacenter, Jetson Orin/Thor) and multi-core CPUs.

Compiles at most 2 fixed universal variants keyed on `alpha_cutout: bool`
(plus a lazy translucent shadow kernel)
using `LiveUvSoftwareGeometry`, all `ShapeType`s (including deformables), runtime `GEO_ALL`
structure gates, and runtime `BACKFACE_CULLING` switching — triggering 0 recompiles across
different scenes, lighting setups, materials, GI modes, outputs, camera models, and `aa.spp`.

CUDA launches run at `block_dim=64` (keeping `ordered.py`'s 32-bit `__shared__` `NearStack` within
16.3 KiB <= 24 KiB SMEM for higher occupancy and zero bank conflicts) with `cuda_max_registers=128`
(primary/closest) / `80` (shadow) and ZERO host-device syncs (CUDA-graph-safe). CPU launches fan out
across all CPU cores via `device.launch_bands` with lock-free thread-safe float/vec3 atomic
accumulation.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Final, final

import warp as wp

from raywarp._base.identity import Same
from raywarp._base.types import ShapeType
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import PLANES_SOME
from raywarp.core.kernels.abi.rays import (
  AlphaTest,
  FlexPart,
  SoftwareGeometry,
  no_hit,
  software_geometry_type,
  widen,
)
from raywarp.core.kernels.generic import concrete
from raywarp.core.kernels.wf_common import (
  CL_FLAG_UNCULLED,
  FLAG_SHIFT,
  SH_FLAG_DIRECT,
  SH_FLAG_SHADOW_AOV,
  SH_FLAG_TINTED,
  SH_FLAG_TRANSLUCENT,
  THIN_ALPHA_CUTOUT,
  THIN_BAKE_MASK,
  THIN_CULL,
  THIN_TRANSLUCENT_SHADOWS,
  WF_MODULE_OPTIONS,
  WORLD_MASK,
  ClosestBatch,
  ShadowBatch,
  WavefrontGeo,
  encode_vis_hit,
)
from raywarp.core.kernels.wf_common import (
  warp_atomic_add_vec3 as _atomic_add_vec3,
)
from raywarp.core.kernels.wf_common import (
  wf_atomic_add_f32 as _atomic_add_f32,
)
from raywarp.core.pipeline.platform.device import device_caps, launch_bands
from raywarp.core.shade.materials.octahedral import unpack_unit
from raywarp.core.trace import frame_structs
from raywarp.core.trace.accel import deformable_bvh, nodes, packed, query

if TYPE_CHECKING:
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.trace.context import FrameContext

wp.set_module_options(dict(WF_MODULE_OPTIONS))

# Block size for software thin BVH kernels on CUDA: keeps `ordered.py`'s 32-bit `__shared__`
# `NearStack` (`32 * 64 * (4 + 4) = 16 KiB`) below the 24 KiB SMEM cliff with 0 bank conflicts.
SW_THIN_BLOCK_DIM: Final = 64
# Threads of one batch launch; each takes every n-th ray of a longer batch.
_BATCH_LAUNCH_CAP: Final = 524_288
_SW_CPU_BAND: Final = 1024
_SW_CPU_BANDS_PER_CORE: Final = 4

_ALL_SHAPE_TYPES: Final = tuple(int(t) for t in ShapeType)
_UNIVERSAL_TREES: Final = (True, True, True, True, PLANES_SOME)
_UNIVERSAL_BOUND: Final = toggles.GEO_ALL | toggles.high(toggles.MAP_LIVE_UV)
_LIVE_SW_GEO: Final = software_geometry_type(live_uv=True)

_SW_THIN_COMPILE_COUNT: list[int] = [0]


def software_thin_compile_count() -> int:
  """Number of universal software thin-trace kernels created in this process (for zero-recompile
  verification tests)."""
  return _SW_THIN_COMPILE_COUNT[0]


def reset_software_thin_compile_count() -> None:
  """Resets the software thin-trace kernel creation counter (for tests)."""
  _SW_THIN_COMPILE_COUNT[0] = 0


def _sw_module_options() -> dict[str, object]:
  """Warp module options for software thin-trace kernels (`block_dim=64`, direct BVH accessors)."""
  return {**WF_MODULE_OPTIONS, "block_dim": SW_THIN_BLOCK_DIM, "extra_build_options": nodes.BUILD_OPTIONS}


@functools.cache
def _make_closest_kernel(alpha_cutout: bool) -> wp.Kernel:
  """Builds the software closest-hit batch kernel for
  `alpha_cutout` (`block_dim=64`, `cuda_max_registers=128`)."""
  _SW_THIN_COMPILE_COUNT[0] += 1
  alpha = AlphaTest(live_uv=True, world_uv=True) if alpha_cutout else None
  closest_fn, _any = query.make_trace(
    types=_ALL_SHAPE_TYPES,
    cull_backfaces=True,
    ordered=True,
    trees=_UNIVERSAL_TREES,
    two_sided=True,
    alpha=alpha,
    switches=toggles.BACKFACE_CULLING,
    bound=_UNIVERSAL_BOUND,
  )
  closest_unc_fn, _any_unc = query.make_trace(
    types=_ALL_SHAPE_TYPES,
    cull_backfaces=False,
    ordered=True,
    trees=_UNIVERSAL_TREES,
    two_sided=False,
    alpha=alpha,
    switches=0,
    bound=_UNIVERSAL_BOUND,
  )
  closest = widen(closest_fn)
  closest_unculled = widen(closest_unc_fn)
  mod_opts = _sw_module_options()

  @wp.kernel(
    module="unique",
    enable_backward=False,
    grid_stride=False,
    cuda_max_registers=128,
    module_options=mod_opts,
  )
  @concrete(geo=_LIVE_SW_GEO)
  def sw_trace_closest_batch(
    geo: SoftwareGeometry,
    cb: ClosestBatch,
    start_offset: int,
    stride: int,
  ):
    """Universal software batched closest-hit trace (grid-stride, honors `THIN_CULL` and
    `CL_FLAG_UNCULLED`)."""
    n = wp.min(cb.count[0], cb.capacity)
    step = wp.max(stride, 1)
    i = start_offset + wp.tid()
    while i < n:
      r0 = cb.ray0[i]
      max_dist = r0[3]
      if max_dist <= 0.0:
        encode_vis_hit(cb.vis, i, no_hit(0.0))
      else:
        origin = wp.vec3(r0[0], r0[1], r0[2])
        direction = cb.direction[i]
        wf = cb.meta[i]
        worldid = wf & wp.static(WORLD_MASK)
        flags = (wf >> wp.static(FLAG_SHIFT)) & 0xFF
        if (flags & wp.static(CL_FLAG_UNCULLED)) != 0:
          hit = closest_unculled(geo, worldid, origin, direction, max_dist)
        else:
          hit = closest(geo, worldid, origin, direction, max_dist)
        encode_vis_hit(cb.vis, i, hit)
      i += step

  return sw_trace_closest_batch


@functools.cache
def _make_shadow_kernel(alpha_cutout: bool, translucent: bool) -> wp.Kernel:
  """Builds the software shadow batch kernel for `(alpha_cutout,
  translucent)` (`block_dim=64`, `cuda_max_registers=80`). Both opaque
  `any_hit` and translucent `shadow_fn` honor runtime `BACKFACE_CULLING` (set from `THIN_CULL`)."""
  _SW_THIN_COMPILE_COUNT[0] += 1
  alpha = AlphaTest(live_uv=True, world_uv=True) if alpha_cutout else None
  _closest, any_fn = query.make_trace(
    types=_ALL_SHAPE_TYPES,
    cull_backfaces=True,
    ordered=False,
    trees=_UNIVERSAL_TREES,
    two_sided=True,
    alpha=alpha,
    switches=toggles.BACKFACE_CULLING,
    bound=_UNIVERSAL_BOUND,
  )
  any_hit = widen(any_fn)
  shadow_fn = (
    widen(
      query.make_shadow(
        types=_ALL_SHAPE_TYPES,
        trees=_UNIVERSAL_TREES,
        cull_backfaces=True,
        two_sided=True,
        alpha=alpha,
        switches=toggles.BACKFACE_CULLING,
        bound=_UNIVERSAL_BOUND,
      )
    )
    if translucent
    else None
  )
  mod_opts = _sw_module_options()

  @wp.func(inline=True)
  @concrete(geo=_LIVE_SW_GEO)
  def _sw_shadow_eval_vis(
    geo: SoftwareGeometry, worldid: int, flags: int, origin: wp.vec3, direction: wp.vec3, max_dist: float
  ) -> wp.vec3:
    vis = wp.vec3(0.0)
    did_translucent = False
    if wp.static(translucent):
      if (flags & wp.static(SH_FLAG_TRANSLUCENT)) != 0:
        t = shadow_fn(geo, worldid, origin, direction, max_dist)  # pyrefly: ignore[not-callable]
        vis = t if (flags & wp.static(SH_FLAG_TINTED)) != 0 else wp.vec3(t[0])
        did_translucent = True
    if not did_translucent:
      if not any_hit(geo, worldid, origin, direction, max_dist):
        vis = wp.vec3(1.0)
    return vis

  @wp.kernel(
    module="unique",
    enable_backward=False,
    grid_stride=False,
    cuda_max_registers=80,
    module_options=mod_opts,
  )
  @concrete(geo=_LIVE_SW_GEO)
  def sw_trace_shadow_batch(
    geo: SoftwareGeometry,
    sq: ShadowBatch,
    start_offset: int,
    stride: int,
  ):
    """Universal software shadow trace (1-to-1 direct or grid-stride thread-safe atomic scatter)."""
    n = wp.min(sq.count[0], sq.capacity)
    step = wp.max(stride, 1)
    i = start_offset + wp.tid()
    while i < n:
      r0 = sq.ray0[i]
      max_dist = r0[3]
      if max_dist > 0.0:
        origin = wp.vec3(r0[0], r0[1], r0[2])
        weight = sq.weight[i]
        meta = sq.meta[i]
        wf = meta[0]
        worldid = wf & wp.static(WORLD_MASK)
        flags = (wf >> wp.static(FLAG_SHIFT)) & 0xFF
        dst = meta[1]
        direction = unpack_unit(wp.cast(meta[2], wp.uint32))
        vis = _sw_shadow_eval_vis(geo, worldid, flags, origin, direction, max_dist)
        if vis[0] != 0.0 or vis[1] != 0.0 or vis[2] != 0.0:
          contrib = wp.cw_mul(weight, vis)
          if (flags & wp.static(SH_FLAG_SHADOW_AOV)) != 0:
            _atomic_add_f32(sq.shadow_aov, dst, (contrib[0] + contrib[1] + contrib[2]) * wp.static(1.0 / 3.0))
          else:
            _atomic_add_vec3(sq.accum_hdr, dst, contrib)
            if (flags & wp.static(SH_FLAG_DIRECT)) != 0:
              _atomic_add_vec3(sq.accum_direct, dst, contrib)
      i += step

  return sw_trace_shadow_batch


def _build_universal_sw_geo(
  ctx: FrameContext,
  frame: Frame,
  *,
  cull: bool,
  hidden_flex: wp.array[FlexPart, [int]] | None,
) -> SoftwareGeometry:
  """Builds a `LiveUvSoftwareGeometry` struct with universal `GEO_ALL | high(MAP_LIVE_UV)` bits,
  runtime `BACKFACE_CULLING` toggle, and optional hidden deformables for `THIN_BAKE_MASK`."""
  scene = ctx.scene
  flex = scene.deformables
  sw = ctx.software
  eff = ctx.effective
  rot_trace = sw.rot_trace if sw.rot_trace is not None else frame.instance_rot

  geo = frame_structs._common(_LIVE_SW_GEO(), ctx, frame, live_uv=True)
  word = (
    (toggles.GEO_PLANES if eff.planes != 0 else 0)
    | (toggles.GEO_WORLD if eff.world_tree and sw.bvh is not None and sw.bvh.bvh_id != 0 else 0)
    | (toggles.GEO_SHARED if eff.shared and sw.bvh is not None and sw.bvh.shared_bvh_id != 0 else 0)
    | (toggles.GEO_COMPACT if eff.compact_poses else 0)
    | (toggles.GEO_VISIBLE if eff.visibility else 0)
    | (toggles.GEO_SHARED_VISIBLE if eff.visibility and eff.shared else 0)
    | (toggles.high(toggles.MAP_LIVE_UV) if eff.live_material_uv else 0)
  )
  toggles.store(geo, word)

  rt = toggles.of(eff)
  if cull:
    rt.flags |= toggles.BACKFACE_CULLING
  else:
    rt.flags &= ~toggles.BACKFACE_CULLING
  geo.rt = rt

  geo.plane_ids = ctx.tables.planes
  geo.flex_vertadr = flex.vertadr
  geo.flex_edge = flex.edge
  geo.flex_radius = flex.radius
  geo.flex_vert = frame.flex_vert
  geo.instance_rot_trace = rot_trace
  if sw.bvh is not None:
    sw.bvh.fill_geometry(geo)
  else:
    geo.bvh_ninstance = len(scene.rendered)
    geo.bvh_nflexprim = 0
  if hidden_flex is not None:
    geo.flex_part = hidden_flex

  meshes = scene.meshes
  if meshes.hfield_bvh_id is not None and meshes.hfield_nodes is not None:
    geo.hfield_bvh_id, geo.hfield_nodes = meshes.hfield_bvh_id, meshes.hfield_nodes
  else:
    geo.hfield_bvh_id = geo.hfield_nodes = ctx.tables.no_hfields
  geo.mesh_bvh_id = sw.mesh_bvh_id
  geo.mesh_nodes = packed.packed_nodes(sw.mesh_bvh_id)
  geo.flex_prim_flexid = flex.prim_flexid
  geo.flex_prim_edgeid = flex.prim_edgeid
  return geo


@final
class SoftwareThinTracer:
  """Zero-recompile universal software BVH implementation of `ThinTracer` for non-RTX GPUs and
  multi-core CPUs."""

  def __init__(self, device: wp.Device) -> None:
    """Creates a universal software thin tracer executing on `device`."""
    self.device = device
    self._is_cpu = device_caps(device).kind == "cpu"
    self._geo_cache: dict[tuple[bool, bool], tuple[tuple[object, ...], SoftwareGeometry]] = {}
    self._hidden_flex: tuple[int, wp.array[FlexPart, [int]]] | None = None

  def _get_hidden_flex(self, ctx: FrameContext) -> wp.array[FlexPart, [int]] | None:
    if ctx.scene.deformables.count == 0 or ctx.software.bvh is None:
      return None
    parts = ctx.software.bvh.deformables.parts
    ptr = int(parts.ptr or 0)
    cached = self._hidden_flex
    if cached is not None and cached[0] == ptr:
      return cached[1]
    hid = deformable_bvh.hidden(parts)
    self._hidden_flex = (ptr, hid)
    return hid

  def _sw_geo(self, ctx: FrameContext, frame: Frame, *, bake: bool, cull: bool) -> SoftwareGeometry:
    """Returns cached `LiveUvSoftwareGeometry` for `(ctx, frame, bake, cull)`."""
    sw = ctx.software
    bvh_id = int(sw.bvh.bvh_id) if sw.bvh is not None else 0
    shared_bvh_id = int(sw.bvh.shared_bvh_id) if sw.bvh is not None else 0
    flex_ptr = int(sw.bvh.deformables.parts.ptr or 0) if sw.bvh is not None else 0
    rot_ptr = int(sw.rot_trace.ptr or 0) if sw.rot_trace is not None else 0
    mesh_ptr = int(sw.mesh_bvh_id.ptr or 0)
    key: tuple[object, ...] = (ctx.generation, Same(frame), bvh_id, shared_bvh_id, flex_ptr, rot_ptr, mesh_ptr)
    slot = (bake, cull)
    cached = self._geo_cache.get(slot)
    if cached is not None and cached[0] == key:
      return cached[1]
    hidden = self._get_hidden_flex(ctx) if bake else None
    sw_geo = _build_universal_sw_geo(ctx, frame, cull=cull, hidden_flex=hidden)
    self._geo_cache[slot] = (key, sw_geo)
    return sw_geo

  def _use_bands(self) -> bool:
    """Whether to fan launches across CPU cores."""
    return self._is_cpu

  def trace_closest_batch(
    self,
    ctx: FrameContext,
    frame: Frame,
    geo: WavefrontGeo,  # noqa: ARG002
    trace_flags: int,
    cb: ClosestBatch,
    *,
    max_count: int,
  ) -> None:
    """Traces closest-hit batch `cb` through the software BVHs
    (zero D2H syncs on CUDA; multi-core banded on CPU)."""
    alpha_cutout = bool(trace_flags & THIN_ALPHA_CUTOUT)
    bake = bool(trace_flags & THIN_BAKE_MASK)
    cull = bool(trace_flags & THIN_CULL)
    launch_n = min(cb.capacity, max_count, _BATCH_LAUNCH_CAP)
    if launch_n <= 0:
      return
    k_closest = _make_closest_kernel(alpha_cutout)
    sw_geo = self._sw_geo(ctx, frame, bake=bake, cull=cull)
    if self._use_bands():

      def _band(a: int, b: int) -> None:
        wp.launch(k_closest, dim=b - a, inputs=[sw_geo, cb, a, launch_n], device=self.device)

      launch_bands(
        k_closest.module,
        device=self.device,
        n=launch_n,
        launch=_band,
        min_band=_SW_CPU_BAND,
        per_core=_SW_CPU_BANDS_PER_CORE,
      )
    else:
      wp.launch(
        k_closest,
        dim=launch_n,
        inputs=[sw_geo, cb, 0, launch_n],
        block_dim=SW_THIN_BLOCK_DIM,
        device=self.device,
      )

  def trace_shadow_batch(
    self,
    ctx: FrameContext,
    frame: Frame,
    geo: WavefrontGeo,  # noqa: ARG002
    trace_flags: int,
    sq: ShadowBatch,
    *,
    max_count: int,
  ) -> None:
    """Traces shadow batch `sq` through the software BVHs
    (zero D2H syncs on CUDA; multi-core banded on CPU; honors `THIN_CULL` & `THIN_BAKE_MASK`)."""
    alpha_cutout = bool(trace_flags & THIN_ALPHA_CUTOUT)
    translucent = bool(trace_flags & THIN_TRANSLUCENT_SHADOWS)
    bake = bool(trace_flags & THIN_BAKE_MASK)
    cull = bool(trace_flags & THIN_CULL)
    launch_n = min(sq.capacity, max_count, _BATCH_LAUNCH_CAP)
    if launch_n <= 0:
      return
    k_shadow = _make_shadow_kernel(alpha_cutout, translucent)
    sw_geo = self._sw_geo(ctx, frame, bake=bake, cull=cull)
    if self._use_bands():

      def _band(a: int, b: int) -> None:
        wp.launch(k_shadow, dim=b - a, inputs=[sw_geo, sq, a, launch_n], device=self.device)

      launch_bands(
        k_shadow.module,
        device=self.device,
        n=launch_n,
        launch=_band,
        min_band=_SW_CPU_BAND,
        per_core=_SW_CPU_BANDS_PER_CORE,
      )
    else:
      wp.launch(
        k_shadow,
        dim=launch_n,
        inputs=[sw_geo, sq, 0, launch_n],
        block_dim=SW_THIN_BLOCK_DIM,
        device=self.device,
      )

  def close(self) -> None:
    """Drops cached per-frame geometry references (universal kernels remain process-cached)."""
    self._geo_cache.clear()
    self._hidden_flex = None
